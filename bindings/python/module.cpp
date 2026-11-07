#include "mpds/dataset.hpp"
#include "mpds/codecs/gstreamer.hpp"
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include "utils/cuda_sync.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
struct CudaTensor {
    mpds::Tensor tensor;
};

nb::capsule export_dlpack(const mpds::Tensor& tensor) {
    auto* handle = tensor.to_dlpack();
    auto* capsule = PyCapsule_New(handle, "dltensor_versioned", [](PyObject* self) {
        if (PyCapsule_IsValid(self, "dltensor_versioned")) {
            auto* owned = static_cast<DLManagedTensorVersioned*>(
                PyCapsule_GetPointer(self, "dltensor_versioned"));
            owned->deleter(owned);
        }
    });
    if (!capsule) {
        handle->deleter(handle);
        nb::raise_python_error();
    }
    return nb::steal<nb::capsule>(capsule);
}
} // namespace

NB_MODULE(mpds_core, module) {
    using namespace mpds;

    nb::class_<utils::Fraction>(module, "Fraction")
        .def(nb::init<std::int64_t, std::int64_t>(), "numerator"_a, "denominator"_a = 1)
        .def_prop_ro("numerator", &utils::Fraction::numerator)
        .def_prop_ro("denominator", &utils::Fraction::denominator);

    nb::enum_<PixelFormat>(module, "PixelFormat", nb::is_arithmetic())
        .value("GRAY8", PixelFormat::GRAY8)
        .value("RGB24", PixelFormat::RGB24)
        .value("YUV420P", PixelFormat::YUV420P)
        .value("NV12", PixelFormat::NV12)
        .value("RGB", PixelFormat::RGB)
        .value("L", PixelFormat::L);

    nb::enum_<DeviceType>(module, "DeviceType")
        .value("CPU", DeviceType::CPU)
        .value("CUDA", DeviceType::CUDA)
        .value("WebGPU", DeviceType::WebGPU);

    nb::class_<Device>(module, "Device")
        .def(nb::init<DeviceType, int>(), "type"_a, "index"_a = 0)
        .def_ro("type", &Device::type)
        .def_ro("index", &Device::index);

    nb::class_<ColumnCreateOptions>(module, "ColumnCreateOptions")
        .def(
            "__init__",
            [](ColumnCreateOptions* self, std::string encoder, std::optional<Device> device) {
                new (self) ColumnCreateOptions();
                self->encoder = std::move(encoder);
                if (device)
                    self->encoder_options = av::GStreamerEncoderOptions{.device = *device};
            },
            "encoder"_a = "", "device"_a = nb::none());

    nb::class_<ColumnOpenOptions>(module, "ColumnOpenOptions")
        .def(
            "__init__",
            [](ColumnOpenOptions* self, std::string decoder, std::optional<Device> device) {
                new (self) ColumnOpenOptions();
                self->decoder = std::move(decoder);
                if (device)
                    self->decoder_options = av::GStreamerDecoderOptions{.device = *device};
            },
            "decoder"_a = "", "device"_a = nb::none());

    nb::class_<ImageSpec>(module, "ImageSpec")
        .def(
            "__init__",
            [](ImageSpec* self, std::optional<std::vector<std::size_t>> shape,
               std::optional<PixelFormat> format) {
                new (self) ImageSpec{std::move(shape), format};
            },
            "shape"_a = nb::none(), "pixel_format"_a = nb::none());

    nb::class_<DatasetSpec>(module, "DatasetSpec")
        .def(
            "__init__",
            [](DatasetSpec* self, std::vector<std::pair<std::string, ImageSpec>> columns) {
                new (self) DatasetSpec();
                self->columns.assign(std::make_move_iterator(columns.begin()),
                                     std::make_move_iterator(columns.end()));
            },
            "columns"_a);

    nb::class_<CudaTensor>(module, "_CudaDLPackTensor")
        .def("__dlpack_device__",
             [](const CudaTensor& value) {
                 const auto& device = value.tensor.view().device;
                 return nb::make_tuple(static_cast<int>(device.device_type), device.device_id);
             })
        .def(
            "__dlpack__",
            [](const CudaTensor& value, nb::object stream, nb::object max_version,
               nb::object dl_device, nb::object copy) {
                const auto& tensor = value.tensor;
                const auto& device = tensor.view().device;
                if (device.device_type != kDLCUDA)
                    throw std::invalid_argument("CudaTensor requires CUDA storage");
                if (!copy.is_none() && nb::cast<bool>(copy)) {
                    PyErr_SetString(PyExc_BufferError, "DLPack CUDA copy is unsupported");
                    nb::raise_python_error();
                }
                if (!dl_device.is_none()) {
                    auto target = nb::cast<nb::tuple>(dl_device);
                    if (target.size() != 2 ||
                        nb::cast<int>(target[0]) != static_cast<int>(device.device_type) ||
                        nb::cast<int>(target[1]) != device.device_id) {
                        PyErr_SetString(PyExc_BufferError, "DLPack device transfer is unsupported");
                        nb::raise_python_error();
                    }
                }
                if (!max_version.is_none()) {
                    auto version = nb::cast<nb::tuple>(max_version);
                    if (version.size() != 2 || nb::cast<int>(version[0]) < DLPACK_MAJOR_VERSION) {
                        PyErr_SetString(PyExc_BufferError, "DLPack 1.0 is required");
                        nb::raise_python_error();
                    }
                }
                if (!stream.is_none()) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
                    const auto requested = nb::cast<std::int64_t>(stream);
                    if (requested < -1 || requested == 0)
                        throw std::invalid_argument("invalid DLPack CUDA stream");
                    if (requested != -1) {
                        // Native C++ allocations without stream metadata are
                        // already ready by the caller's contract.
                        // The foreign stream is owned by the DLPack consumer.
                        auto consumer_stream =
                            reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(requested));
                        CUcontext consumer_context = nullptr;
                        if (requested <= 2)
                            utils::check_cuda(cuCtxGetCurrent(&consumer_context));
                        else
                            utils::check_cuda(cuStreamGetCtx(consumer_stream, &consumer_context));
                        if (!consumer_context)
                            throw std::runtime_error("DLPack consumer has no CUDA context");
                        if (utils::cuda_context_device(consumer_context) != device.device_id)
                            throw std::invalid_argument("DLPack CUDA consumer device mismatch");
                        auto target = CudaStream{reinterpret_cast<std::uintptr_t>(consumer_context),
                                                 reinterpret_cast<std::uintptr_t>(consumer_stream)};
                        if (tensor.stream())
                            utils::wait_cuda_stream(*tensor.stream(), target);
                    }
#else
                throw std::logic_error("CUDA support was not built");
#endif
                } else if (tensor.stream()) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
                    // Legacy consumers without a stream cannot accept an async
                    // dependency. Synchronize only the producer stream, never the
                    // entire CUDA context.
                    utils::synchronize_cuda_stream(*tensor.stream());
#endif
                }
                return export_dlpack(tensor);
            },
            "stream"_a = nb::none(), "max_version"_a = nb::none(), "dl_device"_a = nb::none(),
            "copy"_a = nb::none());

    nb::class_<Image>(module, "Image")
        .def_prop_ro("width", &Image::width)
        .def_prop_ro("height", &Image::height)
        .def_prop_ro("pixel_format", &Image::pixel_format)
        .def("tensor", [](const Image& image) -> nb::object {
            auto tensor = image.tensor();
            const auto& view = tensor.view();
            if ((view.device.device_type != kDLCPU && view.device.device_type != kDLCUDA) ||
                view.dtype.code != kDLUInt || view.dtype.bits != 8 || view.dtype.lanes != 1)
                throw std::invalid_argument("Image tensor requires CPU/CUDA uint8 storage");

            if (view.device.device_type == kDLCUDA)
                return nb::cast(CudaTensor{std::move(tensor)});

            std::vector<size_t> shape(view.shape, view.shape + view.ndim);
            nb::capsule owner(new Tensor(std::move(tensor)),
                              [](void* p) noexcept { delete static_cast<Tensor*>(p); });
            return nb::cast(nb::ndarray<nb::array_api, const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(view.data) +
                                                      view.byte_offset),
                shape.size(), shape.data(), owner, view.strides, nb::dtype<const std::uint8_t>(),
                static_cast<int>(view.device.device_type), view.device.device_id));
        });

    nb::class_<TensorImage, Image>(module, "TensorImage")
        .def(
            "__init__",
            [](TensorImage* self, nb::object source, PixelFormat format) {
                std::optional<CudaStream> stream;
#ifdef MPDS_HAS_GSTREAMER_CUDA
                nb::ndarray<const std::uint8_t> array;
                if (nb::hasattr(source, "__dlpack_device__")) {
                    auto device = nb::cast<nb::tuple>(source.attr("__dlpack_device__")());
                    if (device.size() == 2 && nb::cast<int>(device[0]) == kDLCUDA) {
                        const int device_id = nb::cast<int>(device[1]);
                        auto exchange = utils::cuda_exchange_stream(device_id);
                        // DLPack requires the producer to wait on our CUDA
                        // consumer stream before returning the capsule.
                        auto capsule = source.attr("__dlpack__")(
                            "stream"_a = reinterpret_cast<std::uintptr_t>(exchange->stream));
                        array = nb::cast<nb::ndarray<const std::uint8_t>>(capsule);
                        stream = exchange->descriptor(exchange);
                    }
                }
                if (!stream)
                    array = nb::cast<nb::ndarray<const std::uint8_t>>(source);
#else
                auto array = nb::cast<nb::ndarray<const std::uint8_t>>(source);
#endif
                if (array.device_type() != kDLCPU && array.device_type() != kDLCUDA)
                    throw std::invalid_argument("TensorImage requires CPU/CUDA arrays");
                std::vector<std::int64_t> shape, strides;
                for (size_t i = 0; i < array.ndim(); ++i) {
                    if (array.shape(i) > static_cast<size_t>(INT64_MAX))
                        throw std::invalid_argument("array dimension too large");
                    shape.push_back(static_cast<std::int64_t>(array.shape(i)));
                    strides.push_back(array.stride(i));
                }
                // The ndarray retains the original Python allocation, even after
                // the producer is released and asynchronous encoding begins.
                auto owner = std::shared_ptr<nb::ndarray<const std::uint8_t>>(
                    new nb::ndarray<const std::uint8_t>(array), [](auto* p) {
                        nb::gil_scoped_acquire lock;
                        delete p;
                    });
                // The producer owns the strided allocation: its shape/strides
                // define the accessible span without copying or packing pixels.
                std::size_t extent = 1;
                for (size_t i = 0; i < shape.size(); ++i) {
                    if (shape[i] <= 0 || strides[i] < 0)
                        throw std::invalid_argument(
                            "image tensor requires positive dimensions and strides");
                    const auto step = static_cast<std::uint64_t>(shape[i] - 1) *
                                      static_cast<std::uint64_t>(strides[i]);
                    if (step > SIZE_MAX - extent)
                        throw std::overflow_error("image tensor extent overflow");
                    extent += static_cast<std::size_t>(step);
                }
                Tensor tensor(Buffer::wrap(owner, array.data(), extent,
                                           {array.device_type() == kDLCUDA ? DeviceType::CUDA
                                                                           : DeviceType::CPU,
                                            array.device_id()}, stream),
                              {kDLUInt, 8, 1}, std::move(shape), std::move(strides));
                new (self) TensorImage(tensor, format);
            },
            "tensor"_a, "pixel_format"_a);

    nb::class_<Dataset>(module, "Dataset")
        .def_static(
            "create",
            [](const std::string& path, DatasetSpec spec,
               std::map<std::string, ColumnCreateOptions> columns) {
                CreateOptions options;
                options.spec = std::move(spec);
                options.columns = std::move(columns);
                nb::gil_scoped_release release;
                return Dataset::create(path, std::move(options)).get();
            },
            "path"_a, "spec"_a, "columns"_a = std::map<std::string, ColumnCreateOptions>{})
        .def_static(
            "open",
            [](const std::string& path, std::map<std::string, ColumnOpenOptions> columns) {
                OpenOptions options;
                options.columns = std::move(columns);
                nb::gil_scoped_release release;
                return Dataset::open(path, std::move(options)).get();
            },
            "path"_a, "columns"_a = std::map<std::string, ColumnOpenOptions>{})
        .def(
            "write",
            [](Dataset& dataset, utils::Fraction timestamp, Row values) {
                nb::gil_scoped_release release;
                dataset.write(timestamp, std::move(values)).get();
            },
            "timestamp"_a, "values"_a)
        .def(
            "read",
            [](Dataset& dataset, utils::Fraction timestamp) {
                nb::gil_scoped_release release;
                return dataset.read(timestamp).get();
            },
            "timestamp"_a)
        .def("close", [](Dataset& dataset) {
            nb::gil_scoped_release release;
            dataset.close().get();
        });
}
