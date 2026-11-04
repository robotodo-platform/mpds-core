#include "mpds/dataset.hpp"
#include "mpds/codecs/gstreamer.hpp"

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
        .def("__init__", [](ColumnCreateOptions* self, std::string encoder,
                            std::optional<Device> device,
                            std::optional<std::uint64_t> bitrate,
                            std::optional<double> framerate) {
            new (self) ColumnCreateOptions();
            self->encoder = std::move(encoder);
            if (device)
                self->encoder_options = av::GStreamerEncoderOptions{.device = *device};
            self->bitrate = bitrate;
            self->framerate = framerate;
        }, "encoder"_a = "", "device"_a = nb::none(),
           "bitrate"_a = nb::none(), "framerate"_a = nb::none());

    nb::class_<ColumnOpenOptions>(module, "ColumnOpenOptions")
        .def("__init__", [](ColumnOpenOptions* self, std::string decoder,
                            std::optional<Device> device) {
            new (self) ColumnOpenOptions();
            self->decoder = std::move(decoder);
            if (device)
                self->decoder_options = av::GStreamerDecoderOptions{.device = *device};
        }, "decoder"_a = "", "device"_a = nb::none());

    nb::class_<ImageSpec>(module, "ImageSpec")
        .def("__init__", [](ImageSpec* self,
                            std::optional<std::vector<std::size_t>> shape,
                            std::optional<PixelFormat> format) {
            new (self) ImageSpec{std::move(shape), format};
        }, "shape"_a = nb::none(), "pixel_format"_a = nb::none());

    nb::class_<DatasetSpec>(module, "DatasetSpec")
        .def("__init__", [](DatasetSpec* self,
                            std::vector<std::pair<std::string, ImageSpec>> columns) {
            new (self) DatasetSpec();
            self->columns.assign(std::make_move_iterator(columns.begin()),
                                 std::make_move_iterator(columns.end()));
        }, "columns"_a);

    nb::class_<Image>(module, "Image")
        .def_prop_ro("width", &Image::width)
        .def_prop_ro("height", &Image::height)
        .def_prop_ro("pixel_format", &Image::pixel_format)
        .def("tensor", [](const Image& image) {
            auto tensor = image.tensor();
            const auto& view = tensor.view();
            if (view.device.device_type != kDLCPU ||
                view.dtype.code != kDLUInt || view.dtype.bits != 8 ||
                view.dtype.lanes != 1)
                throw std::invalid_argument("CPU uint8 tensor required; CUDA stream interop is pending");

            std::vector<size_t> shape(view.shape, view.shape + view.ndim);
            nb::capsule owner(new Tensor(std::move(tensor)), [](void* p) noexcept {
                delete static_cast<Tensor*>(p);
            });
            return nb::ndarray<nb::array_api, const std::uint8_t>(
                static_cast<const std::uint8_t*>(view.data) + view.byte_offset,
                shape.size(), shape.data(), owner, view.strides);
        });

    nb::class_<TensorImage, Image>(module, "TensorImage")
        .def("__init__", [](TensorImage* self,
                            nb::ndarray<const std::uint8_t, nb::device::cpu> array,
                            PixelFormat format) {
            std::vector<std::int64_t> shape, strides;
            for (size_t i = 0; i < array.ndim(); ++i) {
                if (array.shape(i) > static_cast<size_t>(INT64_MAX))
                    throw std::invalid_argument("array dimension too large");
                shape.push_back(static_cast<std::int64_t>(array.shape(i)));
                strides.push_back(array.stride(i));
            }
            // The ndarray retains the original Python allocation, even after
            // the producer is released and asynchronous encoding begins.
            auto owner = std::shared_ptr<nb::ndarray<const std::uint8_t, nb::device::cpu>>(
                new nb::ndarray<const std::uint8_t, nb::device::cpu>(array),
                [](auto* p) {
                    nb::gil_scoped_acquire lock;
                    delete p;
                });
            // The producer owns the strided allocation: its shape/strides
            // define the accessible span without copying or packing pixels.
            std::size_t extent = 1;
            for (size_t i = 0; i < shape.size(); ++i) {
                if (shape[i] <= 0 || strides[i] < 0)
                    throw std::invalid_argument("image tensor requires positive dimensions and strides");
                const auto step = static_cast<std::uint64_t>(shape[i] - 1) *
                                  static_cast<std::uint64_t>(strides[i]);
                if (step > SIZE_MAX - extent)
                    throw std::overflow_error("image tensor extent overflow");
                extent += static_cast<std::size_t>(step);
            }
            Tensor tensor(Buffer::wrap(owner, array.data(), extent),
                          {kDLUInt, 8, 1}, std::move(shape), std::move(strides));
            new (self) TensorImage(tensor, format);
        }, "tensor"_a, "pixel_format"_a);

    nb::class_<Dataset>(module, "Dataset")
        .def_static("create",
            [](const std::string& path, DatasetSpec spec,
               std::map<std::string, ColumnCreateOptions> columns) {
                CreateOptions options;
                options.spec = std::move(spec);
                options.columns = std::move(columns);
                nb::gil_scoped_release release;
                return Dataset::create(path, std::move(options)).get();
            }, "path"_a, "spec"_a, "columns"_a = std::map<std::string, ColumnCreateOptions>{})
        .def_static("open",
            [](const std::string& path, std::map<std::string, ColumnOpenOptions> columns) {
                OpenOptions options;
                options.columns = std::move(columns);
                nb::gil_scoped_release release;
                return Dataset::open(path, std::move(options)).get();
            }, "path"_a, "columns"_a = std::map<std::string, ColumnOpenOptions>{})
        .def("write", [](Dataset& dataset, utils::Fraction timestamp, Row values) {
            nb::gil_scoped_release release;
            dataset.write(timestamp, std::move(values)).get();
        }, "timestamp"_a, "values"_a)
        .def("read", [](Dataset& dataset, utils::Fraction timestamp) {
            nb::gil_scoped_release release;
            return dataset.read(timestamp).get();
        }, "timestamp"_a)
        .def("close", [](Dataset& dataset) {
            nb::gil_scoped_release release;
            dataset.close().get();
        });
}
