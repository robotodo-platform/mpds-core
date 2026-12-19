// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <cassert>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace mpds;

namespace {
template <class F> void rejects(F&& f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

using Managed = std::unique_ptr<DLManagedTensorVersioned, void (*)(DLManagedTensorVersioned*)>;

Managed export_tensor(const Tensor& tensor) {
    return Managed(tensor.to_dlpack(), [](DLManagedTensorVersioned* value) {
        if (value && value->deleter)
            value->deleter(value);
    });
}

struct ExternalTensor final : Tensor {
    explicit ExternalTensor(std::shared_ptr<const Tensor> source) : source(std::move(source)) {}

    std::span<const std::int64_t> shape() const noexcept override {
        return source->shape();
    }

    const TensorDType& dtype() const noexcept override {
        return source->dtype();
    }

    DLManagedTensorVersioned* to_dlpack() const override {
        return source->to_dlpack();
    }

    std::shared_ptr<const Tensor> source;
};
} // namespace

void test_main(int, char**) {
    const TensorDType u8{TensorDTypeCode::UInt, 8, 1};
    const TensorDType i16{TensorDTypeCode::Int, 16, 1};
    auto pixels =
        Buffer::from_vector({1, 2, 3, 4, 5, 6, 0xee, 0xee, 7, 8, 9, 10, 11, 12, 0xee, 0xee});
    auto padded = Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3, 1});
    assert(padded->shape().size() == 3);
    assert(padded->shape()[0] == 2 && padded->shape()[1] == 2 && padded->shape()[2] == 3);
    assert(padded->dtype() == u8);

    auto view = export_tensor(*padded);
    const auto& descriptor = view->dl_tensor;
    assert(descriptor.device.device_type == kDLCPU && descriptor.device.device_id == 0);
    assert(descriptor.dtype.code == kDLUInt && descriptor.dtype.bits == 8);
    assert(descriptor.ndim == 3 && descriptor.shape[0] == 2 && descriptor.shape[1] == 2 &&
           descriptor.shape[2] == 3);
    assert(descriptor.strides[0] == 8 && descriptor.strides[1] == 3 && descriptor.strides[2] == 1);
    assert(descriptor.data == pixels.data());
    assert(descriptor.byte_offset == 0);

    auto shallow = padded->copy();
    auto shallow_view = export_tensor(*shallow);
    assert(shallow_view->dl_tensor.data == descriptor.data);
    auto cpu_alias = padded->copy(DeviceSpec{DeviceType::CPU, 0});
    assert(export_tensor(*cpu_alias)->dl_tensor.data == descriptor.data);
    rejects([&] { (void)padded->copy(DeviceSpec{DeviceType::CUDA, 0}); });
    rejects([&] { (void)padded->copy(DeviceSpec{DeviceType::WebGPU, 0}); });
    assert(shallow->to_buffer().bytes().size() == 12);
    const auto packed_buffer = shallow->to_buffer();
    const auto packed = packed_buffer.bytes();
    assert(std::vector<std::uint8_t>(packed.begin(), packed.end()) ==
           std::vector<std::uint8_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    rejects([&] { (void)padded->copy(std::nullopt, true); });

    // Signed DLPack strides are retained and packed in logical C order.
    auto reversed = Tensor::from_buffer(Buffer::from_vector({0, 1, 2, 3, 4, 5}), u8, {6},
                                        std::vector<std::int64_t>{-1}, 5);
    auto reversed_view = export_tensor(*reversed);
    assert(reversed_view->dl_tensor.strides[0] == -1);
    assert(reversed_view->dl_tensor.byte_offset == 5);
    // External producers may use the first logical element as data.
    auto* external_reversed = reversed->to_dlpack();
    external_reversed->dl_tensor.data = static_cast<std::uint8_t*>(external_reversed->dl_tensor.data) + 5;
    external_reversed->dl_tensor.byte_offset = 0;
    auto imported = Tensor::from_dlpack(external_reversed);
    const auto imported_buffer = imported->to_buffer();
    assert(Bytes(imported_buffer.bytes().begin(), imported_buffer.bytes().end()) ==
           Bytes({5, 4, 3, 2, 1, 0}));
    const auto reversed_bytes_buffer = reversed->to_buffer();
    const auto reversed_bytes = reversed_bytes_buffer.bytes();
    assert(std::vector<std::uint8_t>(reversed_bytes.begin(), reversed_bytes.end()) ==
           std::vector<std::uint8_t>({5, 4, 3, 2, 1, 0}));

    auto reversed_rows =
        Tensor::from_buffer(Buffer::from_vector({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}), u8, {3, 4},
                            std::vector<std::int64_t>{-4, 1}, 8);
    const auto reversed_rows_bytes_buffer = reversed_rows->to_buffer();
    const auto reversed_rows_bytes = reversed_rows_bytes_buffer.bytes();
    assert(std::vector<std::uint8_t>(reversed_rows_bytes.begin(), reversed_rows_bytes.end()) ==
           std::vector<std::uint8_t>({8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3}));

    auto reversed_columns = Tensor::from_buffer(Buffer::from_vector({0, 1, 2, 3, 4, 5}), u8, {2, 3},
                                                std::vector<std::int64_t>{3, -1}, 2);
    const auto reversed_columns_bytes_buffer = reversed_columns->to_buffer();
    const auto reversed_columns_bytes = reversed_columns_bytes_buffer.bytes();
    assert(
        std::vector<std::uint8_t>(reversed_columns_bytes.begin(), reversed_columns_bytes.end()) ==
        std::vector<std::uint8_t>({2, 1, 0, 5, 4, 3}));
    rejects([&] {
        (void)Tensor::from_buffer(Buffer::from_vector({0, 1, 2, 3, 4}), u8, {6},
                                  std::vector<std::int64_t>{-1}, 4);
    });

    // External Tensor implementations need only expose shape, dtype and DLPack.
    const std::shared_ptr<const Tensor> external = std::make_shared<ExternalTensor>(padded);
    assert(external->shape().size() == 3 && external->shape()[2] == 3);
    assert(external->dtype() == u8);
    auto external_view = export_tensor(*external);
    assert(external_view->dl_tensor.data == pixels.data());
    assert(std::get<std::shared_ptr<const Tensor>>(Value{external}) == external);

    const auto image = TensorImage(*padded, ImageFormat::RGB24);
    assert(image.width() == 2 && image.height() == 2);
    auto image_tensor = image.to_tensor();
    auto image_tensor_view = export_tensor(*image_tensor);
    assert(image_tensor_view->dl_tensor.data == pixels.data());
    assert(image_tensor_view->dl_tensor.strides[0] == 8);
    assert(image_tensor_view->dl_tensor.shape[2] == 3);
    const auto image_bytes_buffer = image.to_buffer();
    const auto image_bytes = image_bytes_buffer.bytes();
    assert(std::vector<std::uint8_t>(image_bytes.begin(), image_bytes.end()) ==
           std::vector<std::uint8_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));

    auto shared_image = Image::from_tensor(external, ImageFormat::RGB24);
    assert(shared_image->width() == 2 && shared_image->height() == 2);
    assert(shared_image->to_tensor() == external);
    auto cast_back = shared_image->to_tensor();
    auto cast_back_view = export_tensor(*cast_back);
    assert(cast_back_view->dl_tensor.data == pixels.data());

    // Runtime Value conversion uses the explicit from/to API.
    auto image_value = cast_value(DataType::Image, Value{padded});
    const auto& value_image = std::get<std::shared_ptr<const Image>>(image_value);
    assert(value_image->width() == 2 && value_image->height() == 2);
    assert(value_image->format() == ImageFormat::RGB24);
    auto tensor_value = cast_value(DataType::Tensor, image_value);
    auto value_tensor = std::get<std::shared_ptr<const Tensor>>(tensor_value);
    auto value_view = export_tensor(*value_tensor);
    assert(value_view->dl_tensor.data == pixels.data());
    assert(value_view->dl_tensor.strides[0] == 8);
    // Extension values remain codec-owned; conversion never guesses their type.
    auto opaque = cast_value(DataType::Tensor, Value{std::any{42}});
    assert(std::any_cast<int>(std::get<std::any>(opaque)) == 42);
    rejects([&] { (void)cast_value(DataType::Tensor, Value{std::shared_ptr<const Image>{}}); });

    // An Image created from an owned Tensor retains it after the caller releases it.
    auto temporary_tensor =
        Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3, 1});
    std::weak_ptr<const Tensor> retained = temporary_tensor;
    auto owned_image = Image::from_tensor(temporary_tensor, ImageFormat::RGB24);
    temporary_tensor.reset();
    assert(!retained.expired());
    assert(owned_image->to_tensor() == retained.lock());

    // Managed DLPack exports retain the allocation independently.
    DLManagedTensorVersioned* exported = nullptr;
    {
        auto value = TensorImage(*padded, ImageFormat::RGB24).to_tensor();
        exported = value->to_dlpack();
        assert(exported->version.major == DLPACK_MAJOR_VERSION);
        assert(exported->flags & DLPACK_FLAG_BITMASK_READ_ONLY);
    }
    assert(exported->dl_tensor.data == pixels.data());
    assert(static_cast<const std::uint8_t*>(exported->dl_tensor.data)[8] == 7);
    {
        auto adopted = Tensor::from_dlpack(exported);
        auto adopted_view = export_tensor(*adopted);
        assert(adopted_view->dl_tensor.data == pixels.data());
        exported = nullptr;
    }

    // Legacy DLPack remains interoperable.
    auto legacy = padded->to_dlpack_legacy();
    auto legacy_tensor = Tensor::from_dlpack(legacy);
    auto legacy_view = export_tensor(*legacy_tensor);
    assert(legacy_view->dl_tensor.data == pixels.data());

    std::weak_ptr<Bytes> released;
    DLManagedTensorVersioned* lifetime = nullptr;
    {
        auto owner = std::make_shared<Bytes>(Bytes{2, 4, 6, 8});
        released = owner;
        auto temporary =
            Tensor::from_buffer(Buffer::wrap(owner, owner->data(), owner->size()), u8, {4});
        lifetime = temporary->to_dlpack();
    }
    assert(!released.expired());
    assert(static_cast<std::uint8_t*>(lifetime->dl_tensor.data)[2] == 6);
    lifetime->deleter(lifetime);
    assert(released.expired());

    auto gray = TensorImage(2, 2, ImageFormat::GRAY8, Buffer::from_vector({16, 32, 64, 235}));
    auto gray_tensor = gray.to_tensor();
    assert(gray_tensor->shape().size() == 2);
    assert(gray_tensor->shape()[0] == 2 && gray_tensor->shape()[1] == 2);
    const auto gray_bytes_buffer = gray.to_buffer();
    const auto gray_bytes = gray_bytes_buffer.bytes();
    assert(std::vector<std::uint8_t>(gray_bytes.begin(), gray_bytes.end()) ==
           std::vector<std::uint8_t>({16, 32, 64, 235}));

    // Planar formats remain images; their canonical Buffer is not forced into one Tensor,
    // while to_planes() exposes spatial per-plane Tensor views.
    for (auto format : {ImageFormat::YUV420P, ImageFormat::NV12}) {
        auto raw = Buffer::from_vector({16, 81, 235, 16, 90, 240});
        auto planar = Image::from_buffer(raw, 2, 2, format);
        assert(planar->format() == format);
        assert(planar->to_buffer().size() == 6);
        assert(planar->to_buffer().data() == raw.data()); // zero-copy contiguous roundtrip
        auto planes = planar->planes();
        assert(planes.size() == (format == ImageFormat::YUV420P ? 3u : 2u));
        assert(planes[0]->shape().size() == 2 && planes[0]->shape()[0] == 2 &&
               planes[0]->shape()[1] == 2);
        if (format == ImageFormat::NV12) {
            assert(planes[1]->shape().size() == 3 && planes[1]->shape()[0] == 1 &&
                   planes[1]->shape()[1] == 1 && planes[1]->shape()[2] == 2);
        } else {
            assert(planes[1]->shape().size() == 2 && planes[1]->shape()[0] == 1 &&
                   planes[1]->shape()[1] == 1);
            assert(planes[2]->shape().size() == 2 && planes[2]->shape()[0] == 1 &&
                   planes[2]->shape()[1] == 1);
        }
        assert(planar->reformat(format)->format() == format);
        rejects([&] { (void)planar->reformat(ImageFormat::RGB24); });
        rejects([&] { (void)planar->to_tensor(); });
    }

    // Strided planar construction via Image::from_planes() preserves native plane strides.
    {
        auto y_buf = Buffer::from_vector({10, 20, 0xee, 0xee, 30, 40, 0xee, 0xee});
        auto uv_buf = Buffer::from_vector({128, 129, 0xee, 0xee});
        auto y = Tensor::from_buffer(y_buf, u8, {2, 2}, std::vector<std::int64_t>{4, 1});
        auto uv = Tensor::from_buffer(uv_buf, u8, {1, 1, 2}, std::vector<std::int64_t>{4, 2, 1});
        auto nv12 = Image::from_planes({y, uv}, ImageFormat::NV12);
        assert(nv12->width() == 2 && nv12->height() == 2 && nv12->format() == ImageFormat::NV12);
        assert(nv12->planes().size() == 2);
        const auto packed_nv12 = nv12->to_buffer();
        const auto b = packed_nv12.bytes();
        assert(Bytes(b.begin(), b.end()) == Bytes({10, 20, 30, 40, 128, 129}));
    }

    // Non-contiguous CPU views (#12): BGR->RGB, RGBA->RGB slice, CHW->HWC, and size-1 dims.
    {
        // BGR->RGB (negative channel stride: frame[:, :, ::-1]) is retained zero-copy
        // in TensorImage and packed lazily by to_buffer() / codecs.
        auto bgr = Tensor::from_buffer(Buffer::from_vector({3, 2, 1, 6, 5, 4}), u8, {1, 2, 3},
                                       std::vector<std::int64_t>{6, 3, -1}, 2);
        auto rgb_from_bgr = Image::from_tensor(bgr, ImageFormat::RGB24);
        assert(rgb_from_bgr->to_tensor() == bgr);
        const auto bgr_buf = rgb_from_bgr->to_buffer();
        assert(Bytes(bgr_buf.bytes().begin(), bgr_buf.bytes().end()) ==
               Bytes({1, 2, 3, 4, 5, 6}));

        // RGBA slice dropping alpha (rgba[:, :, :3]: pixel stride 4 != 3)
        auto rgba_slice =
            Tensor::from_buffer(Buffer::from_vector({1, 2, 3, 255, 4, 5, 6, 255}), u8, {1, 2, 3},
                                std::vector<std::int64_t>{8, 4, 1});
        auto rgb_from_rgba = Image::from_tensor(rgba_slice, ImageFormat::RGB24);
        assert(rgb_from_rgba->to_tensor() == rgba_slice);
        const auto rgba_buf = rgb_from_rgba->to_buffer();
        assert(Bytes(rgba_buf.bytes().begin(), rgba_buf.bytes().end()) ==
               Bytes({1, 2, 3, 4, 5, 6}));

        // Size-1 height with stride[0] == 0 (zero-copy)
        auto one_row_buf = Buffer::from_vector({10, 20, 30, 40, 50, 60});
        auto one_row =
            Tensor::from_buffer(one_row_buf, u8, {1, 2, 3}, std::vector<std::int64_t>{0, 3, 1});
        auto one_row_img = Image::from_tensor(one_row, ImageFormat::RGB24);
        assert(export_tensor(*one_row_img->to_tensor())->dl_tensor.data == one_row_buf.data());
    }

    rejects([&] { (void)TensorImage(*padded, ImageFormat::GRAY8); });
    rejects([&] {
        (void)TensorImage(*Tensor::from_buffer(Buffer::from_vector({1, 2, 3, 4}), u8, {4}));
    });
    rejects([&] { (void)TensorImage(*padded, ImageFormat::YUV420P); });
    rejects([&] { Tensor::from_buffer(pixels, {TensorDTypeCode::UInt, 7, 1}, {2, 2}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3}); });
    rejects(
        [&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{20, 3, 1}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {-1, 2}); });

    // Buffer equality is byte-value equality for host-accessible storage.
    const auto buffer_value = Buffer::from_vector({1, 2, 3});
    assert(buffer_value == Buffer::copy(buffer_value.bytes()));
    assert(!(buffer_value == Buffer::from_vector({1, 2, 4})));
    rejects([&] {
        (void)Buffer::wrap(buffer_value.owner(), buffer_value.opaque_address(), buffer_value.size(),
                           DeviceSpec{DeviceType::CPU, 1});
    });

    // CUDA storage remains opaque to host code but keeps its DLPack device
    // identity and supports same-device shallow aliases.
    auto device_owner = std::make_shared<int>(1);
    auto cuda = Buffer::wrap(device_owner, reinterpret_cast<void*>(0x1000), 128,
                             DeviceSpec{DeviceType::CUDA, 0});
    rejects([&] {
        (void)Buffer::wrap(device_owner, reinterpret_cast<void*>(0x1000), 128,
                           DeviceSpec{DeviceType::Auto});
    });
    auto cuda_tensor = Tensor::from_buffer(cuda, u8, {4, 8});
    auto cuda_view = export_tensor(*cuda_tensor);
    assert(cuda_view->dl_tensor.device.device_type == kDLCUDA);
    assert(cuda_view->dl_tensor.device.device_id == 0);
    assert(cuda_view->dl_tensor.data == cuda.opaque_address());
    auto cuda_alias = cuda_tensor->copy();
    auto cuda_alias_view = export_tensor(*cuda_alias);
    assert(cuda_alias_view->dl_tensor.device.device_type == kDLCUDA);
    assert(cuda_alias_view->dl_tensor.data == cuda_view->dl_tensor.data);
    auto cuda_import = Tensor::from_dlpack(cuda_tensor->to_dlpack());
    assert(export_tensor(*cuda_import)->dl_tensor.device.device_type == kDLCUDA);
    auto cuda_device_alias = cuda_tensor->copy(DeviceSpec{DeviceType::CUDA, 0});
    assert(export_tensor(*cuda_device_alias)->dl_tensor.data == cuda_view->dl_tensor.data);
    rejects([&] { (void)cuda_tensor->copy(DeviceSpec{DeviceType::CPU, 0}); });
    rejects([&] { (void)cuda_tensor->to_buffer(); });

    auto cuda_pixels = Buffer::wrap(device_owner, reinterpret_cast<void*>(0x1000), 32,
                                    DeviceSpec{DeviceType::CUDA, 0});
    auto cuda_image = Image::from_buffer(cuda_pixels, 8, 4, ImageFormat::GRAY8);
    assert(cuda_image->width() == 8 && cuda_image->height() == 4);
    auto cuda_image_tensor = cuda_image->to_tensor();
    auto cuda_image_view = export_tensor(*cuda_image_tensor);
    assert(cuda_image_view->dl_tensor.device.device_type == kDLCUDA);
    assert(cuda_image_view->dl_tensor.data == cuda_pixels.opaque_address());
    rejects([&] { (void)cuda_image->to_buffer(); });
    auto cuda_image_from_tensor = Image::from_tensor(cuda_tensor, ImageFormat::GRAY8);
    assert(cuda_image_from_tensor->to_tensor() == cuda_tensor);

    auto cuda_planar = Buffer::wrap(device_owner, reinterpret_cast<void*>(0x3000), 6,
                                    DeviceSpec{DeviceType::CUDA, 0});
    auto cuda_yuv = Image::from_buffer(cuda_planar, 2, 2, ImageFormat::YUV420P);
    assert(cuda_yuv->width() == 2 && cuda_yuv->height() == 2 &&
           cuda_yuv->format() == ImageFormat::YUV420P);
    auto cuda_yuv_planes = cuda_yuv->planes();
    assert(cuda_yuv_planes.size() == 3);
    assert(export_tensor(*cuda_yuv_planes[0])->dl_tensor.device.device_type == kDLCUDA);
    assert(export_tensor(*cuda_yuv_planes[1])->dl_tensor.device.device_type == kDLCUDA);
    assert(export_tensor(*cuda_yuv_planes[2])->dl_tensor.device.device_type == kDLCUDA);
    rejects([&] { (void)cuda_yuv->to_buffer(); });
    // Non-contiguous CUDA tensor is accepted zero-copy at Image construction.
    auto cuda_noncontig = Tensor::from_buffer(
        cuda, u8, {2, 2, 3}, std::vector<std::int64_t>{16, 4, 1});
    auto cuda_noncontig_img = Image::from_tensor(cuda_noncontig, ImageFormat::RGB24);
    assert(cuda_noncontig_img->to_tensor() == cuda_noncontig);
    assert(export_tensor(*cuda_noncontig_img->to_tensor())->dl_tensor.device.device_type == kDLCUDA);
    rejects([&] { (void)cuda_noncontig_img->to_buffer(); });
    rejects([&] { (void)cuda.bytes(); });
    rejects([&] { (void)(cuda == cuda); });

    auto webgpu = Buffer::wrap(device_owner, reinterpret_cast<void*>(0x2000), 128,
                               DeviceSpec{DeviceType::WebGPU, 0});
    auto webgpu_tensor = Tensor::from_buffer(webgpu, u8, {4, 8});
    auto webgpu_view = export_tensor(*webgpu_tensor);
    assert(webgpu_view->dl_tensor.device.device_type == kDLWebGPU);
    assert(webgpu_view->dl_tensor.data == webgpu.opaque_address());
    auto webgpu_import = Tensor::from_dlpack(webgpu_tensor->to_dlpack());
    assert(export_tensor(*webgpu_import)->dl_tensor.device.device_type == kDLWebGPU);
    assert(export_tensor(*webgpu_tensor->copy(DeviceSpec{DeviceType::WebGPU, 0}))
               ->dl_tensor.data == webgpu.opaque_address());
    rejects([&] { (void)webgpu_tensor->to_buffer(); });

    assert(ImageFormat::RGB == ImageFormat::RGB24);
    assert(ImageFormat::L == ImageFormat::GRAY8);
    ImageSpec{}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .format = ImageFormat::YUV420P}.validate();
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32}}.validate(); });
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32, 48, 4}}.validate(); });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{31, 48}, .format = ImageFormat::NV12}
            .validate();
    });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .format = ImageFormat::RGB24}
            .validate();
    });
    rejects([] { ImageSpec{.format = static_cast<ImageFormat>(255)}.validate(); });

    TensorImage rgb(48, 32, ImageFormat::RGB24, Buffer::from_vector(Bytes(48 * 32 * 3)));
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}, .format = ImageFormat::RGB24}.validate(
        rgb);
    rejects([&] { ImageSpec{.shape = std::vector<std::size_t>{31, 48, 3}}.validate(rgb); });
    rejects([&] { ImageSpec{.format = ImageFormat::GRAY8}.validate(rgb); });

    auto native_tensor = Tensor::from_buffer(Buffer::from_vector(Bytes(8)), i16, {4});
    TensorSpec{.shape = std::vector<std::size_t>{4}, .dtype = DataType::Int16}.validate(
        *native_tensor);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{3}}.validate(*native_tensor); });
    auto scalar = Tensor::from_buffer(Buffer::from_vector(Bytes{42}), u8, {});
    TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*scalar);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*native_tensor); });
    assert(TensorSpec{.shape = std::vector<std::size_t>{}}.serialize().at("shape").empty());
    assert(!TensorSpec{}.serialize().contains("shape"));
    rejects([] {
        (void)TensorSpec::parse(nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[-1]})"));
    });
    rejects([] {
        (void)TensorSpec::parse(
            nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[1.5]})"));
    });
    auto empty_tensor = Tensor::from_buffer(Buffer::from_vector({}), u8, {0, 2});
    TensorSpec{.shape = std::vector<std::size_t>{0, 2}}.validate(*empty_tensor);
    rejects([&] { TensorSpec{.dtype = DataType::Float32}.validate(*native_tensor); });

    // Non-DLPack fixed-width BufferTensor dtypes (Unicode, Bytes, Datetime, Timedelta).
    const auto unicode_dtype = TensorDType::parse("<U3");
    assert(unicode_dtype.code == TensorDTypeCode::Unicode);
    assert(unicode_dtype.byte_size() == 12);
    assert(!unicode_dtype.is_dlpack_compatible());
    assert(unicode_dtype.to_string() == "<U3");
    auto unicode_tensor = Tensor::from_buffer(
        Buffer::from_vector(Bytes{'a', 0, 0, 0, 'b', 0, 0, 0, 'c', 0, 0, 0,
                                  'x', 0, 0, 0, 'y', 0, 0, 0, 'z', 0, 0, 0}),
        unicode_dtype, {2});
    assert(unicode_tensor->to_buffer().size() == 24);
    assert(unicode_tensor->copy()->to_buffer() == unicode_tensor->to_buffer());
    rejects([&] { (void)unicode_tensor->to_dlpack(); });
    TensorSpec{.shape = std::vector<std::size_t>{2}, .dtype = DataType::String}.validate(
        *unicode_tensor);
    rejects([&] { TensorSpec{.dtype = DataType::Bytes}.validate(*unicode_tensor); });

    const auto bytes_dtype = TensorDType::parse("|S3");
    assert(bytes_dtype.code == TensorDTypeCode::Bytes);
    assert(bytes_dtype.byte_size() == 3);
    assert(!bytes_dtype.is_dlpack_compatible());
    auto bytes_tensor =
        Tensor::from_buffer(Buffer::from_vector(Bytes{'a', 'b', 'c', 'd', 'e', 'f'}),
                            bytes_dtype, {2});
    assert(bytes_tensor->to_buffer().size() == 6);
    rejects([&] { (void)bytes_tensor->to_dlpack(); });
    TensorSpec{.shape = std::vector<std::size_t>{2}, .dtype = DataType::Bytes}.validate(
        *bytes_tensor);
    rejects([&] { TensorSpec{.dtype = DataType::String}.validate(*bytes_tensor); });

    const auto zero_bytes = TensorDType::parse("|S0");
    assert(zero_bytes.byte_size() == 0);
    auto zero_bytes_tensor = Tensor::from_buffer(Buffer::from_vector({}), zero_bytes, {3});
    assert(zero_bytes_tensor->to_buffer().size() == 0);

    const auto dt_dtype = TensorDType::parse("<M8[ns]");
    assert(dt_dtype.code == TensorDTypeCode::Datetime);
    assert(dt_dtype.byte_size() == 8);
    assert(dt_dtype.to_string() == "<M8[ns]");
    rejects([] { (void)TensorDType::parse("|O"); });
    rejects([] { (void)TensorDType::parse("|V8"); });
}