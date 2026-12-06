// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <array>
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

// A caller-owned Tensor implementation must work without exposing its storage
// representation to Image conversion, Value, or DLPack consumers.
struct ExternalTensor final : Tensor {
    explicit ExternalTensor(std::shared_ptr<const Tensor> source) : source(std::move(source)) {}

    std::span<const std::int64_t> shape() const noexcept override {
        return source->shape();
    }

    DLDataType dtype() const noexcept override {
        return source->dtype();
    }

    const DLTensor& view() const noexcept override {
        return source->view();
    }

    const std::optional<CudaStream>& stream() const noexcept override {
        return source->stream();
    }

    DLManagedTensorVersioned* to_dlpack() const override {
        return source->to_dlpack();
    }

    std::shared_ptr<const Tensor> source;
};
} // namespace

void test_main(int, char**) {
    const DLDataType u8{kDLUInt, 8, 1};
    auto pixels =
        Buffer::from_vector({1, 2, 3, 4, 5, 6, 0xee, 0xee, 7, 8, 9, 10, 11, 12, 0xee, 0xee});
    auto padded = Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3, 1});
    assert(padded->shape().size() == 3);
    assert(padded->shape()[0] == 2 && padded->shape()[1] == 2 && padded->shape()[2] == 3);
    assert(padded->dtype().code == kDLUInt && padded->dtype().bits == 8 &&
           padded->dtype().lanes == 1);
    const auto& view = padded->view();
    assert(view.device.device_type == kDLCPU && view.device.device_id == 0);
    assert(view.dtype.code == kDLUInt && view.dtype.bits == 8);
    assert(view.ndim == 3 && view.shape[0] == 2 && view.shape[1] == 2 && view.shape[2] == 3);
    assert(view.strides[0] == 8 && view.strides[1] == 3 && view.strides[2] == 1);
    assert(view.data == pixels.data());
    assert(view.byte_offset == 0);
    assert(padded->to_cpu()->view().data == view.data); // CPU view is zero-copy.

    const std::shared_ptr<const Tensor> external = std::make_shared<ExternalTensor>(padded);
    assert(external->shape().size() == 3 && external->shape()[2] == 3);
    assert(external->dtype().bits == 8);
    assert(external->to_cpu()->view().data == pixels.data());
    assert(std::get<std::shared_ptr<const Tensor>>(Value{external})->view().data == pixels.data());
    assert(Image::cast(external)->tensor()->view().data == pixels.data());

    const auto image = TensorImage(*padded, ImageFormat::RGB24);
    assert(image.width() == 2 && image.height() == 2);
    assert(image.row_stride() == 8 && image.buffer().data() == pixels.data());
    assert(TensorImage(*padded).format() == ImageFormat::RGB24);
    auto roundtrip = image.tensor();
    assert(roundtrip->view().data == pixels.data());
    assert(roundtrip->view().strides[0] == 8);
    assert(roundtrip->view().shape[2] == 3);

    auto cast_image = Image::cast(padded);
    assert(cast_image->width() == 2 && cast_image->height() == 2);
    auto cast_tensor = Tensor::cast(cast_image);
    assert(cast_tensor->view().data == pixels.data());
    assert(Tensor::cast(*cast_image)->view().strides[0] == 8);
    assert(Tensor::cast(padded)->view().data == pixels.data());
    rejects([&] { (void)Image::cast(std::shared_ptr<const Image>{}); });
    rejects([&] { (void)Image::cast(std::shared_ptr<const Tensor>{}); });
    rejects([&] { (void)Tensor::cast(std::shared_ptr<const Image>{}); });

    // Runtime Value casts are the same ownership-preserving API used by Dataset.
    auto image_value = cast_value(DataType::Image, Value{padded});
    const auto& value_image = std::get<std::shared_ptr<const Image>>(image_value);
    assert(value_image->width() == 2 && value_image->height() == 2);
    assert(value_image->format() == ImageFormat::RGB24);
    auto tensor_value = cast_value(DataType::Tensor, image_value);
    const auto& value_tensor = std::get<std::shared_ptr<const Tensor>>(tensor_value)->view();
    assert(value_tensor.data == pixels.data());
    assert(value_tensor.strides[0] == 8);
    assert(static_cast<const std::uint8_t*>(value_tensor.data)[8] == 7);
    // Extension values remain codec-owned; casting never guesses their type.
    auto opaque = cast_value(DataType::Tensor, Value{std::any{42}});
    assert(std::any_cast<int>(std::get<std::any>(opaque)) == 42);
    rejects([&] { (void)cast_value(DataType::Tensor, Value{std::shared_ptr<const Image>{}}); });

    // An Image created from an owned Tensor retains the exact Tensor object
    // even if the caller releases the original shared_ptr.
    auto temporary_tensor =
        Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3, 1});
    std::weak_ptr<const Tensor> retained = temporary_tensor;
    auto owned_image = Image::cast(temporary_tensor);
    auto owned_tensor = owned_image->tensor();
    owned_tensor.reset();
    temporary_tensor.reset();
    assert(!retained.expired());
    assert(owned_image->tensor()->view().data == pixels.data());

    // A managed DLPack export retains the pixels even after its originating
    // Tensor and Image are destroyed.
    DLManagedTensorVersioned* exported = nullptr;
    {
        auto value = TensorImage(*padded, ImageFormat::RGB24).tensor();
        exported = value->to_dlpack();
        assert(exported->version.major == DLPACK_MAJOR_VERSION);
        assert(exported->flags & DLPACK_FLAG_BITMASK_READ_ONLY);
    }
    assert(exported->dl_tensor.data == pixels.data());
    assert(static_cast<const std::uint8_t*>(exported->dl_tensor.data)[8] == 7);
    {
        auto adopted = Tensor::from_dlpack(exported); // Ownership transfer.
        auto copy = adopted;                          // Shallow ownership share, not pixel copy.
        assert(copy->view().data == pixels.data());
        exported = nullptr;
    }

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

    // GRAY8 has a single HW tensor.
    auto gray = TensorImage(2, 2, ImageFormat::GRAY8, Buffer::from_vector({16, 32, 64, 235}));
    auto g = gray.tensor();
    assert(g->view().ndim == 2 && g->view().shape[0] == 2 && g->view().shape[1] == 2);
    assert(g->view().data == gray.buffer().data());
    assert(TensorImage(*g).format() == ImageFormat::GRAY8);

    // A single tensor cannot represent the color planes of I420 or NV12.
    for (auto fmt : {ImageFormat::YUV420P, ImageFormat::NV12}) {
        rejects(
            [&] { (void)TensorImage(2, 2, fmt, Buffer::from_vector({16, 81, 235, 16, 90, 240})); });
    }

    rejects([&] { (void)TensorImage(*padded, ImageFormat::GRAY8); });
    rejects([&] {
        (void)TensorImage(*Tensor::from_buffer(Buffer::from_vector({1, 2, 3, 4}), u8, {4}));
    });
    rejects([&] { (void)TensorImage(*padded, ImageFormat::YUV420P); });
    rejects([&] { Tensor::from_buffer(pixels, {kDLUInt, 7, 1}, {2, 2}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{8, 3}); });
    rejects(
        [&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{20, 3, 1}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {2, 2, 3}, std::vector<std::int64_t>{}); });
    rejects([&] { Tensor::from_buffer(pixels, u8, {-1, 2}); });

    // CUDA pointers remain opaque: their metadata can be exchanged without
    // a CPU read or implicit staging copy.
    auto gpu_owner = std::make_shared<int>(1);
    auto cuda = Buffer::wrap(gpu_owner, reinterpret_cast<void*>(0x1000), 128,
                             DeviceSpec{.type = DeviceType::CUDA, .id = 0});
    rejects([&] {
        (void)Buffer::wrap(gpu_owner, reinterpret_cast<void*>(0x1000), 128,
                           DeviceSpec{DeviceType::Auto});
    });
    auto gpu = Tensor::from_buffer(cuda, u8, {4, 8});
    assert(gpu->view().device.device_type == kDLCUDA);
    assert(gpu->view().data == reinterpret_cast<void*>(0x1000));
    auto* gpu_export = gpu->to_dlpack();
    assert(gpu_export->dl_tensor.device.device_type == kDLCUDA);
    gpu_export->deleter(gpu_export);
    rejects([&] { (void)cuda.bytes(); });
    auto gpu_image = TensorImage(*gpu, ImageFormat::GRAY8);
    auto gpu_roundtrip = gpu_image.tensor();
    assert(gpu_roundtrip->view().device.device_type == kDLCUDA);
    assert(gpu_roundtrip->view().device.device_id == 0);
    assert(gpu_roundtrip->view().data == reinterpret_cast<void*>(0x1000));
    assert(gpu_roundtrip->view().shape[0] == 4 && gpu_roundtrip->view().shape[1] == 8);
    rejects([&] { (void)gpu_image.buffer().bytes(); });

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

    auto native_tensor = Tensor::from_buffer(Buffer::from_vector(Bytes(8)), {kDLInt, 32, 1}, {2});
    TensorSpec{.shape = std::vector<std::size_t>{2}, .dtype = DataType::Int32}.validate(
        *native_tensor);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{3}}.validate(*native_tensor); });
    auto scalar = Tensor::from_buffer(Buffer::from_vector(Bytes{42}), {kDLUInt, 8, 1}, {});
    TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*scalar);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*native_tensor); });
    assert(TensorSpec{.shape = std::vector<std::size_t>{}}.serialize().at("shape").empty());
    assert(!TensorSpec{}.serialize().contains("shape"));
    rejects([] { (void)TensorSpec::parse(nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[-1]})")); });
    rejects([] { (void)TensorSpec::parse(nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[1.5]})")); });
    auto empty_tensor = Tensor::from_buffer(Buffer::from_vector({}), {kDLUInt, 8, 1}, {0, 2});
    TensorSpec{.shape = std::vector<std::size_t>{0, 2}}.validate(*empty_tensor);
    rejects([&] { TensorSpec{.dtype = DataType::Float32}.validate(*native_tensor); });
}
