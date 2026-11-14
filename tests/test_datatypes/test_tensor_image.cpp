#include "mpds/datatypes/buffer.hpp"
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
} // namespace

void test_main(int, char**) {
    const DLDataType u8{kDLUInt, 8, 1};
    auto pixels =
        Buffer::from_vector({1, 2, 3, 4, 5, 6, 0xee, 0xee, 7, 8, 9, 10, 11, 12, 0xee, 0xee});
    Tensor padded(pixels, u8, {2, 2, 3}, {8, 3, 1});
    const auto& view = padded.view();
    assert(view.device.device_type == kDLCPU && view.device.device_id == 0);
    assert(view.dtype.code == kDLUInt && view.dtype.bits == 8);
    assert(view.ndim == 3 && view.shape[0] == 2 && view.shape[1] == 2 && view.shape[2] == 3);
    assert(view.strides[0] == 8 && view.strides[1] == 3 && view.strides[2] == 1);
    assert(view.data == pixels.data());
    assert(view.byte_offset == 0);
    assert(padded.to_cpu().view().data == view.data); // CPU view is zero-copy.

    const auto image = TensorImage(padded, PixelFormat::RGB24);
    assert(image.width() == 2 && image.height() == 2);
    assert(image.row_stride() == 8 && image.buffer().data() == pixels.data());
    auto roundtrip = image.tensor();
    assert(roundtrip.view().data == pixels.data());
    assert(roundtrip.view().strides[0] == 8);
    assert(roundtrip.view().shape[2] == 3);

    // A managed DLPack export retains the pixels even after its originating
    // Tensor and Image are destroyed.
    DLManagedTensorVersioned* exported = nullptr;
    {
        auto value = TensorImage(padded, PixelFormat::RGB24).tensor();
        exported = value.to_dlpack();
        assert(exported->version.major == DLPACK_MAJOR_VERSION);
        assert(exported->flags & DLPACK_FLAG_BITMASK_READ_ONLY);
    }
    assert(exported->dl_tensor.data == pixels.data());
    assert(static_cast<const std::uint8_t*>(exported->dl_tensor.data)[8] == 7);
    {
        auto adopted = Tensor::from_dlpack(exported); // Ownership transfer.
        auto copy = adopted;                          // Shallow ownership share, not pixel copy.
        assert(copy.view().data == pixels.data());
        exported = nullptr;
    }

    std::weak_ptr<Bytes> released;
    DLManagedTensorVersioned* lifetime = nullptr;
    {
        auto owner = std::make_shared<Bytes>(Bytes{2, 4, 6, 8});
        released = owner;
        Tensor temporary(Buffer::wrap(owner, owner->data(), owner->size()), u8, {4});
        lifetime = temporary.to_dlpack();
    }
    assert(!released.expired());
    assert(static_cast<std::uint8_t*>(lifetime->dl_tensor.data)[2] == 6);
    lifetime->deleter(lifetime);
    assert(released.expired());

    // GRAY8 has a single HW tensor.
    auto gray = TensorImage(2, 2, PixelFormat::GRAY8, Buffer::from_vector({16, 32, 64, 235}));
    auto g = gray.tensor();
    assert(g.view().ndim == 2 && g.view().shape[0] == 2 && g.view().shape[1] == 2);
    assert(g.view().data == gray.buffer().data());

    // A single tensor cannot represent the color planes of I420 or NV12.
    for (auto fmt : {PixelFormat::YUV420P, PixelFormat::NV12}) {
        rejects(
            [&] { (void)TensorImage(2, 2, fmt, Buffer::from_vector({16, 81, 235, 16, 90, 240})); });
    }

    rejects([&] { (void)TensorImage(padded, PixelFormat::GRAY8); });
    rejects([&] { (void)TensorImage(padded, PixelFormat::YUV420P); });
    rejects([&] { Tensor(pixels, {kDLUInt, 7, 1}, {2, 2}); });
    rejects([&] { Tensor(pixels, u8, {2, 2, 3}, {8, 3}); });
    rejects([&] { Tensor(pixels, u8, {2, 2, 3}, {20, 3, 1}); });
    rejects([&] { Tensor(pixels, u8, {-1, 2}); });

    // CUDA pointers remain opaque: their metadata can be exchanged without
    // a CPU read or implicit staging copy.
    auto gpu_owner = std::make_shared<int>(1);
    auto cuda = Buffer::wrap(gpu_owner, reinterpret_cast<void*>(0x1000), 128,
                             Device{.type = DeviceType::CUDA, .index = 0});
    Tensor gpu(cuda, u8, {4, 8});
    assert(gpu.view().device.device_type == kDLCUDA);
    assert(gpu.view().data == reinterpret_cast<void*>(0x1000));
    auto* gpu_export = gpu.to_dlpack();
    assert(gpu_export->dl_tensor.device.device_type == kDLCUDA);
    gpu_export->deleter(gpu_export);
    rejects([&] { (void)cuda.bytes(); });
    rejects([&] { (void)gpu.to_cpu(); }); // Fake pointer is not a CUDA allocation.
    auto gpu_image = TensorImage(gpu, PixelFormat::GRAY8);
    auto gpu_roundtrip = gpu_image.tensor();
    assert(gpu_roundtrip.view().device.device_type == kDLCUDA);
    assert(gpu_roundtrip.view().device.device_id == 0);
    assert(gpu_roundtrip.view().data == reinterpret_cast<void*>(0x1000));
    assert(gpu_roundtrip.view().shape[0] == 4 && gpu_roundtrip.view().shape[1] == 8);
    rejects([&] { (void)gpu_image.buffer().bytes(); });
}
