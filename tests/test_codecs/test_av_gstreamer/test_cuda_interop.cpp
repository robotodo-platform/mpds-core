// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/dataset.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace mpds;

namespace {
void cuda_check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* description = nullptr;
        cuGetErrorString(status, &description);
        throw std::runtime_error(description ? description : "CUDA driver failure");
    }
}

struct CudaAllocation {
    CUdeviceptr pointer = 0;
    CUcontext context = nullptr;
    CUdevice device = 0;

    ~CudaAllocation() {
        if (pointer) {
            CUcontext previous = nullptr;
            cuCtxGetCurrent(&previous);
            cuCtxSetCurrent(context);
            cuMemFree(pointer);
            cuCtxSetCurrent(previous);
        }
        if (context)
            cuDevicePrimaryCtxRelease(device);
    }
};

std::shared_ptr<const Image> cuda_image(int brightness) {
    constexpr std::uint32_t width = 320, height = 180;
    auto gpu = std::make_shared<CudaAllocation>();
    cuda_check(cuDeviceGet(&gpu->device, 0));
    cuda_check(cuDevicePrimaryCtxRetain(&gpu->context, gpu->device));
    CUcontext previous = nullptr;
    cuda_check(cuCtxGetCurrent(&previous));
    cuda_check(cuCtxSetCurrent(gpu->context));
    std::size_t pitch = 0;
    cuda_check(cuMemAllocPitch(&gpu->pointer, &pitch, width * 3, height, 4));
    const std::vector<std::uint8_t> source(width * height * 3,
                                           static_cast<std::uint8_t>(brightness));
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = source.data();
    copy.srcPitch = width * 3;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = gpu->pointer;
    copy.dstPitch = pitch;
    copy.WidthInBytes = width * 3;
    copy.Height = height;
    cuda_check(cuMemcpy2D(&copy));
    cuda_check(cuCtxSetCurrent(previous));

    auto tensor = Tensor::from_buffer(Buffer::wrap(gpu, reinterpret_cast<void*>(gpu->pointer),
                               pitch * (height - 1) + width * 3, {DeviceType::CUDA, 0}),
                  {kDLUInt, 8, 1}, {height, width, 3}, std::vector<std::int64_t>{static_cast<std::int64_t>(pitch), 3, 1});
    return std::make_shared<TensorImage>(*tensor, ImageFormat::RGB24);
}

std::shared_ptr<const Image> cpu_image(int brightness) {
    constexpr std::uint32_t width = 320, height = 180;
    return std::make_shared<TensorImage>(
        width, height, ImageFormat::RGB24,
        Buffer::from_vector(
            std::vector<std::uint8_t>(width * height * 3, static_cast<std::uint8_t>(brightness))));
}

void assert_cuda_pixels(const Tensor& tensor, int expected) {
    const auto& view = tensor.view();
    if (view.device.device_type != kDLCUDA || view.device.device_id != 0 || view.ndim != 3 ||
        view.dtype.bits != 8 || view.shape[0] != 180 || view.shape[1] != 320 || view.shape[2] != 3)
        throw std::runtime_error("NVDEC output is not CUDA RGB24");
    std::uint8_t sample[3]{};
    const auto pointer =
        static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(view.data) + view.byte_offset);
    CUcontext context = nullptr;
    CUdevice device = 0;
    cuda_check(cuDeviceGet(&device, 0));
    cuda_check(cuDevicePrimaryCtxRetain(&context, device));
    CUcontext previous = nullptr;
    cuda_check(cuCtxGetCurrent(&previous));
    cuda_check(cuCtxSetCurrent(context));
    cuda_check(cuMemcpyDtoH(sample, pointer, sizeof(sample)));
    cuda_check(cuCtxSetCurrent(previous));
    cuda_check(cuDevicePrimaryCtxRelease(device));
    for (const auto value : sample)
        if (std::abs(static_cast<int>(value) - expected) >= 28)
            throw std::runtime_error("NVDEC CUDA pixel mismatch");
}
} // namespace

void test_main(int, char**) {
    cuda_check(cuInit(0));
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.v2().columns.emplace("camera",
                                     ImageSpec{.shape = std::vector<std::size_t>{180, 320, 3},
                                               .format = ImageFormat::RGB24});
    create.column_options["camera"].encoder = "gstreamer:nvh264enc";
    create.column_options["camera"].encoder_options = {{"bframes", "0"}};
    create.column_options["camera"].device = Device{.type = DeviceType::CUDA, .index = 0};

    auto writer = Dataset::create(file, std::move(create)).get();
    for (int i = 0; i < 6; ++i) {
        auto image = i % 2 == 0 ? cpu_image(40 + i * 20) : cuda_image(40 + i * 20);
        writer->write(Timestamp(i, 25), {{"camera", std::move(image)}}).get();
    }
    writer->close().get();

    OpenOptions open;
    open.column_options["camera"].decoder = "gstreamer:nvh264dec";
    open.column_options["camera"].device = Device{.type = DeviceType::CUDA, .index = 0};
    auto reader = Dataset::open(file, std::move(open)).get();
    auto first =
        std::get<std::shared_ptr<const Image>>(reader->read(Timestamp(1, 25)).get().at("camera"))
            ->tensor();
    assert_cuda_pixels(*first, 60);
    auto last =
        std::get<std::shared_ptr<const Image>>(reader->read(Timestamp(5, 25)).get().at("camera"))
            ->tensor();
    reader->close().get();
    // The returned DLPack tensor keeps the decoder allocation alive.
    assert_cuda_pixels(*first, 60);
    assert_cuda_pixels(*last, 140);
}
