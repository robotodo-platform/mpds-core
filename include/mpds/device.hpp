#pragma once

namespace mpds {

enum class DeviceType { CPU, CUDA, WebGPU };

// Shared device identity for storage and codec selection.
struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;
    bool operator==(const Device&) const = default;
};

} // namespace mpds
