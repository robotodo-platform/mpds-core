// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace mpds {

enum class DeviceType { CPU, CUDA, WebGPU, Auto };

// Shared device identity. Auto is for codec selection only, not physical memory.
struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;
    bool operator==(const Device&) const = default;
};

} // namespace mpds
