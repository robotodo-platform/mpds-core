// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace mpds {

enum class DeviceType { CPU, CUDA, WebGPU, Auto };

// Shared device identity for data placement. Auto leaves placement to the backend.
struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;
    bool operator==(const Device&) const = default;
};

} // namespace mpds
