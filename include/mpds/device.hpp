// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <string_view>

namespace mpds {

enum class DeviceType { CPU, CUDA, WebGPU, Auto };

// Shared device identity for data placement. Auto leaves placement to the backend.
struct DeviceSpec {
    DeviceType type = DeviceType::CPU;
    // Backend-local ordinal for now; device identity may evolve.
    int id = 0;

    static DeviceSpec parse(std::string_view value);
    std::string serialize() const;
    bool operator==(const DeviceSpec&) const = default;
};

} // namespace mpds
