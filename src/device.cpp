// SPDX-License-Identifier: Apache-2.0
#include "mpds/device.hpp"

#include <charconv>
#include <stdexcept>

namespace mpds {

DeviceSpec DeviceSpec::parse(std::string_view value) {
    const auto separator = value.find(':');
    const auto name = value.substr(0, separator);
    DeviceSpec result;
    if (name == "cpu")
        result.type = DeviceType::CPU;
    else if (name == "cuda")
        result.type = DeviceType::CUDA;
    else if (name == "webgpu")
        result.type = DeviceType::WebGPU;
    else if (name == "auto")
        result.type = DeviceType::Auto;
    else
        throw std::invalid_argument("unknown device type");

    if (separator != std::string_view::npos) {
        const auto id = value.substr(separator + 1);
        if (id.empty() || id.front() < '0' || id.front() > '9')
            throw std::invalid_argument("invalid device id");
        const auto [end, error] = std::from_chars(id.data(), id.data() + id.size(), result.id);
        if (error != std::errc{} || end != id.data() + id.size())
            throw std::invalid_argument("invalid device id");
    }
    if ((result.type == DeviceType::CPU || result.type == DeviceType::Auto) && result.id != 0)
        throw std::invalid_argument("device type requires id 0");
    return result;
}

std::string DeviceSpec::serialize() const {
    if (id < 0)
        throw std::invalid_argument("invalid device id");
    switch (type) {
    case DeviceType::CPU:
    case DeviceType::Auto:
        if (id != 0)
            throw std::invalid_argument("device type requires id 0");
        return type == DeviceType::CPU ? "cpu" : "auto";
    case DeviceType::CUDA:
        return "cuda:" + std::to_string(id);
    case DeviceType::WebGPU:
        return "webgpu:" + std::to_string(id);
    }
    throw std::invalid_argument("unknown device type");
}

} // namespace mpds
