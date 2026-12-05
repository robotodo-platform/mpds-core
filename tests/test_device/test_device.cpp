// SPDX-License-Identifier: Apache-2.0
#include "mpds/device.hpp"

#include <cassert>
#include <stdexcept>

using namespace mpds;

void test_main(int, char**) {
    struct Case {
        const char* input;
        DeviceSpec expected;
        const char* canonical;
    };
    for (const auto& test : {
             Case{"cpu", {DeviceType::CPU, 0}, "cpu"},
             Case{"cpu:0", {DeviceType::CPU, 0}, "cpu"},
             Case{"cuda", {DeviceType::CUDA, 0}, "cuda:0"},
             Case{"cuda:1", {DeviceType::CUDA, 1}, "cuda:1"},
             Case{"webgpu:2", {DeviceType::WebGPU, 2}, "webgpu:2"},
             Case{"auto", {DeviceType::Auto, 0}, "auto"},
         }) {
        const auto device = DeviceSpec::parse(test.input);
        assert(device == test.expected);
        assert(device.serialize() == test.canonical);
        assert(DeviceSpec::parse(device.serialize()) == device);
    }
    for (const auto* input : {"", "unknown", "cuda:", "cuda:-1", "cuda:+1", "cuda:abc",
                              "cuda:1:2", "cuda:9999999999999999999", "cpu:1", "auto:1"}) {
        bool rejected = false;
        try {
            DeviceSpec::parse(input);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
}
