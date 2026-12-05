// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/device.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mpds {

using Bytes = std::vector<std::uint8_t>;

// Backend-owned execution state for an asynchronous CUDA allocation.
// Not a DLPack descriptor field or a public stream-selection option.
struct CudaStream {
    std::uintptr_t context = 0;
    std::uintptr_t handle = 0;
    std::shared_ptr<const void> owner;
};

// Read-only reference-counted storage. Its owner controls allocation lifetime
// (MP4 sample, codec frame, external allocation, etc.); copying never copies bytes.
// For non-CPU devices, address is opaque and host access is disallowed.
class Buffer {
  public:
    Buffer() = default;
    static Buffer from_vector(std::vector<std::uint8_t> bytes);
    static Buffer copy(std::span<const std::uint8_t> bytes);
    static Buffer wrap(std::shared_ptr<const void> owner, const void* address, std::size_t length,
                       DeviceSpec device = {}, std::optional<CudaStream> stream = {});

    Buffer slice(std::size_t start, std::size_t length) const;
    std::span<const std::uint8_t> bytes() const;
    const std::uint8_t* data() const;

    // Opaque pointer for external device-memory interchange; never dereference
    // this address without the device's own mapping/synchronization API.
    const void* opaque_address() const noexcept {
        return address_;
    }

    std::size_t size() const noexcept {
        return size_;
    }

    DeviceSpec device() const noexcept {
        return device_;
    }

    const std::optional<CudaStream>& stream() const noexcept {
        return stream_;
    }

    bool empty() const noexcept {
        return size_ == 0;
    }

    const std::shared_ptr<const void>& owner() const noexcept {
        return owner_;
    }

  private:
    Buffer(std::shared_ptr<const void> owner, const void* address, std::size_t length,
           DeviceSpec device, std::optional<CudaStream> stream = {});
    std::shared_ptr<const void> owner_;
    const void* address_ = nullptr;
    std::size_t size_ = 0;
    DeviceSpec device_{};
    std::optional<CudaStream> stream_;
};

} // namespace mpds
