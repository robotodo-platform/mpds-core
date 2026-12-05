// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/buffer.hpp"
#include <cstring>
#include <stdexcept>
#include <utility>

namespace mpds {
Buffer::Buffer(std::shared_ptr<const void> owner, const void* address, std::size_t length,
               DeviceSpec device, std::optional<CudaStream> stream)
    : owner_(std::move(owner)), address_(address), size_(length), device_(device),
      stream_(std::move(stream)) {
    if (device.type == DeviceType::Auto)
        throw std::invalid_argument("Buffer allocation requires a concrete device");
    if (device.id < 0 || (length && (!owner_ || !address_)))
        throw std::invalid_argument("nonempty Buffer requires an owner and address");
}

Buffer Buffer::wrap(std::shared_ptr<const void> owner, const void* address, std::size_t length,
                    DeviceSpec device, std::optional<CudaStream> stream) {
    return Buffer(std::move(owner), address, length, device, std::move(stream));
}

Buffer Buffer::from_vector(std::vector<std::uint8_t> bytes) {
    auto owner = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    return Buffer(owner, owner->data(), owner->size(), {});
}

Buffer Buffer::copy(std::span<const std::uint8_t> bytes) {
    return from_vector(std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
}

Buffer Buffer::slice(std::size_t start, std::size_t length) const {
    if (start > size_ || length > size_ - start)
        throw std::out_of_range("Buffer slice exceeds allocation");
    // Pointer arithmetic on device pointers is not portable; the offset is
    // only representable with a typed allocation-specific device adapter.
    if (device_.type != DeviceType::CPU)
        throw std::logic_error("device Buffer slicing needs a device adapter");
    const auto* first = static_cast<const std::uint8_t*>(address_);
    return Buffer(owner_, first ? first + start : nullptr, length, device_, stream_);
}

const std::uint8_t* Buffer::data() const {
    if (device_.type != DeviceType::CPU)
        throw std::logic_error("device Buffer has no CPU-accessible pointer");
    return static_cast<const std::uint8_t*>(address_);
}

std::span<const std::uint8_t> Buffer::bytes() const {
    return {data(), size_};
}
} // namespace mpds
