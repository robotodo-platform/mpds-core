// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/buffer.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace mpds {
Buffer::Buffer(std::shared_ptr<const void> owner, const void* address, std::size_t length,
               DeviceSpec device)
    : owner_(std::move(owner)), address_(address), size_(length), device_(device) {
    if (device.type == DeviceType::Auto)
        throw std::invalid_argument("Buffer allocation requires a concrete device");
    if (device.id < 0 || (device.type == DeviceType::CPU && device.id != 0))
        throw std::invalid_argument("invalid Buffer device index");
    if (length && (!owner_ || !address_))
        throw std::invalid_argument("nonempty Buffer requires an owner and address");
}

Buffer Buffer::wrap(std::shared_ptr<const void> owner, const void* address, std::size_t length,
                    DeviceSpec device) {
    return Buffer(std::move(owner), address, length, device);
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
    return Buffer(owner_, first ? first + start : nullptr, length, device_);
}

bool Buffer::operator==(const Buffer& other) const {
    if (device_ != other.device_ || size_ != other.size_)
        return false;
    if (!size_)
        return true;
    if (device_.type != DeviceType::CPU)
        throw std::logic_error("cannot compare opaque device Buffer contents");
    const auto lhs = bytes();
    const auto rhs = other.bytes();
    return std::equal(lhs.begin(), lhs.end(), rhs.begin());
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
