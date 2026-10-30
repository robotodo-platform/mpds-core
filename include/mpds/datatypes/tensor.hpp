#pragma once

#include "mpds/datatypes/buffer.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace mpds {

// Immutable, shallow-copyable n-dimensional view. `dtype` uses NumPy dtype.str
// (including endianness), and strides are signed BYTE strides. Broadcast and
// reversed views are representable; all views retain the owner of their buffer.
class Tensor {
  public:
    Tensor(Buffer storage, std::string dtype, std::vector<std::size_t> shape,
           std::vector<std::ptrdiff_t> strides = {}, std::size_t offset = 0);
    Tensor(std::string dtype, std::vector<std::size_t> shape, std::vector<std::uint8_t> owned_data);

    const std::string& dtype() const noexcept {
        return dtype_;
    }

    const std::vector<std::size_t>& shape() const noexcept {
        return shape_;
    }

    const std::vector<std::ptrdiff_t>& strides() const noexcept {
        return strides_;
    }

    const Buffer& storage() const noexcept {
        return storage_;
    }

    std::size_t offset() const noexcept {
        return offset_;
    }

    Device device() const noexcept {
        return storage_.device();
    }

    std::size_t itemsize() const noexcept {
        return itemsize_;
    }

    std::size_t numel() const noexcept {
        return elements_;
    }

    std::size_t nbytes() const noexcept {
        return bytes_;
    }

    bool is_contiguous() const noexcept;
    const std::uint8_t* data() const; // First logical element, CPU only
    std::span<const std::uint8_t> contiguous_bytes() const;

    Tensor select(std::size_t axis, std::size_t index) const;
    Tensor transpose(std::span<const std::size_t> permutation) const;
    Tensor clone() const; // Explicit copy to C-contiguous CPU storage
    bool operator==(const Tensor& other) const;

  private:
    void validate() const;
    Buffer storage_;
    std::string dtype_;
    std::vector<std::size_t> shape_;
    std::vector<std::ptrdiff_t> strides_;
    std::size_t offset_ = 0;
    std::size_t itemsize_ = 0;
    std::size_t elements_ = 0;
    std::size_t bytes_ = 0;
};

} // namespace mpds
