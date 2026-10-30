#include "mpds/datatypes/tensor.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mpds {
namespace {
std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("Tensor size overflow");
    return a * b;
}

std::size_t parse_itemsize(std::string_view dtype) {
    if (dtype.size() < 3 ||
        (dtype[0] != '<' && dtype[0] != '>' && dtype[0] != '|' && dtype[0] != '='))
        throw std::invalid_argument("Tensor requires NumPy dtype.str descriptor");
    const auto kind = dtype[1];
    if (std::string_view("biufcSUmM").find(kind) == std::string_view::npos)
        throw std::invalid_argument("unsupported Tensor dtype kind");
    std::size_t i = 2, count = 0;
    for (; i < dtype.size() && dtype[i] >= '0' && dtype[i] <= '9'; ++i) {
        if (count > (std::numeric_limits<std::size_t>::max() - (dtype[i] - '0')) / 10)
            throw std::overflow_error("Tensor dtype size overflow");
        count = count * 10 + (dtype[i] - '0');
    }
    if (!count)
        throw std::invalid_argument("Tensor dtype itemsize must be positive");
    if (kind == 'm' || kind == 'M') {
        if (count != 8 ||
            (i < dtype.size() && (dtype[i] != '[' || dtype.back() != ']' || i + 2 >= dtype.size())))
            throw std::invalid_argument("invalid datetime/timedelta dtype");
    } else if (i != dtype.size())
        throw std::invalid_argument("invalid Tensor dtype descriptor");
    if (kind == 'b' && count != 1)
        throw std::invalid_argument("invalid bool dtype");
    // NumPy dtype.str records U<N> in codepoints, stored as 4-byte UTF-32.
    return kind == 'U' ? multiply(count, 4) : count;
}
} // namespace

Tensor::Tensor(Buffer storage, std::string dtype, std::vector<std::size_t> shape,
               std::vector<std::ptrdiff_t> strides, std::size_t offset)
    : storage_(std::move(storage)), dtype_(std::move(dtype)), shape_(std::move(shape)),
      strides_(std::move(strides)), offset_(offset), itemsize_(parse_itemsize(dtype_)) {
    elements_ = 1;
    for (auto dim : shape_)
        elements_ = multiply(elements_, dim);
    bytes_ = multiply(elements_, itemsize_);
    if (strides_.empty() && !shape_.empty()) {
        strides_.resize(shape_.size());
        std::size_t stride = itemsize_;
        for (std::size_t i = shape_.size(); i-- > 0;) {
            if (stride > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error("Tensor stride overflow");
            strides_[i] = static_cast<std::ptrdiff_t>(stride);
            stride = multiply(stride, shape_[i]);
        }
    }
    validate();
}

Tensor::Tensor(std::string dtype, std::vector<std::size_t> shape, std::vector<std::uint8_t> data)
    : Tensor(Buffer::from_vector(std::move(data)), std::move(dtype), std::move(shape)) {
    if (bytes_ != storage_.size())
        throw std::invalid_argument("Tensor payload size does not match shape and dtype");
}

void Tensor::validate() const {
    if (strides_.size() != shape_.size())
        throw std::invalid_argument("Tensor rank/stride mismatch");
    if (offset_ > storage_.size())
        throw std::out_of_range("Tensor offset outside buffer");
    if (!elements_)
        return;
    __int128 low = offset_, high = offset_;
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        const __int128 delta = static_cast<__int128>(shape_[i] - 1) * strides_[i];
        if (delta < 0)
            low += delta;
        else
            high += delta;
    }
    if (low < 0 || high + itemsize_ > storage_.size())
        throw std::out_of_range("Tensor view exceeds its buffer");
}

bool Tensor::is_contiguous() const noexcept {
    if (elements_ == 0)
        return true;
    std::size_t stride = itemsize_;
    for (std::size_t i = shape_.size(); i-- > 0;) {
        if (shape_[i] > 1 && (stride > static_cast<std::size_t>(PTRDIFF_MAX) ||
                              strides_[i] != static_cast<std::ptrdiff_t>(stride)))
            return false;
        if (shape_[i] && stride > SIZE_MAX / shape_[i])
            return false;
        stride *= shape_[i];
    }
    return true;
}

const std::uint8_t* Tensor::data() const {
    const auto* begin = storage_.data();
    return begin ? begin + offset_ : nullptr;
}

std::span<const std::uint8_t> Tensor::contiguous_bytes() const {
    if (!is_contiguous())
        throw std::logic_error("Tensor is not C-contiguous");
    return {data(), bytes_};
}

Tensor Tensor::select(std::size_t axis, std::size_t index) const {
    if (axis >= shape_.size() || index >= shape_[axis])
        throw std::out_of_range("Tensor index out of range");
    const __int128 shifted =
        static_cast<__int128>(offset_) + static_cast<__int128>(index) * strides_[axis];
    if (shifted < 0 || shifted > storage_.size())
        throw std::out_of_range("Tensor index outside buffer");
    auto shape = shape_;
    auto strides = strides_;
    shape.erase(shape.begin() + axis);
    strides.erase(strides.begin() + axis);
    return Tensor(storage_, dtype_, std::move(shape), std::move(strides),
                  static_cast<std::size_t>(shifted));
}

Tensor Tensor::transpose(std::span<const std::size_t> permutation) const {
    if (permutation.size() != shape_.size())
        throw std::invalid_argument("invalid permutation rank");
    std::vector<bool> used(shape_.size(), false);
    std::vector<std::size_t> shape;
    std::vector<std::ptrdiff_t> strides;
    for (auto axis : permutation) {
        if (axis >= shape_.size() || used[axis])
            throw std::invalid_argument("invalid permutation");
        used[axis] = true;
        shape.push_back(shape_[axis]);
        strides.push_back(strides_[axis]);
    }
    return Tensor(storage_, dtype_, std::move(shape), std::move(strides), offset_);
}

Tensor Tensor::clone() const {
    if (device().type != DeviceType::CPU)
        throw std::logic_error("Tensor clone requires a device copy adapter");
    std::vector<std::uint8_t> result(bytes_);
    if (is_contiguous()) {
        if (bytes_)
            std::memcpy(result.data(), data(), bytes_);
    } else if (elements_) {
        std::vector<std::size_t> indices(shape_.size());
        for (std::size_t elem = 0; elem < elements_; ++elem) {
            __int128 pos = offset_;
            for (std::size_t axis = 0; axis < shape_.size(); ++axis)
                pos += static_cast<__int128>(indices[axis]) * strides_[axis];
            std::memcpy(result.data() + elem * itemsize_,
                        storage_.data() + static_cast<std::size_t>(pos), itemsize_);
            for (std::size_t axis = shape_.size(); axis-- > 0;) {
                if (++indices[axis] < shape_[axis])
                    break;
                indices[axis] = 0;
            }
        }
    }
    return Tensor(dtype_, shape_, std::move(result));
}

bool Tensor::operator==(const Tensor& other) const {
    if (dtype_ != other.dtype_ || shape_ != other.shape_)
        return false;
    if (device().type != DeviceType::CPU || other.device().type != DeviceType::CPU)
        return storage_.owner() == other.storage_.owner() && offset_ == other.offset_ &&
               strides_ == other.strides_;
    if (elements_ == 0)
        return true;
    if (is_contiguous() && other.is_contiguous())
        return std::memcmp(data(), other.data(), bytes_) == 0;
    const auto* lhs = storage_.data();
    const auto* rhs = other.storage_.data();
    std::vector<std::size_t> indices(shape_.size());
    for (std::size_t element = 0; element < elements_; ++element) {
        __int128 a = offset_, b = other.offset_;
        for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
            a += static_cast<__int128>(indices[axis]) * strides_[axis];
            b += static_cast<__int128>(indices[axis]) * other.strides_[axis];
        }
        if (std::memcmp(lhs + static_cast<std::size_t>(a), rhs + static_cast<std::size_t>(b),
                        itemsize_) != 0)
            return false;
        for (std::size_t axis = shape_.size(); axis-- > 0;) {
            if (++indices[axis] < shape_[axis])
                break;
            indices[axis] = 0;
        }
    }
    return true;
}
} // namespace mpds
