// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/scalar.hpp"
#include <cstddef>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mpds {

class Image;

// Storage-agnostic tensor interface. DLPack is the interoperable descriptor;
// implementations retain their own allocation and execution lifetimes.
class Tensor {
  public:
    virtual ~Tensor() = default;
    virtual std::span<const std::int64_t> shape() const noexcept = 0;
    virtual DLDataType dtype() const noexcept = 0;
    virtual const DLTensor& view() const noexcept = 0;
    virtual const std::optional<CudaStream>& stream() const noexcept = 0;
    // Export independently owned DLPack descriptor, caller invokes its deleter.
    virtual DLManagedTensorVersioned* to_dlpack() const = 0;
    DLManagedTensor* to_legacy_dlpack() const;

    std::shared_ptr<const Tensor> to_cpu() const;

    static std::shared_ptr<const Tensor>
    from_buffer(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
                std::optional<std::vector<std::int64_t>> strides = std::nullopt,
                std::size_t byte_offset = 0);
    static std::shared_ptr<const Tensor>
    from_dlpack(DLManagedTensorVersioned* handle, std::optional<CudaStream> stream = std::nullopt);
    // Take ownership and call the producer's deleter when released.
    static std::shared_ptr<const Tensor>
    from_dlpack(DLManagedTensor* handle, std::optional<CudaStream> stream = std::nullopt);

    static std::shared_ptr<const Tensor> cast(std::shared_ptr<const Tensor> tensor);
    static const Tensor& cast(const Tensor& tensor) noexcept;
    static std::shared_ptr<const Tensor> cast(const Image& image);
    static std::shared_ptr<const Tensor> cast(std::shared_ptr<const Image> image);
};

struct TensorSpec {
    static constexpr DataType type = DataType::Tensor;
    // Absent shape/dtype means unconstrained; [] means rank-zero tensor.
    std::optional<std::vector<std::size_t>> shape;
    std::optional<DataType> dtype;
    std::optional<Object> user_data;

    static TensorSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;
    void validate(const Tensor& tensor) const;
    bool operator==(const TensorSpec&) const = default;
};

} // namespace mpds
