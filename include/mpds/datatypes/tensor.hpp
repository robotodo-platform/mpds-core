// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/scalar.hpp"
#include <cstddef>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <vector>

namespace mpds {

enum class TensorDTypeCode : std::uint8_t {
    Int,
    UInt,
    Float,
    OpaqueHandle,
    BFloat,
    Complex,
    Bool,
};

// Tensor element type, independent of any interchange protocol.
struct TensorDType {
    TensorDTypeCode code;
    std::uint8_t bits;
    std::uint16_t lanes = 1;

    bool operator==(const TensorDType&) const = default;
};

// Tensor interface with DLPack as its interoperable descriptor. Storage may
// reside on any supported DLPack device; implementations retain its lifetime.
class Tensor {
  public:
    virtual ~Tensor() = default;
    virtual std::span<const std::int64_t> shape() const noexcept = 0;
    virtual TensorDType dtype() const noexcept = 0;

    // Shallow alias by default. Deep copies and cross-device transfers are not
    // implemented in v1a0.
    std::shared_ptr<const Tensor> copy(std::optional<DeviceSpec> device = std::nullopt,
                                       bool deep = false) const;
    // Host Buffer view; requires CPU-resident tensor storage.
    Buffer to_buffer() const;

    // Export independently owned DLPack descriptor, caller invokes its deleter.
    virtual DLManagedTensorVersioned* to_dlpack() const = 0;
    virtual DLManagedTensor* to_dlpack_legacy() const;

    static std::shared_ptr<const Tensor>
    from_buffer(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                std::optional<std::vector<std::int64_t>> strides = std::nullopt,
                std::size_t byte_offset = 0);
    // Take ownership and call the producer's deleter when released.
    static std::shared_ptr<const Tensor> from_dlpack(DLManagedTensorVersioned* handle);
    static std::shared_ptr<const Tensor> from_dlpack(DLManagedTensor* handle);
};

struct TensorSpec {
    static constexpr DataType type = DataType::Tensor;
    // Absent shape/dtype means unconstrained; [] means rank-zero tensor.
    std::optional<std::vector<std::size_t>> shape;
    std::optional<DataType> dtype;

    static TensorSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;
    void validate(const Tensor& tensor) const;
    bool operator==(const TensorSpec&) const = default;
};

} // namespace mpds
