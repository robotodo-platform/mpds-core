#pragma once

#include "mpds/datatypes/buffer.hpp"
#include <cstddef>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <memory>
#include <optional>
#include <vector>

namespace mpds {

// Logical types used by tensor element and Dataset column descriptions.
enum class DataType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Fraction,
    String,
    Bytes,
    Object,
};

struct TensorSpec {
    std::vector<std::size_t> shape;
    DataType dtype;

    bool operator==(const TensorSpec&) const = default;
};

// Shallow, ownership-preserving DLPack view; no tensor execution machinery.
// DLPack strides are in elements (unlike NumPy byte strides).
class Tensor {
  public:
    Tensor(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
           std::vector<std::int64_t> strides = {}, std::size_t byte_offset = 0);
    static Tensor from_dlpack(DLManagedTensorVersioned* handle,
                              std::optional<CudaStream> stream = {}); // Adopts ownership.
    DLManagedTensorVersioned* to_dlpack() const; // Caller owns exported handle.
    Tensor to_cpu() const; // Zero-copy on CPU; copies and synchronizes CUDA storage.

    const DLTensor& view() const noexcept {
        return managed_->dl_tensor;
    }

    const std::optional<CudaStream>& stream() const noexcept {
        return stream_;
    }

  private:
    explicit Tensor(std::shared_ptr<DLManagedTensorVersioned> managed,
                    std::optional<CudaStream> stream = {});
    std::shared_ptr<DLManagedTensorVersioned> managed_;
    std::optional<CudaStream> stream_;
};

} // namespace mpds
