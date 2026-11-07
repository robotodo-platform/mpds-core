#pragma once

#include "mpds/datatypes/buffer.hpp"
#include <dlpack/dlpack.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mpds {

// Shallow, ownership-preserving DLPack view; no tensor execution machinery.
// DLPack strides are in elements (unlike NumPy byte strides).
class Tensor {
  public:
    Tensor(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
           std::vector<std::int64_t> strides = {}, std::size_t byte_offset = 0);
    static Tensor from_dlpack(DLManagedTensorVersioned* handle,
                              std::optional<CudaStream> stream = {}); // Adopts ownership.
    DLManagedTensorVersioned* to_dlpack() const; // Caller owns exported handle.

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
