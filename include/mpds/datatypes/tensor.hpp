#pragma once

#include "mpds/datatypes/buffer.hpp"
#include <cstddef>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <jsoncons/json.hpp>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace mpds {

// Canonical logical datatype identities.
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
    Tensor,
    Image,
};

DataType parse_data_type(std::string_view);
std::string_view data_type_name(DataType);
std::vector<std::size_t> parse_shape(const jsoncons::ojson&);
jsoncons::ojson serialize_shape(const std::vector<std::size_t>&);

struct CommonDataSpec {
    DataType type = DataType::Fraction;
    std::optional<jsoncons::ojson> user_data;

    static CommonDataSpec parse(const jsoncons::ojson&);
    jsoncons::ojson serialize() const;
    void validate() const;

    bool operator==(const CommonDataSpec&) const = default;
};

// Give specialized aggregate specs a fixed default type while preserving
// named-field initialization for their optional constraints.
namespace detail {
template <DataType Type> struct FixedDataSpec : CommonDataSpec {
    FixedDataSpec() {
        type = Type;
    }

    bool operator==(const FixedDataSpec&) const = default;
};
} // namespace detail

struct ScalarSpec : CommonDataSpec {
    static ScalarSpec parse(const jsoncons::ojson&);
    jsoncons::ojson serialize() const;
    void validate() const;

    bool operator==(const ScalarSpec&) const = default;
};

class Tensor;

struct TensorSpec : detail::FixedDataSpec<DataType::Tensor> {
    // Empty shape and missing dtype mean an unconstrained tensor shape/type.
    std::vector<std::size_t> shape;
    std::optional<DataType> dtype;

    static TensorSpec parse(const jsoncons::ojson&);
    jsoncons::ojson serialize() const;
    void validate() const;
    void validate(const Tensor& tensor) const;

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
