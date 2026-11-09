#pragma once

namespace mpds {

// Primitive logical types. Composite descriptors live in DType.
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
    Object, // Structured JSON-compatible value (not a scalar)
};

} // namespace mpds
