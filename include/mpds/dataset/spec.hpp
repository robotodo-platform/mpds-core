#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <map>
#include <string>
#include <string_view>
#include <variant>

namespace mpds {

using DType = std::variant<DataType, TensorSpec, ImageSpec>;

// Column descriptions are keyed by name. Container details and runtime
// codec configuration do not belong in the Dataset schema.
struct DatasetSpec {
    DataType index = DataType::Fraction;
    std::map<std::string, DType> columns;

    void validate() const;
    std::string serialize() const;
    static DatasetSpec parse(std::string_view json);
};

} // namespace mpds
