// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset/spec.hpp"
#include "mpds/errors.hpp"
#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace mpds {
namespace {

using Json = nlohmann::ordered_json;

const Json& field(const Json& object, const char* key) {
    if (!object.is_object() || !object.contains(key))
        throw std::invalid_argument(std::string("missing MPDS field: ") + key);
    return object.at(key);
}

std::string string_field(const Json& object, const char* key) {
    const auto& value = field(object, key);
    if (!value.is_string())
        throw std::invalid_argument(std::string("invalid MPDS field: ") + key +
                                    " (expected string, got " + value.type_name() + ")");
    return value.get<std::string>();
}

Json encode_dtype(const DataSpec& spec) {
    return std::visit([](const auto& type) { return type.serialize(); }, spec);
}

DataSpec decode_dtype(const Json& value) {
    const auto type = parse_data_type(string_field(value, "type"));
    if (type == DataType::Image)
        return ImageSpec::parse(value);
    if (type == DataType::Tensor)
        return TensorSpec::parse(value);
    return ScalarSpec::parse(value);
}

namespace legacy {

ImageSpec legacy_image_spec(const Json& feature) {
    ImageSpec image;
    if (feature.contains("image.mode")) {
        const auto mode = string_field(feature, "image.mode");
        if (mode == "RGB")
            image.format = ImageFormat::RGB24;
        else if (mode == "L")
            image.format = ImageFormat::GRAY8;
        else
            throw UnsupportedError("unsupported legacy MPDS image mode: " + mode);
    }
    return image;
}

DatasetSpec _parse_v1(const Object& fields) {
    const auto& features = field(fields, "features");
    if (!features.is_object())
        throw std::invalid_argument("legacy MPDS features must be an object: " +
                                    std::string(features.type_name()));
    DatasetSpec result;
    std::unordered_set<std::size_t> assigned;
    for (const auto& entry : features.items()) {
        const auto name = std::string(entry.key());
        const auto& feature = entry.value();
        const auto type = string_field(feature, "type");
        const auto& index_value = field(feature, "index");
        if (!index_value.is_number_integer() ||
            (!index_value.is_number_unsigned() && index_value.get<std::int64_t>() < 0))
            throw std::invalid_argument(
                "legacy MPDS track index must be a nonnegative integer: feature=" + name +
                ", index=" + index_value.dump());
        const auto index = index_value.get<std::uint64_t>();
        if (index > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("legacy MPDS track index is out of range: feature=" + name +
                                        ", index=" + std::to_string(index));
        if (!assigned.insert(static_cast<std::size_t>(index)).second)
            throw std::invalid_argument("multiple legacy MPDS features reference one track: feature=" +
                                        name + ", track=" + std::to_string(index));

        DataSpec dtype = [&]() -> DataSpec {
            if (type.rfind("video/", 0) == 0)
                return legacy_image_spec(feature);
            if (type == "application/json")
                return ScalarSpec{DataType::Object};
            if (type == "application/vnd.mpds.arraycodec" || type == "application/x-npy")
                return TensorSpec{};
            throw UnsupportedError("unsupported legacy MPDS feature type: " + type);
        }();
        result.columns.emplace(name, std::move(dtype));
    }
    return result;
}

} // namespace legacy
} // namespace

void DatasetSpec::validate() const {
    if (version.major != 1 && version.major != 2)
        throw UnsupportedError("unsupported MPDS metadata version: " + std::string(version));
    std::visit([](const auto& type) { type.validate(); }, coords);
    for (const auto& column : this->columns)
        std::visit([](const auto& type) { type.validate(); }, column.second);
}

Object DatasetSpec::serialize() const {
    this->validate();
    if (version.major != 2)
        throw UnsupportedError("unsupported MPDS metadata serialization version: " +
                               std::string(version));
    Json document = Json::object();
    document["version"] = version.serialize();
    document["coords"] = std::visit([](const auto& type) { return type.serialize(); }, coords);
    document["columns"] = Json::object();
    for (const auto& [name, type] : columns)
        document["columns"][name] = encode_dtype(type);
    return document;
}

DatasetSpec DatasetSpec::parse(const Object& document) {
    const auto version = DatasetVersion::parse(string_field(document, "version"));
    auto spec = [&] {
        if (version.major == 1)
            return legacy::_parse_v1(document);
        if (version.major != 2)
            throw UnsupportedError("unsupported MPDS metadata version: " + std::string(version));
        DatasetSpec spec;
        spec.coords = ScalarSpec::parse(field(document, "coords"));
        const auto& columns = field(document, "columns");
        if (!columns.is_object())
            throw std::invalid_argument("MPDS columns must be an object: " +
                                        std::string(columns.type_name()));
        for (const auto& column : columns.items())
            spec.columns.emplace(column.key(), decode_dtype(column.value()));
        return spec;
    }();
    spec.version = version;
    spec.raw_fields = document;
    spec.validate();
    return spec;
}

DatasetVersion DatasetVersion::parse(std::string_view version_text) {
    DatasetVersion result{};
    const std::array<unsigned*, 3> values = {&result.major, &result.minor, &result.patch};
    auto remaining = version_text;
    const auto invalid = [&] {
        return std::invalid_argument("invalid MPDS dataset version: " + std::string(version_text));
    };
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto dot = remaining.find('.');
        const bool last = i + 1 == values.size();
        if ((dot == std::string_view::npos) != last)
            throw invalid();
        const auto token = remaining.substr(0, dot);
        if (token.empty())
            throw invalid();
        const auto [end, error] =
            std::from_chars(token.data(), token.data() + token.size(), *values[i]);
        if (error != std::errc{} || end != token.data() + token.size())
            throw invalid();
        if (!last)
            remaining.remove_prefix(dot + 1);
    }

    return result;
}

std::string DatasetVersion::serialize() const {
    return std::to_string(major) + "." + std::to_string(minor) + "." +
           std::to_string(patch);
}

DatasetVersion::operator std::string() const {
    return serialize();
}

std::optional<DataType> DatasetSpec::column_type(const std::string& column) const {
    const auto found = columns.find(column);
    if (found == columns.end())
        return std::nullopt;
    return data_type(found->second);
}

} // namespace mpds
