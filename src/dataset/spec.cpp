// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset/spec.hpp"
#include "mpds/errors.hpp"
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace mpds {
namespace {

using Json = jsoncons::ojson;

const Json& field(const Json& object, const char* key) {
    if (!object.is_object() || !object.contains(key))
        throw std::invalid_argument(std::string("missing MPDS field: ") + key);
    return object.at(key);
}

std::string string_field(const Json& object, const char* key) {
    const auto& value = field(object, key);
    if (!value.is_string())
        throw std::invalid_argument(std::string("invalid MPDS field: ") + key);
    return value.as<std::string>();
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

std::size_t legacy_track_index(const Json& feature) {
    const auto& value = field(feature, "index");
    if ((!value.is_uint64() && !value.is_int64()) ||
        (value.is_int64() && value.as<std::int64_t>() < 0))
        throw std::invalid_argument("legacy MPDS track index must be a nonnegative integer");
    const auto index = value.as<std::uint64_t>();
    if (index > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("legacy MPDS track index is out of range");
    return static_cast<std::size_t>(index);
}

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

} // namespace

IndexSpec IndexSpec::parse(const Json& value) {
    const auto name = string_field(value, "type");
    IndexSpec spec;
    if (name == "fraction")
        spec.type = IndexType::Fraction;
    else if (name == "int")
        spec.type = IndexType::Int;
    else if (name == "datetime")
        spec.type = IndexType::Datetime;
    else if (name == "timedelta")
        spec.type = IndexType::Timedelta;
    else
        throw std::invalid_argument("invalid MPDS index type: " + name);
    if (value.contains("precision"))
        spec.precision = string_field(value, "precision");
    if (value.contains("user_data"))
        spec.user_data = value.at("user_data");
    spec.validate();
    return spec;
}

void IndexSpec::validate() const {
    switch (type) {
    case IndexType::Fraction:
    case IndexType::Int:
        if (precision)
            throw std::invalid_argument("MPDS index precision requires datetime or timedelta");
        break;
    case IndexType::Datetime:
    case IndexType::Timedelta:
        if (!precision || (*precision != "s" && *precision != "ms" && *precision != "us" &&
                           *precision != "ns"))
            throw std::invalid_argument("invalid MPDS index precision");
        break;
    default:
        throw std::invalid_argument("invalid MPDS index type");
    }
}

Json IndexSpec::serialize() const {
    validate();
    Json result = Json::object();
    switch (type) {
    case IndexType::Fraction: result["type"] = "fraction"; break;
    case IndexType::Int: result["type"] = "int"; break;
    case IndexType::Datetime: result["type"] = "datetime"; break;
    case IndexType::Timedelta: result["type"] = "timedelta"; break;
    }
    if (precision)
        result["precision"] = *precision;
    if (user_data)
        result["user_data"] = *user_data;
    return result;
}

DatasetSpecV2 DatasetSpecV1::to_v2() const {
    const auto& features = field(this->fields, "features");
    if (!features.is_object())
        throw std::invalid_argument("legacy MPDS features must be an object");
    DatasetSpecV2 result;
    for (const auto& entry : features.object_range()) {
        const auto name = std::string(entry.key());
        const auto& feature = entry.value();
        const auto type = string_field(feature, "type");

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
    result.validate();
    return result;
}

std::map<std::string, LegacyColumnOptions> DatasetSpecV1::resolve_legacy_column_options() const {
    const auto& features = field(this->fields, "features");
    if (!features.is_object())
        throw std::invalid_argument("legacy MPDS features must be an object");
    std::map<std::string, LegacyColumnOptions> result;
    std::unordered_set<std::size_t> assigned;
    for (const auto& entry : features.object_range()) {
        const auto name = std::string(entry.key());
        const auto& feature = entry.value();
        const auto index = legacy_track_index(feature);
        if (!assigned.insert(index).second)
            throw std::invalid_argument("multiple legacy MPDS features reference one track");
        const auto type = string_field(feature, "type");
        LegacyColumnOptions setting{.track_index = index, .codec_uri = std::nullopt};
        if (type == "application/json")
            setting.codec_uri = "urn:ietf:rfc:8259";
        else if (type == "application/vnd.mpds.arraycodec")
            setting.codec_uri = "urn:mpds:arraycodec";
        else if (type == "application/x-npy")
            setting.codec_uri = "urn:mpds:npy:v1";
        else if (type.rfind("video/", 0) != 0)
            throw UnsupportedError("unsupported legacy MPDS feature type: " + type);
        result.emplace(name, std::move(setting));
    }
    return result;
}

void DatasetSpecV2::validate() const {
    this->index.validate();
    for (const auto& column : this->columns)
        std::visit([](const auto& type) { type.validate(); }, column.second);
}

DatasetSpecV2& DatasetSpec::v2() {
    return std::get<DatasetSpecV2>(this->data);
}

const DatasetSpecV2& DatasetSpec::v2() const {
    return std::get<DatasetSpecV2>(this->data);
}

void DatasetSpec::validate() const {
    if ((this->version.major == 1 && !std::holds_alternative<DatasetSpecV1>(this->data)) ||
        (this->version.major == 2 && !std::holds_alternative<DatasetSpecV2>(this->data)))
        throw std::invalid_argument("MPDS schema version and payload disagree");
    if (this->version.major != 1 && this->version.major != 2)
        throw std::invalid_argument("unsupported MPDS schema version");
    if (this->version.major == 2) {
        if (this->version.minor != 0)
            throw std::invalid_argument("unsupported MPDS schema minor version");
        this->v2().validate();
    }
}

std::string DatasetSpec::serialize() const {
    this->validate();
    if (const auto* v1 = std::get_if<DatasetSpecV1>(&this->data)) {
        Json document = v1->fields;
        document["version"] = this->version.to_string();
        return document.to_string();
    }

    const auto& spec = this->v2();
    Json document = Json::object();
    document["version"] = this->version.to_string();
    document["index"] = spec.index.serialize();
    document["columns"] = Json::object();
    for (const auto& [name, type] : spec.columns)
        document["columns"][name] = encode_dtype(type);
    if (spec.user_data)
        document["user_data"] = *spec.user_data;
    return document.to_string();
}

namespace {
DatasetSpecV2 parse_v2(const Json& document) {
    const auto& index = field(document, "index");
    const auto index_spec = IndexSpec::parse(index);

    const auto& columns = field(document, "columns");
    if (!columns.is_object())
        throw std::invalid_argument("MPDS columns must be an object");
    DatasetSpecV2 spec;
    spec.index = index_spec;
    if (document.contains("user_data"))
        spec.user_data = document.at("user_data");
    for (const auto& column : columns.object_range()) {
        auto name = std::string(column.key());
        spec.columns.emplace(std::move(name), decode_dtype(column.value()));
    }
    return spec;
}
} // namespace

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

std::string DatasetVersion::to_string() const {
    return std::to_string(this->major) + "." + std::to_string(this->minor) + "." +
           std::to_string(this->patch);
}

DatasetSpec DatasetSpec::parse(std::string_view serialized_spec) {
    Json document;
    try {
        document = Json::parse(std::string(serialized_spec));
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("invalid MPDS JSON: ") + e.what());
    }
    auto version = document.contains("version")
                       ? DatasetVersion::parse(string_field(document, "version"))
                       : DatasetVersion{};
    DatasetSpec result;
    result.version = version;
    switch (version.major) {
    case 1: {
        if (!field(document, "features").is_object())
            throw std::invalid_argument("legacy MPDS features must be an object");
        document.erase("version");
        result.data = DatasetSpecV1{.fields = std::move(document)};
        break;
    }
    case 2:
        result.data = parse_v2(document);
        break;
    default:
        throw UnsupportedError("unsupported MPDS schema version: " + version.to_string());
    }
    result.validate();
    return result;
}

DatasetSpec DatasetSpec::normalize_v2() const {
    if (this->version.major == 2)
        return *this;
    this->validate();
    DatasetSpec result;
    result.data = std::get<DatasetSpecV1>(this->data).to_v2();
    return result;
}

std::optional<DataType> DatasetSpec::column_type(const std::string& column) const {
    const auto* spec = std::get_if<DatasetSpecV2>(&this->data);
    if (!spec)
        return std::nullopt;
    const auto found = spec->columns.find(column);
    if (found == spec->columns.end())
        return std::nullopt;
    return data_type(found->second);
}

} // namespace mpds
