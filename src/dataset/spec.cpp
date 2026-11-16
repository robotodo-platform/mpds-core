#include "mpds/dataset/spec.hpp"
#include "mpds/errors.hpp"
#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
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
            image.pixel_format = PixelFormat::RGB24;
        else if (mode == "L")
            image.pixel_format = PixelFormat::GRAY8;
        else
            throw UnsupportedError("unsupported legacy MPDS image mode: " + mode);
    }
    return image;
}

} // namespace

DatasetSpecV2 DatasetSpecV1::to_v2() const {
    const auto& features = field(this->fields, "features");
    if (!features.is_object())
        throw std::invalid_argument("legacy MPDS features must be an object");
    DatasetSpecV2 result;
    for (const auto& entry : features.object_range()) {
        const auto name = std::string(entry.key());
        if (name.empty())
            throw std::invalid_argument("legacy MPDS feature name must be nonempty");
        const auto& feature = entry.value();
        const auto type = string_field(feature, "type");

        DataSpec dtype;
        if (type.rfind("video/", 0) == 0)
            dtype = legacy_image_spec(feature);
        else if (type == "application/json")
            dtype = ScalarSpec{CommonDataSpec{.type = DataType::Object, .user_data = {}}};
        else if (type == "application/vnd.mpds.arraycodec")
            dtype = TensorSpec{};
        else
            throw UnsupportedError("unsupported legacy MPDS feature type: " + type);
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
        if (name.empty())
            throw std::invalid_argument("legacy MPDS feature name must be nonempty");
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
        else if (type.rfind("video/", 0) != 0)
            throw UnsupportedError("unsupported legacy MPDS feature type: " + type);
        result.emplace(name, std::move(setting));
    }
    return result;
}

void DatasetSpecV2::validate() const {
    if (this->index.type != DataType::Fraction)
        throw std::invalid_argument("unsupported MPDS index type");
    this->index.validate();
    for (const auto& [name, dtype] : this->columns) {
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        std::visit([](const auto& type) { type.validate(); }, dtype);
    }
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
    const auto index_spec = ScalarSpec::parse(index);
    if (index_spec.type != DataType::Fraction)
        throw std::invalid_argument("only fraction indexes are supported");

    const auto& columns = field(document, "columns");
    if (!columns.is_object())
        throw std::invalid_argument("MPDS columns must be an object");
    DatasetSpecV2 spec;
    spec.index = index_spec;
    if (document.contains("user_data"))
        spec.user_data = document.at("user_data");
    for (const auto& column : columns.object_range()) {
        auto name = std::string(column.key());
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        spec.columns.emplace(std::move(name), decode_dtype(column.value()));
    }
    return spec;
}
} // namespace

DatasetVersion DatasetVersion::parse(std::string_view version_text) {
    DatasetVersion result{};
    unsigned* values[] = {&result.major, &result.minor, &result.patch};
    for (std::size_t i = 0; i < 3; ++i) {
        if (version_text.empty())
            throw std::invalid_argument("invalid MPDS dataset version");
        const auto [end, error] = std::from_chars(version_text.data(),
                                                  version_text.data() + version_text.size(),
                                                  *values[i]);
        if (error != std::errc{} || end == version_text.data() ||
            (i < 2 && (end == version_text.data() + version_text.size() || *end != '.')) ||
            (i == 2 && end != version_text.data() + version_text.size()))
            throw std::invalid_argument("invalid MPDS dataset version");
        version_text.remove_prefix(static_cast<std::size_t>(end - version_text.data()) +
                                   static_cast<std::size_t>(i < 2));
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

} // namespace mpds
