#include "resolve.hpp"

#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/errors.hpp"
#include <jsoncons/json.hpp>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace mpds::dataset_detail {
namespace {
using Json = jsoncons::ojson;

const Json& required(const Json& obj, std::string_view name) {
    if (!obj.is_object() || !obj.contains(name))
        throw std::invalid_argument("missing legacy MPDS field: " + std::string(name));
    return obj.at(name);
}

std::string required_string(const Json& obj, std::string_view name) {
    const auto& value = required(obj, name);
    if (!value.is_string())
        throw std::invalid_argument("invalid legacy MPDS field: " + std::string(name));
    return value.as<std::string>();
}

container::TrackIndex track_index(const Json& feature, std::size_t count) {
    const auto& value = required(feature, "index");
    if ((!value.is_uint64() && !value.is_int64()) ||
        (value.is_int64() && value.as<std::int64_t>() < 0))
        throw std::invalid_argument("legacy MPDS track index must be a nonnegative integer");
    const auto index = value.as<std::uint64_t>();
    if (index >= count)
        throw std::invalid_argument("legacy MPDS track index is out of range");
    return static_cast<container::TrackIndex>(index);
}

ImageSpec image_spec(const Json& feature) {
    ImageSpec image;
    if (feature.contains("image.mode")) {
        const auto mode = required_string(feature, "image.mode");
        if (mode == "RGB")
            image.pixel_format = PixelFormat::RGB24;
        else if (mode == "L")
            image.pixel_format = PixelFormat::GRAY8;
        else
            throw UnsupportedError("unsupported legacy MPDS image mode: " + mode);
    }

    return image;
}

TensorSpec array_spec(container::MP4Container& container, container::TrackIndex index) {
    if (container.count_samples(index) == 0)
        throw UnsupportedError("legacy arraycodec requires a sample to infer tensor metadata");
    auto sample = container.read(index, 0);
    if (!sample.packet)
        throw std::invalid_argument("legacy arraycodec sample is missing its payload");
    codecs::ArrayCodecDecoder decoder;
    decoder.decode({.config = codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"},
                    .packet = std::move(sample.packet)});
    auto frame = decoder.try_receive();
    if (!frame || !std::holds_alternative<Tensor>(frame->value))
        throw std::invalid_argument("legacy arraycodec sample is not a tensor");
    const auto& tensor = std::get<Tensor>(frame->value).view();
    DataType dtype;
    if (tensor.dtype.code == kDLBool && tensor.dtype.bits == 8) {
        dtype = DataType::Bool;
    } else if (tensor.dtype.code == kDLInt) {
        switch (tensor.dtype.bits) {
        case 8: dtype = DataType::Int8; break;
        case 16: dtype = DataType::Int16; break;
        case 32: dtype = DataType::Int32; break;
        case 64: dtype = DataType::Int64; break;
        default: throw UnsupportedError("unsupported legacy arraycodec dtype");
        }
    } else if (tensor.dtype.code == kDLUInt) {
        switch (tensor.dtype.bits) {
        case 8: dtype = DataType::UInt8; break;
        case 16: dtype = DataType::UInt16; break;
        case 32: dtype = DataType::UInt32; break;
        case 64: dtype = DataType::UInt64; break;
        default: throw UnsupportedError("unsupported legacy arraycodec dtype");
        }
    } else if (tensor.dtype.code == kDLFloat) {
        switch (tensor.dtype.bits) {
        case 32: dtype = DataType::Float32; break;
        case 64: dtype = DataType::Float64; break;
        default: throw UnsupportedError("unsupported legacy arraycodec dtype");
        }
    } else {
        throw UnsupportedError("unsupported legacy arraycodec dtype");
    }
    TensorSpec spec{.shape = {}, .dtype = dtype};
    for (int i = 0; i < tensor.ndim; ++i)
        spec.shape.push_back(static_cast<std::size_t>(tensor.shape[i]));
    if (spec.shape.empty() ||
        std::any_of(spec.shape.begin(), spec.shape.end(), [](std::size_t n) { return n == 0; }))
        throw UnsupportedError("legacy arraycodec tensor has no fixed nonempty shape");
    return spec;
}

} // namespace

std::optional<ResolvedDataset> resolve_legacy(std::string_view metadata,
                                              container::MP4Container& container) {
    Json document;
    try {
        document = Json::parse(std::string(metadata));
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("invalid MPDS JSON: ") + e.what());
    }
    if (!document.is_object() || !document.contains("version") ||
        !document["version"].is_string())
        return std::nullopt;

    const auto version = document["version"].as<std::string>();
    if (version.rfind("1.", 0) != 0)
        return std::nullopt;

    const auto& features = required(document, "features");
    if (!features.is_object())
        throw std::invalid_argument("legacy MPDS features must be an object");

    ResolvedDataset result;
    const auto tracks = container.tracks();
    std::unordered_set<container::TrackIndex> assigned;
    for (const auto& entry : features.object_range()) {
        const auto name = std::string(entry.key());
        if (name.empty())
            throw std::invalid_argument("legacy MPDS feature name must be nonempty");
        const auto& feature = entry.value();
        const auto type = required_string(feature, "type");
        const auto index = track_index(feature, tracks.size());
        if (!assigned.insert(index).second)
            throw std::invalid_argument("multiple legacy MPDS features reference one track");

        DType dtype;
        std::optional<codecs::CodecConfig> config_override;
        if (type.rfind("video/", 0) == 0) {
            if (tracks[index].kind != container::TrackKind::Video)
                throw std::invalid_argument("legacy MPDS video feature maps to a nonvideo track");
            dtype = image_spec(feature);
        } else if (type == "application/json") {
            if (tracks[index].kind != container::TrackKind::Data)
                throw std::invalid_argument("legacy MPDS data feature maps to a nondata track");
            dtype = DataType::Object;
            config_override = codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"};
        } else if (type == "application/vnd.mpds.arraycodec") {
            if (tracks[index].kind != container::TrackKind::Data)
                throw std::invalid_argument("legacy MPDS array feature maps to a nondata track");
            dtype = array_spec(container, index);
            config_override = codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"};
        } else {
            throw UnsupportedError("unsupported legacy MPDS feature type: " + type);
        }
        result.spec.columns.emplace(name, std::move(dtype));
        result.columns.emplace(name, ResolvedColumn{.track = index,
                                                    .config_override = std::move(config_override)});
    }
    result.spec.validate();
    return result;
}

} // namespace mpds::dataset_detail
