#include "mpds/dataset/codec_registry.hpp"
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/codecs/data_json.hpp"
#include "mpds/dataset.hpp"
#include "mpds/errors.hpp"
#include <algorithm>
#ifdef __EMSCRIPTEN__
#include "mpds/codecs/av_webcodecs.hpp"
#elif defined(MPDS_WITH_GSTREAMER)
#include "mpds/codecs/av_gstreamer.hpp"
#endif
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace mpds {

namespace {

CodecCategory codec_category(const DataSpec& spec) {
    return std::visit(
        [](const auto& dtype) -> CodecCategory {
            using T = std::decay_t<decltype(dtype)>;
            if constexpr (std::is_same_v<T, ImageSpec>)
                return CodecCategory::Image;
            if constexpr (std::is_same_v<T, TensorSpec>)
                return CodecCategory::Tensor;
            if constexpr (std::is_same_v<T, ScalarSpec>)
                return dtype.type == DataType::Object ? CodecCategory::Object : CodecCategory::Scalar;
        },
        spec);
}

template <class Registration>
std::optional<std::pair<Registration, std::string>>
find_registration(const std::map<std::string, Registration>& entries,
                  std::string_view selector) {
    if (auto exact = entries.find(std::string(selector)); exact != entries.end()) {
        return std::pair{exact->second, std::string{}};
    }
    const auto separator = selector.find(':');
    if (separator != std::string_view::npos) {
        if (auto backend = entries.find(std::string(selector.substr(0, separator + 1)));
            backend != entries.end()) {
            return std::pair{backend->second, std::string(selector.substr(separator + 1))};
        }
    }
    return std::nullopt;
}

bool matches_codec(const std::vector<std::string>& supported, std::string_view codec,
                   bool video) {
    const auto separator = codec.find('.');
    return std::any_of(supported.begin(), supported.end(), [&](const auto& entry) {
        return entry == codec ||
               (video && separator != std::string_view::npos && separator + 1 < codec.size() &&
                entry == codec.substr(0, separator));
    });
}

template <class Registration>
std::optional<std::pair<Registration, std::string>>
find_matching_codec(const std::map<std::string, Registration>& entries,
                    std::string_view codec, bool video) {
    for (const auto& [name, registration] : entries)
        if (matches_codec(registration.codecs, codec, video))
            return std::pair{registration, std::string{}};
    return std::nullopt;
}

template <class Registration>
void insert_registration(std::map<std::string, Registration>& entries, std::string name,
                         Registration registration) {
    if (name.empty() || !registration.factory || registration.codecs.empty() ||
        std::any_of(registration.codecs.begin(), registration.codecs.end(),
                    [](const auto& codec) { return codec.empty(); }))
        throw std::invalid_argument("codec registration requires a name, codecs, and factory");
    if (!entries.emplace(std::move(name), std::move(registration)).second)
        throw std::invalid_argument("codec implementation is already registered");
}

} // namespace

DatasetCodecRegistry::DatasetCodecRegistry(bool register_json) {
    this->register_encoder("arraycodec", DataEncoderRegistration{
        .codecs = {"urn:mpds:arraycodec"},
        .factory = [](std::string_view, const ColumnCreateOptions& options) {
            if (!options.encoder_options.empty() || options.device)
                throw std::invalid_argument(
                    "arraycodec encoder does not support options or device selection");
            return std::make_unique<codecs::ArrayCodecEncoder>();
        },
    });
    this->register_decoder("arraycodec", DataDecoderRegistration{
        .codecs = {"urn:mpds:arraycodec"},
        .factory = [](std::string_view, const ColumnOpenOptions& options) {
            if (!options.decoder_options.empty() || options.device)
                throw std::invalid_argument(
                    "arraycodec decoder does not support options or device selection");
            return std::make_unique<codecs::ArrayCodecDecoder>();
        },
    });
    this->register_default_encoder(CodecCategory::Tensor, "arraycodec");
    this->register_default_decoder(CodecCategory::Tensor, "arraycodec");
    if (register_json) {
        this->register_encoder("json", DataEncoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnCreateOptions& options) {
                if (!options.encoder_options.empty() || options.device)
                    throw std::invalid_argument(
                        "JSON encoder does not support options or device selection");
                return std::make_unique<codecs::JsonEncoder>();
            },
        });
        this->register_decoder("json", DataDecoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnOpenOptions& options) {
                if (!options.decoder_options.empty() || options.device)
                    throw std::invalid_argument(
                        "JSON decoder does not support options or device selection");
                return std::make_unique<codecs::JsonDecoder>();
            },
        });
        this->register_default_encoder(CodecCategory::Object, "json");
        this->register_default_decoder(CodecCategory::Object, "json");
    }
#ifdef MPDS_WITH_GSTREAMER
    this->register_default_encoder(CodecCategory::Image, "gstreamer:");
    this->register_default_decoder(CodecCategory::Image, "gstreamer:");
    this->register_encoder("gstreamer:", VideoEncoderRegistration{
        .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01", "mp4v.6C"},
        .factory = [](std::string_view plugin, const ColumnCreateOptions& options) {
        codecs::GStreamerEncoderOptions backend_options;
        backend_options.properties = options.encoder_options;
        backend_options.device = options.device;
        if (auto pixel_format = backend_options.properties.find("pixel_format");
            pixel_format != backend_options.properties.end()) {
            backend_options.pixel_format = std::move(pixel_format->second);
            backend_options.properties.erase(pixel_format);
        }
        return codecs::make_gstreamer_encoder(plugin, std::move(backend_options));
        },
    });
    this->register_decoder("gstreamer:", VideoDecoderRegistration{
        .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01", "mp4v.6C"},
        .factory = [](std::string_view plugin, const ColumnOpenOptions& options) {
        codecs::GStreamerDecoderOptions backend_options;
        backend_options.properties = options.decoder_options;
        backend_options.device = options.device;
        return codecs::make_gstreamer_decoder(plugin, std::move(backend_options));
        },
    });
#endif
#ifdef __EMSCRIPTEN__
    this->register_default_encoder(CodecCategory::Image, "webcodecs:");
    this->register_default_decoder(CodecCategory::Image, "webcodecs:");
    this->register_encoder("webcodecs:", VideoEncoderRegistration{
        .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01"},
        .factory = [](std::string_view codec, const ColumnCreateOptions& options) {
            if (options.device)
                throw UnsupportedError("WebCodecs does not support explicit device selection");
            return codecs::make_webcodecs_encoder(codec, options.encoder_options);
        },
    });
    this->register_decoder("webcodecs:", VideoDecoderRegistration{
        .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01"},
        .factory = [](std::string_view codec, const ColumnOpenOptions& options) {
            if (options.device)
                throw UnsupportedError("WebCodecs does not support explicit device selection");
            return codecs::make_webcodecs_decoder(codec, options.decoder_options);
        },
    });
#endif
}

void DatasetCodecRegistry::register_encoder(std::string name, VideoEncoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->video_encoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_encoder(std::string name, DataEncoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->data_encoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_decoder(std::string name, VideoDecoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->video_decoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_decoder(std::string name, DataDecoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->data_decoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_default_encoder(CodecCategory category, std::string selector) {
    if (selector.empty())
        throw std::invalid_argument("default encoder selector must not be empty");
    std::unique_lock lock(this->mutex_);
    this->default_encoders_.insert_or_assign(category, std::move(selector));
}

void DatasetCodecRegistry::register_default_decoder(CodecCategory category, std::string selector) {
    if (selector.empty())
        throw std::invalid_argument("default decoder selector must not be empty");
    std::unique_lock lock(this->mutex_);
    this->default_decoders_.insert_or_assign(category, std::move(selector));
}

codecs::Encoder DatasetCodecRegistry::make_encoder(const ColumnCreateOptions& options) const {
    std::optional<std::pair<VideoEncoderRegistration, std::string>> video;
    std::optional<std::pair<DataEncoderRegistration, std::string>> data;
    {
        std::shared_lock lock(this->mutex_);
        video = find_registration(this->video_encoders_, options.encoder);
        data = find_registration(this->data_encoders_, options.encoder);
    }
    if (video && data)
        throw std::invalid_argument("ambiguous encoder backend: " + options.encoder);
    if (!video && !data)
        throw std::invalid_argument("unknown encoder backend: " + options.encoder);
    if (video) {
        auto encoder = video->first.factory(video->second, options);
        if (!encoder)
            throw std::invalid_argument("video encoder factory returned null");
        return encoder;
    }
    auto encoder = data->first.factory(data->second, options);
    if (!encoder)
        throw std::invalid_argument("data encoder factory returned null");
    return encoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const ColumnOpenOptions& options) const {
    std::optional<std::pair<VideoDecoderRegistration, std::string>> video;
    std::optional<std::pair<DataDecoderRegistration, std::string>> data;
    {
        std::shared_lock lock(this->mutex_);
        video = find_registration(this->video_decoders_, options.decoder);
        data = find_registration(this->data_decoders_, options.decoder);
    }
    if (video && data)
        throw std::invalid_argument("ambiguous decoder backend: " + options.decoder);
    if (!video && !data)
        throw std::invalid_argument("unknown decoder backend: " + options.decoder);
    if (video) {
        auto decoder = video->first.factory(video->second, options);
        if (!decoder)
            throw std::invalid_argument("video decoder factory returned null");
        return decoder;
    }
    auto decoder = data->first.factory(data->second, options);
    if (!decoder)
        throw std::invalid_argument("data decoder factory returned null");
    return decoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const codecs::CodecConfig& config,
                                                  const ColumnOpenOptions& options) const {
    if (const auto* video = std::get_if<codecs::VideoConfig>(&config)) {
        std::optional<std::pair<VideoDecoderRegistration, std::string>> registration;
        {
            std::shared_lock lock(this->mutex_);
            registration = options.decoder.empty()
                               ? find_matching_codec(this->video_decoders_, video->codec_id, true)
                               : find_registration(this->video_decoders_, options.decoder);
        }
        if (!registration || !matches_codec(registration->first.codecs, video->codec_id, true))
            throw UnsupportedError("no compatible video decoder for codec: " + video->codec_id);
        auto decoder = registration->first.factory(registration->second, options);
        if (!decoder)
            throw std::invalid_argument("video decoder factory returned null");
        return decoder;
    }
    const auto& data = std::get<codecs::DataConfig>(config);
    std::optional<std::pair<DataDecoderRegistration, std::string>> registration;
    {
        std::shared_lock lock(this->mutex_);
        registration = options.decoder.empty()
                           ? find_matching_codec(this->data_decoders_, data.codec_uri, false)
                           : find_registration(this->data_decoders_, options.decoder);
    }
    if (!registration || !matches_codec(registration->first.codecs, data.codec_uri, false))
        throw UnsupportedError("no compatible data decoder for codec: " + data.codec_uri);
    auto decoder = registration->first.factory(registration->second, options);
    if (!decoder)
        throw std::invalid_argument("data decoder factory returned null");
    return decoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const DataSpec& type,
                                                  const codecs::CodecConfig& config,
                                                  ColumnOpenOptions options) const {
    if (options.decoder.empty()) {
        std::shared_lock lock(this->mutex_);
        if (const auto preferred = this->default_decoders_.find(codec_category(type));
            preferred != this->default_decoders_.end()) {
            if (const auto* video = std::get_if<codecs::VideoConfig>(&config)) {
                const auto registration =
                    find_registration(this->video_decoders_, preferred->second);
                if (registration && matches_codec(registration->first.codecs, video->codec_id, true))
                    options.decoder = preferred->second;
            } else {
                const auto registration =
                    find_registration(this->data_decoders_, preferred->second);
                if (registration &&
                    matches_codec(registration->first.codecs,
                                  std::get<codecs::DataConfig>(config).codec_uri, false))
                    options.decoder = preferred->second;
            }
        }
    }
    return this->make_decoder(config, options);
}

codecs::Encoder DatasetCodecRegistry::make_encoder(const DataSpec& type,
                                                   ColumnCreateOptions options) const {
    if (options.encoder.empty()) {
        std::shared_lock lock(this->mutex_);
        const auto found = this->default_encoders_.find(codec_category(type));
        if (found == this->default_encoders_.end())
            throw UnsupportedError("no default encoder for Dataset datatype");
        options.encoder = found->second;
    }
    return this->make_encoder(options);
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const DataSpec& type,
                                                   ColumnOpenOptions options) const {
    if (options.decoder.empty()) {
        std::shared_lock lock(this->mutex_);
        const auto found = this->default_decoders_.find(codec_category(type));
        if (found == this->default_decoders_.end())
            throw UnsupportedError("no default decoder for Dataset datatype");
        options.decoder = found->second;
    }
    return this->make_decoder(options);
}

std::shared_ptr<const DatasetCodecRegistry> DatasetCodecRegistry::defaults() {
    static const auto registry = std::make_shared<const DatasetCodecRegistry>();
    return registry;
}

} // namespace mpds
