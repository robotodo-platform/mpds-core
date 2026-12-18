// SPDX-License-Identifier: Apache-2.0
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

DataType spec_type(const DataSpec& spec) {
    return std::visit([](const auto& value) { return value.type; }, spec);
}

template <class Registration>
std::optional<std::pair<Registration, std::string>>
find_registration(const std::map<std::string, Registration>& entries, std::string_view selector) {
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

bool matches_codec(const std::vector<std::string>& supported, std::string_view codec, bool video) {
    const auto separator = codec.find('.');
    return std::any_of(supported.begin(), supported.end(), [&](const auto& entry) {
        return entry == codec ||
               (video && separator != std::string_view::npos && separator + 1 < codec.size() &&
                entry == codec.substr(0, separator));
    });
}

template <class Registration>
std::optional<std::pair<Registration, std::string>>
find_matching_codec(const std::map<std::string, Registration>& entries, std::string_view codec,
                    bool video) {
    for (const auto& [name, registration] : entries)
        if (matches_codec(registration.codecs, codec, video))
            return std::pair{registration, std::string{}};
    return std::nullopt;
}

template <class Registration>
void insert_registration(std::map<std::string, Registration>& entries, std::string name,
                         Registration registration) {
    if (!registration.factory || registration.codecs.empty() ||
        std::any_of(registration.codecs.begin(), registration.codecs.end(),
                    [](const auto& codec) { return codec.empty(); }))
        throw std::invalid_argument("codec registration requires codecs and a factory: " + name);
    const auto key = name;
    if (!entries.emplace(std::move(name), std::move(registration)).second)
        throw std::invalid_argument("codec implementation is already registered: " + key);
}

} // namespace

DatasetCodecRegistry::DatasetCodecRegistry(bool register_builtins) {
    if (!register_builtins)
        return;
    codecs::register_data_arraycodec(*this);
    codecs::register_data_json(*this);
#ifdef MPDS_WITH_GSTREAMER
    codecs::register_av_gstreamer(*this);
#endif
#ifdef __EMSCRIPTEN__
    codecs::register_av_webcodecs(*this);
#endif
}

void DatasetCodecRegistry::register_encoder(std::string name, EncoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->encoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_decoder(std::string name, DecoderRegistration registration) {
    std::unique_lock lock(this->mutex_);
    insert_registration(this->decoders_, std::move(name), std::move(registration));
}

void DatasetCodecRegistry::register_default_encoder(DataType type, std::string selector) {
    std::unique_lock lock(this->mutex_);
    this->default_encoders_.insert_or_assign(type, std::move(selector));
}

void DatasetCodecRegistry::register_default_decoder(DataType type, std::string selector) {
    std::unique_lock lock(this->mutex_);
    this->default_decoders_.insert_or_assign(type, std::move(selector));
}

codecs::Encoder DatasetCodecRegistry::make_encoder(const ColumnCreateOptions& options) const {
    if (!options.encoder)
        throw std::invalid_argument("encoder selector is missing");
    std::optional<std::pair<EncoderRegistration, std::string>> registration;
    {
        std::shared_lock lock(this->mutex_);
        registration = find_registration(this->encoders_, *options.encoder);
    }
    if (!registration)
        throw std::invalid_argument("unknown encoder backend: " + *options.encoder);
    auto encoder = registration->first.factory(registration->second, options);
    if (std::visit([](const auto& ptr) { return !ptr; }, encoder))
        throw std::invalid_argument("encoder factory returned null: " + *options.encoder);
    return encoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const ColumnOpenOptions& options) const {
    if (!options.decoder)
        throw std::invalid_argument("decoder selector is missing");
    std::optional<std::pair<DecoderRegistration, std::string>> registration;
    {
        std::shared_lock lock(this->mutex_);
        registration = find_registration(this->decoders_, *options.decoder);
    }
    if (!registration)
        throw std::invalid_argument("unknown decoder backend: " + *options.decoder);
    auto decoder = registration->first.factory(registration->second, options);
    if (std::visit([](const auto& ptr) { return !ptr; }, decoder))
        throw std::invalid_argument("decoder factory returned null: " + *options.decoder);
    return decoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const codecs::CodecConfig& config,
                                                   const ColumnOpenOptions& options) const {
    const bool video = std::holds_alternative<codecs::VideoConfig>(config);
    const auto& codec = video ? std::get<codecs::VideoConfig>(config).codec_id
                              : std::get<codecs::DataConfig>(config).codec_uri;
    std::optional<std::pair<DecoderRegistration, std::string>> registration;
    {
        std::shared_lock lock(this->mutex_);
        registration = !options.decoder ? find_matching_codec(this->decoders_, codec, video)
                                        : find_registration(this->decoders_, *options.decoder);
    }
    if (!registration || !matches_codec(registration->first.codecs, codec, video))
        throw UnsupportedError("no compatible decoder for codec: " + codec +
                               (options.decoder ? " (decoder=" + *options.decoder + ")" : ""));
    auto decoder = registration->first.factory(registration->second, options);
    if (std::visit([](const auto& ptr) { return !ptr; }, decoder))
        throw std::invalid_argument("decoder factory returned null for codec: " + codec);
    if (decoder.index() != config.index())
        throw UnsupportedError("decoder kind does not match codec: " + codec +
                               (options.decoder ? " (decoder=" + *options.decoder + ")" : ""));
    return decoder;
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const DataSpec& type,
                                                   const codecs::CodecConfig& config,
                                                   ColumnOpenOptions options) const {
    if (!options.decoder) {
        std::shared_lock lock(this->mutex_);
        if (const auto preferred = this->default_decoders_.find(spec_type(type));
            preferred != this->default_decoders_.end()) {
            const bool video = std::holds_alternative<codecs::VideoConfig>(config);
            const auto& codec = video ? std::get<codecs::VideoConfig>(config).codec_id
                                      : std::get<codecs::DataConfig>(config).codec_uri;
            const auto registration = find_registration(this->decoders_, preferred->second);
            if (registration && matches_codec(registration->first.codecs, codec, video))
                options.decoder = preferred->second;
        }
    }
    return this->make_decoder(config, options);
}

codecs::Encoder DatasetCodecRegistry::make_encoder(const DataSpec& type,
                                                   ColumnCreateOptions options) const {
    if (!options.encoder) {
        std::shared_lock lock(this->mutex_);
        const auto dtype = spec_type(type);
        const auto found = this->default_encoders_.find(dtype);
        if (found == this->default_encoders_.end())
            throw UnsupportedError("no default encoder for Dataset datatype: " +
                                   std::string(data_type_name(dtype)));
        options.encoder = found->second;
    }
    return this->make_encoder(options);
}

codecs::Decoder DatasetCodecRegistry::make_decoder(const DataSpec& type,
                                                   ColumnOpenOptions options) const {
    if (!options.decoder) {
        std::shared_lock lock(this->mutex_);
        const auto dtype = spec_type(type);
        const auto found = this->default_decoders_.find(dtype);
        if (found == this->default_decoders_.end())
            throw UnsupportedError("no default decoder for Dataset datatype: " +
                                   std::string(data_type_name(dtype)));
        options.decoder = found->second;
    }
    return this->make_decoder(options);
}

std::shared_ptr<const DatasetCodecRegistry> DatasetCodecRegistry::defaults() {
    static const auto registry = std::make_shared<const DatasetCodecRegistry>();
    return registry;
}

} // namespace mpds
