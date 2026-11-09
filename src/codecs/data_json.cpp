#include "mpds/codecs/data_codec.hpp"
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mpds::codecs {

namespace {
constexpr std::string_view JsonCodecUri = "urn:ietf:rfc:8259";
}

JsonEncoder::JsonEncoder(std::any options) {
    if (options.has_value())
        throw std::invalid_argument("JSON encoder does not support options");
}

void JsonEncoder::configure() {
    if (this->state_ == CodecState::Closed)
        throw std::logic_error("JSON encoder is closed");
    if (this->state_ == CodecState::Configured)
        throw std::logic_error("JSON encoder is already configured");
    this->emit_config_ = true;
    this->state_ = CodecState::Configured;
}

void JsonEncoder::encode(DataFrame frame) {
    if (this->state_ != CodecState::Configured)
        throw std::logic_error("JSON encoder is not configured");
    const auto* object = std::get_if<Object>(&frame.value);
    if (!object)
        throw std::invalid_argument("JSON encoder expects a structured JSON value");
    const auto encoded = object->to_string();
    DataSample sample;
    if (this->emit_config_)
        sample.config = DataConfig{.codec_uri = std::string(JsonCodecUri)};
    sample.packet = Packet{
        .data = Bytes(encoded.begin(), encoded.end()),
        .timestamp = frame.timestamp,
        .duration = frame.duration,
    };
    this->output_.push_back(std::move(sample));
    this->emit_config_ = false;
}

std::optional<DataSample> JsonEncoder::try_receive() {
    if (this->output_.empty())
        return std::nullopt;
    auto sample = std::move(this->output_.front());
    this->output_.pop_front();
    return sample;
}

utils::Task<void> JsonEncoder::flush() {
    if (this->state_ != CodecState::Configured)
        throw std::logic_error("JSON encoder is not configured");
    co_return;
}

void JsonEncoder::reset() {
    if (this->state_ == CodecState::Closed)
        throw std::logic_error("JSON encoder is closed");
    this->output_.clear();
    this->state_ = CodecState::Unconfigured;
    this->emit_config_ = true;
}

void JsonEncoder::close() noexcept {
    this->output_.clear();
    this->state_ = CodecState::Closed;
}

JsonDecoder::JsonDecoder(std::any options) {
    if (options.has_value())
        throw std::invalid_argument("JSON decoder does not support options");
}

void JsonDecoder::decode(DataSample sample) {
    if (this->state_ == CodecState::Closed)
        throw std::logic_error("JSON decoder is closed");
    if (!sample.config && !sample.packet)
        throw std::invalid_argument("empty JSON sample");
    if (sample.config) {
        if (sample.config->codec_uri != JsonCodecUri || !sample.config->codec_privdata.empty())
            throw std::invalid_argument("unsupported JSON decoder configuration");
        this->state_ = CodecState::Configured;
    }
    if (!sample.packet)
        return;
    if (this->state_ != CodecState::Configured)
        throw std::logic_error("JSON decoder requires a decoder configuration");
    const auto& packet = *sample.packet;
    try {
        const auto text = std::string(packet.data.begin(), packet.data.end());
        this->output_.push_back({
            .value = DataValue{Object::parse(text)},
            .timestamp = packet.timestamp,
            .duration = packet.duration,
        });
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("invalid JSON sample: ") + error.what());
    }
}

std::optional<DataFrame> JsonDecoder::try_receive() {
    if (this->output_.empty())
        return std::nullopt;
    auto frame = std::move(this->output_.front());
    this->output_.pop_front();
    return frame;
}

utils::Task<void> JsonDecoder::flush() {
    if (this->state_ != CodecState::Configured)
        throw std::logic_error("JSON decoder is not configured");
    co_return;
}

void JsonDecoder::reset() {
    if (this->state_ == CodecState::Closed)
        throw std::logic_error("JSON decoder is closed");
    this->output_.clear();
    this->state_ = CodecState::Unconfigured;
}

void JsonDecoder::close() noexcept {
    this->output_.clear();
    this->state_ = CodecState::Closed;
}

} // namespace mpds::codecs
