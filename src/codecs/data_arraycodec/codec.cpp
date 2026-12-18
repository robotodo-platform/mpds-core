// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <limits>
#include <msgpack.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mpds::codecs {
namespace {

constexpr std::string_view CodecUri = "https://robotodo-platform.github.io/mpds-specs/arraycodec/v1";

std::size_t element_size(TensorDType dtype) {
    if (dtype.lanes != 1 || dtype.bits % 8)
        throw UnsupportedError(
            "arraycodec requires single-lane, byte-aligned tensor elements: bits=" +
            std::to_string(dtype.bits) + ", lanes=" + std::to_string(dtype.lanes));
    const auto bits = dtype.bits;
    switch (dtype.code) {
    case TensorDTypeCode::Bool:
        if (bits == 8)
            return 1;
        break;
    case TensorDTypeCode::Int:
    case TensorDTypeCode::UInt:
        if (bits == 8 || bits == 16 || bits == 32 || bits == 64)
            return bits / 8;
        break;
    case TensorDTypeCode::Float:
        if (bits == 16 || bits == 32 || bits == 64)
            return bits / 8;
        break;
    default:
        break;
    }
    throw UnsupportedError("unsupported arraycodec tensor dtype: code=" +
                           std::to_string(static_cast<int>(dtype.code)) +
                           ", bits=" + std::to_string(bits));
}

std::string dtype_string(TensorDType dtype) {
    const auto size = element_size(dtype);
    const char kind = dtype.code == TensorDTypeCode::Bool   ? 'b'
                      : dtype.code == TensorDTypeCode::Int  ? 'i'
                      : dtype.code == TensorDTypeCode::UInt ? 'u'
                                                            : 'f';
    const char byte_order = size == 1                                    ? '|'
                            : std::endian::native == std::endian::little ? '<'
                                                                         : '>';
    return std::string(1, byte_order) + kind + std::to_string(size);
}

struct ParsedDType {
    TensorDType dtype;
    bool swap_bytes;
};

ParsedDType parse_dtype(std::string_view text) {
    if (text.size() < 3)
        throw std::invalid_argument("invalid arraycodec numpy dtype: " + std::string(text));
    std::size_t size = 0;
    const auto number = text.substr(2);
    const auto [end, error] = std::from_chars(number.data(), number.data() + number.size(), size);
    if (error != std::errc{} || end != number.data() + number.size() || !size)
        throw std::invalid_argument("invalid arraycodec numpy dtype width: " + std::string(text));
    if (size > 8)
        throw UnsupportedError("unsupported arraycodec numpy dtype width: " + std::string(text));

    TensorDType dtype{};
    switch (text[1]) {
    case 'b':
        dtype = TensorDType{.code = TensorDTypeCode::Bool, .bits = 8, .lanes = 1};
        break;
    case 'i':
        dtype = TensorDType{
            .code = TensorDTypeCode::Int, .bits = static_cast<std::uint8_t>(size * 8), .lanes = 1};
        break;
    case 'u':
        dtype = TensorDType{
            .code = TensorDTypeCode::UInt, .bits = static_cast<std::uint8_t>(size * 8), .lanes = 1};
        break;
    case 'f':
        dtype = TensorDType{.code = TensorDTypeCode::Float,
                            .bits = static_cast<std::uint8_t>(size * 8),
                            .lanes = 1};
        break;
    default:
        throw UnsupportedError("unsupported arraycodec numpy dtype: " + std::string(text));
    }
    if (size > 8 || element_size(dtype) != size || (text[1] == 'b' && size != 1))
        throw UnsupportedError("unsupported arraycodec numpy dtype width: " + std::string(text));
    const auto order = text[0];
    if ((size == 1 && order != '|') || (size != 1 && order != '<' && order != '>' && order != '='))
        throw std::invalid_argument("invalid arraycodec numpy byte order: " + std::string(text));
    const bool swap = size > 1 && order != '=' &&
                      ((order == '<') != (std::endian::native == std::endian::little));
    return ParsedDType{.dtype = dtype, .swap_bytes = swap};
}

struct ArrayRecord {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> data;

    MSGPACK_DEFINE_ARRAY(dtype, shape, data);
};

struct MessagePackBuffer {
    std::vector<std::uint8_t> bytes;

    void write(const char* data, std::size_t size) {
        if (size) {
            const auto* first = reinterpret_cast<const std::uint8_t*>(data);
            bytes.insert(bytes.end(), first, first + size);
        }
    }
};

std::vector<std::uint8_t> serialize(const Tensor& tensor) {
    const auto shape = tensor.shape();
    const auto packed = tensor.to_buffer();
    const auto bytes = packed.bytes();
    const ArrayRecord record{
        .dtype = dtype_string(tensor.dtype()),
        .shape = {shape.begin(), shape.end()},
        .data = {bytes.begin(), bytes.end()},
    };
    MessagePackBuffer output;
    msgpack::pack(output, record);
    return std::move(output.bytes);
}

std::shared_ptr<const Tensor> deserialize(const std::vector<std::uint8_t>& payload) {
    msgpack::object_handle handle;
    std::size_t offset = 0;
    try {
        handle = msgpack::unpack(
            reinterpret_cast<const char*>(payload.data()), payload.size(), offset,
            [](msgpack::type::object_type, std::size_t, void*) { return true; }, nullptr,
            msgpack::unpack_limit(payload.size(), 0, payload.size(), payload.size(), 0, 2));
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("invalid arraycodec MessagePack: ") + error.what());
    }
    const auto& object = handle.get();
    if (offset != payload.size() || object.type != msgpack::type::ARRAY ||
        object.via.array.size != 3)
        throw std::invalid_argument(
            "arraycodec record must be [dtype, shape, binary data]: consumed=" +
            std::to_string(offset) + "/" + std::to_string(payload.size()) +
            ", type=" + std::to_string(static_cast<int>(object.type)) +
            (object.type == msgpack::type::ARRAY
                 ? ", elements=" + std::to_string(object.via.array.size)
                 : ""));
    ArrayRecord record;
    try {
        object.convert(record);
    } catch (const msgpack::type_error& error) {
        throw std::invalid_argument(std::string("invalid arraycodec record: ") + error.what());
    }
    const auto parsed = parse_dtype(record.dtype);
    std::size_t count = 1;
    for (const auto dimension : record.shape) {
        if (dimension < 0)
            throw std::invalid_argument("invalid arraycodec shape dimension: " +
                                        std::to_string(dimension));
        const auto n = static_cast<std::uint64_t>(dimension);
        if (n && count > std::numeric_limits<std::size_t>::max() / n)
            throw std::overflow_error("arraycodec shape overflow: dim=" +
                                      std::to_string(dimension));
        count *= static_cast<std::size_t>(n);
    }
    const auto item = element_size(parsed.dtype);
    if (count > std::numeric_limits<std::size_t>::max() / item)
        throw std::overflow_error("arraycodec data length overflow: elements=" +
                                  std::to_string(count) + ", item_size=" + std::to_string(item));
    if (record.data.size() != count * item)
        throw std::invalid_argument(
            "arraycodec data length does not match dtype and shape: got " +
            std::to_string(record.data.size()) + ", expected " + std::to_string(count * item) +
            " (dtype=" + record.dtype + ")");
    if (parsed.swap_bytes)
        for (std::size_t offset = 0; offset < record.data.size(); offset += item)
            std::reverse(record.data.begin() + offset, record.data.begin() + offset + item);
    return Tensor::from_buffer(Buffer::from_vector(std::move(record.data)), parsed.dtype,
                               std::move(record.shape));
}

} // namespace

void ArrayCodecEncoder::configure() {
    if (state_ != CodecState::Unconfigured)
        throw std::logic_error("arraycodec encoder is not unconfigured");
    emit_config_ = true;
    state_ = CodecState::Configured;
}

void ArrayCodecEncoder::encode(DataSample frame) {
    if (state_ != CodecState::Configured)
        throw std::logic_error("arraycodec encoder is not configured");
    const auto* tensor = std::get_if<std::shared_ptr<const Tensor>>(&frame.value);
    if (!tensor || !*tensor)
        throw std::invalid_argument("arraycodec encoder expects a Tensor");
    auto payload = serialize(**tensor);
    EncodedDataSample sample;
    if (emit_config_)
        sample.config = DataConfig{.codec_uri = std::string(CodecUri)};
    sample.packet = Packet{
        .data = std::move(payload), .timestamp = frame.timestamp, .duration = frame.duration};
    output_.push_back(std::move(sample));
    emit_config_ = false;
}

std::optional<EncodedDataSample> ArrayCodecEncoder::try_receive() {
    if (output_.empty())
        return std::nullopt;
    auto sample = std::move(output_.front());
    output_.pop_front();
    return sample;
}

utils::Task<void> ArrayCodecEncoder::flush() {
    if (state_ != CodecState::Configured)
        throw std::logic_error("arraycodec encoder is not configured");
    co_return;
}

void ArrayCodecEncoder::reset() {
    if (state_ == CodecState::Closed)
        throw std::logic_error("arraycodec encoder is closed");
    output_.clear();
    emit_config_ = true;
    state_ = CodecState::Unconfigured;
}

void ArrayCodecEncoder::close() noexcept {
    output_.clear();
    state_ = CodecState::Closed;
}

void ArrayCodecDecoder::decode(EncodedDataSample sample) {
    if (state_ == CodecState::Closed)
        throw std::logic_error("arraycodec decoder is closed");
    if (!sample.config && !sample.packet)
        throw std::invalid_argument("empty arraycodec sample");
    if (sample.config) {
        if (sample.config->codec_uri != CodecUri || !sample.config->codec_privdata.empty())
            throw std::invalid_argument("unsupported arraycodec decoder configuration: uri=" +
                                        sample.config->codec_uri + ", privdata=" +
                                        std::to_string(sample.config->codec_privdata.size()) +
                                        " bytes");
        state_ = CodecState::Configured;
    }
    if (!sample.packet)
        return;
    if (state_ != CodecState::Configured)
        throw std::logic_error("arraycodec decoder requires a configuration");
    auto& packet = *sample.packet;
    output_.push_back({.value = Value{deserialize(packet.data)},
                       .timestamp = packet.timestamp,
                       .duration = packet.duration});
}

std::optional<DataSample> ArrayCodecDecoder::try_receive() {
    if (output_.empty())
        return std::nullopt;
    auto frame = std::move(output_.front());
    output_.pop_front();
    return frame;
}

utils::Task<void> ArrayCodecDecoder::flush() {
    if (state_ != CodecState::Configured)
        throw std::logic_error("arraycodec decoder is not configured");
    co_return;
}

void ArrayCodecDecoder::reset() {
    if (state_ == CodecState::Closed)
        throw std::logic_error("arraycodec decoder is closed");
    output_.clear();
    state_ = CodecState::Unconfigured;
}

void ArrayCodecDecoder::close() noexcept {
    output_.clear();
    state_ = CodecState::Closed;
}

void register_data_arraycodec(DatasetCodecRegistry& registry) {
    registry.register_encoder("arraycodec",
                              EncoderRegistration{
                                  .codecs = {std::string(CodecUri)},
                                  .factory =
                                      [](std::string_view, const ColumnCreateOptions&) {
                                          // TODO: Honor encoder options and device placement.
                                          // Serialization currently stages through CPU memory.
                                          return std::make_unique<codecs::ArrayCodecEncoder>();
                                      },
                              });
    registry.register_decoder("arraycodec",
                              DecoderRegistration{
                                  .codecs = {std::string(CodecUri)},
                                  .factory =
                                      [](std::string_view, const ColumnOpenOptions&) {
                                          // TODO: Honor decoder options and allocate decoded
                                          // tensors on the requested device.
                                          return std::make_unique<codecs::ArrayCodecDecoder>();
                                      },
                              });
    registry.register_default_encoder(DataType::Tensor, "arraycodec");
    registry.register_default_decoder(DataType::Tensor, "arraycodec");
}

} // namespace mpds::codecs
