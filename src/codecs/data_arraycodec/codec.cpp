// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <jsoncons/json.hpp>
#include <jsoncons_ext/msgpack/msgpack.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mpds::codecs {
namespace {

// TODO: Provisional on-disk URI; finalize before stable format delivery.
// See docs/_internal/todos/arraycodec-uri.md.
constexpr std::string_view CodecUri = "urn:mpds:arraycodec";
using Json = jsoncons::ojson;

std::size_t element_size(DLDataType dtype) {
    if (dtype.lanes != 1 || dtype.bits % 8)
        throw UnsupportedError("arraycodec requires single-lane, byte-aligned tensor elements");
    const auto bits = dtype.bits;
    switch (dtype.code) {
    case kDLBool:
        if (bits == 8)
            return 1;
        break;
    case kDLInt:
    case kDLUInt:
        if (bits == 8 || bits == 16 || bits == 32 || bits == 64)
            return bits / 8;
        break;
    case kDLFloat:
        if (bits == 16 || bits == 32 || bits == 64)
            return bits / 8;
        break;
    default:
        break;
    }
    throw UnsupportedError("unsupported arraycodec tensor dtype");
}

std::string dtype_string(DLDataType dtype) {
    const auto size = element_size(dtype);
    const char kind = dtype.code == kDLBool   ? 'b'
                      : dtype.code == kDLInt  ? 'i'
                      : dtype.code == kDLUInt ? 'u'
                                              : 'f';
    const char byte_order = size == 1                                    ? '|'
                            : std::endian::native == std::endian::little ? '<'
                                                                         : '>';
    return std::string(1, byte_order) + kind + std::to_string(size);
}

struct ParsedDType {
    DLDataType dtype;
    bool swap_bytes;
};

ParsedDType parse_dtype(std::string_view text) {
    if (text.size() < 3)
        throw std::invalid_argument("invalid arraycodec numpy dtype");
    std::size_t size = 0;
    const auto number = text.substr(2);
    const auto [end, error] = std::from_chars(number.data(), number.data() + number.size(), size);
    if (error != std::errc{} || end != number.data() + number.size() || !size)
        throw std::invalid_argument("invalid arraycodec numpy dtype width");

    DLDataType dtype{};
    switch (text[1]) {
    case 'b':
        dtype = DLDataType{.code = kDLBool, .bits = 8, .lanes = 1};
        break;
    case 'i':
        dtype = DLDataType{.code = kDLInt, .bits = static_cast<std::uint8_t>(size * 8), .lanes = 1};
        break;
    case 'u':
        dtype =
            DLDataType{.code = kDLUInt, .bits = static_cast<std::uint8_t>(size * 8), .lanes = 1};
        break;
    case 'f':
        dtype =
            DLDataType{.code = kDLFloat, .bits = static_cast<std::uint8_t>(size * 8), .lanes = 1};
        break;
    default:
        throw UnsupportedError("arraycodec numpy dtype is not representable in DLPack");
    }
    if (size > 8 || element_size(dtype) != size || (text[1] == 'b' && size != 1))
        throw UnsupportedError("unsupported arraycodec numpy dtype width");
    const auto order = text[0];
    if ((size == 1 && order != '|') || (size != 1 && order != '<' && order != '>' && order != '='))
        throw std::invalid_argument("invalid arraycodec numpy byte order");
    const bool swap = size > 1 && order != '=' &&
                      ((order == '<') != (std::endian::native == std::endian::little));
    return ParsedDType{.dtype = dtype, .swap_bytes = swap};
}

std::size_t element_count(const DLTensor& view) {
    if (view.ndim < 0 || (view.ndim && !view.shape))
        throw std::invalid_argument("invalid arraycodec tensor shape");
    std::size_t count = 1;
    for (int i = 0; i < view.ndim; ++i) {
        if (view.shape[i] < 0)
            throw std::invalid_argument("negative arraycodec tensor dimension");
        auto dim = static_cast<std::size_t>(view.shape[i]);
        if (dim && count > std::numeric_limits<std::size_t>::max() / dim)
            throw std::overflow_error("arraycodec tensor element count overflow");
        count *= dim;
    }
    return count;
}

Bytes pack_tensor(const Tensor& tensor) {
    const auto cpu = tensor.to_cpu();
    const auto& view = cpu->view();
    const auto item = element_size(view.dtype);
    const auto count = element_count(view);
    if (count > std::numeric_limits<std::size_t>::max() / item)
        throw std::overflow_error("arraycodec tensor byte count overflow");
    Bytes bytes(count * item);
    if (bytes.empty())
        return bytes;

    const auto* source = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    bool contiguous = true;
    std::size_t stride = 1;
    for (int i = view.ndim; i-- > 0;) {
        if (view.strides && view.strides[i] != static_cast<std::int64_t>(stride)) {
            contiguous = false;
            break;
        }
        const auto dim = static_cast<std::size_t>(view.shape[i]);
        if (dim && stride > std::numeric_limits<std::size_t>::max() / dim) {
            contiguous = false;
            break;
        }
        stride *= dim;
    }
    if (contiguous) {
        std::memcpy(bytes.data(), source, bytes.size());
    } else {
        std::vector<std::size_t> coords(view.ndim, 0);
        for (std::size_t n = 0; n < count; ++n) {
            std::size_t index = 0;
            for (int axis = 0; axis < view.ndim; ++axis) {
                const auto step = view.strides ? static_cast<std::size_t>(view.strides[axis]) : 0;
                index += coords[axis] * step;
            }
            std::memcpy(bytes.data() + n * item, source + index * item, item);
            for (int axis = view.ndim; axis-- > 0;) {
                if (++coords[axis] < static_cast<std::size_t>(view.shape[axis]))
                    break;
                coords[axis] = 0;
            }
        }
    }
    return bytes;
}

Bytes serialize(const Tensor& tensor) {
    const auto& view = tensor.view();
    Json record = Json::array();
    record.push_back(dtype_string(view.dtype));
    Json shape = Json::array();
    for (int axis = 0; axis < view.ndim; ++axis)
        shape.push_back(static_cast<std::uint64_t>(view.shape[axis]));
    record.push_back(std::move(shape));
    record.emplace_back(jsoncons::byte_string_arg, pack_tensor(tensor));
    Bytes payload;
    jsoncons::msgpack::encode_msgpack(record, payload);
    return payload;
}

std::shared_ptr<const Tensor> deserialize(const Bytes& payload) {
    Json record;
    try {
        record = jsoncons::msgpack::decode_msgpack<Json>(payload);
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("invalid arraycodec MessagePack: ") + error.what());
    }
    if (!record.is_array() || record.size() != 3 || !record[0].is_string() ||
        !record[1].is_array() || !record[2].is_byte_string())
        throw std::invalid_argument("arraycodec record must be [dtype, shape, binary data]");

    const auto parsed = parse_dtype(record[0].as<std::string>());
    std::vector<std::int64_t> shape;
    std::size_t count = 1;
    for (const auto& dimension : record[1].array_range()) {
        if ((!dimension.is_uint64() && !dimension.is_int64()) ||
            (dimension.is_int64() && dimension.as<std::int64_t>() < 0))
            throw std::invalid_argument("invalid arraycodec shape dimension");
        const auto n = dimension.as<std::uint64_t>();
        if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
            (n && count > std::numeric_limits<std::size_t>::max() / n))
            throw std::overflow_error("arraycodec shape overflow");
        count *= static_cast<std::size_t>(n);
        shape.push_back(static_cast<std::int64_t>(n));
    }
    const auto item = element_size(parsed.dtype);
    if (count > std::numeric_limits<std::size_t>::max() / item)
        throw std::overflow_error("arraycodec data length overflow");
    auto data = record[2].as<Bytes>();
    if (data.size() != count * item)
        throw std::invalid_argument("arraycodec data length does not match dtype and shape");
    if (parsed.swap_bytes)
        for (std::size_t offset = 0; offset < data.size(); offset += item)
            std::reverse(data.begin() + offset, data.begin() + offset + item);
    return Tensor::from_buffer(Buffer::from_vector(std::move(data)), parsed.dtype,
                               std::move(shape));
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
            throw std::invalid_argument("unsupported arraycodec decoder configuration");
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
    registry.register_encoder(
        "arraycodec",
        EncoderRegistration{
            .codecs = {std::string(CodecUri)},
            .factory =
                [](std::string_view, const ColumnCreateOptions& options) {
                    if (!options.encoder_options.empty() ||
                        (options.device && options.device->type != DeviceType::CPU &&
                         options.device->type != DeviceType::Auto))
                        throw std::invalid_argument(
                            "arraycodec encoder does not support options or device selection");
                    return std::make_unique<codecs::ArrayCodecEncoder>();
                },
        });
    registry.register_decoder(
        "arraycodec",
        DecoderRegistration{
            .codecs = {std::string(CodecUri)},
            .factory =
                [](std::string_view, const ColumnOpenOptions& options) {
                    if (!options.decoder_options.empty() ||
                        (options.device && options.device->type != DeviceType::CPU &&
                         options.device->type != DeviceType::Auto))
                        throw std::invalid_argument(
                            "arraycodec decoder does not support options or device selection");
                    return std::make_unique<codecs::ArrayCodecDecoder>();
                },
        });
    registry.register_default_encoder(DataType::Tensor, "arraycodec");
    registry.register_default_decoder(DataType::Tensor, "arraycodec");
}

} // namespace mpds::codecs
