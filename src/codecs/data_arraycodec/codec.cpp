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

struct ArrayRecord {
    std::string dtype;
    std::vector<std::int64_t> shape;
    msgpack::type::raw_ref data;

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
    if (bytes.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("arraycodec payload exceeds MessagePack binary limit: " +
                                  std::to_string(bytes.size()) + " bytes");

    const ArrayRecord record{
        .dtype = tensor.dtype().to_string(),
        .shape = {shape.begin(), shape.end()},
        .data = {reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::uint32_t>(bytes.size())},
    };
    MessagePackBuffer output;
    output.bytes.reserve(bytes.size() + record.dtype.size() + shape.size() * 9 + 32);
    msgpack::pack(output, record);
    return std::move(output.bytes);
}

std::shared_ptr<const Tensor> deserialize(std::vector<std::uint8_t> payload) {
    auto owned = std::make_shared<std::vector<std::uint8_t>>(std::move(payload));
    msgpack::object_handle handle;
    std::size_t offset = 0;
    try {
        handle = msgpack::unpack(
            reinterpret_cast<const char*>(owned->data()), owned->size(), offset,
            [](msgpack::type::object_type, std::size_t, void*) { return true; }, nullptr,
            msgpack::unpack_limit(owned->size(), 0, owned->size(), owned->size(), 0, 2));
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("invalid arraycodec MessagePack: ") + error.what());
    }
    const auto& object = handle.get();
    if (offset != owned->size() || object.type != msgpack::type::ARRAY ||
        object.via.array.size != 3)
        throw std::invalid_argument(
            "arraycodec record must be [dtype, shape, binary data]: consumed=" +
            std::to_string(offset) + "/" + std::to_string(owned->size()) +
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
    auto dtype = TensorDType::parse(record.dtype);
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
    const auto item = dtype.byte_size();
    if (item && count > std::numeric_limits<std::size_t>::max() / item)
        throw std::overflow_error("arraycodec data length overflow: elements=" +
                                  std::to_string(count) + ", item_size=" + std::to_string(item));
    if (record.data.size != count * item)
        throw std::invalid_argument(
            "arraycodec data length does not match dtype and shape: got " +
            std::to_string(record.data.size) + ", expected " + std::to_string(count * item) +
            " (dtype=" + record.dtype + ")");

    const bool needs_swap =
        !dtype.descriptor.empty() &&
        (dtype.code == TensorDTypeCode::Int || dtype.code == TensorDTypeCode::UInt ||
         dtype.code == TensorDTypeCode::Float || dtype.code == TensorDTypeCode::Complex);
    if (record.data.size == 0) {
        if (needs_swap) {
            dtype.descriptor.clear();
            dtype.itemsize = 0;
        }
        return Tensor::from_buffer(Buffer::from_vector({}), std::move(dtype),
                                   std::move(record.shape));
    }

    const auto data_offset = static_cast<std::size_t>(
        reinterpret_cast<const std::uint8_t*>(record.data.ptr) - owned->data());
    if (needs_swap) {
        const std::size_t swap_unit =
            dtype.code == TensorDTypeCode::Complex ? item / 2 : item;
        auto* ptr = owned->data() + data_offset;
        for (std::size_t pos = 0; pos < record.data.size; pos += swap_unit)
            std::reverse(ptr + pos, ptr + pos + swap_unit);
        dtype.descriptor.clear();
        dtype.itemsize = 0;
    }
    auto buf = Buffer::wrap(owned, owned->data() + data_offset, record.data.size, {});
    return Tensor::from_buffer(std::move(buf), std::move(dtype), std::move(record.shape));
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
    output_.push_back({.value = Value{deserialize(std::move(packet.data))},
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
