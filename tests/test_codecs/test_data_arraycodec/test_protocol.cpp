#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/datatypes/tensor.hpp"

#include <bit>
#include <cassert>
#include <cstdint>
#include <vector>

using namespace mpds;

namespace {

void check_tensor(const Tensor& tensor, const std::vector<std::int64_t>& shape,
                  DLDataType dtype, const Bytes& bytes) {
    const auto& view = tensor.view();
    assert(view.ndim == static_cast<int>(shape.size()));
    for (int i = 0; i < view.ndim; ++i)
        assert(view.shape[i] == shape[i]);
    assert(view.dtype.code == dtype.code && view.dtype.bits == dtype.bits);
    assert(view.dtype.lanes == 1 && view.device.device_type == kDLCPU);
    if (!bytes.empty()) {
        const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        assert(Bytes(data, data + bytes.size()) == bytes);
    }
}

template <class F> void rejects(F fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

} // namespace

void test_main(int, char**) {
    const DLDataType i16{.code = kDLInt, .bits = 16, .lanes = 1};
    const DLDataType u8{.code = kDLUInt, .bits = 8, .lanes = 1};
    constexpr auto time = utils::Fraction{3, 25};
    Bytes values;
    for (std::uint8_t i = 0; i < 12; ++i) {
        values.push_back(i);
        values.push_back(0);
    }

    // Golden wire bytes copied from the original Python msgspec ArrayCodec.
    // This protocol oracle is inline: it has no Dataset or file dependencies.
    const Bytes golden{
        0x93, 0xa3, 0x3c, 0x69, 0x32, 0x92, 0x03, 0x04, 0xc4, 0x18,
        0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00,
        0x05, 0x00, 0x06, 0x00, 0x07, 0x00, 0x08, 0x00, 0x09, 0x00,
        0x0a, 0x00, 0x0b, 0x00,
    };
    codecs::ArrayCodecEncoder encoder;
    encoder.configure();
    encoder.encode({.value = Tensor(Buffer::from_vector(values), i16, {3, 4}),
                    .timestamp = time});
    auto sample = encoder.try_receive();
    assert(sample && sample->packet && sample->config);
    assert(sample->config->codec_uri == "urn:mpds:arraycodec");
    assert(sample->packet->data == golden);

    codecs::ArrayCodecDecoder decoder;
    decoder.decode({
        .config = codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"},
        .packet = Packet{.data = golden, .timestamp = time},
    });
    auto decoded = decoder.try_receive();
    assert(decoded && decoded->timestamp == time);
    check_tensor(std::get<Tensor>(decoded->value), {3, 4}, i16, values);

    // The protocol explicitly carries dtype and shape, including endian
    // normalization, independently of any dataset schema.
    const Bytes big_endian{0x93, 0xa3, '>', 'i', '2', 0x91, 0x02, 0xc4, 0x04,
                           0x00, 0x01, 0x00, 0x02};
    decoder.decode({.packet = Packet{.data = big_endian, .timestamp = time}});
    const Bytes host_endian = std::endian::native == std::endian::little
                                  ? Bytes{1, 0, 2, 0} : Bytes{0, 1, 0, 2};
    check_tensor(std::get<Tensor>(decoder.try_receive()->value), {2}, i16, host_endian);

    Tensor padded(Buffer::from_vector({1, 2, 255, 255, 3, 4, 255, 255}), u8,
                  {2, 2}, {4, 1});
    encoder.encode({.value = padded, .timestamp = time});
    decoder.decode({.packet = encoder.try_receive()->packet});
    check_tensor(std::get<Tensor>(decoder.try_receive()->value), {2, 2}, u8,
                 {1, 2, 3, 4});

    for (const auto& shape : {std::vector<std::int64_t>{},
                             std::vector<std::int64_t>{0, 3}}) {
        const auto bytes = shape.empty() ? Bytes{42} : Bytes{};
        encoder.encode({.value = Tensor(Buffer::from_vector(bytes), u8, shape),
                        .timestamp = time});
        decoder.decode({.packet = encoder.try_receive()->packet});
        check_tensor(std::get<Tensor>(decoder.try_receive()->value), shape, u8, bytes);
    }

    rejects([&] {
        encoder.encode({.value = Value{Object::parse("{}")}, .timestamp = time});
    });
    rejects([&] {
        decoder.decode({.packet = Packet{.data = {0x93, 0xa0}, .timestamp = time}});
    });
    rejects([&] {
        decoder.decode({.config = codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}});
    });
}
