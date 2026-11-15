#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"
#include "mpds/utils/io.hpp"
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mpds;

namespace {

template <typename F> void rejects(F&& f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception&) {
        caught = true;
    }
    assert(caught);
}

void check_tensor(const Tensor& tensor, const std::vector<std::int64_t>& shape,
                  DLDataType dtype, const Bytes& bytes) {
    const auto& view = tensor.view();
    assert(view.ndim == static_cast<int>(shape.size()));
    for (int i = 0; i < view.ndim; ++i)
        assert(view.shape[i] == shape[i]);
    assert(view.dtype.code == dtype.code && view.dtype.bits == dtype.bits);
    assert(view.dtype.lanes == 1 && view.device.device_type == kDLCPU);
    auto byte_count = bytes.size();
    if (byte_count) {
        const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        assert(Bytes(data, data + byte_count) == bytes);
    }
}

} // namespace

void test_main(int, char**) {
    const DLDataType i16{.code = kDLInt, .bits = 16, .lanes = 1};
    const DLDataType u8{.code = kDLUInt, .bits = 8, .lanes = 1};
    const auto timestamp = Timestamp{3, 25};
    Bytes values;
    for (std::uint8_t i = 0; i < 12; ++i) {
        values.push_back(i);
        values.push_back(0);
    }
    Tensor original(Buffer::from_vector(values), i16, {3, 4});

    codecs::ArrayCodecEncoder encoder;
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    rejects([&] { encoder.encode({.value = original, .timestamp = timestamp}); });
    encoder.configure();
    encoder.encode({.value = original, .timestamp = timestamp});
    auto encoded = encoder.try_receive();
    assert(encoded && encoded->packet && encoded->config);
    assert(encoded->config->codec_uri == "urn:mpds:arraycodec");
    assert(encoded->packet->timestamp == timestamp);
    assert(!encoder.try_receive());

    // This fixture was produced by the original Python msgspec ArrayCodec:
    // ArrayCodec.dumps(numpy.arange(12, dtype="<i2").reshape(3, 4)).
    std::ifstream fixture(std::string(MPDS_FIXTURE_DIR) + "/python_arraycodec.msgpack",
                          std::ios::binary);
    assert(fixture.good());
    const Bytes expected{std::istreambuf_iterator<char>{fixture}, {}};
    assert(encoded->packet->data == expected);
    encoder.flush().get();

    codecs::ArrayCodecDecoder decoder;
    decoder.decode({.config = encoded->config, .packet = encoded->packet});
    auto decoded = decoder.try_receive();
    assert(decoded && decoded->timestamp == timestamp);
    check_tensor(std::get<Tensor>(decoded->value), {3, 4}, i16, values);
    assert(!decoder.try_receive());
    decoder.flush().get();

    // Read an independently encoded Python record, rather than just our own output.
    decoder.reset();
    decoder.decode({.config = codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"},
                    .packet = Packet{.data = expected, .timestamp = timestamp}});
    check_tensor(std::get<Tensor>(decoder.try_receive()->value), {3, 4}, i16, values);

    // Python's NumPy >i2 representation must be converted to native byte order.
    const Bytes big_endian{0x93, 0xa3, '>', 'i', '2', 0x91, 0x02, 0xc4, 0x04,
                           0x00, 0x01, 0x00, 0x02};
    decoder.decode({.packet = Packet{.data = big_endian, .timestamp = timestamp}});
    const Bytes host_endian = std::endian::native == std::endian::little
                                  ? Bytes{1, 0, 2, 0} : Bytes{0, 1, 0, 2};
    check_tensor(std::get<Tensor>(decoder.try_receive()->value), {2}, i16, host_endian);

    // Non-contiguous (padded) tensor is serialized in logical C order.
    Tensor padded(Buffer::from_vector({1, 2, 255, 255, 3, 4, 255, 255}), u8,
                  {2, 2}, {4, 1});
    encoder.encode({.value = padded, .timestamp = timestamp});
    auto second = encoder.try_receive();
    assert(second && !second->config);
    decoder.decode({.packet = second->packet});
    check_tensor(std::get<Tensor>(decoder.try_receive()->value), {2, 2}, u8,
                 {1, 2, 3, 4});

    // Scalar and empty-dimension tensors are supported at the codec boundary.
    for (const auto& shape : {std::vector<std::int64_t>{},
                             std::vector<std::int64_t>{0, 3}}) {
        auto bytes = shape.empty() ? Bytes{42} : Bytes{};
        Tensor value(Buffer::from_vector(bytes), u8, shape);
        encoder.encode({.value = value, .timestamp = timestamp});
        decoder.decode({.packet = encoder.try_receive()->packet});
        check_tensor(std::get<Tensor>(decoder.try_receive()->value), shape, u8, bytes);
    }

    // Dtype must not be guessed from the bytes. Reject malformed packets and values.
    rejects([&] {
        encoder.encode({.value = Value{Object::parse("{}")}, .timestamp = timestamp});
    });
    rejects([&] {
        decoder.decode({.packet = Packet{.data = {0x93, 0xa0}, .timestamp = timestamp}});
    });
    rejects([&] {
        decoder.decode({.config = codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}});
    });

    auto registry = DatasetCodecRegistry::defaults();
    auto selected = registry->make_encoder(
        DType{TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}},
        ColumnCreateOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataEncoder>>(selected));
    assert(dynamic_cast<codecs::ArrayCodecEncoder*>(
               std::get<std::unique_ptr<codecs::DataEncoder>>(selected).get()));
    auto selected_decoder = registry->make_decoder(
        DType{TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}},
        codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"}},
        ColumnOpenOptions{});
    assert(dynamic_cast<codecs::ArrayCodecDecoder*>(
        std::get<std::unique_ptr<codecs::DataDecoder>>(selected_decoder).get()));

    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions options;
    options.spec.columns.emplace("array", TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16});
    {
        auto writer = Dataset::create(file, std::move(options)).get();
        writer->write(timestamp, Row{{"array", original}}).get();
        writer->close().get();
    }
    {
        auto reader = Dataset::open(file).get();
        check_tensor(std::get<Tensor>(reader->read(timestamp).get().at("array")),
                     {3, 4}, i16, values);
        reader->close().get();
    }

    // v1 metadata identifies arraycodec by MIME type, without dtype/shape.
    // The compatibility resolver infers the tensor spec from its first packet.
    auto legacy_file = std::make_shared<utils::MemoryFile>();
    {
        container::MP4Container storage(legacy_file, container::MP4Container::Mode::Write);
        const auto track = storage.add_track({.title = "array",
                                              .kind = container::TrackKind::Data,
                                              .timescale = 1000});
        storage.write(track, {
            .config = codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"}},
            .packet = Packet{.data = expected, .timestamp = timestamp},
        });
        storage.set_metadata("mpds_metadata",
            R"({"version":"1.1.0","features":{"array":{"type":"application/vnd.mpds.arraycodec","index":0}}})");
        storage.finalize();
    }
    {
        auto reader = Dataset::open(legacy_file).get();
        assert(reader->spec().columns.at("array") ==
               DType(TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}));
        check_tensor(std::get<Tensor>(reader->read(timestamp).get().at("array")),
                     {3, 4}, i16, values);
        reader->close().get();
    }

    encoder.reset();
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    encoder.configure();
    encoder.encode({.value = original, .timestamp = timestamp});
    assert(encoder.try_receive()->config.has_value());
    encoder.close();
    decoder.close();
    assert(encoder.state() == codecs::CodecState::Closed);
    assert(decoder.state() == codecs::CodecState::Closed);
    rejects([&] { encoder.configure(); });
    rejects([&] { decoder.reset(); });
}
