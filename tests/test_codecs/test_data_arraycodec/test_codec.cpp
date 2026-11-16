#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/utils/io.hpp"

#include <cassert>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace mpds;

namespace {

template <class F> void rejects(F fn) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    assert(caught);
}

void check_tensor(const Tensor& value, const Bytes& expected) {
    const auto& tensor = value.view();
    assert(tensor.ndim == 2 && tensor.shape[0] == 3 && tensor.shape[1] == 4);
    assert(tensor.dtype.code == kDLInt && tensor.dtype.bits == 16);
    const auto* data = static_cast<const std::uint8_t*>(tensor.data) + tensor.byte_offset;
    assert(Bytes(data, data + expected.size()) == expected);
}

} // namespace

void test_main(int, char**) {
    const DLDataType dtype{.code = kDLInt, .bits = 16, .lanes = 1};
    const Timestamp time{3, 25};
    Bytes values;
    for (std::uint8_t i = 0; i < 12; ++i) {
        values.push_back(i);
        values.push_back(0);
    }
    const Tensor source(Buffer::from_vector(values), dtype, {3, 4});

    codecs::ArrayCodecEncoder encoder;
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    rejects([&] { encoder.encode({.value = source, .timestamp = time}); });
    encoder.configure();
    encoder.encode({.value = source, .timestamp = time});
    auto sample = encoder.try_receive();
    assert(sample && sample->packet && sample->config);
    assert(sample->config->codec_uri == "urn:mpds:arraycodec");
    assert(!encoder.try_receive());

    codecs::ArrayCodecDecoder decoder;
    decoder.decode({.config = sample->config, .packet = sample->packet});
    auto decoded = decoder.try_receive();
    assert(decoded && decoded->timestamp == time);
    check_tensor(std::get<Tensor>(decoded->value), values);
    decoder.flush().get();
    encoder.flush().get();

    const auto registry = DatasetCodecRegistry::defaults();
    auto selected = registry->make_encoder(
        DType{TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}},
        ColumnCreateOptions{});
    assert(dynamic_cast<codecs::ArrayCodecEncoder*>(
        std::get<std::unique_ptr<codecs::DataEncoder>>(selected).get()));
    auto selected_decoder = registry->make_decoder(
        DType{TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}},
        codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:mpds:arraycodec"}},
        ColumnOpenOptions{});
    assert(dynamic_cast<codecs::ArrayCodecDecoder*>(
        std::get<std::unique_ptr<codecs::DataDecoder>>(selected_decoder).get()));

    auto storage = std::make_shared<utils::MemoryFile>();
    CreateOptions options;
    options.spec.columns.emplace("array", TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16});
    {
        auto writer = Dataset::create(storage, std::move(options)).get();
        writer->write(time, Row{{"array", source}}).get();
        writer->close().get();
    }
    {
        auto reader = Dataset::open(storage).get();
        check_tensor(std::get<Tensor>(reader->read(time).get().at("array")), values);
        reader->close().get();
    }

    // Integration only: the v1 resolver infers tensor shape/dtype from the
    // sample. Wire-format edge cases belong exclusively to test_protocol.cpp.
    auto legacy = std::make_shared<utils::MemoryFile>();
    {
        container::MP4Container writer(legacy, container::MP4Container::Mode::Write);
        const auto track = writer.add_track({.title = "array",
                                              .kind = container::TrackKind::Data,
                                              .timescale = 1000});
        writer.write(track, {
            .config = codecs::CodecConfig{*sample->config},
            .packet = sample->packet,
        });
        writer.set_metadata("mpds_metadata",
            R"({"version":"1.1.0","features":{"array":{"type":"application/vnd.mpds.arraycodec","index":0}}})");
        writer.finalize();
    }
    {
        auto reader = Dataset::open(legacy).get();
        assert(reader->spec().columns.at("array") ==
               DType(TensorSpec{.shape = {3, 4}, .dtype = DataType::Int16}));
        check_tensor(std::get<Tensor>(reader->read(time).get().at("array")), values);
        reader->close().get();
    }

    encoder.reset();
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    encoder.configure();
    encoder.encode({.value = source, .timestamp = time});
    assert(encoder.try_receive()->config.has_value());
    encoder.close();
    decoder.close();
    assert(encoder.state() == codecs::CodecState::Closed);
    assert(decoder.state() == codecs::CodecState::Closed);
    rejects([&] { encoder.configure(); });
    rejects([&] { decoder.reset(); });
}
