#include "mpds/codecs/data_json.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/io.hpp"
#include <cassert>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

using namespace mpds;

void test_main(int, char**) {
    codecs::JsonEncoder encoder;
    codecs::JsonDecoder decoder;
    encoder.configure();
    Object annotation = Object::object();
    annotation["label"] = "car";
    annotation["confidence"] = 0.98;
    annotation["tags"] = Object::array({"road", "vehicle"});
    const utils::Fraction timestamp{1, 25};
    encoder.encode({
        .value = DataValue{annotation},
        .timestamp = timestamp,
    });
    encoder.flush().get();
    auto encoded = encoder.try_receive();
    assert(encoded && encoded->config && encoded->packet);
    assert(encoded->config->codec_uri == "urn:ietf:rfc:8259");
    assert(!encoder.try_receive());

    // Compose JSON and an existing, independently encoded H.264 stream.
    std::ifstream fixture(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    assert(fixture.good());
    auto source_file = std::make_shared<utils::MemoryFile>();
    const Bytes source_bytes(std::istreambuf_iterator<char>{fixture}, {});
    source_file->write_at(0, source_bytes);
    container::MP4Container source(source_file);
    auto file = std::make_shared<utils::MemoryFile>();
    {
        container::MP4Container mp4(file, container::MP4Container::Mode::Write);
        auto video_info = source.tracks().at(1);
        video_info.title = "camera";
        const auto video_track = mp4.add_track(video_info);
        const auto json_track = mp4.add_track({
            .title = "annotations",
            .kind = container::TrackKind::Data,
            .timescale = 1000,
        });
        for (std::size_t i = 0; i < 5; ++i)
            mp4.write(video_track, source.read(1, i));
        mp4.write(json_track, {
                                  .config = codecs::CodecConfig{*encoded->config},
                                  .packet = std::move(encoded->packet),
                              });
        // A second packet can reuse the description without duplicating stsd.
        encoder.encode({
            .value = DataValue{annotation},
            .timestamp = utils::Fraction{2, 25},
        });
        auto second = encoder.try_receive();
        assert(second && !second->config);
        mp4.write(json_track, {.packet = std::move(second->packet)});
        mp4.finalize();
    }

    container::MP4Container mp4(file);
    auto video_track = mp4.find_track_by_title("camera");
    auto json_track = mp4.find_track_by_title("annotations");
    assert(video_track && json_track);
    assert(mp4.count_samples(*video_track) == 5);
    assert(mp4.count_samples(*json_track) == 2);
    assert(mp4.tracks().at(*json_track).kind == container::TrackKind::Data);

    const auto first = mp4.read(*json_track, 0);
    assert(first.config && first.packet);
    assert(std::get<codecs::DataConfig>(*first.config).codec_uri == "urn:ietf:rfc:8259");
    decoder.decode({
        .config = std::get<codecs::DataConfig>(*first.config),
        .packet = first.packet,
    });
    auto decoded = decoder.try_receive();
    assert(decoded && decoded->timestamp == timestamp);
    assert(std::get<Object>(decoded->value) == annotation);
    auto next = mp4.read(*json_track, 1, false);
    assert(!next.config && next.packet);
    decoder.decode({.packet = std::move(next.packet)});
    decoded = decoder.try_receive();
    assert(decoded && std::get<Object>(decoded->value) == annotation);
    decoder.flush().get();
    assert(!decoder.try_receive());

    // Codec input contract: JSON requires a structured value; corrupted JSON
    // must fail at the codec boundary instead of silently becoming a string.
    bool rejected = false;
    try {
        encoder.encode({
            .value = DataValue{Scalar{std::string{"not an object"}}},
            .timestamp = timestamp,
        });
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    rejected = false;
    try {
        codecs::JsonDecoder fresh;
        fresh.decode({
            .config = codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"},
            .packet = Packet{.data = {'{', 'x', '}'}, .timestamp = timestamp},
        });
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // Generic data codecs may persist arbitrary binary initialization data.
    // A new configuration on the same track creates a new stsd entry.
    auto binary_file = std::make_shared<utils::MemoryFile>();
    const codecs::DataConfig binary_a{
        .codec_uri = "urn:example:array:1",
        .codec_privdata = {0, 1, 255, 0},
    };
    const codecs::DataConfig binary_b{
        .codec_uri = "urn:example:array:2",
        .codec_privdata = {9, 8, 7},
    };
    {
        container::MP4Container writer(binary_file, container::MP4Container::Mode::Write);
        const auto track =
            writer.add_track({.title = "arrays", .kind = container::TrackKind::Data, .timescale = 1000});
        writer.write(track, {.config = codecs::CodecConfig{binary_a}, .packet = std::nullopt});
        assert(writer.count_samples(track) == 0);
        writer.write(track, {
                                .packet = Packet{.data = {0x10}, .timestamp = utils::Fraction{}},
                            });
        writer.write(track, {.config = codecs::CodecConfig{binary_b}, .packet = std::nullopt});
        writer.write(track,
                     {
                         .packet = Packet{.data = {0x20}, .timestamp = utils::Fraction{1, 1000}},
                     });
        writer.write(track,
                     {
                         .config = codecs::CodecConfig{binary_a},
                         .packet = Packet{.data = {0x30}, .timestamp = utils::Fraction{2, 1000}},
                     });
        writer.finalize();
    }
    container::MP4Container binary_reader(binary_file);
    assert(std::get<codecs::DataConfig>(*binary_reader.read(0, 0).config) == binary_a);
    assert(std::get<codecs::DataConfig>(*binary_reader.read(0, 1).config) == binary_b);
    assert(std::get<codecs::DataConfig>(*binary_reader.read(0, 2).config) == binary_a);
}
