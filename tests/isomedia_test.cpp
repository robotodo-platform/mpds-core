#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <deque>
#include <fstream>
#include <gpac/constants.h>
#include <gpac/tools.h>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

class ThrowingSizeFile final : public mpds::utils::FileIO {
  public:
    std::uint64_t size() const override {
        throw std::runtime_error("source storage size failed");
    }

    std::size_t read_at(std::uint64_t, std::span<std::uint8_t>) override {
        return 0;
    }

    void write_at(std::uint64_t, std::span<const std::uint8_t>) override {}

    void truncate(std::uint64_t) override {}

    void flush() override {}
};

class FailOnReadFile final : public mpds::utils::FileIO {
  public:
    explicit FailOnReadFile(std::shared_ptr<mpds::utils::MemoryFile> source)
        : source_(std::move(source)) {}

    std::uint64_t size() const override {
        return source_->size();
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> output) override {
        if (fail_reads)
            throw std::runtime_error("injected FileIO read failure");

        return source_->read_at(offset, output);
    }

    void write_at(std::uint64_t, std::span<const std::uint8_t>) override {
        throw std::logic_error("read-only test FileIO");
    }

    void truncate(std::uint64_t) override {
        throw std::logic_error("read-only test FileIO");
    }

    void flush() override {}

    bool fail_reads = false;

  private:
    std::shared_ptr<mpds::utils::MemoryFile> source_;
};

// Explicit test-only sample format; MP4Container does not invent one.
static mpds::av::SampleDescription opaque_description() {
    mpds::av::SampleDescription description;
    description.format = GF_4CC('m', 'e', 't', 't');
    description.mime_type = "application/octet-stream";
    return description;
}

static mpds::av::TrackInfo opaque_track(std::uint32_t timescale, std::uint32_t id = 0) {
    return {.id = id,
            .media_type = GF_4CC('m', 'e', 't', 'a'),
            .timescale = timescale,
            .descriptions = {opaque_description()}};
}

static mpds::av::TrackIndex opaque_data_track(mpds::av::MP4Container& writer,
                                              std::uint32_t timescale, std::uint32_t id = 0,
                                              std::string_view title = {}) {
    const auto track = writer.add_data_track(timescale, id, title);
    writer.add_sample_description(track, opaque_description());
    return track;
}

int main() {
    // Data tracks are configured explicitly, without synthetic codec parameters.
    {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(file, mpds::av::MP4Container::Mode::Write);
            const auto track = opaque_data_track(writer, 1000, 17);
            assert(writer.track_configured(track));
            bool rejected = false;
            try {
                writer.write_video_sample(track,
                                          {mpds::av::VideoDecoderConfig{"mp4v.6C", {}, 1, 1}, {}});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            assert(rejected);
            writer.write_data_sample(track, mpds::utils::Fraction(1, 100), {1, 2, 3});
            writer.finalize();
        }
        mpds::av::MP4Container reader(file);
        assert(reader.tracks().at(0).id == 17);
        assert(reader.tracks().at(0).descriptions.at(0).format == GF_4CC('m', 'e', 't', 't'));
        assert((reader.read_sample(0, 0).payload == mpds::Bytes{1, 2, 3}));
        bool rejected_video_packet = false;
        try {
            (void)reader.read_video_sample(0, 0);
        } catch (const std::invalid_argument&) {
            rejected_video_packet = true;
        }
        assert(rejected_video_packet);
    }

    // Independent descriptions share one track; GPAC owns the stsc mapping.
    {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(file, mpds::av::MP4Container::Mode::Write);
            const auto track = writer.add_data_track(1000, 47, "mixed");
            assert(!writer.track_configured(track));
            mpds::av::SampleDescription json;
            json.format = GF_4CC('m', 'e', 't', 't');
            json.mime_type = "application/json";
            json.text_config = "json test configuration";
            mpds::av::SampleDescription binary;
            binary.format = GF_4CC('u', 'r', 'i', 'm');
            binary.uri = "urn:uuid:00000000-0000-4000-8000-000000000001";
            binary.initialization_data = mpds::Bytes{0, 1, 2, 3};
            mpds::av::SampleDescription xml;
            xml.format = GF_4CC('m', 'e', 't', 'x');
            xml.xml_namespace = "urn:example:xml";
            mpds::av::SampleDescription unknown;
            unknown.format = GF_4CC('x', 'm', 'p', '1');
            unknown.extension = {0x21, 0x22, 0x23};
            assert(writer.add_sample_description(track, json) == 1);
            assert(writer.add_sample_description(track, binary) == 2);
            assert(writer.add_sample_description(track, xml) == 3);
            assert(writer.add_sample_description(track, unknown) == 4);
            bool ambiguous = false;
            try {
                writer.write_sample(track, {0, {0x11}});
            } catch (const std::invalid_argument&) {
                ambiguous = true;
            }
            assert(ambiguous && writer.count(track) == 0);
            for (std::uint32_t i = 0; i < 5; ++i) {
                const auto description = std::array<std::uint32_t, 5>{1, 2, 1, 3, 4}[i];
                writer.write_data_sample(track, mpds::utils::Fraction(i, 100),
                                         {static_cast<std::uint8_t>(i)}, description);
            }
            writer.finalize();
        }
        mpds::av::MP4Container reader(file);
        const auto info = reader.tracks().at(0);
        assert(info.descriptions.size() == 4 && info.title == "mixed");
        assert(info.descriptions[0].mime_type == "application/json");
        assert(info.descriptions[0].text_config == "json test configuration");
        assert(info.descriptions[1].uri == "urn:uuid:00000000-0000-4000-8000-000000000001");
        assert(info.descriptions[1].initialization_data == mpds::Bytes({0, 1, 2, 3}));
        assert(info.descriptions[2].xml_namespace == "urn:example:xml");
        assert(info.descriptions[3].extension == mpds::Bytes({0x21, 0x22, 0x23}));
        const auto fork = reader.fork_reader();
        for (std::size_t i = 0; i < 5; ++i) {
            const auto expected = std::array<std::uint32_t, 5>{1, 2, 1, 3, 4}[i];
            const auto a = reader.read_sample(0, i);
            const auto b = fork->read_sample(0, i);
            assert(a.description_index == expected && b.description_index == expected);
            assert(a.payload == b.payload && a.timestamp == b.timestamp);
        }
        auto remuxed = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(remuxed, mpds::av::MP4Container::Mode::Write);
            const auto track = writer.add_track(info);
            for (std::size_t i = 0; i < 5; ++i)
                writer.write_sample(track, reader.read_sample(0, i));
            writer.finalize();
        }
        mpds::av::MP4Container remux(remuxed);
        assert(remux.tracks()[0].descriptions[1].uri == info.descriptions[1].uri);
        assert(remux.tracks()[0].descriptions[3].extension == info.descriptions[3].extension);
        for (std::size_t i = 0; i < 5; ++i)
            assert(remux.read_sample(0, i).description_index ==
                   reader.read_sample(0, i).description_index);
    }

    // FileIO callback failures are checked through the supported container API.
    {
        bool failed = false;
        try {
            mpds::av::MP4Container container(std::make_shared<ThrowingSizeFile>());
        } catch (const std::runtime_error&) {
            failed = true;
        }
        assert(failed);
    }

    {
        auto backing = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(backing, mpds::av::MP4Container::Mode::Write);
            opaque_data_track(writer, 1000);
            writer.write_sample(0, {0, {1, 2, 3, 4}});
            writer.finalize();
        }

        auto fault = std::make_shared<FailOnReadFile>(backing);
        fault->fail_reads = true;
        bool open_failed = false;
        try {
            mpds::av::MP4Container invalid(fault);
        } catch (const std::runtime_error& error) {
            open_failed = std::string_view(error.what()) == "injected FileIO read failure";
        }
        assert(open_failed);

        fault->fail_reads = false;
        mpds::av::MP4Container reader(fault);
        fault->fail_reads = true;

        bool surfaced = false;
        try {
            (void)reader.read_sample(0, 0);
        } catch (const std::runtime_error& error) {
            surfaced = std::string_view(error.what()) == "injected FileIO read failure";
        }
        assert(surfaced);
    }

    {
        auto reused = std::make_shared<mpds::utils::MemoryFile>();
        reused->write_at(0, mpds::Bytes(4096, 0xaa));
        {
            mpds::av::MP4Container writer(reused, mpds::av::MP4Container::Mode::Write);
            opaque_data_track(writer, 1000);
            writer.write_sample(0, {0, {7, 8}});
            writer.finalize();
        }

        // A successful writer must not expose stale bytes from a previous
        // object that happened to occupy the same custom FileIO storage.
        assert(reused->size() < 4096);
        mpds::av::MP4Container reader(reused);
        assert(reader.count(0) == 1);
        assert((reader.read_sample(0, 0).payload == mpds::Bytes{7, 8}));
    }

    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(file, mpds::av::MP4Container::Mode::Write);
        assert(writer.add_track(opaque_track(1000, 37)) == 0);
        writer.set_metadata("mpds_metadata", "{\"test\":true}");
        writer.write_sample(0, {0, {1, 2, 3}});
        writer.write_sample(0, {10, {4, 5}});
        writer.finalize();
    }
    assert(file->size() > 0);
    mpds::av::MP4Container reader(file);
    assert(reader.metadata("mpds_metadata").has_value());
    assert(reader.metadata("mpds_metadata").value() == "{\"test\":true}");
    assert(!reader.metadata("missing").has_value());
    // GPAC must support physical track creation and late sample-description
    // creation without moving existing track indices, even when another track
    // receives samples first.
    {
        std::ifstream fixture(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
        assert(fixture.good());
        auto source_file = std::make_shared<mpds::utils::MemoryFile>();
        const std::vector<std::uint8_t> fixture_bytes(std::istreambuf_iterator<char>{fixture}, {});
        source_file->write_at(0, fixture_bytes);
        mpds::av::MP4Container source(source_file);
        auto h264 = source.video_config(1);
        auto changed = h264;
        ++changed.coded_width;
        const auto timescale = source.tracks().at(1).timescale;
        const auto first_video = source.read_sample(1, 0);
        // The reference MP4 marks an open-GOP H.264 recovery picture as
        // sync, although it is not an IDR and needs preceding reference
        // pictures. It cannot be used as an independent decode start.
        assert(source.read_sample(1, 10).keyframe);
        assert(source.find_sync_sample_index(1, 12) == 0);
        assert(source.fork_reader()->find_sync_sample_index(1, 12) == 0);
        auto output = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(output, mpds::av::MP4Container::Mode::Write);
            const auto video = writer.add_video_track(timescale, 23);
            const auto label = opaque_data_track(writer, 1000, 44);
            assert(video == 0 && label == 1);
            assert(!writer.track_configured(video) && writer.track_configured(label));
            assert(writer.tracks()[video].id == 23 && writer.tracks()[label].id == 44);
            bool duplicate_id = false;
            try {
                (void)opaque_data_track(writer, 1000, 23);
            } catch (const std::invalid_argument&) {
                duplicate_id = true;
            }
            assert(duplicate_id && writer.tracks().size() == 2);
            bool rejected = false;
            try {
                writer.write_video_sample(video, {});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            assert(rejected);
            rejected = false;
            try {
                writer.write_video_sample(video,
                                          {{}, mpds::av::Packet{{1}, mpds::utils::Fraction{}}});
            } catch (const std::logic_error&) {
                rejected = true;
            }
            assert(rejected);
            rejected = false;
            try {
                writer.write_sample(video, {0, {1}});
            } catch (const std::logic_error&) {
                rejected = true;
            }
            assert(rejected);
            rejected = false;
            try {
                writer.finalize();
            } catch (const std::logic_error&) {
                rejected = true;
            }
            assert(rejected);
            writer.write_sample(label, {2000, {55}});
            rejected = false;
            try {
                writer.write_video_sample(
                    video, {mpds::av::VideoDecoderConfig{"avc1.640028", {}, 64, 64}, {}});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            assert(rejected && !writer.track_configured(video));
            writer.write_video_sample(video, {h264, {}});
            assert(writer.track_configured(video));
            // Repeating the current description is harmless.
            writer.write_video_sample(video, {h264, {}});
            writer.write_video_sample(video, {changed, {}});
            assert(writer.tracks()[video].descriptions.size() == 2);
            writer.write_video_sample(video, {h264, {}}); // select original description
            assert(writer.count(video) == 0);
            writer.write_video_sample(video, {{}, source.read_video_sample(1, 0).packet});
            // Exercise a real sample-description transition in stsc. The
            // second description deliberately differs only in declared
            // dimensions; no decoder is invoked on these sample bytes.
            writer.write_video_sample(video, {changed, source.read_video_sample(1, 1).packet});
            writer.write_video_sample(video, {h264, source.read_video_sample(1, 2).packet});
            writer.finalize();
        }
        mpds::av::MP4Container check(output);
        assert(check.tracks().size() == 2);
        assert(check.tracks()[0].descriptions.at(0).format == GF_4CC('a', 'v', 'c', '1'));
        assert(check.tracks()[1].descriptions.at(0).format == GF_4CC('m', 'e', 't', 't'));
        assert(check.tracks()[0].id == 23 && check.tracks()[1].id == 44);
        assert(check.video_config(0, 1).codec_privdata == h264.codec_privdata);
        assert(check.video_config(0, 2).coded_width == h264.coded_width + 1);
        assert(check.read_sample(0, 0).description_index == 1);
        assert(check.read_sample(0, 1).description_index == 2);
        assert(check.read_sample(0, 2).description_index == 1);
        assert(check.read_video_sample(0, 1).config == changed);
        assert(check.read_video_sample(0, 2).config == h264);
        assert(check.read_video_sample(0, 1, true).config == changed);
        assert(check.read_sample(0, 0).payload == first_video.payload);
        assert(check.read_sample(1, 0).payload == mpds::av::Bytes{55});
        assert(check.read_sample(1, 0).timestamp == 2000);
    }
    auto tracks = reader.tracks();
    assert(tracks.size() == 1);
    assert(tracks[0].id == 37);
    assert(tracks[0].media_type == 0x6d657461);
    assert(tracks[0].descriptions.at(0).format == 0x6d657474);
    assert(tracks[0].timescale == 1000);
    assert(reader.find_sample_index(0, 0, mpds::av::MP4Container::SearchMode::Before).value() == 0);
    assert(reader.find_sample_index(0, 5, mpds::av::MP4Container::SearchMode::Before).value() == 0);
    assert(reader.find_sample_index(0, 5, mpds::av::MP4Container::SearchMode::After).value() == 1);
    assert(reader.find_sample_index(0, 10, mpds::av::MP4Container::SearchMode::After).value() == 1);
    assert(
        !reader.find_sample_index(0, -1, mpds::av::MP4Container::SearchMode::Before).has_value());
    // A failed origin conversion must not append a sample or poison the writer.
    {
        auto overflow_file = std::make_shared<mpds::utils::MemoryFile>();
        mpds::av::MP4Container writer(overflow_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.add_track(opaque_track(1000000));
        bool rejected = false;
        try {
            writer.write_sample(0, {INT64_MAX, {42}});
        } catch (const std::overflow_error&) {
            rejected = true;
        }
        assert(rejected && writer.count(0) == 0);
        writer.write_sample(0, {1, {42}});
        writer.finalize();
        mpds::av::MP4Container check(overflow_file);
        assert(check.read_sample(0, 0).timestamp == 1);
    }
    // Decode-order samples with re-ordered presentation timestamps (B-frame layout).
    auto bframe_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(bframe_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.write_sample(0, {0, {1}, true, 0});
        writer.write_sample(0, {20, {3}, false, 10});
        writer.write_sample(0, {10, {2}, false, 20});
        assert((writer.timestamps(0) == std::vector<mpds::av::Timestamp>{0, 10, 20}));
        assert(
            writer.find_sample_index(0, 15, mpds::av::MP4Container::SearchMode::Before).value() ==
            2);
        writer.finalize();
    }
    mpds::av::MP4Container bframe_reader(bframe_file);
    assert(bframe_reader.count(0) == 3);
    assert((bframe_reader.timestamps(0) == std::vector<mpds::av::Timestamp>{0, 10, 20}));
    assert(bframe_reader.read_sample(0, 1).timestamp == 20);
    assert(bframe_reader.read_sample(0, 1).dts == 10);
    // The first presentation timestamp can be zero while B-frame encoding
    // requires a negative initial decode timestamp. Both must survive MP4.
    auto negative_dts_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(negative_dts_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.write_sample(0, {0, {1}, true, -80});
        writer.write_sample(0, {120, {4}, false, -40});
        writer.write_sample(0, {40, {2}, false, 0});
        writer.write_sample(0, {80, {3}, false, 40});
        writer.finalize();
    }
    mpds::av::MP4Container negative_dts_reader(negative_dts_file);
    assert((negative_dts_reader.timestamps(0) == std::vector<mpds::av::Timestamp>{0, 40, 80, 120}));
    assert(negative_dts_reader.read_sample(0, 0).dts == -80);
    assert(negative_dts_reader.read_sample(0, 1).dts == -40);
    assert(negative_dts_reader.read_sample(0, 2).timestamp == 40);
    // Independently generated H.264 with reordered PTS and negative DTS:
    // remux it through our container and verify the resulting timeline using
    // FFprobe, not just our own reader. Some demuxers ignore edits for metadata
    // tracks, so the external test must use actual video.
    {
        std::ifstream input(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
        assert(input.good());
        const std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>{input}, {});
        auto fixture_file = std::make_shared<mpds::utils::MemoryFile>();
        fixture_file->write_at(0, bytes);
        mpds::av::MP4Container fixture(fixture_file);
        assert(fixture.read_sample(1, 0).dts.value() < 0);
        auto remux_file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(remux_file, mpds::av::MP4Container::Mode::Write);
            const auto video = writer.add_video_track(fixture.tracks()[1].timescale);
            writer.write_video_sample(video, {fixture.video_config(1), {}});
            for (std::size_t n = 0; n < fixture.count(1); ++n)
                writer.write_sample(video, fixture.read_sample(1, n));
            writer.finalize();
        }
        std::ofstream output(std::string(MPDS_TEST_OUTPUT_DIR) + "/negative_dts.mp4",
                             std::ios::binary);
        const auto& remux_bytes = remux_file->bytes();
        output.write(reinterpret_cast<const char*>(remux_bytes.data()), remux_bytes.size());
        assert(output.good());
    }
    assert(bframe_reader.find_sample_index(0, 15, mpds::av::MP4Container::SearchMode::Before)
               .value() == 2);
    assert(bframe_reader.find_sync_sample_index(0, 0) == 0);
    assert(bframe_reader.find_sync_sample_index(0, 1) == 0);
    assert(bframe_reader.find_sync_sample_index(0, 2) == 0);
    auto out_of_bounds = false;
    try {
        bframe_reader.find_sync_sample_index(0, 3);
    } catch (const std::out_of_range&) {
        out_of_bounds = true;
    }
    assert(out_of_bounds);
    auto duplicate_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(duplicate_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.write_sample(0, {0, {1}, true, 0});
        writer.write_sample(0, {10, {2}, true, 10});
        writer.write_sample(0, {10, {3}, true, 20});
        assert((writer.timestamps(0) == std::vector<mpds::av::Timestamp>{0, 10, 10}));
        assert(
            writer.find_sample_index(0, 10, mpds::av::MP4Container::SearchMode::Before).value() ==
            2);
        assert(writer.find_sample_index(0, 10, mpds::av::MP4Container::SearchMode::After).value() ==
               1);
        writer.finalize();
    }
    mpds::av::MP4Container duplicate_reader(duplicate_file);
    assert((duplicate_reader.timestamps(0) == std::vector<mpds::av::Timestamp>{0, 10, 10}));
    // One independently generated multi-codec fixture, with distinct per-track clocks.
    const std::string fixture = std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4";
    std::ifstream stream(fixture, std::ios::binary);
    assert(stream.good());
    {
        const std::vector<std::uint8_t> contents(std::istreambuf_iterator<char>{stream}, {});
        auto multi = std::make_shared<mpds::utils::MemoryFile>();
        multi->write_at(0, contents);
        mpds::av::MP4Container mp4(multi);
        const auto marker = mp4.metadata("sample_todo");
        assert(marker.has_value() && marker.value().starts_with("samplevalue"));
        const auto info = mp4.tracks();
        assert(info.size() == 5);
        assert(info[0].descriptions.at(0).format == GF_4CC('M', 'P', 'E', 'G'));
        assert(mp4.video_config(0).codec_id == "mp4v.6C");
        assert(info[1].descriptions.at(0).format == GF_4CC('a', 'v', 'c', '1'));
        assert(info[2].descriptions.at(0).format == GF_4CC('h', 'e', 'v', '1'));
        assert(info[3].descriptions.at(0).format == GF_4CC('a', 'v', '0', '1'));
        assert(info[4].descriptions.at(0).format == GF_4CC('m', 'e', 't', 't'));
        for (std::size_t i = 1; i < 4; ++i) {
            assert(!info[i].descriptions.at(0).codec_privdata.empty());
            const auto codec = mp4.video_config(i);
            assert(codec.codec_privdata == info[i].descriptions.at(0).codec_privdata);
            assert(codec.codec_id.starts_with(i == 1 ? "avc1." : i == 2 ? "hev1." : "av01."));
        }
        bool rejected_data_codec = false;
        try {
            (void)mp4.video_config(4);
        } catch (const std::invalid_argument&) {
            rejected_data_codec = true;
        }
        assert(rejected_data_codec);
        // Encoded packets are preserved across sample-description switches.
        {
            auto source = mp4.video_config(1);
            auto unconfigured = mp4.read_video_sample(1, 0);
            assert(!unconfigured.config && unconfigured.packet);
            auto typed = mp4.read_video_sample(1, 0, true);
            assert(typed.config == source);
            assert(typed.packet);
            auto next = mp4.read_video_sample(1, 1);
            assert(!next.config && next.packet);
            auto jumped = mp4.read_video_sample(1, 0, true);
            assert(jumped.config == typed.config && jumped.packet);
            auto native = std::move(*typed.packet);
            const auto sample = mp4.read_sample(1, 0);
            assert(native.data == sample.payload);
            assert(native.timestamp ==
                   mpds::utils::Fraction::from_ticks(sample.timestamp, info[1].timescale));
            assert(native.decode_timestamp ==
                   mpds::utils::Fraction::from_ticks(sample.dts.value_or(sample.timestamp),
                                                     info[1].timescale));
            auto output = std::make_shared<mpds::utils::MemoryFile>();
            mpds::av::MP4Container writer(output, mpds::av::MP4Container::Mode::Write);
            const auto index = writer.add_video_track(info[1].timescale);
            writer.write_video_sample(index, {source, {}});
            auto changed = source;
            ++changed.coded_width;
            writer.write_video_sample(index, {std::move(changed), {}});
            writer.write_video_sample(index, {source, {}});
            writer.write_video_sample(index, {{}, std::move(native)});
            writer.finalize();
            mpds::av::MP4Container reopened(output);
            assert(reopened.read_sample(0, 0).payload == mp4.read_sample(1, 0).payload);
        }
        // Native codec configuration must remain valid when copied through the writer.
        auto remux_file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(remux_file, mpds::av::MP4Container::Mode::Write);
            for (std::size_t i = 1; i <= 3; ++i) {
                const auto output_track = writer.add_track(info[i]);
                for (std::size_t n = 0; n < mp4.count(i); ++n)
                    writer.write_sample(output_track, mp4.read_sample(i, n));
            }
            writer.finalize();
        }
        {
            std::ofstream output(std::string(MPDS_TEST_OUTPUT_DIR) + "/remux.mp4",
                                 std::ios::binary);
            const auto& bytes = remux_file->bytes();
            output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            assert(output.good());
        }
        mpds::av::MP4Container remux(remux_file);
        const auto remux_tracks = remux.tracks();
        assert(remux_tracks.size() == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            assert(!remux_tracks[i].descriptions.at(0).codec_privdata.empty());
            assert(remux.count(i) == mp4.count(i + 1));
        }
        for (std::size_t i = 0; i < info.size(); ++i) {
            assert(info[i].timescale != 0);
            for (std::size_t j = 0; j < i; ++j)
                assert(info[i].timescale != info[j].timescale);
            assert(mp4.count(i) > 2);
            assert(!mp4.read_sample(i, 0).payload.empty());
            const auto pts = mp4.timestamps(i);
            assert(pts.size() == mp4.count(i));
            bool irregular = false;
            for (std::size_t n = 2; n < pts.size(); ++n)
                irregular |= pts[n] - pts[n - 1] != pts[1] - pts[0];
            assert(irregular);
        }
    }
    auto aligned_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(aligned_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.add_track(opaque_track(2000));
        writer.write_sample(0, {100, {1}, true, 100});
        writer.write_sample(0, {140, {2}, true, 140});
        writer.write_sample(1, {300, {3}, true, 300});
        writer.write_sample(1, {380, {4}, true, 380});
        assert((writer.timestamps(0) == std::vector<mpds::av::Timestamp>{100, 140}));
        writer.finalize();
    }
    {
        std::ofstream output(std::string(MPDS_TEST_OUTPUT_DIR) + "/aligned.mp4", std::ios::binary);
        const auto& bytes = aligned_file->bytes();
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        assert(output.good());
    }
    mpds::av::MP4Container aligned_reader(aligned_file);
    assert(aligned_reader.read_sample(0, 0).timestamp == 100);
    assert(aligned_reader.read_sample(0, 1).dts.value() == 140);
    assert(aligned_reader.read_sample(1, 0).timestamp == 300);
    assert(aligned_reader.read_sample(1, 1).timestamp == 380);
    assert((aligned_reader.timestamps(1) == std::vector<mpds::av::Timestamp>{300, 380}));
    auto edge_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(edge_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        writer.write_sample(0, {100, {1}, true, 120}); // negative CTS offset
        writer.write_sample(0, {160, {2}, false, 140});
        writer.write_sample(0, {140, {3}, false, 160}); // reordered PTS
        assert((writer.timestamps(0) == std::vector<mpds::av::Timestamp>{100, 140, 160}));
        bool rejected = false;
        try {
            writer.write_sample(0, {180, {4}, false, 150});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
        writer.finalize();
    }
    mpds::av::MP4Container edge_reader(edge_file);
    assert((edge_reader.timestamps(0) == std::vector<mpds::av::Timestamp>{100, 140, 160}));
    assert(edge_reader.read_sample(0, 0).dts.value() == 120);
    assert(edge_reader.read_sample(0, 2).timestamp == 140);
    bool rejected_scale = false;
    try {
        auto file2 = std::make_shared<mpds::utils::MemoryFile>();
        mpds::av::MP4Container writer(file2, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(65537));
        writer.add_track(opaque_track(65539));
    } catch (const std::invalid_argument&) {
        rejected_scale = true;
    }
    assert(rejected_scale);
    // Refuse invalid origins and extreme composition offsets before touching GPAC.
    {
        auto invalid_file = std::make_shared<mpds::utils::MemoryFile>();
        mpds::av::MP4Container writer(invalid_file, mpds::av::MP4Container::Mode::Write);
        writer.add_track(opaque_track(1000));
        auto rejected = false;
        try {
            writer.write_sample(0, {-10, {1}, true, -10});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
        rejected = false;
        try {
            writer.write_sample(0, {std::numeric_limits<std::int64_t>::min(),
                                    {1},
                                    true,
                                    std::numeric_limits<std::int64_t>::max()});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
        writer.write_sample(0, {0, {1}, true, 0});
        rejected = false;
        try {
            writer.write_sample(0, {std::numeric_limits<std::int64_t>::max(),
                                    {2},
                                    true,
                                    std::numeric_limits<std::int64_t>::max()});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        // GPAC can accept large DTS jumps; the checked arithmetic must not overflow.
        writer.finalize();
    }
    // Shared immutable indexes, but independent GPAC cursors in each fork.
    // The first fork builds the index; later forks do not rescan sample tables.
    {
        mpds::av::MP4Container indexed_reader(aligned_file);
        auto sibling = indexed_reader.fork_reader();
        auto grandchild = sibling->fork_reader();
        assert(sibling->tracks().size() == 2);
        assert(sibling->count(0) == 2 && sibling->count(1) == 2);
        assert(sibling->timestamps(0) == indexed_reader.timestamps(0));
        assert(sibling->timestamps(1) == indexed_reader.timestamps(1));
        assert(grandchild->find_sample_index(1, 350, mpds::av::MP4Container::SearchMode::Before)
                   .value() == 0);
        assert(grandchild->find_sync_sample_index(1, 1) == 1);
        assert(grandchild->read_sample(1, 1).payload == mpds::av::Bytes{4});
        auto again = grandchild->fork_reader();
        assert(again->timestamps(0) == sibling->timestamps(0));
        auto bframe_copy = bframe_reader.fork_reader();
        assert(bframe_copy->read_sample(0, 1).timestamp == 20);
        assert(bframe_copy->read_sample(0, 1).dts == 10);
        assert(bframe_copy->find_sample_index(0, 15, mpds::av::MP4Container::SearchMode::Before) ==
               2);
        auto duplicate_copy = duplicate_reader.fork_reader();
        assert(duplicate_copy->find_sample_index(0, 10,
                                                 mpds::av::MP4Container::SearchMode::Before) == 2);
        assert(duplicate_copy->find_sample_index(0, 10,
                                                 mpds::av::MP4Container::SearchMode::After) == 1);
        bool failed_fork = false;
        try {
            mpds::av::MP4Container w(std::make_shared<mpds::utils::MemoryFile>(),
                                     mpds::av::MP4Container::Mode::Write);
            w.fork_reader();
        } catch (const std::logic_error&) {
            failed_fork = true;
        }
        assert(failed_fork);
    }
    {
        std::shared_ptr<mpds::av::MP4Container> survivor;
        {
            mpds::av::MP4Container parent(file);
            survivor = parent.fork_reader();
        }
        assert(survivor->metadata("mpds_metadata") == "{\"test\":true}");
        assert(!survivor->metadata("missing"));
        assert((survivor->read_sample(0, 1).payload == mpds::av::Bytes{4, 5}));
    }
    {
        std::ifstream input(fixture, std::ios::binary);
        const std::vector<std::uint8_t> data(std::istreambuf_iterator<char>{input}, {});
        auto bytes = std::make_shared<mpds::utils::MemoryFile>();
        bytes->write_at(0, data);
        mpds::av::MP4Container base(bytes);
        auto clone = base.fork_reader();
        const auto tracks = base.tracks();
        for (std::size_t track = 0; track < 5; ++track) {
            assert(tracks[track].descriptions.at(0).format ==
                   clone->tracks()[track].descriptions.at(0).format);
            if (tracks[track].media_type == GF_4CC('v', 'i', 'd', 'e'))
                assert(base.video_config(track).codec_id == clone->video_config(track).codec_id);
            assert(base.timestamps(track) == clone->timestamps(track));
            for (std::size_t i = 0; i < base.count(track); ++i) {
                const auto a = base.read_sample(track, i);
                const auto b = clone->read_sample(track, i);
                assert(a.timestamp == b.timestamp && a.dts == b.dts && a.payload == b.payload &&
                       a.keyframe == b.keyframe);
            }
        }
        assert(clone->metadata("sample_todo") == base.metadata("sample_todo"));
    }
    // Independent GPAC readers may safely share immutable, offset-based FileIO.
    std::atomic<bool> concurrent_ok{true};
    std::vector<std::thread> concurrent_readers;
    for (int worker = 0; worker < 4; ++worker) {
        concurrent_readers.emplace_back([&] {
            mpds::av::MP4Container reader(aligned_file);
            for (int n = 0; n < 100; ++n) {
                if (reader.read_sample(1, 1).timestamp != 380 ||
                    reader.find_sample_index(0, 120, mpds::av::MP4Container::SearchMode::Before) !=
                        0 ||
                    reader.find_sync_sample_index(1, 1) != 1)
                    concurrent_ok = false;
            }
        });
    }
    for (auto& thread : concurrent_readers)
        thread.join();
    assert(concurrent_ok);
    // The native MP4 track title is persisted independently of its track ID.
    {
        auto named_file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(named_file, mpds::av::MP4Container::Mode::Write);
            opaque_data_track(writer, 1000, 42, "camera_front");
            writer.write_data_sample(0, mpds::utils::Fraction{1, 1000}, {7});
            writer.finalize();
        }
        mpds::av::MP4Container named(named_file);
        assert(named.tracks().size() == 1);
        assert(named.tracks()[0].id == 42);
        assert(named.tracks()[0].title == "camera_front");
        assert(named.track_for_title("camera_front") == 0);
        assert(!named.track_for_title("missing"));
        auto fork = named.fork_reader();
        assert(fork->tracks()[0].title == "camera_front");
        assert(fork->track_for_title("camera_front") == 0);
    }
    {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(file, mpds::av::MP4Container::Mode::Write);
            opaque_data_track(writer, 1000, 3, "duplicate");
            opaque_data_track(writer, 1000, 7, "duplicate");
            writer.write_data_sample(0, mpds::utils::Fraction{1, 1000}, {1});
            writer.write_data_sample(1, mpds::utils::Fraction{1, 1000}, {2});
            writer.finalize();
        }
        mpds::av::MP4Container reader(file);
        bool ambiguous = false;
        try {
            (void)reader.track_for_title("duplicate");
        } catch (const std::invalid_argument&) {
            ambiguous = true;
        }
        assert(ambiguous);
    }
    // Regression: GPAC's constant-size/duration path must not combine samples
    // from distinct source chunks when small samples are interleaved.
    {
        constexpr int tracks = 4;
        constexpr int samples = 16;
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        {
            mpds::av::MP4Container writer(file, mpds::av::MP4Container::Mode::Write);
            for (int track = 0; track < tracks; ++track)
                opaque_data_track(writer, 1000);
            for (int sample = 0; sample < samples; ++sample)
                for (int track = 0; track < tracks; ++track)
                    writer.write_data_sample(
                        track, mpds::utils::Fraction(sample, 1000),
                        {static_cast<std::uint8_t>(track), static_cast<std::uint8_t>(sample)});
            writer.finalize();
        }
        mpds::av::MP4Container reader(file);
        for (int track = 0; track < tracks; ++track) {
            assert(reader.count(track) == samples);
            for (int sample = 0; sample < samples; ++sample) {
                const auto actual = reader.read_sample(track, sample);
                assert(actual.timestamp == sample);
                assert((actual.payload == mpds::av::Bytes{static_cast<std::uint8_t>(track),
                                                          static_cast<std::uint8_t>(sample)}));
            }
        }
    }
    std::cout << "GPAC memory file roundtrip passed\n";
}
