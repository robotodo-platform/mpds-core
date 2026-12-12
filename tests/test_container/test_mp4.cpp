// SPDX-License-Identifier: Apache-2.0
#include "mpds/container/mp4.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::container;
using namespace mpds::codecs;

namespace {

utils::Fraction ticks(std::int64_t value, std::uint32_t timescale = 1000) {
    return utils::Fraction(value, timescale);
}

Packet packet(std::int64_t pts, Bytes data, std::uint32_t scale = 1000, bool key = true,
              std::optional<std::int64_t> dts = {}) {
    return {std::move(data), ticks(pts, scale), std::nullopt,
            key ? PacketType::Key : PacketType::Delta,
            dts ? std::optional{ticks(*dts, scale)} : std::nullopt};
}

codecs::CodecConfig data_config(std::string uri, Bytes init = {}) {
    return codecs::DataConfig{.codec_uri = std::move(uri), .codec_privdata = std::move(init)};
}

TrackIndex add_data_track(MP4Container& writer, std::uint32_t scale, std::string title) {
    return writer.add_track(
        {.title = std::move(title), .kind = TrackKind::Data, .timescale = scale});
}

class ThrowingSizeFile final : public utils::FileIO {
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

class FailOnReadFile final : public utils::FileIO {
  public:
    explicit FailOnReadFile(std::shared_ptr<utils::MemoryFile> source)
        : source_(std::move(source)) {}

    std::uint64_t size() const override {
        return source_->size();
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> result) override {
        if (fail_reads)
            throw std::runtime_error("injected FileIO read failure");
        return source_->read_at(offset, result);
    }

    void write_at(std::uint64_t, std::span<const std::uint8_t>) override {
        throw std::logic_error("read-only");
    }

    void truncate(std::uint64_t) override {
        throw std::logic_error("read-only");
    }

    void flush() override {}

    bool fail_reads = false;

  private:
    std::shared_ptr<utils::MemoryFile> source_;
};

template <class Fn> void rejects(Fn fn) {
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
    const codecs::CodecConfig first = data_config("urn:example:array:v1", {0, 1, 255});
    const codecs::CodecConfig second = data_config("urn:example:array:v2", {3, 4, 5});

    // The MP4 stts sample delta is a decode duration, not a presentation
    // duration. The final decode duration survives without a following DTS.
    for (const int count : {1, 3}) {
        auto timed = std::make_shared<utils::MemoryFile>();
        {
            MP4Container writer(timed, MP4Container::Mode::Write);
            const auto track = add_data_track(writer, 1000, "duration");
            for (int i = 0; i < count; ++i) {
                auto sample = packet(i * 40, {static_cast<std::uint8_t>(i)});
                sample.decode_duration = ticks(i + 1 == count ? 13 + i : 40);
                writer.write(track, {.config = first, .packet = std::move(sample)});
            }
            {
                auto sample = packet(count * 40, {0xfd});
                sample.decode_duration = ticks(20);
                rejects([&] { writer.write(track, {.packet = sample}); });
                assert(writer.count_samples(track) == static_cast<std::size_t>(count));
            }
            {
                auto sample = packet(count * 40, {0xfe});
                sample.duration = ticks(20);
                rejects([&] { writer.write(track, {.packet = sample}); });
                assert(writer.count_samples(track) == static_cast<std::size_t>(count));
            }
            for (const auto invalid : {utils::Fraction(-1, 1000), utils::Fraction(1, 3000),
                                       utils::Fraction(std::int64_t(UINT32_MAX) + 1, 1000)}) {
                auto sample = packet(count * 40, {0xff});
                sample.decode_duration = invalid;
                rejects([&] { writer.write(track, {.packet = sample}); });
                assert(writer.count_samples(track) == static_cast<std::size_t>(count));
            }
            writer.finalize();
        }
        MP4Container reader(timed);
        for (int i = 0; i < count; ++i) {
            const auto sample = reader.read(0, i).packet;
            assert(sample->timestamp == ticks(i * 40));
            assert(!sample->duration);
            assert(sample->decode_duration == ticks(i + 1 == count ? 13 + i : 40));
        }
    }

    // An unknown description can coexist with a recognized one. The original
    // stsd indices and configuration transitions must remain intact.
    {
        auto mixed = std::make_shared<utils::MemoryFile>();
        {
            MP4Container writer(mixed, MP4Container::Mode::Write);
            const auto track = add_data_track(writer, 1000, "mixed");
            writer.write(track, {.config = first, .packet = packet(0, {0x11})});
            writer.write(track, {.config = second, .packet = packet(10, {0x22})});
            writer.write(track, {.config = first, .packet = packet(20, {0x33})});
            writer.finalize();
        }
        Bytes bytes(mixed->size());
        assert(mixed->read_at(0, bytes) == bytes.size());
        constexpr std::array<std::uint8_t, 4> urim{'u', 'r', 'i', 'm'};
        // Random but repeatable *unregistered* FourCC, not the real legacy
        // gpmd format. The test must not depend on a known media type.
        std::mt19937 rng{0x4d504453};
        std::uniform_int_distribution<int> letter('A', 'Z');
        std::array<std::uint8_t, 4> unknown{};
        for (auto& c : unknown)
            c = static_cast<std::uint8_t>(letter(rng));
        assert(unknown != urim && unknown != (std::array<std::uint8_t, 4>{'g', 'p', 'm', 'd'}));
        const auto entry = std::search(bytes.begin(), bytes.end(), urim.begin(), urim.end());
        assert(entry != bytes.end());
        mixed->write_at(static_cast<std::size_t>(entry - bytes.begin()), unknown);

        MP4Container reader(mixed);
        assert(!reader.read(0, 0).config);
        assert(reader.read(0, 0).packet->data == (Bytes{0x11}));
        assert(reader.read(0, 1).config == second);
        assert(reader.read(0, 1).packet->data == (Bytes{0x22}));
        assert(!reader.read(0, 2).config);
        assert(reader.read(0, 2).packet->data == (Bytes{0x33}));
        assert(reader.read(0, 1, false).config == second); // stsd transition
        assert(!reader.read(0, 2, false).config);          // unknown transition
        auto fork = reader.fork_reader();
        assert(fork->read(0, 0).packet->data == reader.read(0, 0).packet->data);
        assert(!fork->read(0, 0).config);
    }

    // A configuration-only write installs an MP4 description, without a
    // packet. Midstream changes and revisiting old configurations are ordered.
    auto file = std::make_shared<utils::MemoryFile>();
    {
        MP4Container writer(file, MP4Container::Mode::Write);
        const auto a = add_data_track(writer, 1000, "a");
        const auto b = add_data_track(writer, 2000, "b");
        assert(!writer.track_configured(a));
        rejects([&] { writer.write(a, {}); });
        rejects([&] {
            writer.write(a, {
                                .config =
                                    codecs::VideoConfig{
                                        .codec_id = "mp4v.6C",
                                        .width = 1,
                                        .height = 1,
                                    },
                                .packet = std::nullopt,
                            });
        });

        writer.write(a, {.config = first, .packet = std::nullopt});
        assert(writer.track_configured(a));
        assert(writer.count_samples(a) == 0);
        writer.write(a, {.packet = packet(0, {0x11})});
        writer.write(b, {
                            .config = data_config("urn:example:other"),
                            .packet = packet(0, {0x44}, 2000),
                        });
        writer.write(a, {
                            .config = second,
                            .packet = packet(20, {0x22}, 1000, false, 10),
                        });
        writer.write(b, {.packet = packet(2, {0x55}, 2000)});
        writer.write(a, {
                            .config = first,
                            .packet = packet(10, {0x33}, 1000, false, 20),
                        });
        writer.finalize();
    }
    MP4Container reader(file);
    assert(reader.tracks().size() == 2);
    assert(reader.tracks()[0].title == "a" && reader.tracks()[0].kind == TrackKind::Data);
    assert(reader.tracks()[1].timescale == 2000);
    assert(reader.find_track_by_title("a") == 0);
    assert(!reader.find_track_by_title("missing"));
    assert(reader.count_samples(0) == 3 && reader.count_samples(1) == 2);
    assert(reader.read(0, 0).config == first);
    assert(reader.read(0, 1).config == second);
    assert(reader.read(0, 2).config == first);
    assert(reader.read(0, 1, false).config); // transition requires config
    assert(!reader.read(1, 1, false).config);
    assert(reader.read(0, 1).packet->decode_timestamp == ticks(10));
    assert(reader.read(0, 2).packet->timestamp == ticks(10));
    assert(reader.presentation_times(0) ==
           (std::vector<utils::Fraction>{ticks(0), ticks(10), ticks(20)}));
    assert((reader.presentation_sample_at(0, 0) == std::pair{ticks(0), std::size_t{0}}));
    assert((reader.presentation_sample_at(0, 1) == std::pair{ticks(10), std::size_t{2}}));
    assert((reader.presentation_sample_at(0, 2) == std::pair{ticks(20), std::size_t{1}}));
    assert(reader.presentation_index_bound(0, ticks(0), false, 1) == 1);
    assert(reader.presentation_index_bound(0, ticks(10)) == 1);
    assert(reader.presentation_index_bound(0, ticks(10), true) == 2);
    assert(reader.presentation_index_bound(0, ticks(20), true) == 3);
    assert(reader.find_sample_index(0, ticks(10), MP4Container::SearchMode::Exact) == 2);
    assert(reader.find_sample_index(0, ticks(15), MP4Container::SearchMode::Before) == 2);
    assert(reader.find_sample_index(0, ticks(15), MP4Container::SearchMode::After) == 1);

    // A malformed recognized sample description is still an error, rather
    // than being treated like an unsupported (but readable) format.
    {
        Bytes bytes(file->size());
        assert(file->read_at(0, bytes) == bytes.size());
        const std::string uri = "urn:example:array:v1";
        const auto match = std::search(bytes.begin(), bytes.end(), uri.begin(), uri.end());
        assert(match != bytes.end());
        *match = ':'; // A codec URI may not start with a scheme separator.
        auto malformed = std::make_shared<utils::MemoryFile>();
        malformed->write_at(0, bytes);
        rejects([&] { MP4Container invalid(malformed); });
    }

    // Forked readers preserve independent sample cursors, decoder configs,
    // timestamp indexes, and the same sample identity across reordered PTS.
    auto fork = reader.fork_reader();
    auto grandchild = fork->fork_reader();
    for (std::size_t track = 0; track < 2; ++track)
        for (std::size_t i = 0; i < reader.count_samples(track); ++i) {
            const auto original = reader.read(track, i);
            const auto clone = grandchild->read(track, i);
            assert(original.config == clone.config);
            assert(original.packet->data == clone.packet->data);
            assert(original.packet->timestamp == clone.packet->timestamp);
        }

    // Known video formats can be remuxed using the very same add_track/write
    // interface, without configuring MP4 sample entries separately.
    std::ifstream fixture(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4",
                          std::ios::binary);
    auto source_file = std::make_shared<utils::MemoryFile>();
    source_file->write_at(0, Bytes(std::istreambuf_iterator<char>{fixture}, {}));
    MP4Container source(source_file);
    const auto video = source.read(1, 0);
    assert(video.config && video.packet);
    const auto& video_config = std::get<codecs::VideoConfig>(*video.config);
    assert(!video_config.codec_privdata.empty());

    auto remux_file = std::make_shared<utils::MemoryFile>();
    {
        MP4Container writer(remux_file, MP4Container::Mode::Write);
        auto track = writer.add_track({.title = "camera",
                                       .kind = TrackKind::Video,
                                       .timescale = source.tracks()[1].timescale});
        for (std::size_t i = 0; i < source.count_samples(1); ++i)
            writer.write(track, source.read(1, i));
        writer.finalize();
    }
    MP4Container remux(remux_file);
    assert(remux.tracks().size() == 1 && remux.tracks()[0].kind == TrackKind::Video);
    assert(remux.count_samples(0) == source.count_samples(1));
    for (std::size_t i = 0; i < remux.count_samples(0); ++i) {
        const auto a = source.read(1, i);
        const auto b = remux.read(0, i);
        assert(a.config == b.config);
        assert(a.packet->data == b.packet->data);
        assert(a.packet->timestamp == b.packet->timestamp);
        assert(a.packet->decode_timestamp == b.packet->decode_timestamp);
    }

    // Negative decode timestamps, independent track origins, and edit lists
    // must survive serialization and indexed seeking without timestamp drift.
    auto timing_file = std::make_shared<utils::MemoryFile>();
    {
        MP4Container writer(timing_file, MP4Container::Mode::Write);
        const auto a = add_data_track(writer, 1000, "a");
        const auto b = add_data_track(writer, 2000, "b");
        writer.write(a, {.config = first, .packet = packet(0, {1}, 1000, true, -80)});
        writer.write(a, {.packet = packet(120, {4}, 1000, false, -40)});
        writer.write(a, {.packet = packet(40, {2}, 1000, false, 0)});
        writer.write(a, {.packet = packet(80, {3}, 1000, false, 40)});
        writer.write(b, {.config = first, .packet = packet(300, {5}, 2000, true, 300)});
        writer.write(b, {.packet = packet(380, {6}, 2000, true, 380)});
        writer.finalize();
    }
    MP4Container timing(timing_file);
    assert(timing.read(0, 0).packet->decode_timestamp == ticks(-80));
    assert(timing.read(0, 1).packet->decode_timestamp == ticks(-40));
    assert(timing.read(0, 2).packet->timestamp == ticks(40));
    assert(timing.read(1, 0).packet->timestamp == ticks(300, 2000));
    assert(timing.presentation_times(0) ==
           (std::vector<utils::Fraction>{ticks(0), ticks(40), ticks(80), ticks(120)}));
    assert(timing.find_sample_index(0, ticks(80), MP4Container::SearchMode::Exact) == 3);

    // Regression for GPAC's constant-size/duration chunk optimization:
    // small timestamp-interleaved samples must remain on their own tracks.
    {
        constexpr int track_count = 4;
        constexpr int sample_count = 16;
        auto interleaved = std::make_shared<utils::MemoryFile>();
        {
            MP4Container writer(interleaved, MP4Container::Mode::Write);
            for (int t = 0; t < track_count; ++t) {
                const auto track = add_data_track(writer, 1000, std::to_string(t));
                writer.write(track, {
                                        .config = data_config("urn:example:interleaved"),
                                        .packet = std::nullopt,
                                    });
            }
            for (int sample = 0; sample < sample_count; ++sample)
                for (int track = 0; track < track_count; ++track)
                    writer.write(track, {
                                            .packet = packet(sample,
                                                             {
                                                                 static_cast<std::uint8_t>(track),
                                                                 static_cast<std::uint8_t>(sample),
                                                             }),
                                        });
            writer.finalize();
        }
        MP4Container check(interleaved);
        for (int track = 0; track < track_count; ++track) {
            assert(check.count_samples(track) == sample_count);
            for (int sample = 0; sample < sample_count; ++sample) {
                const auto stored = check.read(track, sample);
                assert(stored.packet->timestamp == ticks(sample));
                assert(stored.packet->data == (Bytes{static_cast<std::uint8_t>(track),
                                                     static_cast<std::uint8_t>(sample)}));
            }
        }
    }

    // No title metadata and an explicit empty title remain distinct.
    {
        auto titles = std::make_shared<utils::MemoryFile>();
        MP4Container writer(titles, MP4Container::Mode::Write);
        const auto unnamed = writer.add_track({.kind = TrackKind::Data, .timescale = 1000});
        const auto empty = add_data_track(writer, 1000, "");
        writer.write(unnamed, {.config = first, .packet = packet(0, {1})});
        writer.write(empty, {.config = first, .packet = packet(0, {2})});
        writer.finalize();
        MP4Container check(titles);
        assert(!check.tracks()[unnamed].title);
        assert(check.tracks()[empty].title == "");
        assert(check.find_track_by_title("") == empty);
    }

    // Names are track metadata; they must remain unique for title lookup.
    {
        auto duplicate = std::make_shared<utils::MemoryFile>();
        MP4Container writer(duplicate, MP4Container::Mode::Write);
        const auto a = add_data_track(writer, 1000, "duplicate");
        const auto b = add_data_track(writer, 1000, "duplicate");
        writer.write(a, {.config = first, .packet = packet(0, {1})});
        writer.write(b, {.config = first, .packet = packet(0, {2})});
        writer.finalize();
        MP4Container check(duplicate);
        rejects([&] { (void)check.find_track_by_title("duplicate"); });
    }

    // A valid media clock must not be rejected because of a millisecond LCM seed.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        MP4Container writer(storage, MP4Container::Mode::Write);
        constexpr std::uint32_t scale = 10000001;
        const auto track = add_data_track(writer, scale, "exact");
        writer.write(track, {.config = first, .packet = packet(7, {1}, scale)});
        writer.write(track, {.packet = packet(10, {2}, scale)});
        writer.finalize();
        MP4Container reader(storage);
        assert(reader.tracks()[track].timescale == scale);
        assert(reader.read(track, 0).packet->timestamp == ticks(7, scale));
        assert(reader.read(track, 1).packet->timestamp == ticks(10, scale));
    }

    // Bad clock arithmetic and out-of-order DTS are rejected at the boundary.
    {
        auto failing = std::make_shared<utils::MemoryFile>();
        MP4Container writer(failing, MP4Container::Mode::Write);
        const auto track = add_data_track(writer, 1000, "clock");
        writer.write(track, {.config = first, .packet = packet(0, {1})});
        rejects([&] { writer.write(track, {.packet = packet(10, {2}, 1000, false, -1)}); });
        rejects([&] {
            writer.write(track, {
                                    .packet =
                                        Packet{
                                            .data = {2},
                                            .timestamp = utils::Fraction{1, 3},
                                        },
                                });
        });
    }
    {
        auto unconfigured = std::make_shared<utils::MemoryFile>();
        MP4Container writer(unconfigured, MP4Container::Mode::Write);
        (void)add_data_track(writer, 1000, "empty");
        (void)add_data_track(writer, 2000, "also empty");
        writer.set_metadata("test", "empty movie");
        writer.finalize();
        MP4Container check(unconfigured);
        assert(check.tracks().size() == 2);
        assert(check.tracks()[0].title == "empty");
        assert(check.tracks()[1].title == "also empty");
        assert(check.tracks()[1].timescale == 2000);
        assert(check.count_samples(0) == 0);
        assert(check.count_samples(1) == 0);
        assert(check.presentation_times(0).empty());
        assert(check.metadata("test") == "empty movie");
    }

    // FileIO errors still propagate through the supported read API.
    rejects([] { MP4Container invalid(std::make_shared<ThrowingSizeFile>()); });
    auto fail = std::make_shared<FailOnReadFile>(file);
    fail->fail_reads = true;
    rejects([&] { MP4Container invalid(fail); });
    fail->fail_reads = false;
    MP4Container fault_reader(fail);
    fail->fail_reads = true;
    rejects([&] { (void)fault_reader.read(0, 0); });
}
