#include "../../src/container/mp4_track_decoder.hpp"
#include "../../src/container/mp4_track_encoder.hpp"
#include "../support/dataset_test_support.hpp"
#include "mpds/codecs/data_json.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/errors.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::container;
using namespace mpds::codecs;

namespace {

void verify_data_track_decoder(const utils::Schedule& schedule) {
    auto file = std::make_shared<utils::MemoryFile>();
    {
        MP4Container storage(file, MP4Container::Mode::Write);
        const auto track = storage.add_track({
            .title = "json",
            .kind = TrackKind::Data,
            .timescale = 25,
        });
        const auto first = std::string(R"({"value":1})");
        const auto second = std::string(R"({"value":2})");
        storage.write(track, {
            .config = codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}},
            .packet = Packet{.data = Bytes(first.begin(), first.end()),
                             .timestamp = utils::Fraction(0, 25)},
        });
        storage.write(track, {
            .packet = Packet{.data = Bytes(second.begin(), second.end()),
                             .timestamp = utils::Fraction(1, 25)},
        });
        storage.finalize();
    }

    {
        MP4Container storage(file);
        const auto track = storage.find_track_by_title("json");
        assert(track && storage.track_kind(*track) == TrackKind::Data);
        std::size_t factory_calls = 0;
        MP4TrackDecoder reader(
            storage, *track,
            [&factory_calls](const codecs::CodecConfig& config) {
                assert(std::holds_alternative<codecs::DataConfig>(config));
                ++factory_calls;
                return codecs::Decoder{std::make_unique<codecs::JsonDecoder>()};
            });
        // The decoder is selected from the stored format on first read and reused.
        assert(factory_calls == 0);
        auto first_read = reader.read(utils::Fraction(0, 25), MP4Container::SearchMode::Exact);
        auto second_read = reader.read(utils::Fraction(1, 25), MP4Container::SearchMode::Exact);
        std::barrier read_start(2);
        std::thread first_thread([&] {
            read_start.arrive_and_wait();
            first_read.start();
        });
        std::thread second_thread([&] {
            read_start.arrive_and_wait();
            second_read.start();
        });
        first_thread.join();
        second_thread.join();
        const auto first = first_read.get();
        const auto second = second_read.get();
        assert(first && std::get<Object>(*first) == Object::parse(R"({"value":1})"));
        assert(second && std::get<Object>(*second) == Object::parse(R"({"value":2})"));
        assert(factory_calls == 1);
        reader.close().get();
    }

    {
        MP4Container storage(file);
        const auto track = storage.find_track_by_title("json");
        assert(track);
        bool rejected = false;
        try {
            MP4TrackDecoder reader(
                storage, *track,
                [schedule](const codecs::CodecConfig&) {
                    return codecs::Decoder{make_gstreamer_decoder({}, {}, schedule)};
                });
            reader.read(utils::Fraction(0, 25), MP4Container::SearchMode::Exact).get();
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
}

void verify_config_override() {
    // The v1 sample entry has no recognized codec configuration, so a
    // caller-supplied configuration is required to decode its data track.
    MP4Container legacy(std::make_shared<utils::DiskFile>(
        std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_v1.mpds.mp4"));
    assert(legacy.tracks()[0].kind == TrackKind::Data);
    const auto json_config = codecs::CodecConfig{
        codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}};
    auto json_decoder = [](const codecs::CodecConfig&) {
        return codecs::Decoder{std::make_unique<codecs::JsonDecoder>()};
    };
    {
        MP4TrackDecoder no_override(legacy, 0, json_decoder);
        bool unsupported = false;
        try {
            (void)no_override.read(utils::Fraction(3, 100), MP4Container::SearchMode::Exact).get();
        } catch (const UnsupportedError&) {
            unsupported = true;
        }
        assert(unsupported);
        no_override.close().get();
    }
    {
        MP4TrackDecoder override(legacy, 0, json_decoder, json_config);
        const auto value =
            override.read(utils::Fraction(3, 100), MP4Container::SearchMode::Exact).get();
        assert(value && std::get<Object>(*value).at("index").as<int>() == 0);
        override.close().get();
    }
    {
        bool rejected = false;
        try {
            MP4TrackDecoder wrong_kind(legacy, 0, json_decoder,
                codecs::CodecConfig{codecs::VideoConfig{.codec_id = "avc1"}});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }

    // Override supersedes a known urim format and remains effective across
    // MP4 sample-description transitions.
    auto file = std::make_shared<utils::MemoryFile>();
    {
        MP4Container writer(file, MP4Container::Mode::Write);
        const auto track = writer.add_track(
            {.title = "json", .kind = TrackKind::Data, .timescale = 25});
        for (int i = 0; i < 2; ++i) {
            const auto text = std::string("{\"value\":") + std::to_string(i) + "}";
            writer.write(track, {
                .config = codecs::DataConfig{.codec_uri =
                    i ? "urn:example:wrong-second" : "urn:example:wrong-first"},
                .packet = Packet{.data = Bytes(text.begin(), text.end()),
                                 .timestamp = utils::Fraction(i, 25)},
            });
        }
        writer.finalize();
    }
    MP4Container storage(file);
    std::size_t factory_calls = 0;
    MP4TrackDecoder reader(
        storage, 0,
        [&](const codecs::CodecConfig& config) {
            assert(config == json_config);
            ++factory_calls;
            return codecs::Decoder{std::make_unique<codecs::JsonDecoder>()};
        },
        json_config);
    for (int i = 0; i < 2; ++i) {
        const auto value =
            reader.read(utils::Fraction(i, 25), MP4Container::SearchMode::Exact).get();
        assert(value && std::get<Object>(*value) ==
                            Object::parse(std::string("{\"value\":") +
                                          std::to_string(i) + "}"));
    }
    assert(factory_calls == 1);
    reader.close().get();
}

} // namespace

void test_main(int, char**) {
    constexpr std::size_t frame_count = 32;
    auto file = std::make_shared<utils::MemoryFile>();
    TestExecutor executor;
    const auto schedule = executor.schedule();

    {
        MP4Container storage(file, MP4Container::Mode::Write);
        const auto track = storage.add_track({
            .title = "video",
            .kind = TrackKind::Video,
            .timescale = 25,
        });
        MP4TrackEncoder writer(storage, track,
                               codecs::Encoder{make_gstreamer_encoder({}, {}, schedule)});

        // Simultaneous same-timestamp submissions must be linearized: exactly
        // one is accepted and the rest observe the committed timestamp.
        constexpr int contenders = 8;
        std::atomic<int> accepted{0};
        std::atomic<int> out_of_order{0};
        std::atomic<int> unexpected{0};
        const auto first = test::video_frame(32);
        std::vector<utils::Task<void>> submissions;
        for (int i = 0; i < contenders; ++i)
            submissions.emplace_back(writer.write(utils::Fraction(0, 25), first));
        std::barrier write_start(contenders);
        std::vector<std::thread> submitters;
        for (std::size_t i = 0; i < submissions.size(); ++i)
            submitters.emplace_back([&, i] {
                write_start.arrive_and_wait();
                submissions[i].start();
            });
        for (auto& thread : submitters)
            thread.join();
        for (auto& submission : submissions) {
            try {
                submission.get();
                ++accepted;
            } catch (const std::invalid_argument&) {
                ++out_of_order;
            } catch (...) {
                ++unexpected;
            }
        }
        assert(accepted == 1);
        assert(out_of_order == contenders - 1);
        assert(unexpected == 0);

        for (std::size_t i = 1; i < frame_count; ++i)
            writer
                .write(utils::Fraction(i, 25),
                       test::video_frame(static_cast<std::uint8_t>(32 + i * 3)))
                .get();

        auto flush = writer.flush();
        flush.start();
        // close() is a drain barrier if a flush is still in progress.
        auto close = writer.close();
        close.start();
        flush.get();
        close.get();
        assert(writer.configured());
        storage.finalize();
    }

    {
        MP4Container storage(file);
        const auto track = storage.find_track_by_title("video");
        assert(track && storage.count_samples(*track) == frame_count);
        bool rejected = false;
        try {
            MP4TrackDecoder mismatch(
                storage, *track,
                [](const codecs::CodecConfig&) {
                    return codecs::Decoder{std::make_unique<codecs::JsonDecoder>()};
                });
            mismatch.read(utils::Fraction(0, 25), MP4Container::SearchMode::Exact).get();
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);

        MP4TrackDecoder reader(
            storage, *track,
            [schedule](const codecs::CodecConfig& config) {
                assert(std::holds_alternative<codecs::VideoConfig>(config));
                auto decoder = make_gstreamer_decoder({}, {}, schedule);
                decoder->set_output_pixel_format(PixelFormat::L);
                return codecs::Decoder{std::move(decoder)};
            });

        // Cancel a read at whichever async boundary the backend reaches. The
        // context must be reusable (or safely discarded) by subsequent reads.
        auto cancelled = std::make_unique<utils::Task<std::optional<Value>>>(
            reader.read(utils::Fraction(5, 25), MP4Container::SearchMode::Exact));
        cancelled->start();
        cancelled.reset();

        constexpr std::array<std::size_t, 8> targets{31, 0, 19, 7, 25, 3, 14, 10};
        std::vector<utils::Task<std::optional<Value>>> reads;
        reads.reserve(targets.size());
        for (const auto index : targets)
            reads.emplace_back(
                reader.read(utils::Fraction(index, 25), MP4Container::SearchMode::Exact));
        std::barrier read_start(static_cast<std::ptrdiff_t>(reads.size()));
        std::vector<std::thread> starters;
        starters.reserve(reads.size());
        for (std::size_t i = 0; i < reads.size(); ++i)
            starters.emplace_back([&, i] {
                read_start.arrive_and_wait();
                reads[i].start();
            });
        for (auto& starter : starters)
            starter.join();

        // Closing after submissions have started must wait for every accepted
        // read, including those queued behind the bounded decoder-context pool.
        auto close = reader.close();
        close.start();
        for (std::size_t i = 0; i < reads.size(); ++i) {
            const auto image = reads[i].get();
            assert(image);
            const auto expected = static_cast<int>(32 + targets[i] * 3);
            assert(std::abs(static_cast<int>(test::pixel(*image)) - expected) <= 5);
        }
        close.get();
    }

    verify_data_track_decoder(schedule);
    verify_config_override();
}
