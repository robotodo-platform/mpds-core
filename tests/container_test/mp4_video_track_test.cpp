#include "../../src/container/mp4_track_decoder.hpp"
#include "../../src/container/mp4_track_encoder.hpp"
#include "../support/dataset_test_support.hpp"
#include "mpds/codecs/gstreamer.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <memory>
#include <vector>

using namespace mpds;
using namespace mpds::av;

int main() {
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
                               codecs::Encoder{make_gstreamer_encoder({}, {}, schedule)}, schedule);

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
        MP4TrackDecoder reader(
            storage, *track,
            [schedule] {
                auto decoder = make_gstreamer_decoder({}, {}, schedule);
                decoder->set_output_pixel_format(PixelFormat::L);
                return codecs::Decoder{std::move(decoder)};
            },
            schedule);

        // Cancel a read at whichever async boundary the backend reaches. The
        // context must be reusable (or safely discarded) by subsequent reads.
        auto cancelled = std::make_unique<utils::Task<std::optional<DatasetValue>>>(
            reader.read(utils::Fraction(5, 25), MP4Container::SearchMode::Exact));
        cancelled->start();
        cancelled.reset();

        constexpr std::array<std::size_t, 8> targets{31, 0, 19, 7, 25, 3, 14, 10};
        std::vector<utils::Task<std::optional<DatasetValue>>> reads;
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
}
