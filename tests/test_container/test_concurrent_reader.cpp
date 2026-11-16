#include "../support/dataset_test_support.hpp"
#include "../support/test_executor.hpp"
#include "mpds/container/mp4.hpp"

#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <thread>
#include <vector>

using namespace mpds;
using namespace mpds::container;
using namespace mpds::codecs;

// Slow offset-based storage with no shared cursor and no lock around read_at().
class SlowFile final : public utils::FileIO {
  public:
    explicit SlowFile(std::vector<std::uint8_t> bytes) : bytes_(std::move(bytes)) {}

    std::uint64_t size() const override {
        return bytes_.size();
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> target) override {
        if (delay_.load()) {
            auto active = active_.fetch_add(1) + 1;
            auto current = max_active_.load();
            while (current < active && !max_active_.compare_exchange_weak(current, active)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto n = std::size_t{0};
        if (offset < bytes_.size()) {
            n = std::min(target.size(), bytes_.size() - static_cast<std::size_t>(offset));
            std::copy_n(bytes_.data() + offset, n, target.data());
        }
        bytes_read_.fetch_add(n);
        if (delay_.load())
            active_.fetch_sub(1);
        return n;
    }

    void write_at(std::uint64_t, std::span<const std::uint8_t>) override {
        throw std::logic_error("immutable file");
    }

    void truncate(std::uint64_t) override {
        throw std::logic_error("immutable file");
    }

    void flush() override {}

    void enable_delay() {
        delay_ = true;
    }

    std::size_t bytes_read() const {
        return bytes_read_;
    }

    unsigned max_parallel_reads() const {
        return max_active_;
    }

  private:
    const std::vector<std::uint8_t> bytes_;
    std::atomic<bool> delay_{false};
    std::atomic<unsigned> active_{0}, max_active_{0};
    std::atomic<std::size_t> bytes_read_{0};
};

void test_main(int, char**) {
    std::ifstream file(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    assert(file.good());
    auto io = std::make_shared<SlowFile>(
        std::vector<std::uint8_t>(std::istreambuf_iterator<char>{file}, {}));
    auto primary = std::make_shared<MP4Container>(io);
    // Open-GOP AVC sync validation must inspect NAL headers only, not load
    // every marked keyframe's entire compressed payload to build an index.
    const auto before_sync = io->bytes_read();
    assert(primary->find_sync_sample_index(1, 12) == 0);
    assert(io->bytes_read() - before_sync < 1024);
    constexpr int workers = 8;
    // Multiple clients may request a fork simultaneously; the shared index is
    // initialized exactly once and GPAC handles are created independently.
    std::barrier fork_start(workers);
    std::vector<std::shared_ptr<MP4Container>> raced_forks(workers);
    std::atomic<bool> forks_ok{true};
    std::vector<std::thread> fork_threads;
    for (int i = 0; i < workers; ++i) {
        fork_threads.emplace_back([&, i] {
            try {
                fork_start.arrive_and_wait();
                raced_forks[i] = primary->fork_reader();
            } catch (const std::exception& e) {
                forks_ok = false;
                std::cerr << "fork construction error: " << e.what() << "\n";
            } catch (...) {
                forks_ok = false;
                std::cerr << "fork construction unknown error\n";
            }
        });
    }
    for (auto& t : fork_threads)
        t.join();
    assert(forks_ok);
    auto first = raced_forks[0];
    std::vector<std::shared_ptr<MP4Container>> readers;
    for (int i = 0; i < workers; ++i)
        readers.push_back(first->fork_reader());
    assert(readers[0]->metadata("sample_todo") == primary->metadata("sample_todo"));
    std::vector<std::vector<Packet>> expected(4);
    for (std::size_t track = 0; track < 4; ++track)
        for (std::size_t sample = 0; sample < primary->count_samples(track); ++sample)
            expected[track].push_back(*primary->read(track, sample).packet);

    // Timestamp, sync and metadata queries on forked readers do not touch remote data.
    const auto before = io->bytes_read();
    for (int i = 0; i < 100; ++i)
        for (auto& reader : readers)
            for (std::size_t track = 0; track < 4; ++track) {
                assert(reader->count_samples(track) == expected[track].size());
                assert(reader
                           ->find_sample_index(track, expected[track][0].timestamp,
                                               MP4Container::SearchMode::Before)
                           .has_value());
                reader->find_sync_sample_index(track, 0);
                reader->metadata("sample_todo");
            }
    assert(io->bytes_read() == before);

    // A single container is also safe to read from multiple threads. Unlike
    // forks, its GPAC handle/cursor and lazy indexes must be serialized.
    auto shared = std::make_shared<MP4Container>(io);
    io->enable_delay();
    std::atomic<bool> correct{true};
    std::barrier same_handle_start(workers);
    std::vector<std::thread> same_handle_threads;
    for (int w = 0; w < workers; ++w) {
        same_handle_threads.emplace_back([&, w] {
            try {
                same_handle_start.arrive_and_wait();
                for (int i = 0; i < 20; ++i) {
                    const auto track = static_cast<std::size_t>((w + i) % 4);
                    const auto index =
                        static_cast<std::size_t>((w + 3 * i) % expected[track].size());
                    const auto& want = expected[track][index];
                    const auto actual = *shared->read(track, index).packet;
                    if (actual.data != want.data || actual.timestamp != want.timestamp ||
                        actual.decode_timestamp != want.decode_timestamp ||
                        actual.type != want.type)
                        correct = false;
                    if (!shared->find_sample_index(track, want.timestamp,
                                                   MP4Container::SearchMode::Exact) ||
                        shared->count_samples(track) != expected[track].size())
                        correct = false;
                    (void)shared->find_sync_sample_index(track, index);
                    if (shared->metadata("sample_todo") != primary->metadata("sample_todo"))
                        correct = false;
                    if (track < 4) {
                        const auto video = shared->read(track, index, true);
                        if (!video.config || !video.packet || video.packet->data != want.data)
                            correct = false;
                        const auto packet_only = shared->read(track, index, false);
                        if (packet_only.config || !packet_only.packet ||
                            packet_only.packet->data != want.data)
                            correct = false;
                    }
                    if (w == 0 && i == 5) {
                        auto fork = shared->fork_reader();
                        if (fork->read(track, index).packet->data != want.data)
                            correct = false;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "same-container concurrent read failed: %s\n", e.what());
                correct = false;
            } catch (...) {
                correct = false;
            }
        });
    }
    for (auto& thread : same_handle_threads)
        thread.join();
    assert(correct);

    std::barrier start(workers);
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([&, w] {
            try {
                auto& reader = *readers[w];
                start.arrive_and_wait();
                for (int i = 0; i < 40; ++i) {
                    const auto track = static_cast<std::size_t>((w + i) % 4);
                    const auto sample =
                        static_cast<std::size_t>((w + i * 3) % expected[track].size());
                    const auto actual = *reader.read(track, sample).packet;
                    const auto& want = expected[track][sample];
                    if (actual.data != want.data || actual.timestamp != want.timestamp ||
                        actual.decode_timestamp != want.decode_timestamp ||
                        actual.type != want.type)
                        correct = false;
                }
            } catch (...) {
                correct = false;
            }
        });
    }
    for (auto& thread : threads)
        thread.join();
    assert(correct);
    // Even with slow remote-like reads, no MPDS-wide I/O mutex serializes workers.
    assert(io->max_parallel_reads() >= 2);

    // Independent public Dataset readers share immutable FileIO and each own
    // their own decoder and executor.
    auto dataset_memory = std::make_shared<mpds::utils::MemoryFile>();
    constexpr std::size_t dataset_frames = 40;
    {
        auto options = mpds::test::video_create_options();
        options.column_options["video"].timescale = 25;
        options.spec = mpds::test::video_schema({"video"});
        auto writer = mpds::test::create_dataset(dataset_memory, std::move(options));
        for (std::size_t i = 0; i < dataset_frames; ++i)
            writer
                ->write(mpds::Timestamp(i, 25),
                        {{"video", mpds::test::video_frame(static_cast<std::uint8_t>(32 + i * 3))}})
                .get();
        writer->close().get();
    }
    std::vector<std::uint8_t> dataset_bytes(dataset_memory->size());
    assert(dataset_memory->read_at(0, dataset_bytes) == dataset_bytes.size());
    auto slow_dataset_file = std::make_shared<SlowFile>(std::move(dataset_bytes));
    slow_dataset_file->enable_delay();

    std::vector<std::thread> dataset_workers;
    for (int w = 0; w < workers; ++w) {
        dataset_workers.emplace_back([&] {
            try {
                TestExecutor executor;
                auto dataset =
                    mpds::Dataset::open(slow_dataset_file).get();
                for (std::size_t i = 0; i < dataset_frames; ++i) {
                    const auto row = dataset->read(mpds::Timestamp(i, 25)).get();
                    if (std::abs(int(mpds::test::pixel(row.at("video"))) - int(32 + i * 3)) > 5)
                        correct = false;
                }
                dataset->close().get();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "concurrent Dataset reader failed: %s\\n", e.what());
                correct = false;
            } catch (...) {
                correct = false;
            }
        });
    }
    for (auto& thread : dataset_workers)
        thread.join();
    assert(correct);
    assert(slow_dataset_file->max_parallel_reads() >= 2);
}
