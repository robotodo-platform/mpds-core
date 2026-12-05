// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <barrier>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {

// Block a real Dataset operation, not an artificial Dataset executor queue.
class Pause {
  public:
    void arm() {
        std::lock_guard lock(mutex_);
        active_ = true;
        entered_ = false;
    }

    void block() {
        std::unique_lock lock(mutex_);
        if (!active_)
            return;
        entered_ = true;
        changed_.notify_all();
        changed_.wait(lock, [this] { return !active_; });
    }

    void wait_until_blocked() {
        std::unique_lock lock(mutex_);
        if (!changed_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; }))
            throw std::runtime_error("Dataset test operation never reached its I/O gate");
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            active_ = false;
        }
        changed_.notify_all();
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool active_ = false;
    bool entered_ = false;
};

// Hold a sample in schema validation before submitting it to a codec.
class PausingInvalidImage final : public Image {
  public:
    explicit PausingInvalidImage(Pause& pause) : pause_(pause) {}

    ImageFormat format() const noexcept override {
        return ImageFormat::GRAY8;
    }

    std::uint32_t width() const noexcept override {
        pause_.block();
        return 0;
    }

    std::uint32_t height() const noexcept override {
        return video_height;
    }

    std::shared_ptr<const Tensor> tensor() const override {
        throw std::logic_error("invalid test image must never reach a codec");
    }

  private:
    Pause& pause_;
};

class PausingFile final : public utils::FileIO {
  public:
    PausingFile(std::shared_ptr<utils::MemoryFile> file, Pause& pause)
        : file_(std::move(file)), pause_(pause) {}

    std::uint64_t size() const override {
        return file_->size();
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> out) override {
        pause_.block();
        return file_->read_at(offset, out);
    }

    void write_at(std::uint64_t offset, std::span<const std::uint8_t> in) override {
        file_->write_at(offset, in);
    }

    void truncate(std::uint64_t size) override {
        file_->truncate(size);
    }

    void flush() override {
        file_->flush();
    }

  private:
    std::shared_ptr<utils::MemoryFile> file_;
    Pause& pause_;
};

} // namespace

void test_main(int, char**) {
    constexpr std::size_t frame_count = 24;
    auto file = std::make_shared<utils::MemoryFile>();

    CreateOptions create;
    create.spec = video_schema({"front", "rear"});
    // The invalid-image gate below deliberately exercises shape validation.
    create.spec.columns.at("front") =
        ImageSpec{.shape = std::vector<std::size_t>{video_height, video_width},
                  .format = ImageFormat::L};
    auto writer = Dataset::create(file, std::move(create)).get();

    // A paused invalid sample must not block writes to independent columns.
    Pause write_pause;
    write_pause.arm();
    auto first_write = writer->write_sample({{0, 25}, "front",
        std::shared_ptr<const Image>(std::make_shared<PausingInvalidImage>(write_pause))});
    std::thread writer_thread([&] { first_write.start(); });
    write_pause.wait_until_blocked();
    writer->write_sample({{0, 25}, "rear", video_frame(80)}).get();
    write_pause.release();
    writer_thread.join();
    rejects([&] { first_write.get(); });
    writer->write_sample({{0, 25}, "front", video_frame(20)}).get();

    std::vector<utils::Task<void>> writes;
    for (std::size_t i = 1; i < frame_count; ++i) {
        const Timestamp coord(static_cast<std::int64_t>(i), 25);
        writes.emplace_back(writer->write_sample({coord, "front", video_frame(20 + i)}));
        if (i % 2 == 0)
            writes.emplace_back(writer->write_sample({coord, "rear", video_frame(80 + i)}));
    }
    for (auto& write : writes)
        write.start();

    auto write_close = writer->close();
    write_close.start();
    for (auto& write : writes)
        write.get();
    write_close.get();
    rejects([&] { writer->write_sample({{25, 25}, "front", video_frame(1)}).get(); });

    Pause read_pause;
    auto source = std::make_shared<PausingFile>(file, read_pause);
    auto reader = Dataset::open(source).get();

    // A destroyed unstarted read must not acquire a Dataset operation lease.
    {
        auto stream = reader->read_samples();
        auto cancelled_read = stream.next();
    }

    // Iterator concurrent next() calls must reject overlap while one is
    // genuinely blocked on sample I/O.
    auto range = reader->read_samples();
    auto first_next = range.next();
    auto overlapping_next = range.next();
    read_pause.arm();
    std::thread range_thread([&] { first_next.start(); });
    read_pause.wait_until_blocked();
    overlapping_next.start();
    rejects([&] { overlapping_next.get(); });
    read_pause.release();
    range_thread.join();
    const auto first_sample = first_next.get();
    assert(first_sample && first_sample->coord == Timestamp(0, 25) &&
           first_sample->key == "front");

    // Parallel reads on independent iterators sharing the same MP4 index.
    std::vector<Dataset::AsyncIterator> streams;
    streams.reserve(frame_count);
    for (std::size_t i = 0; i < frame_count; ++i)
        streams.emplace_back(reader->read_samples({
            .coords = std::vector<Timestamp>{{static_cast<std::int64_t>(i), 25}},
            .keys = std::vector<std::string>{"front"}}));
    std::vector<utils::Task<std::optional<DatasetSample>>> reads;
    for (auto& stream : streams)
        reads.emplace_back(stream.next());
    std::barrier read_start(static_cast<std::ptrdiff_t>(reads.size()));
    std::vector<std::thread> starters;
    starters.reserve(reads.size());
    read_pause.arm();
    for (std::size_t i = 0; i < reads.size(); ++i)
        starters.emplace_back([&, i] {
            read_start.arrive_and_wait();
            reads[i].start();
        });
    read_pause.wait_until_blocked();
    read_pause.release();
    for (auto& starter : starters)
        starter.join();
    for (std::size_t i = 0; i < reads.size(); ++i) {
        const auto sample = reads[i].get();
        assert(sample && sample->key == "front" &&
               sample->coord == Timestamp(static_cast<std::int64_t>(i), 25));
        check_pixel(sample->value, static_cast<std::uint8_t>(20 + i));
        assert(!streams[i].next().get());
    }
    for (std::size_t i = 0; i < frame_count; i += 2)
        check_pixel(read_at(*reader, Timestamp(i, 25)).at("rear"), 80 + i);
    reader->close().get();
    rejects([&] { reader->read_samples(); });

    // A cancelled close leader hands responsibility to another close caller,
    // even though a sample read remains blocked in the underlying FileIO.
    auto retry_reader = Dataset::open(source).get();
    read_pause.arm();
    auto pending_stream = retry_reader->read_samples();
    auto pending_read = pending_stream.next();
    std::thread pending_thread([&] { pending_read.start(); });
    read_pause.wait_until_blocked();

    auto cancelled_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    cancelled_close->start();
    auto replacement_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    replacement_close->start();
    cancelled_close.reset();

    read_pause.release();
    pending_thread.join();
    assert(pending_read.get()->key == "front");
    replacement_close->get();
    rejects([&] { retry_reader->read_samples(); });
}
