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

void check_pixel(const Value& image, std::uint8_t expected) {
    assert(std::holds_alternative<std::shared_ptr<const Image>>(image));
    assert(std::abs(static_cast<int>(pixel(image)) - expected) <= 3);
}

template <class F> void rejects(F&& action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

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

// Hold a writer after it acquires the Dataset row gate. Validation rejects
// this image before submitting it to any codec.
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
    create.column_options["front"].time_base = Timestamp(1, 25);
    create.column_options["rear"].time_base = Timestamp(1, 25);
    auto writer = Dataset::create(file, std::move(create)).get();

    // Cancel an actual waiter while a previous write owns the FIFO row gate.
    // The first input fails schema validation before any codec side effects.
    Pause write_pause;
    write_pause.arm();
    Row invalid{{"front",
                 std::shared_ptr<const Image>(std::make_shared<PausingInvalidImage>(write_pause))}};
    auto first_write = writer->write(Timestamp(0, 25), std::move(invalid));
    std::thread writer_thread([&] { first_write.start(); });
    write_pause.wait_until_blocked();

    auto cancelled_write = std::make_unique<utils::Task<void>>(
        writer->write(Timestamp(1, 25), {{"front", video_frame(21)}}));
    cancelled_write->start();
    assert(!cancelled_write->ready());
    cancelled_write.reset();

    write_pause.release();
    writer_thread.join();
    rejects([&] { first_write.get(); });
    writer->write(Timestamp(0, 25), {{"front", video_frame(20)}, {"rear", video_frame(80)}}).get();

    // Ordered partial-row submissions and MP4 round-trip after cancellation.
    std::vector<utils::Task<void>> writes;
    writes.reserve(frame_count - 1);
    for (std::size_t i = 1; i < frame_count; ++i) {
        Row row{{"front", video_frame(static_cast<std::uint8_t>(20 + i))}};
        if (i % 2 == 0)
            row.emplace("rear", video_frame(static_cast<std::uint8_t>(80 + i)));
        writes.emplace_back(
            writer->write(Timestamp(static_cast<std::int64_t>(i), 25), std::move(row)));
    }
    for (auto& write : writes)
        write.start();

    auto write_close = writer->close();
    write_close.start();
    for (auto& write : writes)
        write.get();
    write_close.get();
    rejects([&] { writer->write(Timestamp(25, 25), {{"front", video_frame(1)}}).get(); });

    Pause read_pause;
    auto source = std::make_shared<PausingFile>(file, read_pause);
    auto reader = Dataset::open(source).get();

    // A destroyed unstarted read must not acquire a Dataset operation lease.
    {
        auto cancelled_read =
            std::make_unique<utils::Task<Row>>(reader->read(Timestamp(0, 25)));
    }

    // Iterator concurrent next() calls must reject overlap while one is
    // genuinely blocked on sample I/O.
    auto range = reader->read_range();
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
    assert(first_sample && first_sample->timestamp == Timestamp(0, 25) &&
           first_sample->key == "front");

    // Parallel reads on independent decoder contexts and the same MP4 index.
    std::vector<utils::Task<Row>> reads;
    reads.reserve(frame_count);
    for (std::size_t i = 0; i < frame_count; ++i)
        reads.emplace_back(reader->read(Timestamp(static_cast<std::int64_t>(i), 25)));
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
        const auto row = reads[i].get();
        assert(row.contains("front"));
        check_pixel(row.at("front"), static_cast<std::uint8_t>(20 + i));
        if (i % 2 == 0) {
            assert(row.contains("rear"));
            check_pixel(row.at("rear"), static_cast<std::uint8_t>(80 + i));
        } else {
            assert(!row.contains("rear"));
        }
    }
    reader->close().get();
    rejects([&] { reader->read(Timestamp(0, 25)).get(); });

    // A cancelled close leader hands responsibility to another close caller,
    // even though a sample read remains blocked in the underlying FileIO.
    auto retry_reader = Dataset::open(source).get();
    read_pause.arm();
    auto pending_read =
        std::make_unique<utils::Task<Row>>(retry_reader->read(Timestamp(0, 25)));
    std::thread pending_thread([&] { pending_read->start(); });
    read_pause.wait_until_blocked();

    auto cancelled_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    cancelled_close->start();
    auto replacement_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    replacement_close->start();
    cancelled_close.reset();

    read_pause.release();
    pending_thread.join();
    assert(pending_read->get().contains("front"));
    replacement_close->get();
    rejects([&] { retry_reader->read(Timestamp(0, 25)).get(); });
}
