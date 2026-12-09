// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/dataset/codec_registry.hpp"

#include <algorithm>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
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

    std::shared_ptr<const Tensor> to_tensor() const override {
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

class DecodeBarrier {
  public:
    void enqueue(std::function<void()> callback) {
        {
            std::lock_guard lock(mutex_);
            callbacks_.push_back(std::move(callback));
            ++arrivals_;
            max_pending_ = std::max(max_pending_, callbacks_.size());
        }
        changed_.notify_all();
    }

    bool wait_for_arrivals(std::size_t count) {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(5),
                                 [this, count] { return arrivals_ >= count; });
    }

    void release() {
        std::deque<std::function<void()>> callbacks;
        {
            std::lock_guard lock(mutex_);
            callbacks.swap(callbacks_);
        }
        for (auto& callback : callbacks)
            callback();
    }

    void release_one(bool last = false) {
        std::function<void()> callback;
        {
            std::lock_guard lock(mutex_);
            assert(!callbacks_.empty());
            if (last) {
                callback = std::move(callbacks_.back());
                callbacks_.pop_back();
            } else {
                callback = std::move(callbacks_.front());
                callbacks_.pop_front();
            }
        }
        callback();
    }

    std::size_t max_pending() const {
        std::lock_guard lock(mutex_);
        return max_pending_;
    }

  private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::function<void()>> callbacks_;
    std::size_t arrivals_ = 0;
    std::size_t max_pending_ = 0;
};

class ConcurrentJsonDecoder final : public codecs::DataDecoder {
  public:
    explicit ConcurrentJsonDecoder(std::shared_ptr<DecodeBarrier> barrier)
        : barrier_(std::move(barrier)) {}

    codecs::CodecState state() const noexcept override {
        return state_;
    }

    void decode(codecs::EncodedDataSample sample) override {
        if (state_ == codecs::CodecState::Closed)
            throw std::logic_error("test JSON decoder is closed");
        if (sample.config) {
            if (sample.config->codec_uri != "urn:ietf:rfc:8259")
                throw std::invalid_argument("unexpected test JSON codec");
            state_ = codecs::CodecState::Configured;
        }
        if (sample.packet) {
            if (state_ != codecs::CodecState::Configured)
                throw std::logic_error("test JSON decoder requires configuration");
            const auto& bytes = sample.packet->data;
            const auto text = std::string(bytes.begin(), bytes.end());
            output_ = codecs::DataSample{
                .value = Object::parse(text),
                .timestamp = sample.packet->timestamp,
                .duration = sample.packet->duration,
            };
        }
    }

    std::optional<codecs::DataSample> try_receive() override {
        auto result = std::move(output_);
        output_.reset();
        return result;
    }

    utils::Task<void> flush() override {
        if (state_ != codecs::CodecState::Configured)
            throw std::logic_error("test JSON decoder is not configured");
        co_await utils::schedule_on(schedule_);
    }

    void reset() override {
        if (state_ == codecs::CodecState::Closed)
            throw std::logic_error("test JSON decoder is closed");
        state_ = codecs::CodecState::Unconfigured;
        output_.reset();
    }

    void close() noexcept override {
        state_ = codecs::CodecState::Closed;
        output_.reset();
    }

  private:
    std::shared_ptr<DecodeBarrier> barrier_;
    utils::Schedule schedule_ = [barrier = barrier_](std::function<void()> callback) {
        barrier->enqueue(std::move(callback));
    };
    codecs::CodecState state_ = codecs::CodecState::Unconfigured;
    std::optional<codecs::DataSample> output_;
};

void test_cross_column_read_concurrency() {
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.columns.emplace("left", ScalarSpec{DataType::Object});
    create.spec.columns.emplace("right", ScalarSpec{DataType::Object});
    auto writer = Dataset::create(file, std::move(create)).get();
    for (std::int64_t i = 0; i < 2; ++i) {
        writer->write_sample({Timestamp(i, 1), "left",
                              Object{{"column", "left"}, {"index", i}}}).get();
        writer->write_sample({Timestamp(i, 1), "right",
                              Object{{"column", "right"}, {"index", i}}}).get();
    }
    writer->close().get();

    auto barrier = std::make_shared<DecodeBarrier>();
    auto registry = std::make_shared<DatasetCodecRegistry>(false);
    registry->register_decoder(
        "parallel-json", DecoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [barrier](std::string_view, const ColumnOpenOptions&) {
                return std::make_unique<ConcurrentJsonDecoder>(barrier);
            },
        });
    OpenOptions open;
    open.codec_registry = registry;
    open.column_options["left"].decoder = "parallel-json";
    open.column_options["right"].decoder = "parallel-json";
    auto reader = Dataset::open(file, open).get();

    auto samples = reader->read_samples();
    std::map<std::string, std::vector<Timestamp>> observed;
    auto record = [&](const DatasetSample& sample) {
        const auto& value = std::get<Object>(sample.value);
        assert(value.at("column") == sample.key);
        const auto index = value.at("index").get<std::int64_t>();
        assert(sample.coord == Timestamp(index, 1));
        observed[sample.key].push_back(sample.coord);
    };

    // The first next() starts one read per column. Each decoder waits at an
    // asynchronous two-party barrier, proving both reads are in flight before
    // either result is allowed to complete.
    auto cancelled = std::make_unique<utils::Task<std::optional<DatasetSample>>>(
        samples.next());
    cancelled->start();
    // Submission is synchronous up to the codec's own suspension point;
    // neither the Dataset nor the iterator schedules work on another thread.
    const bool first_overlap = barrier->wait_for_arrivals(2);
    cancelled.reset();
    barrier->release();
    const auto first_sample = samples.next().get();
    assert(first_overlap);
    assert(first_sample);
    record(*first_sample);
    const auto second_sample = samples.next().get();
    assert(second_sample);
    record(*second_sample);

    // Both second samples are started once their first results are consumed.
    auto third = samples.next();
    third.start();
    const bool second_overlap = barrier->wait_for_arrivals(4);
    barrier->release();
    const auto third_sample = third.get();
    assert(second_overlap);
    assert(third_sample);
    record(*third_sample);
    const auto fourth_sample = samples.next().get();
    assert(fourth_sample);
    record(*fourth_sample);

    assert(!samples.next().get());
    assert(barrier->max_pending() == 2);
    assert((observed.at("left") ==
            std::vector<Timestamp>{Timestamp(0, 1), Timestamp(1, 1)}));
    assert((observed.at("right") ==
            std::vector<Timestamp>{Timestamp(0, 1), Timestamp(1, 1)}));
    reader->close().get();

    // The first completed column must be returned without waiting for the
    // other column. Closing an idle iterator's Dataset drains its pending read.
    auto closing_reader = Dataset::open(file, open).get();
    auto closing_samples = closing_reader->read_samples();
    auto first = closing_samples.next();
    first.start();
    assert(barrier->wait_for_arrivals(6));
    barrier->release_one();
    assert(first.ready());
    assert(first.get().has_value());
    auto close = closing_reader->close();
    close.start();
    assert(!close.ready());
    barrier->release_one();
    assert(close.ready());
    close.get();
    rejects([&] { closing_samples.next().get(); });

    // Destroying the Dataset after next() has completed must also cancel
    // queued reads, even if its now-invalid iterator still exists.
    auto abandoned_reader = Dataset::open(file, open).get();
    auto abandoned_samples = abandoned_reader->read_samples();
    auto next = abandoned_samples.next();
    next.start();
    assert(barrier->wait_for_arrivals(8));
    barrier->release_one();
    assert(next.get().has_value());
    abandoned_reader.reset();
    barrier->release_one();

    // Ordered reads still start both columns before waiting, but a later
    // completion must not overtake the earliest coordinate/key.
    auto ordered_reader = Dataset::open(file, open).get();
    auto ordered = ordered_reader->read_samples({}, true);
    auto first_ordered = ordered.next();
    first_ordered.start();
    assert(barrier->wait_for_arrivals(10));
    barrier->release_one(true);
    assert(!first_ordered.ready());
    barrier->release_one();
    auto left = first_ordered.get();
    assert(left && left->key == "left" && left->coord == Timestamp(0, 1));
    auto right = ordered.next().get();
    assert(right && right->key == "right" && right->coord == Timestamp(0, 1));
    auto next_ordered = ordered.next();
    next_ordered.start();
    assert(barrier->wait_for_arrivals(12));
    barrier->release_one(true);
    assert(!next_ordered.ready());
    barrier->release_one();
    left = next_ordered.get();
    assert(left && left->key == "left" && left->coord == Timestamp(1, 1));
    right = ordered.next().get();
    assert(right && right->key == "right" && right->coord == Timestamp(1, 1));
    assert(!ordered.next().get());
    ordered_reader->close().get();
}

} // namespace

void test_main(int, char**) {
    constexpr std::size_t frame_count = 24;
    auto file = std::make_shared<utils::MemoryFile>();

    CreateOptions create;
    create.spec = video_schema({"front", "rear"});
    // Keep this concurrency test on the baseline H.264 path rather than
    // depending on optional AV1 decoder plugins.
    create.column_options["front"].encoder = "h264";
    create.column_options["rear"].encoder = "h264";
    // The invalid-image gate below deliberately exercises shape validation.
    create.spec.columns.at("front") = ImageSpec{
        .shape = std::vector<std::size_t>{video_height, video_width}, .format = ImageFormat::L};
    auto writer = Dataset::create(file, std::move(create)).get();

    // A paused invalid sample must not block writes to independent columns.
    Pause write_pause;
    write_pause.arm();
    auto first_write = writer->write_sample(
        {{0, 25},
         "front",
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
    assert(first_sample && first_sample->coord == Timestamp(0, 25));
    if (first_sample->key == "front")
        check_pixel(first_sample->value, 20);
    else {
        assert(first_sample->key == "rear");
        check_pixel(first_sample->value, 80);
    }

    // Parallel reads on independent iterators sharing the same MP4 index.
    std::vector<Dataset::SampleIterator> streams;
    streams.reserve(frame_count);
    for (std::size_t i = 0; i < frame_count; ++i)
        streams.emplace_back(reader->read_samples(
            {.coords = std::vector<Timestamp>{{static_cast<std::int64_t>(i), 25}},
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
    assert(pending_read.get().has_value());
    replacement_close->get();
    rejects([&] { retry_reader->read_samples(); });

    test_cross_column_read_concurrency();
}
