#include "../support/dataset_test_support.hpp"

#include <barrier>
#include <cassert>
#include <cmath>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {
void check_pixel(const DatasetValue& image, std::uint8_t expected) {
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
} // namespace

void test_main(int, char**) {
    constexpr std::size_t frame_count = 24;
    TestExecutor executor;
    auto file = std::make_shared<utils::MemoryFile>();

    CreateOptions create;
    create.spec = video_schema({"front", "rear"});
    create.columns["front"].timescale = 25;
    create.columns["rear"].timescale = 25;
    create.executor = executor.schedule();
    auto writer = Dataset::create(file, std::move(create)).get();

    // Queue two writes behind a blocked executor. The first acquires the
    // Dataset writer gate and suspends while configuring its track encoders;
    // the second then waits for its FIFO ticket. Cancel that waiter while the
    // executor is held, and verify the first write can still complete.
    auto unblock = std::make_shared<std::promise<void>>();
    auto unblock_signal = unblock->get_future().share();
    std::promise<void> executor_blocked;
    auto blocked = executor_blocked.get_future();
    executor.post([&executor_blocked, unblock_signal] {
        executor_blocked.set_value();
        unblock_signal.wait();
    });
    blocked.wait();

    auto first_write =
        writer->write(Timestamp(0, 25), {{"front", video_frame(20)}, {"rear", video_frame(80)}});
    auto cancelled_write = std::make_unique<utils::Task<void>>(
        writer->write(Timestamp(1, 25), {{"front", video_frame(21)}}));
    first_write.start();
    cancelled_write->start();

    auto release_executor = std::make_shared<std::promise<void>>();
    auto release_signal = release_executor->get_future().share();
    std::promise<void> cancellation_point;
    auto cancellation_ready = cancellation_point.get_future();
    executor.post([&cancellation_point, release_signal] {
        cancellation_point.set_value();
        release_signal.wait();
    });
    unblock->set_value();
    cancellation_ready.wait();
    cancelled_write.reset();
    release_executor->set_value();
    first_write.get();

    // Concurrent submissions are accepted and drained in Dataset write order.
    // Partial rows exercise independent per-column timestamp progression.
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

    OpenOptions open;
    open.executor = executor.schedule();
    auto reader = Dataset::open(file, std::move(open)).get();

    // Cancelling a read suspended on Dataset's executor must release its
    // operation lease so close cannot wait forever.
    auto cancel_executor = std::make_shared<std::promise<void>>();
    auto cancel_signal = cancel_executor->get_future().share();
    std::promise<void> cancel_blocked;
    auto cancel_ready = cancel_blocked.get_future();
    executor.post([&cancel_blocked, cancel_signal] {
        cancel_blocked.set_value();
        cancel_signal.wait();
    });
    cancel_ready.wait();
    auto cancelled_read = std::make_unique<utils::Task<Row>>(reader->read(Timestamp(0, 25)));
    cancelled_read->start();
    cancelled_read.reset();
    cancel_executor->set_value();
    executor.sync();

    // A range iterator is single-consumer: overlapping next() calls are
    // rejected without racing its cursor or duplicating a sample.
    auto range_unblock = std::make_shared<std::promise<void>>();
    auto range_signal = range_unblock->get_future().share();
    std::promise<void> range_blocked;
    auto range_ready = range_blocked.get_future();
    executor.post([&range_blocked, range_signal] {
        range_blocked.set_value();
        range_signal.wait();
    });
    range_ready.wait();
    auto range = reader->read_range();
    auto first_next = range.next();
    auto overlapping_next = range.next();
    first_next.start();
    overlapping_next.start();
    rejects([&] { overlapping_next.get(); });
    range_unblock->set_value();
    const auto first_sample = first_next.get();
    assert(first_sample && first_sample->timestamp == Timestamp(0, 25) &&
           first_sample->column == "front");

    // Multiple reads on one Dataset overlap. The close request must drain all
    // reads accepted before it, rather than rejecting them or closing decoders.
    std::vector<utils::Task<Row>> reads;
    reads.reserve(frame_count);
    for (std::size_t i = 0; i < frame_count; ++i)
        reads.emplace_back(reader->read(Timestamp(static_cast<std::int64_t>(i), 25)));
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

    auto read_close_a = reader->close();
    auto read_close_b = reader->close();
    read_close_a.start();
    read_close_b.start();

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
    read_close_a.get();
    read_close_b.get();
    rejects([&] { reader->read(Timestamp(0, 25)).get(); });

    // A cancelled close leader must release its leadership so another close
    // caller can take over after accepted reads have drained.
    OpenOptions retry_open;
    retry_open.executor = executor.schedule();
    auto retry_reader = Dataset::open(file, std::move(retry_open)).get();

    auto close_unblock = std::make_shared<std::promise<void>>();
    auto close_signal = close_unblock->get_future().share();
    std::promise<void> close_blocked;
    auto close_ready = close_blocked.get_future();
    executor.post([&close_blocked, close_signal] {
        close_blocked.set_value();
        close_signal.wait();
    });
    close_ready.wait();

    auto pending_read = std::make_unique<utils::Task<Row>>(retry_reader->read(Timestamp(0, 25)));
    pending_read->start();
    auto cancelled_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    cancelled_close->start();

    auto release_close = std::make_shared<std::promise<void>>();
    auto release_close_signal = release_close->get_future().share();
    std::promise<void> close_cancellation_point;
    auto close_cancellation_ready = close_cancellation_point.get_future();
    executor.post([&close_cancellation_point, release_close_signal] {
        close_cancellation_point.set_value();
        release_close_signal.wait();
    });
    close_unblock->set_value();
    close_cancellation_ready.wait();

    auto replacement_close = std::make_unique<utils::Task<void>>(retry_reader->close());
    replacement_close->start();
    cancelled_close.reset();
    release_close->set_value();

    assert(pending_read->get().contains("front"));
    replacement_close->get();
    rejects([&] { retry_reader->read(Timestamp(0, 25)).get(); });
}
