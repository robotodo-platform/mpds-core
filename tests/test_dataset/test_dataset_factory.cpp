#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <future>
#include <type_traits>

using namespace mpds;
using namespace mpds::test;

static_assert(std::is_aggregate_v<CreateOptions>);
static_assert(std::is_aggregate_v<OpenOptions>);

namespace {

class CountingFile final : public utils::FileIO {
  public:
    explicit CountingFile(std::shared_ptr<utils::FileIO> file) : file_(std::move(file)) {}

    std::uint64_t size() const override {
        return file_->size();
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> target) override {
        ++reads;
        return file_->read_at(offset, target);
    }

    void write_at(std::uint64_t offset, std::span<const std::uint8_t> data) override {
        file_->write_at(offset, data);
    }

    void truncate(std::uint64_t size) override {
        file_->truncate(size);
    }

    void flush() override {
        file_->flush();
    }

    std::atomic<unsigned> reads = 0;

  private:
    std::shared_ptr<utils::FileIO> file_;
};

utils::Task<void> event_loop_round_trip(utils::Schedule schedule,
                                        std::shared_ptr<utils::FileIO> file) {
    co_await utils::schedule_on(schedule);

    auto options = video_create_options();
    options.columns["video"].timescale = 25;
    auto spec = video_schema({"video"});
    CreateOptions create_options{
        .spec = std::move(spec), .columns = std::move(options.columns), .executor = schedule};
    auto writer = co_await Dataset::create(file, std::move(create_options));
    Row first{{"video", video_frame(96)}};
    Row second{{"video", video_frame(128)}};
    co_await writer->write(Timestamp(0, 25), std::move(first));
    co_await writer->write(Timestamp(1, 25), std::move(second));
    co_await writer->close();

    OpenOptions open_options{.executor = schedule};
    auto reader = co_await Dataset::open(file, std::move(open_options));
    const auto row = co_await reader->read(Timestamp(1, 25));
    assert(std::abs(int(pixel(row.at("video"))) - 128) <= 4);
    co_await reader->close();

    auto invalid = std::make_shared<utils::MemoryFile>();
    {
        av::MP4Container container(invalid, av::MP4Container::Mode::Write);
        const auto track = container.add_track({
            .title = "not-mpds",
            .kind = av::TrackKind::Data,
            .timescale = 25,
        });
        container.write(track, {
                                   .config =
                                       codecs::DataConfig{
                                           .codec_uri = "urn:ietf:rfc:8259",
                                       },
                                   .packet = std::nullopt,
                               });
        container.finalize();
    }
    bool open_failed = false;
    try {
        auto config = OpenOptions{};
        config.executor = schedule;
        (void)co_await Dataset::open(invalid, std::move(config));
    } catch (const std::exception&) {
        open_failed = true;
    }
    assert(open_failed);
}

} // namespace

void test_main(int, char**) {
    TestExecutor executor;
    const auto schedule = executor.schedule();
    auto file = std::make_shared<utils::MemoryFile>();

    // The parent coroutine is running on the same single-thread executor used
    // by Dataset factories and operations. Nested create/open must yield,
    // rather than block that executor waiting for its own queued work.
    event_loop_round_trip(schedule, file).get();

    // Destroying a suspended open cancels its queued continuation. It must not
    // resume against a destroyed coroutine or begin synchronous MP4 parsing.
    auto counted = std::make_shared<CountingFile>(file);
    std::promise<void> blocked;
    std::promise<void> release;
    auto released = release.get_future();
    executor.post([&] {
        blocked.set_value();
        released.wait();
    });
    blocked.get_future().wait();
    {
        auto pending = Dataset::open(counted, {.executor = schedule});
        pending.start();
    }
    release.set_value();
    executor.sync();
    assert(counted->reads == 0);
}
