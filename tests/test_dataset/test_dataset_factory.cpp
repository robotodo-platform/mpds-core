#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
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
    options.column_options["video"].timescale = 25;
    auto spec = video_schema({"video"});
    CreateOptions create_options{
        .spec = std::move(spec), .column_options = std::move(options.column_options)};
    auto writer = co_await Dataset::create(file, std::move(create_options));
    Row first{{"video", video_frame(96)}};
    Row second{{"video", video_frame(128)}};
    co_await writer->write(Timestamp(0, 25), std::move(first));
    co_await writer->write(Timestamp(1, 25), std::move(second));
    co_await writer->close();

    auto reader = co_await Dataset::open(file);
    const auto row = co_await reader->read(Timestamp(1, 25));
    assert(std::abs(int(pixel(row.at("video"))) - 128) <= 4);
    co_await reader->close();

    auto invalid = std::make_shared<utils::MemoryFile>();
    {
        container::MP4Container container(invalid, container::MP4Container::Mode::Write);
        const auto track = container.add_track({
            .title = "not-mpds",
            .kind = container::TrackKind::Data,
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
        (void)co_await Dataset::open(invalid);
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

    // Dataset operations compose directly when the caller already runs on an
    // event loop; no Dataset-owned worker or nested executor hop is required.
    event_loop_round_trip(schedule, file).get();

    // Destroying an unstarted open must not perform any synchronous MP4 reads.
    auto counted = std::make_shared<CountingFile>(file);
    {
        auto pending = Dataset::open(counted);
    }
    assert(counted->reads == 0);
}
