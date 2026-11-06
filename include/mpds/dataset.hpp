#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/spec.hpp"
#include "mpds/utils/fraction.hpp"
#include "mpds/utils/io.hpp"
#include "mpds/utils/task.hpp"
#include <any>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mpds::av {
class MP4Container;
class MP4VideoTrackReader;
class MP4VideoTrackWriter;
} // namespace mpds::av

namespace mpds::utils {
class AsyncEvent;
class SerialExecutor;
} // namespace mpds::utils

namespace mpds {

using Timestamp = utils::Fraction;
using Row = std::unordered_map<std::string, std::shared_ptr<const Image>>;

// One stored sample from one Dataset column.
struct DatasetSample {
    Timestamp timestamp;
    std::string column;
    std::shared_ptr<const Image> value;
};

// Exact requires a sample at the requested timestamp. Previous selects the
// latest sample at or before it independently for each selected column.
enum class ReadMode { Exact, Previous };

struct ColumnCreateOptions {
    std::string encoder;
    std::any encoder_options;
    std::optional<std::uint32_t> timescale;
};

struct CreateOptions {
    DatasetSpec spec;
    std::map<std::string, ColumnCreateOptions> columns;
    utils::Schedule executor;
};

struct ColumnOpenOptions {
    std::string decoder;
    std::any decoder_options;
};

struct OpenOptions {
    std::map<std::string, ColumnOpenOptions> columns;
    utils::Schedule executor;
};

class Dataset {
  public:
    static utils::Task<std::unique_ptr<Dataset>> create(const std::filesystem::path& path,
                                                        CreateOptions options);
    static utils::Task<std::unique_ptr<Dataset>> create(std::shared_ptr<utils::FileIO> file,
                                                        CreateOptions options);
    static utils::Task<std::unique_ptr<Dataset>> open(const std::filesystem::path& path,
                                                      OpenOptions options = {});
    static utils::Task<std::unique_ptr<Dataset>> open(std::shared_ptr<utils::FileIO> file,
                                                      OpenOptions options = {});
    ~Dataset();
    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;

    const DatasetSpec& spec() const noexcept;
    utils::Task<void> write(Timestamp timestamp, Row values);
    utils::Task<Row> read(Timestamp timestamp,
                          std::optional<std::span<const std::string>> columns = std::nullopt,
                          ReadMode mode = ReadMode::Exact);

    class AsyncIterator {
      public:
        utils::Task<std::optional<DatasetSample>> next();

      private:
        friend class Dataset;

        struct NextState {
            std::atomic_flag active = ATOMIC_FLAG_INIT;
        };

        struct TrackCursor {
            std::size_t track;
            std::string column;
            std::size_t next;
            std::size_t count;
        };

        AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks,
                      std::optional<Timestamp> end);
        Dataset* owner_;
        std::vector<TrackCursor> tracks_;
        std::optional<Timestamp> end_;
        std::shared_ptr<NextState> next_state_ = std::make_shared<NextState>();
    };

    // Lazily traverses actual samples in [begin, end). Samples from different
    // columns are returned independently; no timestamps or rows are synthesized.
    AsyncIterator read_range(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {},
                             std::optional<std::span<const std::string>> columns = std::nullopt);
    utils::Task<std::vector<Row>>
    read_batch(std::span<const Timestamp> timestamps,
               std::optional<std::span<const std::string>> columns = std::nullopt,
               ReadMode mode = ReadMode::Exact);
    utils::Task<void> close();

  private:
    void initialize(DatasetSpec spec, const std::map<std::string, ColumnCreateOptions>& options);
    void set_schema(DatasetSpec spec);
    explicit Dataset(utils::Schedule schedule);
    utils::Task<Row> read_scheduled(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns, ReadMode mode);
    utils::Task<Row> read_impl(Timestamp timestamp, std::optional<std::vector<std::string>> columns,
                               ReadMode mode);
    utils::Task<std::vector<Row>> read_batch_impl(std::vector<Timestamp> timestamps,
                                                  std::optional<std::vector<std::string>> columns,
                                                  ReadMode mode);
    class OperationGuard;
    class CloseGuard;
    class WriteTicket;
    class WriteGuard;
    void begin_operation();
    void finish_operation();
    void abandon_close();
    utils::Task<void> acquire_write();
    void cancel_write(std::uint64_t ticket);
    void release_write();
#ifndef __EMSCRIPTEN__
    std::shared_ptr<utils::SerialExecutor> owned_executor_;
#endif
    utils::Schedule executor_;
    std::unique_ptr<av::MP4Container> storage_;
    mutable std::mutex state_mutex_;
    std::shared_ptr<utils::AsyncEvent> state_changed_;
    std::size_t active_operations_ = 0;
    bool closing_ = false;
    bool close_in_progress_ = false;
    bool write_active_ = false;
    std::uint64_t next_write_ticket_ = 0;
    std::deque<std::uint64_t> write_waiters_;
    std::exception_ptr close_error_;
    DatasetSpec spec_;
    std::unordered_map<std::string, ImageSpec> image_specs_;
    std::unordered_map<std::string, std::size_t> columns_;
    std::unordered_map<std::string, std::unique_ptr<av::MP4VideoTrackWriter>> writers_;
    std::unordered_map<std::string, std::unique_ptr<av::MP4VideoTrackReader>> readers_;
    bool closed_ = false;
    bool writer_failed_ = false;
};

} // namespace mpds
