// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/common.hpp"
#include "mpds/dataset/spec.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include "mpds/device.hpp"
#include "mpds/utils/fraction.hpp"
#include "mpds/utils/io.hpp"
#include "mpds/utils/task.hpp"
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
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace mpds::container {
class MP4Container;
class MP4TrackDecoder;
class MP4TrackEncoder;
} // namespace mpds::container

namespace mpds::utils {
class AsyncEvent;
} // namespace mpds::utils

namespace mpds {

class DatasetCodecRegistry;

using Timestamp = utils::Fraction;
using Row = std::unordered_map<std::string, Value>;

// One stored sample from one Dataset column.
struct DatasetSample {
    Timestamp timestamp;
    std::string key;
    Value value;
};

// Exact requires a sample at the requested timestamp. Previous selects the
// latest sample at or before it independently for each selected column.
enum class ReadMode { Exact, Previous };

struct ColumnCreateOptions {
    std::optional<std::string> encoder;
    // Backend-specific textual options. GStreamer reserves "pixel_format" for
    // its encoder output format; other keys are plugin properties. WebCodecs
    // currently recognizes "key_frame_interval".
    std::map<std::string, std::string> encoder_options;
    std::optional<Device> device;
    // Timestamp unit in seconds; MP4's integer track timescale is derived internally.
    std::optional<utils::Fraction> time_base;
};

struct CreateOptions {
    DatasetSpec spec;
    std::map<std::string, ColumnCreateOptions> column_options;
    std::shared_ptr<const DatasetCodecRegistry> codec_registry;
    // Dataset-wide codec execution default; per-column device wins.
    std::optional<Device> default_device;
};

struct ColumnOpenOptions {
    std::optional<std::string> decoder;
    // Backend-specific textual decoder options; WebCodecs currently accepts none.
    std::map<std::string, std::string> decoder_options;
    std::optional<Device> device;
};

struct OpenOptions {
    std::map<std::string, ColumnOpenOptions> column_options;
    std::shared_ptr<const DatasetCodecRegistry> codec_registry;
    // Default decoder execution device, not an output memory request.
    std::optional<Device> default_device;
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
    // Deferred operations own their input collections.
    utils::Task<Row> read(Timestamp timestamp,
                          std::optional<std::vector<std::string>> columns = std::nullopt,
                          ReadMode mode = ReadMode::Exact);

    // Metadata-only queries over stored coordinates, per selected column.
    std::map<std::string, std::size_t>
    count(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {},
          bool include_begin = true, bool include_end = true,
          std::optional<std::vector<std::string>> columns = std::nullopt);
    std::map<std::string, std::pair<Timestamp, Timestamp>>
    get_coord_range(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {},
                    bool include_begin = true, bool include_end = true,
                    std::optional<std::vector<std::string>> columns = std::nullopt);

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

        AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks);
        Dataset* owner_;
        std::vector<TrackCursor> tracks_;
        std::shared_ptr<NextState> next_state_ = std::make_shared<NextState>();
    };

    // Lazily traverses actual samples in [begin, end). Samples from different
    // columns are returned independently; no timestamps or rows are synthesized.
    AsyncIterator read_range(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {},
                             std::optional<std::vector<std::string>> columns = std::nullopt,
                             bool include_begin = true, bool include_end = false);
    utils::Task<std::vector<Row>>
    read_batch(std::vector<Timestamp> timestamps,
               std::optional<std::vector<std::string>> columns = std::nullopt,
               ReadMode mode = ReadMode::Exact);
    utils::Task<void> close();

  private:
    void initialize(DatasetSpec spec, const std::map<std::string, ColumnCreateOptions>& options,
                    std::optional<Device> device, const DatasetCodecRegistry& registry);
    void open_column(const std::string& name, const DataSpec& dtype, std::size_t track,
                     const OpenOptions& options,
                     std::shared_ptr<const DatasetCodecRegistry> registry,
                     std::optional<codecs::CodecConfig> config_override = {});
    void _open_v1(const DatasetSpecV1& spec, const OpenOptions& options,
                  std::shared_ptr<const DatasetCodecRegistry> registry);
    void _open_v2(const DatasetSpecV2& spec, const OpenOptions& options,
                  std::shared_ptr<const DatasetCodecRegistry> registry);
    void set_schema(DatasetSpec spec);
    Dataset();
    utils::Task<Row> read_impl(Timestamp timestamp, std::optional<std::vector<std::string>> columns,
                               ReadMode mode);
    std::map<std::string, std::pair<std::size_t, std::size_t>>
    index_bounds(std::optional<Timestamp> begin, std::optional<Timestamp> end, bool include_begin,
                 bool include_end, std::optional<std::vector<std::string>> columns);
    void begin_operation();
    void finish_operation();
    void abandon_close();
    utils::Task<void> acquire_write();
    void cancel_write(std::uint64_t ticket);
    void release_write();
    std::unique_ptr<container::MP4Container> storage_;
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
    std::map<std::string, DataSpec> columns_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackEncoder>> writers_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackDecoder>> readers_;
    bool closed_ = false;
    bool writer_failed_ = false;
};

} // namespace mpds
