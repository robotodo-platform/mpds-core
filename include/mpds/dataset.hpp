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

// One stored sample from one Dataset column.
struct DatasetSample {
    Timestamp coord;
    std::string key;
    Value value;
};

struct SampleCoord {
    Timestamp coord;
    std::string key;
    bool operator==(const SampleCoord&) const = default;
};

struct Interval {
    std::optional<Timestamp> begin;
    std::optional<Timestamp> end;
    bool include_begin = true;
    bool include_end = false;
};

using CoordSelection = std::variant<Interval, std::vector<Timestamp>>;

struct Selection {
    std::optional<CoordSelection> coords;
    std::optional<std::vector<std::string>> keys;
};

struct ColumnCreateOptions {
    std::optional<std::string> encoder;
    // Backend-specific textual options. GStreamer forwards keys directly as
    // element properties. WebCodecs currently recognizes "key_frame_interval".
    std::map<std::string, std::string> encoder_options;
    std::optional<DeviceSpec> device;
    // Timestamp unit in seconds; MP4's integer track timescale is derived internally.
    std::optional<utils::Fraction> time_base;
    // Round off-grid coordinates to the nearest time-base tick (ties to even).
    bool time_rounding = false;
};

struct CreateOptions {
    DatasetSpec spec;
    std::optional<Object> userdata;
    std::map<std::string, ColumnCreateOptions> column_options;
    std::shared_ptr<const DatasetCodecRegistry> codec_registry;
    // Default data placement device; per-column device wins.
    std::optional<DeviceSpec> device;
};

struct ColumnOpenOptions {
    std::optional<std::string> decoder;
    // Backend-specific textual decoder options; WebCodecs currently accepts none.
    std::map<std::string, std::string> decoder_options;
    std::optional<DeviceSpec> device;
};

struct OpenOptions {
    std::map<std::string, ColumnOpenOptions> column_options;
    std::shared_ptr<const DatasetCodecRegistry> codec_registry;
    // Default device for decoded data placement; per-column device wins.
    std::optional<DeviceSpec> device;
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
    // Application-owned JSON value; writable until the writer is closed.
    std::optional<Object> userdata() const;
    void set_userdata(std::optional<Object> value);
    utils::Task<void> write_sample(DatasetSample sample);
    // An omitted coordinate advances this column by one effective time-base tick.
    utils::Task<void> write_sample(std::optional<Timestamp> coord, std::string key, Value value);
    class SampleIterator;

    class CoordIterator {
      public:
        utils::Task<std::optional<SampleCoord>> next();

      private:
        friend class Dataset;
        friend class SampleIterator;

        struct NextState {
            std::atomic_flag active = ATOMIC_FLAG_INIT;
        };

        struct TrackCursor {
            std::size_t track;
            std::string column;
            container::MP4TrackDecoder* decoder;
            const DataSpec* spec;
            std::size_t next;
            std::size_t count;
            std::size_t next_discrete = 0;
            std::optional<std::pair<Timestamp, std::size_t>> head = std::nullopt;
        };

        CoordIterator(Dataset* owner, Selection selection);
        void refresh(TrackCursor& cursor);
        TrackCursor* next_impl();
        void advance(TrackCursor& cursor);
        Dataset* owner_;
        Selection selection_;
        std::vector<TrackCursor> tracks_;
        std::shared_ptr<NextState> next_state_ = std::make_shared<NextState>();
    };

    class SampleIterator {
      public:
        utils::Task<std::optional<DatasetSample>> next();
        SampleIterator(SampleIterator&&) noexcept = default;
        SampleIterator& operator=(SampleIterator&&) noexcept = default;
        SampleIterator(const SampleIterator&) = delete;
        SampleIterator& operator=(const SampleIterator&) = delete;

      private:
        friend class Dataset;
        struct CompletionQueue;
        struct PendingReads;
        explicit SampleIterator(CoordIterator coords, bool group_coord);
        static utils::Task<void> read_one(Dataset* owner,
                                          std::shared_ptr<CompletionQueue> queue,
                                          std::size_t column,
                                          container::MP4TrackDecoder* decoder,
                                          std::size_t index);
        CoordIterator coords_;
        bool group_coord_;
        std::shared_ptr<PendingReads> pending_;
    };

    // read_samples preserves presentation order within each column; ordering
    // between columns is unspecified unless group_coord is true. Grouped reads
    // and read_coords currently merge columns in coordinate/key order.
    // Discrete coordinates are sorted and deduplicated for both APIs.
    // Empty keys/coords select nothing.
    // Keep the dataset and iterator alive until all next() tasks complete.
    SampleIterator read_samples(Selection selection = {}, bool group_coord = false);
    CoordIterator read_coords(Selection selection = {});
    // Number of selected samples per selected column (including empty columns).
    std::map<std::string, std::size_t> count(Selection selection = {});
    // Minimum / maximum presentation coordinate per non-empty selected column.
    std::map<std::string, Timestamp> min_coord(Selection selection = {});
    std::map<std::string, Timestamp> max_coord(Selection selection = {});

    utils::Task<void> close();

  private:
    void initialize(DatasetSpec spec, const std::map<std::string, ColumnCreateOptions>& options,
                    std::optional<DeviceSpec> device, const DatasetCodecRegistry& registry);
    void open_column(const std::string& name, const DataSpec& dtype, std::size_t track,
                     const OpenOptions& options,
                     std::shared_ptr<const DatasetCodecRegistry> registry,
                     std::optional<codecs::CodecConfig> config_override = {});
    void _open_v2(const DatasetSpec& spec, const OpenOptions& options,
                  std::shared_ptr<const DatasetCodecRegistry> registry);
    Dataset();
    void begin_operation();
    void finish_operation(utils::detail::ExecutionGate* gate = nullptr);
    void abandon_close();
    std::unique_ptr<container::MP4Container> storage_;
    mutable std::mutex state_mutex_;
    std::shared_ptr<utils::AsyncEvent> state_changed_;
    std::vector<std::weak_ptr<SampleIterator::PendingReads>> pending_reads_;
    std::size_t active_operations_ = 0;
    bool closing_ = false;
    bool close_in_progress_ = false;
    std::exception_ptr close_error_;
    DatasetSpec spec_;
    std::optional<Object> userdata_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackEncoder>> writers_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackDecoder>> readers_;
    bool closed_ = false;
    std::atomic<bool> writer_failed_ = false;
};

} // namespace mpds
