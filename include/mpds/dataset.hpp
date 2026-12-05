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
    class AsyncIterator;

    class CoordIterator {
      public:
        utils::Task<std::optional<SampleCoord>> next();

      private:
        friend class Dataset;
        friend class AsyncIterator;

        struct NextState {
            std::atomic_flag active = ATOMIC_FLAG_INIT;
        };

        struct TrackCursor {
            std::size_t track;
            std::string column;
            std::size_t next;
            std::size_t count;
        };

        CoordIterator(Dataset* owner, Selection selection);
        void select_interval(const Interval& interval);
        std::optional<SampleCoord> next_impl();
        Dataset* owner_;
        Selection selection_;
        std::vector<TrackCursor> tracks_;
        std::size_t next_discrete_ = 0;
        std::shared_ptr<NextState> next_state_ = std::make_shared<NextState>();
    };

    class AsyncIterator {
      public:
        utils::Task<std::optional<DatasetSample>> next();

      private:
        friend class Dataset;
        explicit AsyncIterator(CoordIterator coords) : coords_(std::move(coords)) {}
        CoordIterator coords_;
        std::optional<SampleCoord> pending_;
    };

    // Both iterators traverse selected sample positions in coordinate/key order.
    // Discrete coordinates are sorted and deduplicated. Empty keys/coords select nothing.
    // Keep the dataset and iterator alive until all next() tasks complete.
    AsyncIterator read_samples(Selection selection = {});
    CoordIterator read_coords(Selection selection = {});

    utils::Task<void> close();

  private:
    void initialize(DatasetSpec spec, const std::map<std::string, ColumnCreateOptions>& options,
                    std::optional<DeviceSpec> device, const DatasetCodecRegistry& registry);
    void open_column(const std::string& name, const DataSpec& dtype, std::size_t track,
                     const OpenOptions& options,
                     std::shared_ptr<const DatasetCodecRegistry> registry,
                     std::optional<codecs::CodecConfig> config_override = {});
    void _open_v1(const DatasetSpecV1& spec, const OpenOptions& options,
                  std::shared_ptr<const DatasetCodecRegistry> registry);
    void _open_v2(const DatasetSpec& spec, const OpenOptions& options,
                  std::shared_ptr<const DatasetCodecRegistry> registry);
    void set_schema(DatasetSpec spec);
    Dataset();
    std::map<std::string, std::pair<std::size_t, std::size_t>>
    index_bounds(std::optional<Timestamp> begin, std::optional<Timestamp> end, bool include_begin,
                 bool include_end, std::optional<std::vector<std::string>> columns);
    void begin_operation();
    void finish_operation();
    void abandon_close();
    std::unique_ptr<container::MP4Container> storage_;
    mutable std::mutex state_mutex_;
    std::shared_ptr<utils::AsyncEvent> state_changed_;
    std::size_t active_operations_ = 0;
    bool closing_ = false;
    bool close_in_progress_ = false;
    std::exception_ptr close_error_;
    DatasetSpec spec_;
    std::optional<Object> userdata_;
    std::map<std::string, DataSpec> columns_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackEncoder>> writers_;
    std::unordered_map<std::string, std::unique_ptr<container::MP4TrackDecoder>> readers_;
    bool closed_ = false;
    std::atomic<bool> writer_failed_ = false;
};

} // namespace mpds
