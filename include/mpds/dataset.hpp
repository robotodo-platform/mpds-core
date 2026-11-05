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
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mpds::av {
class MP4Container;
class VideoEncoder;
} // namespace mpds::av

namespace mpds::detail {
class VideoReader;
} // namespace mpds::detail

namespace mpds::utils {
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
    std::optional<std::uint64_t> bitrate;
    std::optional<double> framerate;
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
    void initialize(DatasetSpec spec);
    void set_schema(DatasetSpec spec);
    explicit Dataset(utils::Schedule schedule);
    void submit_frame(const std::string& name, Timestamp timestamp,
                      std::shared_ptr<const Image> image);
    void write_outputs(const std::string& name);
    utils::Task<Row> read_scheduled(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns, ReadMode mode);
    utils::Task<Row> read_impl(Timestamp timestamp, std::optional<std::vector<std::string>> columns,
                               ReadMode mode);
    utils::Task<std::vector<Row>> read_batch_impl(std::vector<Timestamp> timestamps,
                                                  std::optional<std::vector<std::string>> columns,
                                                  ReadMode mode);
#ifndef __EMSCRIPTEN__
    std::shared_ptr<utils::SerialExecutor> owned_executor_;
#endif
    utils::Schedule executor_;
    std::unique_ptr<av::MP4Container> storage_;
    std::map<std::string, ColumnCreateOptions> encoder_options_;
    std::atomic_flag active_ = ATOMIC_FLAG_INIT;
    DatasetSpec spec_;
    std::unordered_map<std::string, ImageSpec> image_specs_;
    std::unordered_map<std::string, std::size_t> columns_;
    std::unordered_map<std::string, std::unique_ptr<av::VideoEncoder>> encoders_;
    std::unordered_map<std::string, std::unique_ptr<detail::VideoReader>> readers_;
    std::unordered_map<std::string, Timestamp> last_written_;
    bool closed_ = false;
    bool writer_failed_ = false;
};

} // namespace mpds
