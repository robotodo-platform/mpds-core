#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/datatypes/value.hpp"
#include "mpds/metadata.hpp"
#include "mpds/utils/io.hpp"
#include "mpds/utils/task.hpp"
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace mpds {

using Timestamp = utils::Fraction;
using Row = std::unordered_map<std::string, Value>;
enum class ReadMode { Exact, Previous };

// Video features carry owning Images; opaque data features carry Bytes.
// Runtime factories select the backend, separately for writing and reading.
// Encoder factories return a configured encoder. Dataset configures decoders
// from the persisted bitstream description after construction and each seek.
using VideoEncoderFactory =
    std::function<std::unique_ptr<av::VideoEncoder>(const FeatureInfo&, av::VideoEncoderInit)>;
using VideoDecoderFactory =
    std::function<std::unique_ptr<av::VideoDecoder>(const FeatureInfo&, av::VideoDecoderInit)>;

class Dataset {
  public:
    static std::unique_ptr<Dataset> create(const std::filesystem::path& path, Metadata schema,
                                           utils::Schedule executor = {},
                                           VideoEncoderFactory encoder_factory = {});
    static std::unique_ptr<Dataset> create(std::shared_ptr<utils::FileIO> file, Metadata schema,
                                           utils::Schedule executor = {},
                                           VideoEncoderFactory encoder_factory = {});
    static std::unique_ptr<Dataset> open(const std::filesystem::path& path,
                                         utils::Schedule executor = {},
                                         VideoDecoderFactory decoder_factory = {});
    static std::unique_ptr<Dataset> open(std::shared_ptr<utils::FileIO> file,
                                         utils::Schedule executor = {},
                                         VideoDecoderFactory decoder_factory = {});
    ~Dataset();
    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;

    const std::vector<FeatureInfo>& features() const noexcept;
    const Metadata* metadata_document() const noexcept;
    utils::Task<void> write(Timestamp timestamp, Row values);
    utils::Task<Row> read(Timestamp timestamp, ReadMode mode = ReadMode::Exact);
    utils::Task<Row> read(Timestamp timestamp, std::span<const std::string> features,
                          ReadMode mode = ReadMode::Exact);

    class AsyncIterator {
      public:
        utils::Task<std::optional<Row>> next();

      private:
        friend class Dataset;
        AsyncIterator(Dataset* owner, Timestamp begin, Timestamp end, Timestamp step,
                      std::span<const std::string> features, ReadMode mode, bool all_features);
        Dataset* owner_;
        std::vector<std::string> features_;
        ReadMode mode_;
        bool all_features_;
        Timestamp current_, end_, step_;
    };

    AsyncIterator read_range(Timestamp begin, Timestamp end, Timestamp step,
                             ReadMode mode = ReadMode::Exact);
    AsyncIterator read_range(Timestamp begin, Timestamp end, Timestamp step,
                             std::span<const std::string> features,
                             ReadMode mode = ReadMode::Exact);

    class SampleIterator {
      public:
        utils::Task<std::optional<std::pair<Timestamp, Row>>> next();

      private:
        friend class Dataset;
        SampleIterator(Dataset* owner, std::vector<Timestamp> timestamps,
                       std::span<const std::string> features);
        Dataset* owner_;
        std::vector<Timestamp> timestamps_;
        std::vector<std::string> features_;
        std::size_t next_ = 0;
    };

    SampleIterator iterate(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {});
    SampleIterator iterate(std::optional<Timestamp> begin, std::optional<Timestamp> end,
                           std::span<const std::string> features);
    utils::Task<std::vector<Row>> read_batch(std::span<const Timestamp> timestamps,
                                             ReadMode mode = ReadMode::Exact);
    utils::Task<std::vector<Row>> read_batch(std::span<const Timestamp> timestamps,
                                             std::span<const std::string> features,
                                             ReadMode mode = ReadMode::Exact);
    utils::Task<std::optional<std::string>> metadata();
    utils::Task<void> close();

  private:
    utils::Task<void> initialize(Metadata schema);
    struct Impl;
    explicit Dataset(std::unique_ptr<Impl> impl);
    utils::Task<Row> read_impl(Timestamp timestamp, std::vector<std::string> features,
                               ReadMode mode, bool nested = false, bool all_features = true);
    utils::Task<std::vector<Row>> read_batch_impl(std::vector<Timestamp> timestamps,
                                                  std::vector<std::string> features, ReadMode mode,
                                                  bool all_features);
    std::unique_ptr<Impl> impl_;
};

} // namespace mpds
