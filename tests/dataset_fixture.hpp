#pragma once

#include "codec_collector.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"

namespace mpds::test {
// Reference-test convenience only: all Dataset operations use public factories.
// Plain MP4 reference fixtures are explicitly remuxed into an MPDS file before
// Dataset reads; no privileged production constructor or track hook is needed.
class DatasetFixture {
  public:
    using CodecFactory = std::function<std::shared_ptr<CodecCollector>(const FeatureInfo&)>;

    DatasetFixture(std::shared_ptr<utils::FileIO> file, av::MP4Container::Mode mode,
                   utils::Schedule schedule, CodecFactory factory = {})
        : file_(std::move(file)), schedule_(std::move(schedule)), factory_(std::move(factory)),
          writing_(mode == av::MP4Container::Mode::Write) {}

    DatasetFixture(std::shared_ptr<av::MP4Container> source, utils::Schedule schedule,
                   CodecFactory factory = {})
        : source_(std::move(source)), schedule_(std::move(schedule)), factory_(std::move(factory)) {
        if (source_->mode() != av::MP4Container::Mode::Read)
            throw std::invalid_argument("writer fixture requires FileIO");
        if (auto document = source_->metadata("mpds_metadata"))
            schema_ = Metadata::parse(*document);
    }

    utils::Task<void> set_metadata(std::string json) {
        if (dataset_)
            throw std::logic_error("fixture already opened");
        schema_ = Metadata::parse(json);
        open_writer();
        co_return;
    }

    utils::Task<void> add_track(std::string name, av::TrackInfo info,
                                std::shared_ptr<CodecCollector> codec) {
        if (dataset_ || !writing_)
            throw std::logic_error("fixture already opened");
        encoders_[name] = std::move(codec);
        auto& feature = declaration_["features"][name];
        feature["type"] = "video/h264";
        feature["time_base"] = "1/" + std::to_string(info.timescale);
        feature["index"] = info.id ? info.id - 1 : encoders_.size() - 1;
        schema_ = Metadata(declaration_);
        co_return;
    }

    utils::Task<void> attach_codec(std::string name, av::TrackIndex index,
                                   std::shared_ptr<CodecCollector> codec) {
        if (dataset_ || writing_)
            throw std::logic_error("fixture already opened");
        decoders_[name] = std::move(codec);
        if (!schema_) {
            auto& feature = declaration_["features"][name];
            feature["type"] = "video/h264";
            feature["time_base"] = "1/" + std::to_string(source_->tracks().at(index).timescale);
            feature["index"] = source_->tracks().at(index).id - 1;
        }
        co_return;
    }

    utils::Task<void> write(Timestamp timestamp, Row values) {
        open_writer();
        for (auto& [name, value] : values) {
            if (auto found = encoders_.find(name); found != encoders_.end()) {
                if (auto bytes = std::get_if<Bytes>(&value)) {
                    value = found->second->image_from_bytes(std::move(*bytes));
                }
            }
        }
        co_await dataset_->write(timestamp, std::move(values));
    }

    utils::Task<Row> read(Timestamp timestamp, ReadMode mode = ReadMode::Exact) {
        open_reader();
        auto row = co_await dataset_->read(timestamp, mode);
        pack(row);
        co_return row;
    }

    utils::Task<Row> read(Timestamp timestamp, std::span<const std::string> names,
                          ReadMode mode = ReadMode::Exact) {
        open_reader();
        auto row = co_await dataset_->read(timestamp, names, mode);
        pack(row);
        co_return row;
    }

    utils::Task<std::vector<Row>> read_batch(std::span<const Timestamp> timestamps,
                                             ReadMode mode = ReadMode::Exact) {
        open_reader();
        auto rows = co_await dataset_->read_batch(timestamps, mode);
        for (auto& row : rows)
            pack(row);
        co_return rows;
    }

    void prepare() {
        if (writing_)
            open_writer();
        else
            open_reader();
    }

    auto iterate() {
        open_reader();
        return dataset_->iterate();
    }

    auto iterate(std::optional<Timestamp> begin, std::optional<Timestamp> end,
                 std::span<const std::string> names) {
        open_reader();
        return dataset_->iterate(begin, end, names);
    }

    utils::Task<void> close() {
        if (!dataset_) {
            if (writing_)
                open_writer();
            else
                open_reader();
        }
        co_await dataset_->close();
    }

  private:
    void open_writer() {
        if (dataset_)
            return;
        if (!writing_ || !schema_)
            throw std::logic_error("fixture requires a schema");
        dataset_ = Dataset::create(file_, *schema_, schedule_,
                                   [this](const FeatureInfo& feature, av::VideoEncoderInit init) {
                                       auto& codec = encoders_[feature.name];
                                       if (!codec && factory_)
                                           codec = factory_(feature);
                                       if (!codec)
                                           throw std::invalid_argument("fixture encoder missing");
                                       return codec->encoder(std::move(init));
                                   });
    }

    void open_reader() {
        if (dataset_)
            return;
        if (writing_)
            throw std::logic_error("fixture is writable");
        if (source_) {
            if (!schema_)
                schema_ = Metadata(declaration_);
            auto copy = std::make_shared<utils::MemoryFile>();
            {
                av::MP4Container output(copy, av::MP4Container::Mode::Write);
                for (av::TrackIndex track = 0; track < source_->tracks().size(); ++track) {
                    output.add_track(source_->tracks()[track]);
                    for (std::size_t i = 0; i < source_->count(track); ++i)
                        output.write_sample(track, source_->read_sample(track, i));
                }
                output.set_metadata("mpds_metadata", schema_->serialize());
                output.finalize();
            }
            file_ = std::move(copy);
        }
        dataset_ = Dataset::open(file_, schedule_,
                                 [this](const FeatureInfo& feature, av::VideoDecoderInit init) {
                                     auto codec = decoders_[feature.name];
                                     if (!codec && factory_)
                                         codec = factory_(feature);
                                     if (!codec)
                                         throw std::invalid_argument("fixture decoder missing");
                                     return codec->decoder(std::move(init));
                                 });
    }

    static void pack(Row& row) {
        for (auto& [name, value] : row)
            if (auto image = std::get_if<Image>(&value))
                value = av::pack_i420(*image);
    }

    std::shared_ptr<utils::FileIO> file_;
    std::shared_ptr<av::MP4Container> source_;
    utils::Schedule schedule_;
    CodecFactory factory_;
    bool writing_ = false;
    std::optional<Metadata> schema_;
    jsoncons::ojson declaration_ = jsoncons::ojson::parse(R"({"features":{}})");
    std::unordered_map<std::string, std::shared_ptr<CodecCollector>> encoders_, decoders_;
    std::unique_ptr<Dataset> dataset_;
};
} // namespace mpds::test
