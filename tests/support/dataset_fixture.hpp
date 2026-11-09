#pragma once

#include "codec_collector.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mpds::test {

// Test convenience for adapting encoded MP4 fixtures to the video-only Dataset API.
class DatasetFixture {
  public:
    using CodecFactory = std::function<std::shared_ptr<CodecCollector>(std::string_view)>;

    DatasetFixture(std::shared_ptr<utils::FileIO> file, av::MP4Container::Mode mode,
                   utils::Schedule schedule, CodecFactory factory = {})
        : file_(std::move(file)), schedule_(std::move(schedule)), factory_(std::move(factory)),
          writing_(mode == av::MP4Container::Mode::Write) {}

    DatasetFixture(std::shared_ptr<av::MP4Container> source, utils::Schedule schedule,
                   CodecFactory factory = {})
        : source_(std::move(source)), schedule_(std::move(schedule)), factory_(std::move(factory)) {
        if (source_->mode() != av::MP4Container::Mode::Read)
            throw std::invalid_argument("reader fixture requires a read-only container");
        if (auto raw = source_->metadata("mpds_metadata"))
            schema_ = DatasetSpec::parse(*raw);
    }

    utils::Task<void> set_spec(DatasetSpec spec, CreateOptions options = {}) {
        if (dataset_ || schema_)
            throw std::logic_error("fixture schema already configured");
        schema_ = std::move(spec);
        options_ = std::move(options);
        co_return;
    }

    utils::Task<void> add_track(std::string name, av::TrackInfo info,
                                std::shared_ptr<CodecCollector> codec) {
        if (dataset_ || !writing_)
            throw std::logic_error("fixture already opened or is not writable");
        if (!codec || !info.timescale)
            throw std::invalid_argument("video track requires a codec and positive timescale");
        auto spec = schema_.value_or(DatasetSpec{});
        if (std::any_of(spec.columns.begin(), spec.columns.end(),
                        [&](const auto& column) { return column.first == name; }))
            throw std::invalid_argument("duplicate fixture column: " + name);
        const auto& config = codec->config();
        if (!config.width || !config.height)
            throw std::invalid_argument("fixture encoder requires known frame dimensions");
        const auto mode = codec->input_pixel_format();
        auto shape = std::vector<std::size_t>{config.height, config.width};
        if (mode == PixelFormat::RGB)
            shape.push_back(3);
        spec.columns.emplace_back(name, ImageSpec{.shape = std::move(shape), .pixel_format = mode});
        schema_ = std::move(spec);
        auto& column = options_.columns[name];
        column.timescale = info.timescale;
        column.encoder = codec->dataset_selector();
        column.encoder_options = codec_options(*codec, true);
        encoders_.emplace(std::move(name), std::move(codec));
        co_return;
    }

    utils::Task<void> attach_codec(std::string name, av::TrackIndex index,
                                   std::shared_ptr<CodecCollector> codec) {
        if (dataset_ || writing_)
            throw std::logic_error("fixture already opened or is not readable");
        const auto tracks = source_->tracks();
        if (!codec || index >= tracks.size() ||
            source_->track_kind(index) != av::MP4Container::TrackKind::Video)
            throw std::invalid_argument("invalid source video track or decoder");
        const auto& track = tracks[index];
        auto spec = schema_.value_or(DatasetSpec{});
        if (std::none_of(spec.columns.begin(), spec.columns.end(),
                         [&](const auto& column) { return column.first == name; })) {
            if (source_->metadata("mpds_metadata"))
                throw std::invalid_argument("source track is not declared in the MPDS spec: " +
                                            name);
            if (!source_->count_samples(index))
                throw std::invalid_argument("source video track has no samples");
            const auto description = source_->read(index, 0).config;
            if (!description || !std::holds_alternative<codecs::VideoConfig>(*description))
                throw std::invalid_argument("source video track has no decoder configuration");
            const auto& video = std::get<codecs::VideoConfig>(*description);
            if (!video.width || !video.height)
                throw std::invalid_argument("source video track has no dimensions");
            spec.columns.emplace_back(
                name, ImageSpec{.shape = std::vector<std::size_t>{video.height, video.width, 3},
                                .pixel_format = PixelFormat::RGB});
        } else {
            const auto expected =
                std::find_if(spec.columns.begin(), spec.columns.end(),
                             [&](const auto& column) { return column.first == name; });
            if (expected == spec.columns.end() ||
                !std::holds_alternative<ImageSpec>(expected->second))
                throw std::invalid_argument("attached codec requires an image column: " + name);
        }
        schema_ = std::move(spec);
        source_titles_.insert_or_assign(index, name);
        decoder_options_.insert_or_assign(
            name, ColumnOpenOptions{codec->dataset_selector(), codec_options(*codec, false)});
        decoders_.insert_or_assign(std::move(name), std::move(codec));
        co_return;
    }

    utils::Task<void> write(Timestamp timestamp, Row values) {
        co_await open_writer();
        co_await dataset_->write(timestamp, std::move(values));
    }

    // Raw I420/NV12 bytes are accepted only by this test helper, never by Dataset.

    utils::Task<Row> read(Timestamp timestamp,
                          std::optional<std::span<const std::string>> columns = std::nullopt,
                          ReadMode mode = ReadMode::Exact) {
        co_await open_reader();
        co_return co_await dataset_->read(timestamp, columns, mode);
    }

    utils::Task<std::vector<Row>>
    read_batch(std::span<const Timestamp> timestamps,
               std::optional<std::span<const std::string>> columns = std::nullopt,
               ReadMode mode = ReadMode::Exact) {
        co_await open_reader();
        co_return co_await dataset_->read_batch(timestamps, columns, mode);
    }

    utils::Task<void> prepare() {
        if (writing_)
            co_await open_writer();
        else
            co_await open_reader();
    }

    utils::Task<Dataset::AsyncIterator>
    read_range(std::optional<Timestamp> begin = {}, std::optional<Timestamp> end = {},
               std::optional<std::span<const std::string>> columns = std::nullopt) {
        co_await open_reader();
        co_return dataset_->read_range(begin, end, columns);
    }

    utils::Task<void> close() {
        if (!dataset_) {
            if (writing_)
                co_await open_writer();
            else
                co_await open_reader();
        }
        co_await dataset_->close();
    }

  private:
    static std::any codec_options(const CodecCollector& codec, bool encoding) {
#ifndef __EMSCRIPTEN__
        if (codec.dataset_selector().starts_with("gstreamer:") ||
            !codec.dataset_properties().empty()) {
            if (encoding)
                return av::GStreamerEncoderOptions{.properties = codec.dataset_properties()};
            return av::GStreamerDecoderOptions{.properties = codec.dataset_properties()};
        }
#else
        (void)codec;
        (void)encoding;
#endif
        return {};
    }

    utils::Task<void> open_writer() {
        if (dataset_)
            co_return;
        if (!writing_ || !schema_)
            throw std::logic_error("fixture requires a V2 DatasetSpec");
        auto options = options_;
        options.spec = *schema_;
        options.executor = schedule_;
        for (const auto& [name, dtype] : schema_->columns) {
            auto found = encoders_.find(name);
            auto codec = found == encoders_.end() && factory_ ? factory_(name)
                         : found == encoders_.end()           ? nullptr
                                                              : found->second;
            if (!codec)
                continue;
            auto& column = options.columns[name];
            if (column.encoder.empty())
                column.encoder = codec->dataset_selector();
            if (!column.encoder_options.has_value())
                column.encoder_options = codec_options(*codec, true);
            encoders_.insert_or_assign(name, std::move(codec));
        }
        dataset_ = co_await Dataset::create(file_, std::move(options));
    }

    utils::Task<void> open_reader() {
        if (dataset_)
            co_return;
        if (writing_)
            throw std::logic_error("fixture is writable");
        if (source_) {
            if (!schema_)
                throw std::logic_error("plain MP4 fixture requires an attached codec");
            auto copy = std::make_shared<utils::MemoryFile>();
            {
                av::MP4Container output(copy, av::MP4Container::Mode::Write);
                const auto tracks = source_->tracks();
                for (av::TrackIndex track = 0; track < tracks.size(); ++track) {
                    if (tracks[track].kind != av::TrackKind::Video ||
                        !source_->count_samples(track))
                        continue;
                    auto info = tracks[track];
                    if (auto title = source_titles_.find(track); title != source_titles_.end())
                        info.title = title->second;
                    const auto target = output.add_track(info);
                    for (std::size_t i = 0; i < source_->count_samples(track); ++i)
                        output.write(target, source_->read(track, i));
                }
                output.set_metadata("mpds_metadata", schema_->serialize());
                output.finalize();
            }
            file_ = std::move(copy);
        }
        if (!schema_)
            throw std::logic_error("fixture requires a V2 DatasetSpec");
        OpenOptions options{.columns = decoder_options_, .executor = schedule_};
        for (const auto& [name, dtype] : schema_->columns) {
            auto found = decoders_.find(name);
            auto codec = found == decoders_.end() && factory_ ? factory_(name)
                         : found == decoders_.end()           ? nullptr
                                                              : found->second;
            if (!codec)
                continue;
            options.columns.try_emplace(name, codec->dataset_selector(),
                                        codec_options(*codec, false));
            decoders_.insert_or_assign(name, std::move(codec));
        }
        dataset_ = co_await Dataset::open(file_, std::move(options));
    }

    std::shared_ptr<utils::FileIO> file_;
    std::shared_ptr<av::MP4Container> source_;
    utils::Schedule schedule_;
    CodecFactory factory_;
    bool writing_ = false;
    std::optional<DatasetSpec> schema_;
    CreateOptions options_;
    std::unordered_map<av::TrackIndex, std::string> source_titles_;
    std::unordered_map<std::string, std::shared_ptr<CodecCollector>> encoders_, decoders_;
    std::map<std::string, ColumnOpenOptions> decoder_options_;
    std::unique_ptr<Dataset> dataset_;
};

} // namespace mpds::test
