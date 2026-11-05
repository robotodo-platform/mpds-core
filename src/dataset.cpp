#include "mpds/dataset.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "readers/video.hpp"
#ifndef __EMSCRIPTEN__
#include "mpds/utils/executor.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mpds {
using utils::Fraction;

namespace {
class OperationGuard {
  public:
    explicit OperationGuard(std::atomic_flag& flag) : flag(flag) {
        if (flag.test_and_set())
            throw std::logic_error("concurrent Dataset operations are not supported");
    }

    ~OperationGuard() {
        flag.clear();
    }

  private:
    std::atomic_flag& flag;
};

ImageSpec require_image_spec(const DType& dtype, std::string_view name) {
    const auto* image = std::get_if<ImageSpec>(&dtype);
    if (!image)
        throw std::invalid_argument("Dataset supports video columns only: " + std::string(name));
    if (image->pixel_format && *image->pixel_format != PixelFormat::RGB24 &&
        *image->pixel_format != PixelFormat::GRAY8 &&
        *image->pixel_format != PixelFormat::YUV420P &&
        *image->pixel_format != PixelFormat::NV12)
        throw std::invalid_argument("unsupported image pixel format for Dataset column: " +
                                    std::string(name));
    if (image->shape) {
        const auto& shape = *image->shape;
        const auto rgb = image->pixel_format == PixelFormat::RGB24;
        if ((shape.size() != 2 && shape.size() != 3) ||
            (image->pixel_format && shape.size() != (rgb ? 3u : 2u)) ||
            !shape[0] || !shape[1] || shape[0] > UINT32_MAX || shape[1] > UINT32_MAX ||
            (shape.size() == 3 && shape[2] != 3) ||
            (image->pixel_format &&
             (*image->pixel_format == PixelFormat::YUV420P ||
              *image->pixel_format == PixelFormat::NV12) &&
             (shape[0] % 2 || shape[1] % 2)))
            throw std::invalid_argument("invalid image dimensions for Dataset column: " +
                                        std::string(name));
    }
    return *image;
}

void validate_video_spec(const DatasetSpec& spec) {
    (void)spec.serialize();
    for (const auto& [name, dtype] : spec.columns)
        (void)require_image_spec(dtype, name);
}

void validate_image(const ImageSpec& spec, const std::shared_ptr<const Image>& image,
                    std::string_view name) {
    if (!image || (spec.pixel_format && image->pixel_format() != *spec.pixel_format) ||
        (spec.shape && (image->height() != (*spec.shape)[0] ||
                        image->width() != (*spec.shape)[1] ||
                        (spec.shape->size() == 3 &&
                         image->pixel_format() != PixelFormat::RGB24))))
        throw std::invalid_argument("image does not match Dataset column specification: " +
                                    std::string(name));
}

} // namespace

Dataset::Dataset(utils::Schedule schedule) : executor_(std::move(schedule)) {
    if (!executor_) {
#ifndef __EMSCRIPTEN__
        owned_executor_ = std::make_shared<utils::SerialExecutor>();
        executor_ = owned_executor_->schedule();
#else
        throw std::invalid_argument("WASM Dataset requires a serial executor");
#endif
    }
    // Codec work and file operations share this serial dispatcher.
    const auto creating_thread = std::this_thread::get_id();
    auto inline_dispatch = std::make_shared<std::atomic<bool>>(true);
    executor_([inline_dispatch, creating_thread] {
        if (inline_dispatch->load() && std::this_thread::get_id() == creating_thread)
            throw std::invalid_argument("Dataset executor must dispatch asynchronously");
    });
    inline_dispatch->store(false);
}

Dataset::~Dataset() {
    for (auto& [name, encoder] : encoders_)
        encoder->close();
}

void Dataset::set_schema(DatasetSpec spec) {
    for (const auto& [name, dtype] : spec.columns) {
        image_specs_.emplace(name, require_image_spec(dtype, name));
    }
    spec_ = std::move(spec);
}

void Dataset::submit_frame(const std::string& name, Timestamp timestamp,
                           std::shared_ptr<const Image> image) {
    encoders_.at(name)->encode({std::move(image), timestamp, {}});
    write_outputs(name);
}

void Dataset::write_outputs(const std::string& name) {
    auto& encoder = *encoders_.at(name);
    while (auto sample = encoder.try_receive())
        storage_->write_video_sample(columns_.at(name), std::move(*sample));
}

const DatasetSpec& Dataset::spec() const noexcept {
    return spec_;
}

utils::Task<std::unique_ptr<Dataset>> Dataset::create(const std::filesystem::path& path,
                                                      CreateOptions options) {
    auto file = std::make_shared<utils::DiskFile>(path, utils::DiskFile::Mode::Create);
    return create(std::move(file), std::move(options));
}

utils::Task<std::unique_ptr<Dataset>> Dataset::create(std::shared_ptr<utils::FileIO> file,
                                                      CreateOptions options) {
    if (!file)
        throw std::invalid_argument("Dataset requires a non-null FileIO");
    validate_video_spec(options.spec);
    // Validate every option before creating an MP4 track.
    for (const auto& [name, setting] : options.columns) {
        const auto entry = std::find_if(options.spec.columns.begin(), options.spec.columns.end(),
                                        [&](const auto& column) { return column.first == name; });
        if (entry == options.spec.columns.end())
            throw std::invalid_argument("unknown MPDS column option: " + name);
        if (setting.timescale && *setting.timescale == 0)
            throw std::invalid_argument("MP4 track timescale must be positive");
    }
    auto spec = std::move(options.spec);
    auto dataset = std::unique_ptr<Dataset>(new Dataset(std::move(options.executor)));
    dataset->encoder_options_ = std::move(options.columns);
    co_await utils::schedule_on(dataset->executor_);
    dataset->storage_ =
        std::make_unique<av::MP4Container>(std::move(file), av::MP4Container::Mode::Write);
    dataset->initialize(std::move(spec));
    co_return dataset;
}

utils::Task<std::unique_ptr<Dataset>> Dataset::open(const std::filesystem::path& path,
                                                    OpenOptions options) {
    auto file = std::make_shared<utils::DiskFile>(path);
    return open(std::move(file), std::move(options));
}

utils::Task<std::unique_ptr<Dataset>> Dataset::open(std::shared_ptr<utils::FileIO> file,
                                                    OpenOptions options) {
    if (!file)
        throw std::invalid_argument("Dataset requires a non-null FileIO");

    auto dataset = std::unique_ptr<Dataset>(new Dataset(std::move(options.executor)));
    co_await utils::schedule_on(dataset->executor_);
    dataset->storage_ =
        std::make_unique<av::MP4Container>(std::move(file), av::MP4Container::Mode::Read);
    auto raw = dataset->storage_->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    const auto spec = DatasetSpec::parse(*raw);
    for (const auto& [name, setting] : options.columns)
        if (std::none_of(spec.columns.begin(), spec.columns.end(),
                         [&](const auto& column) { return column.first == name; }))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    dataset->set_schema(std::move(spec));
    for (const auto& [name, dtype] : dataset->spec_.columns) {
        const auto index = dataset->storage_->track_for_title(name);
        if (!index)
            throw std::invalid_argument("MPDS column track missing: " + name);
        if (dataset->storage_->track_kind(*index) != av::MP4Container::TrackKind::Video)
            throw std::invalid_argument("MPDS column is not backed by a video track: " + name);
        dataset->columns_.emplace(name, *index);
        const auto found = options.columns.find(name);
        const ColumnOpenOptions defaults;
        const auto& setting = found == options.columns.end() ? defaults : found->second;
        dataset->readers_.emplace(name, std::make_unique<detail::VideoReader>(
                                            *dataset->storage_, *index, setting.decoder,
                                            setting.decoder_options,
                                            dataset->image_specs_.at(name).pixel_format,
                                            dataset->executor_));
    }
    co_return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    co_await utils::schedule_on(executor_);
    OperationGuard guard(active_);
    if (closed_ || writer_failed_ || storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        if (!columns_.contains(name))
            throw std::out_of_range("unknown column: " + name);
        if (auto last = last_written_.find(name);
            last != last_written_.end() && timestamp <= last->second)
            throw std::invalid_argument("MPDS column timestamps must be strictly increasing");
        storage_->validate_timestamp(columns_.at(name), timestamp);
        auto encoder = encoders_.find(name);
        if (encoder == encoders_.end())
            throw std::logic_error("missing column encoder: " + name);
        validate_image(image_specs_.at(name), value, name);
    }
    try {
        // All encoders use the same first-frame configuration path. Schema fields
        // constrain images but never introduce implicit defaults into metadata.
        for (const auto& [name, value] : values) {
            auto& encoder = *encoders_.at(name);
            if (encoder.state() == av::CodecState::Unconfigured) {
                const auto found = encoder_options_.find(name);
                const ColumnCreateOptions defaults;
                const auto& options = found == encoder_options_.end() ? defaults : found->second;
                encoder.configure(av::VideoEncoderConfig{
                    "", value->width(), value->height(), options.bitrate, options.framerate,
                    value->pixel_format()});
            }
        }
        for (auto& [name, value] : values) {
            submit_frame(name, timestamp, std::move(value));
            last_written_[name] = timestamp;
        }
    } catch (...) {
        writer_failed_ = true;
        throw;
    }
}

utils::Task<Row> Dataset::read(Timestamp timestamp,
                               std::optional<std::span<const std::string>> columns, ReadMode mode) {
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    return read_scheduled(timestamp, std::move(selected), mode);
}

utils::Task<Row> Dataset::read_scheduled(Timestamp timestamp,
                                         std::optional<std::vector<std::string>> columns,
                                         ReadMode mode) {
    co_await utils::schedule_on(executor_);
    OperationGuard guard(active_);
    co_return co_await read_impl(timestamp, std::move(columns), mode);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns, ReadMode mode) {
    if (closed_ || storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    if (columns)
        for (const auto& name : *columns)
            if (!columns_.contains(name))
                throw std::out_of_range("unknown column: " + name);
    const auto search = mode == ReadMode::Exact ? av::MP4Container::SearchMode::Exact
                                                : av::MP4Container::SearchMode::Before;
    Row result;
    for (const auto& [name, dtype] : spec_.columns) {
        if (columns && std::find(columns->begin(), columns->end(), name) == columns->end())
            continue;
        if (auto image = co_await readers_.at(name)->read(timestamp, search)) {
            validate_image(image_specs_.at(name), image, name);
            result.emplace(name, std::move(image));
        }
    }
    co_return result;
}

Dataset::AsyncIterator::AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks,
                                      std::optional<Timestamp> end)
    : owner_(owner), tracks_(std::move(tracks)), end_(end) {}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    co_await utils::schedule_on(owner_->executor_);
    OperationGuard guard(owner_->active_);
    if (owner_->closed_ || owner_->storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");

    std::optional<std::size_t> selected;
    std::optional<Timestamp> earliest;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        auto& cursor = tracks_[i];
        if (cursor.next == cursor.count)
            continue;
        const auto timestamp = owner_->storage_->presentation_time_at(cursor.track, cursor.next);
        if (end_ && timestamp >= *end_) {
            cursor.next = cursor.count;
            continue;
        }
        if (!earliest || timestamp < *earliest) {
            earliest = timestamp;
            selected = i;
        }
    }
    if (!selected)
        co_return std::nullopt;

    auto& cursor = tracks_[*selected];
    const auto column = cursor.column;
    std::vector<std::string> selected_columns;
    selected_columns.push_back(column);
    auto row =
        co_await owner_->read_impl(*earliest, std::move(selected_columns), ReadMode::Exact);
    auto value = row.find(column);
    if (value == row.end())
        throw std::runtime_error("MPDS sample is missing at its indexed presentation time");

    ++cursor.next;
    co_return DatasetSample{*earliest, column, std::move(value->second)};
}

Dataset::AsyncIterator Dataset::read_range(std::optional<Timestamp> begin,
                                           std::optional<Timestamp> end,
                                           std::optional<std::span<const std::string>> columns) {
    if (closed_ || storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<AsyncIterator::TrackCursor> tracks;
    auto append_track = [&](const std::string& name) {
        auto it = columns_.find(name);
        if (it == columns_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto track = it->second;
        const auto count = storage_->count(track);
        const auto first = begin ? storage_->lower_bound_presentation_index(track, *begin)
                                 : 0;
        if (first < count)
            tracks.push_back({track, name, first, count});
    };
    if (columns)
        for (const auto& name : *columns)
            append_track(name);
    else
        for (const auto& [name, dtype] : spec_.columns)
            append_track(name);
    return AsyncIterator(this, std::move(tracks), end);
}

utils::Task<std::vector<Row>>
Dataset::read_batch(std::span<const Timestamp> timestamps,
                    std::optional<std::span<const std::string>> columns, ReadMode mode) {
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    return read_batch_impl({timestamps.begin(), timestamps.end()}, std::move(selected), mode);
}

utils::Task<std::vector<Row>>
Dataset::read_batch_impl(std::vector<Timestamp> timestamps,
                         std::optional<std::vector<std::string>> columns, ReadMode mode) {
    co_await utils::schedule_on(executor_);
    OperationGuard guard(active_);
    if (closed_ || storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<std::size_t> order(timestamps.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return timestamps[a] < timestamps[b]; });
    std::vector<Row> result(timestamps.size());
    std::optional<Timestamp> previous;
    Row cached;
    for (auto i : order) {
        if (!previous || timestamps[i] != *previous) {
            cached = co_await read_impl(timestamps[i], columns, mode);
            previous = timestamps[i];
        }
        result[i] = cached;
    }
    co_return result;
}

void Dataset::initialize(DatasetSpec spec) {
    OperationGuard guard(active_);
    if (closed_ || writer_failed_ || storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (!storage_->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    auto resolved = DatasetSpec::parse(spec.serialize());
    try {
        set_schema(std::move(resolved));
        for (const auto& [name, dtype] : spec_.columns) {
            const auto found = encoder_options_.find(name);
            const ColumnCreateOptions defaults;
            const auto& setting = found == encoder_options_.end() ? defaults : found->second;
            encoders_.emplace(name, av::make_video_encoder(
                                          setting.encoder, setting.encoder_options, executor_));
            columns_.emplace(name, storage_->add_video_track(setting.timescale, 0, name));
        }
        storage_->set_metadata("mpds_metadata", spec_.serialize());
    } catch (...) {
        if (!storage_->tracks().empty())
            writer_failed_ = true;
        encoders_.clear();
        throw;
    }
}

utils::Task<void> Dataset::close() {
    co_await utils::schedule_on(executor_);
    OperationGuard guard(active_);
    if (writer_failed_)
        throw std::logic_error("dataset writer failed; cannot finalize");
    if (closed_)
        co_return;
    try {
        if (storage_->mode() == av::MP4Container::Mode::Write) {
            for (auto& [name, encoder] : encoders_) {
                co_await encoder->flush();
                write_outputs(name);
            }
            for (const auto& [name, dtype] : spec_.columns)
                if (!storage_->track_configured(columns_.at(name)))
                    throw std::runtime_error("encoder did not produce a decoder configuration");
            storage_->finalize();
        }
        for (auto& [name, encoder] : encoders_)
            encoder->close();
        for (auto& [name, reader] : readers_)
            reader->close();
    } catch (...) {
        if (storage_->mode() == av::MP4Container::Mode::Write)
            writer_failed_ = true;
        throw;
    }
    closed_ = true;
}

} // namespace mpds
