#include "mpds/dataset.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#ifndef __EMSCRIPTEN__
#include "mpds/utils/executor.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <map>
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

class Dataset::Impl {
  public:
    struct Reader {
        std::size_t next = 0;
        bool initialized = false;
        std::optional<Timestamp> last_pts;
        std::shared_ptr<const Image> last_value;
        std::map<Timestamp, std::shared_ptr<const Image>> future;
        std::unique_ptr<utils::Task<void>> flush;
        std::shared_ptr<std::atomic<bool>> interrupted = std::make_shared<std::atomic<bool>>(false);
    };
#ifndef __EMSCRIPTEN__
    std::shared_ptr<utils::SerialExecutor> owned_executor;
#endif
    utils::Schedule executor;
    std::shared_ptr<av::MP4Container> storage;
    av::MP4Container::Mode mode;
    std::map<std::string, ColumnCreateOptions> encoder_options;
    std::map<std::string, ColumnOpenOptions> decoder_options;
    std::atomic_flag active = ATOMIC_FLAG_INIT;
    std::optional<DatasetSpec> schema;
    std::unordered_map<std::string, ImageSpec> image_specs;
    std::unordered_map<std::string, std::uint32_t> timescales;
    Row pending_zero;
    std::vector<std::string> ordered_names;
    std::unordered_map<std::string, av::TrackIndex> columns;
    std::unordered_map<std::string, std::unique_ptr<av::VideoEncoder>> encoders;
    std::unordered_map<std::string, std::unique_ptr<av::VideoDecoder>> decoders;
    std::unordered_map<std::string, Reader> readers;
    std::unordered_map<std::string, Timestamp> last_written;
    bool closed = false, writer_failed = false;

    Impl(av::MP4Container::Mode mode, utils::Schedule schedule)
        : executor(std::move(schedule)), mode(mode) {
        if (!executor) {
#ifndef __EMSCRIPTEN__
            owned_executor = std::make_shared<utils::SerialExecutor>();
            executor = owned_executor->schedule();
#else
            throw std::invalid_argument("WASM Dataset requires a serial executor");
#endif
        }
        // Codec work and file operations share this serial dispatcher.
        const auto creating_thread = std::this_thread::get_id();
        auto inline_dispatch = std::make_shared<std::atomic<bool>>(true);
        executor([inline_dispatch, creating_thread] {
            if (inline_dispatch->load() && std::this_thread::get_id() == creating_thread)
                throw std::invalid_argument("Dataset executor must dispatch asynchronously");
        });
        inline_dispatch->store(false);
    }

    ~Impl() {
        for (auto& [name, encoder] : encoders)
            encoder->close();
        for (auto& [name, decoder] : decoders)
            decoder->close();
    }

    std::unique_ptr<av::VideoDecoder> make_decoder(const std::string& name) {
        const auto found = decoder_options.find(name);
        const ColumnOpenOptions defaults;
        const auto& options = found == decoder_options.end() ? defaults : found->second;
        auto decoder = av::make_video_decoder(options.decoder, options.decoder_options, executor);
        if (const auto format = image_specs.at(name).pixel_format)
            decoder->set_output_pixel_format(*format);
        if (decoder->state() == av::CodecState::Closed)
            throw std::invalid_argument("video decoder is closed: " + name);
        return decoder;
    }

    void install(DatasetSpec spec, bool creating) {
        for (const auto& [name, dtype] : spec.columns) {
            auto image = require_image_spec(dtype, name);
            ordered_names.push_back(name);
            image_specs.emplace(name, image);
            if (creating) {
                const auto found = encoder_options.find(name);
                const ColumnCreateOptions defaults;
                const auto& options = found == encoder_options.end() ? defaults : found->second;
                auto encoder =
                    av::make_video_encoder(options.encoder, options.encoder_options, executor);
                encoders.emplace(name, std::move(encoder));
            } else {
                auto index = storage->track_for_title(name);
                if (!index)
                    throw std::invalid_argument("MPDS column track missing: " + name);
                if (storage->track_kind(*index) != av::MP4Container::TrackKind::Video)
                    throw std::invalid_argument("MPDS column is not backed by a video track: " +
                                                name);
                columns.emplace(name, *index);
                decoders.emplace(name, make_decoder(name));
            }
        }
        schema = std::move(spec);
    }

    // A zero timestamp does not determine a useful clock; retain at most one
    // initial value until the first nonzero time or finalization.
    void ensure_track(const std::string& name, Timestamp timestamp, bool final = false) {
        if (columns.contains(name))
            return;
        auto override = timescales.find(name);
        if (override == timescales.end() && timestamp == Timestamp{} && !final)
            return;
        const auto denominator = timestamp == Timestamp{} ? 1 : timestamp.denominator();
        if (override == timescales.end() && (denominator <= 0 || denominator > UINT32_MAX))
            throw std::invalid_argument("MP4 cannot represent inferred track timescale");
        const auto scale = override == timescales.end() ? static_cast<std::uint32_t>(denominator)
                                                        : override->second;
        (void)timestamp.ticks_exact(scale);
        const auto index = storage->add_video_track(scale, 0, name);
        columns.emplace(name, index);
    }

    void submit_frame(const std::string& name, Timestamp timestamp,
                      std::shared_ptr<const Image> image) {
        encoders.at(name)->encode({std::move(image), timestamp, {}});
        write_outputs(name);
    }

    void write_outputs(const std::string& name) {
        auto& encoder = *encoders.at(name);
        while (auto sample = encoder.try_receive())
            storage->write_video_sample(columns.at(name), std::move(*sample));
    }
};

Dataset::Dataset(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Dataset::~Dataset() = default;

const DatasetSpec& Dataset::spec() const noexcept {
    return *impl_->schema;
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
    auto dataset = std::unique_ptr<Dataset>(new Dataset(
        std::make_unique<Impl>(av::MP4Container::Mode::Write, std::move(options.executor))));
    dataset->impl_->encoder_options = std::move(options.columns);
    for (const auto& [name, setting] : dataset->impl_->encoder_options)
        if (setting.timescale)
            dataset->impl_->timescales.emplace(name, *setting.timescale);
    co_await utils::schedule_on(dataset->impl_->executor);
    dataset->impl_->storage =
        std::make_shared<av::MP4Container>(std::move(file), av::MP4Container::Mode::Write);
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

    auto dataset = std::unique_ptr<Dataset>(new Dataset(
        std::make_unique<Impl>(av::MP4Container::Mode::Read, std::move(options.executor))));
    dataset->impl_->decoder_options = std::move(options.columns);

    co_await utils::schedule_on(dataset->impl_->executor);
    dataset->impl_->storage =
        std::make_shared<av::MP4Container>(std::move(file), av::MP4Container::Mode::Read);
    auto raw = dataset->impl_->storage->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    const auto spec = DatasetSpec::parse(*raw);
    for (const auto& [name, setting] : dataset->impl_->decoder_options)
        if (std::none_of(spec.columns.begin(), spec.columns.end(),
                         [&](const auto& column) { return column.first == name; }))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    dataset->impl_->install(std::move(spec), false);
    co_return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    auto& s = *impl_;
    co_await utils::schedule_on(s.executor);
    OperationGuard guard(s.active);
    if (s.closed || s.writer_failed || s.mode != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        if (!s.columns.contains(name) && std::find(s.ordered_names.begin(), s.ordered_names.end(),
                                                   name) == s.ordered_names.end())
            throw std::out_of_range("unknown column: " + name);
        if (auto last = s.last_written.find(name);
            last != s.last_written.end() && timestamp <= last->second)
            throw std::invalid_argument("MPDS column timestamps must be strictly increasing");
        if (auto track = s.columns.find(name); track != s.columns.end())
            s.storage->validate_timestamp(track->second, timestamp);
        else {
            auto override = s.timescales.find(name);
            if (override != s.timescales.end())
                (void)timestamp.ticks_exact(override->second);
            else if (timestamp != Timestamp{} && timestamp.denominator() > UINT32_MAX)
                throw std::invalid_argument("MP4 cannot represent inferred track timescale");
        }
        auto encoder = s.encoders.find(name);
        if (encoder == s.encoders.end())
            throw std::logic_error("missing column encoder: " + name);
        validate_image(s.image_specs.at(name), value, name);
    }
    try {
        // All encoders use the same first-frame configuration path. Schema fields
        // constrain images but never introduce implicit defaults into metadata.
        for (const auto& [name, value] : values) {
            auto& encoder = *s.encoders.at(name);
            if (encoder.state() == av::CodecState::Unconfigured) {
                const auto found = s.encoder_options.find(name);
                const ColumnCreateOptions defaults;
                const auto& options = found == s.encoder_options.end() ? defaults : found->second;
                encoder.configure(av::VideoEncoderConfig{
                    "", value->width(), value->height(), options.bitrate, options.framerate,
                    value->pixel_format()});
            }
        }
        for (auto& [name, value] : values) {
            s.ensure_track(name, timestamp);
            if (!s.columns.contains(name)) {
                s.pending_zero.emplace(name, std::move(value));
                s.last_written[name] = timestamp;
                continue;
            }
            if (auto pending = s.pending_zero.find(name); pending != s.pending_zero.end()) {
                s.submit_frame(name, Timestamp{}, std::move(pending->second));
                s.pending_zero.erase(pending);
            }
            s.submit_frame(name, timestamp, std::move(value));
            s.last_written[name] = timestamp;
        }
    } catch (...) {
        s.writer_failed = true;
        throw;
    }
}

utils::Task<Row> Dataset::read(Timestamp timestamp,
                               std::optional<std::span<const std::string>> columns, ReadMode mode) {
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    return read_impl(timestamp, std::move(selected), mode);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns, ReadMode mode,
                                    bool nested) {
    auto& s = *impl_;
    if (!nested)
        co_await utils::schedule_on(s.executor);
    std::optional<OperationGuard> guard;
    if (!nested)
        guard.emplace(s.active);
    if (s.closed || s.mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    if (columns)
        for (const auto& name : *columns)
            if (!s.columns.contains(name))
                throw std::out_of_range("unknown column: " + name);
    Row result;
    for (const auto& name : s.ordered_names) {
        if (columns && std::find(columns->begin(), columns->end(), name) == columns->end())
            continue;
        const auto index = s.columns.at(name);
        const auto target = s.storage->find_sample_index(
            index, timestamp,
            mode == ReadMode::Exact ? av::MP4Container::SearchMode::Exact
                                    : av::MP4Container::SearchMode::Before);
        if (!target)
            continue;
        if (!s.decoders.contains(name))
            throw std::logic_error("missing decoder: " + name);
        if (s.decoders.at(name)->state() == av::CodecState::Closed) {
            s.readers[name].flush.reset();
            s.readers[name] = {};
            s.decoders.at(name)->close();
            s.decoders.at(name) = s.make_decoder(name);
        }
        auto& decoder = *s.decoders.at(name);
        auto& reader = s.readers[name];
        const auto target_pts = s.storage->presentation_time(index, *target);

        class ReadProgress {
          public:
            std::shared_ptr<std::atomic<bool>> interrupted;
            bool complete = false;

            ~ReadProgress() {
                if (!complete)
                    interrupted->store(true);
            }
        } progress{reader.interrupted};

        try {
            auto sync = s.storage->find_sync_sample_index(index, *target);
            if (!sync)
                throw std::runtime_error("no preceding sync sample");
            while (*sync > 0 && s.storage->presentation_time(index, *sync) > target_pts) {
                auto earlier = s.storage->find_sync_sample_index(index, *sync - 1);
                if (!earlier)
                    break;
                sync = earlier;
            }
            const bool backwards = reader.last_pts && target_pts < *reader.last_pts;
            const bool jump =
                reader.initialized && *sync > reader.next && !reader.future.contains(target_pts);
            if (!reader.initialized || reader.interrupted->load() || backwards || jump) {
                reader.flush.reset();
                decoder.reset();
                reader = {};
                progress.interrupted = reader.interrupted;
                reader.next = *sync;
                reader.initialized = true;
            }
            decoder.set_output_timestamp_threshold(target_pts);
            auto accept = [&](Timestamp pts, std::shared_ptr<const Image> image) {
                validate_image(s.image_specs.at(name), image, name);
                reader.last_pts = pts;
                reader.last_value = std::move(image);
                reader.future.erase(reader.future.begin(), reader.future.lower_bound(pts));
                reader.future.erase(pts);
            };
            if (reader.last_pts != target_pts) {
                if (auto cached = reader.future.find(target_pts); cached != reader.future.end()) {
                    accept(target_pts, std::move(cached->second));
                } else {
                    while (reader.last_pts != target_pts) {
                        while (auto value = decoder.try_receive()) {
                            const auto pts = value->timestamp;
                            auto image = std::move(value->image);
                            if (pts == target_pts) {
                                accept(pts, std::move(image));
                                break;
                            }
                            if (pts > target_pts)
                                reader.future.try_emplace(pts, std::move(image));
                        }
                        if (reader.last_pts == target_pts)
                            break;
                        if (reader.flush && reader.flush->ready()) {
                            co_await std::move(*reader.flush);
                            reader.flush.reset();
                            throw std::runtime_error(
                                "decoder did not produce requested MPDS sample");
                        }
                        if (reader.next < s.storage->count(index)) {
                            auto sample = s.storage->read_video_sample(
                                index, reader.next,
                                decoder.state() == av::CodecState::Unconfigured);
                            decoder.decode(std::move(sample));
                            ++reader.next;
                            co_await utils::schedule_on(s.executor);
                        } else if (!reader.flush) {
                            reader.flush = std::make_unique<utils::Task<void>>(decoder.flush());
                            reader.flush->start();
                        } else {
                            co_await decoder.wait_for_output();
                        }
                    }
                }
            }
            if (reader.last_value)
                result.emplace(name, reader.last_value);
            progress.complete = true;
        } catch (...) {
            reader.flush.reset();
            reader = {};
            if (decoder.state() != av::CodecState::Closed) {
                try {
                    decoder.reset();
                } catch (...) {
                }
            }
            throw;
        }
    }
    co_return result;
}

Dataset::AsyncIterator::AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks,
                                      std::optional<Timestamp> end)
    : owner_(owner), tracks_(std::move(tracks)), end_(end) {}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    auto& state = *owner_->impl_;
    co_await utils::schedule_on(state.executor);
    OperationGuard guard(state.active);
    if (state.closed || state.mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");

    std::optional<std::size_t> selected;
    std::optional<Timestamp> earliest;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        auto& cursor = tracks_[i];
        if (cursor.next == cursor.count)
            continue;
        const auto timestamp = state.storage->presentation_time_at(cursor.track, cursor.next);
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
        co_await owner_->read_impl(*earliest, std::move(selected_columns), ReadMode::Exact, true);
    auto value = row.find(column);
    if (value == row.end())
        throw std::runtime_error("MPDS sample is missing at its indexed presentation time");

    ++cursor.next;
    co_return DatasetSample{*earliest, column, std::move(value->second)};
}

Dataset::AsyncIterator Dataset::read_range(std::optional<Timestamp> begin,
                                           std::optional<Timestamp> end,
                                           std::optional<std::span<const std::string>> columns) {
    if (impl_->closed || impl_->mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    std::vector<AsyncIterator::TrackCursor> tracks;
    const auto& names = selected ? *selected : impl_->ordered_names;
    for (const auto& name : names) {
        auto it = impl_->columns.find(name);
        if (it == impl_->columns.end())
            throw std::out_of_range("unknown column: " + name);
        const auto track = it->second;
        const auto count = impl_->storage->count(track);
        std::size_t first = 0, last = count;
        if (begin) {
            while (first < last) {
                const auto middle = first + (last - first) / 2;
                if (impl_->storage->presentation_time_at(track, middle) < *begin)
                    first = middle + 1;
                else
                    last = middle;
            }
        }
        if (first < count)
            tracks.push_back({track, name, first, count});
    }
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
    co_await utils::schedule_on(impl_->executor);
    OperationGuard guard(impl_->active);
    if (impl_->closed || impl_->mode != av::MP4Container::Mode::Read)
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
            cached = co_await read_impl(timestamps[i], columns, mode, true);
            previous = timestamps[i];
        }
        result[i] = cached;
    }
    co_return result;
}

void Dataset::initialize(DatasetSpec spec) {
    auto& s = *impl_;
    OperationGuard guard(s.active);
    if (s.closed || s.writer_failed || s.mode != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (s.schema || !s.storage->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    auto resolved = DatasetSpec::parse(spec.serialize());
    try {
        s.install(std::move(resolved), true);
        s.storage->set_metadata("mpds_metadata", s.schema->serialize());
    } catch (...) {
        if (!s.storage->tracks().empty())
            s.writer_failed = true;
        s.encoders.clear();
        throw;
    }
}

utils::Task<void> Dataset::close() {
    auto& s = *impl_;
    co_await utils::schedule_on(s.executor);
    OperationGuard guard(s.active);
    if (s.writer_failed)
        throw std::logic_error("dataset writer failed; cannot finalize");
    if (s.closed)
        co_return;
    try {
        if (s.mode == av::MP4Container::Mode::Write) {
            for (const auto& name : s.ordered_names) {
                s.ensure_track(name, Timestamp{}, true);
                if (auto pending = s.pending_zero.find(name); pending != s.pending_zero.end()) {
                    s.submit_frame(name, Timestamp{}, std::move(pending->second));
                    s.pending_zero.erase(pending);
                }
            }
            for (auto& [name, encoder] : s.encoders) {
                co_await encoder->flush();
                s.write_outputs(name);
            }
            for (const auto& name : s.ordered_names)
                if (!s.storage->track_configured(s.columns.at(name)))
                    throw std::runtime_error("encoder did not produce a decoder configuration");
            s.storage->finalize();
        }
        for (auto& [name, encoder] : s.encoders)
            encoder->close();
        for (auto& [name, decoder] : s.decoders)
            decoder->close();
    } catch (...) {
        if (s.mode == av::MP4Container::Mode::Write)
            s.writer_failed = true;
        throw;
    }
    s.closed = true;
}

} // namespace mpds
