#include "mpds/dataset.hpp"
#include "mpds/errors.hpp"
#include "container/mp4_track_decoder.hpp"
#include "container/mp4_track_encoder.hpp"
#include "mpds/container/mp4.hpp"
#ifdef __EMSCRIPTEN__
#include "mpds/codecs/webcodecs.hpp"
#elif defined(MPDS_WITH_GSTREAMER)
#include "mpds/codecs/gstreamer.hpp"
#endif
#include "utils/async_event.hpp"
#include "utils/scope_exit.hpp"
#ifndef __EMSCRIPTEN__
#include "mpds/utils/executor.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace mpds {
using utils::Fraction;

namespace {

std::string default_codec(const DType& spec) {
    return std::visit(
        [](const auto& dtype) -> std::string {
            using T = std::decay_t<decltype(dtype)>;
            if constexpr (std::is_same_v<T, ImageSpec>) {
#ifdef __EMSCRIPTEN__
                return "webcodecs:";
#elif defined(MPDS_WITH_GSTREAMER)
                return "gstreamer:";
#else
                throw UnsupportedError("mpds-core was built without a video codec backend");
#endif
            } else if constexpr (std::is_same_v<T, DataType>) {
                if (dtype == DataType::Object)
                    return "json";
            }
            throw std::invalid_argument("no default codec for Dataset datatype");
        },
        spec);
}

// Codec selection is a Dataset construction detail, not a container API.
codecs::Encoder make_encoder(ColumnCreateOptions options, utils::Schedule executor) {
    if (options.encoder == "json") {
        if (!options.encoder_options.empty() || options.device)
            throw std::invalid_argument(
                "JSON encoder does not support options or device selection");
        auto encoder = std::make_unique<codecs::JsonEncoder>();
        encoder->configure();
        return encoder;
    }

    constexpr std::string_view prefix = "gstreamer:";
    if (options.encoder.starts_with(prefix)) {
#ifdef MPDS_WITH_GSTREAMER
        av::GStreamerEncoderOptions backend_options;
        backend_options.properties = std::move(options.encoder_options);
        backend_options.device = std::move(options.device);
        // Dataset's pixel_format option controls the raw format selected by
        // the GStreamer pipeline; it is not a GObject plugin property.
        if (auto pixel_format = backend_options.properties.find("pixel_format");
            pixel_format != backend_options.properties.end()) {
            backend_options.pixel_format = std::move(pixel_format->second);
            backend_options.properties.erase(pixel_format);
        }
        return av::make_gstreamer_encoder(std::string_view(options.encoder).substr(prefix.size()),
                                          std::move(backend_options), std::move(executor));
#else
        throw UnsupportedError("GStreamer is unavailable");
#endif
    }
    constexpr std::string_view web_prefix = "webcodecs:";
    if (options.encoder.starts_with(web_prefix)) {
#ifdef __EMSCRIPTEN__
        if (options.device)
            throw UnsupportedError("WebCodecs does not support explicit device selection");
        return av::make_webcodecs_encoder(
            std::string_view(options.encoder).substr(web_prefix.size()), std::move(executor),
            std::move(options.encoder_options));
#else
        throw UnsupportedError("WebCodecs is unavailable");
#endif
    }
    throw std::invalid_argument("unknown encoder backend: " + options.encoder);
}

codecs::Decoder make_decoder(ColumnOpenOptions options, utils::Schedule executor) {
    if (options.decoder == "json") {
        if (!options.decoder_options.empty() || options.device)
            throw std::invalid_argument(
                "JSON decoder does not support options or device selection");
        return std::make_unique<codecs::JsonDecoder>();
    }

    constexpr std::string_view prefix = "gstreamer:";
    if (options.decoder.starts_with(prefix)) {
#ifdef MPDS_WITH_GSTREAMER
        av::GStreamerDecoderOptions backend_options;
        backend_options.properties = std::move(options.decoder_options);
        backend_options.device = std::move(options.device);
        return av::make_gstreamer_decoder(std::string_view(options.decoder).substr(prefix.size()),
                                          std::move(backend_options), std::move(executor));
#else
        throw UnsupportedError("GStreamer is unavailable");
#endif
    }
    constexpr std::string_view web_prefix = "webcodecs:";
    if (options.decoder.starts_with(web_prefix)) {
#ifdef __EMSCRIPTEN__
        if (options.device)
            throw UnsupportedError("WebCodecs does not support explicit device selection");
        return av::make_webcodecs_decoder(
            std::string_view(options.decoder).substr(web_prefix.size()), std::move(executor),
            std::move(options.decoder_options));
#else
        throw UnsupportedError("WebCodecs is unavailable");
#endif
    }
    throw std::invalid_argument("unknown decoder backend: " + options.decoder);
}

void validate_value(const DType& spec, const DatasetValue& value) {
    std::visit(
        [&](const auto& dtype) {
            using T = std::decay_t<decltype(dtype)>;
            if constexpr (std::is_same_v<T, ImageSpec>) {
                const auto* image = std::get_if<std::shared_ptr<const Image>>(&value);
                if (!image || !*image)
                    throw std::invalid_argument("Dataset column requires an image");
                dtype.validate(**image);
            } else if constexpr (std::is_same_v<T, DataType>) {
                if (dtype != DataType::Object)
                    throw std::invalid_argument("unsupported Dataset column datatype");
                const auto* object = std::get_if<Object>(&value);
                if (!object || !object->is_object())
                    throw std::invalid_argument("Dataset JSON column requires an object");
            } else {
                throw std::invalid_argument("unsupported Dataset column datatype");
            }
        },
        spec);
}

} // namespace

Dataset::Dataset(utils::Schedule schedule)
    : executor_(std::move(schedule)), state_changed_(std::make_shared<utils::AsyncEvent>()) {
    if (!this->executor_) {
#ifndef __EMSCRIPTEN__
        this->owned_executor_ = std::make_shared<utils::SerialExecutor>();
        this->executor_ = this->owned_executor_->schedule();
#else
        throw std::invalid_argument("WASM Dataset requires a serial executor");
#endif
    }
    // Codec work and file operations share this serial dispatcher.
    const auto creating_thread = std::this_thread::get_id();
    auto inline_dispatch = std::make_shared<std::atomic<bool>>(true);
    this->executor_([inline_dispatch, creating_thread] {
        if (inline_dispatch->load() && std::this_thread::get_id() == creating_thread)
            throw std::invalid_argument("Dataset executor must dispatch asynchronously");
    });
    inline_dispatch->store(false);
}

Dataset::~Dataset() = default;

void Dataset::begin_operation() {
    std::lock_guard lock(this->state_mutex_);
    if (this->closing_ || this->closed_)
        throw std::logic_error("Dataset is closing or closed");
    ++this->active_operations_;
}

void Dataset::finish_operation() {
    bool drained = false;
    {
        std::lock_guard lock(this->state_mutex_);
        if (this->active_operations_ == 0)
            std::terminate();
        drained = --this->active_operations_ == 0;
    }
    if (drained)
        this->state_changed_->signal();
}

void Dataset::abandon_close() {
    bool wake = false;
    {
        std::lock_guard lock(this->state_mutex_);
        if (this->close_in_progress_) {
            this->close_in_progress_ = false;
            wake = true;
        }
    }
    if (wake)
        this->state_changed_->signal();
}

utils::Task<void> Dataset::acquire_write() {
    std::uint64_t ticket;
    {
        std::lock_guard lock(this->state_mutex_);
        ticket = this->next_write_ticket_++;
        this->write_waiters_.push_back(ticket);
    }
    utils::ScopeExit queued([this, ticket] { this->cancel_write(ticket); });

    for (;;) {
        const auto observed = this->state_changed_->version();
        {
            std::lock_guard lock(this->state_mutex_);
            if (!this->write_active_ && !this->write_waiters_.empty() &&
                this->write_waiters_.front() == ticket) {
                this->write_waiters_.pop_front();
                this->write_active_ = true;
                queued.dismiss();
                co_return;
            }
        }
        co_await this->state_changed_->wait(observed, this->executor_);
    }
}

void Dataset::cancel_write(std::uint64_t ticket) {
    bool wake = false;
    {
        std::lock_guard lock(this->state_mutex_);
        const auto found =
            std::find(this->write_waiters_.begin(), this->write_waiters_.end(), ticket);
        if (found != this->write_waiters_.end()) {
            wake = found == this->write_waiters_.begin();
            this->write_waiters_.erase(found);
        }
    }
    if (wake)
        this->state_changed_->signal();
}

void Dataset::release_write() {
    {
        std::lock_guard lock(this->state_mutex_);
        if (!this->write_active_)
            std::terminate();
        this->write_active_ = false;
    }
    this->state_changed_->signal();
}

void Dataset::set_schema(DatasetSpec spec) {
    spec.validate();
    this->spec_ = std::move(spec);
}

const DatasetSpec& Dataset::spec() const noexcept {
    return this->spec_;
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
    options.spec.validate();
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
    co_await utils::schedule_on(dataset->executor_);
    dataset->storage_ =
        std::make_unique<av::MP4Container>(std::move(file), av::MP4Container::Mode::Write);
    dataset->initialize(std::move(spec), options.columns);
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
        const auto index = dataset->storage_->find_track_by_title(name);
        if (!index)
            throw std::invalid_argument("MPDS column track missing: " + name);
        const auto found = options.columns.find(name);
        ColumnOpenOptions setting =
            found == options.columns.end() ? ColumnOpenOptions{} : found->second;
        if (setting.decoder.empty())
            setting.decoder = default_codec(dtype);
        std::optional<PixelFormat> pixel_format;
        if (const auto* image = std::get_if<ImageSpec>(&dtype))
            pixel_format = image->pixel_format;
        auto make_decoder = [setting, pixel_format, executor = dataset->executor_]() {
            auto decoder = mpds::make_decoder(setting, executor);
            if (pixel_format)
                if (auto* video = std::get_if<std::unique_ptr<av::VideoDecoder>>(&decoder))
                    (*video)->set_output_pixel_format(*pixel_format);
            return decoder;
        };
        dataset->readers_.emplace(
            name, std::make_unique<av::MP4TrackDecoder>(
                      *dataset->storage_, *index, std::move(make_decoder), dataset->executor_));
    }
    co_return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await utils::schedule_on(this->executor_);
    co_await this->acquire_write();
    utils::ScopeExit write_lock([this] { this->release_write(); });
    if (this->closed_ || this->writer_failed_ ||
        this->storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        const auto writer = this->writers_.find(name);
        if (writer == this->writers_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto entry = std::find_if(this->spec_.columns.begin(), this->spec_.columns.end(),
                                        [&](const auto& column) { return column.first == name; });
        if (entry == this->spec_.columns.end())
            throw std::logic_error("Dataset runtime column has no schema");
        validate_value(entry->second, value);
        writer->second->validate_timestamp(timestamp);
    }
    try {
        // Configure all columns before any samples are written.
        for (const auto& [name, value] : values) {
            co_await this->writers_.at(name)->configure(value);
        }
        for (auto& [name, value] : values) {
            co_await this->writers_.at(name)->write(timestamp, std::move(value));
        }
    } catch (...) {
        this->writer_failed_ = true;
        throw;
    }
}

utils::Task<Row> Dataset::read(Timestamp timestamp,
                               std::optional<std::span<const std::string>> columns, ReadMode mode) {
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    return this->read_scheduled(timestamp, std::move(selected), mode);
}

utils::Task<Row> Dataset::read_scheduled(Timestamp timestamp,
                                         std::optional<std::vector<std::string>> columns,
                                         ReadMode mode) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await utils::schedule_on(this->executor_);
    co_return co_await this->read_impl(timestamp, std::move(columns), mode);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns,
                                    ReadMode mode) {
    if (this->closed_ || this->storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    if (columns)
        for (const auto& name : *columns)
            if (!this->readers_.contains(name))
                throw std::out_of_range("unknown column: " + name);
    const auto search = mode == ReadMode::Exact ? av::MP4Container::SearchMode::Exact
                                                : av::MP4Container::SearchMode::Before;
    Row result;
    for (const auto& [name, dtype] : this->spec_.columns) {
        if (columns && std::find(columns->begin(), columns->end(), name) == columns->end())
            continue;
        if (auto value = co_await this->readers_.at(name)->read(timestamp, search)) {
            validate_value(dtype, *value);
            result.emplace(name, std::move(*value));
        }
    }
    co_return result;
}

Dataset::AsyncIterator::AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks,
                                      std::optional<Timestamp> end)
    : owner_(owner), tracks_(std::move(tracks)), end_(end) {}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    const auto next_state = this->next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");

    utils::ScopeExit next_lock(
        [next_state] { next_state->active.clear(std::memory_order_release); });

    this->owner_->begin_operation();
    utils::ScopeExit operation([this] { this->owner_->finish_operation(); });
    co_await utils::schedule_on(this->owner_->executor_);
    if (this->owner_->closed_ || this->owner_->storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");

    std::optional<std::size_t> selected;
    std::optional<Timestamp> earliest;
    for (std::size_t i = 0; i < this->tracks_.size(); ++i) {
        auto& cursor = this->tracks_[i];
        if (cursor.next == cursor.count)
            continue;
        const auto timestamp =
            this->owner_->storage_->presentation_time_at(cursor.track, cursor.next);
        if (this->end_ && timestamp >= *this->end_) {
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

    auto& cursor = this->tracks_[*selected];
    const auto column = cursor.column;
    std::vector<std::string> selected_columns;
    selected_columns.push_back(column);
    auto row =
        co_await this->owner_->read_impl(*earliest, std::move(selected_columns), ReadMode::Exact);
    auto value = row.find(column);
    if (value == row.end())
        throw std::runtime_error("MPDS sample is missing at its indexed presentation time");

    ++cursor.next;
    co_return DatasetSample{
        .timestamp = *earliest,
        .column = column,
        .value = std::move(value->second),
    };
}

Dataset::AsyncIterator Dataset::read_range(std::optional<Timestamp> begin,
                                           std::optional<Timestamp> end,
                                           std::optional<std::span<const std::string>> columns) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    if (this->closed_ || this->storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<AsyncIterator::TrackCursor> tracks;
    auto append_track = [&](const std::string& name) {
        auto it = this->readers_.find(name);
        if (it == this->readers_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto track = it->second->track_index();
        const auto count = this->storage_->count_samples(track);
        const auto first =
            begin ? this->storage_->lower_bound_presentation_index(track, *begin) : 0;
        if (first < count)
            tracks.push_back({
                .track = track,
                .column = name,
                .next = first,
                .count = count,
            });
    };
    if (columns)
        for (const auto& name : *columns)
            append_track(name);
    else
        for (const auto& [name, dtype] : this->spec_.columns)
            append_track(name);
    return AsyncIterator(this, std::move(tracks), end);
}

utils::Task<std::vector<Row>>
Dataset::read_batch(std::span<const Timestamp> timestamps,
                    std::optional<std::span<const std::string>> columns, ReadMode mode) {
    std::optional<std::vector<std::string>> selected;
    if (columns)
        selected.emplace(columns->begin(), columns->end());
    return this->read_batch_impl({timestamps.begin(), timestamps.end()}, std::move(selected), mode);
}

utils::Task<std::vector<Row>>
Dataset::read_batch_impl(std::vector<Timestamp> timestamps,
                         std::optional<std::vector<std::string>> columns, ReadMode mode) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await utils::schedule_on(this->executor_);
    if (this->closed_ || this->storage_->mode() != av::MP4Container::Mode::Read)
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
            cached = co_await this->read_impl(timestamps[i], columns, mode);
            previous = timestamps[i];
        }
        result[i] = cached;
    }
    co_return result;
}

void Dataset::initialize(DatasetSpec spec,
                         const std::map<std::string, ColumnCreateOptions>& options) {
    if (this->closed_ || this->writer_failed_ ||
        this->storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (!this->storage_->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    spec.validate();
    try {
        this->set_schema(std::move(spec));
        for (const auto& [name, dtype] : this->spec_.columns) {
            const auto found = options.find(name);
            ColumnCreateOptions setting =
                found == options.end() ? ColumnCreateOptions{} : found->second;
            if (setting.encoder.empty())
                setting.encoder = default_codec(dtype);
            // The selected encoder determines storage media kind, not the schema.
            auto encoder = mpds::make_encoder(setting, this->executor_);
            const auto kind = std::visit(
                [](const auto& instance) {
                    using Codec = typename std::decay_t<decltype(instance)>::element_type;
                    if constexpr (std::is_same_v<Codec, av::VideoEncoder>)
                        return av::MP4Container::TrackKind::Video;
                    else
                        return av::MP4Container::TrackKind::Data;
                },
                encoder);
            const auto track = this->storage_->add_track({
                .title = name,
                .kind = kind,
                .timescale = setting.timescale.value_or(av::MP4Container::DefaultTimescale),
            });
            this->writers_.emplace(
                name, std::make_unique<av::MP4TrackEncoder>(*this->storage_, track,
                                                            std::move(encoder), this->executor_));
        }
        this->storage_->set_metadata("mpds_metadata", this->spec_.serialize());
    } catch (...) {
        if (!this->storage_->tracks().empty())
            this->writer_failed_ = true;
        this->writers_.clear();
        throw;
    }
}

utils::Task<void> Dataset::close() {
    bool leader = false;
    utils::ScopeExit relinquish([this, &leader] {
        if (leader)
            this->abandon_close();
    });
    {
        std::lock_guard lock(this->state_mutex_);
        if (this->closed_)
            co_return;
        if (this->close_error_)
            std::rethrow_exception(this->close_error_);
        if (!this->close_in_progress_) {
            this->closing_ = true;
            this->close_in_progress_ = true;
            leader = true;
        }
    }

    co_await utils::schedule_on(this->executor_);

    if (!leader) {
        for (;;) {
            const auto observed = this->state_changed_->version();
            std::exception_ptr error;
            {
                std::lock_guard lock(this->state_mutex_);
                if (this->closed_)
                    co_return;
                if (this->close_error_)
                    error = this->close_error_;
                else if (!this->close_in_progress_) {
                    this->close_in_progress_ = true;
                    leader = true;
                }
            }
            if (error)
                std::rethrow_exception(error);
            if (leader)
                break;
            co_await this->state_changed_->wait(observed, this->executor_);
        }
    }

    try {
        for (;;) {
            const auto observed = this->state_changed_->version();
            {
                std::lock_guard lock(this->state_mutex_);
                if (this->active_operations_ == 0)
                    break;
            }
            co_await this->state_changed_->wait(observed, this->executor_);
        }
        if (this->writer_failed_)
            throw std::logic_error("dataset writer failed; cannot finalize");
        if (this->storage_->mode() == av::MP4Container::Mode::Write) {
            for (auto& [name, writer] : this->writers_)
                co_await writer->flush();
            for (const auto& [name, dtype] : this->spec_.columns) {
                if (!this->writers_.at(name)->configured())
                    throw std::runtime_error("encoder did not produce a decoder configuration");
            }
            this->storage_->finalize();
        }
        for (auto& [name, writer] : this->writers_)
            co_await writer->close();
        for (auto& [name, reader] : this->readers_)
            co_await reader->close();
        {
            std::lock_guard lock(this->state_mutex_);
            this->closed_ = true;
            this->close_in_progress_ = false;
        }
        this->state_changed_->signal();
        relinquish.dismiss();
    } catch (...) {
        if (this->storage_->mode() == av::MP4Container::Mode::Write)
            this->writer_failed_ = true;
        {
            std::lock_guard lock(this->state_mutex_);
            this->close_error_ = std::current_exception();
            this->close_in_progress_ = false;
        }
        this->state_changed_->signal();
        relinquish.dismiss();
        throw;
    }
}

} // namespace mpds
