#include "mpds/dataset.hpp"
#include "container/mp4_video_track_reader.hpp"
#include "container/mp4_video_track_writer.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "utils/async_event.hpp"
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

class Dataset::OperationGuard {
  public:
    explicit OperationGuard(Dataset& owner) : owner_(&owner) {
        owner_->begin_operation();
    }

    OperationGuard(const OperationGuard&) = delete;
    OperationGuard& operator=(const OperationGuard&) = delete;

    ~OperationGuard() {
        if (owner_)
            owner_->finish_operation();
    }

  private:
    Dataset* owner_;
};

class Dataset::CloseGuard {
  public:
    explicit CloseGuard(Dataset& owner) : owner_(&owner) {}

    CloseGuard(const CloseGuard&) = delete;
    CloseGuard& operator=(const CloseGuard&) = delete;

    ~CloseGuard() {
        if (armed_ && !complete_)
            owner_->abandon_close();
    }

    void arm() noexcept {
        armed_ = true;
    }

    void complete() noexcept {
        complete_ = true;
    }

  private:
    Dataset* owner_;
    bool armed_ = false;
    bool complete_ = false;
};

class Dataset::WriteTicket {
  public:
    WriteTicket(Dataset& owner, std::uint64_t ticket) : owner_(&owner), ticket_(ticket) {}

    WriteTicket(const WriteTicket&) = delete;
    WriteTicket& operator=(const WriteTicket&) = delete;

    ~WriteTicket() {
        if (owner_ && !acquired_)
            owner_->cancel_write(ticket_);
    }

    void mark_acquired() noexcept {
        acquired_ = true;
    }

  private:
    Dataset* owner_;
    std::uint64_t ticket_;
    bool acquired_ = false;
};

class Dataset::WriteGuard {
  public:
    explicit WriteGuard(Dataset& owner) : owner_(&owner) {}

    WriteGuard(const WriteGuard&) = delete;
    WriteGuard& operator=(const WriteGuard&) = delete;

    ~WriteGuard() {
        if (owner_)
            owner_->release_write();
    }

  private:
    Dataset* owner_;
};

namespace {
const ImageSpec& require_image_spec(const DType& dtype, std::string_view name) {
    const auto* image = std::get_if<ImageSpec>(&dtype);
    if (!image)
        throw std::invalid_argument("Dataset supports video columns only: " + std::string(name));
    return *image;
}

} // namespace

Dataset::Dataset(utils::Schedule schedule)
    : executor_(std::move(schedule)), state_changed_(std::make_shared<utils::AsyncEvent>()) {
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

Dataset::~Dataset() = default;

void Dataset::begin_operation() {
    std::lock_guard lock(state_mutex_);
    if (closing_ || closed_)
        throw std::logic_error("Dataset is closing or closed");
    ++active_operations_;
}

void Dataset::finish_operation() {
    bool drained = false;
    {
        std::lock_guard lock(state_mutex_);
        if (active_operations_ == 0)
            std::terminate();
        drained = --active_operations_ == 0;
    }
    if (drained)
        state_changed_->signal();
}

void Dataset::abandon_close() {
    bool wake = false;
    {
        std::lock_guard lock(state_mutex_);
        if (close_in_progress_) {
            close_in_progress_ = false;
            wake = true;
        }
    }
    if (wake)
        state_changed_->signal();
}

utils::Task<void> Dataset::acquire_write() {
    std::uint64_t ticket;
    {
        std::lock_guard lock(state_mutex_);
        ticket = next_write_ticket_++;
        write_waiters_.push_back(ticket);
    }
    WriteTicket queued(*this, ticket);

    for (;;) {
        const auto observed = state_changed_->version();
        {
            std::lock_guard lock(state_mutex_);
            if (!write_active_ && !write_waiters_.empty() && write_waiters_.front() == ticket) {
                write_waiters_.pop_front();
                write_active_ = true;
                queued.mark_acquired();
                co_return;
            }
        }
        co_await state_changed_->wait(observed, executor_);
    }
}

void Dataset::cancel_write(std::uint64_t ticket) {
    bool wake = false;
    {
        std::lock_guard lock(state_mutex_);
        const auto found = std::find(write_waiters_.begin(), write_waiters_.end(), ticket);
        if (found != write_waiters_.end()) {
            wake = found == write_waiters_.begin();
            write_waiters_.erase(found);
        }
    }
    if (wake)
        state_changed_->signal();
}

void Dataset::release_write() {
    {
        std::lock_guard lock(state_mutex_);
        if (!write_active_)
            std::terminate();
        write_active_ = false;
    }
    state_changed_->signal();
}

void Dataset::set_schema(DatasetSpec spec) {
    for (const auto& [name, dtype] : spec.columns) {
        image_specs_.emplace(name, require_image_spec(dtype, name));
    }
    spec_ = std::move(spec);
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
        const auto index = dataset->storage_->track_for_title(name);
        if (!index)
            throw std::invalid_argument("MPDS column track missing: " + name);
        if (dataset->storage_->track_kind(*index) != av::MP4Container::TrackKind::Video)
            throw std::invalid_argument("MPDS column is not backed by a video track: " + name);
        dataset->columns_.emplace(name, *index);
        const auto found = options.columns.find(name);
        const ColumnOpenOptions defaults;
        const auto& setting = found == options.columns.end() ? defaults : found->second;
        dataset->readers_.emplace(
            name, std::make_unique<av::MP4VideoTrackReader>(
                      *dataset->storage_, *index, setting.decoder, setting.decoder_options,
                      dataset->image_specs_.at(name).pixel_format, dataset->executor_));
    }
    co_return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    OperationGuard operation(*this);
    co_await utils::schedule_on(executor_);
    co_await acquire_write();
    WriteGuard write_guard(*this);
    if (closed_ || writer_failed_ || storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        auto writer = writers_.find(name);
        if (writer == writers_.end())
            throw std::out_of_range("unknown column: " + name);
        writer->second->validate_timestamp(timestamp);
        if (!value)
            throw std::invalid_argument("Dataset image cannot be null: " + name);
        image_specs_.at(name).validate(*value);
    }
    try {
        // All encoders use the same first-frame configuration path. Schema fields
        // constrain images but never introduce implicit defaults into metadata.
        for (const auto& [name, value] : values) {
            co_await writers_.at(name)->configure(*value);
        }
        for (auto& [name, value] : values) {
            co_await writers_.at(name)->write(timestamp, std::move(value));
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
    OperationGuard operation(*this);
    co_await utils::schedule_on(executor_);
    co_return co_await read_impl(timestamp, std::move(columns), mode);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns,
                                    ReadMode mode) {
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
            if (!image)
                throw std::runtime_error("video decoder returned a null image: " + name);
            image_specs_.at(name).validate(*image);
            result.emplace(name, std::move(image));
        }
    }
    co_return result;
}

Dataset::AsyncIterator::AsyncIterator(Dataset* owner, std::vector<TrackCursor> tracks,
                                      std::optional<Timestamp> end)
    : owner_(owner), tracks_(std::move(tracks)), end_(end) {}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    const auto next_state = next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");

    struct NextGuard {
        std::shared_ptr<NextState> state;

        ~NextGuard() {
            state->active.clear(std::memory_order_release);
        }
    } next_guard{next_state};

    OperationGuard operation(*owner_);
    co_await utils::schedule_on(owner_->executor_);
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
    auto row = co_await owner_->read_impl(*earliest, std::move(selected_columns), ReadMode::Exact);
    auto value = row.find(column);
    if (value == row.end())
        throw std::runtime_error("MPDS sample is missing at its indexed presentation time");

    ++cursor.next;
    co_return DatasetSample{*earliest, column, std::move(value->second)};
}

Dataset::AsyncIterator Dataset::read_range(std::optional<Timestamp> begin,
                                           std::optional<Timestamp> end,
                                           std::optional<std::span<const std::string>> columns) {
    OperationGuard operation(*this);
    if (closed_ || storage_->mode() != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<AsyncIterator::TrackCursor> tracks;
    auto append_track = [&](const std::string& name) {
        auto it = columns_.find(name);
        if (it == columns_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto track = it->second;
        const auto count = storage_->count(track);
        const auto first = begin ? storage_->lower_bound_presentation_index(track, *begin) : 0;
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
    OperationGuard operation(*this);
    co_await utils::schedule_on(executor_);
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

void Dataset::initialize(DatasetSpec spec,
                         const std::map<std::string, ColumnCreateOptions>& options) {
    if (closed_ || writer_failed_ || storage_->mode() != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (!storage_->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    auto resolved = DatasetSpec::parse(spec.serialize());
    try {
        set_schema(std::move(resolved));
        for (const auto& [name, dtype] : spec_.columns) {
            const auto found = options.find(name);
            const ColumnCreateOptions defaults;
            const auto& setting = found == options.end() ? defaults : found->second;
            auto encoder =
                av::make_video_encoder(setting.encoder, setting.encoder_options, executor_);
            const auto track = storage_->add_video_track(setting.timescale, 0, name);
            writers_.emplace(name, std::make_unique<av::MP4VideoTrackWriter>(
                                       *storage_, track, std::move(encoder), executor_));
        }
        storage_->set_metadata("mpds_metadata", spec_.serialize());
    } catch (...) {
        if (!storage_->tracks().empty())
            writer_failed_ = true;
        writers_.clear();
        throw;
    }
}

utils::Task<void> Dataset::close() {
    CloseGuard progress(*this);
    bool leader = false;
    {
        std::lock_guard lock(state_mutex_);
        if (closed_)
            co_return;
        if (close_error_)
            std::rethrow_exception(close_error_);
        if (!close_in_progress_) {
            closing_ = true;
            close_in_progress_ = true;
            leader = true;
            progress.arm();
        }
    }

    co_await utils::schedule_on(executor_);

    if (!leader) {
        for (;;) {
            const auto observed = state_changed_->version();
            std::exception_ptr error;
            {
                std::lock_guard lock(state_mutex_);
                if (closed_)
                    co_return;
                if (close_error_)
                    error = close_error_;
                else if (!close_in_progress_) {
                    close_in_progress_ = true;
                    leader = true;
                    progress.arm();
                }
            }
            if (error)
                std::rethrow_exception(error);
            if (leader)
                break;
            co_await state_changed_->wait(observed, executor_);
        }
    }

    try {
        for (;;) {
            const auto observed = state_changed_->version();
            {
                std::lock_guard lock(state_mutex_);
                if (active_operations_ == 0)
                    break;
            }
            co_await state_changed_->wait(observed, executor_);
        }
        if (writer_failed_)
            throw std::logic_error("dataset writer failed; cannot finalize");
        if (storage_->mode() == av::MP4Container::Mode::Write) {
            for (auto& [name, writer] : writers_)
                co_await writer->flush();
            for (const auto& [name, dtype] : spec_.columns)
                if (!writers_.at(name)->configured())
                    throw std::runtime_error("encoder did not produce a decoder configuration");
            storage_->finalize();
        }
        for (auto& [name, writer] : writers_)
            co_await writer->close();
        for (auto& [name, reader] : readers_)
            co_await reader->close();
        {
            std::lock_guard lock(state_mutex_);
            closed_ = true;
            close_in_progress_ = false;
        }
        state_changed_->signal();
        progress.complete();
    } catch (...) {
        if (storage_->mode() == av::MP4Container::Mode::Write)
            writer_failed_ = true;
        {
            std::lock_guard lock(state_mutex_);
            close_error_ = std::current_exception();
            close_in_progress_ = false;
        }
        state_changed_->signal();
        progress.complete();
        throw;
    }
}

} // namespace mpds
