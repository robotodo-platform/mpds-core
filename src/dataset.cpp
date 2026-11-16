#include "mpds/dataset.hpp"
#include "container/mp4_track_decoder.hpp"
#include "container/mp4_track_encoder.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/errors.hpp"
#include "utils/async_event.hpp"
#include "utils/scope_exit.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace mpds {
using utils::Fraction;

namespace {

void validate_value(const DataSpec& spec, const Value& value) {
    // Extension values are opaque here. The selected codec owns their contract.
    // TODO: Codec-specific opaque tensor representations cannot be checked by
    // TensorSpec; standard Python DLPack inputs use native Tensor validation.
    // See docs/_internal/todos/opaque-tensor-validation.md.
    if (std::holds_alternative<std::any>(value))
        return;
    std::visit(
        [&](const auto& dtype) {
            using T = std::decay_t<decltype(dtype)>;
            if constexpr (std::is_same_v<T, ImageSpec>) {
                const auto* image = std::get_if<std::shared_ptr<const Image>>(&value);
                if (!image || !*image)
                    throw std::invalid_argument("Dataset column requires an image");
                dtype.validate(**image);
            } else if constexpr (std::is_same_v<T, ScalarSpec>) {
                if (dtype.type != DataType::Object && !std::holds_alternative<Scalar>(value))
                    throw std::invalid_argument("Dataset scalar column requires a scalar value");
            } else {
                const auto* tensor = std::get_if<Tensor>(&value);
                if (!tensor)
                    throw std::invalid_argument("Dataset tensor column requires a tensor value");
                dtype.validate(*tensor);
            }
        },
        spec);
}

} // namespace

Dataset::Dataset() : state_changed_(std::make_shared<utils::AsyncEvent>()) {}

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
        co_await this->state_changed_->wait(observed);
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
    this->columns_ = std::holds_alternative<DatasetSpecV1>(spec.data)
                         ? std::get<DatasetSpecV1>(spec.data).to_v2().columns
                         : spec.v2().columns;
    this->spec_ = std::move(spec);
}

void Dataset::open_column(const std::string& name, const DataSpec& dtype, std::size_t track,
                          const OpenOptions& options,
                          std::shared_ptr<const DatasetCodecRegistry> registry,
                          std::optional<codecs::CodecConfig> config_override) {
    ColumnOpenOptions setting{};
    if (const auto found = options.column_options.find(name);
        found != options.column_options.end())
        setting = found->second;

    std::optional<PixelFormat> pixel_format;
    if (const auto* image = std::get_if<ImageSpec>(&dtype))
        pixel_format = image->pixel_format;
    auto make_decoder =
        [setting, dtype, pixel_format, registry](const codecs::CodecConfig& config) {
            auto decoder = registry->make_decoder(dtype, config, setting);
            if (pixel_format)
                if (auto* video = std::get_if<std::unique_ptr<codecs::VideoDecoder>>(&decoder))
                    (*video)->set_output_pixel_format(*pixel_format);
            return decoder;
        };
    this->readers_.emplace(
        name, std::make_unique<container::MP4TrackDecoder>(
                  *this->storage_, track, std::move(make_decoder), std::move(config_override)));
}

const DatasetSpec& Dataset::spec() const noexcept {
    return this->spec_;
}

void Dataset::_open_v1(const DatasetSpecV1& spec, const OpenOptions& options,
                       std::shared_ptr<const DatasetCodecRegistry> registry) {
    const auto bindings = spec.resolve_legacy_column_options();
    for (const auto& [name, setting] : options.column_options)
        if (!this->columns_.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);

    const auto tracks = this->storage_->tracks();
    for (const auto& [name, dtype] : this->columns_) {
        const auto& binding = bindings.at(name);
        if (binding.track_index >= tracks.size())
            throw std::invalid_argument("legacy MPDS track index is out of range");
        const auto expected_kind = std::holds_alternative<ImageSpec>(dtype)
                                       ? container::TrackKind::Video
                                       : container::TrackKind::Data;
        if (tracks[binding.track_index].kind != expected_kind)
            throw std::invalid_argument("legacy MPDS feature maps to the wrong track kind");
        std::optional<codecs::CodecConfig> config;
        if (binding.codec_uri)
            config = codecs::DataConfig{.codec_uri = *binding.codec_uri};
        this->open_column(name, dtype, binding.track_index, options, registry, std::move(config));
    }
}

void Dataset::_open_v2(const DatasetSpecV2& spec, const OpenOptions& options,
                       std::shared_ptr<const DatasetCodecRegistry> registry) {
    for (const auto& [name, setting] : options.column_options)
        if (!spec.columns.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    for (const auto& [name, dtype] : spec.columns) {
        const auto index = this->storage_->find_track_by_title(name);
        if (!index)
            throw std::invalid_argument("MPDS column track missing: " + name);
        this->open_column(name, dtype, *index, options, registry);
    }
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
    if (options.spec.version.major != 2)
        throw UnsupportedError("V1 dataset schemas are import-only");
    // Validate every option before creating an MP4 track.
    for (const auto& [name, setting] : options.column_options) {
        const auto entry = options.spec.v2().columns.find(name);
        if (entry == options.spec.v2().columns.end())
            throw std::invalid_argument("unknown MPDS column option: " + name);
        if (setting.timescale && *setting.timescale == 0)
            throw std::invalid_argument("MP4 track timescale must be positive");
    }
    auto spec = std::move(options.spec);
    auto dataset = std::unique_ptr<Dataset>(new Dataset());
    dataset->storage_ =
        std::make_unique<container::MP4Container>(std::move(file), container::MP4Container::Mode::Write);
    const auto registry = options.codec_registry ? options.codec_registry : DatasetCodecRegistry::defaults();
    dataset->initialize(std::move(spec), options.column_options, *registry);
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

    auto dataset = std::unique_ptr<Dataset>(new Dataset());
    dataset->storage_ =
        std::make_unique<container::MP4Container>(std::move(file), container::MP4Container::Mode::Read);
    auto raw = dataset->storage_->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    auto spec = DatasetSpec::parse(*raw);
    dataset->set_schema(std::move(spec));
    const auto registry = options.codec_registry ? options.codec_registry : DatasetCodecRegistry::defaults();
    switch (dataset->spec_.version.major) {
    case 1:
        dataset->_open_v1(std::get<DatasetSpecV1>(dataset->spec_.data), options, registry);
        break;
    case 2:
        dataset->_open_v2(std::get<DatasetSpecV2>(dataset->spec_.data), options, registry);
        break;
    default:
        throw UnsupportedError("unsupported MPDS metadata version: " +
                               dataset->spec_.version.to_string());
    }
    co_return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await this->acquire_write();
    utils::ScopeExit write_lock([this] { this->release_write(); });
    if (this->closed_ || this->writer_failed_ ||
        this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        const auto writer = this->writers_.find(name);
        if (writer == this->writers_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto entry = this->columns_.find(name);
        if (entry == this->columns_.end())
            throw std::logic_error("Dataset runtime column has no schema");
        const auto& [column_name, type] = *entry;
        const auto& [writer_name, track_writer] = *writer;
        validate_value(type, value);
        track_writer->validate_timestamp(timestamp);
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
    return this->read_row(timestamp, std::move(selected), mode);
}

utils::Task<Row> Dataset::read_row(Timestamp timestamp,
                                         std::optional<std::vector<std::string>> columns,
                                         ReadMode mode) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_return co_await this->read_impl(timestamp, std::move(columns), mode);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp,
                                    std::optional<std::vector<std::string>> columns,
                                    ReadMode mode) {
    if (this->closed_ || this->storage_->mode() != container::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    if (columns)
        for (const auto& name : *columns)
            if (!this->readers_.contains(name))
                throw std::out_of_range("unknown column: " + name);
    const auto search = mode == ReadMode::Exact ? container::MP4Container::SearchMode::Exact
                                                : container::MP4Container::SearchMode::Before;
    Row result;
    for (const auto& [name, dtype] : this->columns_) {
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
    if (this->owner_->closed_ || this->owner_->storage_->mode() != container::MP4Container::Mode::Read)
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

    auto& [sample_name, sample_value] = *value;
    ++cursor.next;
    co_return DatasetSample{
        .timestamp = *earliest,
        .column = column,
        .value = std::move(sample_value),
    };
}

Dataset::AsyncIterator Dataset::read_range(std::optional<Timestamp> begin,
                                           std::optional<Timestamp> end,
                                           std::optional<std::span<const std::string>> columns) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    if (this->closed_ || this->storage_->mode() != container::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<AsyncIterator::TrackCursor> tracks;
    auto append_track = [&](const std::string& name) {
        auto it = this->readers_.find(name);
        if (it == this->readers_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto& [column_name, reader] = *it;
        const auto track = reader->track_index();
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
        for (const auto& [name, dtype] : this->columns_)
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
    if (this->closed_ || this->storage_->mode() != container::MP4Container::Mode::Read)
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
                         const std::map<std::string, ColumnCreateOptions>& options,
                         const DatasetCodecRegistry& registry) {
    if (this->closed_ || this->writer_failed_ ||
        this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (!this->storage_->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    spec.validate();
    try {
        this->set_schema(std::move(spec));
        for (const auto& [name, dtype] : this->columns_) {
            const auto found = options.find(name);
            ColumnCreateOptions setting{};
            if (found != options.end()) {
                const auto& [column_name, column_options] = *found;
                setting = column_options;
            }
            // The selected encoder determines storage media kind, not the schema.
            auto encoder = registry.make_encoder(dtype, setting);
            if (auto* data = std::get_if<std::unique_ptr<codecs::DataEncoder>>(&encoder))
                (*data)->configure();
            const auto kind = std::visit(
                [](const auto& instance) {
                    using Codec = typename std::decay_t<decltype(instance)>::element_type;
                    if constexpr (std::is_same_v<Codec, codecs::VideoEncoder>)
                        return container::MP4Container::TrackKind::Video;
                    else
                        return container::MP4Container::TrackKind::Data;
                },
                encoder);
            const auto track = this->storage_->add_track({
                .title = name,
                .kind = kind,
                .timescale = setting.timescale.value_or(container::MP4Container::DefaultTimescale),
            });
            this->writers_.emplace(
                name, std::make_unique<container::MP4TrackEncoder>(*this->storage_, track,
                                                            std::move(encoder)));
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
            co_await this->state_changed_->wait(observed);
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
            co_await this->state_changed_->wait(observed);
        }
        if (this->writer_failed_)
            throw std::logic_error("dataset writer failed; cannot finalize");
        if (this->storage_->mode() == container::MP4Container::Mode::Write) {
            for (auto& [name, writer] : this->writers_)
                co_await writer->flush();
            for (const auto& [name, dtype] : this->columns_) {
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
        if (this->storage_->mode() == container::MP4Container::Mode::Write)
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
