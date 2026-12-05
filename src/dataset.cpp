// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"
#include "container/mp4_track_decoder.hpp"
#include "container/mp4_track_encoder.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"
#include "utils/async_event.hpp"
#include "utils/scope_exit.hpp"
#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace mpds {
using utils::Fraction;

namespace {

void require_supported_index(const DatasetSpec& spec) {
    if (spec.index.type != IndexType::Fraction)
        throw UnsupportedError("MPDS Dataset index type is not implemented: " +
                               spec.index.serialize().at("type").get<std::string>());
}

void validate_value(const DataSpec& spec, const Value& value) {
    // Extension values are opaque here. The selected codec owns their contract.
    // TODO: Codec-specific opaque tensor representations cannot be checked by
    // TensorSpec; native Tensor values use their available type metadata.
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
                const auto* tensor = std::get_if<std::shared_ptr<const Tensor>>(&value);
                if (!tensor || !*tensor)
                    throw std::invalid_argument("Dataset tensor column requires a tensor value");
                dtype.validate(**tensor);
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

void Dataset::set_schema(DatasetSpec spec) {
    spec.validate();
    this->columns_ = spec.columns;
    this->spec_ = std::move(spec);
}

void Dataset::open_column(const std::string& name, const DataSpec& dtype, std::size_t track,
                          const OpenOptions& options,
                          std::shared_ptr<const DatasetCodecRegistry> registry,
                          std::optional<codecs::CodecConfig> config_override) {
    ColumnOpenOptions setting{};
    if (const auto found = options.column_options.find(name); found != options.column_options.end())
        setting = found->second;
    if (!setting.device)
        setting.device = options.device;

    std::optional<ImageFormat> format;
    if (const auto* image = std::get_if<ImageSpec>(&dtype))
        format = image->format;
    auto make_decoder = [setting, dtype, format, registry](const codecs::CodecConfig& config) {
        auto decoder = registry->make_decoder(dtype, config, setting);
        if (format)
            if (auto* video = std::get_if<std::unique_ptr<codecs::VideoDecoder>>(&decoder))
                (*video)->set_output_format(*format);
        return decoder;
    };
    this->readers_.emplace(
        name, std::make_unique<container::MP4TrackDecoder>(
                  *this->storage_, track, std::move(make_decoder), std::move(config_override)));
}

const DatasetSpec& Dataset::spec() const noexcept {
    return this->spec_;
}

std::optional<Object> Dataset::userdata() const {
    std::lock_guard lock(this->state_mutex_);
    return this->userdata_;
}

void Dataset::set_userdata(std::optional<Object> value) {
    std::lock_guard lock(this->state_mutex_);
    if (this->closing_ || this->closed_ || this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("Dataset userdata is not writable");
    this->userdata_ = std::move(value);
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

void Dataset::_open_v2(const DatasetSpec& spec, const OpenOptions& options,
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
    options.spec.validate();
    require_supported_index(options.spec);
    auto file = std::make_shared<utils::DiskFile>(path, utils::DiskFile::Mode::Create);
    return create(std::move(file), std::move(options));
}

utils::Task<std::unique_ptr<Dataset>> Dataset::create(std::shared_ptr<utils::FileIO> file,
                                                      CreateOptions options) {
    if (!file)
        throw std::invalid_argument("Dataset requires a non-null FileIO");
    options.spec.validate();
    require_supported_index(options.spec);
    // Validate every option before creating an MP4 track.
    for (const auto& [name, setting] : options.column_options) {
        const auto entry = options.spec.columns.find(name);
        if (entry == options.spec.columns.end())
            throw std::invalid_argument("unknown MPDS column option: " + name);
        if (setting.time_base &&
            (setting.time_base->numerator() <= 0 || setting.time_base->denominator() > UINT32_MAX))
            throw std::invalid_argument("invalid MPDS column time_base: " + name);
    }
    auto spec = std::move(options.spec);
    auto dataset = std::unique_ptr<Dataset>(new Dataset());
    dataset->storage_ = std::make_unique<container::MP4Container>(
        std::move(file), container::MP4Container::Mode::Write);
    const auto registry =
        options.codec_registry ? options.codec_registry : DatasetCodecRegistry::defaults();
    dataset->userdata_ = std::move(options.userdata);
    dataset->initialize(std::move(spec), options.column_options, options.device, *registry);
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
    dataset->storage_ = std::make_unique<container::MP4Container>(
        std::move(file), container::MP4Container::Mode::Read);
    auto raw = dataset->storage_->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    auto document = Object::parse(*raw);
    const auto version = DatasetVersion::parse(document.at("version").get<std::string>());
    if (auto userdata = dataset->storage_->metadata("mpds_userdata"))
        dataset->userdata_ = Object::parse(*userdata);
    const auto registry =
        options.codec_registry ? options.codec_registry : DatasetCodecRegistry::defaults();
    switch (version.major) {
    case 1: {
        DatasetSpecV1 legacy{.fields = std::move(document)};
        auto spec = legacy.to_v2();
        require_supported_index(spec);
        dataset->set_schema(std::move(spec));
        dataset->_open_v1(legacy, options, registry);
        break;
    }
    case 2: {
        auto spec = DatasetSpec::parse(*raw);
        require_supported_index(spec);
        dataset->set_schema(std::move(spec));
        dataset->_open_v2(dataset->spec_, options, registry);
        break;
    }
    default:
        throw UnsupportedError("unsupported MPDS metadata version: " +
                               version.to_string());
    }
    co_return dataset;
}

utils::Task<void> Dataset::write_sample(DatasetSample sample) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    if (this->writer_failed_ || this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    const auto writer = this->writers_.find(sample.key);
    if (writer == this->writers_.end())
        throw std::out_of_range("unknown column: " + sample.key);
    const auto& type = this->columns_.at(sample.key);
    auto value = cast_value(data_type(type), std::move(sample.value));
    validate_value(type, value);
    co_await writer->second->write(sample.coord, std::move(value));
}

std::map<std::string, std::pair<std::size_t, std::size_t>>
Dataset::index_bounds(std::optional<Timestamp> begin, std::optional<Timestamp> end,
                      bool include_begin, bool include_end,
                      std::optional<std::vector<std::string>> columns) {
    if (this->closed_ || this->storage_->mode() != container::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");

    std::map<std::string, std::pair<std::size_t, std::size_t>> result;
    auto select = [&](const std::string& name) {
        const auto it = this->readers_.find(name);
        if (it == this->readers_.end())
            throw std::out_of_range("unknown column: " + name);
        if (result.contains(name))
            return;
        const auto track = it->second->track_index();
        const auto count = this->storage_->count_samples(track);
        std::size_t first = 0;
        std::size_t last = count;
        const bool empty =
            begin && end && (*end < *begin || (*begin == *end && (!include_begin || !include_end)));
        if (empty) {
            last = 0;
        } else {
            if (begin) {
                first = this->storage_->lower_bound_presentation_index(track, *begin);
                if (!include_begin)
                    while (first < count &&
                           this->storage_->presentation_time_at(track, first) == *begin)
                        ++first;
            }
            if (end) {
                last = this->storage_->lower_bound_presentation_index(track, *end);
                if (include_end)
                    while (last < count &&
                           this->storage_->presentation_time_at(track, last) == *end)
                        ++last;
            }
        }
        result.emplace(name, std::pair{first, std::max(first, last)});
    };
    if (columns)
        for (const auto& name : *columns)
            select(name);
    else
        for (const auto& [name, dtype] : this->columns_)
            select(name);
    return result;
}

Dataset::CoordIterator::CoordIterator(Dataset* owner, Selection selection)
    : owner_(owner), selection_(std::move(selection)) {
    if (!selection_.coords) {
        select_interval({});
    } else if (auto* interval = std::get_if<Interval>(&*selection_.coords)) {
        select_interval(*interval);
    } else {
        // Validate column selection without materializing or decoding samples.
        owner_->index_bounds({}, {}, true, false, selection_.keys);
        auto& coords = std::get<std::vector<Timestamp>>(*selection_.coords);
        std::sort(coords.begin(), coords.end());
        coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
    }
}

void Dataset::CoordIterator::select_interval(const Interval& interval) {
    tracks_.clear();
    for (const auto& [name, bounds] :
         owner_->index_bounds(interval.begin, interval.end, interval.include_begin,
                              interval.include_end, selection_.keys)) {
        if (bounds.first < bounds.second)
            tracks_.push_back({
                .track = owner_->readers_.at(name)->track_index(),
                .column = name,
                .next = bounds.first,
                .count = bounds.second,
            });
    }
}

std::optional<SampleCoord> Dataset::CoordIterator::next_impl() {
    if (owner_->storage_->mode() != container::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    for (;;) {
        TrackCursor* selected = nullptr;
        std::optional<Timestamp> earliest;
        for (auto& cursor : tracks_) {
            if (cursor.next == cursor.count)
                continue;
            const auto coord = owner_->storage_->presentation_time_at(cursor.track, cursor.next);
            if (!earliest || coord < *earliest) {
                earliest = coord;
                selected = &cursor;
            }
        }
        if (selected) {
            ++selected->next;
            return SampleCoord{*earliest, selected->column};
        }
        if (!selection_.coords)
            return std::nullopt;
        const auto* discrete = std::get_if<std::vector<Timestamp>>(&*selection_.coords);
        if (!discrete || next_discrete_ == discrete->size())
            return std::nullopt;
        const auto coord = (*discrete)[next_discrete_++];
        select_interval({coord, coord, true, true});
    }
}

utils::Task<std::optional<SampleCoord>> Dataset::CoordIterator::next() {
    const auto next_state = next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");
    utils::ScopeExit next_lock([next_state] { next_state->active.clear(std::memory_order_release); });
    owner_->begin_operation();
    utils::ScopeExit operation([this] { owner_->finish_operation(); });
    co_return next_impl();
}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    const auto next_state = coords_.next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");
    utils::ScopeExit next_lock([next_state] { next_state->active.clear(std::memory_order_release); });
    auto* owner = coords_.owner_;
    owner->begin_operation();
    utils::ScopeExit operation([owner] { owner->finish_operation(); });
    if (!pending_)
        pending_ = coords_.next_impl();
    if (!pending_)
        co_return std::nullopt;
    auto value = co_await owner->readers_.at(pending_->key)->read(
        pending_->coord, container::MP4Container::SearchMode::Exact);
    if (!value)
        throw std::runtime_error("MPDS sample is missing at its indexed presentation time");
    validate_value(owner->columns_.at(pending_->key), *value);
    auto position = std::exchange(pending_, std::nullopt);
    co_return DatasetSample{position->coord, std::move(position->key), std::move(*value)};
}

Dataset::CoordIterator Dataset::read_coords(Selection selection) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    return CoordIterator(this, std::move(selection));
}

Dataset::AsyncIterator Dataset::read_samples(Selection selection) {
    return AsyncIterator(read_coords(std::move(selection)));
}

void Dataset::initialize(DatasetSpec spec,
                         const std::map<std::string, ColumnCreateOptions>& options,
                         std::optional<DeviceSpec> device, const DatasetCodecRegistry& registry) {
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
            if (!setting.device)
                setting.device = device;
            const auto time_base = setting.time_base.value_or(Timestamp(1, 1'000'000));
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
                .timescale = static_cast<std::uint32_t>(time_base.denominator()),
            });
            this->writers_.emplace(
                name, std::make_unique<container::MP4TrackEncoder>(*this->storage_, track,
                                                                   std::move(encoder), time_base));
        }
        auto document = Object::parse(this->spec_.serialize());
        document["version"] = DatasetVersion{}.to_string();
        this->storage_->set_metadata("mpds_metadata", document.dump());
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
            if (this->userdata_)
                this->storage_->set_metadata("mpds_userdata", this->userdata_->dump());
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
