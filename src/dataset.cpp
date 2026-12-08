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
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mpds {
using utils::Fraction;

namespace {

void require_supported_index(const DatasetSpec& spec) {
    const auto type = std::get<ScalarSpec>(spec.index).type;
    if (type != DataType::Fraction)
        throw UnsupportedError("MPDS Dataset index type is not implemented: " +
                               std::string(data_type_name(type)));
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

namespace {
namespace legacy {

struct V1ColumnInfo {
    std::size_t track_index;
    std::optional<std::string> codec_uri;
};

std::map<std::string, V1ColumnInfo> _resolve_v1_column_info(const Object& fields) {
    std::map<std::string, V1ColumnInfo> result;
    std::unordered_set<std::size_t> assigned;
    for (const auto& entry : fields.at("features").items()) {
        const auto& feature = entry.value();
        const auto& value = feature.at("index");
        if (!value.is_number_integer() ||
            (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
            throw std::invalid_argument("legacy MPDS track index must be a nonnegative integer");
        const auto index = value.get<std::uint64_t>();
        if (index > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("legacy MPDS track index is out of range");
        if (!assigned.insert(static_cast<std::size_t>(index)).second)
            throw std::invalid_argument("multiple legacy MPDS features reference one track");
        const auto type = feature.at("type").get<std::string>();
        V1ColumnInfo setting{.track_index = static_cast<std::size_t>(index)};
        if (type == "application/json")
            setting.codec_uri = "urn:ietf:rfc:8259";
        else if (type == "application/vnd.mpds.arraycodec")
            setting.codec_uri = "urn:mpds:arraycodec";
        else if (type == "application/x-npy")
            setting.codec_uri = "urn:mpds:npy:v1";
        result.emplace(entry.key(), std::move(setting));
    }
    return result;
}

void _open_v1(const DatasetSpec& spec, const OpenOptions& options, auto&& open_column) {
    const auto bindings = _resolve_v1_column_info(*spec.raw_fields);
    for (const auto& [name, setting] : options.column_options)
        if (!spec.columns.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);

    for (const auto& [name, dtype] : spec.columns) {
        const auto& binding = bindings.at(name);
        std::optional<codecs::CodecConfig> config;
        if (binding.codec_uri)
            config = codecs::DataConfig{.codec_uri = *binding.codec_uri};
        open_column(name, dtype, binding.track_index, std::move(config));
    }
}

} // namespace legacy
} // namespace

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
    options.spec.validate();
    require_supported_index(options.spec);
    for (const auto& [name, setting] : options.column_options)
        if (!options.spec.columns.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    auto spec = std::move(options.spec);
    if (spec.version.major == 1)
        spec.version = DatasetVersion{};
    spec.raw_fields.reset();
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
    auto dataset = std::unique_ptr<Dataset>(new Dataset());
    dataset->storage_ = std::make_unique<container::MP4Container>(
        std::move(file), container::MP4Container::Mode::Read);
    auto raw = dataset->storage_->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    dataset->spec_ = DatasetSpec::parse(Object::parse(*raw));
    require_supported_index(dataset->spec_);
    if (auto userdata = dataset->storage_->metadata("mpds_userdata"))
        dataset->userdata_ = Object::parse(*userdata);
    const auto registry =
        options.codec_registry ? options.codec_registry : DatasetCodecRegistry::defaults();
    if (dataset->spec_.version.major == 1) {
        legacy::_open_v1(dataset->spec_, options,
                         [&](const std::string& name, const DataSpec& dtype, std::size_t track,
                             std::optional<codecs::CodecConfig> config) {
                             dataset->open_column(name, dtype, track, options, registry,
                                                  std::move(config));
                         });
    } else
        dataset->_open_v2(dataset->spec_, options, registry);
    co_return dataset;
}

utils::Task<void> Dataset::write_sample(DatasetSample sample) {
    return this->write_sample(sample.coord, std::move(sample.key), std::move(sample.value));
}

utils::Task<void> Dataset::write_sample(std::optional<Timestamp> coord, std::string key, Value input) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    if (this->writer_failed_ || this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    const auto writer = this->writers_.find(key);
    if (writer == this->writers_.end())
        throw std::out_of_range("unknown column: " + key);
    const auto& type = this->spec_.columns.at(key);
    auto value = cast_value(data_type(type), std::move(input));
    validate_value(type, value);
    co_await writer->second->write(coord, std::move(value));
}

Dataset::CoordIterator::CoordIterator(Dataset* owner, Selection selection)
    : owner_(owner), selection_(std::move(selection)) {
    if (owner_->storage_->mode() != container::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");

    std::vector<std::string> keys;
    if (selection_.keys)
        keys = std::move(*selection_.keys);
    if (!selection_.keys) {
        keys.reserve(owner_->spec_.columns.size());
        for (const auto& [name, spec] : owner_->spec_.columns)
            keys.push_back(name);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const auto* interval = selection_.coords
        ? std::get_if<Interval>(&*selection_.coords) : nullptr;
    if (selection_.coords) {
        if (auto* discrete = std::get_if<std::vector<Timestamp>>(&*selection_.coords)) {
            std::sort(discrete->begin(), discrete->end());
            discrete->erase(std::unique(discrete->begin(), discrete->end()), discrete->end());
        }
    }
    tracks_.reserve(keys.size());
    for (const auto& name : keys) {
        const auto it = owner_->readers_.find(name);
        if (it == owner_->readers_.end())
            throw std::out_of_range("unknown column: " + name);
        const auto track = it->second->track_index();
        const auto count = owner_->storage_->count_samples(track);
        std::size_t first = 0;
        std::size_t last = count;
        if (interval) {
            const auto& [begin, end, include_begin, include_end] = *interval;
            if (begin && end && (*end < *begin ||
                                 (*begin == *end && (!include_begin || !include_end)))) {
                last = 0;
            } else {
                if (begin)
                    first = owner_->storage_->presentation_index_bound(track, *begin, !include_begin);
                if (end)
                    last = owner_->storage_->presentation_index_bound(track, *end, include_end, first);
            }
        }
        if (first >= last)
            continue;
        tracks_.push_back({
            .track = track,
            .column = name,
            .decoder = it->second.get(),
            .spec = &owner_->spec_.columns.at(name),
            .next = first,
            .count = last,
        });
        refresh(tracks_.back());
    }
}

void Dataset::CoordIterator::refresh(TrackCursor& cursor) {
    cursor.head.reset();
    const auto* discrete = selection_.coords
        ? std::get_if<std::vector<Timestamp>>(&*selection_.coords) : nullptr;
    while (cursor.next < cursor.count) {
        if (discrete && cursor.next_discrete == discrete->size())
            return;
        auto head = owner_->storage_->presentation_sample_at(cursor.track, cursor.next);
        if (!discrete) {
            cursor.head = head;
            return;
        }
        // Both lists are sorted; skip unmatched prefixes without revisiting them.
        auto wanted = discrete->begin() + cursor.next_discrete;
        if (*wanted < head.first) {
            wanted = std::lower_bound(wanted + 1, discrete->end(), head.first);
            cursor.next_discrete = wanted - discrete->begin();
        }
        if (wanted == discrete->end())
            return;
        if (*wanted == head.first) {
            cursor.head = head;
            return;
        }
        cursor.next = owner_->storage_->presentation_index_bound(
            cursor.track, *wanted, false, cursor.next + 1);
    }
}

Dataset::CoordIterator::TrackCursor* Dataset::CoordIterator::next_impl() {
    TrackCursor* selected = nullptr;
    for (auto& cursor : tracks_)
        if (cursor.head && (!selected || cursor.head->first < selected->head->first))
            selected = &cursor;
    return selected;
}

void Dataset::CoordIterator::advance(TrackCursor& cursor) {
    ++cursor.next;
    refresh(cursor);
}

utils::Task<std::optional<SampleCoord>> Dataset::CoordIterator::next() {
    const auto next_state = next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");
    utils::ScopeExit next_lock([next_state] { next_state->active.clear(std::memory_order_release); });
    owner_->begin_operation();
    utils::ScopeExit operation([this] { owner_->finish_operation(); });
    auto* cursor = next_impl();
    if (!cursor)
        co_return std::nullopt;
    SampleCoord result{cursor->head->first, cursor->column};
    advance(*cursor);
    co_return result;
}

utils::Task<std::optional<DatasetSample>> Dataset::AsyncIterator::next() {
    const auto next_state = coords_.next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");
    utils::ScopeExit next_lock([next_state] { next_state->active.clear(std::memory_order_release); });
    auto* owner = coords_.owner_;
    owner->begin_operation();
    utils::ScopeExit operation([owner] { owner->finish_operation(); });
    auto* cursor = coords_.next_impl();
    if (!cursor)
        co_return std::nullopt;
    auto value = co_await cursor->decoder->read(cursor->head->second);
    validate_value(*cursor->spec, value);
    DatasetSample result{cursor->head->first, cursor->column, std::move(value)};
    // Commit the cursor only after successful decoding; cancellation leaves
    // the selected physical sample available for the next call.
    coords_.advance(*cursor);
    co_return result;
}

Dataset::CoordIterator Dataset::read_coords(Selection selection) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    return CoordIterator(this, std::move(selection));
}

Dataset::AsyncIterator Dataset::read_samples(Selection selection) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    return AsyncIterator(CoordIterator(this, std::move(selection)));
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
        this->spec_ = std::move(spec);
        for (const auto& [name, dtype] : this->spec_.columns) {
            const auto found = options.find(name);
            ColumnCreateOptions setting{};
            if (found != options.end()) {
                const auto& [column_name, column_options] = *found;
                setting = column_options;
            }
            if (!setting.device)
                setting.device = device;
            auto encoder = registry.make_encoder(dtype, setting);
            this->writers_.emplace(
                name, std::make_unique<container::MP4TrackEncoder>(
                          *this->storage_, name, std::move(encoder), setting.time_base,
                          setting.time_rounding));
        }
        this->storage_->set_metadata("mpds_metadata", this->spec_.serialize().dump());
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
