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
#include <condition_variable>
#include <deque>
#include <thread>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif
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

// Native codecs may perform synchronous work before their first suspension.
// Dispatch independent video reads on a shared bounded executor rather than
// creating one thread (or a long-lived producer) per column.
const utils::Schedule& read_schedule() {
#ifdef __EMSCRIPTEN__
    static const utils::Schedule schedule = [](std::function<void()> callback) {
        emscripten_async_call(
            [](void* data) {
                std::unique_ptr<std::function<void()>> work(
                    static_cast<std::function<void()>*>(data));
                (*work)();
            },
            new std::function<void()>(std::move(callback)), 0);
    };
#else
    class Executor {
      public:
        Executor() {
            const auto count = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
            try {
                for (unsigned i = 0; i < count; ++i)
                    workers_.emplace_back([this] { run(); });
            } catch (...) {
                stop();
                throw;
            }
        }
        ~Executor() { stop(); }

        void push(std::function<void()> work) {
            {
                std::lock_guard lock(mutex_);
                work_.push_back(std::move(work));
            }
            changed_.notify_one();
        }

      private:
        void stop() {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            changed_.notify_all();
            for (auto& worker : workers_)
                worker.join();
        }

        void run() {
            for (;;) {
                std::function<void()> work;
                {
                    std::unique_lock lock(mutex_);
                    changed_.wait(lock, [this] { return stopping_ || !work_.empty(); });
                    if (work_.empty())
                        return;
                    work = std::move(work_.front());
                    work_.pop_front();
                }
                work();
            }
        }

        std::mutex mutex_;
        std::condition_variable changed_;
        bool stopping_ = false;
        std::deque<std::function<void()>> work_;
        std::vector<std::thread> workers_;
    };
    static Executor executor;
    static const utils::Schedule schedule = [](std::function<void()> work) {
        executor.push(std::move(work));
    };
#endif
    return schedule;
}

void require_supported_index(const DatasetSpec& spec) {
    const auto type = std::get<ScalarSpec>(spec.index).type;
    if (type != DataType::Fraction)
        throw UnsupportedError("MPDS Dataset index type is not implemented: " +
                               std::string(data_type_name(type)));
}

void require_creatable_spec(const DatasetSpec& spec) {
    if (spec.version.major != 2)
        throw UnsupportedError("MPDS Dataset creation requires a v2 schema, got: " +
                               std::string(spec.version));
    spec.validate();
    require_supported_index(spec);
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

void Dataset::begin_operation() {
    std::lock_guard lock(this->state_mutex_);
    if (this->closing_ || this->closed_)
        throw std::logic_error("Dataset is closing or closed");
    ++this->active_operations_;
}

void Dataset::finish_operation(bool deferred) {
    std::shared_ptr<utils::AsyncEvent> changed;
    {
        std::lock_guard lock(this->state_mutex_);
        if (this->active_operations_ == 0)
            std::terminate();
        if (--this->active_operations_ == 0)
            changed = this->state_changed_;
    }
    if (changed) {
        if (deferred)
            read_schedule()([changed] { changed->signal(); });
        else
            changed->signal();
    }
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
    require_creatable_spec(options.spec);
    auto file = std::make_shared<utils::DiskFile>(path, utils::DiskFile::Mode::Create);
    return create(std::move(file), std::move(options));
}

utils::Task<std::unique_ptr<Dataset>> Dataset::create(std::shared_ptr<utils::FileIO> file,
                                                      CreateOptions options) {
    require_creatable_spec(options.spec);
    for (const auto& [name, setting] : options.column_options)
        if (!options.spec.columns.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    auto spec = std::move(options.spec);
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

struct Dataset::SampleIterator::CompletionQueue {
    struct Completion {
        std::size_t column;
        std::variant<Value, std::exception_ptr> result;
    };

    std::mutex mutex;
    std::deque<Completion> ready;
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();

    void push(Completion completion) {
        {
            std::lock_guard lock(mutex);
            ready.push_back(std::move(completion));
        }
        changed->signal();
    }

    std::optional<Completion> pop() {
        std::lock_guard lock(mutex);
        if (ready.empty())
            return std::nullopt;
        auto result = std::move(ready.front());
        ready.pop_front();
        return result;
    }
};

struct Dataset::SampleIterator::PendingReads {
    explicit PendingReads(std::size_t columns) : reads(columns) {}

    std::shared_ptr<CompletionQueue> completed = std::make_shared<CompletionQueue>();
    std::vector<std::unique_ptr<utils::Task<void>>> reads;
};

Dataset::~Dataset() {
    // No next() may be active when the Dataset is destroyed. Prefetched
    // reads, however, can outlive a next() call. Cancel them before releasing
    // their decoder and container.
    for (auto& pending : pending_reads_)
        if (auto state = pending.lock())
            state->reads.clear();
}

Dataset::SampleIterator::SampleIterator(CoordIterator coords)
    : coords_(std::move(coords)) {
    if (coords_.tracks_.size() > 1) {
        pending_ = std::make_shared<PendingReads>(coords_.tracks_.size());
        std::lock_guard lock(coords_.owner_->state_mutex_);
        auto& registry = coords_.owner_->pending_reads_;
        std::erase_if(registry, [](const auto& state) { return state.expired(); });
        registry.push_back(pending_);
    }
}

utils::Task<void> Dataset::SampleIterator::read_one(
    Dataset* owner, std::shared_ptr<CompletionQueue> queue, std::size_t column,
    container::MP4TrackDecoder* decoder, std::size_t index, bool dispatch) {
    // The caller already holds an operation lease. Keep this indexed read
    // alive independently of next(), including while queued for execution.
    {
        std::lock_guard lock(owner->state_mutex_);
        ++owner->active_operations_;
    }
    utils::ScopeExit operation([owner] { owner->finish_operation(true); });
    CompletionQueue::Completion completion{column, std::exception_ptr{}};
    try {
        if (dispatch)
            co_await utils::schedule_on(read_schedule());
        completion.result = co_await decoder->read(index);
    } catch (...) {
        completion.result = std::current_exception();
    }
    queue->push(std::move(completion));
}

utils::Task<std::optional<DatasetSample>> Dataset::SampleIterator::next() {
    const auto next_state = coords_.next_state_;
    if (next_state->active.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent next() calls on one Dataset iterator are not supported");
    utils::ScopeExit next_lock([next_state] { next_state->active.clear(std::memory_order_release); });
    auto* owner = coords_.owner_;
    owner->begin_operation();
    utils::ScopeExit operation([owner] { owner->finish_operation(); });

    // Avoid the queue and worker dispatch entirely for a single column.
    if (coords_.tracks_.size() <= 1) {
        auto* cursor = coords_.next_impl();
        if (!cursor)
            co_return std::nullopt;
        auto value = co_await cursor->decoder->read(cursor->head->second);
        validate_value(*cursor->spec, value);
        DatasetSample result{cursor->head->first, cursor->column, std::move(value)};
        coords_.advance(*cursor);
        co_return result;
    }

    // One outstanding read (including completed but unconsumed reads) per
    // column bounds the queue and preserves each column's presentation order.
    bool active = false;
    for (std::size_t i = 0; i < coords_.tracks_.size(); ++i) {
        const auto& cursor = coords_.tracks_[i];
        auto& read = pending_->reads[i];
        if (!read && cursor.head) {
            read = std::make_unique<utils::Task<void>>(
                read_one(owner, pending_->completed, i, cursor.decoder, cursor.head->second,
                         std::holds_alternative<ImageSpec>(*cursor.spec)));
            read->start();
        }
        active |= bool(read);
    }
    if (!active)
        co_return std::nullopt;

    for (;;) {
        auto& completed = *pending_->completed;
        const auto observed = completed.changed->version();
        if (auto completion = completed.pop()) {
            auto& cursor = coords_.tracks_[completion->column];
            // A completion is published before the read task exits. Destroy
            // it under its own gate before reusing the column's decoder.
            pending_->reads[completion->column].reset();
            if (auto* error = std::get_if<std::exception_ptr>(&completion->result))
                std::rethrow_exception(*error);
            auto value = std::get<Value>(std::move(completion->result));
            validate_value(*cursor.spec, value);
            DatasetSample result{cursor.head->first, cursor.column, std::move(value)};
            coords_.advance(cursor);
            co_return result;
        }
        // Never resume the consumer inline while a producer holds its gate.
        co_await completed.changed->wait(observed, read_schedule());
    }
}

Dataset::CoordIterator Dataset::read_coords(Selection selection) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    return CoordIterator(this, std::move(selection));
}

Dataset::SampleIterator Dataset::read_samples(Selection selection) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    return SampleIterator(CoordIterator(this, std::move(selection)));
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
