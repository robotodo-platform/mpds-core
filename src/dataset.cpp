#include "mpds/dataset.hpp"
#include "mpds/errors.hpp"
#include "container/mp4_track_decoder.hpp"
#include "container/mp4_track_encoder.hpp"
#include "mpds/codecs/data_json.hpp"
#include "mpds/container/mp4.hpp"
#ifdef __EMSCRIPTEN__
#include "mpds/codecs/av_webcodecs.hpp"
#elif defined(MPDS_WITH_GSTREAMER)
#include "mpds/codecs/av_gstreamer.hpp"
#endif
#include "utils/async_event.hpp"
#include "utils/scope_exit.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <jsoncons/json.hpp>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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
codecs::Encoder make_encoder(ColumnCreateOptions options) {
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
        codecs::GStreamerEncoderOptions backend_options;
        backend_options.properties = std::move(options.encoder_options);
        backend_options.device = std::move(options.device);
        // Dataset's pixel_format option controls the raw format selected by
        // the GStreamer pipeline; it is not a GObject plugin property.
        if (auto pixel_format = backend_options.properties.find("pixel_format");
            pixel_format != backend_options.properties.end()) {
            auto& [name, format] = *pixel_format;
            backend_options.pixel_format = std::move(format);
            backend_options.properties.erase(pixel_format);
        }
        return codecs::make_gstreamer_encoder(std::string_view(options.encoder).substr(prefix.size()),
                                          std::move(backend_options));
#else
        throw UnsupportedError("GStreamer is unavailable");
#endif
    }
    constexpr std::string_view web_prefix = "webcodecs:";
    if (options.encoder.starts_with(web_prefix)) {
#ifdef __EMSCRIPTEN__
        if (options.device)
            throw UnsupportedError("WebCodecs does not support explicit device selection");
        return codecs::make_webcodecs_encoder(
            std::string_view(options.encoder).substr(web_prefix.size()),
            std::move(options.encoder_options));
#else
        throw UnsupportedError("WebCodecs is unavailable");
#endif
    }
    throw std::invalid_argument("unknown encoder backend: " + options.encoder);
}

codecs::Decoder make_decoder(ColumnOpenOptions options) {
    if (options.decoder == "json") {
        if (!options.decoder_options.empty() || options.device)
            throw std::invalid_argument(
                "JSON decoder does not support options or device selection");
        return std::make_unique<codecs::JsonDecoder>();
    }

    constexpr std::string_view prefix = "gstreamer:";
    if (options.decoder.starts_with(prefix)) {
#ifdef MPDS_WITH_GSTREAMER
        codecs::GStreamerDecoderOptions backend_options;
        backend_options.properties = std::move(options.decoder_options);
        backend_options.device = std::move(options.device);
        return codecs::make_gstreamer_decoder(std::string_view(options.decoder).substr(prefix.size()),
                                          std::move(backend_options));
#else
        throw UnsupportedError("GStreamer is unavailable");
#endif
    }
    constexpr std::string_view web_prefix = "webcodecs:";
    if (options.decoder.starts_with(web_prefix)) {
#ifdef __EMSCRIPTEN__
        if (options.device)
            throw UnsupportedError("WebCodecs does not support explicit device selection");
        return codecs::make_webcodecs_decoder(
            std::string_view(options.decoder).substr(web_prefix.size()),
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

using Json = jsoncons::ojson;

constexpr std::array scalar_names{
    std::pair{DataType::Bool, "bool"},       std::pair{DataType::Int8, "int8"},
    std::pair{DataType::Int16, "int16"},     std::pair{DataType::Int32, "int32"},
    std::pair{DataType::Int64, "int64"},     std::pair{DataType::UInt8, "uint8"},
    std::pair{DataType::UInt16, "uint16"},   std::pair{DataType::UInt32, "uint32"},
    std::pair{DataType::UInt64, "uint64"},   std::pair{DataType::Float32, "float32"},
    std::pair{DataType::Float64, "float64"}, std::pair{DataType::Fraction, "fraction"},
    std::pair{DataType::String, "string"},   std::pair{DataType::Bytes, "bytes"},
    std::pair{DataType::Object, "object"},
};
constexpr std::array pixel_formats{
    std::pair{PixelFormat::GRAY8, "gray"},
    std::pair{PixelFormat::RGB24, "rgb24"},
    std::pair{PixelFormat::YUV420P, "yuv420p"},
    std::pair{PixelFormat::NV12, "nv12"},
};

template <class E, std::size_t N>
const char* name_of(E value, const std::array<std::pair<E, const char*>, N>& names) {
    for (auto [item, name] : names)
        if (item == value)
            return name;
    throw std::invalid_argument("unknown MPDS datatype");
}

template <class E, std::size_t N>
E from_name(std::string_view value, const std::array<std::pair<E, const char*>, N>& names) {
    for (auto [item, name] : names)
        if (value == name)
            return item;
    throw std::invalid_argument("unknown MPDS datatype: " + std::string(value));
}

const Json& field(const Json& object, const char* key) {
    if (!object.is_object() || !object.contains(key))
        throw std::invalid_argument(std::string("missing MPDS field: ") + key);
    return object.at(key);
}

std::string string_field(const Json& object, const char* key) {
    const auto& value = field(object, key);
    if (!value.is_string())
        throw std::invalid_argument(std::string("invalid MPDS field: ") + key);
    return value.as<std::string>();
}

void size_is(const Json& object, std::size_t size) {
    if (!object.is_object() || object.size() != size)
        throw std::invalid_argument("unexpected MPDS schema field");
}

Json encode_shape(const std::vector<std::size_t>& shape) {
    if (shape.empty())
        throw std::invalid_argument("MPDS shape must not be empty");
    Json result = Json::array();
    for (auto dimension : shape) {
        if (!dimension)
            throw std::invalid_argument("MPDS shape dimensions must be positive");
        result.push_back(static_cast<std::uint64_t>(dimension));
    }
    return result;
}

std::vector<std::size_t> decode_shape(const Json& value) {
    if (!value.is_array())
        throw std::invalid_argument("MPDS shape must be an array");
    std::vector<std::size_t> shape;
    for (const auto& dimension : value.array_range()) {
        if (!dimension.is_int64() && !dimension.is_uint64())
            throw std::invalid_argument("MPDS shape dimensions must be integers");
        if (dimension.is_int64() && dimension.as<std::int64_t>() <= 0)
            throw std::invalid_argument("MPDS shape dimensions must be positive");
        const auto number = dimension.as<std::uint64_t>();
        if (!number || number > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("MPDS shape dimensions must be positive and bounded");
        shape.push_back(static_cast<std::size_t>(number));
    }
    if (shape.empty())
        throw std::invalid_argument("MPDS shape must not be empty");
    return shape;
}

Json encode_dtype(const DType& dtype) {
    Json result = Json::object();
    std::visit(
        [&](const auto& type) {
            using T = std::decay_t<decltype(type)>;
            if constexpr (std::is_same_v<T, DataType>) {
                result["type"] = name_of(type, scalar_names);
            } else if constexpr (std::is_same_v<T, TensorSpec>) {
                // Preserve the V2 on-disk type name for existing datasets.
                result["type"] = "array";
                result["shape"] = encode_shape(type.shape);
                result["dtype"] = name_of(type.dtype, scalar_names);
            } else {
                type.validate();
                result["type"] = "image";
                if (type.shape)
                    result["shape"] = encode_shape(*type.shape);
                if (type.pixel_format)
                    result["pixel_format"] = name_of(*type.pixel_format, pixel_formats);
            }
        },
        dtype);
    return result;
}

DType decode_dtype(const Json& value) {
    const auto name = string_field(value, "type");
    if (name == "image") {
        const auto expected_fields = 1u + static_cast<unsigned>(value.contains("shape")) +
                                     static_cast<unsigned>(value.contains("pixel_format"));
        size_is(value, expected_fields);
        ImageSpec image;
        if (value.contains("shape"))
            image.shape = decode_shape(field(value, "shape"));
        if (value.contains("pixel_format"))
            image.pixel_format = from_name(string_field(value, "pixel_format"), pixel_formats);
        image.validate();
        return image;
    }
    if (name == "array") {
        size_is(value, 3);
        const auto dtype = from_name(string_field(value, "dtype"), scalar_names);
        if (dtype == DataType::Object)
            throw std::invalid_argument("array elements must be primitive scalar types");
        return TensorSpec{.shape = decode_shape(field(value, "shape")), .dtype = dtype};
    }
    size_is(value, 1);
    return from_name(name, scalar_names);
}


} // namespace

void DatasetSpec::validate() const {
    if (this->index != DataType::Fraction)
        throw std::invalid_argument("unsupported MPDS index type");
    for (const auto& [name, dtype] : this->columns) {
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        std::visit(
            [](const auto& type) {
                using T = std::decay_t<decltype(type)>;
                if constexpr (std::is_same_v<T, ImageSpec>) {
                    type.validate();
                } else if constexpr (std::is_same_v<T, TensorSpec>) {
                    if (type.shape.empty() ||
                        std::any_of(type.shape.begin(), type.shape.end(),
                                    [](std::size_t n) { return n == 0; }) ||
                        type.dtype == DataType::Object)
                        throw std::invalid_argument("invalid MPDS array specification");
                } else {
                    (void)name_of(type, scalar_names);
                }
            },
            dtype);
    }
}

std::string DatasetSpec::serialize() const {
    this->validate();
    Json document = Json::object();
    document["version"] = "2.0.0";
    document["index"]["type"] = "fraction";
    document["columns"] = Json::object();
    for (const auto& [name, type] : this->columns)
        document["columns"][name] = encode_dtype(type);
    return document.to_string();
}

DatasetSpec DatasetSpec::parse(std::string_view text) {
    Json document;
    try {
        const std::string json(text);
        document = Json::parse(json);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("invalid MPDS JSON: ") + e.what());
    }
    size_is(document, 3);
    if (string_field(document, "version") != "2.0.0")
        throw std::invalid_argument("unsupported MPDS schema version");
    const auto& index = field(document, "index");
    size_is(index, 1);
    const auto index_name = string_field(index, "type");
    const auto index_dtype = from_name(index_name, scalar_names);
    if (index_dtype != DataType::Fraction)
        throw std::invalid_argument("only fraction indexes are supported");

    const auto& columns = field(document, "columns");
    if (!columns.is_object())
        throw std::invalid_argument("MPDS columns must be an object");
    DatasetSpec spec;
    spec.index = index_dtype;
    for (const auto& column : columns.object_range()) {
        auto name = std::string(column.key());
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        spec.columns.emplace(std::move(name), decode_dtype(column.value()));
    }
    return spec;
}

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
    for (const auto& [name, setting] : options.column_options) {
        const auto entry = options.spec.columns.find(name);
        if (entry == options.spec.columns.end())
            throw std::invalid_argument("unknown MPDS column option: " + name);
        if (setting.timescale && *setting.timescale == 0)
            throw std::invalid_argument("MP4 track timescale must be positive");
    }
    auto spec = std::move(options.spec);
    auto dataset = std::unique_ptr<Dataset>(new Dataset());
    dataset->storage_ =
        std::make_unique<container::MP4Container>(std::move(file), container::MP4Container::Mode::Write);
    dataset->initialize(std::move(spec), options.column_options);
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
    const auto spec = DatasetSpec::parse(*raw);
    for (const auto& [name, setting] : options.column_options)
        if (!spec.columns.contains(name))
            throw std::invalid_argument("unknown MPDS column option: " + name);
    dataset->set_schema(std::move(spec));
    for (const auto& [name, dtype] : dataset->spec_.columns) {
        const auto index = dataset->storage_->find_track_by_title(name);
        if (!index)
            throw std::invalid_argument("MPDS column track missing: " + name);
        const auto found = options.column_options.find(name);
        ColumnOpenOptions setting{};
        if (found != options.column_options.end()) {
            const auto& [column_name, column_options] = *found;
            setting = column_options;
        }
        if (setting.decoder.empty())
            setting.decoder = default_codec(dtype);
        std::optional<PixelFormat> pixel_format;
        if (const auto* image = std::get_if<ImageSpec>(&dtype))
            pixel_format = image->pixel_format;
        auto make_decoder = [setting, pixel_format]() {
            auto decoder = mpds::make_decoder(setting);
            if (pixel_format)
                if (auto* video = std::get_if<std::unique_ptr<codecs::VideoDecoder>>(&decoder))
                    (*video)->set_output_pixel_format(*pixel_format);
            return decoder;
        };
        dataset->readers_.emplace(
            name, std::make_unique<container::MP4TrackDecoder>(
                      *dataset->storage_, *index, std::move(make_decoder)));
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
        const auto entry = this->spec_.columns.find(name);
        if (entry == this->spec_.columns.end())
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
                         const std::map<std::string, ColumnCreateOptions>& options) {
    if (this->closed_ || this->writer_failed_ ||
        this->storage_->mode() != container::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (!this->storage_->tracks().empty())
        throw std::logic_error("MPDS schema is already configured");
    spec.validate();
    try {
        this->set_schema(std::move(spec));
        for (const auto& [name, dtype] : this->spec_.columns) {
            const auto found = options.find(name);
            ColumnCreateOptions setting{};
            if (found != options.end()) {
                const auto& [column_name, column_options] = *found;
                setting = column_options;
            }
            if (setting.encoder.empty())
                setting.encoder = default_codec(dtype);
            // The selected encoder determines storage media kind, not the schema.
            auto encoder = mpds::make_encoder(setting);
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
