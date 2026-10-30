#include "mpds/dataset.hpp"
#include "mpds/container/mp4.hpp"
#include "utils/async_event.hpp"
#ifndef __EMSCRIPTEN__
#include "mpds/utils/executor.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <deque>
#include <exception>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace mpds {
using utils::Fraction;

namespace {
struct OperationGuard {
    explicit OperationGuard(std::atomic_flag& flag) : flag(flag) {
        if (flag.test_and_set())
            throw std::logic_error("concurrent Dataset operations are not supported");
    }

    ~OperationGuard() {
        flag.clear();
    }

    std::atomic_flag& flag;
};

bool video(const FeatureInfo& feature) {
    return feature.type.starts_with("video/");
}

utils::Task<void> observe_flush(utils::Task<void> task,
                                std::shared_ptr<utils::AsyncEvent> changed) {
    try {
        co_await task;
    } catch (...) {
        changed->signal();
        throw;
    }
    changed->signal();
}

} // namespace

struct Dataset::Impl {
    struct Outputs {
        std::deque<std::pair<av::EncodedVideoChunk, av::EncodedVideoChunkMetadata>> chunks;
        std::deque<av::VideoFrame> frames;
        std::exception_ptr error;
        std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    };

    struct Reader {
        std::size_t next = 0;
        bool initialized = false;
        std::optional<Timestamp> last_pts;
        std::optional<Image> last_frame;
        std::map<Timestamp, Image> future;
        std::unique_ptr<utils::Task<void>> flush;
        std::shared_ptr<std::atomic<bool>> interrupted = std::make_shared<std::atomic<bool>>(false);
    };
#ifndef __EMSCRIPTEN__
    std::shared_ptr<utils::SerialExecutor> owned_executor;
#endif
    utils::Schedule executor;
    std::shared_ptr<av::MP4Container> storage;
    av::MP4Container::Mode mode;
    VideoEncoderFactory encoder_factory;
    VideoDecoderFactory decoder_factory;
    std::atomic_flag active = ATOMIC_FLAG_INIT;
    std::optional<Metadata> document;
    std::vector<FeatureInfo> features;
    std::unordered_map<std::string, av::TrackIndex> columns;
    std::unordered_map<std::string, std::unique_ptr<av::VideoEncoder>> encoders;
    std::unordered_map<std::string, std::unique_ptr<av::VideoDecoder>> decoders;
    std::unordered_map<std::string, std::shared_ptr<Outputs>> outputs;
    std::unordered_map<std::string, Reader> readers;
    std::unordered_map<std::string, Timestamp> last_written;
    std::unordered_set<std::string> pending_configuration;
    std::unordered_map<std::string, av::VideoDecoderConfig> encoder_descriptions;
    bool closed = false, writer_failed = false;

    Impl(std::shared_ptr<utils::FileIO> file, av::MP4Container::Mode mode, utils::Schedule schedule,
         VideoEncoderFactory encoder, VideoDecoderFactory decoder)
        : Impl(std::make_shared<av::MP4Container>(std::move(file), mode), std::move(schedule),
               std::move(encoder), std::move(decoder)) {}

    Impl(std::shared_ptr<av::MP4Container> container, utils::Schedule schedule,
         VideoEncoderFactory encoder, VideoDecoderFactory decoder)
        : executor(std::move(schedule)), storage(std::move(container)), mode(storage->mode()),
          encoder_factory(std::move(encoder)), decoder_factory(std::move(decoder)) {
        if (!executor) {
#ifndef __EMSCRIPTEN__
            owned_executor = std::make_shared<utils::SerialExecutor>();
            executor = owned_executor->schedule();
#else
            throw std::invalid_argument("WASM Dataset requires a serial executor");
#endif
        }
        // Callback queues and file operations share this serial dispatcher.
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

    void check_error(const std::string& name) {
        if (auto found = outputs.find(name); found != outputs.end() && found->second->error)
            std::rethrow_exception(found->second->error);
    }

    av::VideoEncoderInit encoder_init(const std::shared_ptr<Outputs>& queue) {
        std::weak_ptr<Outputs> weak = queue;
        return {executor,
                [weak](av::EncodedVideoChunk chunk, av::EncodedVideoChunkMetadata metadata) {
                    if (auto queue = weak.lock()) {
                        queue->chunks.emplace_back(std::move(chunk), std::move(metadata));
                        queue->changed->signal();
                    }
                },
                [weak](std::exception_ptr error) {
                    if (auto queue = weak.lock()) {
                        queue->error = error;
                        queue->changed->signal();
                    }
                }};
    }

    av::VideoDecoderInit decoder_init(const std::shared_ptr<Outputs>& queue) {
        std::weak_ptr<Outputs> weak = queue;
        return {executor,
                [weak](av::VideoFrame frame) {
                    if (auto queue = weak.lock()) {
                        queue->frames.push_back(std::move(frame));
                        queue->changed->signal();
                    }
                },
                [weak](std::exception_ptr error) {
                    if (auto queue = weak.lock()) {
                        queue->error = error;
                        queue->changed->signal();
                    }
                }};
    }

    void install(Metadata metadata, bool creating) {
        const auto parsed = metadata.features();
        std::vector<Fraction> clocks;
        for (const auto& feature : parsed)
            clocks.push_back(feature.time_base);
        if (creating)
            av::MP4Container::validate_timebases(clocks);
        // Resolve factories and clocks before reserving any persistent tracks.
        for (const auto& feature : parsed) {
            if (feature.index >= UINT32_MAX)
                throw std::invalid_argument("MPDS stream key exceeds MP4 track ID range");
            if (!creating && !storage->track_for_stream_key(feature.index))
                throw std::invalid_argument("MPDS feature stream key not found: " + feature.name);
            if (!video(feature))
                continue;
            auto queue = std::make_shared<Outputs>();
            if (creating) {
                auto encoder =
                    encoder_factory ? encoder_factory(feature, encoder_init(queue)) : nullptr;
                if (!encoder || encoder->state() != av::CodecState::Configured)
                    throw std::invalid_argument("feature requires a configured video encoder: " +
                                                feature.name);
                encoders.emplace(feature.name, std::move(encoder));
            } else if (decoder_factory) {
                auto decoder = decoder_factory(feature, decoder_init(queue));
                if (!decoder)
                    throw std::invalid_argument("decoder factory returned null");
                decoders.emplace(feature.name, std::move(decoder));
            }
            outputs.emplace(feature.name, std::move(queue));
        }
        for (const auto& feature : parsed) {
            av::TrackIndex index;
            if (creating) {
                index = storage->reserve_track(video(feature) ? av::MP4Container::MediaKind::Video
                                                              : av::MP4Container::MediaKind::Data,
                                               feature.time_base,
                                               static_cast<std::uint32_t>(feature.index + 1));
                if (video(feature))
                    pending_configuration.emplace(feature.name);
                else
                    storage->configure_track(
                        index, {av::CodecId::Data, {}, av::BitstreamFormat::Opaque, 0, 0});
            } else
                index = *storage->track_for_stream_key(feature.index);
            columns.emplace(feature.name, index);
        }
        features = parsed;
        document = std::move(metadata);
    }

    void write_outputs(const std::string& name) {
        check_error(name);
        auto& queue = outputs.at(name)->chunks;
        while (!queue.empty()) {
            auto& [chunk, metadata] = queue.front();
            std::optional<av::CodecParameters> parameters;
            if (metadata.decoder_config) {
                auto previous = encoder_descriptions.find(name);
                if (previous != encoder_descriptions.end() &&
                    previous->second != *metadata.decoder_config)
                    throw std::runtime_error("encoder changed decoder configuration; MP4 track "
                                             "renegotiation is unsupported");
                encoder_descriptions.insert_or_assign(name, *metadata.decoder_config);
            }
            if (auto description = encoder_descriptions.find(name);
                description != encoder_descriptions.end())
                parameters = av::codec_parameters(description->second);
            if (pending_configuration.contains(name)) {
                if (!parameters)
                    throw std::runtime_error(
                        "encoder omitted decoder configuration on first output");
                storage->configure_track(columns.at(name), *parameters);
                pending_configuration.erase(name);
            }
            storage->write_packet(columns.at(name), chunk, parameters);
            queue.pop_front();
        }
    }
};

Dataset::Dataset(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Dataset::~Dataset() = default;

const std::vector<FeatureInfo>& Dataset::features() const noexcept {
    return impl_->features;
}

const Metadata* Dataset::metadata_document() const noexcept {
    return impl_->document ? &*impl_->document : nullptr;
}

std::unique_ptr<Dataset> Dataset::create(const std::filesystem::path& path, Metadata schema,
                                         utils::Schedule executor, VideoEncoderFactory factory) {
    return create(std::make_shared<utils::DiskFile>(path, utils::DiskFile::Mode::Create),
                  std::move(schema), std::move(executor), std::move(factory));
}

std::unique_ptr<Dataset> Dataset::create(std::shared_ptr<utils::FileIO> file, Metadata schema,
                                         utils::Schedule executor, VideoEncoderFactory factory) {
    if (!file)
        throw std::invalid_argument("Dataset requires a non-null FileIO");
    auto dataset = std::unique_ptr<Dataset>(new Dataset(
        std::make_unique<Impl>(std::move(file), av::MP4Container::Mode::Write, std::move(executor),
                               std::move(factory), VideoDecoderFactory{})));
    dataset->initialize(std::move(schema)).get();
    return dataset;
}

std::unique_ptr<Dataset> Dataset::open(const std::filesystem::path& path, utils::Schedule executor,
                                       VideoDecoderFactory factory) {
    return open(std::make_shared<utils::DiskFile>(path), std::move(executor), std::move(factory));
}

std::unique_ptr<Dataset> Dataset::open(std::shared_ptr<utils::FileIO> file,
                                       utils::Schedule executor, VideoDecoderFactory factory) {
    if (!file)
        throw std::invalid_argument("Dataset requires a non-null FileIO");
    auto dataset = std::unique_ptr<Dataset>(new Dataset(
        std::make_unique<Impl>(std::move(file), av::MP4Container::Mode::Read, std::move(executor),
                               VideoEncoderFactory{}, std::move(factory))));
    auto raw = dataset->impl_->storage->metadata("mpds_metadata");
    if (!raw)
        throw std::invalid_argument("file is not an MPDS dataset");
    dataset->impl_->install(Metadata::parse(*raw), false);
    return dataset;
}

utils::Task<void> Dataset::write(Timestamp timestamp, Row values) {
    auto& s = *impl_;
    co_await utils::schedule_on(s.executor);
    OperationGuard guard(s.active);
    if (s.closed || s.writer_failed || s.mode != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    // Preflight the complete row before any codec or storage side effect.
    for (const auto& [name, value] : values) {
        if (!s.columns.contains(name))
            throw std::out_of_range("unknown feature: " + name);
        if (auto last = s.last_written.find(name);
            last != s.last_written.end() && timestamp <= last->second)
            throw std::invalid_argument("MPDS feature timestamps must be strictly increasing");
        s.storage->validate_timestamp(s.columns.at(name), timestamp);
        if (s.encoders.contains(name)) {
            if (!std::holds_alternative<Image>(value))
                throw std::invalid_argument("video features require an Image");
            s.check_error(name);
        } else if (!std::holds_alternative<Bytes>(value)) {
            throw std::invalid_argument("opaque features require Bytes");
        }
    }
    try {
        for (auto& [name, value] : values) {
            if (auto encoder = s.encoders.find(name); encoder != s.encoders.end()) {
                encoder->second->encode(
                    {std::move(std::get<Image>(value)), timestamp, std::nullopt});
                s.write_outputs(name);
            } else {
                av::EncodedVideoChunk chunk{std::move(std::get<Bytes>(value)), timestamp,
                                            std::nullopt, av::EncodedVideoChunkType::Key,
                                            timestamp};
                s.storage->write_packet(s.columns.at(name), chunk, std::nullopt);
            }
            s.last_written[name] = timestamp;
        }
    } catch (...) {
        s.writer_failed = true;
        throw;
    }
}

utils::Task<Row> Dataset::read(Timestamp timestamp, ReadMode mode) {
    return read_impl(timestamp, {}, mode);
}

utils::Task<Row> Dataset::read(Timestamp timestamp, std::span<const std::string> names,
                               ReadMode mode) {
    return read_impl(timestamp, {names.begin(), names.end()}, mode, false, false);
}

utils::Task<Row> Dataset::read_impl(Timestamp timestamp, std::vector<std::string> names,
                                    ReadMode mode, bool nested, bool all_features) {
    auto& s = *impl_;
    if (!nested)
        co_await utils::schedule_on(s.executor);
    std::optional<OperationGuard> guard;
    if (!nested)
        guard.emplace(s.active);
    if (s.closed || s.mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    for (const auto& name : names)
        if (!s.columns.contains(name))
            throw std::out_of_range("unknown feature: " + name);
    Row result;
    for (const auto& feature : s.features) {
        const auto& name = feature.name;
        if (!all_features && std::find(names.begin(), names.end(), name) == names.end())
            continue;
        const auto index = s.columns.at(name);
        const auto target = s.storage->find_sample_index(
            index, timestamp,
            mode == ReadMode::Exact ? av::MP4Container::SearchMode::Exact
                                    : av::MP4Container::SearchMode::Before);
        if (!target)
            continue;
        if (!video(feature)) {
            result.emplace(name, s.storage->read_sample(index, *target).payload);
            continue;
        }
        if (!s.decoders.contains(name))
            throw std::logic_error("missing decoder: " + name);
        if (s.decoders.at(name)->state() == av::CodecState::Closed) {
            auto& queue = *s.outputs.at(name);
            s.readers[name].flush.reset();
            s.readers[name] = {};
            s.decoders.at(name)->close();
            queue.frames.clear();
            queue.error = {};
            auto replacement = s.decoder_factory(feature, s.decoder_init(s.outputs.at(name)));
            if (!replacement)
                throw std::runtime_error("decoder factory returned null during recovery");
            s.decoders.at(name) = std::move(replacement);
        }
        auto& decoder = *s.decoders.at(name);
        auto& reader = s.readers[name];
        auto& queue = *s.outputs.at(name);
        const auto target_pts = s.storage->presentation_time(index, *target);

        struct ReadProgress {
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
                queue.frames.clear();
                queue.error = {};
                decoder.configure(av::decoder_config(s.storage->codec_parameters(index)));
                reader.next = *sync;
                reader.initialized = true;
            }
            decoder.set_output_timestamp_threshold(target_pts);
            auto accept = [&](Image image) {
                reader.last_frame = std::move(image);
                reader.last_pts = target_pts;
                reader.future.erase(reader.future.begin(), reader.future.lower_bound(target_pts));
                reader.future.erase(target_pts);
            };
            if (reader.last_pts != target_pts) {
                if (auto cached = reader.future.find(target_pts); cached != reader.future.end()) {
                    accept(std::move(cached->second));
                } else {
                    while (reader.last_pts != target_pts) {
                        const auto observed = queue.changed->version();
                        s.check_error(name);
                        while (!queue.frames.empty()) {
                            auto frame = std::move(queue.frames.front());
                            queue.frames.pop_front();
                            if (frame.timestamp == target_pts) {
                                accept(std::move(frame).into_image());
                                break;
                            }
                            if (frame.timestamp > target_pts)
                                reader.future.try_emplace(frame.timestamp,
                                                          std::move(frame).into_image());
                        }
                        if (reader.last_pts == target_pts)
                            break;
                        if (reader.flush && reader.flush->ready()) {
                            reader.flush->get();
                            throw std::runtime_error(
                                "decoder did not produce requested MPDS sample");
                        }
                        if (reader.next < s.storage->count(index)) {
                            decoder.decode(s.storage->read_packet(
                                index, reader.next, s.storage->codec_parameters(index)));
                            ++reader.next;
                            co_await utils::schedule_on(s.executor);
                        } else if (!reader.flush) {
                            reader.flush = std::make_unique<utils::Task<void>>(
                                observe_flush(decoder.flush(), queue.changed));
                            reader.flush->start();
                        } else {
                            co_await queue.changed->wait(observed, s.executor);
                        }
                    }
                }
            }
            if (reader.last_frame)
                result.emplace(name, *reader.last_frame);
            progress.complete = true;
        } catch (...) {
            reader.flush.reset();
            reader = {};
            queue.frames.clear();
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

Dataset::AsyncIterator::AsyncIterator(Dataset* owner, Timestamp begin, Timestamp end,
                                      Timestamp step, std::span<const std::string> features,
                                      ReadMode mode, bool all_features)
    : owner_(owner), features_(features.begin(), features.end()), mode_(mode),
      all_features_(all_features), current_(begin), end_(end), step_(step) {}

utils::Task<std::optional<Row>> Dataset::AsyncIterator::next() {
    if (current_ >= end_)
        co_return std::nullopt;
    Row row;
    if (all_features_)
        row = co_await owner_->read(current_, mode_);
    else
        row = co_await owner_->read(current_, features_, mode_);
    // Only advance after a successful read. Cancellation or errors must not
    // silently skip a timestamp.
    // Rational addition may exceed Fraction's representable range; in that
    // case the iterator is necessarily exhausted before its end coordinate.
    try {
        auto next = current_ + step_;
        current_ = next < end_ ? next : end_;
    } catch (const std::overflow_error&) {
        current_ = end_;
    }
    co_return std::optional<Row>{std::move(row)};
}

Dataset::AsyncIterator Dataset::read_range(Timestamp begin, Timestamp end, Timestamp step,
                                           ReadMode mode) {
    if (step <= Fraction{})
        throw std::invalid_argument("range step must be positive");
    if (impl_->closed || impl_->mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    return AsyncIterator(this, begin, end, step, {}, mode, true);
}

Dataset::AsyncIterator Dataset::read_range(Timestamp begin, Timestamp end, Timestamp step,
                                           std::span<const std::string> features, ReadMode mode) {
    if (step <= Fraction{})
        throw std::invalid_argument("range step must be positive");
    if (impl_->closed || impl_->mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    return AsyncIterator(this, begin, end, step, features, mode, false);
}

Dataset::SampleIterator::SampleIterator(Dataset* owner, std::vector<Timestamp> timestamps,
                                        std::span<const std::string> features)
    : owner_(owner), timestamps_(std::move(timestamps)),
      features_(features.begin(), features.end()) {}

utils::Task<std::optional<std::pair<Timestamp, Row>>> Dataset::SampleIterator::next() {
    if (next_ == timestamps_.size())
        co_return std::nullopt;
    auto time = timestamps_[next_];
    auto row = co_await owner_->read(time, features_, ReadMode::Exact);
    ++next_;
    co_return std::pair<Timestamp, Row>{time, std::move(row)};
}

Dataset::SampleIterator Dataset::iterate(std::optional<Timestamp> begin,
                                         std::optional<Timestamp> end) {
    std::vector<std::string> names;
    for (const auto& [name, index] : impl_->columns)
        names.push_back(name);
    return iterate(begin, end, names);
}

Dataset::SampleIterator Dataset::iterate(std::optional<Timestamp> begin,
                                         std::optional<Timestamp> end,
                                         std::span<const std::string> features) {
    if (impl_->closed || impl_->mode != av::MP4Container::Mode::Read)
        throw std::logic_error("dataset is not readable");
    std::vector<std::string> selected(features.begin(), features.end());
    std::vector<Timestamp> timestamps;
    for (const auto& name : selected) {
        auto it = impl_->columns.find(name);
        if (it == impl_->columns.end())
            throw std::out_of_range("unknown feature: " + name);
        for (auto exact : impl_->storage->presentation_times(it->second)) {
            if ((!begin || exact >= *begin) && (!end || exact < *end))
                timestamps.push_back(exact);
        }
    }
    std::sort(timestamps.begin(), timestamps.end());
    timestamps.erase(std::unique(timestamps.begin(), timestamps.end()), timestamps.end());
    return SampleIterator(this, std::move(timestamps), selected);
}

utils::Task<std::vector<Row>> Dataset::read_batch(std::span<const Timestamp> timestamps,
                                                  ReadMode mode) {
    return read_batch_impl({timestamps.begin(), timestamps.end()}, {}, mode, true);
}

utils::Task<std::vector<Row>> Dataset::read_batch(std::span<const Timestamp> timestamps,
                                                  std::span<const std::string> features,
                                                  ReadMode mode) {
    return read_batch_impl({timestamps.begin(), timestamps.end()},
                           {features.begin(), features.end()}, mode, false);
}

utils::Task<std::vector<Row>> Dataset::read_batch_impl(std::vector<Timestamp> timestamps,
                                                       std::vector<std::string> features,
                                                       ReadMode mode, bool all_features) {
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
            cached = co_await read_impl(timestamps[i], features, mode, true, all_features);
            previous = timestamps[i];
        }
        result[i] = cached;
    }
    co_return result;
}

utils::Task<std::optional<std::string>> Dataset::metadata() {
    auto& s = *impl_;
    co_await utils::schedule_on(s.executor);
    OperationGuard guard(s.active);
    if (s.closed)
        throw std::logic_error("dataset is closed");
    co_return s.storage->metadata("mpds_metadata");
}

utils::Task<void> Dataset::initialize(Metadata metadata) {
    auto& s = *impl_;
    co_await utils::schedule_on(s.executor);
    OperationGuard guard(s.active);
    if (s.closed || s.writer_failed || s.mode != av::MP4Container::Mode::Write)
        throw std::logic_error("dataset is not writable");
    if (s.document || !s.storage->tracks().empty())
        throw std::logic_error("MPDS metadata is already configured");
    const auto resolved = Metadata::parse(metadata.serialize());
    try {
        s.install(resolved, true);
        s.storage->set_metadata("mpds_metadata", resolved.serialize());
    } catch (...) {
        if (!s.storage->tracks().empty())
            s.writer_failed = true;
        s.encoders.clear();
        s.outputs.clear();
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
            for (auto& [name, encoder] : s.encoders) {
                co_await encoder->flush();
                s.write_outputs(name);
            }
            if (!s.pending_configuration.empty())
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
