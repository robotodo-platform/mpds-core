// SPDX-License-Identifier: Apache-2.0
#include "mp4_track_decoder.hpp"

#include "../utils/async_event.hpp"
#include "../utils/scope_exit.hpp"
#include "mpds/errors.hpp"

#include <algorithm>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace mpds::container {

using codecs::CodecState;
using codecs::VideoConfig;
using codecs::VideoDecoder;
using codecs::VideoFrame;
using codecs::VideoSample;

struct MP4TrackDecoder::Context {
    std::unique_ptr<VideoDecoder> decoder;
    std::string codec_id;
    std::optional<std::size_t> next;
    std::optional<VideoFrame> last;
    std::map<utils::Fraction, std::shared_ptr<const Image>> future;
    std::unique_ptr<utils::Task<void>> flush;
    bool interrupted = false;
};

class MP4TrackDecoder::ContextLease {
  public:
    ContextLease(MP4TrackDecoder& owner, Context& context) : owner_(&owner), context_(&context) {}

    ContextLease(ContextLease&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          context_(std::exchange(other.context_, nullptr)) {}

    ContextLease& operator=(ContextLease&& other) noexcept {
        if (this != &other) {
            this->release();
            this->owner_ = std::exchange(other.owner_, nullptr);
            this->context_ = std::exchange(other.context_, nullptr);
        }
        return *this;
    }

    ContextLease(const ContextLease&) = delete;
    ContextLease& operator=(const ContextLease&) = delete;

    ~ContextLease() {
        this->release();
    }

    Context& get() const {
        return *this->context_;
    }

  private:
    void release() {
        if (this->owner_)
            this->owner_->release_context(std::exchange(this->context_, nullptr));
        this->owner_ = nullptr;
    }

    MP4TrackDecoder* owner_;
    Context* context_;
};

MP4TrackDecoder::MP4TrackDecoder(
    MP4Container& container, TrackIndex track_index,
    std::function<codecs::Decoder(const codecs::CodecConfig&)> make_decoder,
    std::optional<codecs::CodecConfig> config_override)
    : container_(container), track_index_(track_index), make_decoder_(std::move(make_decoder)),
      config_override_(std::move(config_override)), kind_(container.track_kind(track_index)),
      reads_drained_(std::make_shared<utils::AsyncEvent>()) {
    if (!this->make_decoder_)
        throw std::invalid_argument("track decoder requires a decoder factory: track=" +
                                    std::to_string(track_index));
    if (this->config_override_ &&
        ((this->kind_ == MP4Container::TrackKind::Video) !=
         std::holds_alternative<codecs::VideoConfig>(*this->config_override_)))
        throw std::invalid_argument(
            "decoder configuration override does not match track kind: track=" +
            std::to_string(track_index));
    switch (this->kind_) {
    case MP4Container::TrackKind::Video: {
        auto context = this->make_context();
        this->available_.push_back(context.get());
        this->contexts_.push_back(std::move(context));
        break;
    }
    case MP4Container::TrackKind::Data: {
        this->data_available_ = std::make_shared<utils::AsyncEvent>();
        break;
    }
    case MP4Container::TrackKind::Other:
        throw std::invalid_argument("unsupported MP4 track kind: track=" +
                                    std::to_string(track_index));
    }
}

MP4TrackDecoder::~MP4TrackDecoder() {
    std::unique_ptr<codecs::DataDecoder> data_decoder;
    std::vector<std::unique_ptr<Context>> contexts;
    {
        std::lock_guard lock(this->mutex_);
        if (this->active_reads_ != 0 || (this->closing_ && !this->closed_))
            std::terminate();
        this->closed_ = true;
        contexts = std::move(this->contexts_);
        data_decoder = std::move(this->data_decoder_);
        this->available_.clear();
    }
    for (auto& context : contexts)
        if (context->decoder)
            context->decoder->close();
    if (data_decoder)
        data_decoder->close();
}

std::unique_ptr<MP4TrackDecoder::Context> MP4TrackDecoder::make_context() {
    return std::make_unique<Context>();
}

utils::Task<MP4TrackDecoder::ContextLease> MP4TrackDecoder::acquire_context() {
    Context* context;
    {
        std::lock_guard lock(this->mutex_);
        if (!this->available_.empty()) {
            context = this->available_.back();
            this->available_.pop_back();
        } else {
            // Active demand is never throttled by the idle-context cache size.
            auto created = this->make_context();
            context = created.get();
            this->contexts_.push_back(std::move(created));
        }
    }
    co_return ContextLease{*this, *context};
}

void MP4TrackDecoder::release_context(Context* context) {
    std::unique_ptr<Context> evicted;
    {
        std::lock_guard lock(this->mutex_);
        // Once closing starts, leave ownership in contexts_ for close() to
        // destroy after all active reads have drained.
        if (this->closing_ || this->closed_)
            return;

        this->available_.push_back(context);
        if (this->available_.size() > MaxIdleDecoderContexts) {
            // available_ is oldest-to-newest; acquire_context() reuses from
            // the back, so reclaim the least recently used idle context.
            auto* oldest = this->available_.front();
            this->available_.erase(this->available_.begin());
            const auto it = std::find_if(
                this->contexts_.begin(), this->contexts_.end(),
                [oldest](const auto& candidate) { return candidate.get() == oldest; });
            if (it == this->contexts_.end())
                std::terminate();
            evicted = std::move(*it);
            this->contexts_.erase(it);
        }
    }
    if (evicted) {
        // Cancel any outstanding flush continuation before closing the
        // decoder it may still be waiting on.
        evicted->flush.reset();
        if (evicted->decoder)
            evicted->decoder->close();
    }
}

void MP4TrackDecoder::finish_read() {
    bool drained = false;
    {
        std::lock_guard lock(this->mutex_);
        if (this->active_reads_ == 0)
            std::terminate();
        drained = --this->active_reads_ == 0;
    }
    if (drained)
        this->reads_drained_->signal();
}

void MP4TrackDecoder::clear_progress(Context& context) {
    context.flush.reset();
    context.next.reset();
    context.last.reset();
    context.future.clear();
    context.interrupted = false;
}

codecs::EncodedSample MP4TrackDecoder::read_sample(std::size_t sample_index,
                                                   bool include_configuration) {
    auto sample = this->container_.read(this->track_index_, sample_index, include_configuration);
    // The override supersedes container configuration, including stsd transitions.
    // Preserve packet-only reads to avoid reconfiguring video on every frame.
    if (this->config_override_ && (include_configuration || sample.config))
        sample.config = *this->config_override_;
    return sample;
}

utils::Task<Value> MP4TrackDecoder::read(std::size_t target) {
    {
        std::lock_guard lock(this->mutex_);
        if (this->closing_ || this->closed_)
            throw std::logic_error("track decoder is closed: track=" +
                                   std::to_string(this->track_index_));
        ++this->active_reads_;
    }
    utils::ScopeExit operation([this] { this->finish_read(); });
    switch (this->kind_) {
    case MP4Container::TrackKind::Video: {
        auto context = co_await this->acquire_context();
        auto image = co_await this->read_context(context.get(), target);
        if (!image)
            throw std::runtime_error("video decoder returned a null image: track=" +
                                     std::to_string(this->track_index_) +
                                     ", sample=" + std::to_string(target));
        co_return Value{std::move(image)};
    }
    case MP4Container::TrackKind::Data: {
        auto stored = this->read_sample(target, true);
        if (!stored.config || !std::holds_alternative<codecs::DataConfig>(*stored.config))
            throw UnsupportedError("MP4 data sample has no decoder configuration: track=" +
                                   std::to_string(this->track_index_) +
                                   ", sample=" + std::to_string(target));
        auto config = std::get<codecs::DataConfig>(std::move(*stored.config));
        for (;;) {
            std::uint64_t observed;
            {
                std::lock_guard lock(this->mutex_);
                if (!this->data_in_use_) {
                    this->data_in_use_ = true;
                    break;
                }
                observed = this->data_available_->version();
            }
            co_await this->data_available_->wait(observed);
        }
        utils::ScopeExit release_decoder([this] {
            {
                std::lock_guard lock(this->mutex_);
                this->data_in_use_ = false;
            }
            this->data_available_->signal();
        });
        if (!this->data_decoder_ || this->data_codec_id_ != config.codec_uri ||
            this->data_decoder_->state() == CodecState::Closed) {
            auto selected = this->make_decoder_(codecs::CodecConfig{config});
            auto* data = std::get_if<std::unique_ptr<codecs::DataDecoder>>(&selected);
            if (!data || !*data || (*data)->state() == CodecState::Closed)
                throw std::invalid_argument(
                    "data decoder factory returned an invalid data decoder: codec=" +
                    config.codec_uri);
            if (this->data_decoder_)
                this->data_decoder_->close();
            this->data_decoder_ = std::move(*data);
            this->data_codec_id_ = config.codec_uri;
        }
        auto& decoder = *this->data_decoder_;
        // A read is an independent decode operation. Reset before applying the
        // sample's complete configuration so concurrent reads cannot share
        // queued output or decoder state.
        decoder.reset();
        decoder.decode({
            .config = std::move(config),
            .packet = std::move(stored.packet),
        });
        co_await decoder.flush();
        auto decoded = decoder.try_receive();
        if (!decoded)
            throw std::runtime_error("data decoder returned no value: track=" +
                                     std::to_string(this->track_index_) +
                                     ", sample=" + std::to_string(target) +
                                     ", codec=" + this->data_codec_id_);
        co_return std::move(decoded->value);
    }
    default:
        throw std::invalid_argument("unsupported MP4 track kind: track=" +
                                    std::to_string(this->track_index_));
    }
}

utils::Task<std::shared_ptr<const Image>> MP4TrackDecoder::read_context(Context& context,
                                                                        std::size_t target) {
    const bool interrupted = context.interrupted;
    if (interrupted)
        this->clear_progress(context);
    if (context.decoder && context.decoder->state() == CodecState::Closed)
        throw std::logic_error("video decoder is closed: track=" +
                               std::to_string(this->track_index_) +
                               ", codec=" + context.codec_id);

    const auto target_pts = this->container_.presentation_time(this->track_index_, target);
    const auto sync = this->container_.find_decode_start_index(this->track_index_, target);
    if (!sync)
        throw std::runtime_error("no preceding sync sample: track=" +
                                 std::to_string(this->track_index_) +
                                 ", sample=" + std::to_string(target));
    const bool backwards = context.last && target_pts < context.last->timestamp;
    const bool jump = context.next && *sync > *context.next && !context.future.contains(target_pts);
    if (interrupted || !context.next || backwards || jump) {
        this->clear_progress(context);
        if (context.decoder)
            context.decoder->reset();
        context.next = *sync;
    }

    utils::ScopeExit interrupted_read([&context] { context.interrupted = true; });

    try {
        std::optional<codecs::EncodedSample> first_sample;
        if (!context.decoder) {
            first_sample = this->read_sample(*context.next, true);
            if (!first_sample->config ||
                !std::holds_alternative<codecs::VideoConfig>(*first_sample->config))
                throw UnsupportedError("MP4 video sample has no decoder configuration: track=" +
                                       std::to_string(this->track_index_) +
                                       ", sample=" + std::to_string(*context.next));
            const auto& video_cfg = std::get<codecs::VideoConfig>(*first_sample->config);
            auto selected = this->make_decoder_(*first_sample->config);
            auto* video = std::get_if<std::unique_ptr<VideoDecoder>>(&selected);
            if (!video || !*video || (*video)->state() == CodecState::Closed)
                throw std::invalid_argument(
                    "video decoder factory returned an invalid video decoder: codec=" +
                    video_cfg.codec_id);
            context.codec_id = video_cfg.codec_id;
            context.decoder = std::move(*video);
        }
        auto* decoder = context.decoder.get();
        decoder->set_output_timestamp_threshold(target_pts);
        auto accept = [&](utils::Fraction pts, std::shared_ptr<const Image> image) {
            context.last = VideoFrame{.image = std::move(image), .timestamp = pts, .duration = {}};
            context.future.erase(context.future.begin(), context.future.lower_bound(pts));
            context.future.erase(pts);
        };
        if (!context.last || context.last->timestamp != target_pts) {
            if (auto cached = context.future.find(target_pts); cached != context.future.end()) {
                auto& [timestamp, image] = *cached;
                accept(target_pts, std::move(image));
            } else {
                while (!context.last || context.last->timestamp != target_pts) {
                    while (auto value = decoder->try_receive()) {
                        const auto pts = value->timestamp;
                        auto image = std::move(value->image);
                        if (pts == target_pts) {
                            accept(pts, std::move(image));
                            break;
                        }
                        if (pts > target_pts)
                            context.future.try_emplace(pts, std::move(image));
                    }
                    if (context.last && context.last->timestamp == target_pts)
                        break;
                    if (context.flush && context.flush->ready()) {
                        co_await std::move(*context.flush);
                        context.flush.reset();
                        throw std::runtime_error(
                            "decoder did not produce requested MPDS sample: track=" +
                            std::to_string(this->track_index_) +
                            ", sample=" + std::to_string(target) +
                            ", pts=" + std::to_string(target_pts.numerator()) + "/" +
                            std::to_string(target_pts.denominator()));
                    }
                    if (*context.next < this->container_.count_samples(this->track_index_)) {
                        auto stored =
                            first_sample
                                ? std::move(*first_sample)
                                : this->read_sample(*context.next,
                                                    decoder->state() == CodecState::Unconfigured);
                        first_sample.reset();
                        VideoSample sample;
                        if (stored.config) {
                            if (!std::holds_alternative<codecs::VideoConfig>(*stored.config))
                                throw std::runtime_error(
                                    "MP4 video sample has a data configuration: track=" +
                                    std::to_string(this->track_index_) +
                                    ", sample=" + std::to_string(*context.next));
                            auto config = std::get<codecs::VideoConfig>(std::move(*stored.config));
                            if (context.codec_id != config.codec_id) {
                                auto selected = this->make_decoder_(codecs::CodecConfig{config});
                                auto* video = std::get_if<std::unique_ptr<VideoDecoder>>(&selected);
                                if (!video || !*video || (*video)->state() == CodecState::Closed)
                                    throw std::invalid_argument(
                                        "video decoder factory returned an invalid video decoder: codec=" +
                                        config.codec_id);
                                decoder->close();
                                context.decoder = std::move(*video);
                                decoder = context.decoder.get();
                                decoder->set_output_timestamp_threshold(target_pts);
                                context.codec_id = config.codec_id;
                                context.future.clear();
                            }
                            sample.config = std::move(config);
                        }
                        sample.packet = std::move(stored.packet);
                        decoder->decode(std::move(sample));
                        ++*context.next;
                        // A queued backend can signal input dispatch before a
                        // reordered frame becomes available; do not await one
                        // output per compressed packet.
                        if (decoder->decode_queue_size() != 0)
                            co_await decoder->wait_for_output();
                    } else if (!context.flush) {
                        context.flush = std::make_unique<utils::Task<void>>(decoder->flush());
                        context.flush->start();
                    } else {
                        co_await decoder->wait_for_output();
                    }
                }
            }
        }
        interrupted_read.dismiss();
        co_return context.last ? context.last->image : nullptr;
    } catch (...) {
        this->clear_progress(context);
        throw;
    }
}

utils::Task<void> MP4TrackDecoder::close() {
    {
        std::lock_guard lock(this->mutex_);
        if (this->closed_)
            co_return;
        this->closing_ = true;
    }

    std::vector<std::unique_ptr<Context>> contexts;
    std::unique_ptr<codecs::DataDecoder> data_decoder;
    for (;;) {
        const auto observed = this->reads_drained_->version();
        {
            std::lock_guard lock(this->mutex_);
            if (this->closed_)
                co_return;
            if (this->active_reads_ == 0) {
                this->closed_ = true;
                contexts = std::move(this->contexts_);
                data_decoder = std::move(this->data_decoder_);
                this->available_.clear();
                break;
            }
        }
        co_await this->reads_drained_->wait(observed);
    }

    for (auto& context : contexts)
        if (context->decoder)
            context->decoder->close();
    if (data_decoder)
        data_decoder->close();
}

} // namespace mpds::container
