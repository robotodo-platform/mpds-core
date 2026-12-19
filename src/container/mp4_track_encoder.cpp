// SPDX-License-Identifier: Apache-2.0
#include "mp4_track_encoder.hpp"

#include "../utils/async_event.hpp"
#include "../utils/scope_exit.hpp"

#ifdef __EMSCRIPTEN__
// GPAC's headers reference Emscripten types; include SDK C++ headers first.
#include <emscripten/emscripten.h>
#endif
#include <gpac/tools.h>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mpds::container {

using codecs::CodecState;
using codecs::VideoConfig;
using codecs::VideoEncoder;

namespace {

utils::Fraction rescale_codec_time(utils::Fraction value, std::int64_t timescale) {
    const auto numerator = value.numerator();
    const auto denominator = value.denominator();
    const auto magnitude = numerator < 0 ? static_cast<std::uint64_t>(-static_cast<__int128>(numerator))
                                         : static_cast<std::uint64_t>(numerator);
    const auto product = static_cast<__int128>(magnitude) * timescale;
    // GPAC rescaling truncates; codec transport clocks require nearest-tick
    // conversion. Its documented source-timescale limit is 32 bits.
    const auto truncated = denominator <= UINT32_MAX
                               ? static_cast<__int128>(gf_timestamp_rescale(
                                     magnitude, denominator, timescale))
                               : product / denominator;
    const auto ticks = truncated + (2 * (product - truncated * denominator) >= denominator);
    if (ticks > static_cast<__int128>(std::numeric_limits<std::int64_t>::max()) +
                    (numerator < 0))
        throw std::overflow_error("encoded decode timestamp exceeds MP4 track clock: value=" +
                                  std::to_string(numerator) + "/" + std::to_string(denominator) +
                                  ", timescale=" + std::to_string(timescale));
    return utils::Fraction(static_cast<std::int64_t>(numerator < 0 ? -ticks : ticks), timescale);
}

} // namespace

MP4TrackEncoder::MP4TrackEncoder(MP4Container& container, std::string title,
                                 codecs::Encoder encoder, std::optional<utils::Fraction> time_base,
                                 bool time_rounding)
    : container_(container), encoder_(std::move(encoder)),
      time_base_(time_base.value_or(utils::Fraction(1, MP4Container::DefaultTimescale)).reduce()),
      time_rounding_(time_rounding),
      state_changed_(std::make_shared<utils::AsyncEvent>()) {
    std::visit(
        [&title](const auto& encoder) {
            if (!encoder)
                throw std::invalid_argument("track encoder requires an encoder: track=" + title);
        },
        this->encoder_);
    const auto timescale = time_base_.denominator();
    if (time_base_.numerator() <= 0)
        throw std::invalid_argument("MP4 track time base must be positive: " +
                                    std::to_string(time_base_.numerator()) + "/" +
                                    std::to_string(timescale));
    if (timescale > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("MP4 track clock cannot represent the requested time base: " +
                                  std::to_string(time_base_.numerator()) + "/" +
                                  std::to_string(timescale));
    const auto kind = std::holds_alternative<std::unique_ptr<VideoEncoder>>(encoder_)
                          ? TrackKind::Video
                          : TrackKind::Data;
    if (auto* data = std::get_if<std::unique_ptr<codecs::DataEncoder>>(&encoder_))
        (*data)->configure();
    track_index_ = container_.add_track({
        .title = std::move(title),
        .kind = kind,
        .timescale = static_cast<std::uint32_t>(timescale),
    });
}

MP4TrackEncoder::~MP4TrackEncoder() {
    {
        std::lock_guard lock(this->mutex_);
        if (this->active_operations_ != 0 || this->flushing_ || (this->closing_ && !this->closed_))
            std::terminate();
        this->closed_ = true;
    }
    std::visit(
        [](auto& encoder) {
            if (encoder)
                encoder->close();
        },
        this->encoder_);
}

void MP4TrackEncoder::begin_operation() {
    std::lock_guard lock(this->mutex_);
    if (this->closed_ || this->closing_ || this->flushing_ || this->failed_)
        throw std::logic_error("track encoder is not accepting operations: track=" +
                               std::to_string(this->track_index_) + " (" +
                               (this->closed_     ? "closed"
                                : this->closing_  ? "closing"
                                : this->flushing_ ? "flushing"
                                                  : "failed") +
                               ")");
    ++this->active_operations_;
}

void MP4TrackEncoder::finish_operation() {
    bool drained = false;
    {
        std::lock_guard lock(this->mutex_);
        if (this->active_operations_ == 0)
            std::terminate();
        drained = --this->active_operations_ == 0;
    }
    if (drained)
        this->state_changed_->signal();
}

void MP4TrackEncoder::validate_timestamp_value_locked(utils::Fraction timestamp) const {
    if (this->closed_ || this->failed_)
        throw std::logic_error("track encoder is not writable: track=" +
                               std::to_string(this->track_index_) +
                               (this->closed_ ? " (closed)" : " (failed)"));
    if (this->last_written_ && timestamp <= *this->last_written_)
        throw std::invalid_argument(
            "MPDS column timestamps must be strictly increasing: track=" +
            std::to_string(this->track_index_) + ", timestamp=" +
            std::to_string(timestamp.numerator()) + "/" + std::to_string(timestamp.denominator()) +
            ", last=" + std::to_string(this->last_written_->numerator()) + "/" +
            std::to_string(this->last_written_->denominator()));
    if ((static_cast<__int128>(timestamp.numerator()) * this->time_base_.denominator()) %
        (static_cast<__int128>(timestamp.denominator()) * this->time_base_.numerator()))
        throw std::invalid_argument(
            "timestamp is not an integer multiple of column time_base: timestamp=" +
            std::to_string(timestamp.numerator()) + "/" + std::to_string(timestamp.denominator()) +
            ", time_base=" + std::to_string(this->time_base_.numerator()) + "/" +
            std::to_string(this->time_base_.denominator()));
    this->container_.validate_timestamp(this->track_index_, timestamp);
}

void MP4TrackEncoder::validate_timestamp_locked(utils::Fraction timestamp) const {
    if (this->closing_ || this->flushing_)
        throw std::logic_error("track encoder is not accepting timestamps: track=" +
                               std::to_string(this->track_index_) +
                               (this->closing_ ? " (closing)" : " (flushing)"));
    this->validate_timestamp_value_locked(timestamp);
}

void MP4TrackEncoder::validate_timestamp(utils::Fraction timestamp) const {
    std::lock_guard lock(this->mutex_);
    this->validate_timestamp_locked(timestamp);
}

void MP4TrackEncoder::configure_locked(const Value& value) {
    if (this->closed_ || this->failed_)
        throw std::logic_error("track encoder is not configurable: track=" +
                               std::to_string(this->track_index_) +
                               (this->closed_ ? " (closed)" : " (failed)"));
    if (auto* encoder = std::get_if<std::unique_ptr<VideoEncoder>>(&this->encoder_)) {
        const auto* image = std::get_if<std::shared_ptr<const Image>>(&value);
        if (!image || !*image)
            throw std::invalid_argument("video track requires an image: track=" +
                                        std::to_string(this->track_index_));
        if ((*encoder)->state() == CodecState::Unconfigured)
            (*encoder)->configure(VideoConfig{
                .width = (*image)->width(),
                .height = (*image)->height(),
                .input_format = (*image)->format(),
            });
    }
}

utils::Task<void> MP4TrackEncoder::configure(const Value& value) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    std::lock_guard lock(this->mutex_);
    try {
        this->configure_locked(value);
    } catch (...) {
        this->failed_ = true;
        throw;
    }
    co_return;
}

void MP4TrackEncoder::write_outputs_locked() {
    std::visit(
        [this](auto& encoder) {
            while (auto sample = encoder->try_receive()) {
                // Dataset writes timestamps only. Codec-generated presentation
                // durations are not independent timing fields in ISO BMFF.
                if (sample->packet) {
                    sample->packet->duration.reset();
                    if (sample->packet->decode_timestamp)
                        sample->packet->decode_timestamp = rescale_codec_time(
                            *sample->packet->decode_timestamp, this->time_base_.denominator());
                    if (sample->packet->decode_duration)
                        sample->packet->decode_duration = rescale_codec_time(
                            *sample->packet->decode_duration, this->time_base_.denominator());
                }
                this->container_.write(
                    this->track_index_,
                    {
                        .config = sample->config ? std::optional<codecs::CodecConfig>{std::move(
                                                       *sample->config)}
                                                 : std::nullopt,
                        .packet = std::move(sample->packet),
                    });
            }
        },
        this->encoder_);
}

utils::Task<void> MP4TrackEncoder::write(std::optional<utils::Fraction> coord, Value value) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    std::lock_guard lock(this->mutex_);
    auto timestamp = coord ? *coord : this->last_written_
                                          ? *this->last_written_ + this->time_base_
                                          : utils::Fraction{};
    if (coord && this->time_rounding_) {
        const auto numerator = static_cast<__int128>(timestamp.numerator()) *
                               this->time_base_.denominator();
        const auto denominator = static_cast<__int128>(timestamp.denominator()) *
                                 this->time_base_.numerator();
        if (numerator < 0)
            throw std::invalid_argument("negative presentation time is not supported: " +
                                        std::to_string(timestamp.numerator()) + "/" +
                                        std::to_string(timestamp.denominator()));
        auto ticks = numerator / denominator;
        const auto remainder = numerator % denominator;
        if (remainder > denominator - remainder ||
            (remainder == denominator - remainder && ticks % 2 != 0))
            ++ticks;
        const auto media_ticks = ticks * this->time_base_.numerator();
        if (media_ticks > INT64_MAX)
            throw std::overflow_error("rounded timestamp exceeds MP4 track clock: " +
                                      std::to_string(timestamp.numerator()) + "/" +
                                      std::to_string(timestamp.denominator()));
        timestamp = utils::Fraction(static_cast<std::int64_t>(media_ticks),
                                    this->time_base_.denominator());
    }
    this->validate_timestamp_value_locked(timestamp);
    try {
        this->configure_locked(value);
        std::visit(
            [&](auto& encoder) {
                using T = std::decay_t<decltype(encoder)>;
                if constexpr (std::is_same_v<T, std::unique_ptr<VideoEncoder>>) {
                    encoder->encode({
                        .image = std::move(std::get<std::shared_ptr<const Image>>(value)),
                        .timestamp = timestamp,
                        .duration = std::nullopt,
                    });
                } else {
                    encoder->encode({
                        .value = std::move(value),
                        .timestamp = timestamp,
                        .duration = std::nullopt,
                    });
                }
            },
            this->encoder_);
        this->write_outputs_locked();
        this->last_written_ = timestamp;
    } catch (...) {
        this->failed_ = true;
        throw;
    }
    co_return;
}

void MP4TrackEncoder::finish_flush(bool failed) {
    {
        std::lock_guard lock(this->mutex_);
        this->failed_ = this->failed_ || failed;
        this->flushing_ = false;
    }
    this->state_changed_->signal();
}

utils::Task<void> MP4TrackEncoder::flush() {
    {
        std::lock_guard lock(this->mutex_);
        if (this->closed_ || this->closing_)
            throw std::logic_error("track encoder is closed: track=" +
                                   std::to_string(this->track_index_));
        if (this->failed_)
            throw std::logic_error("track encoder failed: track=" +
                                   std::to_string(this->track_index_));
        if (this->flushing_)
            throw std::logic_error("video track flush already in progress: track=" +
                                   std::to_string(this->track_index_));
        this->flushing_ = true;
    }

    utils::ScopeExit failed([this] { this->finish_flush(true); });
    for (;;) {
        const auto observed = this->state_changed_->version();
        {
            std::lock_guard lock(this->mutex_);
            if (this->active_operations_ == 0)
                break;
        }
        co_await this->state_changed_->wait(observed);
    }

    // A never-used encoder has no pending samples or output configuration.
    const bool configured = std::visit(
        [](const auto& encoder) { return encoder->state() != CodecState::Unconfigured; },
        this->encoder_);
    if (configured)
        co_await std::visit([](auto& encoder) { return encoder->flush(); }, this->encoder_);
    {
        std::lock_guard lock(this->mutex_);
        if (configured)
            this->write_outputs_locked();
        if (this->last_written_ && !this->container_.track_configured(this->track_index_))
            throw std::runtime_error("encoder did not produce a decoder configuration: track=" +
                                     std::to_string(this->track_index_));
        this->flushing_ = false;
    }
    failed.dismiss();
    this->state_changed_->signal();
}

bool MP4TrackEncoder::configured() const {
    std::lock_guard lock(this->mutex_);
    return this->container_.track_configured(this->track_index_);
}

utils::Task<void> MP4TrackEncoder::close() {
    {
        std::lock_guard lock(this->mutex_);
        if (this->closed_)
            co_return;
        this->closing_ = true;
    }

    for (;;) {
        const auto observed = this->state_changed_->version();
        {
            std::lock_guard lock(this->mutex_);
            if (this->closed_)
                co_return;
            if (this->active_operations_ == 0 && !this->flushing_) {
                this->closed_ = true;
                break;
            }
        }
        co_await this->state_changed_->wait(observed);
    }
    std::visit(
        [](auto& encoder) {
            if (encoder)
                encoder->close();
        },
        this->encoder_);
}

} // namespace mpds::container
