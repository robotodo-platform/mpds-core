#include "mp4_track_encoder.hpp"

#include "../utils/async_event.hpp"
#include "../utils/scope_exit.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

namespace mpds::av {

MP4TrackEncoder::MP4TrackEncoder(MP4Container& container, TrackIndex track_index,
                                 codecs::Encoder encoder, utils::Schedule executor)
    : container_(container), track_index_(track_index), encoder_(std::move(encoder)),
      executor_(std::move(executor)), state_changed_(std::make_shared<utils::AsyncEvent>()) {
    std::visit(
        [](const auto& encoder) {
            if (!encoder)
                throw std::invalid_argument("track encoder requires an encoder");
        },
        this->encoder_);
    if (!this->executor_)
        throw std::invalid_argument("track encoder requires an executor");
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
        throw std::logic_error("track encoder is not accepting operations");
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
        throw std::logic_error("track encoder is not writable");
    if (this->last_written_ && timestamp <= *this->last_written_)
        throw std::invalid_argument("MPDS column timestamps must be strictly increasing");
    this->container_.validate_timestamp(this->track_index_, timestamp);
}

void MP4TrackEncoder::validate_timestamp_locked(utils::Fraction timestamp) const {
    if (this->closing_ || this->flushing_)
        throw std::logic_error("track encoder is not accepting timestamps");
    this->validate_timestamp_value_locked(timestamp);
}

void MP4TrackEncoder::validate_timestamp(utils::Fraction timestamp) const {
    std::lock_guard lock(this->mutex_);
    this->validate_timestamp_locked(timestamp);
}

void MP4TrackEncoder::configure_locked(const DatasetValue& value) {
    if (this->closed_ || this->failed_)
        throw std::logic_error("track encoder is not configurable");
    if (auto* encoder = std::get_if<std::unique_ptr<VideoEncoder>>(&this->encoder_)) {
        const auto* image = std::get_if<std::shared_ptr<const Image>>(&value);
        if (!image || !*image)
            throw std::invalid_argument("video track requires an image");
        if ((*encoder)->state() == CodecState::Unconfigured)
            (*encoder)->configure(VideoConfig{
                .width = (*image)->width(),
                .height = (*image)->height(),
                .input_pixel_format = (*image)->pixel_format(),
            });
    } else if (!std::holds_alternative<Object>(value)) {
        throw std::invalid_argument("data track requires a structured value");
    }
}

utils::Task<void> MP4TrackEncoder::configure(const DatasetValue& value) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await utils::schedule_on(this->executor_);
    std::lock_guard lock(this->mutex_);
    try {
        this->configure_locked(value);
    } catch (...) {
        this->failed_ = true;
        throw;
    }
}

void MP4TrackEncoder::write_outputs_locked() {
    std::visit(
        [this](auto& encoder) {
            while (auto sample = encoder->try_receive()) {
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

utils::Task<void> MP4TrackEncoder::write(utils::Fraction timestamp, DatasetValue value) {
    this->begin_operation();
    utils::ScopeExit operation([this] { this->finish_operation(); });
    co_await utils::schedule_on(this->executor_);
    std::lock_guard lock(this->mutex_);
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
                        .value = DataValue{std::move(std::get<Object>(value))},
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
            throw std::logic_error("track encoder is closed");
        if (this->failed_)
            throw std::logic_error("track encoder failed");
        if (this->flushing_)
            throw std::logic_error("video track flush already in progress");
        this->flushing_ = true;
    }

    utils::ScopeExit failed([this] { this->finish_flush(true); });
    co_await utils::schedule_on(this->executor_);
    for (;;) {
        const auto observed = this->state_changed_->version();
        {
            std::lock_guard lock(this->mutex_);
            if (this->active_operations_ == 0)
                break;
        }
        co_await this->state_changed_->wait(observed, this->executor_);
    }

    co_await std::visit([](auto& encoder) { return encoder->flush(); }, this->encoder_);
    {
        std::lock_guard lock(this->mutex_);
        this->write_outputs_locked();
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
    co_await utils::schedule_on(this->executor_);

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
        co_await this->state_changed_->wait(observed, this->executor_);
    }
    std::visit(
        [](auto& encoder) {
            if (encoder)
                encoder->close();
        },
        this->encoder_);
}

} // namespace mpds::av
