#include "mp4_video_track_writer.hpp"

#include "../utils/async_event.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

namespace mpds::av {

class MP4VideoTrackWriter::OperationGuard {
  public:
    explicit OperationGuard(MP4VideoTrackWriter& writer) : writer_(&writer) {
        writer_->begin_operation();
    }

    OperationGuard(const OperationGuard&) = delete;
    OperationGuard& operator=(const OperationGuard&) = delete;

    ~OperationGuard() {
        if (writer_)
            writer_->finish_operation();
    }

  private:
    MP4VideoTrackWriter* writer_;
};

MP4VideoTrackWriter::MP4VideoTrackWriter(MP4Container& storage, TrackIndex track,
                                         std::unique_ptr<VideoEncoder> encoder,
                                         utils::Schedule executor)
    : storage_(storage), track_(track), encoder_(std::move(encoder)),
      executor_(std::move(executor)), state_changed_(std::make_shared<utils::AsyncEvent>()) {
    if (!encoder_)
        throw std::invalid_argument("video track writer requires an encoder");
    if (!executor_)
        throw std::invalid_argument("video track writer requires an executor");
}

MP4VideoTrackWriter::~MP4VideoTrackWriter() {
    std::unique_ptr<VideoEncoder> encoder;
    {
        std::lock_guard lock(mutex_);
        if (active_operations_ != 0 || flushing_ || (closing_ && !closed_))
            std::terminate();
        closed_ = true;
        encoder = std::move(encoder_);
    }
    if (encoder)
        encoder->close();
}

void MP4VideoTrackWriter::begin_operation() {
    std::lock_guard lock(mutex_);
    if (closed_ || closing_ || flushing_ || failed_)
        throw std::logic_error("video track writer is not accepting operations");
    ++active_operations_;
}

void MP4VideoTrackWriter::finish_operation() {
    bool drained = false;
    {
        std::lock_guard lock(mutex_);
        if (active_operations_ == 0)
            std::terminate();
        drained = --active_operations_ == 0;
    }
    if (drained)
        state_changed_->signal();
}

void MP4VideoTrackWriter::validate_timestamp_value_locked(utils::Fraction timestamp) const {
    if (closed_ || failed_)
        throw std::logic_error("video track writer is not writable");
    if (last_written_ && timestamp <= *last_written_)
        throw std::invalid_argument("MPDS column timestamps must be strictly increasing");
    storage_.validate_timestamp(track_, timestamp);
}

void MP4VideoTrackWriter::validate_timestamp_locked(utils::Fraction timestamp) const {
    if (closing_ || flushing_)
        throw std::logic_error("video track writer is not accepting timestamps");
    validate_timestamp_value_locked(timestamp);
}

void MP4VideoTrackWriter::validate_timestamp(utils::Fraction timestamp) const {
    std::lock_guard lock(mutex_);
    validate_timestamp_locked(timestamp);
}

void MP4VideoTrackWriter::configure_locked(const Image& image) {
    if (closed_ || failed_)
        throw std::logic_error("video track writer is not configurable");
    if (encoder_->state() == CodecState::Unconfigured)
        encoder_->configure(VideoEncoderConfig{"", image.width(), image.height(),
                                               image.pixel_format()});
}

utils::Task<void> MP4VideoTrackWriter::configure(const Image& image) {
    OperationGuard operation{*this};
    co_await utils::schedule_on(executor_);
    std::lock_guard lock(mutex_);
    try {
        configure_locked(image);
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void MP4VideoTrackWriter::write_outputs_locked() {
    while (auto sample = encoder_->try_receive())
        storage_.write_video_sample(track_, std::move(*sample));
}

utils::Task<void> MP4VideoTrackWriter::write(utils::Fraction timestamp,
                                             std::shared_ptr<const Image> image) {
    OperationGuard operation{*this};
    co_await utils::schedule_on(executor_);
    std::lock_guard lock(mutex_);
    validate_timestamp_value_locked(timestamp);
    if (!image)
        throw std::invalid_argument("video track writer cannot encode a null image");
    try {
        configure_locked(*image);
        encoder_->encode({std::move(image), timestamp, {}});
        write_outputs_locked();
        last_written_ = timestamp;
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void MP4VideoTrackWriter::finish_flush(bool failed) {
    {
        std::lock_guard lock(mutex_);
        failed_ = failed_ || failed;
        flushing_ = false;
    }
    state_changed_->signal();
}

utils::Task<void> MP4VideoTrackWriter::flush() {
    {
        std::lock_guard lock(mutex_);
        if (closed_ || closing_)
            throw std::logic_error("video track writer is closed");
        if (failed_)
            throw std::logic_error("video track writer failed");
        if (flushing_)
            throw std::logic_error("video track flush already in progress");
        flushing_ = true;
    }

    struct FlushProgress {
        MP4VideoTrackWriter& writer;
        bool complete = false;
        ~FlushProgress() {
            if (!complete)
                writer.finish_flush(true);
        }
    } progress{*this};

    try {
        co_await utils::schedule_on(executor_);
        for (;;) {
            const auto observed = state_changed_->version();
            {
                std::lock_guard lock(mutex_);
                if (active_operations_ == 0)
                    break;
            }
            co_await state_changed_->wait(observed, executor_);
        }

        co_await encoder_->flush();
        {
            std::lock_guard lock(mutex_);
            write_outputs_locked();
            flushing_ = false;
        }
        progress.complete = true;
        state_changed_->signal();
    } catch (...) {
        progress.complete = true;
        finish_flush(true);
        throw;
    }
}

bool MP4VideoTrackWriter::configured() const {
    std::lock_guard lock(mutex_);
    return storage_.track_configured(track_);
}

utils::Task<void> MP4VideoTrackWriter::close() {
    {
        std::lock_guard lock(mutex_);
        if (closed_)
            co_return;
        closing_ = true;
    }
    co_await utils::schedule_on(executor_);

    std::unique_ptr<VideoEncoder> encoder;
    for (;;) {
        const auto observed = state_changed_->version();
        {
            std::lock_guard lock(mutex_);
            if (closed_)
                co_return;
            if (active_operations_ == 0 && !flushing_) {
                closed_ = true;
                encoder = std::move(encoder_);
                break;
            }
        }
        co_await state_changed_->wait(observed, executor_);
    }
    if (encoder)
        encoder->close();
}

} // namespace mpds::av
