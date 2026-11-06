#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/task.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>

namespace mpds::utils {
class AsyncEvent;
}

namespace mpds::av {

// One stateful encoder and ordered sample-output path for a video track.
// Calls are thread-safe; concurrent submissions are serialized on the
// caller-owned schedule and timestamp-checked in dispatch order.
class MP4VideoTrackWriter final {
  public:
    MP4VideoTrackWriter(MP4Container& storage, TrackIndex track,
                        std::unique_ptr<VideoEncoder> encoder, utils::Schedule executor);
    ~MP4VideoTrackWriter();

    MP4VideoTrackWriter(const MP4VideoTrackWriter&) = delete;
    MP4VideoTrackWriter& operator=(const MP4VideoTrackWriter&) = delete;

    void validate_timestamp(utils::Fraction timestamp) const;
    utils::Task<void> configure(const Image& image);
    utils::Task<void> write(utils::Fraction timestamp, std::shared_ptr<const Image> image);
    utils::Task<void> flush();
    bool configured() const;
    utils::Task<void> close();

  private:
    class OperationGuard;

    void begin_operation();
    void finish_operation();
    void validate_timestamp_locked(utils::Fraction timestamp) const;
    void validate_timestamp_value_locked(utils::Fraction timestamp) const;
    void configure_locked(const Image& image);
    void write_outputs_locked();
    void finish_flush(bool failed);

    MP4Container& storage_;
    TrackIndex track_;
    std::unique_ptr<VideoEncoder> encoder_;
    utils::Schedule executor_;

    mutable std::mutex mutex_;
    std::optional<utils::Fraction> last_written_;
    std::size_t active_operations_ = 0;
    bool flushing_ = false;
    bool closing_ = false;
    bool closed_ = false;
    bool failed_ = false;
    std::shared_ptr<utils::AsyncEvent> state_changed_;
};

} // namespace mpds::av
