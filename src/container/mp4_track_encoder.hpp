// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/common.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/utils/task.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace mpds::utils {
class AsyncEvent;
}

namespace mpds::container {

// One stateful encoder and ordered sample-output path for a container track.
// Calls are thread-safe; Dataset orders submissions and each track checks timestamps.
class MP4TrackEncoder final {
  public:
    MP4TrackEncoder(MP4Container& container, std::string title, codecs::Encoder encoder,
                    std::optional<utils::Fraction> time_base, bool time_rounding);
    ~MP4TrackEncoder();

    MP4TrackEncoder(const MP4TrackEncoder&) = delete;
    MP4TrackEncoder& operator=(const MP4TrackEncoder&) = delete;

    void validate_timestamp(utils::Fraction timestamp) const;
    utils::Task<void> configure(const Value& value);
    utils::Task<void> write(std::optional<utils::Fraction> coord, Value value);
    utils::Task<void> flush();
    bool configured() const;
    utils::Task<void> close();

    TrackIndex track_index() const noexcept {
        return this->track_index_;
    }

  private:
    void begin_operation();
    void finish_operation();
    void validate_timestamp_locked(utils::Fraction timestamp) const;
    void validate_timestamp_value_locked(utils::Fraction timestamp) const;
    void configure_locked(const Value& value);
    void write_outputs_locked();
    void finish_flush(bool failed);

    MP4Container& container_;
    TrackIndex track_index_;
    codecs::Encoder encoder_;
    utils::Fraction time_base_;
    bool time_rounding_;

    mutable std::mutex mutex_;
    std::optional<utils::Fraction> last_written_;
    std::size_t active_operations_ = 0;
    bool flushing_ = false;
    bool closing_ = false;
    bool closed_ = false;
    bool failed_ = false;
    std::shared_ptr<utils::AsyncEvent> state_changed_;
};

} // namespace mpds::container
