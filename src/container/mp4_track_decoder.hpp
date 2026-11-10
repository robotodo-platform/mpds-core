#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/data_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/task.hpp"

#include <any>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mpds::utils {
class AsyncEvent;
}

namespace mpds::av {

// Container-bound decoder. The MP4 track kind selects and validates the codec
// path. Video reads reuse independent decoder contexts; data reads reuse one
// serialized data decoder per track.
class MP4TrackDecoder final {
  public:
    MP4TrackDecoder(MP4Container& container, TrackIndex track_index,
                    std::function<codecs::Decoder()> make_decoder, utils::Schedule executor);
    ~MP4TrackDecoder();

    MP4TrackDecoder(const MP4TrackDecoder&) = delete;
    MP4TrackDecoder& operator=(const MP4TrackDecoder&) = delete;

    utils::Task<std::optional<DatasetValue>> read(utils::Fraction timestamp,
                                                  MP4Container::SearchMode mode);
    utils::Task<void> close();

    TrackIndex track_index() const noexcept {
        return this->track_index_;
    }

  private:
    struct Context;
    class ContextLease;

    static constexpr std::size_t MaxDecoderContexts = 4;

    std::unique_ptr<Context> make_context();
    utils::Task<ContextLease> acquire_context();
    utils::Task<std::shared_ptr<const Image>> read_context(Context& context, std::size_t target);
    void release_context(Context* context);
    void finish_read();
    static void clear_progress(Context& context);

    MP4Container& container_;
    TrackIndex track_index_;
    std::function<codecs::Decoder()> make_decoder_;
    const MP4Container::TrackKind kind_;
    std::unique_ptr<codecs::DataDecoder> data_decoder_;
    utils::Schedule executor_;

    mutable std::mutex mutex_;
    std::mutex data_mutex_;
    std::vector<std::unique_ptr<Context>> contexts_;
    std::vector<Context*> available_;
    std::size_t creating_ = 0;
    std::size_t active_reads_ = 0;
    bool closing_ = false;
    bool closed_ = false;
    std::shared_ptr<utils::AsyncEvent> context_available_;
    std::shared_ptr<utils::AsyncEvent> reads_drained_;
};

} // namespace mpds::av
