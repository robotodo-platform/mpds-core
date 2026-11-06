#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/task.hpp"

#include <any>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mpds::utils {
class AsyncEvent;
}

namespace mpds::av {

// Concurrent access to one video track. Each overlapping read owns an
// independent decoder and decode progression; idle contexts are reused.
class MP4VideoTrackReader final {
  public:
    MP4VideoTrackReader(MP4Container& storage, TrackIndex track, std::string decoder,
                        std::any options, std::optional<PixelFormat> output_format,
                        utils::Schedule executor);
    ~MP4VideoTrackReader();

    MP4VideoTrackReader(const MP4VideoTrackReader&) = delete;
    MP4VideoTrackReader& operator=(const MP4VideoTrackReader&) = delete;

    utils::Task<std::shared_ptr<const Image>> read(utils::Fraction timestamp,
                                                   MP4Container::SearchMode mode);
    utils::Task<void> close();

  private:
    struct Context;
    class ContextLease;
    class ReadGuard;

    static constexpr std::size_t MaxDecoderContexts = 4;

    std::unique_ptr<Context> make_context();
    utils::Task<ContextLease> acquire_context();
    utils::Task<std::shared_ptr<const Image>> read_context(Context& context,
                                                           std::size_t target);
    void release_context(Context* context);
    void finish_read();
    static void clear_progress(Context& context);

    MP4Container& storage_;
    TrackIndex track_;
    std::string decoder_name_;
    std::any decoder_options_;
    std::optional<PixelFormat> output_format_;
    utils::Schedule executor_;

    mutable std::mutex mutex_;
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
