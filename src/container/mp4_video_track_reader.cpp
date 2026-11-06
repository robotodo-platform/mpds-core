#include "mp4_video_track_reader.hpp"

#include "../utils/async_event.hpp"

#include <exception>
#include <map>
#include <stdexcept>
#include <utility>

namespace mpds::av {

struct MP4VideoTrackReader::Context {
    std::unique_ptr<VideoDecoder> decoder;
    std::optional<std::size_t> next;
    std::optional<VideoFrame> last;
    std::map<utils::Fraction, std::shared_ptr<const Image>> future;
    std::unique_ptr<utils::Task<void>> flush;
    bool interrupted = false;
};

class MP4VideoTrackReader::ContextLease {
  public:
    ContextLease(MP4VideoTrackReader& owner, Context& context)
        : owner_(&owner), context_(&context) {}

    ContextLease(ContextLease&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          context_(std::exchange(other.context_, nullptr)) {}

    ContextLease& operator=(ContextLease&& other) noexcept {
        if (this != &other) {
            release();
            owner_ = std::exchange(other.owner_, nullptr);
            context_ = std::exchange(other.context_, nullptr);
        }
        return *this;
    }

    ContextLease(const ContextLease&) = delete;
    ContextLease& operator=(const ContextLease&) = delete;

    ~ContextLease() {
        release();
    }

    Context& get() const {
        return *context_;
    }

  private:
    void release() {
        if (owner_)
            owner_->release_context(std::exchange(context_, nullptr));
        owner_ = nullptr;
    }

    MP4VideoTrackReader* owner_;
    Context* context_;
};

class MP4VideoTrackReader::ReadGuard {
  public:
    explicit ReadGuard(MP4VideoTrackReader& owner) : owner_(&owner) {}
    ReadGuard(const ReadGuard&) = delete;
    ReadGuard& operator=(const ReadGuard&) = delete;
    ~ReadGuard() {
        if (owner_)
            owner_->finish_read();
    }

  private:
    MP4VideoTrackReader* owner_;
};

MP4VideoTrackReader::MP4VideoTrackReader(MP4Container& storage, TrackIndex track,
                                         std::string decoder, std::any options,
                                         std::optional<PixelFormat> output_format,
                                         utils::Schedule executor)
    : storage_(storage), track_(track), decoder_name_(std::move(decoder)),
      decoder_options_(std::move(options)), output_format_(output_format),
      executor_(std::move(executor)),
      context_available_(std::make_shared<utils::AsyncEvent>()),
      reads_drained_(std::make_shared<utils::AsyncEvent>()) {
    if (!executor_)
        throw std::invalid_argument("video track reader requires an executor");
    auto context = make_context();
    available_.push_back(context.get());
    contexts_.push_back(std::move(context));
}

MP4VideoTrackReader::~MP4VideoTrackReader() {
    std::vector<std::unique_ptr<Context>> contexts;
    {
        std::lock_guard lock(mutex_);
        if (active_reads_ != 0 || (closing_ && !closed_))
            std::terminate();
        closed_ = true;
        contexts = std::move(contexts_);
        available_.clear();
    }
    for (auto& context : contexts)
        if (context->decoder)
            context->decoder->close();
}

std::unique_ptr<MP4VideoTrackReader::Context> MP4VideoTrackReader::make_context() {
    auto context = std::make_unique<Context>();
    context->decoder = make_video_decoder(decoder_name_, decoder_options_, executor_);
    if (!context->decoder)
        throw std::runtime_error("video decoder factory returned null");
    if (output_format_)
        context->decoder->set_output_pixel_format(*output_format_);
    if (context->decoder->state() == CodecState::Closed)
        throw std::invalid_argument("video decoder is closed");
    return context;
}

utils::Task<MP4VideoTrackReader::ContextLease> MP4VideoTrackReader::acquire_context() {
    for (;;) {
        const auto observed = context_available_->version();
        bool create = false;
        {
            std::lock_guard lock(mutex_);
            if (!available_.empty()) {
                auto* context = available_.back();
                available_.pop_back();
                co_return ContextLease{*this, *context};
            }
            if (contexts_.size() + creating_ < MaxDecoderContexts) {
                ++creating_;
                create = true;
            }
        }

        if (create) {
            std::unique_ptr<Context> context;
            try {
                context = make_context();
            } catch (...) {
                {
                    std::lock_guard lock(mutex_);
                    --creating_;
                }
                context_available_->signal();
                throw;
            }
            Context* result = context.get();
            {
                std::lock_guard lock(mutex_);
                --creating_;
                contexts_.push_back(std::move(context));
            }
            co_return ContextLease{*this, *result};
        }

        co_await context_available_->wait(observed, executor_);
    }
}

void MP4VideoTrackReader::release_context(Context* context) {
    {
        std::lock_guard lock(mutex_);
        available_.push_back(context);
    }
    context_available_->signal();
}

void MP4VideoTrackReader::finish_read() {
    bool drained = false;
    {
        std::lock_guard lock(mutex_);
        if (active_reads_ == 0)
            std::terminate();
        drained = --active_reads_ == 0;
    }
    if (drained)
        reads_drained_->signal();
}

void MP4VideoTrackReader::clear_progress(Context& context) {
    context.flush.reset();
    context.next.reset();
    context.last.reset();
    context.future.clear();
    context.interrupted = false;
}

utils::Task<std::shared_ptr<const Image>>
MP4VideoTrackReader::read(utils::Fraction timestamp, MP4Container::SearchMode mode) {
    {
        std::lock_guard lock(mutex_);
        if (closing_ || closed_)
            throw std::logic_error("video track reader is closed");
        ++active_reads_;
    }
    ReadGuard guard{*this};
    const auto target = storage_.find_sample_index(track_, timestamp, mode);
    if (!target)
        co_return nullptr;
    auto context = co_await acquire_context();
    co_return co_await read_context(context.get(), *target);
}

utils::Task<std::shared_ptr<const Image>>
MP4VideoTrackReader::read_context(Context& context, std::size_t target) {
    auto& decoder = *context.decoder;
    const bool interrupted = context.interrupted;
    if (interrupted)
        clear_progress(context);

    if (decoder.state() == CodecState::Closed)
        throw std::logic_error("video decoder is closed");

    const auto target_pts = storage_.presentation_time(track_, target);
    const auto sync = storage_.find_decode_start_index(track_, target);
    if (!sync)
        throw std::runtime_error("no preceding sync sample");
    const bool backwards = context.last && target_pts < context.last->timestamp;
    const bool jump = context.next && *sync > *context.next &&
                      !context.future.contains(target_pts);
    if (interrupted || !context.next || backwards || jump) {
        clear_progress(context);
        decoder.reset();
        context.next = *sync;
    }

    struct ReadProgress {
        Context& context;
        bool complete = false;
        ~ReadProgress() {
            if (!complete)
                context.interrupted = true;
        }
    } progress{context};

    try {
        decoder.set_output_timestamp_threshold(target_pts);
        auto accept = [&](utils::Fraction pts, std::shared_ptr<const Image> image) {
            context.last = VideoFrame{std::move(image), pts, {}};
            context.future.erase(context.future.begin(), context.future.lower_bound(pts));
            context.future.erase(pts);
        };
        if (!context.last || context.last->timestamp != target_pts) {
            if (auto cached = context.future.find(target_pts); cached != context.future.end()) {
                accept(target_pts, std::move(cached->second));
            } else {
                while (!context.last || context.last->timestamp != target_pts) {
                    while (auto value = decoder.try_receive()) {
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
                            "decoder did not produce requested MPDS sample");
                    }
                    if (*context.next < storage_.count(track_)) {
                        auto sample = storage_.read_video_sample(
                            track_, *context.next,
                            decoder.state() == CodecState::Unconfigured);
                        decoder.decode(std::move(sample));
                        ++*context.next;
                        if (decoder.decode_queue_size() != 0)
                            co_await utils::schedule_on(executor_);
                    } else if (!context.flush) {
                        context.flush = std::make_unique<utils::Task<void>>(decoder.flush());
                        context.flush->start();
                    } else {
                        co_await decoder.wait_for_output();
                    }
                }
            }
        }
        progress.complete = true;
        co_return context.last ? context.last->image : nullptr;
    } catch (...) {
        clear_progress(context);
        context.interrupted = true;
        progress.complete = true;
        throw;
    }
}

utils::Task<void> MP4VideoTrackReader::close() {
    {
        std::lock_guard lock(mutex_);
        if (closed_)
            co_return;
        closing_ = true;
    }
    co_await utils::schedule_on(executor_);

    std::vector<std::unique_ptr<Context>> contexts;
    for (;;) {
        const auto observed = reads_drained_->version();
        {
            std::lock_guard lock(mutex_);
            if (closed_)
                co_return;
            if (active_reads_ == 0) {
                closed_ = true;
                contexts = std::move(contexts_);
                available_.clear();
                break;
            }
        }
        co_await reads_drained_->wait(observed, executor_);
    }

    for (auto& context : contexts)
        if (context->decoder)
            context->decoder->close();
}

} // namespace mpds::av
