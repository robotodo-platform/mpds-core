#include "backend.hpp"
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace mpds::av::gstreamer_detail {
namespace {

std::exception_ptr aborted() {
    return std::make_exception_ptr(std::runtime_error("codec operation aborted"));
}

template <class Input, class Output> using Session = Backend<std::is_same_v<Input, EncoderInput>>;

class Flush {
  public:
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    bool done = false;
    std::exception_ptr error;
};

template <class Input, class Output> struct Reconfigure {
    std::function<std::unique_ptr<Session<Input, Output>>()> create;
    std::optional<VideoDecoderConfig> decoder;
    std::optional<VideoEncoderConfig> encoder;
};

template <class Input, class Result> class Core {
  public:
    std::recursive_mutex mutex;
    CodecState state = CodecState::Configured;
    std::unique_ptr<Session<Input, Result>> session;
    std::function<std::unique_ptr<Session<Input, Result>>()> restart;
    std::optional<VideoDecoderConfig> source;
    utils::Schedule schedule;

    struct Output {
        Result buffer;
        std::optional<VideoDecoderConfig> parameters;
        std::shared_ptr<const VideoEncoderConfig> requested;
        std::size_t generation = 0;
    };

    std::deque<Output> outputs;
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    using Change = Reconfigure<Input, Result>;
    std::deque<std::variant<Input, std::shared_ptr<Flush>, Change>> commands;
    std::shared_ptr<Flush> flushing;
    std::optional<Change> reconfiguring;
    std::shared_ptr<const VideoEncoderConfig> requested;
    std::size_t generation = 0;
    std::size_t queued_inputs = 0;
    std::optional<utils::Fraction> threshold;
    bool needs_key = true;
    bool idle = false; // Last flush has completed and no new input was submitted.
    std::exception_ptr error;

    void check() const {
        if (error)
            std::rethrow_exception(error);
        if (state != CodecState::Configured)
            throw std::logic_error("codec is not configured");
    }

    void complete(const std::shared_ptr<Flush>& ticket, std::exception_ptr failure = {}) {
        ticket->error = failure;
        ticket->done = true;
        ticket->changed->signal();
    }

    void abort(CodecState next, std::exception_ptr failure) {
        state = next;
        error = failure;
        if (flushing)
            complete(std::exchange(flushing, {}), failure);
        for (auto& command : commands)
            if (auto* ticket = std::get_if<std::shared_ptr<Flush>>(&command))
                complete(*ticket, failure);
        commands.clear();
        reconfiguring.reset();
        outputs.clear();
        queued_inputs = 0;
        session.reset();
        changed->signal();
    }
};

template <class Input, class Output>
void fail(const std::shared_ptr<Core<Input, Output>>& core, std::exception_ptr error) {
    std::lock_guard lock(core->mutex);
    if (core->state == CodecState::Configured)
        core->abort(CodecState::Closed, error);
}

template <class Input, class Output>
void deliver(const std::shared_ptr<Core<Input, Output>>& core, Output output,
             std::optional<VideoDecoderConfig> parameters) {
    if constexpr (std::is_same_v<Input, EncoderInput>) {
        if (!parameters)
            throw std::runtime_error("GStreamer encoder output omitted codec configuration");
        if (core->requested && !core->requested->codec_id.empty() &&
            parameters->codec_id != core->requested->codec_id)
            throw std::runtime_error("GStreamer encoder did not satisfy requested codec " +
                                     core->requested->codec_id + "; produced " +
                                     parameters->codec_id);
    }
    if (!core->threshold || output.timestamp >= *core->threshold) {
        core->outputs.push_back(
            {std::move(output), std::move(parameters), core->requested, core->generation});
        core->changed->signal();
    }
}

template <class Input, class Output>
utils::Task<void> pump(std::shared_ptr<Core<Input, Output>> core) {
    co_await utils::schedule_on(core->schedule);
    try {
        while (true) {
            std::uint64_t observed;
            {
                std::lock_guard lock(core->mutex);
                if (core->state != CodecState::Configured)
                    co_return;
                observed = core->session->activity_version();
                while (auto output = core->threshold
                                         ? core->session->drain_at_or_after(*core->threshold)
                                         : core->session->drain())
                    deliver(core, std::move(*output), core->session->output_config());

                if (core->flushing) {
                    if (core->session->drained()) {
                        if (core->reconfiguring) {
                            auto change = std::move(*core->reconfiguring);
                            auto next = change.create();
                            if (change.decoder)
                                next->configure_input(*change.decoder);
                            if constexpr (std::is_same_v<Input, Packet>)
                                next->set_output_timestamp_threshold(core->threshold);
                            core->session = std::move(next);
                            core->restart = [change]() {
                                auto session = change.create();
                                if (change.decoder)
                                    session->configure_input(*change.decoder);
                                return session;
                            };
                            core->source = change.decoder;
                            core->requested = change.encoder ? std::make_shared<VideoEncoderConfig>(
                                                                   std::move(*change.encoder))
                                                             : nullptr;
                            ++core->generation;
                            core->reconfiguring.reset();
                        } else if (!core->session->rewind()) {
                            // Preserve native decoder workers when safe.
                            core->session = core->restart();
                            if constexpr (std::is_same_v<Input, Packet>)
                                core->session->set_output_timestamp_threshold(core->threshold);
                        }
                        core->idle = true;
                        if (auto ticket = std::exchange(core->flushing, {}))
                            core->complete(ticket);
                        core->changed->signal();
                        continue;
                    }
                } else if (!core->commands.empty()) {
                    auto command = std::move(core->commands.front());
                    core->commands.pop_front();
                    if (auto* input = std::get_if<Input>(&command)) {
                        --core->queued_inputs;
                        core->session->submit(std::move(*input));
                    } else if (auto* ticket = std::get_if<std::shared_ptr<Flush>>(&command)) {
                        core->flushing = std::move(*ticket);
                        core->session->finish();
                    } else {
                        core->reconfiguring =
                            std::get<typename Core<Input, Output>::Change>(std::move(command));
                        core->session->finish();
                        // A configuration change shares the drain barrier
                        // but has no external completion ticket.
                        core->flushing = std::make_shared<Flush>();
                    }
                    continue;
                }
            }
            // Session lifetime is owned by this pump while it is running.
            // reset/close cancel the pump before releasing the transport.
            co_await core->session->wait_for_activity(observed, core->schedule);
        }
    } catch (...) {
        fail(core, std::current_exception());
    }
}

template <class Input, class Output>
utils::Task<void> wait_flush(std::shared_ptr<Core<Input, Output>> core,
                             std::shared_ptr<Flush> ticket) {
    while (true) {
        const auto observed = ticket->changed->version();
        {
            std::lock_guard lock(core->mutex);
            if (ticket->done) {
                if (ticket->error)
                    std::rethrow_exception(ticket->error);
                co_return;
            }
        }
        co_await ticket->changed->wait(observed, core->schedule);
    }
}

template <class Input, class Output> class Driver {
  public:
    explicit Driver(utils::Schedule schedule) : schedule_(std::move(schedule)) {
        if (!schedule_)
            throw std::invalid_argument("codec requires an async schedule");
        const auto caller = std::this_thread::get_id();
        auto dispatching = std::make_shared<std::atomic<bool>>(true);
        try {
            schedule_([dispatching, caller] {
                if (dispatching->load() && std::this_thread::get_id() == caller)
                    throw std::invalid_argument("codec schedule must dispatch asynchronously");
            });
        } catch (...) {
            dispatching->store(false);
            throw;
        }
        dispatching->store(false);
    }

    ~Driver() {
        close();
    }

    CodecState state() const noexcept {
        if (!core_)
            return closed_ ? CodecState::Closed : CodecState::Unconfigured;
        std::lock_guard lock(core_->mutex);
        return core_->state;
    }

    std::size_t queue_size() const noexcept {
        if (!core_)
            return 0;
        std::lock_guard lock(core_->mutex);
        return core_->queued_inputs;
    }

    void configure(std::function<std::unique_ptr<Session<Input, Output>>()> factory,
                   std::optional<VideoDecoderConfig> source = {},
                   std::optional<VideoEncoderConfig> requested = {}) {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        reset();
        // A rewound decoder can only be reused with the same codec headers.
        // A different codec or codec_data requires a newly negotiated graph.
        const bool compatible = spare_ && source && spare_source_ && *spare_source_ == *source;
        if (!compatible)
            spare_.reset();
        auto session = compatible ? std::move(spare_) : factory();
        spare_.reset();
        spare_source_.reset();
        if (source)
            session->configure_input(*source);
        auto create = [factory = std::move(factory), source]() {
            auto session = factory();
            if (source)
                (void)session->configure_input(*source);
            return session;
        };
        auto core = std::make_shared<Core<Input, Output>>();
        core->session = std::move(session);
        core->source = source;
        core->restart = std::move(create);
        core->requested =
            requested ? std::make_shared<VideoEncoderConfig>(std::move(*requested)) : nullptr;
        core->schedule = schedule_;
        core_ = core;
        task_ = std::make_unique<utils::Task<void>>(pump(std::move(core)));
        task_->start();
    }

    void reconfigure(std::function<std::unique_ptr<Session<Input, Output>>()> factory,
                     std::optional<VideoDecoderConfig> source = {},
                     std::optional<VideoEncoderConfig> requested = {}) {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        core->commands.emplace_back(typename Core<Input, Output>::Change{
            std::move(factory), std::move(source), std::move(requested)});
        core->idle = false;
        if constexpr (std::is_same_v<Input, Packet>)
            core->needs_key = true;
        core->session->wake();
    }

    void send(Input input) {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        if constexpr (std::is_same_v<Input, Packet>) {
            if (core->needs_key && input.type != PacketType::Key)
                throw std::invalid_argument("decoder requires a key chunk after configure/flush");
        }
        core->commands.emplace_back(std::move(input));
        core->idle = false;
        ++core->queued_inputs;
        if constexpr (std::is_same_v<Input, Packet>)
            core->needs_key = false;
        core->session->wake();
    }

    std::optional<typename Core<Input, Output>::Output> try_receive() {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        if (core->outputs.empty())
            return std::nullopt;
        auto output = std::move(core->outputs.front());
        core->outputs.pop_front();
        return output;
    }

    utils::Task<void> wait_for_output() {
        auto core = checked();
        const auto observed = core->changed->version();
        bool idle;
        {
            std::lock_guard lock(core->mutex);
            core->check();
            if (!core->outputs.empty())
                co_return;
            idle = core->idle;
        }
        // A completed flush may have signalled before its waiter resumed.
        // Yield once so that pending flush continuations cannot be starved.
        if (idle)
            co_await utils::schedule_on(core->schedule);
        else
            co_await core->changed->wait(observed, core->schedule);
        std::lock_guard lock(core->mutex);
        core->check();
    }

    utils::Task<void> flush() {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        auto ticket = std::make_shared<Flush>();
        core->commands.emplace_back(ticket);
        core->idle = false;
        core->needs_key = true;
        core->session->wake();
        return wait_flush(std::move(core), std::move(ticket));
    }

    void threshold(std::optional<utils::Fraction> timestamp) {
        if (timestamp)
            (void)timestamp->numerator();
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        core->threshold = timestamp;
        if constexpr (std::is_same_v<Input, Packet>)
            core->session->set_output_timestamp_threshold(timestamp);
        core->session->wake();
    }

    void reset() {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        discard(CodecState::Unconfigured);
    }

    void close() noexcept {
        closed_ = true;
        discard(CodecState::Closed);
    }

  private:
    std::shared_ptr<Core<Input, Output>> checked() const {
        if (!core_)
            throw std::logic_error("codec is not configured");
        return core_;
    }

    void discard(CodecState next) noexcept {
        task_.reset();
        if (auto core = std::exchange(core_, {})) {
            std::lock_guard lock(core->mutex);
            if (next == CodecState::Unconfigured && core->session && !core->error) {
                try {
                    if (core->session->rewind()) {
                        spare_source_ = core->source;
                        spare_ = std::move(core->session);
                    }
                } catch (...) {
                    // A failed rewind cannot prevent pending flush cancellation.
                    // Destroy this session and construct a new one next time.
                }
            }
            try {
                core->abort(next, aborted());
            } catch (...) {
                core->state = next;
                core->session.reset();
            }
        }
        if (next == CodecState::Closed) {
            spare_.reset();
            spare_source_.reset();
        }
    }

    utils::Schedule schedule_;
    std::shared_ptr<Core<Input, Output>> core_;
    std::unique_ptr<Session<Input, Output>> spare_;
    std::optional<VideoDecoderConfig> spare_source_;
    std::unique_ptr<utils::Task<void>> task_;
    bool closed_ = false;
};

class Decoder final : public VideoDecoder {
  public:
    Decoder(utils::Schedule init,
            std::function<std::unique_ptr<DecoderBackend>(const VideoDecoderConfig&, PixelFormat)>
                factory)
        : factory_(std::move(factory)), driver_(std::move(init)) {}

    CodecState state() const noexcept override {
        return driver_.state();
    }

    std::size_t decode_queue_size() const noexcept override {
        return driver_.queue_size();
    }

    void decode(VideoSample sample) override {
        if (!sample.config && !sample.packet)
            throw std::invalid_argument("empty video sample");
        if (sample.config) {
            auto config = std::move(*sample.config);
            auto factory = factory_;
            auto create = [factory, config, mode = output_pixel_format_] {
                return factory(config, mode);
            };
            if (driver_.state() == CodecState::Configured)
                driver_.reconfigure(std::move(create), config);
            else {
                driver_.configure(std::move(create), config);
                if (threshold_)
                    driver_.threshold(threshold_);
            }
        }
        if (!sample.packet)
            return;
        auto& chunk = *sample.packet;
        (void)chunk.timestamp.numerator();
        if (chunk.duration && *chunk.duration < utils::Fraction{})
            throw std::invalid_argument("chunk duration must not be negative");
        driver_.send(std::move(chunk));
    }

    std::optional<VideoFrame> try_receive() override {
        if (driver_.state() == CodecState::Unconfigured)
            return std::nullopt;
        auto output = driver_.try_receive();
        if (!output)
            return std::nullopt;
        return std::move(output->buffer);
    }

    utils::Task<void> wait_for_output() override {
        return driver_.wait_for_output();
    }

    utils::Task<void> flush() override {
        return driver_.flush();
    }

    void reset() override {
        driver_.reset();
        threshold_.reset();
    }

    void close() noexcept override {
        driver_.close();
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) override {
        if (driver_.state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        threshold_ = timestamp;
        if (driver_.state() == CodecState::Configured)
            driver_.threshold(timestamp);
    }

    void set_output_pixel_format(PixelFormat mode) override {
        if (driver_.state() != CodecState::Unconfigured)
            throw std::logic_error("decoder output pixel format must be selected before configure");
        output_pixel_format_ = mode;
    }

  private:
    std::function<std::unique_ptr<DecoderBackend>(const VideoDecoderConfig&, PixelFormat)> factory_;
    PixelFormat output_pixel_format_ = PixelFormat::RGB;
    std::optional<utils::Fraction> threshold_;
    Driver<Packet, VideoFrame> driver_;
};

class Encoder final : public VideoEncoder {
  public:
    Encoder(utils::Schedule init,
            std::function<std::unique_ptr<EncoderBackend>(const VideoEncoderConfig&)> factory)
        : factory_(std::move(factory)), driver_(std::move(init)) {}

    CodecState state() const noexcept override {
        return driver_.state();
    }

    std::size_t encode_queue_size() const noexcept override {
        return driver_.queue_size();
    }

    void configure(VideoEncoderConfig config) override {
        if (!config.width || !config.height || (config.bitrate && !*config.bitrate) ||
            (config.framerate && (!std::isfinite(*config.framerate) || *config.framerate <= 0)))
            throw std::invalid_argument("invalid video encoder configuration");
        auto factory = factory_;
        auto create = [factory, config] { return factory(config); };
        if (driver_.state() == CodecState::Configured)
            driver_.reconfigure(std::move(create), {}, config);
        else
            driver_.configure(std::move(create), {}, config);
        config_ = std::move(config);
    }

    void encode(VideoFrame frame, VideoEncoderEncodeOptions options) override {
        (void)frame.timestamp.numerator();
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("frame duration must not be negative");
        if (!frame.image || frame.image->width() != config_.width ||
            frame.image->height() != config_.height ||
            frame.image->pixel_format() != config_.input_pixel_format)
            throw std::invalid_argument("frame dimensions do not match encoder configuration");
        driver_.send(EncoderInput{std::move(frame), options});
    }

    std::optional<VideoSample> try_receive() override {
        auto output = driver_.try_receive();
        if (!output)
            return std::nullopt;
        auto& packet = output->buffer;
        auto& parameters = output->parameters;
        if (!parameters)
            throw std::runtime_error("encoder did not provide encoded data/config");
        auto description = *parameters;
        VideoSample sample;
        if (!metadata_ || *metadata_ != description || !last_generation_ ||
            *last_generation_ != output->generation) {
            sample.config = description;
            metadata_ = std::move(description);
        }
        last_generation_ = output->generation;
        sample.packet = std::move(packet);
        return sample;
    }

    utils::Task<void> wait_for_output() override {
        return driver_.wait_for_output();
    }

    utils::Task<void> flush() override {
        return driver_.flush();
    }

    void reset() override {
        driver_.reset();
        metadata_.reset();
        last_generation_.reset();
    }

    void close() noexcept override {
        driver_.close();
    }

  private:
    std::function<std::unique_ptr<EncoderBackend>(const VideoEncoderConfig&)> factory_;
    VideoEncoderConfig config_;
    std::optional<VideoDecoderConfig> metadata_;
    std::optional<std::size_t> last_generation_;
    Driver<EncoderInput, Packet> driver_;
};

} // namespace

std::unique_ptr<VideoDecoder>
make_decoder(utils::Schedule init,
             std::function<std::unique_ptr<DecoderBackend>(const VideoDecoderConfig&, PixelFormat)>
                 factory) {
    return std::make_unique<Decoder>(std::move(init), std::move(factory));
}

std::unique_ptr<VideoEncoder>
make_encoder(utils::Schedule init,
             std::function<std::unique_ptr<EncoderBackend>(const VideoEncoderConfig&)> factory) {
    return std::make_unique<Encoder>(std::move(init), std::move(factory));
}

} // namespace mpds::av::gstreamer_detail
