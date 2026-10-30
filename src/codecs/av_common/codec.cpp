#include "codec.hpp"
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace mpds::av::detail {
namespace {

std::exception_ptr aborted() {
    return std::make_exception_ptr(std::runtime_error("codec operation aborted"));
}

struct Flush {
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    bool done = false;
    std::exception_ptr error;
};

template <class Input, class Result>
struct Core {
    std::recursive_mutex mutex;
    CodecState state = CodecState::Configured;
    std::unique_ptr<CodecTransport<Input, Result>> session;
    std::function<std::unique_ptr<CodecTransport<Input, Result>>()> restart;
    utils::Schedule schedule;

    struct Output {
        Result buffer;
        std::optional<VideoDecoderConfig> parameters;
    };

    std::deque<Output> outputs;
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    std::deque<std::variant<Input, std::shared_ptr<Flush>>> commands;
    std::shared_ptr<Flush> flushing;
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
    if (!core->threshold || output.timestamp >= *core->threshold) {
        core->outputs.push_back({std::move(output), std::move(parameters)});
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
                    deliver(core, std::move(*output), core->session->output_parameters());

                if (core->flushing) {
                    if (core->session->drained()) {
                        // Reuse native decoder workers when the backend can
                        // flush its own state. Other backends restart after EOS.
                        if (!core->session->rewind())
                            core->session = core->restart();
                        core->idle = true;
                        core->complete(std::exchange(core->flushing, {}));
                        core->changed->signal();
                        continue;
                    }
                } else if (!core->commands.empty()) {
                    auto command = std::move(core->commands.front());
                    core->commands.pop_front();
                    if (auto* input = std::get_if<Input>(&command)) {
                        --core->queued_inputs;
                        core->session->submit(std::move(*input));
                    } else {
                        core->flushing = std::get<std::shared_ptr<Flush>>(std::move(command));
                        core->session->finish();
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

template <class Input, class Output>
class Driver {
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

    void configure(std::function<std::unique_ptr<CodecTransport<Input, Output>>()> factory,
                   std::optional<VideoDecoderConfig> source = {}) {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        reset();
        auto session = spare_ ? std::move(spare_) : factory();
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
        core->restart = std::move(create);
        core->schedule = schedule_;
        core_ = core;
        task_ = std::make_unique<utils::Task<void>>(pump(std::move(core)));
        task_->start();
    }

    void send(Input input) {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        if constexpr (std::is_same_v<Input, EncodedVideoChunk>) {
            if (core->needs_key && input.type != EncodedVideoChunkType::Key)
                throw std::invalid_argument("decoder requires a key chunk after configure/flush");
        }
        core->commands.emplace_back(std::move(input));
        core->idle = false;
        ++core->queued_inputs;
        if constexpr (std::is_same_v<Input, EncodedVideoChunk>)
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
                    if (core->session->rewind())
                        spare_ = std::move(core->session);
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
        if (next == CodecState::Closed)
            spare_.reset();
    }

    utils::Schedule schedule_;
    std::shared_ptr<Core<Input, Output>> core_;
    std::unique_ptr<CodecTransport<Input, Output>> spare_;
    std::unique_ptr<utils::Task<void>> task_;
    bool closed_ = false;
};

class Decoder final : public VideoDecoder {
  public:
    Decoder(VideoDecoderInit init, TransportFactory factory)
        : factory_(std::move(factory)), driver_(std::move(init.schedule)) {}

    CodecState state() const noexcept override {
        return driver_.state();
    }

    std::size_t decode_queue_size() const noexcept override {
        return driver_.queue_size();
    }

    void configure(VideoDecoderConfig config) override {
        driver_.configure(factory_, std::move(config));
    }

    void decode(EncodedVideoChunk chunk) override {
        (void)chunk.timestamp.numerator();
        if (chunk.duration && *chunk.duration < utils::Fraction{})
            throw std::invalid_argument("chunk duration must not be negative");
        driver_.send(std::move(chunk));
    }

    std::optional<VideoFrame> try_receive() override {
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
    }

    void close() noexcept override {
        driver_.close();
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) override {
        driver_.threshold(timestamp);
    }

  private:
    TransportFactory factory_;
    Driver<EncodedVideoChunk, VideoFrame> driver_;
};

class Encoder final : public VideoEncoder {
  public:
    Encoder(VideoEncoderInit init, EncoderTransportFactory factory)
        : factory_(std::move(factory)), driver_(std::move(init.schedule)) {}

    CodecState state() const noexcept override {
        return driver_.state();
    }

    std::size_t encode_queue_size() const noexcept override {
        return driver_.queue_size();
    }

    void configure(VideoEncoderConfig config) override {
        if (!config.width || !config.height || config.codec.empty() ||
            (config.bitrate && !*config.bitrate) ||
            (config.framerate && (!std::isfinite(*config.framerate) || *config.framerate <= 0)))
            throw std::invalid_argument("invalid video encoder configuration");
        auto factory = factory_;
        driver_.configure([factory, config] { return factory(config); });
        config_ = std::move(config);
        metadata_.reset();
    }

    void encode(VideoFrame frame, VideoEncoderEncodeOptions options) override {
        (void)frame.timestamp.numerator();
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("frame duration must not be negative");
        if (frame.width() != config_.width || frame.height() != config_.height)
            throw std::invalid_argument("frame dimensions do not match encoder configuration");
        driver_.send(EncoderInput{std::move(frame), options});
    }

    std::optional<EncodedVideoChunkOutput> try_receive() override {
        auto output = driver_.try_receive();
        if (!output)
            return std::nullopt;
        auto& packet = output->buffer;
        auto& parameters = output->parameters;
        if (!parameters)
            throw std::runtime_error("encoder did not provide encoded data/config");
        const auto& expected = config_.codec;
        const auto& actual = parameters->codec;
        const bool same_codec =
            (expected.starts_with("avc1.") || expected.starts_with("avc3."))
                ? (actual.starts_with("avc1.") || actual.starts_with("avc3."))
            : (expected.starts_with("hvc1.") || expected.starts_with("hev1."))
                ? (actual.starts_with("hvc1.") || actual.starts_with("hev1."))
            : expected.starts_with("av01.") ? actual.starts_with("av01.")
                                             : expected == actual;
        if (!same_codec)
            throw std::runtime_error("encoder returned a different configured codec");
        auto description = *parameters;
        EncodedVideoChunkMetadata metadata;
        if (!metadata_ || *metadata_ != description) {
            metadata.decoder_config = description;
            metadata_ = std::move(description);
        }
        return EncodedVideoChunkOutput{std::move(packet), std::move(metadata)};
    }

    utils::Task<void> wait_for_output() override {
        return driver_.wait_for_output();
    }

    utils::Task<void> flush() override {
        return driver_.flush();
    }

    void reset() override {
        driver_.reset();
    }

    void close() noexcept override {
        driver_.close();
    }

  private:
    EncoderTransportFactory factory_;
    VideoEncoderConfig config_;
    std::optional<VideoDecoderConfig> metadata_;
    Driver<EncoderInput, EncodedVideoChunk> driver_;
};

} // namespace

std::unique_ptr<VideoDecoder> make_video_decoder(VideoDecoderInit init, TransportFactory factory) {
    return std::make_unique<Decoder>(std::move(init), std::move(factory));
}

std::unique_ptr<VideoEncoder> make_video_encoder(VideoEncoderInit init,
                                                 EncoderTransportFactory factory) {
    return std::make_unique<Encoder>(std::move(init), std::move(factory));
}

} // namespace mpds::av::detail
