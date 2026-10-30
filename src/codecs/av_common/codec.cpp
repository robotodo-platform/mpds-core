#include "codec.hpp"
#include "mpds/codecs/utils.hpp"
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <thread>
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

struct Core {
    std::recursive_mutex mutex;
    CodecState state = CodecState::Configured;
    std::unique_ptr<CodecTransport> session;
    TransportFactory restart;
    utils::Schedule schedule;

    struct Output {
        TransportBuffer buffer;
        std::optional<CodecParameters> parameters;
    };

    std::deque<Output> outputs;
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    std::deque<std::variant<TransportBuffer, std::shared_ptr<Flush>>> commands;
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

void fail(const std::shared_ptr<Core>& core, std::exception_ptr error) {
    std::lock_guard lock(core->mutex);
    if (core->state == CodecState::Configured)
        core->abort(CodecState::Closed, error);
}

void deliver(const std::shared_ptr<Core>& core, TransportBuffer output,
             std::optional<CodecParameters> parameters) {
    if (!core->threshold || output.pts >= *core->threshold) {
        core->outputs.push_back({std::move(output), std::move(parameters)});
        core->changed->signal();
    }
}

utils::Task<void> pump(std::shared_ptr<Core> core) {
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
                    if (auto* input = std::get_if<TransportBuffer>(&command)) {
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

utils::Task<void> wait_flush(std::shared_ptr<Core> core, std::shared_ptr<Flush> ticket) {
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

    std::optional<CodecParameters> configure(TransportFactory factory,
                                             std::optional<CodecParameters> source = {}) {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        reset();
        auto session = spare_ ? std::move(spare_) : factory();
        std::optional<CodecParameters> expected;
        if (source)
            expected = session->configure_input(*source);
        auto create = [factory = std::move(factory), source]() {
            auto session = factory();
            if (source)
                (void)session->configure_input(*source);
            return session;
        };
        auto core = std::make_shared<Core>();
        core->session = std::move(session);
        core->restart = std::move(create);
        core->schedule = schedule_;
        core_ = core;
        task_ = std::make_unique<utils::Task<void>>(pump(std::move(core)));
        task_->start();
        return expected;
    }

    void send(TransportBuffer input, bool decoding) {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        if (decoding && core->needs_key && !input.keyframe)
            throw std::invalid_argument("decoder requires a key chunk after configure/flush");
        core->commands.emplace_back(std::move(input));
        core->idle = false;
        ++core->queued_inputs;
        if (decoding)
            core->needs_key = false;
        core->session->wake();
    }

    std::optional<Core::Output> try_receive() {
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
    std::shared_ptr<Core> checked() const {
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
    std::shared_ptr<Core> core_;
    std::unique_ptr<CodecTransport> spare_;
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
        const auto source = codec_parameters(config);
        const auto expected = driver_.configure(factory_, source);
        source_ = source;
        expected_ = *expected;
    }

    void decode(EncodedVideoChunk chunk) override {
        (void)chunk.timestamp.numerator();
        if (chunk.duration && *chunk.duration < utils::Fraction{})
            throw std::invalid_argument("chunk duration must not be negative");
        TransportBuffer input{convert_codec_packet(source_, expected_, std::move(chunk.data)),
                              chunk.timestamp,
                              chunk.decode_timestamp,
                              chunk.duration,
                              chunk.type == EncodedVideoChunkType::Key,
                              std::nullopt,
                              std::nullopt};
        driver_.send(std::move(input), true);
    }

    std::optional<VideoFrame> try_receive() override {
        auto output = driver_.try_receive();
        if (!output)
            return std::nullopt;
        if (output->buffer.frame)
            return std::move(output->buffer.frame);
        if (output->buffer.image)
            return VideoFrame(std::move(*output->buffer.image), output->buffer.pts,
                              output->buffer.duration);
        throw std::runtime_error("decoder returned bytes instead of a VideoFrame");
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
    Driver driver_;
    CodecParameters source_, expected_;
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
        TransportBuffer input;
        input.pts = frame.timestamp;
        input.duration = frame.duration;
        input.keyframe = options.key_frame;
        input.frame = std::move(frame);
        driver_.send(std::move(input), false);
    }

    std::optional<EncodedVideoChunkOutput> try_receive() override {
        auto output = driver_.try_receive();
        if (!output)
            return std::nullopt;
        auto& packet = output->buffer;
        auto& parameters = output->parameters;
        if (packet.image || packet.frame || !parameters)
            throw std::runtime_error("encoder did not provide encoded data/config");
        if (codec_parameters({config_.codec, {}, 0, 0}).codec != parameters->codec)
            throw std::runtime_error("encoder returned a different configured codec");
        auto description =
            parameters->extradata.empty() && parameters->bitstream_format == BitstreamFormat::AnnexB
                ? VideoDecoderConfig{config_.codec, {}, parameters->width, parameters->height}
                : decoder_config(*parameters);
        auto data = convert_codec_packet(*parameters, codec_parameters(description),
                                         std::move(packet.data));
        EncodedVideoChunkMetadata metadata;
        if (!metadata_ || *metadata_ != description) {
            metadata.decoder_config = description;
            metadata_ = std::move(description);
        }
        return EncodedVideoChunkOutput{
            {std::move(data), packet.pts, packet.duration,
             packet.keyframe ? EncodedVideoChunkType::Key : EncodedVideoChunkType::Delta,
             packet.dts},
            std::move(metadata)};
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
    Driver driver_;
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
