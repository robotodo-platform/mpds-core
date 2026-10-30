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
    std::function<void(TransportBuffer, std::optional<CodecParameters>)> output;
    std::function<void(std::exception_ptr)> error_callback;
    std::deque<std::variant<TransportBuffer, std::shared_ptr<Flush>>> commands;
    std::shared_ptr<Flush> flushing;
    std::size_t deliveries = 0, queued_inputs = 0;
    std::optional<utils::Fraction> threshold;
    bool needs_key = true;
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
        queued_inputs = 0;
        session.reset();
    }
};

void fail(const std::shared_ptr<Core>& core, std::exception_ptr error) {
    utils::Schedule schedule;
    {
        std::lock_guard lock(core->mutex);
        if (core->state != CodecState::Configured)
            return;
        core->abort(CodecState::Closed, error);
        schedule = core->schedule;
    }
    // User code never executes on a backend thread or inside the pump's
    // coroutine. It may destroy the codec safely from either callback.
    schedule([core, error] {
        std::function<void(std::exception_ptr)> callback;
        {
            std::lock_guard lock(core->mutex);
            callback = core->error_callback;
        }
        if (callback) {
            try {
                callback(error);
            } catch (...) {
                // Exceptions cannot escape a dispatcher callback.
            }
        }
    });
}

void deliver(const std::shared_ptr<Core>& core, TransportBuffer output,
             std::optional<CodecParameters> parameters) {
    ++core->deliveries;
    core->schedule(
        [core, output = std::move(output), parameters = std::move(parameters)]() mutable {
            std::function<void(TransportBuffer, std::optional<CodecParameters>)> callback;
            {
                std::lock_guard lock(core->mutex);
                if (core->state != CodecState::Configured)
                    return;
                if (!core->threshold || output.pts >= *core->threshold)
                    callback = core->output;
            }
            try {
                if (callback)
                    callback(std::move(output), std::move(parameters));
            } catch (...) {
                fail(core, std::current_exception());
                return;
            }
            std::lock_guard lock(core->mutex);
            --core->deliveries;
            if (core->session)
                core->session->wake();
        });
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
                    if (core->session->drained() && core->deliveries == 0) {
                        // GStreamer EOS is terminal for its pipeline. Recreate
                        // its private transport, retaining the public config,
                        // before resolving the reusable WebCodecs-style flush.
                        auto replacement = core->restart();
                        core->session = std::move(replacement);
                        core->complete(std::exchange(core->flushing, {}));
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
    Driver(utils::Schedule schedule,
           std::function<void(TransportBuffer, std::optional<CodecParameters>)> output,
           std::function<void(std::exception_ptr)> error)
        : schedule_(std::move(schedule)), output_(std::move(output)), error_(std::move(error)) {
        if (!schedule_ || !output_ || !error_)
            throw std::invalid_argument("codec requires a schedule, output and error callback");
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

    void configure(TransportFactory factory) {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        auto session = factory();
        reset();
        auto core = std::make_shared<Core>();
        core->session = std::move(session);
        core->restart = std::move(factory);
        core->schedule = schedule_;
        core->output = output_;
        core->error_callback = error_;
        core_ = core;
        task_ = std::make_unique<utils::Task<void>>(pump(std::move(core)));
        task_->start();
    }

    void send(TransportBuffer input, bool decoding) {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        if (decoding && core->needs_key && !input.keyframe)
            throw std::invalid_argument("decoder requires a key chunk after configure/flush");
        core->commands.emplace_back(std::move(input));
        ++core->queued_inputs;
        if (decoding)
            core->needs_key = false;
        core->session->wake();
    }

    utils::Task<void> flush() {
        auto core = checked();
        std::lock_guard lock(core->mutex);
        core->check();
        auto ticket = std::make_shared<Flush>();
        core->commands.emplace_back(ticket);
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
            core->error_callback = {};
            core->output = {};
            try {
                core->abort(next, aborted());
            } catch (...) {
                core->state = next;
                core->session.reset();
            }
        }
    }

    utils::Schedule schedule_;
    std::function<void(TransportBuffer, std::optional<CodecParameters>)> output_;
    std::function<void(std::exception_ptr)> error_;
    std::shared_ptr<Core> core_;
    std::unique_ptr<utils::Task<void>> task_;
    bool closed_ = false;
};

class Decoder final : public VideoDecoder {
  public:
    Decoder(VideoDecoderInit init, TransportFactory factory)
        : factory_(std::move(factory)),
          driver_(
              std::move(init.schedule),
              [callback = std::move(init.output)](TransportBuffer output,
                                                  std::optional<CodecParameters>) {
                  if (!callback)
                      throw std::logic_error("decoder output callback is missing");
                  if (output.frame) {
                      callback(std::move(*output.frame));
                  } else if (output.image) {
                      callback(VideoFrame(std::move(*output.image), output.pts, output.duration));
                  } else {
                      throw std::runtime_error("decoder returned bytes instead of a VideoFrame");
                  }
              },
              std::move(init.error)) {}

    CodecState state() const noexcept override {
        return driver_.state();
    }

    std::size_t decode_queue_size() const noexcept override {
        return driver_.queue_size();
    }

    void configure(VideoDecoderConfig config) override {
        const auto source = codec_parameters(config);
        auto expected = std::make_shared<CodecParameters>();
        auto factory = factory_;
        driver_.configure([factory, source, expected] {
            auto session = factory();
            *expected = session->configure_input(source);
            return session;
        });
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
        : factory_(std::move(factory)), config_(std::make_shared<VideoEncoderConfig>()),
          metadata_(std::make_shared<std::optional<VideoDecoderConfig>>()),
          driver_(
              std::move(init.schedule),
              [callback = std::move(init.output), configured = config_, previous = metadata_](
                  TransportBuffer output, std::optional<CodecParameters> parameters) {
                  if (!callback)
                      throw std::logic_error("encoder output callback is missing");
                  if (output.image || output.frame || !parameters)
                      throw std::runtime_error("encoder did not provide encoded data/config");
                  if (codec_parameters({configured->codec, {}, 0, 0}).codec != parameters->codec)
                      throw std::runtime_error("encoder returned a different configured codec");
                  auto description = parameters->extradata.empty() &&
                                             parameters->bitstream_format == BitstreamFormat::AnnexB
                                         ? VideoDecoderConfig{configured->codec,
                                                              {},
                                                              parameters->width,
                                                              parameters->height}
                                         : decoder_config(*parameters);
                  auto data = convert_codec_packet(*parameters, codec_parameters(description),
                                                   std::move(output.data));
                  EncodedVideoChunkMetadata metadata;
                  if (!*previous || **previous != description) {
                      metadata.decoder_config = description;
                      *previous = std::move(description);
                  }
                  callback(
                      {std::move(data), output.pts, output.duration,
                       output.keyframe ? EncodedVideoChunkType::Key : EncodedVideoChunkType::Delta,
                       output.dts},
                      std::move(metadata));
              },
              std::move(init.error)) {}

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
        *config_ = std::move(config);
        metadata_->reset();
    }

    void encode(VideoFrame frame, VideoEncoderEncodeOptions options) override {
        (void)frame.timestamp.numerator();
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("frame duration must not be negative");
        if (frame.width() != config_->width || frame.height() != config_->height)
            throw std::invalid_argument("frame dimensions do not match encoder configuration");
        TransportBuffer input;
        input.pts = frame.timestamp;
        input.duration = frame.duration;
        input.keyframe = options.key_frame;
        input.frame = std::move(frame);
        driver_.send(std::move(input), false);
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
    std::shared_ptr<VideoEncoderConfig> config_;
    std::shared_ptr<std::optional<VideoDecoderConfig>> metadata_;
    Driver driver_;
};

} // namespace

std::unique_ptr<VideoDecoder> make_video_decoder(VideoDecoderInit init, TransportFactory factory) {
    if (!init.output)
        throw std::invalid_argument("decoder output callback is required");
    return std::make_unique<Decoder>(std::move(init), std::move(factory));
}

std::unique_ptr<VideoEncoder> make_video_encoder(VideoEncoderInit init,
                                                 EncoderTransportFactory factory) {
    if (!init.output)
        throw std::invalid_argument("encoder output callback is required");
    return std::make_unique<Encoder>(std::move(init), std::move(factory));
}

} // namespace mpds::av::detail
