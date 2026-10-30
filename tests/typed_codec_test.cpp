#include "../src/codecs/av_common/codec.hpp"
#include "test_executor.hpp"
#include "typed_codec_fakes.hpp"
#include <cassert>
#include <chrono>
#include <deque>
#include <future>

using namespace mpds;
using namespace mpds::av;

namespace {
template <class F> void rejects(F fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

struct Counts {
    std::atomic<unsigned> alive = 0;
};

// This controlled transport tests the production async-pull/lifecycle driver;
// it makes no claim about any native or browser codec implementation.
template <bool Encoding>
class Transport final : public std::conditional_t<Encoding, av::detail::EncoderTransport,
                                                  av::detail::DecoderTransport> {
    using Input = std::conditional_t<Encoding, av::detail::EncoderInput, EncodedVideoChunk>;
    using Output = std::conditional_t<Encoding, EncodedVideoChunk, VideoFrame>;
  public:
    Transport(std::shared_ptr<Counts> counts, bool bad_rewind = false)
        : counts_(std::move(counts)), bad_rewind_(bad_rewind) {
        ++counts_->alive;
    }

    ~Transport() {
        --counts_->alive;
    }

    void submit(Input input) override {
        if constexpr (Encoding) {
            outputs_.emplace_back(Bytes{test::pixel(input.frame.image())},
                                  input.frame.timestamp, input.frame.duration,
                                  input.options.key_frame ? EncodedVideoChunkType::Key
                                                          : EncodedVideoChunkType::Delta);
        } else {
            if (!input.data.empty() && input.data[0] == 255)
                throw std::runtime_error("backend failure");
            outputs_.emplace_back(test::gray(input.data.at(0)), input.timestamp, input.duration);
        }
        this->notify_activity();
    }

    std::optional<Output> drain() override {
        if (outputs_.empty())
            return {};
        auto output = std::move(outputs_.front());
        outputs_.pop_front();
        return output;
    }

    void finish() override {
        finished_ = true;
        this->notify_activity();
    }

    bool drained() const override {
        return finished_ && outputs_.empty();
    }

    bool rewind() override {
        if (bad_rewind_)
            throw std::runtime_error("backend rewind failed");
        return false;
    }

    void configure_input(const CodecParameters&) override {}

    std::optional<CodecParameters> output_parameters() const override {
        if constexpr (Encoding)
            return CodecParameters{CodecId::MJPEG, {}, BitstreamFormat::JPEG, 1, 1};
        return std::nullopt;
    }

  private:
    std::shared_ptr<Counts> counts_;
    bool finished_ = false, bad_rewind_ = false;
    std::deque<Output> outputs_;
};
} // namespace

int main() {
    // Native backend frames retain their owner without eagerly mapping pixels.
    int materializations = 0;
    VideoFrame native(
        [&] {
            ++materializations;
            return test::gray(42);
        },
        1, 1, utils::Fraction(1, 25));
    assert(native.width() == 1 && native.height() == 1 && materializations == 0);
    assert(test::pixel(native.image()) == 42 && materializations == 1);
    assert(test::pixel(std::move(native).into_image()) == 42 && materializations == 1);

    TestExecutor executor;
    auto counts = std::make_shared<Counts>();
    std::vector<int> pixels;
    std::vector<utils::Fraction> timestamps;
    auto decoder = av::detail::make_video_decoder(
        {executor.schedule()}, [counts] { return std::make_unique<Transport<false>>(counts); });
    assert(decoder->state() == CodecState::Unconfigured && decoder->decode_queue_size() == 0);
    rejects([&] { decoder->decode({{1}, utils::Fraction(1, 3)}); });
    decoder->configure({"mjpeg", {}, 1, 1});
    auto first_output = decoder->wait_for_output();
    first_output.start();
    decoder->decode({{1}, utils::Fraction(1, 3)});
    first_output.get();
    auto first = decoder->flush(); // queues the barrier before Task::start()
    decoder->decode({{2}, utils::Fraction(2, 3)});
    auto second = decoder->flush();
    first.get();
    second.get();
    while (auto frame = decoder->try_receive()) {
        pixels.push_back(test::pixel(frame->image()));
        timestamps.push_back(frame->timestamp);
    }
    assert((pixels == std::vector<int>{1, 2}));
    assert(
        (timestamps == std::vector<utils::Fraction>{utils::Fraction(1, 3), utils::Fraction(2, 3)}));
    assert(decoder->state() == CodecState::Configured && decoder->decode_queue_size() == 0);
    rejects(
        [&] { decoder->decode({{3}, utils::Fraction(1, 1), {}, EncodedVideoChunkType::Delta}); });

    // Cancellation before a scheduled pump runs must abort flush and suppress output.
    std::promise<void> release, blocked;
    auto ready = release.get_future().share();
    executor.post([&] {
        blocked.set_value();
        ready.wait();
    });
    blocked.get_future().wait();
    decoder->decode({{3}, utils::Fraction(1, 1)});
    auto aborted = decoder->flush();
    decoder->reset();
    release.set_value();
    rejects([&] { aborted.get(); });
    executor.sync();
    assert(pixels.size() == 2 && decoder->state() == CodecState::Unconfigured);
    decoder->configure({"mjpeg", {}, 1, 1});
    decoder->decode({{255}, utils::Fraction(1, 1)});
    // The scheduled backend may fail before flush() is called. Either
    // immediate rejection or a failing flush task is correct.
    rejects([&] { decoder->flush().get(); });
    executor.sync();
    assert(decoder->state() == CodecState::Closed && counts->alive == 0);
    rejects([&] { (void)decoder->try_receive(); });
    rejects([&] { decoder->reset(); });
    rejects([&] { decoder->configure({"mjpeg", {}, 1, 1}); });
    decoder->close();
    decoder->close();

    unsigned encoded = 0;
    auto encoder =
        av::detail::make_video_encoder({executor.schedule()}, [counts](const VideoEncoderConfig&) {
            return std::make_unique<Transport<true>>(counts);
        });
    encoder->configure({"mjpeg", 1, 1});
    encoder->encode({test::gray(9), utils::Fraction(-5, 11)}, {true});
    encoder->encode({test::gray(10), utils::Fraction(1, 11)}, {false});
    encoder->flush().get();
    while (auto output = encoder->try_receive()) {
        auto& [chunk, metadata] = *output;
        assert(chunk.data == Bytes{static_cast<std::uint8_t>(9 + encoded)});
        assert(chunk.timestamp == (encoded == 0 ? utils::Fraction(-5, 11)
                                                : utils::Fraction(1, 11)));
        assert(chunk.type == (encoded == 0 ? EncodedVideoChunkType::Key
                                          : EncodedVideoChunkType::Delta));
        assert(static_cast<bool>(metadata.decoder_config) == (encoded == 0));
        if (metadata.decoder_config)
            assert(metadata.decoder_config->codec == "mjpeg");
        ++encoded;
    }
    assert(encoded == 2 && encoder->state() == CodecState::Configured);
    encoder->reset();
    assert(encoder->state() == CodecState::Unconfigured && counts->alive == 0);
    encoder->close();

    // Pulling output does not extend the session lifetime after its owner closes.
    std::unique_ptr<VideoDecoder> self;
    self = av::detail::make_video_decoder(
        {executor.schedule()}, [counts] { return std::make_unique<Transport<false>>(counts); });
    self->configure({"mjpeg", {}, 1, 1});
    self->decode({{7}, utils::Fraction{}});
    self->flush().get();
    auto frame = self->try_receive();
    assert(frame && test::pixel(frame->image()) == 7);
    self.reset();
    executor.sync();
    assert(!self && counts->alive == 0);

    // A backend rewind failure must not strand a canceled flush waiter.
    auto failing_rewind = av::detail::make_video_decoder({executor.schedule()}, [counts] {
        return std::make_unique<Transport<false>>(counts, true);
    });
    failing_rewind->configure({"mjpeg", {}, 1, 1});
    failing_rewind->decode({{12}, utils::Fraction{}});
    auto pending = failing_rewind->flush();
    failing_rewind->reset();
    rejects([&] { pending.get(); });
    assert(failing_rewind->state() == CodecState::Unconfigured && counts->alive == 0);
    failing_rewind->configure({"mjpeg", {}, 1, 1});
    failing_rewind->decode({{13}, utils::Fraction{}});
    failing_rewind->wait_for_output().get();
    auto recovered = failing_rewind->try_receive();
    assert(recovered && test::pixel(recovered->image()) == 13);
    failing_rewind->close();
}
