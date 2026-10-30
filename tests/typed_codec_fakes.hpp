#pragma once

// Controlled unit-test codecs, not native/browser codec coverage.
#include "mpds/codecs/av_codec.hpp"
#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace mpds::test {
inline Image gray(std::uint8_t value) {
    return Image(1, 1, PixelFormat::Gray, {Tensor("|u1", {1, 1, 1}, {value})});
}

inline std::uint8_t pixel(const Image& image) {
    return image.planes().at(0).contiguous_bytes().front();
}

struct CodecCounts {
    std::atomic<unsigned> inputs = 0, resets = 0;
    unsigned fail_at = 0;
    bool omit_metadata = false, suppress_output = false;
};

class TestVideoDecoder final : public av::VideoDecoder {
    struct State {
        av::VideoDecoderInit init;
        av::CodecState state = av::CodecState::Unconfigured;
        std::uint64_t generation = 0;
        std::vector<av::EncodedVideoChunk> pending;
        std::optional<utils::Fraction> threshold;
        std::shared_ptr<CodecCounts> counts;

        void emit() {
            std::sort(pending.begin(), pending.end(),
                      [](auto& a, auto& b) { return a.timestamp > b.timestamp; });
            for (auto& chunk : pending)
                if (!counts->suppress_output && (!threshold || chunk.timestamp >= *threshold))
                    init.output({gray(chunk.data.at(0)), chunk.timestamp, chunk.duration});
            pending.clear();
        }
    };

  public:
    TestVideoDecoder(av::VideoDecoderInit init, std::shared_ptr<CodecCounts> counts)
        : state_(std::make_shared<State>(
              State{std::move(init), av::CodecState::Unconfigured, 0, {}, {}, std::move(counts)})) {
    }

    ~TestVideoDecoder() {
        close();
    }

    av::CodecState state() const noexcept override {
        return state_->state;
    }

    std::size_t decode_queue_size() const noexcept override {
        return 0;
    }

    void configure(av::VideoDecoderConfig) override {
        check_open();
        state_->state = av::CodecState::Configured;
    }

    void decode(av::EncodedVideoChunk chunk) override {
        if (state_->state != av::CodecState::Configured)
            throw std::logic_error("unconfigured");
        auto state = state_;
        auto generation = state->generation;
        state->init.schedule([state, generation, chunk = std::move(chunk)]() mutable {
            if (state->generation != generation)
                return;
            ++state->counts->inputs;
            if (chunk.type == av::EncodedVideoChunkType::Key)
                state->emit();
            state->pending.push_back(std::move(chunk));
        });
    }

    utils::Task<void> flush() override {
        return complete(state_, state_->generation);
    }

    void reset() override {
        check_open();
        ++state_->generation;
        ++state_->counts->resets;
        state_->pending.clear();
        state_->state = av::CodecState::Unconfigured;
    }

    void close() noexcept override {
        ++state_->generation;
        state_->state = av::CodecState::Closed;
        state_->pending.clear();
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) override {
        state_->threshold = timestamp;
    }

  private:
    static utils::Task<void> complete(std::shared_ptr<State> state, std::uint64_t generation) {
        co_await utils::schedule_on(state->init.schedule);
        if (state->generation != generation || state->state != av::CodecState::Configured)
            throw std::runtime_error("flush aborted");
        state->emit();
    }

    void check_open() const {
        if (state_->state == av::CodecState::Closed)
            throw std::logic_error("closed");
    }

    std::shared_ptr<State> state_;
};

class TestVideoEncoder final : public av::VideoEncoder {
    struct State {
        av::VideoEncoderInit init;
        av::CodecState state = av::CodecState::Unconfigured;
        std::uint64_t generation = 0;
        std::shared_ptr<CodecCounts> counts;
    };

  public:
    TestVideoEncoder(av::VideoEncoderInit init, std::shared_ptr<CodecCounts> counts)
        : state_(std::make_shared<State>(
              State{std::move(init), av::CodecState::Unconfigured, 0, std::move(counts)})) {}

    ~TestVideoEncoder() {
        close();
    }

    av::CodecState state() const noexcept override {
        return state_->state;
    }

    std::size_t encode_queue_size() const noexcept override {
        return 0;
    }

    void configure(av::VideoEncoderConfig) override {
        if (state_->state == av::CodecState::Closed)
            throw std::logic_error("closed");
        state_->state = av::CodecState::Configured;
    }

    void encode(av::VideoFrame frame, av::VideoEncoderEncodeOptions = {}) override {
        if (state_->state != av::CodecState::Configured)
            throw std::logic_error("unconfigured");
        auto state = state_;
        auto generation = state->generation;
        const auto index = ++state->counts->inputs;
        state->init.schedule([state, generation, index, frame = std::move(frame)]() mutable {
            if (state->generation != generation)
                return;
            if (state->counts->fail_at == index) {
                state->state = av::CodecState::Closed;
                state->init.error(
                    std::make_exception_ptr(std::runtime_error("injected encoder failure")));
                return;
            }
            av::EncodedVideoChunkMetadata metadata;
            if (!state->counts->omit_metadata)
                metadata.decoder_config = av::VideoDecoderConfig{"mjpeg", {}, 1, 1};
            state->init.output({{pixel(frame.image())},
                                frame.timestamp,
                                {},
                                av::EncodedVideoChunkType::Key,
                                frame.timestamp},
                               std::move(metadata));
        });
    }

    utils::Task<void> flush() override {
        return complete(state_, state_->generation);
    }

    void reset() override {
        if (state_->state == av::CodecState::Closed)
            throw std::logic_error("closed");
        ++state_->generation;
        state_->state = av::CodecState::Unconfigured;
    }

    void close() noexcept override {
        ++state_->generation;
        state_->state = av::CodecState::Closed;
    }

  private:
    static utils::Task<void> complete(std::shared_ptr<State> state, std::uint64_t generation) {
        co_await utils::schedule_on(state->init.schedule);
        if (state->generation != generation || state->state != av::CodecState::Configured)
            throw std::runtime_error("flush failed/aborted");
    }

    std::shared_ptr<State> state_;
};
} // namespace mpds::test
