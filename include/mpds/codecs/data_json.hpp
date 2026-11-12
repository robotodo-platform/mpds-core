#pragma once

#include "mpds/codecs/common.hpp"
#include <deque>

namespace mpds::codecs {

// Native JSON is serialized directly from jsoncons::ojson; no Python or
// JavaScript text bridge is involved. Output is available synchronously.
class JsonEncoder final : public DataEncoder {
  public:
    JsonEncoder() = default;

    CodecState state() const noexcept override {
        return this->state_;
    }

    void configure() override;
    void encode(DataFrame frame) override;
    std::optional<DataSample> try_receive() override;
    utils::Task<void> flush() override;
    void reset() override;
    void close() noexcept override;

  private:
    CodecState state_ = CodecState::Unconfigured;
    bool emit_config_ = true;
    std::deque<DataSample> output_;
};

class JsonDecoder final : public DataDecoder {
  public:
    JsonDecoder() = default;

    CodecState state() const noexcept override {
        return this->state_;
    }

    void decode(DataSample sample) override;
    std::optional<DataFrame> try_receive() override;
    utils::Task<void> flush() override;
    void reset() override;
    void close() noexcept override;

  private:
    CodecState state_ = CodecState::Unconfigured;
    std::deque<DataFrame> output_;
};

} // namespace mpds::codecs
