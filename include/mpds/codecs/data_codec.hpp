#pragma once

#include "mpds/codecs/codec.hpp"
#include "mpds/datatypes/value.hpp"
#include "mpds/utils/task.hpp"
#include <any>
#include <deque>
#include <optional>
#include <string>

namespace mpds::codecs {

struct DataFrame {
    DataValue value;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

// Requested encoder identity; the encoder reports its actual decoder
// configuration through DataSample, just like a video encoder.
// Same submit/receive, configuration, and lifecycle roles as the video
// interfaces. Synchronous codecs can produce output immediately; no pipeline,
// worker, or queue implementation is required by this contract.
class DataEncoder {
  public:
    virtual ~DataEncoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual void configure() = 0;
    virtual void encode(DataFrame frame) = 0;
    virtual std::optional<DataSample> try_receive() = 0;
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

class DataDecoder {
  public:
    virtual ~DataDecoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual void decode(DataSample sample) = 0;
    virtual std::optional<DataFrame> try_receive() = 0;
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

// Native JSON is serialized directly from jsoncons::ojson; no Python or
// JavaScript text bridge is involved. Output is available synchronously.
class JsonEncoder final : public DataEncoder {
  public:
    explicit JsonEncoder(std::any options = {});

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
    explicit JsonDecoder(std::any options = {});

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
