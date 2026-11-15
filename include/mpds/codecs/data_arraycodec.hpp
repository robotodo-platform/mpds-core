#pragma once

#include "mpds/codecs/common.hpp"
#include <deque>

namespace mpds::codecs {

// Compatible with the MPDS Python ArrayCodec MessagePack record
// [numpy.dtype.str, shape, C-contiguous byte string].
class ArrayCodecEncoder final : public DataEncoder {
  public:
    CodecState state() const noexcept override { return state_; }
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

class ArrayCodecDecoder final : public DataDecoder {
  public:
    CodecState state() const noexcept override { return state_; }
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
