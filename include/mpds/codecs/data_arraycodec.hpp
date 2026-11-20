// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/common.hpp"
#include <deque>

namespace mpds {
class DatasetCodecRegistry;
}

namespace mpds::codecs {

// Register this module's implementations and datatype defaults.
void register_data_arraycodec(DatasetCodecRegistry& registry);

// Compatible with the MPDS Python ArrayCodec MessagePack record
// [numpy.dtype.str, shape, C-contiguous byte string].
class ArrayCodecEncoder final : public DataEncoder {
  public:
    CodecState state() const noexcept override {
        return state_;
    }

    void configure() override;
    void encode(DataSample frame) override;
    std::optional<EncodedDataSample> try_receive() override;
    utils::Task<void> flush() override;
    void reset() override;
    void close() noexcept override;

  private:
    CodecState state_ = CodecState::Unconfigured;
    bool emit_config_ = true;
    std::deque<EncodedDataSample> output_;
};

class ArrayCodecDecoder final : public DataDecoder {
  public:
    CodecState state() const noexcept override {
        return state_;
    }

    void decode(EncodedDataSample sample) override;
    std::optional<DataSample> try_receive() override;
    utils::Task<void> flush() override;
    void reset() override;
    void close() noexcept override;

  private:
    CodecState state_ = CodecState::Unconfigured;
    std::deque<DataSample> output_;
};

} // namespace mpds::codecs
