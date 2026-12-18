// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/utils/fraction.hpp"
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>

namespace mpds::codecs::detail {

// Infer a decoding timeline for a frame-based encoder that exposes output
// presentation timestamps but no DTS. Input is in presentation order,
// output MUST be in bitstream decode order, with one AU per input frame.
// The Nth encoded access unit receives the Nth input time as DTS, while
// its associated input frame's PTS is preserved independently.
//
// This is an encoder-specific clock inference, NOT recovery of an actual
// hardware decode timestamp, and NOT a general codec API restriction.
// Other codec implementations may provide DTS directly, or leave it absent.
// Requires monotonically increasing input PTS and complete one-to-one
// encoded output. Never silently drop frames or fabricate their identity.
class DecodeOrderTimestampAssigner {
  public:
    void submit(utils::Fraction presentation) {
        if (last_input_ && presentation <= *last_input_)
            throw std::invalid_argument("encoder input PTS must be strictly increasing: " +
                                        std::to_string(presentation.numerator()) + "/" +
                                        std::to_string(presentation.denominator()) + " <= " +
                                        std::to_string(last_input_->numerator()) + "/" +
                                        std::to_string(last_input_->denominator()));
        pending_.push_back(presentation);
        last_input_ = presentation;
    }

    utils::Fraction next_dts() {
        if (pending_.empty())
            throw std::runtime_error("encoder emitted more packets than submitted frames");
        const auto value = pending_.front();
        pending_.pop_front();
        return value;
    }

    void finish() const {
        if (!pending_.empty())
            throw std::runtime_error(
                "encoder failed to emit every submitted video frame: missing=" +
                std::to_string(pending_.size()));
    }

    void reset() {
        pending_.clear();
        last_input_.reset();
    }

  private:
    std::deque<utils::Fraction> pending_;
    std::optional<utils::Fraction> last_input_;
};

} // namespace mpds::codecs::detail
