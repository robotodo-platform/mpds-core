// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/utils/fraction.hpp"
#include <cstdint>
#include <optional>

namespace mpds {

// A codec packet is also the unit stored in a container. Timestamps are always
// rational seconds; the container alone converts them to/from track ticks.
enum class PacketType { Key, Delta };

struct Packet {
    Bytes data{};
    // Presentation timestamp and optional presentation duration.
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
    PacketType type = PacketType::Key;
    // Decode timing is independent of presentation timing (e.g. B-frames).
    std::optional<utils::Fraction> decode_timestamp{};
    std::optional<utils::Fraction> decode_duration{};
};

// Both video and data codecs publish configuration before packets. A
// configuration-only result may establish or replace the decoder description.
template <class Config> struct EncodedSample {
    std::optional<Config> config;
    std::optional<Packet> packet;
};

} // namespace mpds
