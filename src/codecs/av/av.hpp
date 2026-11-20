#pragma once

#include "mpds/dataset/codec_registry.hpp"

namespace mpds::codecs {

// Internal AV backend bridge. The facade owns format names; a single selected
// backend owns implementation selection and device negotiation.
struct AvFactories {
    std::function<Encoder(std::string_view, const ColumnCreateOptions&)> encoder;
    std::function<Decoder(const ColumnOpenOptions&)> decoder;
};

void register_av(DatasetCodecRegistry& registry, AvFactories factories);
AvFactories gstreamer_av_factories();
AvFactories webcodecs_av_factories();

} // namespace mpds::codecs
