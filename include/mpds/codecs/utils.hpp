#pragma once

#include "mpds/codecs/bitstream.hpp"
#include <span>

namespace mpds::av {

// CPU-only, lossless pixel-layout normalization. These functions never
// perform colorspace conversion or hidden GPU transfers. NV12 chroma is
// deinterleaved to I420; padded/strided planes are copied explicitly.
Bytes pack_i420(const mpds::Image& frame);
mpds::Image image_from_i420(std::uint32_t width, std::uint32_t height, Bytes bytes);

} // namespace mpds::av
