#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <cstdint>
#include <memory>

namespace mpds::av {

#ifdef __EMSCRIPTEN__
// Install src/codecs/av_webcodecs/webcodecs.mjs on the Module first.
// These factories return unconfigured codecs backed by real browser APIs.
struct WebCodecsEncoderOptions {
    std::uint32_t key_frame_interval = 30;
};

std::unique_ptr<VideoDecoder> make_webcodecs_decoder(VideoDecoderInit init);
std::unique_ptr<VideoEncoder> make_webcodecs_encoder(VideoEncoderInit init,
                                                     WebCodecsEncoderOptions options = {});
#endif

} // namespace mpds::av
