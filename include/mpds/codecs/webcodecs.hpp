#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace mpds::av {

#ifdef __EMSCRIPTEN__
// Install src/codecs/av_webcodecs/webcodecs.mjs on the Module first.
// These factories return unconfigured codecs backed by real browser APIs.
// Encoder options currently accepts "key_frame_interval"; decoder options are empty.
std::unique_ptr<VideoDecoder> make_webcodecs_decoder(std::string_view codec, utils::Schedule init,
                                                     std::map<std::string, std::string> options =
                                                         {});
std::unique_ptr<VideoEncoder> make_webcodecs_encoder(std::string_view codec, utils::Schedule init,
                                                     std::map<std::string, std::string> options =
                                                         {});
#endif

} // namespace mpds::av
