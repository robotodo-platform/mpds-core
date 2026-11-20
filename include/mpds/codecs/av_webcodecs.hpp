// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/common.hpp"
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace mpds {
class DatasetCodecRegistry;
}

namespace mpds::codecs {

#ifdef __EMSCRIPTEN__

// Register this module's implementations and datatype defaults.
void register_av_webcodecs(DatasetCodecRegistry& registry);
// Install src/codecs/av_webcodecs/webcodecs.mjs on the Module first.
// These factories return unconfigured codecs backed by real browser APIs.
// Encoder options currently accepts "key_frame_interval"; decoder options are empty.
// Without an explicit schedule, the backend dispatches on the browser event loop.
std::unique_ptr<VideoDecoder>
make_webcodecs_decoder(std::string_view codec, std::map<std::string, std::string> options = {},
                       utils::Schedule schedule = {});
std::unique_ptr<VideoEncoder>
make_webcodecs_encoder(std::string_view codec, std::map<std::string, std::string> options = {},
                       utils::Schedule schedule = {});
#endif

} // namespace mpds::codecs
