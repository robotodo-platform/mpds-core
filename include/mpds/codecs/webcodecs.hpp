#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <any>
#include <concepts>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>

namespace mpds::av {

#ifdef __EMSCRIPTEN__
// Install src/codecs/av_webcodecs/webcodecs.mjs on the Module first.
// These factories return unconfigured codecs backed by real browser APIs.
struct WebCodecsEncoderOptions {
    std::uint32_t key_frame_interval = 30;
};

struct WebCodecsDecoderOptions {};

std::unique_ptr<VideoDecoder> make_webcodecs_decoder(std::string_view codec, utils::Schedule init,
                                                     WebCodecsDecoderOptions options = {});
std::unique_ptr<VideoEncoder> make_webcodecs_encoder(std::string_view codec, utils::Schedule init,
                                                     WebCodecsEncoderOptions options = {});

template <typename Options>
    requires std::same_as<std::remove_cvref_t<Options>, std::any>
std::unique_ptr<VideoEncoder> make_webcodecs_encoder(std::string_view codec, utils::Schedule init,
                                                     Options&& options) {
    return make_webcodecs_encoder(
        codec, std::move(init),
        options.has_value() ? std::any_cast<WebCodecsEncoderOptions>(std::forward<Options>(options))
                            : WebCodecsEncoderOptions{});
}

template <typename Options>
    requires std::same_as<std::remove_cvref_t<Options>, std::any>
std::unique_ptr<VideoDecoder> make_webcodecs_decoder(std::string_view codec, utils::Schedule init,
                                                     Options&& options) {
    return make_webcodecs_decoder(
        codec, std::move(init),
        options.has_value() ? std::any_cast<WebCodecsDecoderOptions>(std::forward<Options>(options))
                            : WebCodecsDecoderOptions{});
}
#endif

} // namespace mpds::av
