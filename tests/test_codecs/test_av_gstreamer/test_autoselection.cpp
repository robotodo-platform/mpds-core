// SPDX-License-Identifier: Apache-2.0
#include "../../support/test_executor.hpp"
#include "../../support/test_image.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/errors.hpp"
#include <gst/gst.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
class RankedFactory {
  public:
    RankedFactory(const char* name, guint rank)
        : factory_(gst_element_factory_find(name), &gst_object_unref) {
        if (!factory_)
            throw std::runtime_error(std::string("missing test factory: ") + name);
        rank_ = gst_plugin_feature_get_rank(GST_PLUGIN_FEATURE(factory_.get()));
        gst_plugin_feature_set_rank(GST_PLUGIN_FEATURE(factory_.get()), rank);
    }

    ~RankedFactory() {
        gst_plugin_feature_set_rank(GST_PLUGIN_FEATURE(factory_.get()), rank_);
    }

  private:
    std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> factory_;
    guint rank_;
};

std::vector<mpds::codecs::VideoSample> encode(std::string_view plugin,
                                              std::string_view codec = {}) {
    using namespace mpds::codecs;
    auto encoder = make_gstreamer_encoder(plugin, {}, test_schedule());
    encoder->configure({.codec_id = std::string(codec), .width = 64, .height = 64});
    encoder->encode({.image = mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64, 100)),
                     .timestamp = mpds::utils::Fraction(0, 25)},
                    true);
    encoder->flush().get();
    std::vector<VideoSample> samples;
    while (auto sample = encoder->try_receive())
        samples.push_back(std::move(*sample));
    encoder->close();
    if (samples.empty() || !samples.front().config)
        throw std::runtime_error("encoder did not produce configuration");
    return samples;
}

void test_ranked_selection() {
    RankedFactory jpeg("jpegenc", GST_RANK_PRIMARY + 1000);
    auto samples = encode({});
    if (samples.front().config->codec_id != "mp4v.6C")
        throw std::runtime_error("automatic encoder ignored GStreamer rank");

    auto explicit_encoder = encode("x264enc");
    if (!explicit_encoder.front().config->codec_id.starts_with("avc1"))
        throw std::runtime_error("explicit encoder was replaced by ranked default");

    const auto requested_codec = explicit_encoder.front().config->codec_id;
    auto constrained = encode({}, requested_codec);
    if (constrained.front().config->codec_id != requested_codec)
        throw std::runtime_error("automatic encoder ignored requested codec");

    RankedFactory jpeg_decoder("jpegdec", GST_RANK_NONE);
    RankedFactory av_decoder("avdec_mjpeg", GST_RANK_PRIMARY + 1000);
    auto decoder = mpds::codecs::make_gstreamer_decoder({}, {.properties = {{"lowres", "1"}}},
                                                        test_schedule());
    for (auto& sample : samples)
        decoder->decode(std::move(sample));
    decoder->flush().get();
    auto frame = decoder->try_receive();
    if (!frame || frame->image->width() != 32 || frame->image->height() != 32)
        throw std::runtime_error("ranked decoder did not produce the image");
    decoder->close();
}

void test_disabled_factories_are_not_selected() {
    gst_init(nullptr, nullptr);
    using Factories = std::unique_ptr<GList, decltype(&gst_plugin_feature_list_free)>;
    Factories factories(gst_element_factory_list_get_elements(
                            GST_ELEMENT_FACTORY_TYPE_VIDEO_ENCODER, GST_RANK_NONE),
                        &gst_plugin_feature_list_free);
    std::vector<std::unique_ptr<RankedFactory>> disabled;
    for (auto* item = factories.get(); item; item = item->next)
        disabled.push_back(std::make_unique<RankedFactory>(
            gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(item->data)), GST_RANK_NONE));
    bool rejected = false;
    try {
        auto encoder = mpds::codecs::make_gstreamer_encoder({}, {}, test_schedule());
        encoder->configure({.codec_id = "avc1", .width = 64, .height = 64});
    } catch (const mpds::UnsupportedError&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("automatic encoder selected a disabled factory");

    auto explicit_encoder = encode("x264enc");
    if (!explicit_encoder.front().config->codec_id.starts_with("avc1"))
        throw std::runtime_error("rank zero prevented explicit encoder selection");
}
} // namespace

void test_main(int, char**) {
    gst_init(nullptr, nullptr);
    test_ranked_selection();
    test_disabled_factories_are_not_selected();
}
