#include "mpds/codecs/gstreamer.hpp"
#include "mpds/codecs/utils.hpp"
#include "mpds/utils/executor.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

int main() {
    try {
        using namespace mpds;
        using namespace mpds::av;
        utils::SerialExecutor executor;
        const auto schedule = executor.schedule();
        std::vector<EncodedVideoChunk> chunks;
        std::optional<VideoDecoderConfig> description;
        auto encoder = make_gstreamer_encoder(
            {{"video/x-raw", {{"format", "I420"}}},
             {{"x264enc", {{"bframes", 2}, {"key-int-max", 8}, {"speed-preset", 1}}},
              {"h264parse", {}}},
             GStreamerCaps{"video/x-h264", {{"stream-format", "avc"}, {"alignment", "au"}}}},
            {schedule});
        encoder->configure({"avc1.4d001f", 64, 64, {}, 25.0});
        for (int i = 0; i < 8; ++i) {
            Bytes pixels(64 * 64 * 3 / 2, 128);
            std::fill_n(pixels.begin(), 64 * 64, static_cast<std::uint8_t>(i * 16));
            encoder->encode({image_from_i420(64, 64, std::move(pixels)), utils::Fraction(i, 25)},
                            {i == 0});
        }
        encoder->flush().get();
        while (auto output = encoder->try_receive()) {
            if (output->metadata.decoder_config)
                description = std::move(output->metadata.decoder_config);
            chunks.push_back(std::move(output->chunk));
        }
        encoder->close();
        if (!description)
            throw std::runtime_error("encoder supplied no decoder configuration");
        std::vector<VideoFrame> frames;
        auto decoder = make_gstreamer_decoder(
            {{"video/x-h264", {{"stream-format", "avc"}, {"alignment", "au"}}},
             {{"avdec_h264", {}}},
             GStreamerCaps{"video/x-raw", {{"format", "I420"}}}},
            {schedule});
        decoder->configure(*description);
        for (auto& chunk : chunks)
            decoder->decode(std::move(chunk));
        decoder->flush().get();
        while (auto frame = decoder->try_receive())
            frames.push_back(std::move(*frame));
        decoder->close();
        // Frames retain their Image storage after decoder destruction/close.
        if (frames.size() != 8)
            throw std::runtime_error("unexpected decoded picture count");
        std::cout << "Decoded " << frames.size() << " owning video frames\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
