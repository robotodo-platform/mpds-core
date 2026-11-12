#include "../tests/support/codec_collector.hpp"
#include "../tests/support/test_image.hpp"
#include "mpds/codecs/common.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/io.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<mpds::Bytes> load_frames(const std::filesystem::path& path, int width, int height,
                                         int frames) {
    const auto frame_size = static_cast<std::size_t>(width) * height * 3 / 2;
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot open raw I420 input");
    std::vector<mpds::Bytes> source;
    source.reserve(frames);
    for (int i = 0; i < frames; ++i) {
        mpds::Bytes buffer(frame_size);
        input.read(reinterpret_cast<char*>(buffer.data()), frame_size);
        if (input.gcount() != static_cast<std::streamsize>(frame_size))
            throw std::runtime_error("incomplete raw I420 input");
        source.push_back(std::move(buffer));
    }
    return source;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::invalid_argument(
                "usage: mpds_mp4_encode_compare input.i420 output.mp4 width height frames bframes");
        const int width = std::stoi(argv[3]), height = std::stoi(argv[4]);
        const int count = std::stoi(argv[5]), bframes = std::stoi(argv[6]);
        if (width < 16 || height < 16 || (width & 1) || (height & 1) || count < 2 ||
            (bframes != 0 && bframes != 2))
            throw std::invalid_argument("invalid encoder benchmark arguments");

        const bool native_image = std::getenv("MPDS_ENCODE_NATIVE_IMAGE") != nullptr;
        const auto frames = load_frames(argv[1], width, height, count);
        std::vector<std::shared_ptr<const mpds::Image>> images;
        if (native_image) {
            images.reserve(count);
            for (const auto& pixels : frames)
                images.push_back(mpds::test::image_from_luma(width, height, pixels));
        }
        mpds::test::Pipeline config{
            mpds::codecs::detail::GStreamerCaps{
                .media_type = "video/x-raw",
                .strings = {{"format", "RGB"}},
                .integers = {{"width", width}, {"height", height}},
                .framerate = std::pair{25, 1},
            },
            {mpds::codecs::detail::GStreamerElement{.factory = "x264enc",
                                                .properties = {{"bframes", std::to_string(bframes)},
                                                               {"key-int-max", "12"},
                                                               {"speed-preset", "3"},
                                                               {"pass", "5"},
                                                               {"quantizer", "23"},
                                                               {"threads", "1"}}},
             mpds::codecs::detail::GStreamerElement{.factory = "h264parse"}},
            mpds::codecs::detail::GStreamerCaps{
                .media_type = "video/x-h264",
                .strings = {{"stream-format", "avc"}, {"alignment", "au"}}}};
        auto codec = mpds::test::make_gstreamer_codec(std::move(config));
        auto file =
            std::make_shared<mpds::utils::DiskFile>(argv[2], mpds::utils::DiskFile::Mode::Create);
        mpds::container::MP4Container container(file, mpds::container::MP4Container::Mode::Write);
        const auto track = container.add_track({
            .kind = mpds::container::TrackKind::Video,
            .timescale = 25000,
        });
        std::size_t packets = 0;

        auto drain = [&] {
            while (auto packet = codec->drain()) {
                auto params = codec->output_config();
                mpds::Packet chunk{
                    .data = std::move(packet->data),
                    .timestamp = packet->pts,
                    .duration = packet->duration,
                    .type =
                        packet->keyframe ? mpds::PacketType::Key : mpds::PacketType::Delta,
                    .decode_timestamp = packet->dts,
                };
                container.write(track, {container.track_configured(track)
                                            ? std::nullopt
                                            : std::optional<mpds::codecs::CodecConfig>{params},
                                        std::move(chunk)});
                ++packets;
            }
        };

        const auto start = Clock::now();
        for (int i = 0; i < count; ++i) {
            mpds::test::MediaBuffer frame;
            frame.pts = mpds::utils::Fraction(i, 25);
            frame.duration = mpds::utils::Fraction(1, 25);
            frame.keyframe = i == 0;
            if (native_image)
                frame.image = images[i];
            else
                frame.data = frames[i];

            codec->submit(std::move(frame));
            drain();
        }
        codec->finish();
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (!codec->drained()) {
            drain();
            if (Clock::now() >= deadline)
                throw std::runtime_error("encoder EOS timeout");
            std::this_thread::yield();
        }
        drain();
        if (packets != static_cast<std::size_t>(count))
            throw std::runtime_error("encoder emitted wrong picture count");
        container.finalize();

        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        mpds::container::MP4Container verification(std::make_shared<mpds::utils::DiskFile>(argv[2]));
        if (verification.count_samples(0) != static_cast<std::size_t>(count))
            throw std::runtime_error("MP4 sample count differs from input frames");
        std::cout << std::fixed << std::setprecision(3) << "{\"backend\":\"MPDS/GStreamer/x264\","
                  << "\"native_image\":" << (native_image ? "true" : "false") << ","
                  << "\"frames\":" << count << ",\"bframes\":" << bframes
                  << ",\"encode_us_per_frame\":" << ms * 1000 / count
                  << ",\"output_bytes\":" << file->size() << "}\n";
    } catch (const std::exception& error) {
        std::cerr << "MPDS encode benchmark error: " << error.what() << '\n';
        return 1;
    }
}
