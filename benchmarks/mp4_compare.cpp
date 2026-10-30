#include "../tests/codec_collector.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/codecs/utils.hpp"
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
#include <zlib.h>

namespace {

using Clock = std::chrono::steady_clock;
using mpds::av::MP4Container;
using mpds::utils::Fraction;

std::uint32_t checksum(const mpds::av::Bytes& bytes) {
    return static_cast<std::uint32_t>(crc32(0, bytes.data(), static_cast<uInt>(bytes.size())));
}

std::uint32_t checksum_image(const mpds::Image& image) {
    if (image.format() != mpds::PixelFormat::YUV420P)
        throw std::runtime_error("comparison requires native I420 output");

    std::uint32_t result = 0;
    for (const auto& plane : image.planes()) {
        const auto& shape = plane.shape();
        for (std::size_t row = 0; row < shape[0]; ++row) {
            const auto* bytes = plane.data() + row * plane.strides()[0];
            result = static_cast<std::uint32_t>(crc32(result, bytes, static_cast<uInt>(shape[1])));
        }
    }
    return result;
}

std::uint32_t checksum_frame(const mpds::test::MediaBuffer& frame) {
    return frame.image ? checksum_image(*frame.image) : checksum(frame.data);
}

double per_op_us(Clock::time_point start, std::size_t count) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / count;
}

std::vector<std::size_t> requests_from(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot read benchmark requests");
    std::vector<std::size_t> requests;
    std::size_t index;
    while (input >> index)
        requests.push_back(index);
    if (!input.eof() || requests.empty())
        throw std::runtime_error("invalid benchmark requests");
    return requests;
}

std::unique_ptr<mpds::test::CodecCollector> decoder(bool cuda) {
    // MP4 supplies complete H.264 access units and codec_data. Avoid
    // redundant parsing/color-conversion elements in the normal path.
    const bool extra_stages = std::getenv("MPDS_COMPARE_EXTRA_STAGES") != nullptr;
    mpds::test::Pipeline config{
        {"video/x-h264", {{"stream-format", "avc"}, {"alignment", "au"}}},
        cuda ? std::vector<mpds::av::GStreamerElement>{{"h264parse", {}},
                                                       {"nvh264dec", {}},
                                                       {"cudadownload", {}},
                                                       {"videoconvert", {}}}
        : extra_stages
            ? std::vector<mpds::av::GStreamerElement>{{"h264parse", {}},
                                                      {"avdec_h264",
                                                       {{"max-threads", 1}, {"thread-type", 2}}},
                                                      {"videoconvert", {}}}
            : std::vector<mpds::av::GStreamerElement>{{"avdec_h264",
                                                       {{"max-threads", 1}, {"thread-type", 2}}}},
        mpds::av::GStreamerCaps{"video/x-raw", {{"format", "I420"}}},
        mpds::av::GStreamerInputMode::Direct};
    config.image_output = std::getenv("MPDS_COMPARE_NATIVE_IMAGE") != nullptr;
    return mpds::test::make_gstreamer_codec(std::move(config));
}

void send(MP4Container& container, mpds::test::CodecCollector& codec,
          const mpds::av::CodecParameters& source, const mpds::av::CodecParameters& expected,
          std::size_t sample_index, std::uint32_t timescale) {
    auto sample = container.read_sample(0, sample_index);
    codec.submit({mpds::av::convert_codec_packet(source, expected, std::move(sample.payload)),
                  Fraction::from_ticks(sample.timestamp, timescale),
                  Fraction::from_ticks(sample.dts.value_or(sample.timestamp), timescale),
                  std::nullopt, sample.keyframe});
}

std::size_t presentation_index(const mpds::test::MediaBuffer& frame, std::uint32_t timescale) {
    const auto ticks = frame.pts.ticks_exact(timescale);
    if (ticks < 0 || static_cast<__int128>(ticks) * 25 % timescale != 0)
        throw std::runtime_error("decoded frame has off-grid PTS");
    return static_cast<std::size_t>(static_cast<__int128>(ticks) * 25 / timescale);
}

template <class Callback> void finish(mpds::test::CodecCollector& codec, Callback callback) {
    codec.finish();
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    while (!codec.drained()) {
        if (auto frame = codec.drain()) {
            callback(*frame);
        } else {
            if (Clock::now() >= deadline)
                throw std::runtime_error("codec flush timeout");
            std::this_thread::yield();
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 4)
            throw std::invalid_argument("usage: mpds_mp4_compare video.mp4 requests.txt [--cuda]");
        const bool cuda = argc == 4 && std::string_view(argv[3]) == "--cuda";
        if (argc == 4 && !cuda)
            throw std::invalid_argument("unknown decoder backend");

        const auto requests = requests_from(argv[2]);
        MP4Container container(std::make_shared<mpds::utils::DiskFile>(argv[1]));
        const auto tracks = container.tracks();
        if (tracks.size() != 1)
            throw std::runtime_error("expected one MP4 track");
        const auto source = container.codec_parameters(0);
        if (source.codec != mpds::av::CodecId::H264)
            throw std::runtime_error("expected H.264 track");
        const auto count = container.count(0);
        const auto timescale = tracks[0].timescale;
        const auto width = tracks[0].width, height = tracks[0].height;
        if (!count || !timescale || !width || !height)
            throw std::runtime_error("missing sample count or dimensions");

        auto start = Clock::now();
        std::uint32_t packet_crc = 0;
        for (std::size_t i = 0; i < count; ++i)
            packet_crc ^= checksum(container.read_sample(0, i).payload);
        const auto demux_us = per_op_us(start, count);

        auto codec = decoder(cuda);
        const auto expected = codec->configure_input(source);
        std::vector<std::uint32_t> references(count, 0);
        std::vector<bool> received(count, false);
        std::size_t decoded = 0;
        auto check_frame_size = [&](const mpds::test::MediaBuffer& frame) {
            if (frame.image) {
                if (frame.image->width() != width || frame.image->height() != height ||
                    frame.image->format() != mpds::PixelFormat::YUV420P || !frame.data.empty())
                    throw std::runtime_error("native decoded Image has unexpected layout");
            } else if (frame.data.size() != static_cast<std::size_t>(width) * height * 3 / 2) {
                throw std::runtime_error("decoded buffer is not packed I420");
            }
        };
        auto accept = [&](const mpds::test::MediaBuffer& frame) {
            check_frame_size(frame);
            const auto idx = presentation_index(frame, timescale);
            if (idx >= count || received[idx])
                throw std::runtime_error("duplicate or out-of-range picture timestamp");
            received[idx] = true;
            references[idx] = checksum_frame(frame);
            ++decoded;
        };

        start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            send(container, *codec, source, expected, i, timescale);
            while (auto frame = codec->drain())
                accept(*frame);
        }
        finish(*codec, accept);
        const auto sequential_us = per_op_us(start, count);
        if (decoded != count)
            throw std::runtime_error("incomplete sequential decoding");

        struct {
            double lookup_us = 0;
            double reset_us = 0;
            double configure_us = 0;
            double submit_drain_us = 0;
            double read_us = 0;
            double conversion_us = 0;
            double submit_us = 0;
            double first_submit_us = 0;
            double subsequent_submit_us = 0;
            double drain_us = 0;
            double finish_us = 0;
            std::size_t submitted = 0;
            std::size_t decoded_frames = 0;
            std::size_t resets = 0;
        } profile;

        start = Clock::now();
        for (const auto target : requests) {
            auto phase = Clock::now();
            if (target >= count || static_cast<__int128>(target) * timescale % 25)
                throw std::out_of_range("random target is out of range or off-grid");
            const auto wanted_ticks =
                static_cast<mpds::av::Timestamp>(static_cast<__int128>(target) * timescale / 25);
            const auto sample =
                container.find_sample_index(0, wanted_ticks, MP4Container::SearchMode::Exact);
            if (!sample)
                throw std::runtime_error("requested sample not found in MP4");
            auto begin = container.find_sync_sample_index(0, *sample);
            if (!begin)
                throw std::runtime_error("missing preceding keyframe");
            // In decode order, a reordered B-picture immediately before an
            // IDR in presentation order can physically follow that IDR.
            // That IDR cannot decode the older B-picture: choose a sync
            // whose presentation time is no later than the requested PTS.
            while (container.read_sample(0, *begin).timestamp > wanted_ticks) {
                if (*begin == 0)
                    throw std::runtime_error("missing earlier keyframe for B-picture");
                begin = container.find_sync_sample_index(0, *begin - 1);
                if (!begin)
                    throw std::runtime_error("missing earlier keyframe");
            }

            profile.lookup_us +=
                std::chrono::duration<double, std::micro>(Clock::now() - phase).count();
            phase = Clock::now();
            codec->reset();
            profile.reset_us +=
                std::chrono::duration<double, std::micro>(Clock::now() - phase).count();
            ++profile.resets;
            phase = Clock::now();
            const auto representation = codec->configure_input(source);
            profile.configure_us +=
                std::chrono::duration<double, std::micro>(Clock::now() - phase).count();
            bool found = false;
            auto check = [&](const mpds::test::MediaBuffer& frame) {
                ++profile.decoded_frames;
                const auto index = presentation_index(frame, timescale);
                if (index == target) {
                    check_frame_size(frame);
                    if (checksum_frame(frame) != references[target])
                        throw std::runtime_error("wrong picture returned for random seek");
                    found = true;
                }
            };
            for (std::size_t i = *begin; i < count && !found; ++i) {
                phase = Clock::now();
                auto encoded = container.read_sample(0, i);
                auto next = Clock::now();
                profile.read_us += std::chrono::duration<double, std::micro>(next - phase).count();
                auto converted = mpds::av::convert_codec_packet(source, representation,
                                                                std::move(encoded.payload));
                phase = Clock::now();
                profile.conversion_us +=
                    std::chrono::duration<double, std::micro>(phase - next).count();
                codec->submit(
                    {std::move(converted), Fraction::from_ticks(encoded.timestamp, timescale),
                     Fraction::from_ticks(encoded.dts.value_or(encoded.timestamp), timescale),
                     std::nullopt, encoded.keyframe});
                next = Clock::now();
                profile.submit_us +=
                    std::chrono::duration<double, std::micro>(next - phase).count();
                if (i == *begin)
                    profile.first_submit_us +=
                        std::chrono::duration<double, std::micro>(next - phase).count();
                else
                    profile.subsequent_submit_us +=
                        std::chrono::duration<double, std::micro>(next - phase).count();
                while (auto frame = (std::getenv("MPDS_COMPARE_NO_SKIP")
                                         ? codec->drain()
                                         : codec->drain_at_or_after(Fraction(target, 25))))
                    check(*frame);
                phase = Clock::now();
                profile.drain_us += std::chrono::duration<double, std::micro>(phase - next).count();
                ++profile.submitted;
            }
            if (!found) {
                phase = Clock::now();
                finish(*codec, check);
                profile.finish_us +=
                    std::chrono::duration<double, std::micro>(Clock::now() - phase).count();
            }
            if (!found)
                throw std::runtime_error("random seek target was not decoded");
        }
        profile.submit_drain_us =
            profile.read_us + profile.conversion_us + profile.submit_us + profile.drain_us;
        const auto random_us = per_op_us(start, requests.size());

        std::cout << std::fixed << std::setprecision(3) << "{\"backend\":\"MPDS/GPAC/GStreamer"
                  << (cuda ? "/NVDEC" : "/avdec") << "\",\"frames\":" << count
                  << ",\"requests\":" << requests.size() << ",\"width\":" << width
                  << ",\"height\":" << height << ",\"packet_crc\":" << packet_crc
                  << ",\"picture_crc\":[";
        for (std::size_t i = 0; i < references.size(); ++i) {
            if (i)
                std::cout << ',';
            std::cout << references[i];
        }
        std::cout << "],\"metrics\":{\"demux_us_per_packet\":" << demux_us
                  << ",\"sequential_i420_us_per_frame\":" << sequential_us
                  << ",\"random_exact_i420_us_per_request\":" << random_us
                  << "},\"profile\":{\"lookup_us_per_request\":"
                  << profile.lookup_us / requests.size()
                  << ",\"reset_us_per_request\":" << profile.reset_us / requests.size()
                  << ",\"configure_us_per_request\":" << profile.configure_us / requests.size()
                  << ",\"submit_drain_us_per_request\":"
                  << profile.submit_drain_us / requests.size()
                  << ",\"finish_us_per_request\":" << profile.finish_us / requests.size()
                  << ",\"packets_per_request\":"
                  << static_cast<double>(profile.submitted) / requests.size()
                  << ",\"frames_per_request\":"
                  << static_cast<double>(profile.decoded_frames) / requests.size()
                  << ",\"read_us_per_request\":" << profile.read_us / requests.size()
                  << ",\"conversion_us_per_request\":" << profile.conversion_us / requests.size()
                  << ",\"submit_us_per_request\":" << profile.submit_us / requests.size()
                  << ",\"first_submit_us_per_request\":"
                  << profile.first_submit_us / requests.size()
                  << ",\"subsequent_submit_us_per_request\":"
                  << profile.subsequent_submit_us / requests.size()
                  << ",\"drain_us_per_request\":" << profile.drain_us / requests.size()
                  << ",\"reset_count\":" << profile.resets << "}}\n";
    } catch (const std::exception& error) {
        std::cerr << "MPDS MP4 compare error: " << error.what() << '\n';
        return 1;
    }
}
