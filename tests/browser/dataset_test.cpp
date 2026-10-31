#include "mpds/codecs/utils.hpp"
#include "mpds/codecs/webcodecs.hpp"
#include "mpds/container/mp4.hpp"
// Real single-threaded MPDS Dataset + GPAC + WebCodecs integration fixture.
// Generates MPDS MP4 from real FFmpeg H.264 packets, reopens using the
// production Dataset API and asynchronously decodes/looks up samples.
// No native threads and no mock codec sessions.
#include "mpds/codecs/av_codec.hpp"
#include "mpds/dataset.hpp"
#include "mpds/utils/io.hpp"
#include <cstdint>
#include <cstdio>
#include <emscripten.h>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
std::shared_ptr<mpds::utils::MemoryFile> file;
std::shared_ptr<mpds::av::MP4Container> writer;
std::unique_ptr<mpds::Dataset> reader;
std::unique_ptr<mpds::utils::Task<mpds::Row>> pending;
std::uint32_t video_track = 0;
std::uint32_t annotation_track = 0;
int result_size = 0;
std::uint64_t result_checksum = 0;
int result_annotation_id = -1;
mpds::Bytes result_frame;
std::unordered_map<int, mpds::Bytes> expected_frames;
int requested_pts = -1;

mpds::utils::Schedule browser_schedule() {
    return [](std::function<void()> callback) {
        auto* deferred = new std::function<void()>(std::move(callback));
        emscripten_async_call(
            [](void* ctx) {
                std::unique_ptr<std::function<void()>> callback(
                    static_cast<std::function<void()>*>(ctx));
                (*callback)();
            },
            deferred, 0);
    };
}

int failure(const char* action, const std::exception& error) {
    std::fprintf(stderr, "MPDS WASM Dataset %s failed: %s\n", action, error.what());
    return -1;
}
} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int mpds_dataset_begin(const std::uint8_t* config, int config_size, int width,
                                            int height) {
    try {
        reader.reset();
        pending.reset();
        writer.reset();
        result_frame.clear();
        expected_frames.clear();
        file = std::make_shared<mpds::utils::MemoryFile>();
        writer =
            std::make_shared<mpds::av::MP4Container>(file, mpds::av::MP4Container::Mode::Write);
        if (!config || config_size < 7)
            throw std::invalid_argument("missing H.264 avcC");
        mpds::av::CodecParameters parameters{mpds::av::CodecId::H264,
                                             {config, config + config_size},
                                             mpds::av::BitstreamFormat::LengthPrefixedNAL,
                                             static_cast<std::uint32_t>(width),
                                             static_cast<std::uint32_t>(height)};
        video_track = static_cast<std::uint32_t>(writer->add_video_track(1'000'000));
        writer->configure_video_track(video_track, mpds::av::decoder_config(parameters));
        annotation_track = static_cast<std::uint32_t>(writer->add_data_track(1'000'000));
        writer->set_metadata(
            "mpds_metadata",
            R"({"version":"1.1.0","features":{"video":{"type":"video/h264","index":0,"time_base":"1/1000000"},"annotation":{"type":"application/json","index":1,"time_base":"1/1000000"}}})");
        return 0;
    } catch (const std::exception& error) {
        return failure("begin", error);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_packet(const std::uint8_t* data, int size, int pts_us,
                                             int dts_us, int keyframe) {
    try {
        if (!writer || !data || size <= 0)
            throw std::logic_error("no open MPDS writer");
        writer->write_sample(video_track, {pts_us, {data, data + size}, keyframe != 0, dts_us});
        return 0;
    } catch (const std::exception& error) {
        return failure("packet", error);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_open() {
    try {
        // Independent, sparse JSON feature on a separate MP4 data track.
        // The browser Dataset must not alter these coordinates when seeking
        // around reordered video pictures.
        for (const auto [pts, text] : {std::pair{0, std::string_view(R"({"id":1})")},
                                       std::pair{280'000, std::string_view(R"({"id":2})")}}) {
            writer->write_sample(annotation_track,
                                 {pts, mpds::Bytes(text.begin(), text.end()), true, pts});
        }
        writer->finalize();
        writer.reset();
        reader = mpds::Dataset::open(file, browser_schedule(),
                                     [](const mpds::FeatureInfo&, mpds::av::VideoDecoderInit init) {
                                         return mpds::av::make_webcodecs_decoder(std::move(init));
                                     });
        if (reader->features().size() != 2)
            throw std::runtime_error("MPDS video/JSON metadata not round-tripped");
        return static_cast<int>(file->size());
    } catch (const std::exception& error) {
        return failure("open", error);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_request(int pts_us) {
    try {
        if (!reader || pending)
            throw std::logic_error("MPDS Dataset read already pending or not open");
        requested_pts = pts_us;
        pending = std::make_unique<mpds::utils::Task<mpds::Row>>(
            reader->read(mpds::utils::Fraction(pts_us, 1'000'000)));
        pending->start();
        return 0;
    } catch (const std::exception& error) {
        return failure("request", error);
    }
}

// 0 = asynchronously pending, 1 = result available, -1 = exception.
EMSCRIPTEN_KEEPALIVE int mpds_dataset_poll() {
    try {
        if (!pending)
            throw std::logic_error("no MPDS Dataset read pending");
        if (!pending->ready())
            return 0;
        auto row = pending->await_resume();
        auto bytes = mpds::av::pack_i420(std::get<mpds::Image>(row.at("video")));
        result_frame = std::move(bytes);
        auto it = expected_frames.find(requested_pts);
        if (it == expected_frames.end() || result_frame.size() != it->second.size())
            throw std::runtime_error("Dataset frame reference missing or size mismatch");
        std::uint64_t difference = 0;
        for (std::size_t i = 0; i < result_frame.size(); ++i)
            difference += std::abs(int(result_frame[i]) - int(it->second[i]));
        if (difference > 15 * result_frame.size())
            throw std::runtime_error("Dataset seek returned incorrect decoded pixels");
        result_size = static_cast<int>(result_frame.size());
        result_checksum = 0;
        for (auto byte : result_frame)
            result_checksum += byte;
        result_annotation_id = -1;
        if (auto it = row.find("annotation"); it != row.end()) {
            const auto& encoded = std::get<mpds::Bytes>(it->second);
            const std::string text(encoded.begin(), encoded.end());
            if (text == R"({"id":1})")
                result_annotation_id = 1;
            else if (text == R"({"id":2})")
                result_annotation_id = 2;
            else
                throw std::runtime_error("unexpected opaque annotation payload");
        }
        const auto expected_annotation = requested_pts == 0 ? 1 : requested_pts == 280'000 ? 2 : -1;
        if (result_annotation_id != expected_annotation)
            throw std::runtime_error("independent JSON feature differs from expected coordinate");
        pending.reset();
        return 1;
    } catch (const std::exception& error) {
        pending.reset();
        return failure("poll", error);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_last_size() {
    return result_size;
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_expect(const std::uint8_t* bytes, int size, int pts_us) {
    try {
        if (!bytes || size != 64 * 64 * 3 / 2)
            throw std::invalid_argument("invalid independent Dataset frame reference");
        if (!expected_frames.emplace(pts_us, mpds::Bytes(bytes, bytes + size)).second)
            throw std::invalid_argument("duplicate Dataset reference timestamp");
        return 0;
    } catch (const std::exception& e) {
        return failure("expect", e);
    }
}

EMSCRIPTEN_KEEPALIVE double mpds_dataset_last_checksum() {
    return static_cast<double>(result_checksum);
}

// The frame stays alive until the next read or close.
EMSCRIPTEN_KEEPALIVE const std::uint8_t* mpds_dataset_last_frame_ptr() {
    return result_frame.data();
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_last_annotation_id() {
    return result_annotation_id;
}

EMSCRIPTEN_KEEPALIVE void mpds_dataset_close() {
    pending.reset();
    reader.reset();
    writer.reset();
    file.reset();
    result_frame.clear();
    expected_frames.clear();
}
}
