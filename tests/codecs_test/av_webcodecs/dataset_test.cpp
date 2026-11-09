// Browser-side MP4 Dataset fixture. The runner drives a real WebCodecs decoder through the
// production Dataset API and asynchronously decodes/looks up samples.
// No native threads and no mock codec sessions.
#include "../../support/test_image.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/webcodecs.hpp"
#include "mpds/container/mp4.hpp"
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
std::unique_ptr<mpds::utils::Task<std::unique_ptr<mpds::Dataset>>> pending_open;
std::unique_ptr<mpds::utils::Task<mpds::Row>> pending;
std::uint32_t video_track = 0;
int result_size = 0;
std::uint64_t result_checksum = 0;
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

EMSCRIPTEN_KEEPALIVE int mpds_dataset_begin(const std::uint8_t* config, int config_size,
                                            const char* codec, int width, int height) {
    try {
        reader.reset();
        pending_open.reset();
        pending.reset();
        writer.reset();
        result_frame.clear();
        expected_frames.clear();
        file = std::make_shared<mpds::utils::MemoryFile>();
        writer =
            std::make_shared<mpds::av::MP4Container>(file, mpds::av::MP4Container::Mode::Write);
        if (!config || config_size < 7 || !codec || !*codec)
            throw std::invalid_argument("missing H.264 avcC");
        const mpds::av::VideoConfig parameters{
            .codec_id = codec,
            .codec_privdata = {config, config + config_size},
            .width = static_cast<std::uint32_t>(width),
            .height = static_cast<std::uint32_t>(height),
        };
        video_track = static_cast<std::uint32_t>(writer->add_track({
            .title = "video",
            .kind = mpds::av::TrackKind::Video,
            .timescale = 1'000'000,
        }));
        writer->write(video_track, {.config = parameters, .packet = std::nullopt});
        const mpds::DatasetSpec spec{
            .columns = {
                {"video", mpds::ImageSpec{
                              .shape = std::vector<std::size_t>{static_cast<std::size_t>(height),
                                                                static_cast<std::size_t>(width), 3},
                              .pixel_format = mpds::PixelFormat::RGB}}}};
        writer->set_metadata("mpds_metadata", spec.serialize());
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
        writer->write(
            video_track,
            {
                .packet =
                    mpds::Packet{
                        .data = {data, data + size},
                        .timestamp = mpds::utils::Fraction(pts_us, 1'000'000),
                        .type = keyframe ? mpds::av::PacketType::Key : mpds::av::PacketType::Delta,
                        .decode_timestamp = mpds::utils::Fraction(dts_us, 1'000'000),
                    },
            });
        return 0;
    } catch (const std::exception& error) {
        return failure("packet", error);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_dataset_open() {
    try {
        writer->finalize();
        writer.reset();
        pending_open = std::make_unique<mpds::utils::Task<std::unique_ptr<mpds::Dataset>>>(
            mpds::Dataset::open(file, {.executor = browser_schedule()}));
        pending_open->start();
        return 0;
    } catch (const std::exception& error) {
        return failure("open", error);
    }
}

// 0 = asynchronously pending, 1 = Dataset ready, -1 = exception.
EMSCRIPTEN_KEEPALIVE int mpds_dataset_open_poll() {
    try {
        if (!pending_open)
            throw std::logic_error("no MPDS Dataset open pending");
        if (!pending_open->ready())
            return 0;
        reader = pending_open->await_resume();
        pending_open.reset();
        if (reader->spec().columns.size() != 1)
            throw std::runtime_error("MPDS video metadata not round-tripped");
        return 1;
    } catch (const std::exception& error) {
        pending_open.reset();
        return failure("open poll", error);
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
        result_frame = mpds::test::image_bytes(row.at("video"));
        auto it = expected_frames.find(requested_pts);
        const std::size_t count = 64 * 64;
        if (it == expected_frames.end() || it->second.size() != count * 3 / 2 ||
            result_frame.size() != count * 3)
            throw std::runtime_error("Dataset frame reference missing or size mismatch");
        std::uint64_t difference = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto* rgb = result_frame.data() + 3 * i;
            const int full_luma = (54 * rgb[0] + 183 * rgb[1] + 19 * rgb[2] + 128) >> 8;
            const int limited_luma = 16 + (219 * full_luma + 127) / 255;
            difference += std::abs(limited_luma - int(it->second[i]));
        }
        if (difference > 20 * count)
            throw std::runtime_error("Dataset seek returned incorrect decoded pixels");
        result_size = static_cast<int>(result_frame.size());
        result_checksum = 0;
        for (auto byte : result_frame)
            result_checksum += byte;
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

EMSCRIPTEN_KEEPALIVE void mpds_dataset_close() {
    pending_open.reset();
    pending.reset();
    reader.reset();
    writer.reset();
    file.reset();
    result_frame.clear();
    expected_frames.clear();
}
}
