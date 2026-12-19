// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {

struct FormatCase {
    std::string_view name;
    std::map<std::string, std::string> encoder_options{};
    int tolerance = 12;
};

void run_json_roundtrip() {
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.columns.emplace("sample_object", ScalarSpec{DataType::Object});
    create.column_options["sample_object"].encoder = "json";

    const std::vector<std::pair<Timestamp, Object>> expected{
        {Timestamp(0, 10), Object::parse(R"({"step":0,"label":"start"})")},
        {Timestamp(3, 10), Object::parse(R"({"step":1,"items":[true,null,42]})")},
    };
    {
        auto writer = create_dataset(file, std::move(create));
        for (const auto& [time, value] : expected)
            writer->write_sample({time, "sample_object", value}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.column_options["sample_object"].decoder = "json";
    auto reader = open_dataset(file, std::move(open));
    assert((collect_coords(*reader) ==
            std::vector<SampleCoord>{{expected[0].first, "sample_object"},
                                     {expected[1].first, "sample_object"}}));
    for (const auto& [time, value] : expected)
        assert(std::get<Object>(read_at(*reader, time).at("sample_object")) == value);
    reader->close().get();
}

void run_arraycodec_roundtrip() {
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.columns.emplace("sample_tensor", TensorSpec{});
    create.column_options["sample_tensor"].encoder = "arraycodec";

    const std::vector<std::pair<Timestamp, Bytes>> expected{
        {Timestamp(0, 100), {1, 2, 3, 4}},
        {Timestamp(5, 100), {10, 20, 30, 40}},
    };
    {
        auto writer = create_dataset(file, std::move(create));
        for (const auto& [time, bytes] : expected) {
            auto tensor =
                Tensor::from_buffer(Buffer::from_vector(bytes), {TensorDTypeCode::UInt, 8, 1}, {4});
            writer->write_sample({time, "sample_tensor", std::move(tensor)}).get();
        }
        writer->close().get();
    }

    OpenOptions open;
    open.column_options["sample_tensor"].decoder = "arraycodec";
    auto reader = open_dataset(file, std::move(open));
    assert((collect_coords(*reader) ==
            std::vector<SampleCoord>{{expected[0].first, "sample_tensor"},
                                     {expected[1].first, "sample_tensor"}}));
    for (const auto& [time, bytes] : expected) {
        const auto row = read_at(*reader, time);
        const auto& tensor = *std::get<std::shared_ptr<const Tensor>>(row.at("sample_tensor"));
        assert(tensor.shape().size() == 1 && tensor.shape()[0] == 4);
        const auto data_buffer = tensor.to_buffer();
        const auto data = data_buffer.bytes();
        assert(Bytes(data.begin(), data.end()) == bytes);
    }
    reader->close().get();
}

void run_image_format_roundtrip(const FormatCase& format) {
    const std::string selector(format.name);
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec = video_schema({"sample_image", "sample_idle"});
    create.device = DeviceSpec{DeviceType::CPU};
    create.column_options["sample_image"].encoder = selector;
    create.column_options["sample_image"].encoder_options = format.encoder_options;
    create.column_options["sample_idle"].encoder = selector;
    create.column_options["sample_idle"].encoder_options = format.encoder_options;

    const std::vector<std::pair<Timestamp, std::uint8_t>> frames{
        {Timestamp(1, 25), 40},
        {Timestamp(2, 25), 96},
        {Timestamp(4, 25), 160},
    };
    {
        auto writer = create_dataset(file, std::move(create));
        for (const auto& [time, luma] : frames)
            writer->write_sample({time, "sample_image", video_frame(luma)}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.device = DeviceSpec{DeviceType::CPU};
    open.column_options["sample_image"].decoder = selector;
    auto reader = open_dataset(file, std::move(open));
    assert(
        (collect_coords(*reader) == std::vector<SampleCoord>{{frames[0].first, "sample_image"},
                                                             {frames[1].first, "sample_image"},
                                                             {frames[2].first, "sample_image"}}));
    for (const auto& [time, luma] : frames)
        check_pixel(read_at(*reader, time).at("sample_image"), luma, format.tolerance);
    assert(read_at(*reader, Timestamp(3, 25)).empty());
    reader->close().get();
}

const std::vector<FormatCase>& image_formats() {
    static const std::vector<FormatCase> cases{
        {"h264"},
        // TODO: Re-enable after mpds-gst upgrades x265 and validates portable
        // AArch64 CPU dispatch. x265 3.6 currently emits an SVE instruction
        // that causes SIGILL on Orin (Cortex-A78AE). Related upstream CPU
        // dispatch issue: https://github.com/Multicorewareinc/x265/issues/735
        {"av1"},
        {"jpeg"},
    };
    return cases;
}

// Explicit hardware cases are run on NVIDIA hosts, not in the CPU baseline.
void run_nvcodec_cpu_roundtrip(std::string_view codec) {
    constexpr std::uint32_t width = 320, height = 240;
    const auto encoder = "gstreamer:nv" + std::string(codec) + "enc";
    const auto decoder = "gstreamer:nv" + std::string(codec) + "dec";
    for (const auto device : {std::optional<DeviceSpec>{},
                              std::optional<DeviceSpec>{DeviceSpec{}}}) {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions create;
        create.spec.columns.emplace("camera", ImageSpec{.format = ImageFormat::RGB24});
        create.device = device;
        create.column_options["camera"] = {.encoder = encoder, .time_base = Timestamp(1, 30)};
        auto writer = create_dataset(file, std::move(create));
        for (int i = 0; i < 3; ++i) {
            auto image = Image::from_buffer(Buffer::from_vector(Bytes(width * height * 3, 40 + i * 60)),
                                            width, height, ImageFormat::RGB24);
            writer->write_sample({Timestamp(i, 30), "camera", std::move(image)}).get();
        }
        writer->close().get();

        OpenOptions open;
        open.device = device;
        open.column_options["camera"].decoder = decoder;
        auto reader = open_dataset(file, std::move(open));
        auto samples = reader->read_samples();
        for (int i = 0; i < 3; ++i) {
            auto sample = samples.next().get();
            assert(sample && sample->coord == Timestamp(i, 30) && sample->key == "camera");
            const auto& image = std::get<std::shared_ptr<const Image>>(sample->value);
            assert(image->width() == width && image->height() == height);
            // Tensor::to_buffer requires CPU-resident storage, not an implicit download.
            const auto buffer = image->to_tensor()->to_buffer();
            assert(buffer.device() == DeviceSpec{});
            assert(buffer.size() == width * height * 3);
            assert(std::abs(int(buffer.bytes().front()) - (40 + i * 60)) <= 12);
        }
        assert(!samples.next().get());
        reader->close().get();
    }
}

// Exercise timestamp reconstruction through the public Dataset API. Unique
// spatial frame IDs distinguish frame identity from timestamp membership.
void run_video_timing_roundtrip(std::string_view encoder, std::string_view decoder,
                                const std::map<std::string, std::string>& options,
                                Timestamp time_base, const std::vector<int>& gaps, int n,
                                int origin) {
    constexpr std::uint32_t width = 320, height = 240;
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.columns.emplace("camera", ImageSpec{.format = ImageFormat::RGB24});
    create.column_options["camera"] = {.encoder = std::string(encoder),
                                        .encoder_options = options,
                                        .time_base = time_base};
    std::vector<SampleCoord> expected;
    auto writer = create_dataset(file, std::move(create));
    auto tick = origin;
    for (int i = 0; i < n; ++i) {
        const Timestamp time(tick * time_base.numerator(), time_base.denominator());
        expected.push_back({time, "camera"});
        Bytes pixels(width * height * 3);
        for (std::size_t p = 0; p < pixels.size(); ++p) {
            const auto band = (p / 3 % width) / 40;
            pixels[p] = (i & (1 << band)) ? 220 : 30;
        }
        auto image = Image::from_buffer(Buffer::from_vector(std::move(pixels)), width, height,
                                        ImageFormat::RGB24);
        writer->write_sample({time, "camera", std::move(image)}).get();
        tick += gaps[static_cast<std::size_t>(i) % gaps.size()];
    }
    writer->close().get();
    OpenOptions open;
    open.column_options["camera"].decoder = std::string(decoder);
    auto reader = open_dataset(file, std::move(open));
    assert(collect_coords(*reader) == expected);
    const auto check = [&](const Value& value, int frame) {
        const auto& image = *std::get<std::shared_ptr<const Image>>(value);
        assert(image.width() == width && image.height() == height);
        const auto buffer = image.to_tensor()->to_buffer();
        assert(buffer.size() == width * height * 3);
        const auto pixels = buffer.bytes();
        for (unsigned band = 0; band < 8; ++band) {
            const auto expected = (frame & (1 << band)) ? 220 : 30;
            for (unsigned x = band * 40 + 8; x < (band + 1) * 40 - 8; ++x)
                for (unsigned y = 32; y < height - 32; y += 16)
                    for (unsigned c = 0; c < 3; ++c)
                        assert(std::abs(int(pixels[(y * width + x) * 3 + c]) - expected) <= 12);
        }
    };
    {
        auto samples = reader->read_samples();
        for (int i = 0; i < n; ++i) {
            auto sample = samples.next().get();
            assert(sample && sample->coord == expected[i].coord && sample->key == "camera");
            check(sample->value, i);
        }
        assert(!samples.next().get());
    }
    std::vector<int> order;
    for (int i = 0; i < n; ++i)
        order.push_back(i);
    std::mt19937 random(42);
    std::shuffle(order.begin(), order.end(), random);
    for (const auto i : order)
        check(read_at(*reader, expected[i].coord).at("camera"), i);
    {
        const int begin = n / 3;
        auto samples = reader->read_samples(
            {.coords = Interval{.begin = expected[begin].coord}});
        for (int i = begin; i < n; ++i) {
            auto sample = samples.next().get();
            assert(sample && sample->coord == expected[i].coord);
            check(sample->value, i);
        }
        assert(!samples.next().get());
    }
    reader->close().get();
}

void run_timing_cases(std::string_view selected) {
    const bool jetson = selected.starts_with("nvv4l2");
    const bool nvidia = selected.starts_with("nv");
    const bool av1 = selected == "nvav1" || selected == "rav1";
    const bool hevc = selected.ends_with("265");
    const auto plugin = std::string(selected) + "enc";
    const auto encoder = "gstreamer:" + plugin;
    const auto software = av1 ? "gstreamer:dav1ddec"
                        : hevc ? "gstreamer:avdec_h265"
                               : "gstreamer:avdec_h264";
    std::vector<std::string> decoders{software};
    if (nvidia)
        decoders.push_back(jetson ? "gstreamer:nvv4l2decoder"
                                   : "gstreamer:" + std::string(selected) + "dec");
    const auto bframes = jetson ? 2 : 4;
    std::map<std::string, std::string> options;
    if (selected == "x264")
        options = {{"bframes", "4"}, {"b-adapt", "false"}, {"speed-preset", "ultrafast"},
                   {"key-int-max", "12"}};
    else if (selected == "x265")
        options = {{"option-string", "bframes=4:b-adapt=0"}, {"speed-preset", "ultrafast"},
                   {"key-int-max", "12"}};
    else if (selected == "rav1")
        options = {{"speed-preset", "10"}, {"quantizer", "40"}};
    else if (jetson) {
        options = {{"num-B-Frames", std::to_string(bframes)}};
        if (!hevc)
            options.emplace("profile", "2");
    } else
        options = {{"bframes", std::to_string(bframes)}, {"gop-size", "12"}};

    for (const auto& decoder : decoders) {
        // On Jetson an incomplete B-frame group has a separate encoder EOS
        // defect. Exercise a complete group here rather than accepting loss.
        const int n = jetson ? 31 : 37;
        for (const auto time_base : {Timestamp(1, 25), Timestamp(1001, 30000),
                                     Timestamp(1, 1000)}) {
            run_video_timing_roundtrip(encoder, decoder, options, time_base, {1}, n, 0);
            run_video_timing_roundtrip(encoder, decoder, options, time_base,
                                       {1, 25, 1, 1, 17}, n, 0);
            run_video_timing_roundtrip(encoder, decoder, options, time_base,
                                       {1000, 1, 1, 1, 1}, n, 100);
        }
        if (!jetson) {
            run_video_timing_roundtrip(encoder, decoder, options, Timestamp(1, 30), {1}, 1, 0);
            run_video_timing_roundtrip(encoder, decoder, options, Timestamp(1, 30), {1, 25}, 3, 0);
        } else {
            for (const auto count : {0, 1}) {
                auto variant = options;
                variant["num-B-Frames"] = std::to_string(count);
                run_video_timing_roundtrip(encoder, decoder, variant, Timestamp(1001, 30000),
                                           {1}, n, 0);
                run_video_timing_roundtrip(encoder, decoder, variant, Timestamp(1001, 30000),
                                           {1000, 1, 1, 1, 1}, n, 0);
            }
        }
    }
}

void run_av1_auto_preference_roundtrip() {
    // CTest raises SVT-AV1 above rav1e's native GStreamer rank. MPDS must
    // still prefer rav1e locally, without changing the process-wide registry.
    run_video_timing_roundtrip("av1", "gstreamer:dav1ddec", {}, Timestamp(1, 25),
                               {1000, 1, 1, 1, 1}, 67, 0);
}

void run_yuv_planar_roundtrip() {
    constexpr std::uint32_t width = 64, height = 48;
    const TensorDType u8{TensorDTypeCode::UInt, 8, 1};
    for (const auto format : {ImageFormat::YUV420P, ImageFormat::NV12}) {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions create;
        create.spec.columns.emplace(
            "camera", ImageSpec{.shape = std::vector<std::size_t>{height, width}, .format = format});
        create.column_options["camera"] = {.time_base = Timestamp(1, 25)};
        auto writer = create_dataset(file, std::move(create));
        for (int i = 0; i < 3; ++i) {
            const std::uint8_t y_val = static_cast<std::uint8_t>(60 + i * 50);
            // Use padded row strides to exercise multi-plane strided wrapping.
            constexpr std::size_t y_stride = width + 16;
            Bytes y_bytes(y_stride * height, 0xee);
            for (std::uint32_t r = 0; r < height; ++r)
                std::fill_n(y_bytes.data() + r * y_stride, width, y_val);
            auto y = Tensor::from_buffer(Buffer::from_vector(std::move(y_bytes)), u8,
                                         {height, width},
                                         std::vector<std::int64_t>{static_cast<std::int64_t>(y_stride), 1});
            std::shared_ptr<const Image> img;
            if (format == ImageFormat::NV12) {
                constexpr std::size_t uv_stride = width + 16;
                Bytes uv_bytes(uv_stride * (height / 2), 0xee);
                for (std::uint32_t r = 0; r < height / 2; ++r)
                    std::fill_n(uv_bytes.data() + r * uv_stride, width, 128);
                auto uv = Tensor::from_buffer(
                    Buffer::from_vector(std::move(uv_bytes)), u8, {height / 2, width / 2, 2},
                    std::vector<std::int64_t>{static_cast<std::int64_t>(uv_stride), 2, 1});
                img = Image::from_planes({y, uv}, ImageFormat::NV12);
            } else {
                constexpr std::size_t c_stride = width / 2 + 8;
                Bytes u_bytes(c_stride * (height / 2), 0xee);
                Bytes v_bytes(c_stride * (height / 2), 0xee);
                for (std::uint32_t r = 0; r < height / 2; ++r) {
                    std::fill_n(u_bytes.data() + r * c_stride, width / 2, 128);
                    std::fill_n(v_bytes.data() + r * c_stride, width / 2, 128);
                }
                auto u = Tensor::from_buffer(
                    Buffer::from_vector(std::move(u_bytes)), u8, {height / 2, width / 2},
                    std::vector<std::int64_t>{static_cast<std::int64_t>(c_stride), 1});
                auto v = Tensor::from_buffer(
                    Buffer::from_vector(std::move(v_bytes)), u8, {height / 2, width / 2},
                    std::vector<std::int64_t>{static_cast<std::int64_t>(c_stride), 1});
                img = Image::from_planes({y, u, v}, ImageFormat::YUV420P);
            }
            writer->write_sample({Timestamp(i, 25), "camera", std::move(img)}).get();
        }
        writer->close().get();

        auto reader = open_dataset(file);
        auto samples = reader->read_samples();
        for (int i = 0; i < 3; ++i) {
            auto sample = samples.next().get();
            assert(sample && sample->coord == Timestamp(i, 25));
            const auto& img = std::get<std::shared_ptr<const Image>>(sample->value);
            assert(img->format() == format);
            assert(img->width() == width && img->height() == height);
            auto planes = img->planes();
            assert(planes.size() == (format == ImageFormat::YUV420P ? 3u : 2u));
            const auto y_packed = planes[0]->to_buffer();
            assert(y_packed.size() == width * height);
            const int expected_y = 60 + i * 50;
            assert(std::abs(int(y_packed.bytes()[width * (height / 2) + width / 2]) - expected_y) <= 12);
            const auto full = img->to_buffer();
            assert(full.size() == width * height * 3 / 2);
            // On-demand GStreamerImage::reformat() to RGB24.
            auto rgb = img->reformat(ImageFormat::RGB24);
            assert(rgb->format() == ImageFormat::RGB24);
            assert(rgb->width() == width && rgb->height() == height);
            auto rgb_tensor = rgb->to_tensor();
            assert(rgb_tensor->shape().size() == 3 && rgb_tensor->shape()[2] == 3);
            assert(img->reformat(format)->format() == format);
        }
        assert(!samples.next().get());
        reader->close().get();
    }

    // Non-contiguous BGR->RGB view (negative channel stride) encodes cleanly via lazy packing.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions create;
        create.spec.columns.emplace(
            "camera",
            ImageSpec{.shape = std::vector<std::size_t>{height, width, 3},
                      .format = ImageFormat::RGB24});
        create.column_options["camera"] = {.time_base = Timestamp(1, 25)};
        auto writer = create_dataset(file, std::move(create));
        Bytes bgr_bytes(width * height * 3);
        for (std::size_t p = 0; p < width * height; ++p) {
            bgr_bytes[p * 3 + 0] = 30;  // B
            bgr_bytes[p * 3 + 1] = 120; // G
            bgr_bytes[p * 3 + 2] = 210; // R
        }
        auto bgr_view = Tensor::from_buffer(
            Buffer::from_vector(std::move(bgr_bytes)), u8, {height, width, 3},
            std::vector<std::int64_t>{static_cast<std::int64_t>(width * 3), 3, -1}, 2);
        auto img = Image::from_tensor(bgr_view, ImageFormat::RGB24);
        writer->write_sample({Timestamp(0, 25), "camera", std::move(img)}).get();
        writer->close().get();

        auto reader = open_dataset(file);
        auto sample = reader->read_samples().next().get();
        assert(sample);
        const auto& decoded = std::get<std::shared_ptr<const Image>>(sample->value);
        const auto rgb = decoded->to_buffer();
        const auto px = rgb.bytes();
        const std::size_t mid = (width * (height / 2) + width / 2) * 3;
        assert(std::abs(int(px[mid + 0]) - 210) <= 15);
        assert(std::abs(int(px[mid + 1]) - 120) <= 15);
        assert(std::abs(int(px[mid + 2]) - 30) <= 15);
        reader->close().get();
    }
}

} // namespace

void test_main(int argc, char** argv) {
    if (argc == 1) {
        run_json_roundtrip();
        run_arraycodec_roundtrip();
        for (const auto& format : image_formats())
            run_image_format_roundtrip(format);
        run_yuv_planar_roundtrip();
        return;
    }
    assert(argc == 2);
    const std::string_view selected(argv[1]);
    if (selected == "json") {
        run_json_roundtrip();
        return;
    }
    if (selected == "arraycodec") {
        run_arraycodec_roundtrip();
        return;
    }
    if (selected == "av1-preference") {
        run_av1_auto_preference_roundtrip();
        return;
    }
    if (selected == "yuv") {
        run_yuv_planar_roundtrip();
        return;
    }
    if (selected == "nvh264" || selected == "nvh265" || selected == "nvav1") {
        run_nvcodec_cpu_roundtrip(selected.substr(2));
        return;
    }
    if (selected.ends_with("-timing")) {
        const auto encoder = selected.substr(0, selected.size() - 7);
        if (encoder == "x264" || encoder == "x265" || encoder == "nvh264" ||
            encoder == "nvh265" || encoder == "nvv4l2h264" || encoder == "nvv4l2h265" ||
            encoder == "nvav1" || encoder == "rav1") {
            run_timing_cases(encoder);
            return;
        }
    }
    for (const auto& format : image_formats()) {
        if (format.name == selected) {
            run_image_format_roundtrip(format);
            return;
        }
    }
    throw std::invalid_argument("unknown format test case: " + std::string(selected));
}
