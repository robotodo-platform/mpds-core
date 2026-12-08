// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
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

} // namespace

void test_main(int argc, char** argv) {
    if (argc == 1) {
        run_json_roundtrip();
        run_arraycodec_roundtrip();
        for (const auto& format : image_formats())
            run_image_format_roundtrip(format);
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
    if (selected == "nvh264" || selected == "nvh265" || selected == "nvav1") {
        run_nvcodec_cpu_roundtrip(selected.substr(2));
        return;
    }
    for (const auto& format : image_formats()) {
        if (format.name == selected) {
            run_image_format_roundtrip(format);
            return;
        }
    }
    throw std::invalid_argument("unknown format test case: " + std::string(selected));
}
