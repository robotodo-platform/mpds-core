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
    create.spec.v2().columns.emplace("sample_object", ScalarSpec{DataType::Object});
    create.column_options["sample_object"].encoder = "json";

    const std::vector<std::pair<Timestamp, Object>> expected{
        {Timestamp(0, 10), Object::parse(R"({"step":0,"label":"start"})")},
        {Timestamp(3, 10), Object::parse(R"({"step":1,"items":[true,null,42]})")},
    };
    {
        auto writer = create_dataset(file, std::move(create));
        for (const auto& [time, value] : expected)
            writer->write(time, {{"sample_object", value}}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.column_options["sample_object"].decoder = "json";
    auto reader = open_dataset(file, std::move(open));
    assert(reader->count().at("sample_object") == expected.size());
    assert(reader->get_coord_range().at("sample_object") ==
           (std::pair{expected.front().first, expected.back().first}));
    for (const auto& [time, value] : expected)
        assert(std::get<Object>(reader->read(time).get().at("sample_object")) == value);
    reader->close().get();
}

void run_arraycodec_roundtrip() {
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.v2().columns.emplace("sample_tensor", TensorSpec{});
    create.column_options["sample_tensor"].encoder = "arraycodec";

    const std::vector<std::pair<Timestamp, Bytes>> expected{
        {Timestamp(0, 100), {1, 2, 3, 4}},
        {Timestamp(5, 100), {10, 20, 30, 40}},
    };
    {
        auto writer = create_dataset(file, std::move(create));
        for (const auto& [time, bytes] : expected) {
            auto tensor = Tensor::from_buffer(Buffer::from_vector(bytes), {kDLUInt, 8, 1}, {4});
            writer->write(time, {{"sample_tensor", std::move(tensor)}}).get();
        }
        writer->close().get();
    }

    OpenOptions open;
    open.column_options["sample_tensor"].decoder = "arraycodec";
    auto reader = open_dataset(file, std::move(open));
    assert(reader->count().at("sample_tensor") == expected.size());
    assert(reader->get_coord_range().at("sample_tensor") ==
           (std::pair{expected.front().first, expected.back().first}));
    for (const auto& [time, bytes] : expected) {
        const auto row = reader->read(time).get();
        const auto& view = std::get<std::shared_ptr<const Tensor>>(row.at("sample_tensor"))->view();
        assert(view.ndim == 1 && view.shape[0] == 4);
        const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        assert(Bytes(data, data + bytes.size()) == bytes);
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
            writer->write(time, {{"sample_image", video_frame(luma)}}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.device = DeviceSpec{DeviceType::CPU};
    open.column_options["sample_image"].decoder = selector;
    auto reader = open_dataset(file, std::move(open));
    assert(reader->count() ==
           (std::map<std::string, std::size_t>{{"sample_idle", 0}, {"sample_image", 3}}));
    assert(reader->get_coord_range().at("sample_image") ==
           (std::pair{frames.front().first, frames.back().first}));
    for (const auto& [time, luma] : frames)
        check_pixel(reader->read(time).get().at("sample_image"), luma, format.tolerance);
    check_pixel(
        reader->read(Timestamp(3, 25), std::nullopt, ReadMode::Previous).get().at("sample_image"),
        96, format.tolerance);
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
    for (const auto& format : image_formats()) {
        if (format.name == selected) {
            run_image_format_roundtrip(format);
            return;
        }
    }
    throw std::invalid_argument("unknown format test case: " + std::string(selected));
}
