#include "mpds/spec.hpp"
#include <cassert>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace {
template <class F> void rejects(F&& fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    assert(failed);
}
} // namespace

void test_main(int, char**) {
    using namespace mpds;

    DatasetSpec spec{
        .index = DataType::Fraction,
        .columns =
            {
                {"camera", ImageSpec{.shape = std::vector<std::size_t>{224, 224, 3},
                                     .pixel_format = PixelFormat::RGB}},
                {"camera_yuv420p", ImageSpec{.shape = std::vector<std::size_t>{224, 224},
                                             .pixel_format = PixelFormat::YUV420P}},
                {"camera_nv12", ImageSpec{.shape = std::vector<std::size_t>{224, 224},
                                          .pixel_format = PixelFormat::NV12}},
                {"imu", ArraySpec{.shape = {3}, .dtype = DataType::Float32}},
                {"temperature", DataType::Float32},
                {"frame_id", DataType::Int64},
                {"label", DataType::String},
                {"blob", DataType::Bytes},
            },
    };
    const auto json = spec.serialize();
    assert(json.find("\"version\":\"2.0.0\"") != std::string::npos);
    assert(json.find("\"pixel_format\":\"rgb24\"") != std::string::npos);
    assert(json.find("\"pixel_format\":\"yuv420p\"") != std::string::npos);
    assert(json.find("\"pixel_format\":\"nv12\"") != std::string::npos);
    assert(json.find("\"index\":{\"type\":\"fraction\"}") != std::string::npos);
    assert(json.find("\"columns\":{\"camera\":{") != std::string::npos);
    assert(json.find("\"temperature\":{\"type\":\"float32\"}") != std::string::npos);
    assert(json.find("\"imu\":{\"type\":\"array\",\"shape\":[3],\"dtype\":\"float32\"}") !=
           std::string::npos);
    const auto parsed = DatasetSpec::parse(json);
    assert(parsed.index == DataType::Fraction);
    assert(parsed.columns.size() == spec.columns.size());
    for (std::size_t i = 0; i < spec.columns.size(); ++i) {
        assert(parsed.columns[i].first == spec.columns[i].first);
        assert(parsed.columns[i].second == spec.columns[i].second);
    }
    assert(parsed.serialize() == json);

    // Image schema fields are independently optional, with no inferred defaults.
    DatasetSpec partial{
        .columns =
            {
                {"none", ImageSpec{}},
                {"shape_only", ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}}},
                {"format_only", ImageSpec{.pixel_format = PixelFormat::L}},
            },
    };
    const auto partial_json = partial.serialize();
    assert(partial_json.find(R"("none":{"type":"image"})") != std::string::npos);
    assert(partial_json.find(R"("shape_only":{"type":"image","shape":[32,48,3]})") !=
           std::string::npos);
    assert(partial_json.find(R"("format_only":{"type":"image","pixel_format":"gray"})") !=
           std::string::npos);
    assert(DatasetSpec::parse(partial_json).columns == partial.columns);
    assert(DatasetSpec::parse(partial_json).serialize() == partial_json);
    assert(PixelFormat::RGB == PixelFormat::RGB24);
    assert(PixelFormat::L == PixelFormat::GRAY8);
    ImageSpec{}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .pixel_format = PixelFormat::YUV420P}
        .validate();
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32}}.validate(); });
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32, 48, 4}}.validate(); });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{31, 48}, .pixel_format = PixelFormat::NV12}
            .validate();
    });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .pixel_format = PixelFormat::RGB24}
            .validate();
    });
    rejects([] { ImageSpec{.pixel_format = static_cast<PixelFormat>(255)}.validate(); });
    rejects([] {
        DatasetSpec{.columns = {{"invalid", ImageSpec{.shape = std::vector<std::size_t>{8}}}}}
            .serialize();
    });

    TensorImage rgb(48, 32, PixelFormat::RGB24, Buffer::from_vector(Bytes(48 * 32 * 3)));
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}, .pixel_format = PixelFormat::RGB24}
        .validate(rgb);
    rejects([&] { ImageSpec{.shape = std::vector<std::size_t>{31, 48, 3}}.validate(rgb); });
    rejects([&] { ImageSpec{.pixel_format = PixelFormat::GRAY8}.validate(rgb); });

    // V2 format strings follow FFmpeg naming; no legacy-name parse path.
    for (const auto name : {"Gray8", "RGB24", "I420", "NV12"}) {
        auto legacy = partial_json;
        const auto start = legacy.find("\"gray\"");
        assert(start != std::string::npos);
        legacy.replace(start, 6, std::string("\"") + name + "\"");
        rejects([&] { (void)DatasetSpec::parse(legacy); });
    }
    // Parse a schema written independently of our serializer.
    const auto example = DatasetSpec::parse(R"({
        "version": "2.0.0",
        "index": {"type": "fraction"},
        "columns": {
            "some_camera": {"type": "image", "shape": [480, 640, 3], "pixel_format": "rgb24"},
            "some_state": {"type": "object"}
        }
    })");
    assert(example.columns.size() == 2);
    assert(example.columns[0].first == "some_camera");
    assert(example.columns[0].second ==
           DType(ImageSpec{.shape = std::vector<std::size_t>{480, 640, 3},
                           .pixel_format = PixelFormat::RGB24}));
    assert(example.columns[1].first == "some_state");
    assert(example.columns[1].second == DType(DataType::Object));
    assert(DatasetSpec::parse(example.serialize()).columns == example.columns);

    for (
        const auto invalid : {
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"image","unexpected":1}}})",
            R"({"version":"2.0.0","index":{"type":"datetime"},"columns":{}})",
            R"({"version":"2.0.0","index":{"type":"int64"},"columns":{}})",
            R"({"version":"1.0.0","index":{"type":"fraction"},"columns":{}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"oops"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"int64"},"x":{"type":"int64"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"":{"type":"object"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[3,0,3]}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[4,5,3],"pixel_format":"unknown"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"float32","extra":1}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"array","shape":[3]}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"array","shape":[3],"dtype":"object"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":[]})",
            R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":{}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":[{"name":"x","type":{"name":"object"}}]})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"object","type":"image"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"index":{"type":"fraction"},"columns":{}})",
        }) {
        rejects([&] { (void)DatasetSpec::parse(invalid); });
    }
    rejects([&] {
        auto bad = spec;
        bad.columns.emplace_back("camera", DataType::Bool);
        bad.serialize();
    });
}
