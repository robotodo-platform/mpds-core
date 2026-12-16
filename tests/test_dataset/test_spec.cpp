// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset/spec.hpp"
#include "mpds/errors.hpp"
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
            .coords = ScalarSpec{DataType::Fraction},
            .columns =
                {
                    {"", ScalarSpec{DataType::Object}},
                    {"camera", ImageSpec{.shape = std::vector<std::size_t>{224, 224, 3},
                                         .format = ImageFormat::RGB}},
                    {"camera_yuv420p", ImageSpec{.shape = std::vector<std::size_t>{224, 224},
                                                 .format = ImageFormat::YUV420P}},
                    {"camera_nv12", ImageSpec{.shape = std::vector<std::size_t>{224, 224},
                                              .format = ImageFormat::NV12}},
                    {"imu",
                     TensorSpec{.shape = std::vector<std::size_t>{3}, .dtype = DataType::Float32}},
                    {"any_tensor", TensorSpec{}},
                    {"temperature", ScalarSpec{DataType::Float32}},
                    {"frame_id", ScalarSpec{DataType::Int64}},
                    {"label", ScalarSpec{DataType::String}},
                    {"blob", ScalarSpec{DataType::Bytes}},
                },
    };
    const auto json = spec.serialize();
    const auto document = json;
    assert(document.at("version") == "2.0.0");
    assert(document.at("coords").at("type") == "fraction");
    assert(!document.contains("index"));
    const auto& columns = document.at("columns");
    assert(columns.at("camera").at("format") == "rgb24");
    assert(columns.at("camera_yuv420p").at("format") == "yuv420p");
    assert(columns.at("camera_nv12").at("format") == "nv12");
    assert(columns.at("temperature").at("type") == "float32");
    assert(columns.at("imu").at("type") == "tensor");
    assert(columns.at("imu").at("shape").get<std::vector<int>>() == std::vector<int>{3});
    assert(columns.at("imu").at("dtype") == "float32");
    assert(!columns.at("any_tensor").contains("shape"));
    assert(!columns.at("any_tensor").contains("dtype"));
    const auto parsed = DatasetSpec::parse(json);
    assert(parsed.version == spec.version);
    assert(DatasetVersion::parse("2.0.0") == DatasetVersion{});
    assert(DatasetVersion::parse("2.0.1") > DatasetVersion::parse("2.0.0"));
    assert(DatasetVersion::parse("2.1.0") > DatasetVersion::parse("2.0.99"));
    assert(DatasetVersion::parse("1.99.99") < DatasetVersion::parse("2.0.0"));
    const auto version = DatasetVersion::parse("2.10.3");
    assert(version.serialize() == "2.10.3");
    assert(std::string(version) == "2.10.3");
    const std::string repr = version;
    assert(repr == version.serialize());
    assert(parsed.raw_fields == json);
    auto revision = document;
    revision["version"] = "2.0.1";
    assert(DatasetSpec::parse(revision).serialize() == revision);
    revision["version"] = "2.1.0";
    revision["future_hint"] = "optional";
    const auto parsed_future = DatasetSpec::parse(revision);
    assert(parsed_future.version == DatasetVersion::parse("2.1.0"));
    assert(parsed_future.raw_fields == revision);
    assert(!parsed_future.serialize().contains("future_hint"));
    assert(parsed_future.serialize().at("version") == "2.1.0");
    assert(parsed.coords == CoordsSpec{ScalarSpec{DataType::Fraction}});
    assert(parsed.columns == spec.columns);
    // Coordinate declarations reuse scalar specifications, independently of which
    // logical coordinate domains the Dataset runtime currently implements.
    for (const auto& coords : {R"({"type":"fraction"})", R"({"type":"int64"})"}) {
        const auto schema = DatasetSpec::parse(
            Object::parse(std::string(R"({"version":"2.0.0","coords":)") + coords + R"(,"columns":{}})"));
        assert(DatasetSpec::parse(schema.serialize()).coords == schema.coords);
    }
    assert(
        DatasetSpec::parse(
            Object::parse(R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"shape_only":{"type":"tensor","shape":[3]},"dtype_only":{"type":"tensor","dtype":"float32"}}})"))
                    .columns.size() == 2);

    // Image schema fields are independently optional, with no inferred defaults.
    DatasetSpec partial{
            .columns =
                {
                    {"none", ImageSpec{}},
                    {"shape_only", ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}}},
                    {"format_only", ImageSpec{.format = ImageFormat::L}},
                },
    };
    const auto partial_json = partial.serialize();
    const auto partial_columns = partial_json.at("columns");
    assert(!partial_columns.at("none").contains("shape"));
    assert(!partial_columns.at("none").contains("format"));
    assert(partial_columns.at("shape_only").at("shape").get<std::vector<int>>() ==
           (std::vector<int>{32, 48, 3}));
    assert(!partial_columns.at("shape_only").contains("format"));
    assert(partial_columns.at("format_only").at("format") == "gray");
    assert(!partial_columns.at("format_only").contains("shape"));
    assert(DatasetSpec::parse(partial_json).columns == partial.columns);
    rejects([] {
        DatasetSpec{.columns = {{"invalid",
                                               ImageSpec{.shape = std::vector<std::size_t>{8}}}}}
            .serialize();
    });

    // V2 format strings follow FFmpeg naming; no legacy-name parse path.
    for (const auto name : {"Gray8", "RGB24", "I420", "NV12"}) {
        auto legacy = partial_json;
        legacy["columns"]["format_only"]["format"] = name;
        rejects([&] { (void)DatasetSpec::parse(legacy); });
    }
    // Parse a schema written independently of our serializer.
    const auto example = DatasetSpec::parse(Object::parse(R"({
        "version": "2.0.0",
        "coords": {"type": "fraction"},
        "columns": {
            "some_camera": {"type": "image", "shape": [480, 640, 3], "format": "rgb24"},
            "some_state": {"type": "object"}
        }
    })"));
    assert(example.columns.size() == 2);
    const auto& camera_type = example.columns.at("some_camera");
    const auto& state_type = example.columns.at("some_state");
    const DataSpec expected_camera =
        ImageSpec{.shape = std::vector<std::size_t>{480, 640, 3}, .format = ImageFormat::RGB24};
    assert(camera_type == expected_camera);
    assert(state_type == DataSpec{ScalarSpec{DataType::Object}});
    assert(DatasetSpec::parse(example.serialize()).columns == example.columns);

    // V1 is normalized through the same parser, retaining the original metadata.
    const auto legacy = Object::parse(R"({
        "version": "1.1.0",
        "features": {
            "camera": {"type": "video/mp4", "index": 3, "image.mode": "RGB", "calibration": {"fx": 500}},
            "state": {"type": "application/json", "index": 1},
            "array": {"type": "application/vnd.mpds.arraycodec", "index": 2},
            "numpy": {"type": "application/x-npy", "index": 4}
        },
        "episode_id": 42
    })");
    auto converted = DatasetSpec::parse(legacy);
    assert(converted.version == DatasetVersion::parse("1.1.0"));
    assert(converted.columns.size() == 4);
    assert(converted.columns.at("camera") == DataSpec{ImageSpec{.format = ImageFormat::RGB}});
    assert(converted.columns.at("array") == DataSpec{TensorSpec{}});
    assert(converted.columns.at("numpy") == DataSpec{TensorSpec{}});
    assert(converted.columns.at("state") == DataSpec{ScalarSpec{DataType::Object}});
    assert(converted.raw_fields == legacy);
    bool serialize_rejected = false;
    try {
        (void)converted.serialize();
    } catch (const UnsupportedError&) {
        serialize_rejected = true;
    }
    assert(serialize_rejected);
    converted.version = DatasetVersion{};
    const auto normalized = converted.serialize();
    assert(normalized.at("version") == "2.0.0");
    assert(!normalized.contains("episode_id"));
    assert(!normalized.contains("features"));
    assert(!normalized.contains("raw_fields"));
    assert(DatasetSpec::parse(normalized).columns == converted.columns);
    rejects([] {
        (void)DatasetSpec::parse(
            Object::parse(R"({"version":"1.1.0","features":{"missing_index":{"type":"application/json"}}})"));
    });
    rejects([] {
        (void)DatasetSpec::parse(Object::parse(
            R"({"version":"1.1.0","features":{"a":{"type":"application/json","index":0},"b":{"type":"application/json","index":0}}})"));
    });
    const auto unnamed_v1 = DatasetSpec::parse(Object::parse(
        R"({"version":"1.1.0","features":{"":{"type":"application/json","index":0}}})"));
    assert(unnamed_v1.columns.contains(""));
    const auto unsupported = Object::parse(
        R"({"version":"1.1.0","features":{"legacy":{"type":"application/octet-stream","index":0}}})");
    bool rejected = false;
    try {
        (void)DatasetSpec::parse(unsupported);
    } catch (const UnsupportedError&) {
        rejected = true;
    }
    assert(rejected);

    for (const auto* version :
         {"1.x.0", "2.0.0-extra", "1.0", "1.0.0.0", "1..0", "999999999999999999999.0.0"}) {
        auto invalid = document;
        invalid["version"] = version;
        rejects([&] { (void)DatasetVersion::parse(version); });
        rejects([&] { (void)DatasetSpec::parse(invalid); });
    }
    auto versionless = legacy;
    versionless.erase("version");
    rejects([&] { (void)DatasetSpec::parse(versionless); });
    versionless = document;
    versionless.erase("version");
    rejects([&] { (void)DatasetSpec::parse(versionless); });

    for (
        const auto invalid : {
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{}})",
            R"({"version":"2.0.0","coords":{"type":"not-a-data-type"},"columns":{}})",
            R"({"version":"1.0.0","coords":{"type":"fraction"},"columns":{}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"x":{"type":"oops"}}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[3,0,3]}}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[4,5,3],"format":"unknown"}}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"x":{"type":"tensor","shape":[3],"dtype":"object"}}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":{"x":{"type":"array","shape":[3],"dtype":"float32"}}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":[]})",
            R"({"version":"2.0.0","coords":{"type":{"name":"fraction"}},"columns":{}})",
            R"({"version":"2.0.0","coords":{"type":"fraction"},"columns":[{"name":"x","type":{"name":"object"}}]})",
        }) {
        rejects([&] { (void)DatasetSpec::parse(Object::parse(invalid)); });
    }
}
