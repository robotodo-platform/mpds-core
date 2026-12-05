// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset/spec.hpp"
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
            .index = IndexSpec{IndexType::Fraction},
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
    const auto document = nlohmann::ordered_json::parse(json);
    assert(!document.contains("version"));
    assert(document.at("index").at("type") == "fraction");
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
    assert(parsed.index.type == IndexType::Fraction);
    assert(parsed.columns == spec.columns);
    assert(DatasetVersion::parse("2.0.0").to_string() == "2.0.0");
    // All standard index declarations are valid schema, regardless of which
    // logical index domains the Dataset runtime currently implements.
    for (const auto& index : {R"({"type":"fraction"})", R"({"type":"int"})",
                              R"({"type":"datetime","precision":"ms"})",
                              R"({"type":"timedelta","precision":"ns"})"}) {
        const auto schema = DatasetSpec::parse(
            std::string(R"({"version":"2.0.0","index":)") + index + R"(,"columns":{}})");
        assert(DatasetSpec::parse(schema.serialize()).index == schema.index);
    }
    assert(
        DatasetSpec::parse(
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"shape_only":{"type":"tensor","shape":[3]},"dtype_only":{"type":"tensor","dtype":"float32"}}})")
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
    const auto partial_columns = nlohmann::ordered_json::parse(partial_json).at("columns");
    assert(!partial_columns.at("none").contains("shape"));
    assert(!partial_columns.at("none").contains("format"));
    assert(partial_columns.at("shape_only").at("shape").get<std::vector<int>>() ==
           (std::vector<int>{32, 48, 3}));
    assert(!partial_columns.at("shape_only").contains("format"));
    assert(partial_columns.at("format_only").at("format") == "gray");
    assert(!partial_columns.at("format_only").contains("shape"));
    assert(DatasetSpec::parse(partial_json).columns == partial.columns);
    assert(ImageFormat::RGB == ImageFormat::RGB24);
    assert(ImageFormat::L == ImageFormat::GRAY8);
    ImageSpec{}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}}.validate();
    ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .format = ImageFormat::YUV420P}.validate();
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32}}.validate(); });
    rejects([] { ImageSpec{.shape = std::vector<std::size_t>{32, 48, 4}}.validate(); });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{31, 48}, .format = ImageFormat::NV12}
            .validate();
    });
    rejects([] {
        ImageSpec{.shape = std::vector<std::size_t>{32, 48}, .format = ImageFormat::RGB24}
            .validate();
    });
    rejects([] { ImageSpec{.format = static_cast<ImageFormat>(255)}.validate(); });
    rejects([] {
        DatasetSpec{.columns = {{"invalid",
                                               ImageSpec{.shape = std::vector<std::size_t>{8}}}}}
            .serialize();
    });

    TensorImage rgb(48, 32, ImageFormat::RGB24, Buffer::from_vector(Bytes(48 * 32 * 3)));
    ImageSpec{.shape = std::vector<std::size_t>{32, 48, 3}, .format = ImageFormat::RGB24}.validate(
        rgb);
    rejects([&] { ImageSpec{.shape = std::vector<std::size_t>{31, 48, 3}}.validate(rgb); });
    rejects([&] { ImageSpec{.format = ImageFormat::GRAY8}.validate(rgb); });

    auto native_tensor = Tensor::from_buffer(Buffer::from_vector(Bytes(8)), {kDLInt, 32, 1}, {2});
    TensorSpec{.shape = std::vector<std::size_t>{2}, .dtype = DataType::Int32}.validate(
        *native_tensor);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{3}}.validate(*native_tensor); });
    auto scalar = Tensor::from_buffer(Buffer::from_vector(Bytes{42}), {kDLUInt, 8, 1}, {});
    TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*scalar);
    rejects([&] { TensorSpec{.shape = std::vector<std::size_t>{}}.validate(*native_tensor); });
    assert(TensorSpec{.shape = std::vector<std::size_t>{}}.serialize().at("shape").empty());
    assert(!TensorSpec{}.serialize().contains("shape"));
    rejects([] { (void)TensorSpec::parse(nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[-1]})")); });
    rejects([] { (void)TensorSpec::parse(nlohmann::ordered_json::parse(R"({"type":"tensor","shape":[1.5]})")); });
    auto empty_tensor = Tensor::from_buffer(Buffer::from_vector({}), {kDLUInt, 8, 1}, {0, 2});
    TensorSpec{.shape = std::vector<std::size_t>{0, 2}}.validate(*empty_tensor);
    rejects([&] { TensorSpec{.dtype = DataType::Float32}.validate(*native_tensor); });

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
            "some_camera": {"type": "image", "shape": [480, 640, 3], "format": "rgb24"},
            "some_state": {"type": "object"}
        }
    })");
    assert(example.columns.size() == 2);
    const auto& camera_type = example.columns.at("some_camera");
    const auto& state_type = example.columns.at("some_state");
    const DataSpec expected_camera =
        ImageSpec{.shape = std::vector<std::size_t>{480, 640, 3}, .format = ImageFormat::RGB24};
    assert(camera_type == expected_camera);
    assert(state_type == DataSpec{ScalarSpec{DataType::Object}});
    assert(DatasetSpec::parse(example.serialize()).columns == example.columns);

    // V1 is parsed as V1, then explicitly normalized; its track binding is separate.
    const DatasetSpecV1 legacy{.fields = Object::parse(R"({
        "version": "1.1.0",
        "features": {
            "camera": {"type": "video/mp4", "index": 3, "image.mode": "RGB"},
            "state": {"type": "application/json", "index": 1},
            "array": {"type": "application/vnd.mpds.arraycodec", "index": 2},
            "numpy": {"type": "application/x-npy", "index": 4}
        }
    })")};
    const auto converted = legacy.to_v2();
    assert(converted.columns.size() == 4);
    assert(converted.columns.at("camera") == DataSpec{ImageSpec{.format = ImageFormat::RGB}});
    assert(converted.columns.at("array") == DataSpec{TensorSpec{}});
    assert(converted.columns.at("numpy") == DataSpec{TensorSpec{}});
    assert(converted.columns.at("state") == DataSpec{ScalarSpec{DataType::Object}});
    const auto bindings = legacy.resolve_legacy_column_options();
    assert(bindings.at("camera").track_index == 3);
    assert(!bindings.at("camera").codec_uri);
    assert(bindings.at("state").codec_uri == "urn:ietf:rfc:8259");
    assert(bindings.at("array").codec_uri == "urn:mpds:arraycodec");
    assert(bindings.at("numpy").track_index == 4);
    assert(bindings.at("numpy").codec_uri == "urn:mpds:npy:v1");

    const DatasetSpecV1 unnamed_v1{.fields = Object::parse(
        R"({"version":"1.1.0","features":{"":{"type":"application/json","index":0}}})")};
    assert(unnamed_v1.to_v2().columns.contains(""));
    assert(unnamed_v1.resolve_legacy_column_options().contains(""));

    rejects([] { (void)DatasetVersion::parse("1.x.0"); });
    rejects([] { (void)DatasetVersion::parse("2.0.0-extra"); });
    rejects([] { (void)DatasetVersion::parse("1.0"); });
    rejects([] { (void)DatasetVersion::parse("1.0.0.0"); });
    rejects([] { (void)DatasetVersion::parse("1..0"); });
    rejects([] { (void)DatasetVersion::parse("999999999999999999999.0.0"); });

    for (
        const auto invalid : {
            R"({"version":"2.0.0","index":{"type":"not-a-data-type"},"columns":{}})",
            R"({"version":"1.0.0","index":{"type":"fraction"},"columns":{}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"oops"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[3,0,3]}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"image","shape":[4,5,3],"format":"unknown"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"tensor","shape":[3],"dtype":"object"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":{"x":{"type":"array","shape":[3],"dtype":"float32"}}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":[]})",
            R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":{}})",
            R"({"version":"2.0.0","index":{"type":"fraction"},"columns":[{"name":"x","type":{"name":"object"}}]})",
        }) {
        rejects([&] { (void)DatasetSpec::parse(invalid); });
    }
}
