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

int main() {
    using namespace mpds;

    DatasetSpec spec{
        .index = DataType::Fraction,
        .columns = {
            {"camera", ImageSpec{.shape = {224, 224, 3}, .pixel_format = PixelFormat::RGB}},
            {"imu", ArraySpec{.shape = {3}, .dtype = DataType::Float32}},
            {"temperature", DataType::Float32},
            {"frame_id", DataType::Int64},
            {"label", DataType::String},
            {"blob", DataType::Bytes},
        },
    };
    const auto json = spec.serialize();
    assert(json.find("\"version\":\"2.0.0\"") != std::string::npos);
    assert(json.find("\"type\":{\"name\":\"float32\"}") != std::string::npos);
    const auto parsed = DatasetSpec::parse(json);
    assert(parsed.index == DataType::Fraction);
    assert(parsed.columns.size() == spec.columns.size());
    for (std::size_t i = 0; i < spec.columns.size(); ++i) {
        assert(parsed.columns[i].first == spec.columns[i].first);
        assert(parsed.columns[i].second == spec.columns[i].second);
    }
    assert(parsed.serialize() == json);

    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"datetime"}},"columns":[]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"int64"}},"columns":[]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"1.0.0","index":{"type":{"name":"fraction"}},"columns":[]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":[{"name":"x","type":{"name":"oops"}}]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":[{"name":"x","type":{"name":"int64"}},{"name":"x","type":{"name":"int64"}}]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":[{"name":"x","type":{"name":"image","shape":[3,0,3],"pixel_format":"RGB"}}]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":[{"name":"x","type":{"name":"image","shape":[4,5,3],"pixel_format":"unknown"}}]})"); });
    rejects([&] { DatasetSpec::parse(R"({"version":"2.0.0","index":{"type":{"name":"fraction"}},"columns":[{"name":"x","type":{"name":"float32","extra":1}}]})"); });
    rejects([&] {
        auto bad = spec;
        bad.columns.emplace_back("camera", DataType::Bool);
        bad.serialize();
    });
}
