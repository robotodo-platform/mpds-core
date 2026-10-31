#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"
#include "typed_codec_fakes.hpp"
#include <cassert>
#include <random>

using namespace mpds;
using utils::Fraction;

int main() {
    auto file = std::make_shared<utils::MemoryFile>();
    std::map<Fraction, unsigned> a, b;
    {
        av::MP4Container writer(file, av::MP4Container::Mode::Write);
        const av::CodecParameters parameters{
            av::CodecId::MJPEG, {}, av::BitstreamFormat::JPEG, 1, 1};
        const auto a_track = writer.add_video_track(1000);
        const auto b_track = writer.add_video_track(30000);
        const auto config = av::decoder_config(parameters);
        writer.configure_video_track(a_track, config);
        writer.configure_video_track(b_track, config);
        writer.set_metadata("mpds_metadata", R"({"features":{
            "a":{"type":"video/mjpeg","index":0,"time_base":"1/1000"},
            "b":{"type":"video/mjpeg","index":1,"time_base":"1/30000"}}})");
        constexpr int offsets[]{0, 30, 10, 20};
        for (int i = 0; i < 16; ++i) {
            const auto ta = 1000 + i / 4 * 50 + offsets[i % 4];
            const auto tb = 30300 + i / 4 * 1350 + offsets[i % 4] * 30;
            a.emplace(Fraction(ta, 1000), i + 1);
            b.emplace(Fraction(tb, 30000), i + 101);
            writer.write_sample(0, {ta,
                                    {static_cast<std::uint8_t>(i + 1)},
                                    i % 4 == 0,
                                    1000 + i / 4 * 50 + i % 4 * 10});
            writer.write_sample(1, {tb,
                                    {static_cast<std::uint8_t>(i + 101)},
                                    i % 4 == 0,
                                    30300 + i / 4 * 1350 + i % 4 * 300});
        }
        writer.finalize();
    }
    auto counts = std::make_shared<test::CodecCounts>();
    auto reader = Dataset::open(
        file, test_schedule(), [counts](const FeatureInfo&, av::VideoDecoderInit init) {
            return std::make_unique<test::TestVideoDecoder>(std::move(init), counts);
        });
    std::vector<Fraction> queries;
    for (const auto& [timestamp, value] : a)
        queries.push_back(timestamp);
    for (const auto& [timestamp, value] : b)
        queries.push_back(timestamp);
    std::mt19937 rng(784);
    std::shuffle(queries.begin(), queries.end(), rng);
    for (int repeat = 0; repeat < 3; ++repeat)
        for (auto timestamp : queries) {
            for (auto mode : {ReadMode::Exact, ReadMode::Previous}) {
                auto row = reader->read(timestamp, mode).get();
                auto check = [&](const char* name, const auto& expected) {
                    auto found = expected.find(timestamp);
                    if (mode == ReadMode::Previous) {
                        auto after = expected.upper_bound(timestamp);
                        found = after == expected.begin() ? expected.end() : std::prev(after);
                    }
                    assert(row.contains(name) == (found != expected.end()));
                    if (found != expected.end())
                        assert(test::pixel(std::get<Image>(row.at(name))) == found->second);
                };
                check("a", a);
                check("b", b);
            }
        }
    assert(counts->inputs > 0 && counts->resets > 2);
    reader->close().get();
    // A reusable flush with no requested output must report a missing frame,
    // rather than leave Dataset waiting forever for an output notification.
    counts->suppress_output = true;
    auto missing = Dataset::open(
        file, test_schedule(), [counts](const FeatureInfo&, av::VideoDecoderInit init) {
            return std::make_unique<test::TestVideoDecoder>(std::move(init), counts);
        });
    bool rejected = false;
    try {
        missing->read(Fraction(1, 1)).get();
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected);
}
