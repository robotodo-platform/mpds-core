#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"
#include "typed_codec_fakes.hpp"
#include <cassert>

using namespace mpds;

template <class F> void rejects(F fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

int main() {
    const auto schema = Metadata::parse(R"({"features":{
        "video":{"type":"video/mjpeg","index":0,"time_base":"1/1000"},
        "label":{"type":"application/json","index":1,"time_base":"1/1000"}}})");
    auto counts = std::make_shared<test::CodecCounts>();
    auto factory = [counts](const FeatureInfo&, av::VideoEncoderInit init) {
        auto encoder = std::make_unique<test::TestVideoEncoder>(std::move(init), counts);
        encoder->configure({"mjpeg", 1, 1});
        return encoder;
    };
    auto file = std::make_shared<utils::MemoryFile>();
    auto writer = Dataset::create(file, schema, test_schedule(), factory);
    rejects(
        [&] { writer->write(Timestamp(1, 1), {{"video", Bytes{7}}, {"label", Bytes{8}}}).get(); });
    assert(counts->inputs == 0);
    writer->write(Timestamp(1, 1), {{"label", Bytes{8}}}).get();
    writer->write(Timestamp(2, 1), {{"video", test::gray(17)}}).get();
    writer->close().get();
    av::MP4Container stored(file);
    assert(stored.tracks().at(0).id == 1 && stored.tracks().at(1).id == 2);
    assert(stored.count(0) == 1 && stored.count(1) == 1);
    assert(stored.read_sample(0, 0).payload == Bytes{17});
    // Missing negotiated configuration must fail closed at finalization.
    counts = std::make_shared<test::CodecCounts>();
    counts->omit_metadata = true;
    auto bad = Dataset::create(std::make_shared<utils::MemoryFile>(), schema, test_schedule(),
                               [counts](const FeatureInfo&, av::VideoEncoderInit init) {
                                   auto encoder = std::make_unique<test::TestVideoEncoder>(
                                       std::move(init), counts);
                                   encoder->configure({"mjpeg", 1, 1});
                                   return encoder;
                               });
    bad->write(Timestamp{}, {{"video", test::gray(5)}}).get();
    rejects([&] { bad->close().get(); });
    rejects([&] { bad->write(Timestamp(1, 1), {{"label", Bytes{1}}}).get(); });
    // Accepted asynchronous encoder failures also prevent finalization/retry.
    counts = std::make_shared<test::CodecCounts>();
    counts->fail_at = 1;
    auto failed = Dataset::create(std::make_shared<utils::MemoryFile>(), schema, test_schedule(),
                                  [counts](const FeatureInfo&, av::VideoEncoderInit init) {
                                      auto encoder = std::make_unique<test::TestVideoEncoder>(
                                          std::move(init), counts);
                                      encoder->configure({"mjpeg", 1, 1});
                                      return encoder;
                                  });
    failed->write(Timestamp{}, {{"video", test::gray(5)}}).get();
    test_executor().sync();
    rejects([&] { failed->close().get(); });
}
