#include "../support/dataset_test_support.hpp"
#include "mpds/errors.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {

void check_image(const Value& value, int expected) {
    assert(std::abs(int(pixel(value)) - expected) <= 6);
}

void check_dataset(Dataset& dataset) {
    const auto& columns = dataset.spec().columns;
    assert(columns.size() == 2);
    assert(columns.at("annotations") == DType{DataType::Object});
    const auto& image = std::get<ImageSpec>(columns.at("camera"));
    assert(image.pixel_format == PixelFormat::GRAY8);

    auto first = dataset.read(Timestamp(0, 1)).get();
    assert(first.size() == 2);
    assert(std::get<Object>(first.at("annotations")) == Object::parse(R"({"label":"first"})"));
    check_image(first.at("camera"), 70);

    auto second = dataset.read(Timestamp(1, 25)).get();
    assert(second.size() == 2);
    assert(std::get<Object>(second.at("annotations")) == Object::parse(R"({"label":"second"})"));
    check_image(second.at("camera"), 130);
    assert(dataset.read(Timestamp(1, 50)).get().empty());

    auto previous = dataset.read(Timestamp(1, 50), {}, ReadMode::Previous).get();
    assert(previous.size() == 2);
    check_image(previous.at("camera"), 70);

    const std::array<std::string, 1> only_annotations{"annotations"};
    const auto selected = dataset.read(Timestamp(0, 1),
                                       std::span<const std::string>(only_annotations)).get();
    assert(selected.size() == 1 && selected.contains("annotations"));

    const std::array<Timestamp, 3> times{Timestamp(1, 25), Timestamp(0, 1), Timestamp(1, 25)};
    const auto batch = dataset.read_batch(times).get();
    assert(batch.size() == 3);
    check_image(batch[0].at("camera"), 130);
    check_image(batch[1].at("camera"), 70);
    check_image(batch[2].at("camera"), 130);

    auto range = dataset.read_range();
    std::vector<DatasetSample> samples;
    while (auto sample = range.next().get())
        samples.push_back(std::move(*sample));
    assert(samples.size() == 4);
    assert(samples[0].timestamp == Timestamp(0, 1));
    assert(samples[1].timestamp == Timestamp(0, 1));
    assert(samples[2].timestamp == Timestamp(1, 25));
    assert(samples[3].timestamp == Timestamp(1, 25));
    assert(samples[0].column == "annotations");
    assert(samples[1].column == "camera");
    assert(samples[2].column == "annotations");
    assert(samples[3].column == "camera");
    check_image(samples[1].value, 70);
    check_image(samples[3].value, 130);
}

template <class Fn> void rejects(Fn fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

} // namespace

void test_main(int, char**) {
    // The v1.1 fixture uses the same logical columns, values and sample
    // timestamps as the v2 mixed image/object roundtrip test in mpds-python.
    const auto path = std::string(MPDS_FIXTURE_DIR) + "/legacy.mpds.mp4";
    auto legacy = Dataset::open(path).get();
    check_dataset(*legacy);
    legacy->close().get();

    // v2 goes through the same Dataset API, with no version checks in reads.
    auto v2_file = std::make_shared<utils::MemoryFile>();
    auto spec = DatasetSpec{.columns = {
        {"annotations", DataType::Object},
        {"camera", ImageSpec{.shape = std::vector<std::size_t>{64, 64},
                              .pixel_format = PixelFormat::GRAY8}},
    }};
    {
        auto writer = create_dataset(v2_file, {.spec = spec});
        writer->write(Timestamp(0, 1), {
            {"annotations", Object::parse(R"({"label":"first"})")},
            {"camera", video_frame(70)},
        }).get();
        writer->write(Timestamp(1, 25), {
            {"annotations", Object::parse(R"({"label":"second"})")},
            {"camera", video_frame(130)},
        }).get();
        writer->close().get();
    }
    auto current = open_dataset(v2_file);
    check_dataset(*current);
    current->close().get();

    std::ifstream fixture(path, std::ios::binary);
    assert(fixture.good());
    Bytes bytes(std::istreambuf_iterator<char>{fixture}, {});
    auto invalid = [&bytes](std::string_view from, std::string_view to) {
        assert(from.size() == to.size());
        auto modified = bytes;
        const auto found = std::search(modified.begin(), modified.end(), from.begin(), from.end());
        assert(found != modified.end());
        std::copy(to.begin(), to.end(), found);
        auto file = std::make_shared<utils::MemoryFile>();
        file->write_at(0, modified);
        return file;
    };
    rejects([&] {
        auto file = invalid("\"index\":1", "\"index\":9");
        (void)open_dataset(file);
    });
    rejects([&] {
        auto file = invalid("\"version\":\"1.1.0\"", "\"version\":\"9.1.0\"");
        (void)open_dataset(file);
    });
}
