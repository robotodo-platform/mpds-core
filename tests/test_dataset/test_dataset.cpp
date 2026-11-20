// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {
template <class F> void rejects(F fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

void check_pixel(const Value& image, std::uint8_t expected) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= 3);
}
} // namespace

void test_main(int, char**) {
    auto file = std::make_shared<utils::MemoryFile>();
    const auto spec = video_schema({"a", "b"});
    auto options = video_create_options();
    options.column_options["a"].time_base = Timestamp(1, 25);
    options.column_options["b"].time_base = Timestamp(1, 25);
    options.spec = spec;
    auto writer = create_dataset(file, std::move(options));

    rejects([&] { writer->write(Timestamp(0, 25), {{"missing", video_frame(9)}}).get(); });
    writer->write(Timestamp(0, 25), {{"a", video_frame(16)}}).get();
    writer->write(Timestamp(1, 25), {{"a", video_frame(48)}, {"b", video_frame(80)}}).get();
    writer->write(Timestamp(2, 25), {{"b", video_frame(112)}}).get();
    writer->write(Timestamp(3, 25), {{"a", video_frame(144)}}).get();
    rejects([&] { writer->write(Timestamp(2, 25), {{"a", video_frame(4)}}).get(); });
    writer->close().get();
    writer->close().get();

    auto reader = open_dataset(file);
    assert(reader->spec().v2().columns.size() == 2);
    assert(reader->count().at("a") == 3 && reader->count().at("b") == 2);
    assert(reader->count(Timestamp(1, 25), Timestamp(2, 25), false, true).at("a") == 0);
    assert(reader->count(Timestamp(1, 25), Timestamp(2, 25), false, true).at("b") == 1);
    assert(reader->count(Timestamp(1, 25), Timestamp(2, 25), true, false).at("a") == 1);
    const auto extents = reader->get_coord_range();
    assert(extents.at("a").first == Timestamp(0, 25) && extents.at("a").second == Timestamp(3, 25));
    assert(extents.at("b").first == Timestamp(1, 25) && extents.at("b").second == Timestamp(2, 25));
    assert(reader->get_coord_range(Timestamp(1, 25), Timestamp(1, 25), false, false).empty());
    auto at_zero = reader->read(Timestamp(0, 25)).get();
    assert(at_zero.size() == 1 && at_zero.contains("a"));
    check_pixel(at_zero.at("a"), 16);
    auto at_one = reader->read(Timestamp(1, 25)).get();
    assert(at_one.size() == 2);
    check_pixel(at_one.at("a"), 48);
    check_pixel(at_one.at("b"), 80);
    auto at_two = reader->read(Timestamp(2, 25)).get();
    assert(at_two.size() == 1 && at_two.contains("b"));
    check_pixel(at_two.at("b"), 112);
    auto previous = reader->read(Timestamp(5, 50), std::nullopt, ReadMode::Previous).get();
    check_pixel(previous.at("a"), 48);
    check_pixel(previous.at("b"), 112);

    const std::vector<std::string> only_a{"a"};
    auto selected = reader->read(Timestamp(5, 50), only_a, ReadMode::Previous).get();
    assert(selected.size() == 1 && selected.contains("a"));
    // Deferred reads retain their input selection after the caller releases it.
    auto deferred = [&] {
        std::vector<std::string> columns{"a"};
        return reader->read(Timestamp(1, 25), columns);
    }();
    auto retained_selection = deferred.get();
    assert(retained_selection.size() == 1 && retained_selection.contains("a"));
    check_pixel(retained_selection.at("a"), 48);

    const std::vector<Timestamp> times{Timestamp(3, 25), Timestamp(1, 25), Timestamp(3, 25),
                                       Timestamp(0, 25)};
    auto batch = reader->read_batch(times).get();
    assert(batch[0].size() == batch[2].size() && batch[3].size() == 1);
    for (const auto& [name, value] : batch[0])
        assert(image_bytes(value) == image_bytes(batch[2].at(name)));
    auto selected_batch = reader->read_batch(times, only_a).get();
    assert(selected_batch[0].size() == 1 && selected_batch[0].contains("a"));

    auto range = reader->read_range();
    std::vector<DatasetSample> seen;
    while (auto sample = range.next().get())
        seen.push_back(std::move(*sample));
    assert(seen.size() == 5);
    assert(seen[0].timestamp == Timestamp(0, 25) && seen[0].key == "a");
    assert(seen[1].timestamp == Timestamp(1, 25) && seen[1].key == "a");
    assert(seen[2].timestamp == Timestamp(1, 25) && seen[2].key == "b");
    assert(seen[3].timestamp == Timestamp(2, 25) && seen[3].key == "b");
    assert(seen[4].timestamp == Timestamp(3, 25) && seen[4].key == "a");
    check_pixel(seen[0].value, 16);
    check_pixel(seen[1].value, 48);
    check_pixel(seen[2].value, 80);
    check_pixel(seen[3].value, 112);
    check_pixel(seen[4].value, 144);

    std::vector<std::string> none;
    assert(reader->read(Timestamp(1, 25), none).get().empty());
    auto bounded = reader->read_range(Timestamp(1, 25), Timestamp(3, 25));
    auto first_bounded = bounded.next().get();
    auto second_bounded = bounded.next().get();
    auto third_bounded = bounded.next().get();
    assert(first_bounded && first_bounded->timestamp == Timestamp(1, 25) &&
           first_bounded->key == "a");
    assert(second_bounded && second_bounded->timestamp == Timestamp(1, 25) &&
           second_bounded->key == "b");
    assert(third_bounded && third_bounded->timestamp == Timestamp(2, 25) &&
           third_bounded->key == "b");
    assert(!bounded.next().get());
    auto closed = reader->read_range(Timestamp(1, 25), Timestamp(3, 25), std::nullopt, false, true);
    assert(closed.next().get()->timestamp == Timestamp(2, 25));
    assert(closed.next().get()->timestamp == Timestamp(3, 25));
    assert(!closed.next().get());
    auto selected_range = reader->read_range({}, {}, only_a);
    auto selected_sample = selected_range.next().get();
    assert(selected_sample && selected_sample->key == "a" &&
           selected_sample->timestamp == Timestamp(0, 25));
    auto empty_columns = reader->read_range({}, {}, none);
    assert(!empty_columns.next().get());

    reader->close().get();
    rejects([&] { reader->read(Timestamp(1, 25)).get(); });

    // An empty schema is a valid dataset, not a missing dataset.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        const auto schema = video_schema({});
        auto writer = create_dataset(storage, {.spec = schema});
        writer->close().get();
        auto reader = open_dataset(storage);
        assert(reader->spec().serialize() == schema.serialize());
        assert(reader->count().empty());
        assert(reader->get_coord_range().empty());
        assert(reader->read(Timestamp(0, 25)).get().empty());
        assert(!reader->read_range().next().get());
        reader->close().get();
    }

    // Declared columns survive a round-trip even when no samples were written.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        auto schema = video_schema({"idle"});
        schema.v2().columns.emplace("tensor", TensorSpec{});
        auto options = video_create_options();
        options.spec = schema;
        options.default_device = Device{DeviceType::CPU};
        options.column_options["tensor"].device = Device{DeviceType::Auto};
        auto writer = create_dataset(storage, std::move(options));
        writer->close().get();
        OpenOptions open;
        open.default_device = Device{DeviceType::CPU};
        auto reader = open_dataset(storage, std::move(open));
        assert(reader->spec().serialize() == schema.serialize());
        assert(reader->count() == (std::map<std::string, std::size_t>{{"idle", 0}, {"tensor", 0}}));
        assert(reader->get_coord_range().empty());
        assert(reader->read(Timestamp(0, 25)).get().empty());
        assert(reader->read(Timestamp(0, 25), std::nullopt, ReadMode::Previous).get().empty());
        assert(!reader->read_range().next().get());
        reader->close().get();
    }

    // An unused column must not affect a populated column's samples or index.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        const auto schema = video_schema({"active", "idle"});
        auto writer = create_dataset(storage, {.spec = schema});
        writer->write(Timestamp(0, 25), {{"active", video_frame(64)}}).get();
        writer->close().get();
        auto reader = open_dataset(storage);
        assert(reader->spec().serialize() == schema.serialize());
        assert(reader->count() == (std::map<std::string, std::size_t>{{"active", 1}, {"idle", 0}}));
        assert(reader->get_coord_range().size() == 1);
        assert(reader->get_coord_range().at("active") ==
               (std::pair{Timestamp(0, 25), Timestamp(0, 25)}));
        const auto row = reader->read(Timestamp(0, 25)).get();
        assert(row.size() == 1 && row.contains("active"));
        check_pixel(row.at("active"), 64);
        assert(reader->read(Timestamp(0, 25), std::vector<std::string>{"idle"}).get().empty());
        auto samples = reader->read_range();
        const auto sample = samples.next().get();
        assert(sample && sample->key == "active" && sample->timestamp == Timestamp(0, 25));
        assert(!samples.next().get());
        reader->close().get();
    }

    // Format facades constrain the encoded format without exposing backend
    // implementation names. Dataset device defaults apply to both directions.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        auto options = video_create_options();
        options.spec = video_schema({"camera"});
        options.column_options["camera"].encoder = "h264";
        options.default_device = Device{DeviceType::CPU};
        auto writer = create_dataset(storage, std::move(options));
        writer->write(Timestamp(0, 25), {{"camera", video_frame(72)}}).get();
        writer->close().get();

        OpenOptions open;
        open.default_device = Device{DeviceType::CPU};
        open.column_options["camera"].decoder = "h264";
        auto reader = open_dataset(storage, std::move(open));
        check_pixel(reader->read(Timestamp(0, 25)).get().at("camera"), 72);
        reader->close().get();

        OpenOptions incompatible;
        incompatible.column_options["camera"].decoder = "h265";
        auto other = open_dataset(storage, std::move(incompatible));
        rejects([&] { (void)other->read(Timestamp(0, 25)).get(); });
        other->close().get();
    }

    // Per-column devices override the dataset-wide default, including for
    // explicitly selected implementations. Incompatible requirements fail.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        auto options = video_create_options();
        options.spec = video_schema({"camera"});
        options.default_device = Device{DeviceType::CUDA};
        options.column_options["camera"].encoder = "gstreamer:x264enc";
        options.column_options["camera"].device = Device{DeviceType::CPU};
        auto writer = create_dataset(storage, std::move(options));
        writer->write(Timestamp(0, 25), {{"camera", video_frame(84)}}).get();
        writer->close().get();

        OpenOptions open;
        open.default_device = Device{DeviceType::CUDA};
        open.column_options["camera"].device = Device{DeviceType::CPU};
        auto reader = open_dataset(storage, std::move(open));
        check_pixel(reader->read(Timestamp(0, 25)).get().at("camera"), 84);
        reader->close().get();

        // Explicit Auto also overrides an inherited CUDA requirement.
        auto automatic = video_create_options();
        automatic.spec = video_schema({"camera"});
        automatic.default_device = Device{DeviceType::CUDA};
        automatic.column_options["camera"].encoder = "gstreamer:x264enc";
        automatic.column_options["camera"].device = Device{DeviceType::Auto};
        auto selected = create_dataset(std::make_shared<utils::MemoryFile>(),
                                       std::move(automatic));
        selected->write(Timestamp(0, 25), {{"camera", video_frame(96)}}).get();
        selected->close().get();

        auto invalid = video_create_options();
        invalid.spec = video_schema({"camera"});
        invalid.default_device = Device{DeviceType::CUDA};
        invalid.column_options["camera"].encoder = "gstreamer:x264enc";
        auto rejected = create_dataset(std::make_shared<utils::MemoryFile>(), std::move(invalid));
        rejects([&] { rejected->write(Timestamp(0, 25), {{"camera", video_frame(8)}}).get(); });
    }

    // All AV format selectors can describe never-written columns.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        auto options = video_create_options();
        options.spec = video_schema({"h265", "av1", "jpeg"});
        for (const auto& name : {"h265", "av1", "jpeg"})
            options.column_options[name].encoder = name;
        auto writer = create_dataset(storage, std::move(options));
        writer->close().get();
        auto reader = open_dataset(storage);
        assert(reader->count() ==
               (std::map<std::string, std::size_t>{{"h265", 0}, {"av1", 0}, {"jpeg", 0}}));
        reader->close().get();
    }
    // JPEG uses the same Dataset protocol as the other AV format selectors.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        auto options = video_create_options();
        options.spec = video_schema({"image"});
        options.column_options["image"].encoder = "jpeg";
        auto writer = create_dataset(storage, std::move(options));
        writer->write(Timestamp(0, 25), {{"image", video_frame(80)}}).get();
        writer->close().get();
        OpenOptions open;
        open.column_options["image"].decoder = "jpeg";
        auto reader = open_dataset(storage, std::move(open));
        check_pixel(reader->read(Timestamp(0, 25)).get().at("image"), 80);
        reader->close().get();
    }
}
