// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::test;

void test_main(int, char**) {
    // Multimodal sparse round-trip: image + tensor + object columns together.
    auto file = std::make_shared<utils::MemoryFile>();
    DatasetSpec spec;
    spec.v2().columns.emplace("sample_image", video_image_spec());
    spec.v2().columns.emplace("sample_tensor", TensorSpec{.shape = std::vector<std::size_t>{3},
                                                          .dtype = DataType::UInt8});
    spec.v2().columns.emplace("sample_object", ScalarSpec{DataType::Object});

    CreateOptions options;
    options.spec = spec;
    options.column_options["sample_image"].time_base = Timestamp(1, 25);
    options.column_options["sample_tensor"].time_base = Timestamp(1, 25);
    options.column_options["sample_object"].time_base = Timestamp(1, 25);

    auto make_tensor = [](std::uint8_t a, std::uint8_t b, std::uint8_t c) {
        return Tensor::from_buffer(Buffer::from_vector({a, b, c}), {kDLUInt, 8, 1}, {3});
    };
    auto check_tensor = [](const Value& value, Bytes expected) {
        const auto& view = std::get<std::shared_ptr<const Tensor>>(value)->view();
        assert(view.ndim == 1 && view.shape[0] == 3);
        const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        assert(Bytes(data, data + 3) == expected);
    };

    const Object obj_zero = Object::parse(R"({"phase":"start"})");
    const Object obj_two = Object::parse(R"({"phase":"mid","ok":true})");

    auto writer = create_dataset(file, std::move(options));
    rejects([&] { writer->write(Timestamp(0, 25), {{"missing", video_frame(9)}}).get(); });
    writer->write(Timestamp(0, 25), {{"sample_image", video_frame(20)}, {"sample_object", obj_zero}})
        .get();
    writer
        ->write(Timestamp(1, 25),
                {{"sample_image", video_frame(60)}, {"sample_tensor", make_tensor(1, 2, 3)}})
        .get();
    writer
        ->write(Timestamp(2, 25),
                {{"sample_tensor", make_tensor(4, 5, 6)}, {"sample_object", obj_two}})
        .get();
    writer->write(Timestamp(3, 25), {{"sample_image", video_frame(140)}}).get();
    rejects([&] { writer->write(Timestamp(2, 25), {{"sample_image", video_frame(4)}}).get(); });
    writer->close().get();
    writer->close().get();

    auto reader = open_dataset(file);
    assert(reader->spec().v2().columns.size() == 3);

    // count() and get_coord_range() with full, bounded, subset, and empty column selections.
    assert(reader->count() == (std::map<std::string, std::size_t>{
                                  {"sample_image", 3}, {"sample_object", 2}, {"sample_tensor", 2}}));
    assert(reader->count(Timestamp(1, 25), Timestamp(2, 25), false, true) ==
           (std::map<std::string, std::size_t>{
               {"sample_image", 0}, {"sample_object", 1}, {"sample_tensor", 1}}));
    assert(reader->count(Timestamp(1, 25), Timestamp(2, 25), true, false) ==
           (std::map<std::string, std::size_t>{
               {"sample_image", 1}, {"sample_object", 0}, {"sample_tensor", 1}}));
    const std::vector<std::string> only_image{"sample_image"};
    const std::vector<std::string> none{};
    assert(reader->count({}, {}, true, true, only_image) ==
           (std::map<std::string, std::size_t>{{"sample_image", 3}}));
    assert(reader->count({}, {}, true, true, none).empty());

    const auto extents = reader->get_coord_range();
    assert(extents.at("sample_image") == (std::pair{Timestamp(0, 25), Timestamp(3, 25)}));
    assert(extents.at("sample_tensor") == (std::pair{Timestamp(1, 25), Timestamp(2, 25)}));
    assert(extents.at("sample_object") == (std::pair{Timestamp(0, 25), Timestamp(2, 25)}));
    assert(reader->get_coord_range({}, {}, true, true, only_image) ==
           (std::map<std::string, std::pair<Timestamp, Timestamp>>{
               {"sample_image", {Timestamp(0, 25), Timestamp(3, 25)}}}));
    assert(reader->get_coord_range({}, {}, true, true, none).empty());
    assert(reader->get_coord_range(Timestamp(1, 25), Timestamp(1, 25), false, false).empty());

    // Exact and Previous point reads.
    const auto at_zero = reader->read(Timestamp(0, 25)).get();
    assert(at_zero.size() == 2);
    check_pixel(at_zero.at("sample_image"), 20, 4);
    assert(std::get<Object>(at_zero.at("sample_object")) == obj_zero);

    const auto at_one = reader->read(Timestamp(1, 25)).get();
    assert(at_one.size() == 2);
    check_pixel(at_one.at("sample_image"), 60, 4);
    check_tensor(at_one.at("sample_tensor"), {1, 2, 3});

    const auto previous = reader->read(Timestamp(5, 50), std::nullopt, ReadMode::Previous).get();
    assert(previous.size() == 3);
    check_pixel(previous.at("sample_image"), 60, 4);
    check_tensor(previous.at("sample_tensor"), {4, 5, 6});
    assert(std::get<Object>(previous.at("sample_object")) == obj_two);

    assert(reader->read(Timestamp(1, 25), none).get().empty());
    // Deferred reads retain their input selection after the caller releases it.
    auto deferred = [&] {
        std::vector<std::string> columns{"sample_image"};
        return reader->read(Timestamp(1, 25), columns);
    }();
    const auto retained = deferred.get();
    assert(retained.size() == 1 && retained.contains("sample_image"));
    check_pixel(retained.at("sample_image"), 60, 4);

    // read_batch() preserves request order and repeated timestamps.
    const std::vector<Timestamp> times{Timestamp(3, 25), Timestamp(1, 25), Timestamp(3, 25),
                                       Timestamp(0, 25)};
    const auto batch = reader->read_batch(times).get();
    assert(batch.size() == 4 && batch[0].size() == batch[2].size());
    assert(image_bytes(batch[0].at("sample_image")) == image_bytes(batch[2].at("sample_image")));
    assert(reader->read_batch(times, only_image).get()[0].size() == 1);

    // read_range() merges all columns in presentation order with open/closed bounds.
    std::vector<DatasetSample> seen;
    auto range = reader->read_range();
    while (auto sample = range.next().get())
        seen.push_back(std::move(*sample));
    assert(seen.size() == 7);
    assert(seen[0].timestamp == Timestamp(0, 25) && seen[0].key == "sample_image");
    assert(seen[1].timestamp == Timestamp(0, 25) && seen[1].key == "sample_object");
    assert(seen[2].timestamp == Timestamp(1, 25) && seen[2].key == "sample_image");
    assert(seen[3].timestamp == Timestamp(1, 25) && seen[3].key == "sample_tensor");
    assert(seen[4].timestamp == Timestamp(2, 25) && seen[4].key == "sample_object");
    assert(seen[5].timestamp == Timestamp(2, 25) && seen[5].key == "sample_tensor");
    assert(seen[6].timestamp == Timestamp(3, 25) && seen[6].key == "sample_image");

    auto closed = reader->read_range(Timestamp(1, 25), Timestamp(3, 25), only_image, false, true);
    const auto last_image = closed.next().get();
    assert(last_image && last_image->timestamp == Timestamp(3, 25) &&
           last_image->key == "sample_image");
    assert(!closed.next().get());
    assert(!reader->read_range({}, {}, none).next().get());

    reader->close().get();
    rejects([&] { reader->read(Timestamp(1, 25)).get(); });

    // Empty schema and declared-but-idle columns survive round-trip.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        const auto empty_schema = video_schema({});
        auto w = create_dataset(storage, {.spec = empty_schema});
        w->close().get();
        auto r = open_dataset(storage);
        assert(r->spec().serialize() == empty_schema.serialize());
        assert(r->count().empty() && r->get_coord_range().empty());
        assert(!r->read_range().next().get());
        r->close().get();
    }

    // Per-column Device overrides the dataset-wide Device default.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        CreateOptions create;
        create.spec = video_schema({"sample_image"});
        create.device = Device{DeviceType::CUDA};
        create.column_options["sample_image"].encoder = "h264";
        create.column_options["sample_image"].device = Device{DeviceType::CPU};
        auto w = create_dataset(storage, std::move(create));
        w->write(Timestamp(0, 25), {{"sample_image", video_frame(84)}}).get();
        w->close().get();

        OpenOptions open;
        open.device = Device{DeviceType::CUDA};
        open.column_options["sample_image"].device = Device{DeviceType::CPU};
        auto r = open_dataset(storage, std::move(open));
        check_pixel(r->read(Timestamp(0, 25)).get().at("sample_image"), 84, 4);
        r->close().get();
    }
}
