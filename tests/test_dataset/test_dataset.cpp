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
    spec.columns.emplace("sample_image", video_image_spec());
    spec.columns.emplace("sample_tensor", TensorSpec{});
    spec.columns.emplace("sample_object", ScalarSpec{DataType::Object});

    CreateOptions options;
    options.spec = spec;

    auto make_tensor = [](std::uint8_t a, std::uint8_t b, std::uint8_t c) {
        return Tensor::from_buffer(Buffer::from_vector({a, b, c}), {TensorDTypeCode::UInt, 8, 1},
                                   {3});
    };
    auto check_tensor = [](const Value& value, Bytes expected) {
        const auto& tensor = *std::get<std::shared_ptr<const Tensor>>(value);
        assert(tensor.shape().size() == 1 && tensor.shape()[0] == 3);
        const auto bytes_buffer = tensor.to_buffer();
        const auto bytes = bytes_buffer.bytes();
        assert(Bytes(bytes.begin(), bytes.end()) == expected);
    };

    const Object obj_zero = Object::parse(R"({"phase":"start"})");
    const Object obj_two = Object::parse(R"({"phase":"mid","ok":true})");

    options.userdata = Object{{"session", "initial"}};
    auto writer = create_dataset(file, std::move(options));
    assert(writer->userdata() == (Object{{"session", "initial"}}));
    writer->set_userdata(Object::array());
    assert(writer->userdata() == Object::array());
    rejects([&] { writer->write_sample({{0, 25}, "missing", video_frame(9)}).get(); });
    writer->write_sample({{0, 25}, "sample_image", video_frame(20)}).get();
    writer->write_sample({{0, 25}, "sample_object", obj_zero}).get();
    writer->write_sample({{1, 25}, "sample_image", video_frame(60)}).get();
    writer->write_sample({{1, 25}, "sample_tensor", make_tensor(1, 2, 3)}).get();
    writer->write_sample({{2, 25}, "sample_tensor", make_tensor(4, 5, 6)}).get();
    writer->write_sample({{2, 25}, "sample_object", obj_two}).get();
    writer->write_sample({{3, 25}, "sample_image", video_frame(140)}).get();
    rejects([&] { writer->write_sample({{2, 25}, "sample_image", video_frame(4)}).get(); });
    const Object userdata = Object::array({"final", 1, nullptr, true});
    writer->set_userdata(userdata);
    writer->close().get();
    writer->close().get();
    rejects([&] { writer->set_userdata(Object::object()); });

    auto reader = open_dataset(file);
    assert(reader->spec().serialize() == spec.serialize());
    assert(reader->userdata() == userdata);
    rejects([&] { reader->set_userdata(Object::object()); });

    const std::vector<SampleCoord> expected{
        {{0, 25}, "sample_image"},  {{0, 25}, "sample_object"}, {{1, 25}, "sample_image"},
        {{1, 25}, "sample_tensor"}, {{2, 25}, "sample_object"}, {{2, 25}, "sample_tensor"},
        {{3, 25}, "sample_image"},
    };
    assert(collect_coords(*reader) == expected);
    auto samples = reader->read_samples();
    std::map<std::string, std::vector<Timestamp>> expected_by_column;
    std::map<std::string, std::vector<Timestamp>> observed_by_column;
    for (const auto& coord : expected)
        expected_by_column[coord.key].push_back(coord.coord);
    while (auto sample = samples.next().get()) {
        observed_by_column[sample->key].push_back(sample->coord);
        if (sample->key == "sample_image")
            check_pixel(sample->value,
                        sample->coord == Timestamp(0, 25)   ? 20
                        : sample->coord == Timestamp(1, 25) ? 60
                                                            : 140,
                        4);
        else if (sample->key == "sample_tensor")
            check_tensor(sample->value,
                         sample->coord == Timestamp(1, 25) ? Bytes{1, 2, 3} : Bytes{4, 5, 6});
        else
            assert(std::get<Object>(sample->value) ==
                   (sample->coord == Timestamp(0, 25) ? obj_zero : obj_two));
    }
    assert(observed_by_column == expected_by_column);

    // Both iterators share half-open interval and discrete selection semantics.
    for (const auto& [selection, positions] :
         std::vector<std::pair<Selection, std::vector<SampleCoord>>>{
             {{.coords = Interval{Timestamp(1, 25), Timestamp(2, 25)}}, {expected[2], expected[3]}},
             {{.coords = Interval{Timestamp(1, 25), Timestamp(2, 25), false, true}},
              {expected[4], expected[5]}},
             {{.coords = std::vector<Timestamp>{{3, 25}, {0, 25}, {3, 25}, {1, 100}}},
              {expected[0], expected[1], expected[6]}},
             {{.keys = std::vector<std::string>{"sample_image"}},
              {expected[0], expected[2], expected[6]}},
             {{.keys = std::vector<std::string>{}}, {}},
             {{.coords = std::vector<Timestamp>{}}, {}},
             {{.coords = Interval{Timestamp(1, 25), Timestamp(1, 25)}}, {}},
         }) {
        assert(collect_coords(*reader, selection) == positions);
        auto selected = reader->read_samples(selection);
        std::map<std::string, std::vector<Timestamp>> expected_selected;
        std::map<std::string, std::vector<Timestamp>> observed_selected;
        for (const auto& position : positions)
            expected_selected[position.key].push_back(position.coord);
        while (auto sample = selected.next().get()) {
            observed_selected[sample->key].push_back(sample->coord);
        }
        assert(observed_selected == expected_selected);
        std::map<std::string, Timestamp> expected_min;
        std::map<std::string, Timestamp> expected_max;
        std::map<std::string, std::size_t> expected_count;
        if (selection.keys) {
            for (const auto& k : *selection.keys)
                expected_count.emplace(k, 0);
        } else {
            for (const auto& [k, _] : reader->spec().columns)
                expected_count.emplace(k, 0);
        }
        for (const auto& [key, coords] : expected_selected) {
            expected_min.emplace(key, coords.front());
            expected_max.emplace(key, coords.back());
            expected_count[key] = coords.size();
        }
        assert(reader->count(selection) == expected_count);
        assert(reader->min_coord(selection) == expected_min);
        assert(reader->max_coord(selection) == expected_max);
    }
    assert((reader->count() == std::map<std::string, std::size_t>{
                {"sample_image", 3}, {"sample_object", 2}, {"sample_tensor", 2}}));
    assert((reader->min_coord() == std::map<std::string, Timestamp>{
                {"sample_image", Timestamp(0, 25)},
                {"sample_object", Timestamp(0, 25)},
                {"sample_tensor", Timestamp(1, 25)}}));
    assert((reader->max_coord() == std::map<std::string, Timestamp>{
                {"sample_image", Timestamp(3, 25)},
                {"sample_object", Timestamp(2, 25)},
                {"sample_tensor", Timestamp(2, 25)}}));
    assert((reader->min_coord({.coords = Interval{std::nullopt, Timestamp(1, 25), true, false}}) ==
            std::map<std::string, Timestamp>{
                {"sample_image", Timestamp(0, 25)}, {"sample_object", Timestamp(0, 25)}}));
    assert((reader->max_coord({.coords = Interval{Timestamp(2, 25), std::nullopt, true, true}}) ==
            std::map<std::string, Timestamp>{
                {"sample_image", Timestamp(3, 25)},
                {"sample_object", Timestamp(2, 25)},
                {"sample_tensor", Timestamp(2, 25)}}));
    assert((reader->min_coord({.coords = Interval{Timestamp(5, 25), std::nullopt, true, true}})
                .empty()));
    assert((reader->max_coord({.coords = Interval{std::nullopt, Timestamp(0, 25), true, false}})
                .empty()));
    rejects([&] { reader->read_coords({.keys = std::vector<std::string>{"missing"}}); });
    rejects([&] { reader->count({.keys = std::vector<std::string>{"missing"}}); });
    rejects([&] { reader->min_coord({.keys = std::vector<std::string>{"missing"}}); });
    rejects([&] { reader->max_coord({.keys = std::vector<std::string>{"missing"}}); });
    reader->close().get();
    rejects([&] { reader->read_samples(); });
    rejects([&] { reader->count(); });
    rejects([&] { reader->min_coord(); });
    rejects([&] { reader->max_coord(); });

    // Empty schema and declared-but-idle columns survive round-trip.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        const auto empty_schema = video_schema({});
        auto w = create_dataset(storage, {.spec = empty_schema});
        w->close().get();
        auto r = open_dataset(storage);
        assert(r->spec().serialize() == empty_schema.serialize());
        assert(!r->read_coords().next().get());
        assert(r->count().empty());
        assert(r->min_coord().empty());
        assert(r->max_coord().empty());
        assert(!r->userdata());
        assert(!r->read_samples().next().get());
        r->close().get();
    }

    // Userdata accepts any JSON value, including scalar values and null.
    {
        for (const auto& value : {Object(nullptr), Object(true), Object(42), Object("text")}) {
            auto file = std::make_shared<utils::MemoryFile>();
            auto writer = create_dataset(file, {.spec = {}, .userdata = value});
            assert(writer->userdata() == value);
            writer->close().get();
            auto reader = open_dataset(file);
            assert(reader->userdata() == value);
            reader->close().get();
        }
        auto file = std::make_shared<utils::MemoryFile>();
        auto writer = create_dataset(file, {.spec = {}, .userdata = Object(true)});
        writer->set_userdata(std::nullopt);
        assert(!writer->userdata());
        writer->close().get();
        auto reader = open_dataset(file);
        assert(!reader->userdata());
        reader->close().get();
    }

    // Per-column DeviceSpec overrides the dataset-wide DeviceSpec default.
    {
        auto storage = std::make_shared<utils::MemoryFile>();
        CreateOptions create;
        create.spec = video_schema({"sample_image"});
        create.device = DeviceSpec{DeviceType::CUDA};
        create.column_options["sample_image"].encoder = "h264";
        create.column_options["sample_image"].device = DeviceSpec{DeviceType::CPU};
        auto w = create_dataset(storage, std::move(create));
        w->write_sample({{0, 25}, "sample_image", video_frame(84)}).get();
        w->close().get();

        OpenOptions open;
        open.device = DeviceSpec{DeviceType::CUDA};
        open.column_options["sample_image"].device = DeviceSpec{DeviceType::CPU};
        auto r = open_dataset(storage, std::move(open));
        check_pixel(read_at(*r, Timestamp(0, 25)).at("sample_image"), 84, 4);
        r->close().get();
    }
}
