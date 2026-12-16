// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace mpds;
using namespace mpds::test;

void test_main(int, char**) {
    // Track identity comes from column names, not physical track positions.
    auto spec = video_schema({"second", "first"});
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions options;
    {
        options.spec = spec;
        auto writer = create_dataset(file, options);
        assert(writer->spec().columns == spec.columns);
        rejects([&] { writer->write_sample({{1, 25}, "absent", video_frame(9)}).get(); });
        writer->write_sample({{0, 25}, "first", video_frame(16)}).get();
        // Track clocks are fixed at creation, independently of first-write order.
        writer->write_sample({{1, 25}, "first", video_frame(48)}).get();
        rejects([&] { writer->write_sample({{1, 24}, "first", video_frame(9)}).get(); });
        writer->write_sample({{2, 25}, "first", video_frame(80)}).get();
        writer->write_sample({{2, 25}, "second", video_frame(112)}).get();
        writer->close().get();
    }
    {
        auto reader = open_dataset(file);
        assert(reader->spec().serialize() == spec.serialize());
        check_pixel(read_at(*reader, Timestamp(0, 25)).at("first"), 16);
        check_pixel(read_at(*reader, Timestamp(1, 25)).at("first"), 48);
        check_pixel(read_at(*reader, Timestamp(2, 25)).at("first"), 80);
        check_pixel(read_at(*reader, Timestamp(2, 25)).at("second"), 112);
        assert(read_at(*reader, Timestamp(1, 25)).count("second") == 0);
        reader->close().get();
    }
    {
        // A deliberately incompatible logical default must not override the
        // actual video codec recorded in the MP4 sample description.
        auto registry = std::make_shared<DatasetCodecRegistry>();
        registry->register_default_decoder(DataType::Image, "json");
        OpenOptions automatic;
        automatic.codec_registry = registry;
        auto reader = Dataset::open(file, std::move(automatic)).get();
        check_pixel(read_at(*reader, Timestamp(0, 25)).at("first"), 16);
        reader->close().get();

        // An explicit data decoder cannot be used to decode stored video.
        OpenOptions incompatible;
        incompatible.codec_registry = registry;
        incompatible.column_options["first"].decoder = "json";
        auto rejected_reader = Dataset::open(file, std::move(incompatible)).get();
        // Coordinate access does not instantiate the incompatible decoder.
        assert(collect_coords(*rejected_reader).size() == 4);
        bool rejected = false;
        try {
            read_at(*rejected_reader, Timestamp(0, 25));
        } catch (const UnsupportedError&) {
            rejected = true;
        }
        assert(rejected);
        rejected_reader->close().get();
    }
    {
        auto one = std::make_shared<utils::MemoryFile>();
        auto writer = create_dataset(one, {.spec = video_schema({"only"})});
        // The default clock rejects an unrepresentable timestamp before writing.
        rejects([&] { writer->write_sample({{1, 24}, "only", video_frame(8)}).get(); });
        writer->write_sample({{0, 25}, "only", video_frame(64)}).get();
        writer->close().get();
        auto reader = open_dataset(one);
        check_pixel(read_at(*reader, Timestamp(0, 25)).at("only"), 64);
        reader->close().get();
    }
    // Each combination of optional fields must work end-to-end. Omitted
    // fields remain absent in metadata and decoder output is backend-selected.
    for (const auto& [name, constraint] : std::vector<std::pair<std::string, ImageSpec>>{
             {"unspecified", ImageSpec{}},
             {"shape_only", ImageSpec{.shape = std::vector<std::size_t>{64, 64, 3}}},
             {"spatial_only", ImageSpec{.shape = std::vector<std::size_t>{64, 64}}},
             {"format_only", ImageSpec{.format = ImageFormat::L}},
             {"both",
              ImageSpec{.shape = std::vector<std::size_t>{64, 64}, .format = ImageFormat::L}},
         }) {
        const auto rgb = name == "shape_only";
        auto make_image = [rgb](std::uint8_t value) -> std::shared_ptr<const Image> {
            if (!rgb)
                return video_frame(value);
            return std::make_shared<TensorImage>(64, 64, ImageFormat::RGB,
                                                 Buffer::from_vector(Bytes(64 * 64 * 3, value)));
        };
        auto storage = std::make_shared<utils::MemoryFile>();
        DatasetSpec schema{.columns = {{"camera", constraint}}};
        {
            auto writer = create_dataset(storage, {.spec = schema});
            assert(writer->spec().columns == schema.columns);
            if (name == "shape_only")
                rejects([&] { writer->write_sample({{0, 25}, "camera", video_frame(20)}).get(); });
            if (constraint.format && *constraint.format == ImageFormat::L)
                rejects([&] {
                    writer
                        ->write_sample({{0, 25},
                                        "camera",
                                        std::shared_ptr<const Image>(std::make_shared<TensorImage>(
                                            64, 64, ImageFormat::RGB,
                                            Buffer::from_vector(Bytes(64 * 64 * 3, 33))))})
                        .get();
                });
            // A native Tensor supplied for an image column is interpreted by Dataset.
            writer->write_sample({{0, 25}, "camera", make_image(48)->to_tensor()}).get();
            writer->write_sample({{1, 25}, "camera", make_image(80)}).get();
            writer->close().get();
        }
        auto reader = open_dataset(storage);
        assert(reader->spec().columns == schema.columns);
        const auto decoded = read_at(*reader, Timestamp(1, 25)).at("camera");
        const auto& image = std::get<std::shared_ptr<const Image>>(decoded);
        assert(image && image->width() == 64 && image->height() == 64);
        assert(image->format() == (constraint.format ? *constraint.format : ImageFormat::RGB));
        assert(std::abs(int(pixel(decoded)) - 80) <= 12);
        reader->close().get();
    }
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.column_options["a"].time_base = Timestamp(1, 30000);
        options.spec = video_schema({"a"});
        auto writer = create_dataset(file, std::move(options));
        writer->write_sample({{1, 25}, "a", video_frame(96)}).get();
        writer->close().get();
        auto reader = open_dataset(file);
        check_pixel(read_at(*reader, Timestamp(1, 25)).at("a"), 96);
        reader->close().get();
    }

    // The MP4 backend must not silently narrow an unrepresentable clock.
    {
        CreateOptions options;
        options.spec.columns.emplace("data", ScalarSpec{DataType::Object});
        for (const auto time_base :
             {Timestamp(0, 1), Timestamp(-1, 1000), Timestamp(1, 4'294'967'297LL)}) {
            options.column_options["data"].time_base = time_base;
            rejects([&] { Dataset::create(std::make_shared<utils::MemoryFile>(), options).get(); });
        }
        // A large unreduced denominator is fine when the exact clock fits.
        options.column_options["data"].time_base = Timestamp(5'000'000, 5'000'000'000LL);
        auto file = std::make_shared<utils::MemoryFile>();
        auto writer = create_dataset(file, options);
        writer->write_sample({{1, 1000}, "data", Object(42)}).get();
        writer->close().get();
        auto reader = open_dataset(file);
        assert(std::get<Object>(read_at(*reader, Timestamp(1, 1000)).at("data")) == 42);
        reader->close().get();
    }
    // Legacy V1 schemas are read-only (Dataset::open) and cannot create datasets.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        auto legacy = DatasetSpec::parse(Object::parse(
            R"({"version":"1.1.0","features":{"data":{"type":"application/json","index":0}},"episode_id":42})"));
        bool rejected = false;
        try {
            (void)Dataset::create(file, {.spec = legacy}).get();
        } catch (const UnsupportedError&) {
            rejected = true;
        }
        assert(rejected);
        assert(file->size() == 0);
    }

    // Writers stamp their own implemented V2 format version, not an arbitrary caller 2.x.y.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        auto future = DatasetSpec::parse(Object::parse(
            R"({"version":"2.99.0","coords":{"type":"fraction"},"columns":{"data":{"type":"object"}},"future_hint":true})"));
        assert(future.raw_fields);
        auto writer = Dataset::create(file, {.spec = future}).get();
        assert(writer->spec().version == DatasetVersion{});
        assert(!writer->spec().raw_fields);
        writer->write_sample({{0, 1}, "data", Object(1)}).get();
        writer->close().get();

        auto reader = Dataset::open(file).get();
        assert(reader->spec().version == DatasetVersion{});
        assert(reader->spec().raw_fields);
        assert(reader->spec().raw_fields->at("version") == "2.0.0");
        assert(!reader->spec().raw_fields->contains("future_hint"));
        reader->close().get();
    }

    // A tensor column needs no declared shape, element dtype, or codec
    // options. Both may change between samples and still round-trip.
    {
        const Bytes first{1, 0, 2, 0, 3, 0, 4, 0};
        const Bytes second{5, 6, 7};
        auto storage = std::make_shared<utils::MemoryFile>();
        {
            auto writer =
                Dataset::create(storage, {.spec = DatasetSpec{.columns = {{"", TensorSpec{}}}}})
                    .get();
            writer
                ->write_sample({{0, 25},
                                "",
                                Tensor::from_buffer(Buffer::from_vector(first),
                                                    {TensorDTypeCode::Int, 16, 1}, {2, 2})})
                .get();
            writer
                ->write_sample({{1, 25},
                                "",
                                Tensor::from_buffer(Buffer::from_vector(second),
                                                    {TensorDTypeCode::UInt, 8, 1}, {3})})
                .get();
            writer
                ->write_sample(
                    {{2, 25},
                     "",
                     std::shared_ptr<const Image>(std::make_shared<TensorImage>(
                         2, 2, ImageFormat::GRAY8, Buffer::from_vector(Bytes{9, 8, 7, 6})))})
                .get();
            writer->close().get();
        }
        auto reader = Dataset::open(storage).get();
        for (const auto& [time, shape, dtype, expected] :
             std::vector<std::tuple<Timestamp, std::vector<std::int64_t>, TensorDType, Bytes>>{
                 {Timestamp(0, 25), {2, 2}, {TensorDTypeCode::Int, 16, 1}, first},
                 {Timestamp(1, 25), {3}, {TensorDTypeCode::UInt, 8, 1}, second},
                 {Timestamp(2, 25), {2, 2}, {TensorDTypeCode::UInt, 8, 1}, {9, 8, 7, 6}}}) {
            const auto row = read_at(*reader, time);
            const auto& tensor = *std::get<std::shared_ptr<const Tensor>>(row.at(""));
            assert(tensor.shape().size() == shape.size());
            for (std::size_t i = 0; i < shape.size(); ++i)
                assert(tensor.shape()[i] == shape[i]);
            assert(tensor.dtype() == dtype);
            const auto bytes_buffer = tensor.to_buffer();
            const auto bytes = bytes_buffer.bytes();
            assert(Bytes(bytes.begin(), bytes.end()) == expected);
        }
        reader->close().get();
    }

    // Column clocks independently round and advance; rejected writes do not advance.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns = {{"a", ScalarSpec{DataType::Object}},
                                {"b", ScalarSpec{DataType::Object}},
                                {"c", ScalarSpec{DataType::Object}}};
        options.column_options["a"].time_base = Timestamp(2, 15);
        options.column_options["a"].time_rounding = true;
        options.column_options["b"].time_base = Timestamp(1, 30);
        auto writer = create_dataset(file, std::move(options));
        writer->write_sample(std::nullopt, "a", Object(0)).get();
        writer->write_sample(std::nullopt, "a", Object(1)).get();
        rejects([&] { writer->write_sample({{1, 10}, "a", Object(99)}).get(); });
        writer->write_sample({{1, 3}, "a", Object(2)}).get(); // tie to even (2 ticks)
        writer->write_sample(std::nullopt, "a", Object(3)).get();
        rejects([&] { writer->write_sample({{1, 100}, "b", Object(99)}).get(); });
        writer->write_sample(std::nullopt, "b", Object(0)).get();
        writer->write_sample({{1, 10}, "b", Object(1)}).get();
        writer->write_sample(std::nullopt, "b", Object(2)).get();
        writer->write_sample(std::nullopt, "c", Object(0)).get();
        writer->write_sample(std::nullopt, "c", Object(1)).get();
        writer->close().get();
        auto reader = open_dataset(file);
        assert(collect_coords(*reader, {.keys = std::vector<std::string>{"a"}}) ==
               (std::vector<SampleCoord>{{{0, 1}, "a"}, {{2, 15}, "a"},
                                         {{4, 15}, "a"}, {{2, 5}, "a"}}));
        assert(collect_coords(*reader, {.keys = std::vector<std::string>{"b"}}) ==
               (std::vector<SampleCoord>{{{0, 1}, "b"}, {{1, 10}, "b"}, {{2, 15}, "b"}}));
        assert(collect_coords(*reader, {.keys = std::vector<std::string>{"c"}}) ==
               (std::vector<SampleCoord>{{{0, 1}, "c"}, {{1, 1000000}, "c"}}));
        reader->close().get();
    }

    // Scalar and bytes columns still have no registered default encoder.
    rejects([&] {
        Dataset::create(
            std::make_shared<utils::MemoryFile>(),
            {.spec = DatasetSpec{.columns = {{"scalar", ScalarSpec{DataType::Float32}}}}})
            .get();
    });
    rejects([&] {
        Dataset::create(std::make_shared<utils::MemoryFile>(),
                        {.spec = DatasetSpec{.columns = {{"bytes", ScalarSpec{DataType::Bytes}}}}})
            .get();
    });
    rejects([&] {
        CreateOptions invalid;
        invalid.column_options["missing"].time_base = Timestamp(1, 1000);
        invalid.spec = video_schema({"a"});
        Dataset::create(std::make_shared<utils::MemoryFile>(), std::move(invalid)).get();
    });
}
