// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace mpds;
using namespace mpds::test;

namespace {
template <class F> void rejects(F&& fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

void check_pixel(const mpds::Value& image, std::uint8_t expected) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= 3);
}
} // namespace

void test_main(int, char**) {
    // Track identity comes from column names, not physical track positions.
    auto spec = video_schema({"second", "first"});
    spec.v2().index = IndexSpec{IndexType::Fraction};
    auto file = std::make_shared<utils::MemoryFile>();
    auto options = video_create_options();
    {
        options.spec = spec;
        auto writer = create_dataset(file, options);
        assert(writer->spec().v2().columns == spec.v2().columns);
        rejects([&] { writer->write(Timestamp(1, 25), {{"absent", video_frame(9)}}).get(); });
        writer->write(Timestamp(0, 25), {{"first", video_frame(16)}}).get();
        // Track clocks are fixed at creation, independently of first-write order.
        writer->write(Timestamp(1, 25), {{"first", video_frame(48)}}).get();
        rejects([&] { writer->write(Timestamp(1, 24), {{"first", video_frame(9)}}).get(); });
        writer->write(Timestamp(2, 25), {{"first", video_frame(80)}, {"second", video_frame(112)}})
            .get();
        writer->close().get();
    }
    {
        auto reader = open_dataset(file);
        assert(reader->spec().serialize() == spec.serialize());
        check_pixel(reader->read(Timestamp(0, 25)).get().at("first"), 16);
        check_pixel(reader->read(Timestamp(1, 25)).get().at("first"), 48);
        check_pixel(reader->read(Timestamp(2, 25)).get().at("first"), 80);
        check_pixel(reader->read(Timestamp(2, 25)).get().at("second"), 112);
        assert(reader->read(Timestamp(1, 25)).get().count("second") == 0);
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
        check_pixel(reader->read(Timestamp(0, 25)).get().at("first"), 16);
        reader->close().get();

        // An explicit data decoder cannot be used to decode stored video.
        OpenOptions incompatible;
        incompatible.codec_registry = registry;
        incompatible.column_options["first"].decoder = "json";
        auto rejected_reader = Dataset::open(file, std::move(incompatible)).get();
        bool rejected = false;
        try {
            rejected_reader->read(Timestamp(0, 25)).get();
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
        rejects([&] { writer->write(Timestamp(1, 24), {{"only", video_frame(8)}}).get(); });
        writer->write(Timestamp(0, 25), {{"only", video_frame(64)}}).get();
        writer->close().get();
        auto reader = open_dataset(one);
        check_pixel(reader->read(Timestamp(0, 25)).get().at("only"), 64);
        reader->close().get();
    }
    // Each combination of optional fields must work end-to-end. Omitted
    // fields remain absent in metadata and decoder output is backend-selected.
    for (const auto& [name, constraint] : std::vector<std::pair<std::string, ImageSpec>>{
             {"unspecified", ImageSpec{}},
             {"shape_only", ImageSpec{.shape = std::vector<std::size_t>{64, 64, 3}}},
             {"spatial_only", ImageSpec{.shape = std::vector<std::size_t>{64, 64}}},
             {"format_only", ImageSpec{.format = ImageFormat::L}},
             {"both", video_image_spec()},
         }) {
        const auto rgb = name == "shape_only";
        auto make_image = [rgb](std::uint8_t value) -> std::shared_ptr<const Image> {
            if (!rgb)
                return video_frame(value);
            return std::make_shared<TensorImage>(64, 64, ImageFormat::RGB,
                                                 Buffer::from_vector(Bytes(64 * 64 * 3, value)));
        };
        auto storage = std::make_shared<utils::MemoryFile>();
        DatasetSpec schema{.data = DatasetSpecV2{.columns = {{"camera", constraint}}}};
        {
            auto writer = create_dataset(storage, {.spec = schema});
            assert(writer->spec().v2().columns == schema.v2().columns);
            if (name == "shape_only")
                rejects(
                    [&] { writer->write(Timestamp(0, 25), {{"camera", video_frame(20)}}).get(); });
            if (constraint.format && *constraint.format == ImageFormat::L)
                rejects([&] {
                    writer
                        ->write(
                            Timestamp(0, 25),
                            {{"camera", std::shared_ptr<const Image>(std::make_shared<TensorImage>(
                                            64, 64, ImageFormat::RGB,
                                            Buffer::from_vector(Bytes(64 * 64 * 3, 33))))}})
                        .get();
                });
            // A native Tensor supplied for an image column is interpreted by Dataset.
            writer->write(Timestamp(0, 25), {{"camera", make_image(48)->tensor()}}).get();
            writer->write(Timestamp(1, 25), {{"camera", make_image(80)}}).get();
            writer->close().get();
        }
        auto reader = open_dataset(storage);
        assert(reader->spec().v2().columns == schema.v2().columns);
        const auto decoded = reader->read(Timestamp(1, 25)).get().at("camera");
        const auto& image = std::get<std::shared_ptr<const Image>>(decoded);
        assert(image && image->width() == 64 && image->height() == 64);
        assert(image->format() ==
               (constraint.format ? *constraint.format : ImageFormat::RGB));
        assert(std::abs(int(pixel(decoded)) - 80) <= 12);
        reader->close().get();
    }
    // Planar formats must survive the actual Dataset -> codec -> MP4 path.
#if defined(MPDS_TEST_GSTREAMER_IMAGE)
    for (const auto format : {ImageFormat::YUV420P, ImageFormat::NV12}) {
        constexpr std::uint32_t width = 64, height = 64;
        auto planar = [=](std::uint8_t value) -> std::shared_ptr<const Image> {
            Bytes pixels(width * height * 3 / 2, 128);
            std::fill_n(pixels.begin(), width * height, value);
            return native_planar_image(width, height, format, std::move(pixels));
        };
        auto storage = std::make_shared<utils::MemoryFile>();
        DatasetSpec schema{.data = DatasetSpecV2{
            .columns = {{"camera", ImageSpec{.shape = std::vector<std::size_t>{height, width},
                                             .format = format}}}}};
        {
            auto writer = create_dataset(storage, {.spec = schema});
            for (int i = 0; i < 4; ++i)
                writer->write(Timestamp(i, 25), {{"camera", planar(40 + 20 * i)}}).get();
            writer->close().get();
        }
        auto reader = open_dataset(storage);
        assert(reader->spec().v2().columns == schema.v2().columns);
        for (int i = 0; i < 4; ++i) {
            const auto frame = reader->read(Timestamp(i, 25)).get().at("camera");
            const auto& image = std::get<std::shared_ptr<const Image>>(frame);
            assert(image && image->format() == format);
            assert(image->width() == width && image->height() == height);
            const auto pixels = image_bytes(frame);
            assert(pixels.size() == width * height * 3 / 2);
            assert(std::abs(int(pixels.front()) - (40 + 20 * i)) <= 12);
        }
        reader->close().get();
    }
#endif
    {
        auto file = std::make_shared<utils::MemoryFile>();
        auto options = video_create_options();
        options.column_options["a"].time_base = Timestamp(1, 30000);
        options.spec = video_schema({"a"});
        auto writer = create_dataset(file, std::move(options));
        writer->write(Timestamp(1, 25), {{"a", video_frame(96)}}).get();
        writer->close().get();
        auto reader = open_dataset(file);
        check_pixel(reader->read(Timestamp(1, 25)).get().at("a"), 96);
        reader->close().get();
    }

    // A tensor column needs no declared shape, element dtype, or codec
    // options. Both may change between samples and still round-trip.
    {
        const Bytes first{1, 0, 2, 0, 3, 0, 4, 0};
        const Bytes second{5, 6, 7};
        auto storage = std::make_shared<utils::MemoryFile>();
        {
            auto writer = Dataset::create(
                storage, {.spec = DatasetSpec{.data = DatasetSpecV2{
                              .columns = {{"", TensorSpec{}}}}}}).get();
            writer->write(Timestamp(0, 25),
                          {{"", Tensor::from_buffer(Buffer::from_vector(first),
                                             DLDataType{.code = kDLInt, .bits = 16, .lanes = 1},
                                             {2, 2})}}).get();
            writer->write(Timestamp(1, 25),
                          {{"", Tensor::from_buffer(Buffer::from_vector(second),
                                             DLDataType{.code = kDLUInt, .bits = 8, .lanes = 1},
                                             {3})}}).get();
            writer->write(
                Timestamp(2, 25),
                {{"", std::shared_ptr<const Image>(std::make_shared<TensorImage>(
                          2, 2, ImageFormat::GRAY8, Buffer::from_vector(Bytes{9, 8, 7, 6})))}})
                .get();
            writer->close().get();
        }
        auto reader = Dataset::open(storage).get();
        for (const auto& [time, shape, code, bits, expected] :
             std::vector<std::tuple<Timestamp, std::vector<std::int64_t>, std::uint8_t,
                                    std::uint8_t, Bytes>>{
                 {Timestamp(0, 25), {2, 2}, kDLInt, 16, first},
                 {Timestamp(1, 25), {3}, kDLUInt, 8, second},
                 {Timestamp(2, 25), {2, 2}, kDLUInt, 8, {9, 8, 7, 6}}}) {
            const auto row = reader->read(time).get();
            const auto& tensor = std::get<std::shared_ptr<const Tensor>>(row.at(""))->view();
            assert(tensor.ndim == static_cast<int>(shape.size()));
            for (std::size_t i = 0; i < shape.size(); ++i)
                assert(tensor.shape[i] == shape[i]);
            assert(tensor.dtype.code == code && tensor.dtype.bits == bits);
            const auto* bytes = static_cast<const std::uint8_t*>(tensor.data) + tensor.byte_offset;
            assert(Bytes(bytes, bytes + expected.size()) == expected);
        }
        reader->close().get();
    }

    // Scalar and bytes columns still have no registered default encoder.
    rejects([&] {
        Dataset::create(std::make_shared<utils::MemoryFile>(),
                        {.spec = DatasetSpec{.data = DatasetSpecV2{
                             .columns = {{"scalar", ScalarSpec{DataType::Float32}}}}}})
            .get();
    });
    rejects([&] {
        Dataset::create(std::make_shared<utils::MemoryFile>(),
                        {.spec = DatasetSpec{.data = DatasetSpecV2{
                             .columns = {{"bytes", ScalarSpec{DataType::Bytes}}}}}})
            .get();
    });
    rejects([&] {
        auto invalid = video_create_options();
        invalid.column_options["missing"].time_base = Timestamp(1, 1000);
        invalid.spec = video_schema({"a"});
        Dataset::create(std::make_shared<utils::MemoryFile>(), std::move(invalid)).get();
    });

    {
        auto legacy = std::make_shared<utils::MemoryFile>();
        {
            container::MP4Container writer(legacy, container::MP4Container::Mode::Write);
            const auto track = writer.add_track({
                .title = "legacy",
                .kind = container::TrackKind::Data,
                .timescale = 1000,
            });
            writer.write(track, {
                                    .config =
                                        codecs::DataConfig{
                                            .codec_uri = "urn:ietf:rfc:8259",
                                        },
                                    .packet =
                                        Packet{
                                            .data = Bytes{1},
                                            .timestamp = Timestamp(0, 1),
                                        },
                                });
            writer.set_metadata(
                "mpds_metadata",
                R"({"version":"1.1.0","features":{"legacy":{"type":"application/octet-stream","index":0,"time_base":"1/1000"}}})");
            writer.finalize();
        }
        // A legacy column with an unrecognized media type is unsupported.
        rejects([&] { Dataset::open(legacy).get(); });
    }
}
