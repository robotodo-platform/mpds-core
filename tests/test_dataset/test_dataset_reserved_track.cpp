// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"

#include <cassert>
#include <cmath>

using namespace mpds;
using namespace mpds::test;

template <class F> void rejects(F fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

void check_pixel(const mpds::Value& image, std::uint8_t expected) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= 4);
}

void test_main(int, char**) {
    const auto schema = video_schema({"video", "rear"});
    auto options = video_create_options();
    auto file = std::make_shared<utils::MemoryFile>();
    options.spec = schema;
    auto writer = create_dataset(file, std::move(options));

    // Validate the complete row before either column's encoder receives input.
    std::shared_ptr<const Image> wrong = std::make_shared<TensorImage>(
        32, 32, ImageFormat::L, Buffer::from_vector(Bytes(32 * 32, 128)));
    rejects([&] {
        writer->write(Timestamp(1, 25), {{"video", video_frame(32)}, {"rear", std::move(wrong)}})
            .get();
    });

    // The initial zero timestamp is held until each track clock is resolved.
    writer->write(Timestamp(0, 25), {{"rear", video_frame(64)}}).get();
    writer->write(Timestamp(1, 25), {{"video", video_frame(96)}}).get();
    writer->write(Timestamp(2, 25), {{"rear", video_frame(128)}}).get();
    writer->close().get();

    auto reader = open_dataset(file);
    assert(reader->count() == (std::map<std::string, std::size_t>{{"rear", 2}, {"video", 1}}));
    check_pixel(reader->read(Timestamp(0, 25)).get().at("rear"), 64);
    check_pixel(reader->read(Timestamp(1, 25)).get().at("video"), 96);
    check_pixel(reader->read(Timestamp(2, 25)).get().at("rear"), 128);
    reader->close().get();

    // Codec construction is owned by the codec layer; with first-frame
    // configuration, invalid encoder selections fail on the first write.
    auto invalid_codec = video_create_options();
    invalid_codec.column_options["video"].encoder = "gstreamer:mpds-no-such-encoder";
    invalid_codec.spec = video_schema({"video"});
    auto invalid_writer =
        create_dataset(std::make_shared<utils::MemoryFile>(), std::move(invalid_codec));
    rejects([&] { invalid_writer->write(Timestamp(0, 25), {{"video", video_frame(64)}}).get(); });

    // An unused image column has no samples to decode; its physical track kind
    // does not constrain the schema (a data codec may encode image values).
    {
        auto data_track_file = std::make_shared<utils::MemoryFile>();
        container::MP4Container container(data_track_file, container::MP4Container::Mode::Write);
        const auto track = container.add_track({
            .title = "video",
            .kind = container::TrackKind::Data,
            .timescale = 1000,
        });
        container.write(track, {
                                   .config =
                                       codecs::DataConfig{
                                           .codec_uri = "urn:ietf:rfc:8259",
                                       },
                                   .packet = std::nullopt,
                               });
        container.set_metadata("mpds_metadata", video_schema({"video"}).serialize());
        container.finalize();
        auto reader = Dataset::open(data_track_file).get();
        assert(reader->count().at("video") == 0);
        assert(reader->read(Timestamp(0, 25)).get().empty());
        reader->close().get();
    }
}
