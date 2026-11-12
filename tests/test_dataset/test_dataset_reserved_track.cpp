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

void check_pixel(const mpds::DatasetValue& image, std::uint8_t expected) {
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
        32, 32, PixelFormat::L, Buffer::from_vector(Bytes(32 * 32, 128)));
    rejects([&] {
        writer->write(Timestamp(1, 25), {{"video", video_frame(32)}, {"rear", std::move(wrong)}})
            .get();
    });

    // The initial zero timestamp is held until each track clock is resolved.
    writer->write(Timestamp(0, 25), {{"rear", video_frame(64)}}).get();
    writer->write(Timestamp(1, 25), {{"video", video_frame(96)}}).get();
    writer->write(Timestamp(2, 25), {{"rear", video_frame(128)}}).get();
    writer->close().get();

    container::MP4Container stored(file);
    const auto video_track = *stored.find_track_by_title("video");
    const auto rear_track = *stored.find_track_by_title("rear");
    assert(video_track != rear_track);
    assert(stored.track_kind(video_track) == container::MP4Container::TrackKind::Video);
    assert(stored.track_kind(rear_track) == container::MP4Container::TrackKind::Video);
    assert(stored.count_samples(video_track) == 1 && stored.count_samples(rear_track) == 2);

    auto reader = open_dataset(file);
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

    // A schema image column cannot silently bind to an MP4 metadata/data track.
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
        rejects([&] { Dataset::open(data_track_file).get(); });
    }
}
