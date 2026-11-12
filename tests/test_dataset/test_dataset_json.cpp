#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"
#ifdef MPDS_TEST_GSTREAMER_IMAGE
#include "mpds/codecs/av_gstreamer.hpp"
#endif
#include <array>
#include <cassert>
#include <map>
#include <stdexcept>
#include <string>

using namespace mpds;

namespace {

Object annotation(std::string label, int confidence) {
    Object value = Object::object();
    value["label"] = std::move(label);
    value["confidence"] = confidence;
    value["tags"] = Object::array({"road", "vehicle"});
    return value;
}

void verify_round_trip(bool video) {
    auto file = std::make_shared<utils::MemoryFile>();
    DatasetSpec spec;
    if (video)
        spec.columns.emplace("camera", test::video_image_spec());
    spec.columns.emplace("annotations", DataType::Object);

    auto options = test::video_create_options();
    options.spec = spec;
    if (video)
        options.column_options["annotations"].encoder = "json";
    auto writer = test::create_dataset(file, std::move(options));
    assert(writer->spec().columns == spec.columns);

    Row first{{"annotations", annotation("car", 98)}};
    if (video)
        first.emplace("camera", test::video_frame(64));
    writer->write(Timestamp{0, 25}, std::move(first)).get();
    Row second{{"annotations", annotation("bike", 86)}};
    if (video)
        second.emplace("camera", test::video_frame(112));
    writer->write(Timestamp{2, 25}, std::move(second)).get();
    writer->close().get();

    container::MP4Container mp4(file);
    const auto data_track = mp4.find_track_by_title("annotations");
    assert(data_track);
    assert(mp4.count_samples(*data_track) == 2);
    assert(mp4.track_kind(*data_track) == container::MP4Container::TrackKind::Data);
    const auto desc = mp4.read(*data_track, 0).config;
    assert(desc && std::get<codecs::DataConfig>(*desc).codec_uri == "urn:ietf:rfc:8259");

    OpenOptions open_options;
    if (video)
        open_options.column_options["annotations"].decoder = "json";
    auto reader = test::open_dataset(file, std::move(open_options));
    assert(reader->spec().columns == spec.columns);
    auto at_first = reader->read(Timestamp{0, 25}).get();
    assert(std::get<Object>(at_first.at("annotations")) == annotation("car", 98));
    if (video)
        assert(test::pixel(at_first.at("camera")) >= 50);

    auto missing = reader->read(Timestamp{1, 25}).get();
    assert(missing.empty());
    auto previous = reader->read(Timestamp{1, 25}, std::nullopt, ReadMode::Previous).get();
    assert(std::get<Object>(previous.at("annotations")) == annotation("car", 98));
    const auto selected = std::array<std::string, 1>{"annotations"};
    auto only_json = reader->read(Timestamp{2, 25}, std::span<const std::string>(selected)).get();
    assert(only_json.size() == 1);
    assert(std::get<Object>(only_json.at("annotations")) == annotation("bike", 86));

    auto batch = reader
                     ->read_batch(std::array<Timestamp, 3>{Timestamp{2, 25}, Timestamp{0, 25},
                                                           Timestamp{2, 25}})
                     .get();
    assert(batch.size() == 3);
    assert(std::get<Object>(batch[0].at("annotations")) == annotation("bike", 86));
    assert(std::get<Object>(batch[1].at("annotations")) == annotation("car", 98));
    assert(batch[0] == batch[2]);

    auto range = reader->read_range();
    const auto first_sample = range.next().get();
    assert(first_sample);
    const auto second_sample = range.next().get();
    assert(second_sample);
    // With a video track, samples at each timestamp are returned separately.
    const std::size_t expected_items = video ? 4 : 2;
    std::size_t items = 2;
    while (range.next().get())
        ++items;
    assert(items == expected_items);
    reader->close().get();
}

void verify_encoder_selection() {
    auto expect_invalid_selector = [](DType spec, std::string encoder) {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("value", std::move(spec));
        options.column_options["value"].encoder = std::move(encoder);
        try {
            (void)test::create_dataset(file, std::move(options));
            assert(false && "invalid encoder selector should be rejected");
        } catch (const std::invalid_argument&) {
        }
    };

    // An explicit selector controls codec construction independently of DType.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("value", test::video_image_spec());
        options.column_options["value"].encoder = "json";
        auto writer = test::create_dataset(file, std::move(options));
        try {
            writer->write(Timestamp{0, 25}, Row{{"value", test::video_frame(90)}}).get();
            assert(false && "a JSON encoder cannot encode an image value");
        } catch (const std::invalid_argument&) {
        }
    }
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("annotations", DataType::Object);
        options.column_options["annotations"].encoder = "json";
        options.column_options["annotations"].encoder_options = {{"unsupported", "1"}};
        try {
            (void)test::create_dataset(file, std::move(options));
            assert(false && "JSON encoder must reject unsupported options");
        } catch (const std::invalid_argument&) {
        }
    }
#ifdef MPDS_TEST_GSTREAMER_IMAGE
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("value", DataType::Object);
        options.column_options["value"].encoder = "gstreamer:x264enc";
        auto writer = test::create_dataset(file, std::move(options));
        try {
            writer->write(Timestamp{0, 25}, Row{{"value", annotation("car", 90)}}).get();
            assert(false && "a video encoder cannot encode an object value");
        } catch (const std::invalid_argument&) {
        }
    }
    expect_invalid_selector(test::video_image_spec(), "h264");
    expect_invalid_selector(test::video_image_spec(), "gstreamer");
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("video", test::video_image_spec());
        options.column_options["video"].encoder = "gstreamer:";
        auto writer = test::create_dataset(file, std::move(options));
        writer->write(Timestamp{0, 25}, Row{{"video", test::video_frame(80)}}).get();
        writer->close().get();
    }
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("video", test::video_image_spec());
        auto dataset = test::create_dataset(file, std::move(options));
        dataset->write(Timestamp{0, 25}, Row{{"video", test::video_frame(80)}}).get();
        dataset->close().get();

        OpenOptions invalid;
        invalid.column_options["video"].decoder = "h264";
        try {
            (void)test::open_dataset(file, std::move(invalid));
            assert(false && "unknown decoder selector should be rejected");
        } catch (const std::invalid_argument&) {
        }

        OpenOptions explicit_decoder;
        explicit_decoder.column_options["video"].decoder = "json";
        try {
            (void)test::open_dataset(file, std::move(explicit_decoder));
            assert(false && "a JSON decoder cannot be attached to an MP4 video track");
        } catch (const std::invalid_argument&) {
        }
    }
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("annotations", DataType::Object);
        auto writer = test::create_dataset(file, std::move(options));
        writer->write(Timestamp{0, 25}, Row{{"annotations", annotation("car", 90)}}).get();
        writer->close().get();

        OpenOptions explicit_decoder;
        explicit_decoder.column_options["annotations"].decoder = "gstreamer:";
        try {
            (void)test::open_dataset(file, std::move(explicit_decoder));
            assert(false && "a video decoder cannot be attached to an MP4 data track");
        } catch (const std::invalid_argument&) {
        }
    }
#endif
    {
        auto file = std::make_shared<utils::MemoryFile>();
        CreateOptions options;
        options.spec.columns.emplace("annotations", DataType::Object);
        auto writer = test::create_dataset(file, std::move(options));
        writer->write(Timestamp{0, 25}, Row{{"annotations", annotation("car", 90)}}).get();
        writer->close().get();

        OpenOptions invalid;
        invalid.column_options["annotations"].decoder = "json";
        invalid.column_options["annotations"].decoder_options = {{"unsupported", "1"}};
        try {
            (void)test::open_dataset(file, std::move(invalid));
            assert(false && "JSON decoder must reject unsupported options");
        } catch (const std::invalid_argument&) {
        }
    }
}

} // namespace

void test_main(int, char**) {
    verify_encoder_selection();
    verify_round_trip(false);
#ifdef MPDS_TEST_GSTREAMER_IMAGE
    verify_round_trip(true);
#endif
}
