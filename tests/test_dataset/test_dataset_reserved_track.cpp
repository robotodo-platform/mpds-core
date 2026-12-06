// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <cassert>
#include <cmath>

using namespace mpds;
using namespace mpds::test;

void test_main(int, char**) {
    auto schema = video_schema({"video", "rear"});
    // This column explicitly tests rejection of a mismatched image shape.
    schema.columns.at("rear") =
        ImageSpec{.shape = std::vector<std::size_t>{video_height, video_width},
                  .format = ImageFormat::L};
    CreateOptions options;
    auto file = std::make_shared<utils::MemoryFile>();
    options.spec = schema;
    auto writer = create_dataset(file, std::move(options));

    // Reject an invalid sample before configuring its encoder.
    std::shared_ptr<const Image> wrong = std::make_shared<TensorImage>(
        32, 32, ImageFormat::L, Buffer::from_vector(Bytes(32 * 32, 128)));
    rejects([&] {
        writer->write_sample({{1, 25}, "rear", std::move(wrong)})
            .get();
    });

    // Independent column origins and an invalid sample must not configure another track.
    writer->write_sample({{0, 25}, "rear", video_frame(64)}).get();
    writer->write_sample({{1, 25}, "video", video_frame(96)}).get();
    writer->write_sample({{2, 25}, "rear", video_frame(128)}).get();
    writer->close().get();

    auto reader = open_dataset(file);
    assert((collect_coords(*reader) == std::vector<SampleCoord>{{{0, 25}, "rear"}, {{1, 25}, "video"}, {{2, 25}, "rear"}}));
    check_pixel(read_at(*reader, Timestamp(0, 25)).at("rear"), 64);
    check_pixel(read_at(*reader, Timestamp(1, 25)).at("video"), 96);
    check_pixel(read_at(*reader, Timestamp(2, 25)).at("rear"), 128);
    reader->close().get();

}
