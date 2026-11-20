// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"
#include <cassert>
#include <memory>
#include <vector>

// Run with MPDS_TEST_NVIDIA=ON on a system with an AV1 hardware encoder.
// Validate an encoded and decoded Dataset round-trip rather than the sample
// description's implementation details.
void test_main(int, char**) {
    using namespace mpds;
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions options;
    options.spec.v2().columns.emplace(
        "camera",
        ImageSpec{.shape = std::vector<std::size_t>{180, 320, 3}, .format = ImageFormat::RGB24});
    options.column_options["camera"].encoder = "av1";
    options.column_options["camera"].encoder_options = {{"framerate", "25/1"}};
    options.default_device = Device{DeviceType::CUDA};

    auto writer = Dataset::create(file, std::move(options)).get();
    for (int i = 0; i < 8; ++i) {
        auto pixels = Bytes(180 * 320 * 3, static_cast<std::uint8_t>(32 + i * 16));
        std::shared_ptr<const Image> frame = std::make_shared<TensorImage>(
            320, 180, ImageFormat::RGB24, Buffer::from_vector(std::move(pixels)));
        writer->write(Timestamp(i, 25), {{"camera", std::move(frame)}}).get();
    }
    writer->close().get();

    auto reader = Dataset::open(file).get();
    assert(reader->count().at("camera") == 8);
    const auto range = reader->get_coord_range().at("camera");
    assert(range.first == Timestamp(0, 25));
    assert(range.second == Timestamp(7, 25));
    for (int i : {0, 3, 7}) {
        auto row = reader->read(Timestamp(i, 25)).get();
        const auto image = std::get<std::shared_ptr<const Image>>(row.at("camera"));
        assert(image && image->width() == 320 && image->height() == 180);
    }
    reader->close().get();
}
