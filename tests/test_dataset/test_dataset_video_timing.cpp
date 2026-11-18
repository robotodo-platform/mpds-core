#include "mpds/dataset.hpp"
#include <array>
#include <cassert>
#include <memory>
#include <string>

void test_main(int argc, char** argv) {
    using namespace mpds;
    const std::array<Timestamp, 6> expected{Timestamp{0, 1},  Timestamp{3, 40}, Timestamp{1, 10},
                                            Timestamp{7, 40}, Timestamp{1, 5},  Timestamp{11, 40}};
    OpenOptions options;
    if (argc == 2 && std::string_view(argv[1]) == "--cpu")
        options.column_options["camera"].device = Device{.type = DeviceType::CPU};
    if (argc == 2 && std::string_view(argv[1]) == "--cuda")
        options.column_options["camera"].device = Device{.type = DeviceType::CUDA};
    auto reader = Dataset::open(std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_av1_vfr.mpds.mp4",
                                std::move(options))
                      .get();
    auto samples = reader->read_range();
    std::size_t index = 0;
    while (auto sample = samples.next().get()) {
        assert(index < expected.size());
        assert(sample->timestamp == expected[index++]);
        assert(sample->key == "camera");
        const auto image = std::get<std::shared_ptr<const Image>>(sample->value);
        assert(image->width() == 160 && image->height() == 128);
    }
    assert(index == expected.size());
    const auto row = reader->read(expected[1]).get();
    const auto image = std::get<std::shared_ptr<const Image>>(row.at("camera"));
    assert(image->width() == 160 && image->height() == 128);
    reader->close().get();
}
