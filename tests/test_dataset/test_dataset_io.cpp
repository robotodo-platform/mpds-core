// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/utils/io.hpp"

#include <array>
#include <cassert>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

using namespace mpds;
using namespace mpds::test;

namespace {

template <typename Function> void rejects(Function&& action) {
    bool thrown = false;
    try {
        action();
    } catch (const std::exception&) {
        thrown = true;
    }
    assert(thrown);
}

} // namespace

void test_main(int argc, char** argv) {
    assert(argc == 2);

    const std::filesystem::path output(argv[1]);
    const auto missing = output.parent_path() / "mpds-io-nonexistent.mp4";
    std::filesystem::remove(missing);

    rejects([&] { Dataset::open(missing).get(); });
    rejects([&] { Dataset::open(std::shared_ptr<utils::FileIO>{}).get(); });
    rejects([&] {
        Dataset::create(std::shared_ptr<utils::FileIO>{}, {.spec = video_schema({"video"})}).get();
    });

    // User-provided FileIO is used unchanged, with no MP4Container exposure.
    auto memory = std::make_shared<utils::MemoryFile>();
    const Timestamp stamp(3, 25);

    {
        auto options = video_create_options();
        options.column_options["video"].time_base = Timestamp(1, 25);
        options.spec = video_schema({"video"});
        auto dataset = create_dataset(memory, std::move(options));
        dataset->write(stamp, {{"video", video_frame(42)}}).get();
        dataset->close().get();
    }

    {
        auto dataset = open_dataset(memory);
        assert(dataset->spec().v2().columns.size() == 1);
        assert(std::abs(int(pixel(dataset->read(stamp).get().at("video"))) - 42) <= 3);
        assert(dataset->read(Timestamp(4, 25)).get().empty());
        dataset->close().get();
    }

    // Disk-backed FileIO supports random-offset access, size, truncation
    // and read-only reopening without truncating an existing file.
    {
        utils::DiskFile file(output, utils::DiskFile::Mode::Create);
        const std::array<std::uint8_t, 4> data{1, 2, 3, 4};
        file.write_at(0, data);
        file.write_at(2, std::span<const std::uint8_t>(data).first(2));
        assert(file.size() == 4);

        std::array<std::uint8_t, 4> read{};
        assert(file.read_at(0, read) == 4);
        assert((read == std::array<std::uint8_t, 4>{1, 2, 1, 2}));

        file.truncate(3);
        assert(file.size() == 3);
        file.flush();
    }

    {
        utils::DiskFile file(output);
        assert(file.size() == 3);

        std::array<std::uint8_t, 8> read{};
        assert(file.read_at(0, read) == 3);
        assert(file.read_at(3, read) == 0);

        const std::array<std::uint8_t, 1> byte{42};
        rejects([&] { file.write_at(0, byte); });
        rejects([&] { file.truncate(0); });
    }
}
