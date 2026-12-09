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
    rejects([&] {
        auto v1 = DatasetSpec::parse(Object::parse(
            R"({"version":"1.1.0","features":{"data":{"type":"application/json","index":0}}})"));
        Dataset::create(missing, {.spec = std::move(v1)}).get();
    });
    assert(!std::filesystem::exists(missing));

    // Filesystem path round-trip via Dataset::create(path) / Dataset::open(path).
    {
        const auto dataset_path = output.parent_path() / "mpds-io-roundtrip.mpds.mp4";
        std::filesystem::remove(dataset_path);
        CreateOptions create;
        create.spec.columns.emplace("sample_object", ScalarSpec{DataType::Object});
        const Object payload = Object::parse(R"({"source":"disk"})");
        {
            auto dataset = Dataset::create(dataset_path, std::move(create)).get();
            dataset->write_sample({{3, 25}, "sample_object", payload}).get();
            dataset->close().get();
        }
        {
            auto dataset = Dataset::open(dataset_path).get();
            assert(std::get<Object>(read_at(*dataset, Timestamp(3, 25)).at("sample_object")) ==
                   payload);
            dataset->close().get();
        }
        std::filesystem::remove(dataset_path);
    }

    // User-provided FileIO is used unchanged, with no MP4Container exposure.
    auto memory = std::make_shared<utils::MemoryFile>();
    const Timestamp stamp(3, 25);

    {
        CreateOptions options;
        options.spec = video_schema({"video"});
        auto dataset = create_dataset(memory, std::move(options));
        dataset->write_sample({stamp, "video", video_frame(42)}).get();
        dataset->close().get();
    }

    {
        auto dataset = open_dataset(memory);
        assert(dataset->spec().columns.size() == 1);
        assert(std::abs(int(pixel(read_at(*dataset, stamp).at("video"))) - 42) <= 3);
        assert(read_at(*dataset, Timestamp(4, 25)).empty());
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
