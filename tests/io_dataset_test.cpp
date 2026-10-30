#include "mpds/dataset.hpp"
#include "mpds/utils/io.hpp"

#include <array>
#include <cassert>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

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

mpds::Metadata schema() {
    jsoncons::ojson document(jsoncons::json_object_arg);
    document["features"]["message"]["type"] = "text/plain";
    document["features"]["message"]["time_base"] = "1/1000";

    return mpds::Metadata(std::move(document));
}

} // namespace

int main(int argc, char** argv) {
    assert(argc == 2);

    const std::filesystem::path output(argv[1]);
    const auto missing = output.parent_path() / "mpds-io-nonexistent.mp4";
    std::filesystem::remove(missing);

    rejects([&] { (void)mpds::Dataset::open(missing); });
    rejects([&] { (void)mpds::Dataset::open(std::shared_ptr<mpds::utils::FileIO>{}); });
    rejects([&] { (void)mpds::Dataset::create(std::shared_ptr<mpds::utils::FileIO>{}, schema()); });

    // User-provided FileIO is used unchanged, with no MP4Container exposure.
    auto memory = std::make_shared<mpds::utils::MemoryFile>();
    const mpds::Timestamp stamp(3, 1000);
    const mpds::Bytes message{'H', 'e', 'l', 'l', 'o'};

    {
        auto dataset = mpds::Dataset::create(memory, schema());
        dataset->write(stamp, {{"message", message}}).get();
        dataset->close().get();
    }

    {
        auto dataset = mpds::Dataset::open(memory);
        assert(dataset->features().size() == 1);
        assert(std::get<mpds::Bytes>(dataset->read(stamp).get().at("message")) == message);
        assert(dataset->read(mpds::Timestamp(4, 1000)).get().empty());
        dataset->close().get();
    }

    // Disk-backed FileIO supports random-offset access, size, truncation
    // and read-only reopening without truncating an existing file.
    {
        mpds::utils::DiskFile file(output, mpds::utils::DiskFile::Mode::Create);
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
        mpds::utils::DiskFile file(output);
        assert(file.size() == 3);

        std::array<std::uint8_t, 8> read{};
        assert(file.read_at(0, read) == 3);
        assert(file.read_at(3, read) == 0);

        const std::array<std::uint8_t, 1> byte{42};
        rejects([&] { file.write_at(0, byte); });
        rejects([&] { file.truncate(0); });
    }
}
