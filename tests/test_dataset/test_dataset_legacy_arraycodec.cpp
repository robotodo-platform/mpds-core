#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "mpds/datatypes/tensor.hpp"
#include "mpds/utils/io.hpp"

#include <jsoncons/json.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace mpds;

namespace {

using Json = jsoncons::ojson;

Json manifest() {
    const auto filename = std::string(MPDS_FIXTURE_DIR) + "/legacy_arraycodec.json";
    std::ifstream file(filename);
    assert(file.good());
    return Json::parse(std::string(std::istreambuf_iterator<char>{file}, {}));
}

Timestamp timestamp_of(const Json& entry) {
    const auto text = entry.at("time").as<std::string>();
    const auto slash = text.find('/');
    assert(slash != std::string::npos);
    return Timestamp(std::stoll(text.substr(0, slash)),
                     std::stoll(text.substr(slash + 1)));
}

std::string checksum(const Tensor& tensor, const Json& expected) {
    const auto& view = tensor.view();
    assert(view.device.device_type == kDLCPU && view.dtype.lanes == 1);
    const auto& shape = expected.at("shape");
    assert(view.ndim == static_cast<int>(shape.size()));
    std::size_t count = 1;
    for (int axis = 0; axis < view.ndim; ++axis) {
        const auto dim = shape.at(axis).as<std::size_t>();
        assert(view.shape[axis] == static_cast<std::int64_t>(dim));
        count *= dim;
    }
    // The v1 payload uses NumPy dtype strings; the native Tensor is host endian.
    const auto kind = expected.at("dtype").as<std::string>();
    if (kind == ">i2") {
        assert(view.dtype.code == kDLInt && view.dtype.bits == 16);
    } else if (kind == "<f4") {
        assert(view.dtype.code == kDLFloat && view.dtype.bits == 32);
    } else if (kind == "|u1") {
        assert(view.dtype.code == kDLUInt && view.dtype.bits == 8);
    } else if (kind == "|b1") {
        assert(view.dtype.code == kDLBool && view.dtype.bits == 8);
    } else {
        assert(false && "unexpected fixture dtype");
    }
    const auto size = count * (view.dtype.bits / 8);
    const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= data[index];
        hash *= 0x100000001B3ULL;
    }
    char result[17]{};
    constexpr char hex[] = "0123456789abcdef";
    for (int index = 15; index >= 0; --index) {
        result[index] = hex[hash & 0xf];
        hash >>= 4;
    }
    return result;
}

void check_video(const Value& value, std::size_t frame_number) {
    const auto& image = std::get<std::shared_ptr<const Image>>(value);
    assert(image);
    assert(image->width() == 64 && image->height() == 64);
    assert(image->pixel_format() == PixelFormat::RGB24);
    const auto tensor = image->tensor();
    const auto& view = tensor.view();
    assert(view.device.device_type == kDLCPU);
    assert(view.ndim == 3 && view.shape[2] == 3);
    // Random noise is not a constant/color-bar test pattern; verify genuine
    // spatial variation, plus the frame-dependent patch in each source frame.
    const auto* pixels = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    const auto row = static_cast<std::size_t>(view.strides[0]);
    const auto col = static_cast<std::size_t>(view.strides[1]);
    std::size_t patch_sum = 0;
    std::uint8_t lowest = 255, highest = 0;
    for (std::size_t y = 0; y < 64; ++y) {
        for (std::size_t x = 0; x < 64; ++x) {
            const auto pixel = pixels[y * row + x * col];
            lowest = std::min(lowest, pixel);
            highest = std::max(highest, pixel);
            if (y >= 10 && y < 22 && x >= 10 && x < 22)
                patch_sum += pixel;
        }
    }
    assert(highest - lowest > 140);
    const double patch_mean = static_cast<double>(patch_sum) / (12 * 12);
    assert(std::abs(patch_mean - static_cast<double>(15 + 22 * frame_number)) < 32);
}

} // namespace

void test_main(int, char**) {
    const auto path = std::string(MPDS_FIXTURE_DIR) + "/legacy_arraycodec.mpds.mp4";
    const auto expected = manifest();
    container::MP4Container mp4(std::make_shared<utils::DiskFile>(path));
    const auto tracks = mp4.tracks();
    assert(tracks.size() == 6);
    assert(tracks[0].kind == container::TrackKind::Data);
    assert(tracks[1].kind == container::TrackKind::Video);
    for (std::size_t track : {2u, 3u, 4u, 5u})
        assert(tracks[track].kind == container::TrackKind::Data);
    assert(tracks[0].timescale == 1500);
    assert(tracks[2].timescale == 300);
    assert(tracks[3].timescale == 600);
    assert(tracks[4].timescale == 1000);
    assert(tracks[5].timescale == 750);
    for (std::size_t track : {0u, 3u, 4u, 5u})
        assert(mp4.count_samples(track) == 7);
    assert(mp4.count_samples(1) == 8);
    assert(mp4.count_samples(2) == 5);
    // Real v1 FFmpeg bin_data descriptions are not native MPDS urim entries.
    // The legacy resolver supplies the DataConfig override for these tracks.
    assert(!mp4.read(0, 0).config);
    assert(!mp4.read(2, 0).config);
    bool reordered_video = false;
    std::optional<Timestamp> previous_video_pts;
    for (std::size_t index = 0; index < 8; ++index) {
        auto sample = mp4.read(1, index);
        assert(sample.packet && sample.packet->decode_timestamp);
        if (previous_video_pts && sample.packet->timestamp < *previous_video_pts)
            reordered_video = true;
        previous_video_pts = sample.packet->timestamp;
    }
    assert(reordered_video); // Fixture must contain real out-of-order B frames.

    auto reader = Dataset::open(path).get();
    const auto& spec = reader->spec().columns;
    assert(spec.size() == 6);
    assert(spec.at("signed_be") ==
           DType(TensorSpec{.shape = {7, 5}, .dtype = DataType::Int16}));
    assert(spec.at("bytes") ==
           DType(TensorSpec{.shape = {5, 5}, .dtype = DataType::UInt8}));
    assert(spec.at("floats") ==
           DType(TensorSpec{.shape = {4, 9}, .dtype = DataType::Float32}));
    assert(spec.at("mask") ==
           DType(TensorSpec{.shape = {6, 7}, .dtype = DataType::Bool}));
    assert(spec.at("annotations") == DType{DataType::Object});
    const auto& image = std::get<ImageSpec>(spec.at("camera"));
    assert(image.pixel_format == PixelFormat::RGB24);

    std::size_t count = 0;
    for (const auto& [name, samples] : expected.at("samples").object_range()) {
        const std::string column(name);
        const std::array<std::string, 1> only{column};
        std::size_t index = 0;
        for (const auto& sample : samples.array_range()) {
            const auto time = timestamp_of(sample);
            const auto result = reader->read(time, std::span<const std::string>(only)).get();
            assert(result.size() == 1 && result.contains(column));
            if (column == "camera") {
                check_video(result.at(column), index);
            } else if (column == "annotations") {
                assert(std::get<Object>(result.at(column)) == sample.at("json"));
            } else {
                assert(checksum(std::get<Tensor>(result.at(column)), sample) ==
                       sample.at("fnv64").as<std::string>());
            }
            ++index;
            ++count;
        }
    }
    assert(count == 41);

    // Sparse columns must not synthesize samples at other column timestamps.
    assert(reader->read(Timestamp{11, 300}).get().empty());
    const auto exact = reader->read(Timestamp{13, 1500}).get();
    assert(exact.contains("signed_be") && exact.size() == 1);
    const auto previous = reader->read(Timestamp{15, 1500}, {}, ReadMode::Previous).get();
    assert(previous.contains("signed_be") && previous.contains("floats"));

    // One global traversal includes every physical sample exactly once.
    std::size_t traversed = 0;
    auto range = reader->read_range();
    while (auto sample = range.next().get()) {
        assert(expected.at("samples").contains(sample->column));
        ++traversed;
    }
    assert(traversed == count);
    reader->close().get();
}
