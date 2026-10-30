#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mpds;

namespace {
template <class Fn> void rejects(Fn&& fn) {
    bool raised = false;
    try {
        fn();
    } catch (const std::exception&) {
        raised = true;
    }
    assert(raised);
}

std::vector<std::uint8_t> as_vec(const Tensor& t) {
    auto s = t.contiguous_bytes();
    return {s.begin(), s.end()};
}
} // namespace

int main() {
    // Buffer copies and slices retain their allocation, never duplicate it.
    auto packet = Buffer::from_vector({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    assert(packet.size() == 12 && packet.bytes()[5] == 5);
    auto part = packet.slice(3, 6);
    assert(part.data() == packet.data() + 3 && part.owner() == packet.owner());
    assert(part.bytes()[5] == 8);
    rejects([&] { packet.slice(12, 1); });
    rejects([&] { packet.slice(SIZE_MAX, 1); });
    rejects([] { Buffer::wrap({}, reinterpret_cast<const void*>(0x1234), 1); });
    auto lifetime = [&] {
        auto temp = Buffer::from_vector({4, 5, 6});
        return temp.slice(1, 2);
    }();
    assert(lifetime.bytes().size() == 2);
    assert(lifetime.bytes()[0] == 5 && lifetime.bytes()[1] == 6);

    // C order, offset/stride views and cloning do not alias accidentally.
    Tensor a(packet, "|u1", {3, 4});
    assert(a.numel() == 12 && a.nbytes() == 12 && a.is_contiguous());
    assert(a.data() == packet.data() && a.storage().owner() == packet.owner());
    Tensor shallow = a;
    assert(shallow.data() == a.data() && shallow.storage().owner() == a.storage().owner());
    auto row = a.select(0, 1);
    assert(row.shape() == (std::vector<std::size_t>{4}) && row.data() == packet.data() + 4);
    assert(as_vec(row) == (std::vector<std::uint8_t>{4, 5, 6, 7}));
    auto dims = std::array<std::size_t, 2>{1, 0};
    auto transposed = a.transpose(dims);
    assert(!transposed.is_contiguous());
    assert(transposed.strides() == (std::vector<std::ptrdiff_t>{1, 4}));
    assert(as_vec(transposed.clone()) ==
           (std::vector<std::uint8_t>{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11}));
    assert(transposed.clone() == transposed);
    assert(transposed.storage().owner() == a.storage().owner());
    assert(transposed.clone().storage().owner() != a.storage().owner());
    rejects([&] { transposed.contiguous_bytes(); });
    rejects([&] { a.select(2, 0); });
    rejects([&] { a.select(0, 3); });
    rejects([&] { a.transpose(std::array<std::size_t, 2>{0, 0}); });

    Tensor backwards(packet, "|u1", {4}, std::vector<std::ptrdiff_t>{-1}, 3);
    assert(as_vec(backwards.clone()) == (std::vector<std::uint8_t>{3, 2, 1, 0}));
    assert(backwards.select(0, 2).data() == packet.data() + 1);
    Tensor broadcast(packet, "|u1", {3}, std::vector<std::ptrdiff_t>{0}, 1);
    assert(as_vec(broadcast.clone()) == (std::vector<std::uint8_t>{1, 1, 1}));
    rejects([&] { Tensor(packet, "|u1", {4}, std::vector<std::ptrdiff_t>{-1}, 2); });
    rejects([&] { Tensor(packet, "|u1", {3}, std::vector<std::ptrdiff_t>{10}, 0); });
    rejects([&] { Tensor(packet, "|u1", {3}, std::vector<std::ptrdiff_t>{1, 2}, 0); });
    rejects([&] { Tensor(packet, "|u1", {3}, std::vector<std::ptrdiff_t>{1}, 13); });
    rejects([&] { Tensor(packet, "|u1", {SIZE_MAX, 2}); });
    rejects([&] { Tensor("|u1", {4}, {1, 2, 3}); });
    rejects([&] { Tensor("|O8", {1}, std::vector<std::uint8_t>(8)); });
    rejects([&] { Tensor("<b2", {1}, std::vector<std::uint8_t>(2)); });

    Tensor scalar("<f4", {}, std::vector<std::uint8_t>{0, 0, 0, 0});
    assert(scalar.numel() == 1 && scalar.nbytes() == 4 && scalar.shape().empty());
    Tensor empty("|b1", {0, 99}, std::vector<std::uint8_t>{});
    assert(empty.numel() == 0 && empty.nbytes() == 0 && empty.is_contiguous());
    assert(as_vec(empty.clone()).empty());
    Tensor unicode("<U3", {1}, std::vector<std::uint8_t>(12));
    assert(unicode.itemsize() == 12 && unicode.nbytes() == 12);
    Tensor bytes16(">u2", {2}, std::vector<std::uint8_t>{0, 1, 0, 2});
    assert(bytes16.itemsize() == 2 && bytes16.numel() == 2);

    // Packed gray / RGB / RGBA, including padded row strides.
    auto pixels = Buffer::from_vector(std::vector<std::uint8_t>(16, 7));
    Tensor padded(pixels, "|u1", {2, 2, 3}, std::vector<std::ptrdiff_t>{8, 3, 1});
    Image rgb(2, 2, PixelFormat::RGB, {padded});
    assert(rgb.is_packed() && &rgb.packed_tensor() == &rgb.planes()[0]);
    assert(rgb.packed_tensor().storage().owner() == pixels.owner());
    assert(rgb == Image(rgb));
    assert(Image(2, 2, PixelFormat::Gray, {Tensor("<u2", {2, 2, 1}, std::vector<std::uint8_t>(8))})
               .is_packed());
    rejects([&] {
        Image(2, 2, PixelFormat::RGB, {Tensor("|u1", {2, 2, 1}, std::vector<std::uint8_t>(4))});
    });
    rejects([&] {
        Image(2, 2, PixelFormat::Gray, {Tensor("|i1", {2, 2, 1}, std::vector<std::uint8_t>(4))});
    });
    rejects([&] { Image(0, 2, PixelFormat::RGB, {padded}); });

    // Odd NV12 dimensions, separate UV plane with codec-style row padding,
    // and both planes backed by the same decoded frame allocation.
    auto frame = Buffer::from_vector(std::vector<std::uint8_t>(40, 99));
    Tensor y(frame, "|u1", {3, 5}, std::vector<std::ptrdiff_t>{8, 1}, 0);
    Tensor uv(frame, "|u1", {2, 3, 2}, std::vector<std::ptrdiff_t>{8, 2, 1}, 24);
    Image nv12(5, 3, PixelFormat::NV12, {y, uv});
    assert(!nv12.is_packed() && nv12.planes().size() == 2);
    assert(nv12.planes()[0].storage().owner() == nv12.planes()[1].storage().owner());
    rejects([&] { nv12.packed_tensor(); });
    rejects([&] { Image(5, 3, PixelFormat::NV12, {y, y}); });
    assert(Image(5, 3, PixelFormat::YUV420P,
                 {y, Tensor("|u1", {2, 3}, std::vector<std::uint8_t>(6)),
                  Tensor("|u1", {2, 3}, std::vector<std::uint8_t>(6))})
               .planes()
               .size() == 3);
    rejects([&] { Image(5, 3, PixelFormat::YUV420P, {y, uv, uv}); });
    rejects([&] {
        Image(5, 3, PixelFormat::YUV420P,
              {y, Tensor("<u2", {2, 3}, std::vector<std::uint8_t>(12)),
               Tensor("|u1", {2, 3}, std::vector<std::uint8_t>(6))});
    });

    // Device buffers must not expose host pointers or silently copy to CPU.
    auto gpu_owner = std::make_shared<int>(1);
    auto gpu =
        Buffer::wrap(gpu_owner, reinterpret_cast<const void*>(0x1000), 128, {DeviceType::CUDA, 0});
    Tensor gpu_array(gpu, "|u1", {2, 4});
    assert(gpu_array.device().type == DeviceType::CUDA);
    rejects([&] { gpu.bytes(); });
    rejects([&] { gpu_array.data(); });
    rejects([&] { gpu_array.clone(); });
    rejects([&] { gpu.slice(0, 4); });
}
