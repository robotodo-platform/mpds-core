#include "../src/codecs/av_webcodecs/decode_order_clock.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/utils.hpp"
#include <cassert>
#include <functional>
#include <stdexcept>

static mpds::utils::Fraction N(std::int64_t v) {
    return mpds::utils::Fraction::nanoseconds(v);
}

int main() {
    // Raw-video transport uses the existing owning Image/Tensor datatypes,
    // not a second codec-specific shape/stride or pixel-format structure.
    const mpds::av::Bytes odd_i420 = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 21, 22, 23, 24,
    };
    auto decoded = mpds::av::image_from_i420(3, 3, odd_i420);
    assert(decoded.format() == mpds::PixelFormat::YUV420P);
    assert(decoded.width() == 3 && decoded.height() == 3);
    assert(mpds::av::pack_i420(decoded) == odd_i420);
    auto survivor = decoded;
    decoded = mpds::av::image_from_i420(3, 3, odd_i420);
    assert(mpds::av::pack_i420(survivor) == odd_i420);
    const auto padding = mpds::Buffer::from_vector({
        1,  2, 3, 0,  0,  4, 5, 6,  0,  0, 7, 8,  9,  0, 0, 11,
        12, 0, 0, 13, 14, 0, 0, 21, 22, 0, 0, 23, 24, 0, 0,
    });
    auto y = mpds::Tensor(padding, "|u1", {3, 3}, {5, 1}, 0);
    auto u = mpds::Tensor(padding, "|u1", {2, 2}, {4, 1}, 15);
    auto v = mpds::Tensor(padding, "|u1", {2, 2}, {4, 1}, 23);
    assert(mpds::av::pack_i420(mpds::Image(3, 3, mpds::PixelFormat::YUV420P, {y, u, v})) ==
           odd_i420);
    // Non-planar NV12 with padded UV rows must be converted without changing
    // pixel identity or requiring tightly packed source planes.
    auto uv_storage = mpds::Buffer::from_vector({11, 21, 12, 22, 0, 0, 13, 23, 14, 24, 0, 0});
    auto nv12uv = mpds::Tensor(uv_storage, "|u1", {2, 2, 2}, {6, 2, 1});
    assert(mpds::av::pack_i420(mpds::Image(3, 3, mpds::PixelFormat::NV12, {y, nv12uv})) ==
           odd_i420);
    bool raw_image_rejected = false;
    try {
        (void)mpds::av::pack_i420(mpds::Image(
            3, 3, mpds::PixelFormat::RGB, {mpds::Tensor("|u1", {3, 3, 3}, mpds::av::Bytes(27))}));
    } catch (const std::invalid_argument&) {
        raw_image_rejected = true;
    }
    assert(raw_image_rejected);
    raw_image_rejected = false;
    try {
        (void)mpds::av::image_from_i420(3, 3, {0, 1});
    } catch (const std::invalid_argument&) {
        raw_image_rejected = true;
    }
    assert(raw_image_rejected);
    // The WebCodecs API exposes PTS only. Each access unit in decode-order
    // output receives the next presentation-order input timestamp as its
    // decoding timestamp. This preserves VFR intervals and produces the
    // signed CTS offsets required for reordered B pictures in MP4.
    mpds::av::detail::DecodeOrderTimestampAssigner clock;
    for (auto pts : {0, 17, 60, 101})
        clock.submit(mpds::utils::Fraction(pts, 1000));
    for (auto dts : {0, 17, 60, 101})
        assert(clock.next_dts() == mpds::utils::Fraction(dts, 1000));
    clock.finish();
    clock.reset();
    for (auto pts : {0, 40, 80, 120})
        clock.submit(mpds::utils::Fraction(pts, 1000));
    // Encoded decode order: I(0), P(120), B(40), B(80).
    for (auto [pts, expected_dts] :
         {std::pair{0, 0}, std::pair{120, 40}, std::pair{40, 80}, std::pair{80, 120}}) {
        const auto dts = clock.next_dts();
        assert(dts == mpds::utils::Fraction(expected_dts, 1000));
        assert(mpds::utils::Fraction(pts, 1000) - dts ==
               mpds::utils::Fraction(pts - expected_dts, 1000));
    }
    clock.finish();
    clock.reset();
    clock.submit(mpds::utils::Fraction(1, 1000));
    bool missing_packet = false;
    try {
        clock.finish();
    } catch (const std::runtime_error&) {
        missing_packet = true;
    }
    assert(missing_packet);
    clock.reset();
    bool unexpected_packet = false;
    try {
        (void)clock.next_dts();
    } catch (const std::runtime_error&) {
        unexpected_packet = true;
    }
    assert(unexpected_packet);
    // Identical NAL packet categories can still use different length-field sizes.
    mpds::av::CodecParameters source{mpds::av::CodecId::H264,
                                     {1, 100, 0, 42, 0xff},
                                     mpds::av::BitstreamFormat::LengthPrefixedNAL};
    auto target = source;
    target.extradata[4] = 0xfd; // 2-byte NAL lengths instead of 4-byte
    const mpds::av::Bytes four_bytes{0, 0, 0, 2, 0x65, 0x88, 0, 0, 0, 1, 0x09};
    const mpds::av::Bytes two_bytes{0, 2, 0x65, 0x88, 0, 1, 0x09};
    assert(mpds::av::convert_codec_packet(source, target, four_bytes) == two_bytes);
    assert(mpds::av::convert_codec_packet(target, source, two_bytes) == four_bytes);
    bool bad_length = false;
    try {
        mpds::av::convert_codec_packet(source, target, mpds::av::Bytes{0, 0, 0, 3, 0x65});
    } catch (const std::invalid_argument&) {
        bad_length = true;
    }
    assert(bad_length);
    auto owned = four_bytes;
    const auto* original_ptr = owned.data();
    auto reused = mpds::av::convert_codec_packet(source, source, std::move(owned));
    assert(reused == four_bytes && reused.data() == original_ptr);
}
