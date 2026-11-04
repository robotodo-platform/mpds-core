#include "../src/codecs/av_webcodecs/decode_order_clock.hpp"
#include "mpds/codecs/av_codec.hpp"
#include <cassert>
#include <functional>
#include <stdexcept>

static mpds::utils::Fraction N(std::int64_t v) {
    return mpds::utils::Fraction::nanoseconds(v);
}

int main() {
    // Image is a canonical logical representation; the codec owns all native
    // pixel layouts. Shallow copies retain the original allocation.
    auto pixels = mpds::Buffer::from_vector(mpds::av::Bytes(27, 42));
    mpds::TensorImage decoded(3, 3, mpds::PixelFormat::RGB, pixels);
    assert(decoded.width() == 3 && decoded.height() == 3);
    assert(decoded.pixel_format() == mpds::PixelFormat::RGB);
    auto survivor = decoded;
    decoded = mpds::TensorImage(3, 3, mpds::PixelFormat::RGB,
                          mpds::Buffer::from_vector(mpds::av::Bytes(27, 7)));
    assert(survivor.buffer().owner() == pixels.owner());
    assert(survivor.buffer().bytes().front() == 42);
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
}
