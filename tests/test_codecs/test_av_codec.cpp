#include "../../src/codecs/av_webcodecs/decode_order_clock.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/data_codec.hpp"
#include <cassert>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <variant>

static mpds::utils::Fraction N(std::int64_t v) {
    return mpds::utils::Fraction::nanoseconds(v);
}

void test_main(int, char**) {
    // The data codec contract uses the same encoded packet and optional
    // configuration envelope as video; no encoder implementation is needed.
    static_assert(std::is_same_v<mpds::av::Packet, mpds::Packet>);
    static_assert(
        std::is_same_v<mpds::av::VideoSample, mpds::EncodedSample<mpds::av::VideoConfig>>);
    static_assert(
        std::is_same_v<mpds::codecs::DataSample, mpds::EncodedSample<mpds::codecs::DataConfig>>);
    static_assert(std::is_abstract_v<mpds::codecs::DataEncoder>);
    static_assert(std::is_abstract_v<mpds::codecs::DataDecoder>);
    auto data_config =
        mpds::codecs::DataConfig{.codec_uri = "urn:example:format", .codec_privdata = {0x01, 0x02}};
    mpds::codecs::DataSample configured{
        .config = data_config,
        .packet = std::nullopt,
    };
    assert(configured.config == data_config && !configured.packet);
    mpds::codecs::DataSample packet_only{
        .packet =
            mpds::Packet{
                .data = {0x11},
                .timestamp = mpds::utils::Fraction(1, 25),
            },
    };
    assert(!packet_only.config && packet_only.packet->data == mpds::Bytes{0x11});
    mpds::DataValue scalar = mpds::Scalar{3.5};
    mpds::DataValue object = mpds::Object::object();
    assert(std::holds_alternative<mpds::Scalar>(scalar));
    assert(std::holds_alternative<mpds::Object>(object));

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
