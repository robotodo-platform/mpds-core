#include "mpds/codecs/data_json.hpp"

#include <cassert>

using namespace mpds;

void test_main(int, char**) {
    const Object original = Object::parse(R"({
        "label": "car",
        "confidence": 0.98,
        "tags": ["road", "vehicle"],
        "unicode": "帧 / π",
        "optional": null
    })");
    const utils::Fraction timestamp{1, 25};

    codecs::JsonEncoder encoder;
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    encoder.configure();
    assert(encoder.state() == codecs::CodecState::Configured);
    encoder.encode({.value = original, .timestamp = timestamp});
    encoder.flush().get();
    const auto encoded = encoder.try_receive();
    assert(encoded && encoded->packet);

    codecs::JsonDecoder decoder;
    assert(decoder.state() == codecs::CodecState::Unconfigured);
    decoder.decode({.config = encoded->config, .packet = encoded->packet});
    assert(decoder.state() == codecs::CodecState::Configured);
    decoder.flush().get();
    const auto decoded = decoder.try_receive();
    assert(decoded);
    assert(decoded->timestamp == timestamp);
    assert(std::get<Object>(decoded->value) == original);

    encoder.reset();
    decoder.reset();
    assert(encoder.state() == codecs::CodecState::Unconfigured);
    assert(decoder.state() == codecs::CodecState::Unconfigured);
    encoder.close();
    decoder.close();
    assert(encoder.state() == codecs::CodecState::Closed);
    assert(decoder.state() == codecs::CodecState::Closed);
}
