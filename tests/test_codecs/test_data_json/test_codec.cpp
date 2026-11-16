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
    encoder.configure();
    encoder.encode({.value = original, .timestamp = timestamp});
    const auto encoded = encoder.try_receive();
    assert(encoded && encoded->packet);

    codecs::JsonDecoder decoder;
    decoder.decode({.config = encoded->config, .packet = encoded->packet});
    const auto decoded = decoder.try_receive();
    assert(decoded);
    assert(decoded->timestamp == timestamp);
    assert(std::get<Object>(decoded->value) == original);
}
