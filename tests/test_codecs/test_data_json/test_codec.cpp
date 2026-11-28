// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_json.hpp"

#include <array>
#include <cassert>
#include <stdexcept>

using namespace mpds;

void test_main(int, char**) {
    const std::array<Object, 4> values{
        Object::parse(R"({"label":"car","unicode":"帧 / π","optional":null})"),
        Object::parse(R"([true,42,"tail"])"),
        Object::parse("null"),
        Object::parse(R"({"z":18446744073709551615,"a":-9223372036854775808})"),
    };
    assert(values.back().dump() == R"({"z":18446744073709551615,"a":-9223372036854775808})");
    codecs::JsonEncoder encoder;
    codecs::JsonDecoder decoder;
    try {
        encoder.encode({.value = values[0], .timestamp = utils::Fraction(0, 1)});
        assert(false);
    } catch (const std::logic_error&) {
    }
    for (int session = 0; session < 2; ++session) {
        encoder.configure();
        for (std::size_t i = 0; i < values.size(); ++i)
            encoder.encode({.value = values[i],
                            .timestamp = utils::Fraction(i, 7),
                            .duration = utils::Fraction(1, 7)});
        encoder.flush().get();
        while (auto encoded = encoder.try_receive())
            decoder.decode(std::move(*encoded));
        decoder.flush().get();
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto decoded = decoder.try_receive();
            assert(decoded && decoded->timestamp == utils::Fraction(i, 7));
            assert(decoded->duration == utils::Fraction(1, 7));
            assert(std::get<Object>(decoded->value) == values[i]);
        }
        assert(!decoder.try_receive());
        encoder.reset();
        decoder.reset();
    }
    encoder.configure();
    encoder.encode({.value = values[0], .timestamp = utils::Fraction(0, 1)});
    auto encoded = encoder.try_receive();
    auto malformed = *encoded;
    malformed.packet->data.pop_back();
    try {
        decoder.decode(std::move(malformed));
        assert(false);
    } catch (const std::invalid_argument&) {
    }
    assert(!decoder.try_receive());
    decoder.decode(std::move(*encoded));
    assert(std::get<Object>(decoder.try_receive()->value) == values[0]);
    encoder.close();
    decoder.close();
}
