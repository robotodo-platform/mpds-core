// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/datatypes/tensor.hpp"

#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>

using namespace mpds;

void test_main(int, char**) {
    const TensorDType u8{TensorDTypeCode::UInt, 8, 1};
    auto tensor = Tensor::from_buffer(Buffer::from_vector({0, 1, 2, 3, 4, 5}), u8, {2, 3});

    codecs::ArrayCodecEncoder encoder;
    codecs::ArrayCodecDecoder decoder;
    encoder.configure();
    encoder.encode({.value = tensor,
                    .timestamp = utils::Fraction(0, 1),
                    .duration = utils::Fraction(1, 1)});
    encoder.flush().get();
    auto encoded = encoder.try_receive();
    assert(encoded && encoded->config && encoded->packet);
    const auto valid_payload = encoded->packet->data;
    assert(!valid_payload.empty());

    decoder.decode({.config = encoded->config});
    const auto rejects_payload = [&](Bytes payload) {
        bool rejected = false;
        try {
            decoder.decode({.packet = Packet{.data = std::move(payload)}});
        } catch (const std::invalid_argument&) {
            rejected = true;
        } catch (const std::overflow_error&) {
            rejected = true;
        }
        assert(rejected);
        assert(!decoder.try_receive());
    };

    auto empty = valid_payload;
    empty.clear();
    rejects_payload(std::move(empty));
    auto invalid_marker = valid_payload;
    invalid_marker.front() = 0xc1; // Reserved MessagePack marker.
    rejects_payload(std::move(invalid_marker));
    auto truncated = valid_payload;
    truncated.pop_back();
    rejects_payload(std::move(truncated));
    auto trailing = valid_payload;
    trailing.push_back(0);
    rejects_payload(std::move(trailing));

    decoder.decode({.packet = encoded->packet});
    decoder.flush().get();
    const auto decoded = decoder.try_receive();
    assert(decoded);
    const auto output = std::get<std::shared_ptr<const Tensor>>(decoded->value);
    assert(output->shape().size() == tensor->shape().size());
    assert(std::equal(output->shape().begin(), output->shape().end(), tensor->shape().begin()));
    assert(output->dtype() == tensor->dtype());
    assert(output->to_buffer() == tensor->to_buffer());
    assert(!decoder.try_receive());

    encoder.close();
    decoder.close();
}
