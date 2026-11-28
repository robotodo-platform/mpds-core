// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/datatypes/tensor.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <variant>

using namespace mpds;

void test_main(int, char**) {
    struct Example {
        std::shared_ptr<const Tensor> input;
        Bytes expected;
    };

    const DLDataType i16{kDLInt, 16, 1};
    const DLDataType u8{kDLUInt, 8, 1};
    const DLDataType boolean{kDLBool, 8, 1};
    const Bytes values{0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0};
    const std::vector<Example> examples{
        {Tensor::from_buffer(Buffer::from_vector(values), i16, {2, 3}), values},
        {Tensor::from_buffer(Buffer::from_vector({42, 0}), i16, {}), {42, 0}},
        {Tensor::from_buffer(Buffer::from_vector({}), i16, {0, 3}), {}},
        {Tensor::from_buffer(Buffer::from_vector({1, 2, 0xee, 3, 4}), u8, {2, 2},
                             std::vector<std::int64_t>{3, 1}),
         {1, 2, 3, 4}},
        {Tensor::from_buffer(Buffer::from_vector({0, 1, 1, 0}), boolean, {4}), {0, 1, 1, 0}},
        {Tensor::from_buffer(Buffer::from_vector({7}), u8, {3}, std::vector<std::int64_t>{0}),
         {7, 7, 7}},
    };
    codecs::ArrayCodecEncoder encoder;
    codecs::ArrayCodecDecoder decoder;
    for (int session = 0; session < 2; ++session) {
        encoder.configure();
        for (std::size_t i = 0; i < examples.size(); ++i)
            encoder.encode({.value = examples[i].input,
                            .timestamp = utils::Fraction(i, 7),
                            .duration = utils::Fraction(1, 7)});
        encoder.flush().get();
        while (auto encoded = encoder.try_receive())
            decoder.decode(std::move(*encoded));
        decoder.flush().get();
        for (std::size_t i = 0; i < examples.size(); ++i) {
            const auto decoded = decoder.try_receive();
            assert(decoded && decoded->timestamp == utils::Fraction(i, 7));
            assert(decoded->duration == utils::Fraction(1, 7));
            const auto output = std::get<std::shared_ptr<const Tensor>>(decoded->value);
            const auto& expected = examples[i];
            assert(std::vector<std::int64_t>(output->shape().begin(), output->shape().end()) ==
                   std::vector<std::int64_t>(expected.input->shape().begin(),
                                             expected.input->shape().end()));
            assert(output->dtype().code == expected.input->dtype().code);
            assert(output->dtype().bits == expected.input->dtype().bits);
            assert(output->dtype().lanes == expected.input->dtype().lanes);
            if (!expected.expected.empty()) {
                const auto& view = output->view();
                const auto* bytes = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
                assert(Bytes(bytes, bytes + expected.expected.size()) == expected.expected);
            }
        }
        assert(!decoder.try_receive());
        encoder.reset();
        decoder.reset();
    }
    encoder.configure();
    encoder.encode({.value = examples.front().input, .timestamp = utils::Fraction(0, 1)});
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
    const auto recovered = decoder.try_receive();
    assert(recovered);
    const auto& view = std::get<std::shared_ptr<const Tensor>>(recovered->value)->view();
    const auto* bytes = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    assert(Bytes(bytes, bytes + examples.front().expected.size()) == examples.front().expected);

    // Independent MessagePack representation: ["|u1", [2], bin(0x00, 0xff)].
    encoder.encode({.value = Tensor::from_buffer(Buffer::from_vector({0, 255}), u8, {2}),
                    .timestamp = utils::Fraction(1, 1)});
    auto sample = encoder.try_receive();
    const Bytes message{0x93, 0xa3, '|', 'u', '1', 0x91, 0x02, 0xc4, 0x02, 0x00, 0xff};
    assert(sample && sample->packet && sample->packet->data == message);
    sample->packet->data = message;
    decoder.decode(std::move(*sample));
    const auto independent = decoder.try_receive();
    assert(independent);
    const auto tensor = std::get<std::shared_ptr<const Tensor>>(independent->value);
    assert(tensor->shape().size() == 1 && tensor->shape()[0] == 2);
    const auto& independent_view = tensor->view();
    const auto* independent_bytes =
        static_cast<const std::uint8_t*>(independent_view.data) + independent_view.byte_offset;
    assert(independent_bytes[0] == 0 && independent_bytes[1] == 255);

    const std::vector<Bytes> invalid_messages{
        {0x93, 0xa3, '|', 'u', '1', 0x91, 0x02, 0xc4, 0x02, 0x00, 0xff, 0xc0},
        {0x93, 0xa3, '|', 'u', '1', 0x91, 0xff, 0xc4, 0x00},
        {0x93, 0xa3, '|', 'u', '1', 0x91, 0x03, 0xc4, 0x02, 0x00, 0xff},
        {0x93, 0xa3, '|', 'u', '1', 0x91, 0x02, 0x92, 0x00, 0x01},
    };
    for (const auto& invalid : invalid_messages) {
        try {
            decoder.decode({.packet = Packet{.data = invalid}});
            assert(false);
        } catch (const std::invalid_argument&) {
        }
        assert(!decoder.try_receive());
    }
    encoder.close();
    decoder.close();
}
