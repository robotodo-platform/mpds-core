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
    encoder.close();
    decoder.close();
}
