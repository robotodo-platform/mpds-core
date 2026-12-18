// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/datatypes/tensor.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

using namespace mpds;

void test_main(int, char**) {
    const TensorDType i16{TensorDTypeCode::Int, 16, 1};
    const TensorDType u8{TensorDTypeCode::UInt, 8, 1};
    const TensorDType boolean{TensorDTypeCode::Bool, 8, 1};
    const TensorDType complex128{TensorDTypeCode::Complex, 128, 1};
    const TensorDType unicode3 = TensorDType::parse("<U3");
    const TensorDType unicode3_be = TensorDType::parse(">U3");
    const TensorDType bytes3 = TensorDType::parse("|S3");
    const TensorDType bytes0 = TensorDType::parse("|S0");
    const TensorDType datetime_ns = TensorDType::parse("<M8[ns]");
    const TensorDType timedelta_ms = TensorDType::parse("<m8[ms]");

    // Inputs are ordinary Tensor values. The codec owns serialization; tests
    // only compare the tensors produced by the decoder with their inputs.
    const std::vector<std::shared_ptr<const Tensor>> tensors{
        Tensor::from_buffer(Buffer::from_vector({0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0}),
                            i16, {2, 3}),
        Tensor::from_buffer(Buffer::from_vector({42, 0}), i16, {}),
        Tensor::from_buffer(Buffer::from_vector({}), i16, {0, 3}),
        Tensor::from_buffer(Buffer::from_vector({1, 2, 0xee, 3, 4}), u8, {2, 2},
                            std::vector<std::int64_t>{3, 1}),
        Tensor::from_buffer(Buffer::from_vector({0, 1, 1, 0}), boolean, {4}),
        Tensor::from_buffer(Buffer::from_vector({1, 2, 3}), u8, {3},
                            std::vector<std::int64_t>{-1}, 2),
        Tensor::from_buffer(Buffer::from_vector({7}), u8, {3},
                            std::vector<std::int64_t>{0}),
        Tensor::from_buffer(Buffer::from_vector(Bytes(16, 0x3f)), complex128, {1}),
        Tensor::from_buffer(Buffer::from_vector(Bytes{'a', 0, 0, 0, 'b', 0, 0, 0, 'c', 0, 0, 0,
                                                      'x', 0, 0, 0, 'y', 0, 0, 0, 'z', 0, 0, 0}),
                            unicode3, {2}),
        Tensor::from_buffer(Buffer::from_vector(Bytes{0, 0, 0, 'a', 0, 0, 0, 'b', 0, 0, 0, 'c'}),
                            unicode3_be, {1}),
        Tensor::from_buffer(Buffer::from_vector(Bytes{'a', 'b', 'c', 'd', 'e', 'f'}), bytes3, {2}),
        Tensor::from_buffer(Buffer::from_vector({}), bytes0, {2}),
        Tensor::from_buffer(Buffer::from_vector(Bytes{1, 2, 3, 4, 5, 6, 7, 8}), datetime_ns, {1}),
        Tensor::from_buffer(Buffer::from_vector(Bytes{8, 7, 6, 5, 4, 3, 2, 1,
                                                      1, 0, 0, 0, 0, 0, 0, 0}),
                            timedelta_ms, {2}),
    };

    codecs::ArrayCodecEncoder encoder;
    codecs::ArrayCodecDecoder decoder;
    for (int session = 0; session < 2; ++session) {
        encoder.configure();
        for (std::size_t i = 0; i < tensors.size(); ++i)
            encoder.encode({.value = tensors[i],
                            .timestamp = utils::Fraction(i, 7),
                            .duration = utils::Fraction(1, 7)});
        encoder.flush().get();
        while (auto encoded = encoder.try_receive())
            decoder.decode(std::move(*encoded));
        decoder.flush().get();

        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto decoded = decoder.try_receive();
            assert(decoded);
            assert(decoded->timestamp == utils::Fraction(i, 7));
            assert(decoded->duration == utils::Fraction(1, 7));
            const auto output = std::get<std::shared_ptr<const Tensor>>(decoded->value);
            assert(output->shape().size() == tensors[i]->shape().size());
            assert(std::equal(output->shape().begin(), output->shape().end(),
                              tensors[i]->shape().begin()));
            assert(output->dtype() == tensors[i]->dtype());

            assert(tensors[i]->to_buffer() == output->to_buffer());
        }
        assert(!decoder.try_receive());
        encoder.reset();
        decoder.reset();
    }

    encoder.close();
    decoder.close();
}
