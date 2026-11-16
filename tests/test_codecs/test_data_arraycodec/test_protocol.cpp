#include "mpds/codecs/data_arraycodec.hpp"
#include "mpds/datatypes/tensor.hpp"

#include <cassert>
#include <cstdint>
#include <variant>

using namespace mpds;

void test_main(int, char**) {
    const DLDataType dtype{.code = kDLInt, .bits = 16, .lanes = 1};
    const utils::Fraction timestamp{3, 25};
    const Bytes values{
        0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0,
        6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0,
    };
    codecs::ArrayCodecEncoder encoder;
    encoder.configure();
    encoder.encode({.value = Tensor(Buffer::from_vector(values), dtype, {3, 4}),
                    .timestamp = timestamp});
    auto encoded = encoder.try_receive();
    assert(encoded && encoded->packet);

    codecs::ArrayCodecDecoder decoder;
    decoder.decode({.config = encoded->config, .packet = encoded->packet});
    auto decoded = decoder.try_receive();
    assert(decoded && decoded->timestamp == timestamp);
    const auto& tensor = std::get<Tensor>(decoded->value).view();
    assert(tensor.ndim == 2 && tensor.shape[0] == 3 && tensor.shape[1] == 4);
    assert(tensor.dtype.code == dtype.code && tensor.dtype.bits == dtype.bits);
    assert(tensor.dtype.lanes == 1);
    const auto* data = static_cast<const std::uint8_t*>(tensor.data) + tensor.byte_offset;
    assert(Bytes(data, data + values.size()) == values);
}
