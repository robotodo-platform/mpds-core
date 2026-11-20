#include "av.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace mpds::codecs {

void register_av(DatasetCodecRegistry& registry, AvFactories factories) {
    if (!factories.encoder || !factories.decoder)
        throw std::invalid_argument("AV facade requires encoder and decoder factories");

    struct Format {
        const char* name;
        const char* codec;
        std::vector<std::string> identifiers;
    };

    const std::array formats{
        Format{"h264", "avc1", {"avc1", "avc3"}},
        Format{"h265", "hvc1", {"hvc1", "hev1"}},
        Format{"hevc", "hvc1", {"hvc1", "hev1"}},
        Format{"av1", "av01", {"av01"}},
    };

    for (const auto& format : formats) {
        registry.register_encoder(
            format.name,
            EncoderRegistration{
                .codecs = format.identifiers,
                .factory = [make = factories.encoder, codec = std::string(format.codec)](
                               std::string_view,
                               const ColumnCreateOptions& options) { return make(codec, options); },
            });
        registry.register_decoder(
            format.name,
            DecoderRegistration{
                .codecs = format.identifiers,
                .factory =
                    [make = factories.decoder](std::string_view, const ColumnOpenOptions& options) {
                        return make(options);
                    },
            });
    }
}

} // namespace mpds::codecs
