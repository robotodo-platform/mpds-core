#pragma once

#include "mpds/codecs/common.hpp"
#include "mpds/dataset/spec.hpp"
#include <functional>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace mpds {

struct ColumnCreateOptions;
struct ColumnOpenOptions;

// Logical column categories; independent of shape, element type, and pixel format.
enum class CodecCategory { Scalar, Object, Tensor, Image };

// The identifiers describe formats a codec implementation can handle, not
// runtime availability of a particular plugin or device.
template <typename Codec, typename Options>
struct CodecRegistration {
    std::vector<std::string> codecs;
    std::function<std::unique_ptr<Codec>(std::string_view, const Options&)> factory;
};

using VideoEncoderRegistration = CodecRegistration<codecs::VideoEncoder, ColumnCreateOptions>;
using VideoDecoderRegistration = CodecRegistration<codecs::VideoDecoder, ColumnOpenOptions>;
using DataEncoderRegistration = CodecRegistration<codecs::DataEncoder, ColumnCreateOptions>;
using DataDecoderRegistration = CodecRegistration<codecs::DataDecoder, ColumnOpenOptions>;

// Registry instances belong to the caller (or its binding). A Dataset retains
// the decoder factory, so registrations used by an open Dataset remain alive.
// Factories return unconfigured codecs. Data encoders are configured by Dataset.
class DatasetCodecRegistry {
  public:
    explicit DatasetCodecRegistry(bool register_json = true);

    // Register an exact selector (e.g. "json") or a backend prefix ("gstreamer:").
    // Exact registrations win; otherwise the prefix factory receives the part
    // after ':'. "gstreamer" alone does not match "gstreamer:".
    // Duplicate names are errors.
    void register_encoder(std::string name, VideoEncoderRegistration registration);
    void register_encoder(std::string name, DataEncoderRegistration registration);
    void register_decoder(std::string name, VideoDecoderRegistration registration);
    void register_decoder(std::string name, DataDecoderRegistration registration);
    void register_default_encoder(CodecCategory category, std::string selector);
    void register_default_decoder(CodecCategory category, std::string selector);

    codecs::Encoder make_encoder(const ColumnCreateOptions& options) const;
    codecs::Decoder make_decoder(const ColumnOpenOptions& options) const;
    // Resolve by the actual stored format; explicit selectors are still honored.
    codecs::Decoder make_decoder(const codecs::CodecConfig& config,
                                 const ColumnOpenOptions& options) const;
    // Prefer the datatype's registered default only when it supports the stored format.
    // Otherwise, find a compatible implementation by the stored codec identifier.
    codecs::Decoder make_decoder(const DataSpec& type, const codecs::CodecConfig& config,
                                 ColumnOpenOptions options) const;

    // A missing selector is resolved from the column type here, not in Dataset.
    codecs::Encoder make_encoder(const DataSpec& type, ColumnCreateOptions options) const;
    codecs::Decoder make_decoder(const DataSpec& type, ColumnOpenOptions options) const;

    // Immutable built-ins shared by Datasets that do not supply a registry.
    static std::shared_ptr<const DatasetCodecRegistry> defaults();

  private:
    mutable std::shared_mutex mutex_;
    std::map<std::string, VideoEncoderRegistration> video_encoders_;
    std::map<std::string, DataEncoderRegistration> data_encoders_;
    std::map<std::string, VideoDecoderRegistration> video_decoders_;
    std::map<std::string, DataDecoderRegistration> data_decoders_;
    std::map<CodecCategory, std::string> default_encoders_;
    std::map<CodecCategory, std::string> default_decoders_;
};

} // namespace mpds
