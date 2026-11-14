#include "mpds/dataset/codec_registry.hpp"
#include "mpds/codecs/data_json.hpp"
#include "mpds/dataset.hpp"
#include "mpds/errors.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/io.hpp"
#include <cassert>
#include <memory>
#include <stdexcept>
#include <string_view>

using namespace mpds;

namespace {
// A test codec with an alternate stored URI and JSON-compatible payloads.
class AliasJsonDecoder final : public codecs::DataDecoder {
  public:
    codecs::CodecState state() const noexcept override { return json_.state(); }
    void decode(codecs::DataSample sample) override {
        if (sample.config && sample.config->codec_uri == "urn:mpds:test:alias")
            sample.config->codec_uri = "urn:ietf:rfc:8259";
        json_.decode(std::move(sample));
    }
    std::optional<codecs::DataFrame> try_receive() override { return json_.try_receive(); }
    utils::Task<void> flush() override { return json_.flush(); }
    void reset() override { json_.reset(); }
    void close() noexcept override { json_.close(); }

  private:
    codecs::JsonDecoder json_;
};
} // namespace

void test_main(int, char**) {
    auto registry = std::make_shared<DatasetCodecRegistry>();
    // Both explicit and default codec selection use the same registry.
    auto default_encoder = registry->make_encoder(DType{DataType::Object}, ColumnCreateOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataEncoder>>(default_encoder));
    auto default_decoder = registry->make_decoder(DType{DataType::Object}, ColumnOpenOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataDecoder>>(default_decoder));

    // Dtype defaults belong to the native registry. Tensor shape and element
    // dtype do not affect codec selection, and explicit selectors still win.
    registry->register_default_encoder(CodecCategory::Tensor, "json");
    registry->register_default_decoder(CodecCategory::Tensor, "json");
    for (const auto& tensor : {TensorSpec{.shape = {2}, .dtype = DataType::Float32},
                               TensorSpec{.shape = {6}, .dtype = DataType::Int8}}) {
        auto encoder = registry->make_encoder(DType{tensor}, ColumnCreateOptions{});
        auto decoder = registry->make_decoder(DType{tensor}, ColumnOpenOptions{});
        assert(std::holds_alternative<std::unique_ptr<codecs::DataEncoder>>(encoder));
        assert(std::holds_alternative<std::unique_ptr<codecs::DataDecoder>>(decoder));
    }

    int encoders = 0;
    int decoders = 0;
    registry->register_encoder(
        "binding:", DataEncoderRegistration{
        .codecs = {"urn:ietf:rfc:8259"},
        .factory = [&](std::string_view implementation, const ColumnCreateOptions& options) {
            assert(implementation == "my-codec");
            assert(options.encoder == "binding:my-codec");
            ++encoders;
            return std::make_unique<codecs::JsonEncoder>();
        }});
    registry->register_decoder(
        "binding:", DataDecoderRegistration{
        .codecs = {"urn:ietf:rfc:8259", "urn:mpds:test:alias"},
        .factory = [&](std::string_view implementation, const ColumnOpenOptions& options) {
            assert(implementation.empty() || implementation == "my-codec");
            ++decoders;
            return std::make_unique<AliasJsonDecoder>();
        }});

    // A single implementation can advertise multiple identifiers; overlapping
    // implementations are selectable explicitly, without one-to-one URI maps.
    auto alias = registry->make_decoder(
        codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:mpds:test:alias"}},
        ColumnOpenOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataDecoder>>(alias));
    assert(decoders == 1);
    decoders = 0;
    auto explicit_builtin = registry->make_decoder(
        codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}},
        ColumnOpenOptions{.decoder = "json"});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataDecoder>>(explicit_builtin));
    // A compatible logical default wins over an unrelated registration whose
    // name happens to sort first; otherwise the actual stored codec wins.
    auto preferred = registry->make_decoder(
        DType{DataType::Object},
        codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"}},
        ColumnOpenOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataDecoder>>(preferred));
    assert(decoders == 0);
    auto stored_video = registry->make_decoder(
        DType{DataType::Object},
        codecs::CodecConfig{codecs::VideoConfig{.codec_id = "avc1.42E01E"}},
        ColumnOpenOptions{});
    assert(std::holds_alternative<std::unique_ptr<codecs::VideoDecoder>>(stored_video));
    bool rejected_video_override = false;
    try {
        registry->make_decoder(
            DType{ImageSpec{}},
            codecs::CodecConfig{codecs::VideoConfig{.codec_id = "avc1.42E01E"}},
            ColumnOpenOptions{.decoder = "json"});
    } catch (const UnsupportedError&) {
        rejected_video_override = true;
    }
    assert(rejected_video_override);
    bool incompatible = false;
    try {
        registry->make_decoder(
            codecs::CodecConfig{codecs::DataConfig{.codec_uri = "urn:mpds:unknown"}},
            ColumnOpenOptions{});
    } catch (const UnsupportedError&) {
        incompatible = true;
    }
    assert(incompatible);

    auto overridden = registry->make_encoder(
        DType{TensorSpec{.shape = {2}, .dtype = DataType::Float32}},
        ColumnCreateOptions{.encoder = "binding:my-codec"});
    assert(std::holds_alternative<std::unique_ptr<codecs::DataEncoder>>(overridden));
    assert(encoders == 1);
    encoders = 0;

    bool rejected = false;
    try {
        registry->register_encoder("binding:", DataEncoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnCreateOptions&) {
                return std::make_unique<codecs::JsonEncoder>();
            },
        });
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // The registry is per-Dataset, and custom factories coexist with built-ins.
    auto file = std::make_shared<utils::MemoryFile>();
    CreateOptions create;
    create.spec.columns.emplace("annotations", DataType::Object);
    create.codec_registry = registry;
    create.column_options["annotations"].encoder = "binding:my-codec";
    auto writer = Dataset::create(file, std::move(create)).get();
    Object annotation = Object::object();
    annotation["label"] = "car";
    writer->write(Timestamp{0, 1}, Row{{"annotations", annotation}}).get();
    writer->close().get();
    assert(encoders == 1);

    OpenOptions open;
    open.codec_registry = registry;
    open.column_options["annotations"].decoder = "binding:my-codec";
    auto reader = Dataset::open(file, std::move(open)).get();
    const auto actual = reader->read(Timestamp{0, 1}).get();
    assert(std::get<Object>(actual.at("annotations")) == annotation);
    assert(decoders == 1);
    reader->close().get();

    // Without an override, decoding the JSON data should use the registered
    // Object default rather than the overlapping "binding:" registration.
    auto automatic_reader = Dataset::open(file, OpenOptions{.codec_registry = registry}).get();
    assert(std::get<Object>(automatic_reader->read(Timestamp{0, 1}).get().at("annotations")) ==
           annotation);
    assert(decoders == 1);
    automatic_reader->close().get();

    // The stored URI can select a nondefault decoder even for an Object column.
    auto alias_file = std::make_shared<utils::MemoryFile>();
    {
        container::MP4Container storage(alias_file, container::MP4Container::Mode::Write);
        const auto track = storage.add_track({.title = "annotations",
                                              .kind = container::TrackKind::Data,
                                              .timescale = 1000});
        const auto text = std::string(R"({"label":"truck"})");
        const auto previous = std::string(R"({"label":"car"})");
        storage.write(track, {.config = codecs::DataConfig{.codec_uri = "urn:ietf:rfc:8259"},
                              .packet = Packet{.data = Bytes(previous.begin(), previous.end()),
                                               .timestamp = Timestamp{0, 1}}});
        storage.write(track, {.config = codecs::DataConfig{.codec_uri = "urn:mpds:test:alias"},
                              .packet = Packet{.data = Bytes(text.begin(), text.end()),
                                               .timestamp = Timestamp{1, 1}}});
        DatasetSpec spec;
        spec.columns.emplace("annotations", DataType::Object);
        storage.set_metadata("mpds_metadata", spec.serialize());
        storage.finalize();
    }
    auto alias_reader = Dataset::open(alias_file, OpenOptions{.codec_registry = registry}).get();
    OpenOptions incompatible_open;
    incompatible_open.codec_registry = registry;
    incompatible_open.column_options["annotations"].decoder = "json";
    auto incompatible_reader = Dataset::open(alias_file, std::move(incompatible_open)).get();
    registry.reset(); // Both open datasets must retain their registry dependencies.
    assert(std::get<Object>(alias_reader->read(Timestamp{0, 1}).get().at("annotations")) ==
           annotation);
    assert(decoders == 1); // Default JSON, not the custom decoder.
    assert(std::get<Object>(alias_reader->read(Timestamp{1, 1}).get().at("annotations")) ==
           Object::parse(R"({"label":"truck"})"));
    assert(decoders == 2);
    assert(std::get<Object>(alias_reader->read(Timestamp{0, 1}).get().at("annotations")) ==
           annotation);
    alias_reader->close().get();
    bool incompatible_override = false;
    try {
        incompatible_reader->read(Timestamp{1, 1}).get();
    } catch (const UnsupportedError&) {
        incompatible_override = true;
    }
    assert(incompatible_override);
    incompatible_reader->close().get();

    // An independent Dataset still gets the stock JSON codec without explicit setup.
    auto builtin_file = std::make_shared<utils::MemoryFile>();
    CreateOptions builtin;
    builtin.spec.columns.emplace("annotations", DataType::Object);
    auto builtin_writer = Dataset::create(builtin_file, std::move(builtin)).get();
    builtin_writer->write(Timestamp{0, 1}, Row{{"annotations", annotation}}).get();
    builtin_writer->close().get();
    auto builtin_reader = Dataset::open(builtin_file).get();
    assert(std::get<Object>(builtin_reader->read(Timestamp{0, 1}).get().at("annotations")) == annotation);
    builtin_reader->close().get();
}
