#include "mpds/codecs/data_json.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/utils/io.hpp"

#include <cassert>
#include <memory>

using namespace mpds;

void test_main(int, char**) {
    // A registered user-selected codec must round-trip through the public
    // Dataset API. Selection is verified by its observable result, not by
    // inspecting factories, their invocation counts, or constructed types.
    auto registry = std::make_shared<DatasetCodecRegistry>();
    registry->register_encoder(
        "example:", DataEncoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnCreateOptions&) {
                return std::make_unique<codecs::JsonEncoder>();
            },
        });
    registry->register_decoder(
        "example:", DataDecoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnOpenOptions&) {
                return std::make_unique<codecs::JsonDecoder>();
            },
        });

    auto file = std::make_shared<utils::MemoryFile>();
    const Object source = Object::parse(R"({"label":"café","items":[true,null,12]})");
    CreateOptions create;
    create.spec.v2().columns.emplace(
        "annotations", ScalarSpec{CommonDataSpec{.type = DataType::Object}});
    create.codec_registry = registry;
    create.column_options["annotations"].encoder = "example:json";
    {
        auto writer = Dataset::create(file, std::move(create)).get();
        writer->write(Timestamp(0, 1), {{"annotations", source}}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.codec_registry = registry;
    open.column_options["annotations"].decoder = "example:json";
    {
        auto reader = Dataset::open(file, std::move(open)).get();
        assert(std::get<Object>(reader->read(Timestamp(0, 1)).get().at("annotations")) == source);
        reader->close().get();
    }

    // A stored self-describing format remains readable by default without
    // re-registering or specifying the user-selected implementation.
    auto reader = Dataset::open(file).get();
    assert(std::get<Object>(reader->read(Timestamp(0, 1)).get().at("annotations")) == source);
    reader->close().get();
}
