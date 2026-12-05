// SPDX-License-Identifier: Apache-2.0
#include "mpds/codecs/data_json.hpp"
#include "../support/dataset_test_support.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/utils/io.hpp"

#include <cassert>
#include <memory>

using namespace mpds;
using namespace mpds::test;

void test_main(int, char**) {
    // A registered user-selected codec must round-trip through the public
    // Dataset API. Selection is verified by its observable result, not by
    // inspecting factories, their invocation counts, or constructed types.
    auto registry = std::make_shared<DatasetCodecRegistry>(false);
    codecs::register_data_json(*registry);
    registry->register_encoder(
        "example:", EncoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnCreateOptions&) {
                return std::make_unique<codecs::JsonEncoder>();
            },
        });
    registry->register_decoder(
        "example:", DecoderRegistration{
            .codecs = {"urn:ietf:rfc:8259"},
            .factory = [](std::string_view, const ColumnOpenOptions&) {
                return std::make_unique<codecs::JsonDecoder>();
            },
        });

    // Empty is a valid explicit selector, not a request for the default.
    registry->register_encoder("", EncoderRegistration{
        .codecs = {"urn:ietf:rfc:8259"},
        .factory = [](std::string_view, const ColumnCreateOptions&) {
            return std::make_unique<codecs::JsonEncoder>();
        },
    });
    registry->register_decoder("", DecoderRegistration{
        .codecs = {"urn:ietf:rfc:8259"},
        .factory = [](std::string_view, const ColumnOpenOptions&) {
            return std::make_unique<codecs::JsonDecoder>();
        },
    });

    auto file = std::make_shared<utils::MemoryFile>();
    const Object source = Object::parse(R"({"label":"café","items":[true,null,12]})");
    CreateOptions create;
    create.spec.columns.emplace(
        "annotations", ScalarSpec{DataType::Object});
    create.codec_registry = registry;
    create.column_options["annotations"].encoder = "example:json";
    {
        auto writer = Dataset::create(file, std::move(create)).get();
        writer->write_sample({{0, 1}, "annotations", source}).get();
        writer->close().get();
    }

    OpenOptions open;
    open.codec_registry = registry;
    open.column_options["annotations"].decoder = "example:json";
    {
        auto reader = Dataset::open(file, std::move(open)).get();
        assert(std::get<Object>(read_at(*reader, Timestamp(0, 1)).at("annotations")) == source);
        reader->close().get();
    }

    // A stored self-describing format remains readable by default without
    // re-registering or specifying the user-selected implementation.
    auto reader = Dataset::open(file).get();
    assert(std::get<Object>(read_at(*reader, Timestamp(0, 1)).at("annotations")) == source);
    reader->close().get();

    // A specified empty selector must not fall back to the default backend.
    registry->register_default_encoder(DataType::Object, "not-registered");
    auto empty_selector_file = std::make_shared<utils::MemoryFile>();
    CreateOptions selected;
    selected.spec.columns.emplace(
        "annotations", ScalarSpec{DataType::Object});
    selected.codec_registry = registry;
    selected.column_options["annotations"].encoder = "";
    {
        auto writer = Dataset::create(empty_selector_file, std::move(selected)).get();
        writer->write_sample({{0, 1}, "annotations", source}).get();
        writer->close().get();
    }
    OpenOptions selected_open;
    selected_open.codec_registry = registry;
    selected_open.column_options["annotations"].decoder = "";
    auto selected_reader = Dataset::open(empty_selector_file, std::move(selected_open)).get();
    assert(std::get<Object>(read_at(*selected_reader, Timestamp(0, 1)).at("annotations")) == source);
    selected_reader->close().get();
}
