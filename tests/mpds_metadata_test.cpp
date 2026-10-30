#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"
#include <array>
#include <cassert>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

static mpds::utils::Fraction N(std::int64_t nanoseconds) {
    return mpds::utils::Fraction::nanoseconds(nanoseconds);
}

using namespace mpds;
using namespace mpds::av;

namespace {
Bytes opaque(std::string_view text) {
    return {text.begin(), text.end()};
}

std::string as_json(const Row& row, const std::string& key) {
    const auto& bytes = std::get<Bytes>(row.at(key));
    return {bytes.begin(), bytes.end()};
}

template <class F> void rejects(F&& f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

} // namespace

int main() {
    // mpds-python accepts older semantic versions but rejects newer majors.
    for (const char* version : {"0.9.0", "1.1.0", "1.2.3-rc.1+build.7"}) {
        jsoncons::ojson document = jsoncons::ojson::object();
        document["version"] = version;
        document["features"] = jsoncons::ojson::object();
        const Metadata metadata(std::move(document));
        assert(metadata.version() == version);
    }
    for (const char* version :
         {"2.0.0", "1.2", "1", "1.2.3.", "1.2.3!", "01.2.3", "1.02.3", "1.2.3-"}) {
        rejects([&] {
            jsoncons::ojson document = jsoncons::ojson::object();
            document["version"] = version;
            document["features"] = jsoncons::ojson::object();
            Metadata metadata(std::move(document));
        });
    }
    // mpds-python accepts integer, float, decimal, and rational time bases.
    {
        const auto values = Metadata::parse(R"({"features":{
          "integer":{"type":"application/json","time_base":1},
          "decimal":{"type":"application/json","time_base":"0.01"},
          "rational":{"type":"application/json","time_base":"1001/30000"},
          "float":{"type":"application/json","time_base":0.5},
          "default":{"type":"application/json"}
        }})");
        assert(values.features()[0].time_base == utils::Fraction(1, 1));
        assert(values.features()[1].time_base == utils::Fraction(1, 100));
        assert(values.features()[2].time_base == utils::Fraction(1001, 30000));
        assert(values.features()[3].time_base == utils::Fraction(1, 2));
        assert(values.features()[4].time_base == utils::Fraction(1, 1000000));
        rejects([] {
            Metadata::parse(R"({"features":{"bad":{"type":"application/json","time_base":0}}})");
        });
        rejects([] {
            Metadata::parse(R"({"features":{"bad":{"type":"application/json","time_base":true}}})");
        });

        jsoncons::ojson document = jsoncons::ojson::object();
        document["features"] = jsoncons::ojson::object();
        document["features"]["sample"]["type"] = "application/json";
        document["features"]["sample"]["time_base"] = 1;
        document["extra"]["enabled"] = true;
        const Metadata constructed(std::move(document));
        assert(constructed.features()[0].time_base == utils::Fraction(1, 1));
        assert(constructed.version() == "1.1.0");
        const auto persisted = Metadata::parse(constructed.serialize());
        assert(persisted.document().at_key("version").value().is_string());
        assert(persisted.features()[0].metadata.at_key("index").value().get_uint64().value() == 0);
        assert(persisted.features()[0].metadata.at_key("time_base").value().get_uint64().value() ==
               1);
        assert(persisted.document()
                   .at_key("extra")
                   .value()
                   .at_key("enabled")
                   .value()
                   .get_bool()
                   .value());
    }
    // Exercise native simdjson parsing, Unicode and malformed inputs.
    simdjson::dom::parser json_parser;
    auto json = json_parser
                    .parse(std::string_view(
                        R"({"msg":"\ud83d\ude00","a":[true,null,1,1.5],"info":{"x":false}})"))
                    .value();
    assert(json.at_key("msg").value().get_string().value() == "😀");
    simdjson::dom::parser roundtrip;
    assert(simdjson::to_string(roundtrip.parse(simdjson::to_string(json)).value()) ==
           simdjson::to_string(json));
    rejects(
        [] { Metadata::parse(R"({"features":{"x":{"type":"application/json","a":1,"a":2}}})"); });
    for (const auto text : {R"({"a":1,})", R"({"a":"\ud800"})", R"(1e999999)"}) {
        simdjson::dom::parser invalid;
        assert(invalid.parse(std::string_view(text)).error());
    }
    simdjson::dom::parser invalid_utf8;
    assert(invalid_utf8.parse(std::string("\"\xc0\xaf\"", 4)).error());

    // mpds-python constructs metadata from a typed mapping, not JSON text.
    // All supported time_base input kinds resolve to Fraction in C++.
    {
        jsoncons::ojson declaration(jsoncons::json_object_arg);
        declaration["features"] = jsoncons::ojson(jsoncons::json_object_arg);
        const auto add = [&](std::string name, jsoncons::ojson time_base) {
            auto& feature = declaration["features"][name];
            feature = jsoncons::ojson(jsoncons::json_object_arg);
            feature["type"] = "application/json";
            feature["time_base"] = std::move(time_base);
        };
        add("integer", 1);
        add("floating", 0.25);
        add("rational", "1001/30000");
        add("decimal", "0.01");
        declaration["features"]["default"] = jsoncons::ojson(jsoncons::json_object_arg);
        declaration["features"]["default"]["type"] = "application/json";
        Metadata metadata(std::move(declaration));
        assert(metadata.features().size() == 5);
        assert(metadata.features()[0].time_base == utils::Fraction(1, 1));
        assert(metadata.features()[1].time_base == utils::Fraction(1, 4));
        assert(metadata.features()[2].time_base == utils::Fraction(1001, 30000));
        assert(metadata.features()[3].time_base == utils::Fraction(1, 100));
        assert(metadata.features()[4].time_base == utils::Fraction(1, 1000000));
        const auto persisted = Metadata::parse(metadata.serialize());
        assert(persisted.features()[1].time_base == utils::Fraction(1, 4));
        assert(!persisted.document().at_key("version").error());
        assert(!persisted.features()[4].metadata.at_key("time_base").error());
    }
    // Dataset creation accepts structured metadata directly, with a typed
    // rational clock and no JSON text in the caller.
    {
        jsoncons::ojson declaration(jsoncons::json_object_arg);
        declaration["features"] = jsoncons::ojson(jsoncons::json_object_arg);
        declaration["features"]["sample"] = jsoncons::ojson(jsoncons::json_object_arg);
        declaration["features"]["sample"]["type"] = "application/json";
        declaration["features"]["sample"]["time_base"] = 0.25;
        auto file = std::make_shared<utils::MemoryFile>();
        {
            auto writer = Dataset::create(file, Metadata(std::move(declaration)), test_schedule());
            assert(writer->features().at(0).time_base == utils::Fraction(1, 4));
            writer->write(utils::Fraction(1, 4), {{"sample", opaque("42")}}).get();
            writer->close().get();
        }
        auto storage = std::make_shared<MP4Container>(file);
        auto reader = Dataset::open(file, test_schedule());
        assert(reader->features().at(0).time_base == utils::Fraction(1, 4));
        assert(as_json(reader->read(utils::Fraction(1, 4)).get(), "sample") == "42");
        reader->close().get();
    }
    for (const auto bad : {"0", "-1", "true", "[]", "\"1/0\""}) {
        rejects([&] {
            Metadata::parse(
                std::string(R"({"features":{"x":{"type":"application/json","time_base":)") + bad +
                "}}}");
        });
    }

    auto bytes = std::make_shared<utils::MemoryFile>();
    const auto declaration = R"({
        "features": {
            "state": {"type": "application/json", "time_base": "1/1000", "custom": {"shape": [3, 2]}},
            "flag": {"type": "application/json", "time_base": "1/2000", "lossless": true}
        },
        "other": {"nested": [null, 1, "yes"]}
    })";
    {
        auto writer = Dataset::create(bytes, Metadata::parse(declaration), test_schedule());
        assert(writer->features().size() == 2);
        assert(writer->features()[0].index == 0 && writer->features()[1].index == 1);
        assert(writer->features()[0].time_base == utils::Fraction(1, 1000));
        assert(writer->features()[1].time_base == utils::Fraction(1, 2000));
        const std::string object_json = R"({"id":100,"list":[true,null,"hello"]})";
        writer->write(N(0), {{"state", opaque(object_json)}, {"flag", opaque("true")}}).get();
        writer->write(N(2'000'000), {{"state", opaque("102")}}).get();
        rejects([&] { writer->write(N(2'000'000), {{"state", opaque("999")}}).get(); });
        writer->write(N(5'000'000), {{"flag", opaque("\"updated\"")}}).get();
        writer->write(N(9'000'000), {{"state", opaque("109")}, {"flag", opaque("false")}}).get();
        writer->close().get();
    }
    {
        auto mp4 = std::make_shared<MP4Container>(bytes);
        auto reader = Dataset::open(bytes, test_schedule());
        assert(reader->features().size() == 2);
        assert(reader->features()[0].name == "state");
        assert(reader->features()[1].name == "flag");
        auto metadata = reader->metadata_document();
        assert(metadata);
        assert(simdjson::to_string(metadata->document().at_key("other").value()) ==
               R"({"nested":[null,1,"yes"]})");
        // Normalize defaults on serialization, as mpds-python does before
        // committing MPDS metadata.
        assert(metadata->version() == "1.1.0");
        assert(metadata->document().at_key("version").value().get_string().value() == "1.1.0");
        assert(reader->features()[1].index == 1);
        assert(reader->features()[1].metadata.at_key("index").value().get_uint64().value() == 1);
        assert(!reader->features()[0].metadata.at_key("custom").error());
        auto raw = reader->metadata().get();
        assert(raw && *raw == metadata->serialize());

        auto first = reader->read(N(0)).get();
        assert(first.size() == 2);
        const std::array<std::string, 0> no_features{};
        assert(reader->read(N(0), no_features).get().empty());
        assert(as_json(first, "state") == R"({"id":100,"list":[true,null,"hello"]})");
        assert(as_json(first, "flag") == "true");
        auto two = reader->read(N(2'000'000)).get();
        assert(two.size() == 1 && as_json(two, "state") == "102");
        assert(reader->read(N(3'000'000)).get().empty()); // No implicit interpolation.
        auto previous = reader->read(N(3'000'000), ReadMode::Previous).get();
        assert(previous.size() == 2);
        assert(as_json(previous, "state") == "102");
        assert(as_json(previous, "flag") == "true");
        assert(reader->read(N(-1)).get().empty());
        assert(reader->read(N(10'000'000)).get().empty());
        const std::array<std::string, 1> only_flag{"flag"};
        assert(reader->read(N(2'000'000), only_flag).get().empty());
        assert(as_json(reader->read(N(5'000'000), only_flag).get(), "flag") == "\"updated\"");

        std::vector<mpds::Timestamp> times;
        auto all = reader->iterate();
        while (auto datum = all.next().get()) {
            times.push_back(datum->first);
            assert(!datum->second.empty());
        }
        assert((times ==
                std::vector<mpds::Timestamp>{N(0), N(2'000'000), N(5'000'000), N(9'000'000)}));
        auto sliced = reader->iterate(N(2'000'000), N(9'000'000), only_flag);
        auto item = sliced.next().get();
        assert(item && item->first == N(5'000'000) && item->second.size() == 1);
        assert(!sliced.next().get());

        const std::array<mpds::Timestamp, 4> queries{N(5'000'000), N(0), N(5'000'000),
                                                     N(2'000'000)};
        auto batch = reader->read_batch(queries).get();
        assert(batch.size() == 4 && batch[0] == batch[2]);
        assert(batch[0].size() == 1 && batch[3].size() == 1);
        for (const auto& empty_row : reader->read_batch(queries, no_features).get())
            assert(empty_row.empty());
        auto no_samples = reader->iterate({}, {}, no_features);
        assert(!no_samples.next().get());
        auto grid = reader->read_range(N(0), N(6'000'000), N(1'000'000));
        std::size_t n = 0, nonempty = 0;
        while (auto row = grid.next().get()) {
            ++n;
            nonempty += !row->empty();
        }
        assert(n == 6 && nonempty == 3);
        reader->close().get();
    }
    // Exact lookups with rational time bases must not floor a rounded
    // nanosecond timestamp to the previous MP4 tick.
    {
        auto resource = std::make_shared<utils::MemoryFile>();
        const mpds::Timestamp t(2, 69); // exactly two ticks of 1/69 s
        {
            auto writer = Dataset::create(
                resource,
                Metadata::parse(
                    R"({"features":{"x":{"type":"application/json","time_base":"1/69"}}})"),
                test_schedule());
            writer->write(t, {{"x", opaque("123")}}).get();
            writer->close().get();
        }
        auto mp4 = std::make_shared<MP4Container>(resource);
        auto reader = Dataset::open(resource, test_schedule());
        assert(as_json(reader->read(t).get(), "x") == "123");
        assert(reader->read(t - N(1)).get().empty());
        auto iter = reader->iterate();
        auto item = iter.next().get();
        assert(item && item->first == t);
        assert(!iter.next().get());
        reader->close().get();
    }
    // Invalid MPDS metadata must never create partially configured tracks.
    for (
        auto invalid :
        {R"({"version":"2.0.0","features":{}})", R"({"features":{"a":{"time_base":"1/1"}}})",
         R"({"features":{"a":{"type":"application/json","time_base":"0"}}})",
         R"({"features":{"a":{"type":"application/json","index":4294967295}}})",
         R"({"features":{"a":{"type":"application/json","index":0},"b":{"type":"application/json","index":0}}})"}) {
        auto file = std::make_shared<utils::MemoryFile>();
        rejects([&] { Dataset::create(file, Metadata::parse(invalid), test_schedule()); });
    }
    // Interoperability: fixture was generated by mpds_next.MPDataset.create
    // (PyAV data tracks use gpmd sample entries rather than our writer's mett).
    {
        std::ifstream input(std::string(MPDS_FIXTURE_DIR) + "/python_mpds_json.mp4",
                            std::ios::binary);
        assert(input.good());
        auto data = std::vector<std::uint8_t>(std::istreambuf_iterator<char>{input}, {});
        auto file = std::make_shared<utils::MemoryFile>();
        file->write_at(0, data);
        auto container = std::make_shared<MP4Container>(file);
        auto reader = Dataset::open(file, test_schedule());
        assert(reader->features().size() == 2);
        assert(as_json(reader->read(N(0)).get(), "a") == "100");
        assert(as_json(reader->read(N(0)).get(), "b") == "200");
        assert(as_json(reader->read(N(2'000'000)).get(), "a") == "102");
        assert(!reader->read(N(2'000'000)).get().contains("b"));
        assert(as_json(reader->read(N(5'000'000)).get(), "b") == "205");
        reader->close().get();
    }
    // Serialized data-codec payloads are opaque until the codec registry API
    // is agreed. Preserve Python-produced ArrayCodec bytes unchanged through
    // Dataset and MP4, without attempting to decode or re-encode them.
    {
        std::ifstream input(std::string(MPDS_FIXTURE_DIR) + "/python_arraycodec.msgpack",
                            std::ios::binary);
        assert(input.good());
        Bytes payload(std::istreambuf_iterator<char>{input}, {});
        auto file = std::make_shared<utils::MemoryFile>();

        {
            auto writer = Dataset::create(
                file,
                Metadata::parse(
                    R"({"features":{"blob":{"type":"application/vnd.mpds.arraycodec"}}})"),
                test_schedule());
            rejects([&] { writer->write(N(0), {{"blob", Tensor{"|u1", {1}, Bytes{1}}}}).get(); });
            assert(writer->features().size() == 1);

            writer->write(N(0), {{"blob", payload}}).get();
            writer->close().get();
        }

        auto reader = Dataset::open(file, test_schedule());
        auto result = reader->read(N(0)).get();
        assert(std::get<Bytes>(result.at("blob")) == payload);
        reader->close().get();
    }

    // Standard MPDataset keys are MP4 track_ID - 1, not array positions.
    // Read two tracks whose physical order is the opposite of their logical
    // stream keys; neither metadata feature may be routed to the wrong track.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        {
            MP4Container container(file, MP4Container::Mode::Write);
            assert(container.add_track({9, 0x6d657461, 0x6d657474, 1000}) == 0);
            assert(container.add_track({3, 0x6d657461, 0x6d657474, 1000}) == 1);
            container.set_metadata(
                "mpds_metadata",
                R"({"features":{"low_id":{"type":"application/json","index":2,"time_base":"1/1000"},"high_id":{"type":"application/json","index":8,"time_base":"1/1000"}}})");
            container.write_sample(0, {1000, Bytes{'9'}});
            container.write_sample(1, {2000, Bytes{'3'}});
            container.finalize();
        }
        auto container = std::make_shared<MP4Container>(file);
        assert(container->track_for_stream_key(8) == 0);
        assert(container->track_for_stream_key(2) == 1);
        assert(!container->track_for_stream_key(0));
        auto reader = Dataset::open(file, test_schedule());
        assert(as_json(reader->read(utils::Fraction(1, 1)).get(), "high_id") == "9");
        assert(as_json(reader->read(utils::Fraction(2, 1)).get(), "low_id") == "3");
        assert(reader->read(utils::Fraction(1, 1)).get().count("low_id") == 0);
        reader->close().get();
    }
    // Nonsequential logical IDs can also be authored through the Dataset API.
    {
        auto file = std::make_shared<utils::MemoryFile>();
        {
            auto writer = Dataset::create(
                file,
                Metadata::parse(
                    R"({"features":{"high_id":{"type":"application/json","index":8,"time_base":"1/1000"},"low_id":{"type":"application/json","index":2,"time_base":"1/1000"}}})"),
                test_schedule());
            assert(writer->features().size() == 2);
            assert(writer->features()[0].index == 8 && writer->features()[1].index == 2);
            writer->write(N(1'000'000'000), {{"high_id", opaque("9")}}).get();
            writer->write(N(2'000'000'000), {{"low_id", opaque("3")}}).get();
            writer->close().get();
        }
        auto container = std::make_shared<MP4Container>(file);
        auto reader = Dataset::open(file, test_schedule());
        assert(as_json(reader->read(N(1'000'000'000)).get(), "high_id") == "9");
        assert(as_json(reader->read(N(2'000'000'000)).get(), "low_id") == "3");
        reader->close().get();
    }
}
