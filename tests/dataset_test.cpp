#include "mpds/dataset.hpp"
#include "test_executor.hpp"
#include <array>
#include <cassert>
#include <stdexcept>

using namespace mpds;

namespace {
template <class F> void rejects(F fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}
} // namespace

int main() {
    auto file = std::make_shared<utils::MemoryFile>();
    auto writer = Dataset::create(file, Metadata::parse(R"({"features":{
        "a":{"type":"application/json","time_base":"1/1000"},
        "b":{"type":"application/octet-stream","time_base":"1001/30000"}}})"),
                                  test_schedule());
    rejects([&] { writer->write(Timestamp(1, 1), {{"missing", Bytes{9}}}).get(); });
    rejects([&] {
        writer->write(Timestamp(1, 1), {{"a", Bytes{9}}, {"b", Tensor("|u1", {1}, {8})}}).get();
    });
    writer->write(Timestamp(1, 1), {{"a", Bytes{1}}}).get();
    writer->write(Timestamp(1001, 30000), {{"b", Bytes{2}}}).get();
    writer->write(Timestamp(2, 1), {{"a", Bytes{3}}}).get();
    rejects([&] { writer->write(Timestamp(1, 1), {{"a", Bytes{4}}}).get(); });
    writer->close().get();
    writer->close().get();
    rejects([&] { writer->write(Timestamp(3, 1), {{"a", Bytes{4}}}).get(); });
    auto reader = Dataset::open(file, test_schedule());
    assert(reader->features().size() == 2);
    assert(reader->read(Timestamp(0, 1)).get().empty());
    assert(std::get<Bytes>(reader->read(Timestamp(1, 1)).get().at("a")) == Bytes{1});
    auto previous = reader->read(Timestamp(3, 2), ReadMode::Previous).get();
    assert(std::get<Bytes>(previous.at("a")) == Bytes{1});
    assert(std::get<Bytes>(previous.at("b")) == Bytes{2});
    const std::array<Timestamp, 4> times{Timestamp(2, 1), Timestamp(1, 1), Timestamp(2, 1),
                                         Timestamp(0, 1)};
    auto batch = reader->read_batch(times).get();
    assert(batch[0] == batch[2] && batch[3].empty());
    auto iter = reader->iterate();
    std::vector<Timestamp> seen;
    while (auto row = iter.next().get())
        seen.push_back(row->first);
    assert(
        (seen == std::vector<Timestamp>{Timestamp(1001, 30000), Timestamp(1, 1), Timestamp(2, 1)}));
    std::array<std::string, 0> none;
    assert(reader->read(Timestamp(1, 1), none).get().empty());
    rejects([&] { (void)reader->read_range(Timestamp{}, Timestamp(2, 1), Timestamp{}); });
    reader->close().get();
    rejects([&] { reader->read(Timestamp(1, 1)).get(); });
}
