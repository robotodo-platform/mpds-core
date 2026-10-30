#include "mpds/codecs/webcodecs.hpp"
// DEFERRED JavaScript binding, excluded from CMake and regression tests.
// Retained for later integration; not part of the current C++ API milestone.
// Container, codec and feature semantics must remain in the core library.
#include <emscripten.h>
#include "mpds/dataset.hpp"
#include "mpds/datatypes/value.hpp"
#include "mpds/utils/io.hpp"
#include <climits>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
struct Result {
    std::string name;
    mpds::Bytes payload;
    int format = 0;
    std::string dtype;
    std::vector<std::uint32_t> shape;
};

struct Reader {
    std::shared_ptr<mpds::utils::MemoryFile> file;
    std::shared_ptr<mpds::av::MP4Container> container;
    std::unique_ptr<mpds::Dataset> dataset;
    std::unique_ptr<mpds::utils::Task<mpds::Row>> pending;
    std::vector<Result> results;
    std::string metadata;
};

struct Writer {
    std::shared_ptr<mpds::utils::MemoryFile> file;
    std::shared_ptr<mpds::av::MP4Container> container;
    std::unique_ptr<mpds::Dataset> dataset;
    std::unique_ptr<mpds::utils::Task<void>> pending;
    std::unordered_map<std::string, mpds::av::BrowserH264EncoderConfig> video;
    std::unordered_map<std::string, std::string> types;
    bool finalized = false;
};

std::unordered_map<unsigned, std::unique_ptr<Reader>> readers;
std::unordered_map<unsigned, std::unique_ptr<Writer>> writers;
std::unordered_map<unsigned, mpds::Row> writer_row_data;
unsigned next_id = 1;
std::string last_error;

mpds::utils::Schedule browser_schedule() {
    return [](std::function<void()> callback) {
        auto* work = new std::function<void()>(std::move(callback));
        emscripten_async_call([](void* context) {
            std::unique_ptr<std::function<void()>> task(
                static_cast<std::function<void()>*>(context));
            (*task)();
        }, work, 0);
    };
}

int fail(const char* operation, const std::exception& e) {
    last_error = std::string(operation) + ": " + e.what();
    std::fprintf(stderr, "MPDS browser %s\n", last_error.c_str());
    return -1;
}

Reader& get(unsigned handle) {
    auto it = readers.find(handle);
    if (it == readers.end()) throw std::invalid_argument("invalid browser Dataset handle");
    return *it->second;
}

Writer& writing(unsigned handle) {
    auto it = writers.find(handle);
    if (it == writers.end()) throw std::invalid_argument("invalid browser Dataset writer handle");
    return *it->second;
}

const Result& column(unsigned handle, int index) {
    const auto& values = get(handle).results;
    if (index < 0 || static_cast<std::size_t>(index) >= values.size())
        throw std::out_of_range("invalid browser Dataset result column");
    return values[index];
}
}

extern "C" {
EMSCRIPTEN_KEEPALIVE int mpds_browser_open(const std::uint8_t* bytes, int size) {
    try {
        if (!bytes || size < 8)
            throw std::invalid_argument("missing MP4 file bytes");
        auto reader = std::make_unique<Reader>();
        reader->file = std::make_shared<mpds::utils::MemoryFile>();
        reader->file->write_at(0, std::span<const std::uint8_t>(bytes, size));
        reader->container = std::make_shared<mpds::av::MP4Container>(reader->file);
        reader->dataset = std::make_unique<mpds::Dataset>(
            reader->container, browser_schedule(),
            [](const mpds::FeatureInfo& feature) -> std::shared_ptr<mpds::av::CodecSession> {
                if (feature.type == "video/h264")
                    return mpds::av::make_browser_webcodecs_decoder();
                if (feature.type.rfind("video/", 0) == 0)
                    throw std::invalid_argument("unsupported browser video codec: " + feature.type);
                return std::make_shared<mpds::av::PassthroughSession>();
            });
        if (!reader->dataset->metadata_document())
            throw std::runtime_error("MPDS metadata missing");
        reader->metadata = reader->dataset->metadata_document()->serialize();
        const auto handle = next_id++;
        if (!handle) throw std::overflow_error("browser Dataset handle overflow");
        readers.emplace(handle, std::move(reader));
        return static_cast<int>(handle);
    } catch (const std::exception& e) { return fail("open", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_read(unsigned handle, std::int64_t numerator,
                                          std::int64_t denominator, int previous) {
    try {
        auto& reader = get(handle);
        if (reader.pending) throw std::logic_error("concurrent Dataset reads");
        reader.results.clear();
        reader.pending = std::make_unique<mpds::utils::Task<mpds::Row>>(
            reader.dataset->read(mpds::utils::Fraction(numerator, denominator),
                previous ? mpds::ReadMode::Previous : mpds::ReadMode::Exact));
        reader.pending->start();
        return 0;
    } catch (const std::exception& e) { return fail("read", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_poll(unsigned handle) {
    try {
        auto& reader = get(handle);
        if (!reader.pending) throw std::logic_error("no pending Dataset read");
        if (!reader.pending->ready()) return 0;
        auto row = reader.pending->await_resume();
        reader.pending.reset();
        reader.results.clear();
        reader.results.reserve(row.size());
        for (auto& [name, value] : row) {
            Result item;
            item.name = name;
            if (auto bytes = std::get_if<mpds::Bytes>(&value)) {
                item.payload = std::move(*bytes);
                item.format = 2;
            } else if (auto tensor = std::get_if<mpds::Tensor>(&value)) {
                const auto contiguous = tensor->is_contiguous() ? *tensor : tensor->clone();
                const auto data = contiguous.contiguous_bytes();
                item.payload.assign(data.begin(), data.end());
                item.dtype = contiguous.dtype();
                for (auto dimension : contiguous.shape()) {
                    if (dimension > UINT32_MAX)
                        throw std::overflow_error("browser Tensor shape exceeds u32");
                    item.shape.push_back(static_cast<std::uint32_t>(dimension));
                }
                item.format = 3;
            } else {
                throw std::runtime_error("unsupported browser feature value");
            }
            reader.results.push_back(std::move(item));
        }
        return 1;
    } catch (const std::exception& e) { return fail("poll", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_columns(unsigned handle) {
    try { return static_cast<int>(get(handle).results.size()); }
    catch (const std::exception& e) { return fail("columns", e); }
}
EMSCRIPTEN_KEEPALIVE const char* mpds_browser_name(unsigned handle, int index) {
    try { return column(handle, index).name.c_str(); }
    catch (...) { return nullptr; }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_format(unsigned handle, int index) {
    try { return column(handle, index).format; }
    catch (...) { return -1; }
}
EMSCRIPTEN_KEEPALIVE const std::uint8_t* mpds_browser_value(unsigned handle, int index) {
    try { return column(handle, index).payload.data(); }
    catch (...) { return nullptr; }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_length(unsigned handle, int index) {
    try { return static_cast<int>(column(handle, index).payload.size()); }
    catch (...) { return -1; }
}
EMSCRIPTEN_KEEPALIVE const char* mpds_browser_dtype(unsigned handle, int index) {
    try { return column(handle, index).dtype.c_str(); }
    catch (...) { return nullptr; }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_ndim(unsigned handle, int index) {
    try { return static_cast<int>(column(handle, index).shape.size()); }
    catch (...) { return -1; }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_dimension(unsigned handle, int index, int axis) {
    try {
        const auto& shape = column(handle, index).shape;
        if (axis < 0 || static_cast<std::size_t>(axis) >= shape.size())
            throw std::out_of_range("invalid Tensor dimension");
        if (shape[axis] > INT32_MAX)
            throw std::overflow_error("Tensor dimension too large");
        return static_cast<int>(shape[axis]);
    } catch (...) { return -1; }
}
EMSCRIPTEN_KEEPALIVE const char* mpds_browser_metadata(unsigned handle) {
    try { return get(handle).metadata.c_str(); }
    catch (...) { return nullptr; }
}
EMSCRIPTEN_KEEPALIVE const char* mpds_browser_error() { return last_error.c_str(); }
EMSCRIPTEN_KEEPALIVE int mpds_browser_close(unsigned handle) {
    try {
        auto& reader = get(handle);
        if (reader.pending) throw std::logic_error("close during pending Dataset read");
        readers.erase(handle);
        return 0;
    } catch (const std::exception& e) { return fail("close", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_create() {
    try {
        auto writer = std::make_unique<Writer>();
        writer->file = std::make_shared<mpds::utils::MemoryFile>();
        writer->container = std::make_shared<mpds::av::MP4Container>(
            writer->file, mpds::av::MP4Container::Mode::Write);
        const auto id = next_id++;
        auto* live = writer.get();
        writer->dataset = std::make_unique<mpds::Dataset>(
            writer->container, browser_schedule(),
            [live](const mpds::FeatureInfo& feature) -> std::shared_ptr<mpds::av::CodecSession> {
                if (feature.type == "video/h264") {
                    auto it = live->video.find(feature.name);
                    if (it == live->video.end())
                        throw std::invalid_argument("missing video encoder config: " + feature.name);
                    return mpds::av::make_browser_webcodecs_encoder(it->second);
                }
                if (feature.type.rfind("video/", 0) == 0)
                    throw std::invalid_argument("unsupported browser video codec: " + feature.type);
                return std::make_shared<mpds::av::PassthroughSession>();
            });
        writers.emplace(id, std::move(writer));
        return static_cast<int>(id);
    } catch (const std::exception& e) { return fail("writer create", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_video(unsigned handle, const char* name,
                                                   int width, int height, int bitrate, int fps,
                                                   int keyframe_interval) {
    try {
        auto& writer = writing(handle);
        if (!name || !*name || writer.pending || writer.finalized ||
            width < 1 || height < 1 || bitrate < 1 || fps < 1 || keyframe_interval < 1)
            throw std::invalid_argument("invalid browser video encoder configuration");
        if (!writer.video.emplace(name, mpds::av::BrowserH264EncoderConfig{
                static_cast<unsigned>(width), static_cast<unsigned>(height),
                static_cast<unsigned>(bitrate), static_cast<unsigned>(fps),
                static_cast<unsigned>(keyframe_interval)}).second)
            throw std::invalid_argument("duplicate browser video encoder");
        return 0;
    } catch (const std::exception& e) { return fail("writer video", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_metadata(unsigned handle, const char* text, int length) {
    try {
        auto& writer = writing(handle);
        if (!text || length < 1 || writer.pending || writer.finalized)
            throw std::invalid_argument("invalid browser writer metadata");
        auto metadata = mpds::Metadata::parse(std::string_view(text, length));
        for (const auto& feature : metadata.features())
            writer.types.emplace(feature.name, feature.type);
        writer.pending = std::make_unique<mpds::utils::Task<void>>(
            writer.dataset->set_metadata(std::move(metadata)));
        writer.pending->start();
        return 0;
    } catch (const std::exception& e) { return fail("writer metadata", e); }
}

EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_row_begin(unsigned handle) {
    try {
        auto& writer = writing(handle);
        if (writer.pending || writer.finalized)
            throw std::logic_error("browser Dataset writer busy or finalized");
        writer_row_data[handle].clear();
        return 0;
    } catch (const std::exception& e) { return fail("writer row begin", e); }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_row_value(unsigned handle, const char* name,
                                                       const std::uint8_t* bytes, int size) {
    try {
        auto& writer = writing(handle);
        if (!name || !bytes || size < 0)
            throw std::invalid_argument("invalid browser writer feature");
        auto it = writer.types.find(name);
        if (it == writer.types.end())
            throw std::out_of_range("unknown MPDS feature: " + std::string(name));
        auto input = mpds::Bytes(bytes, bytes + size);
        mpds::Value value(std::move(input));
        if (!writer_row_data[handle].emplace(name, std::move(value)).second)
            throw std::invalid_argument("duplicate MPDS row feature");
        return 0;
    } catch (const std::exception& e) { return fail("writer row value", e); }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_row_tensor(unsigned handle,
                                                        const char* name, const char* dtype,
                                                        const std::uint32_t* shape, int ndim,
                                                        const std::uint8_t* bytes, int size) {
    try {
        auto& writer = writing(handle);
        if (!name || !dtype || !*dtype || !shape || ndim < 0 || !bytes || size < 0 ||
            writer.pending || writer.finalized)
            throw std::invalid_argument("invalid browser Tensor input");
        auto it = writer.types.find(name);
        if (it == writer.types.end() || it->second != "application/vnd.mpds.arraycodec")
            throw std::invalid_argument("Tensor feature not ArrayCodec: " + std::string(name));
        std::vector<std::size_t> dimensions;
        dimensions.reserve(ndim);
        for (int i = 0; i < ndim; ++i)
            dimensions.push_back(shape[i]);
        mpds::Tensor tensor(std::string(dtype), std::move(dimensions),
                            mpds::Bytes(bytes, bytes + size));
        if (!writer_row_data[handle].emplace(name, std::move(tensor)).second)
            throw std::invalid_argument("duplicate MPDS row Tensor");
        return 0;
    } catch (const std::exception& e) { return fail("writer tensor", e); }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_row_commit(unsigned handle,
                                                         std::int64_t numerator,
                                                         std::int64_t denominator) {
    try {
        auto& writer = writing(handle);
        if (writer.pending || writer.finalized)
            throw std::logic_error("browser writer busy");
        auto row = std::move(writer_row_data[handle]);
        writer_row_data.erase(handle);
        writer.pending = std::make_unique<mpds::utils::Task<void>>(
            writer.dataset->write(mpds::utils::Fraction(numerator, denominator), std::move(row)));
        writer.pending->start();
        return 0;
    } catch (const std::exception& e) { return fail("writer row", e); }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_finish(unsigned handle) {
    try {
        auto& writer = writing(handle);
        if (writer.pending || writer.finalized)
            throw std::logic_error("browser writer busy at finalize");
        writer.pending = std::make_unique<mpds::utils::Task<void>>(writer.dataset->close());
        writer.pending->start();
        writer.finalized = true;
        return 0;
    } catch (const std::exception& e) { return fail("writer finish", e); }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_poll(unsigned handle) {
    try {
        auto& writer = writing(handle);
        if (!writer.pending) throw std::logic_error("no pending writer operation");
        if (!writer.pending->ready()) return 0;
        writer.pending->await_resume();
        writer.pending.reset();
        return 1;
    } catch (const std::exception& e) { return fail("writer poll", e); }
}
EMSCRIPTEN_KEEPALIVE const std::uint8_t* mpds_browser_writer_bytes(unsigned handle) {
    try { return writing(handle).file->bytes().data(); }
    catch (...) { return nullptr; }
}
EMSCRIPTEN_KEEPALIVE int mpds_browser_writer_size(unsigned handle) {
    try {
        auto& writer = writing(handle);
        if (!writer.finalized || writer.pending)
            throw std::logic_error("browser writer not finalized");
        if (writer.file->size() > INT32_MAX)
            throw std::overflow_error("browser MP4 output too large");
        return static_cast<int>(writer.file->size());
    } catch (const std::exception& e) { return fail("writer size", e); }
}
EMSCRIPTEN_KEEPALIVE void mpds_browser_writer_destroy(unsigned handle) {
    writer_row_data.erase(handle);
    writers.erase(handle);
}
}
