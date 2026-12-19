// SPDX-License-Identifier: Apache-2.0
#include "mpds/container/mp4.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#ifdef __EMSCRIPTEN__
// GPAC's C headers include the Emscripten SDK inside an extern "C" block.
// Load the SDK's C++ templates first, outside that linkage scope.
#include <emscripten/emscripten.h>
#endif
#include <gpac/constants.h>
#include <gpac/isomedia.h>
#include <gpac/media_tools.h>
#include <gpac/mpeg4_odf.h>
#include <gpac/tools.h>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

// Workaround: GPAC does not initialize redirected capture output for empty movies.
// https://github.com/gpac/gpac/issues/4166
// This private symbol is available in our pinned, statically linked GPAC dependency.
extern "C" GF_Err FlushCaptureMode(GF_ISOFile* movie);

namespace mpds::container::detail {
class IOContext {
  public:
    std::shared_ptr<utils::FileIO> file;
    std::uint64_t pos = 0;
    bool writable;
    bool at_eof = false;
    std::exception_ptr io_failure;

    void check_io() const {
        if (io_failure)
            std::rethrow_exception(io_failure);
    }

    static IOContext* ctx(GF_FileIO* io) {
        return static_cast<IOContext*>(gf_fileio_get_udta(io));
    }

    static GF_FileIO* open(GF_FileIO* io, const char*, const char* mode, GF_Err* err) {
        auto* self = ctx(io);
        *err = GF_OK;
        if (!std::strcmp(mode, "probe"))
            return nullptr;
        if (!std::strcmp(mode, "close") || !std::strcmp(mode, "ref") || !std::strcmp(mode, "unref"))
            return io;
        if ((std::strchr(mode, 'w') || std::strchr(mode, 'a')) && !self->writable) {
            *err = GF_NOT_SUPPORTED;
            return nullptr;
        }
        self->pos = 0;
        self->at_eof = false;
        return io;
    }

    static GF_Err seek(GF_FileIO* io, u64 off, s32 whence) {
        auto* self = ctx(io);
        if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END)
            return GF_BAD_PARAM;

        try {
            const std::uint64_t base = whence == SEEK_SET   ? 0
                                       : whence == SEEK_CUR ? self->pos
                                                            : self->file->size();
            std::uint64_t target;
            if (whence != SEEK_SET && static_cast<s64>(off) < 0) {
                const auto delta = static_cast<u64>(-(static_cast<s64>(off) + 1)) + 1;
                if (delta > base)
                    return GF_BAD_PARAM;

                target = base - delta;
            } else {
                if (off > UINT64_MAX - base)
                    return GF_BAD_PARAM;

                target = base + off;
            }

            // GF_FileIO::tell returns signed 64-bit offsets. Reject positions
            // outside that domain rather than wrapping them into negative
            // offsets on the next GPAC seek.
            if (target > static_cast<u64>(INT64_MAX))
                return GF_BAD_PARAM;

            self->pos = target;
            self->at_eof = false;
        } catch (...) {
            self->io_failure = std::current_exception();
            // GPAC's callback ABI is C. Never unwind a user FileIO exception
            // through it; return the explicit I/O error instead.
            return GF_IO_ERR;
        }

        return GF_OK;
    }

    static u32 read(GF_FileIO* io, u8* data, u32 len) {
        auto* self = ctx(io);
        try {
            auto n = self->file->read_at(self->pos, {data, len});
            self->pos += n;
            if (len && n < len)
                self->at_eof = true;
            return static_cast<u32>(n);
        } catch (...) {
            self->io_failure = std::current_exception();
            return 0;
        }
    }

    static GF_Err block_out(void* data, u8* buffer, u32 length, void*, u32) {
        auto* self = static_cast<IOContext*>(data);
        try {
            self->file->write_at(self->pos, {buffer, length});
            self->pos += length;
            self->at_eof = false;
            return GF_OK;
        } catch (...) {
            self->io_failure = std::current_exception();
            return GF_IO_ERR;
        }
    }

    static GF_Err block_patch(void* data, u8* buffer, u32 length, u64 offset, Bool insert) {
        auto* self = static_cast<IOContext*>(data);
        try {
            if (insert) {
                // Move the tail backwards in bounded chunks before inserting.
                std::vector<u8> scratch(64 * 1024);
                auto end = self->file->size();
                if (offset > end)
                    return GF_BAD_PARAM;
                while (end > offset) {
                    const auto n =
                        static_cast<std::size_t>(std::min<u64>(scratch.size(), end - offset));
                    const auto got = self->file->read_at(end - n, {scratch.data(), n});
                    if (got != n) {
                        self->io_failure = std::make_exception_ptr(std::runtime_error(
                            "short FileIO read while patching MP4: offset=" +
                            std::to_string(end - n) + ", expected " + std::to_string(n) +
                            ", got " + std::to_string(got)));
                        return GF_IO_ERR;
                    }
                    self->file->write_at(end - n + length, {scratch.data(), n});
                    end -= n;
                }
                self->pos += length;
            }
            self->file->write_at(offset, {buffer, length});
            self->at_eof = false;
            return GF_OK;
        } catch (...) {
            self->io_failure = std::current_exception();
            return GF_IO_ERR;
        }
    }

    static s64 tell(GF_FileIO* io) {
        return static_cast<s64>(ctx(io)->pos);
    }

    static Bool eof(GF_FileIO* io) {
        // Match stdio's EOF indicator: a short read sets it, a seek clears
        // it. GPAC asks this while parsing individual fields; querying the
        // filesystem size here adds a stat syscall to those hot-path checks.
        auto* self = ctx(io);
        return (self->at_eof || self->io_failure) ? GF_TRUE : GF_FALSE;
    }
};

} // namespace mpds::container::detail

namespace mpds::container::detail {

std::uint32_t sample_entry_for_codec(std::string_view codec) {
    const auto sample_entry = codec.substr(0, codec.find('.'));
    if (sample_entry == "avc1") return GF_4CC('a', 'v', 'c', '1');
    if (sample_entry == "avc3") return GF_4CC('a', 'v', 'c', '3');
    if (sample_entry == "hvc1") return GF_4CC('h', 'v', 'c', '1');
    if (sample_entry == "hev1") return GF_4CC('h', 'e', 'v', '1');
    if (sample_entry == "av01") return GF_4CC('a', 'v', '0', '1');
    if (codec == "mp4v.6C") return GF_ISOM_SUBTYPE_MPEG4;
    throw std::invalid_argument("unsupported MP4 video codec: " + std::string(codec));
}

std::optional<codecs::VideoConfig> read_video_config(GF_ISOFile* file, u32 track, u32 description,
                                                     u32 format) {
    const bool avc = format == GF_4CC('a', 'v', 'c', '1') || format == GF_4CC('a', 'v', 'c', '3');
    const bool hevc = format == GF_4CC('h', 'v', 'c', '1') || format == GF_4CC('h', 'e', 'v', '1');
    const bool av1 = format == GF_4CC('a', 'v', '0', '1');
    if (!avc && !hevc && !av1 && format != GF_ISOM_SUBTYPE_MPEG4)
        return std::nullopt;

    std::vector<std::uint8_t> privdata;
    u8* bytes = nullptr;
    u32 size = 0;
    GF_Err err = GF_OK;
    if (avc) {
        if (auto* config = gf_isom_avc_config_get(file, track, description)) {
            err = gf_odf_avc_cfg_write(config, &bytes, &size);
            gf_odf_avc_cfg_del(config);
        }
    } else if (hevc) {
        if (auto* config = gf_isom_hevc_config_get(file, track, description)) {
            err = gf_odf_hevc_cfg_write(config, &bytes, &size);
            gf_odf_hevc_cfg_del(config);
        }
    } else if (av1) {
        if (auto* config = gf_isom_av1_config_get(file, track, description)) {
            err = gf_odf_av1_cfg_write(config, &bytes, &size);
            gf_odf_av1_cfg_del(config);
        }
    }
    if (err != GF_OK) {
        if (bytes)
            gf_free(bytes);
        throw std::runtime_error("MP4 decoder configuration serialization failed (track=" +
                                 std::to_string(track) + ", desc=" + std::to_string(description) +
                                 "): " + gf_error_to_string(err));
    }
    if (bytes) {
        privdata.assign(bytes, bytes + size);
        gf_free(bytes);
    }

    std::array<char, RFC6381_CODEC_NAME_SIZE_MAX> name{};
    if (const auto name_err = gf_media_get_rfc_6381_codec_name(file, track, description,
                                                               name.data(), GF_FALSE, GF_FALSE);
        name_err != GF_OK || !name[0])
        throw std::runtime_error("cannot determine MP4 RFC 6381 codec (track=" +
                                 std::to_string(track) + ", desc=" + std::to_string(description) +
                                 "): " + gf_error_to_string(name_err));
    u32 width = 0, height = 0;
    gf_isom_get_visual_info(file, track, description, &width, &height);
    return codecs::VideoConfig{
        .codec_id = name.data(),
        .codec_privdata = std::move(privdata),
        .width = width,
        .height = height,
    };
}

std::uint32_t read_u32(const std::vector<std::uint8_t>& data, std::size_t offset) {
    return std::uint32_t(data[offset]) << 24 | std::uint32_t(data[offset + 1]) << 16 |
           std::uint32_t(data[offset + 2]) << 8 | data[offset + 3];
}

void append_u32(std::vector<std::uint8_t>& data, std::uint32_t value) {
    data.insert(data.end(), {static_cast<u8>(value >> 24), static_cast<u8>(value >> 16),
                             static_cast<u8>(value >> 8), static_cast<u8>(value)});
}

void append_full_box(std::vector<std::uint8_t>& bytes, std::uint32_t box, std::span<const u8> payload) {
    if (payload.size() > UINT32_MAX - 12)
        throw std::invalid_argument("MP4 URI box too large: " + std::to_string(payload.size()) +
                                    " bytes");
    append_u32(bytes, static_cast<u32>(payload.size() + 12));
    append_u32(bytes, box);
    append_u32(bytes, 0);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
}

std::optional<codecs::DataConfig> read_data_config(GF_ISOFile* file, u32 track, u32 description,
                                                   u32 format) {
    if (format != GF_4CC('u', 'r', 'i', 'm'))
        return std::nullopt;

    auto* generic = gf_isom_get_generic_sample_description(file, track, description);
    if (!generic)
        throw std::runtime_error("cannot read MP4 URI sample description: track=" +
                                 std::to_string(track) + ", desc=" + std::to_string(description));

    std::vector<std::uint8_t> extension;
    if (generic->extension_buf && generic->extension_buf_size)
        extension.assign(generic->extension_buf,
                         generic->extension_buf + generic->extension_buf_size);
    const auto wrapped = generic->ext_box_wrap;
    gf_free(generic->extension_buf);
    gf_free(generic);
    if (wrapped)
        throw std::runtime_error("unsupported wrapped URI sample entry: track=" +
                                 std::to_string(track) + ", desc=" + std::to_string(description));

    codecs::DataConfig config;
    bool has_uri = false, has_init = false;
    for (std::size_t pos = 0; pos < extension.size();) {
        if (extension.size() - pos < 12)
            throw std::runtime_error("truncated MP4 URI box: remaining=" +
                                     std::to_string(extension.size() - pos) + " bytes");
        const auto size = read_u32(extension, pos);
        const auto type = read_u32(extension, pos + 4);
        if (size < 12 || size > extension.size() - pos || read_u32(extension, pos + 8))
            throw std::runtime_error("invalid MP4 URI box: size=" + std::to_string(size) +
                                     ", remaining=" + std::to_string(extension.size() - pos));
        const auto begin = extension.begin() + pos + 12;
        const auto end = extension.begin() + pos + size;
        if (type == GF_4CC('u', 'r', 'i', ' ')) {
            if (has_uri || begin == end || *(end - 1) != 0 ||
                std::find(begin, end - 1, 0) != end - 1)
                throw std::runtime_error("invalid MP4 codec URI: track=" + std::to_string(track) +
                                         ", desc=" + std::to_string(description));
            config.codec_uri.assign(begin, end - 1);
            has_uri = true;
        } else if (type == GF_4CC('u', 'r', 'i', 'I')) {
            if (has_init)
                throw std::runtime_error("duplicate MP4 URI initialization data: track=" +
                                         std::to_string(track) +
                                         ", desc=" + std::to_string(description));
            config.codec_privdata.assign(begin, end);
            has_init = true;
        }
        pos += size;
    }
    if (!has_uri || config.codec_uri.empty() || config.codec_uri.front() == ':' ||
        config.codec_uri.find(':') == std::string::npos)
        throw std::runtime_error("MP4 metadata codec requires an absolute URI: " +
                                 config.codec_uri);
    return config;
}

std::optional<codecs::CodecConfig> read_decoder_config(GF_ISOFile* file, u32 track, u32 index,
                                                       TrackKind kind) {
    const auto format = gf_isom_get_media_subtype(file, track, index);
    if (kind == TrackKind::Video) {
        if (auto config = read_video_config(file, track, index, format))
            return *std::move(config);
    } else if (kind == TrackKind::Data) {
        if (auto config = read_data_config(file, track, index, format))
            return *std::move(config);
    }
    return std::nullopt;
}

u32 create_mp4_sample_description(GF_ISOFile* file, u32 track, const codecs::CodecConfig& config) {
    u32 index = 0;
    GF_Err err = GF_OK;
    if (const auto* video = std::get_if<codecs::VideoConfig>(&config)) {
        const auto format = sample_entry_for_codec(video->codec_id);
        if (format == GF_ISOM_SUBTYPE_MPEG4) {
            auto* esd = gf_odf_desc_esd_new(SLPredef_MP4);
            if (!esd)
                throw std::bad_alloc();
            esd->decoderConfig->streamType = GF_STREAM_VISUAL;
            esd->decoderConfig->objectTypeIndication = GF_CODECID_JPEG;
            err = gf_isom_new_mpeg4_description(file, track, esd, nullptr, nullptr, &index);
            gf_odf_desc_del(reinterpret_cast<GF_Descriptor*>(esd));
        } else if (format == GF_4CC('a', 'v', 'c', '1') || format == GF_4CC('a', 'v', 'c', '3')) {
            auto* cfg = video->codec_privdata.empty()
                            ? nullptr
                            : gf_odf_avc_cfg_read(const_cast<u8*>(video->codec_privdata.data()),
                                                  video->codec_privdata.size());
            if (!cfg)
                throw std::invalid_argument("valid avcC required for " + video->codec_id + " (" +
                                            std::to_string(video->codec_privdata.size()) +
                                            " bytes)");
            err = gf_isom_avc_config_new(file, track, cfg, nullptr, nullptr, &index);
            gf_odf_avc_cfg_del(cfg);
        } else if (format == GF_4CC('h', 'v', 'c', '1') || format == GF_4CC('h', 'e', 'v', '1')) {
            auto* cfg = video->codec_privdata.empty()
                            ? nullptr
                            : gf_odf_hevc_cfg_read(const_cast<u8*>(video->codec_privdata.data()),
                                                   video->codec_privdata.size(), GF_FALSE);
            if (!cfg)
                throw std::invalid_argument("valid hvcC required for " + video->codec_id + " (" +
                                            std::to_string(video->codec_privdata.size()) +
                                            " bytes)");
            err = gf_isom_hevc_config_new(file, track, cfg, nullptr, nullptr, &index);
            gf_odf_hevc_cfg_del(cfg);
        } else if (format == GF_4CC('a', 'v', '0', '1')) {
            auto* cfg = video->codec_privdata.empty()
                            ? nullptr
                            : gf_odf_av1_cfg_read(const_cast<u8*>(video->codec_privdata.data()),
                                                  video->codec_privdata.size());
            if (!cfg)
                throw std::invalid_argument("valid av1C required for " + video->codec_id + " (" +
                                            std::to_string(video->codec_privdata.size()) +
                                            " bytes)");
            err = gf_isom_av1_config_new(file, track, cfg, nullptr, nullptr, &index);
            gf_odf_av1_cfg_del(cfg);
        }
        if (err == GF_OK && index && video->width && video->height) {
            if (const auto vis_err =
                    gf_isom_set_visual_info(file, track, index, video->width, video->height);
                vis_err != GF_OK)
                throw std::runtime_error("MP4 visual dimensions failed (" +
                                         std::to_string(video->width) + "x" +
                                         std::to_string(video->height) + "): " +
                                         gf_error_to_string(vis_err));
        }
    } else {
        const auto& data = std::get<codecs::DataConfig>(config);
        if (data.codec_uri.empty() || data.codec_uri.front() == ':' ||
            data.codec_uri.find(':') == std::string::npos ||
            data.codec_uri.find('\0') != std::string::npos)
            throw std::invalid_argument("data codec requires an absolute URI: " + data.codec_uri);
        std::vector<std::uint8_t> boxes(data.codec_uri.begin(), data.codec_uri.end());
        boxes.push_back(0);
        std::vector<std::uint8_t> extension;
        append_full_box(extension, GF_4CC('u', 'r', 'i', ' '), boxes);
        if (!data.codec_privdata.empty())
            append_full_box(extension, GF_4CC('u', 'r', 'i', 'I'), data.codec_privdata);
        GF_GenericSampleDescription desc{};
        desc.codec_tag = GF_4CC('u', 'r', 'i', 'm');
        desc.extension_buf = extension.data();
        desc.extension_buf_size = static_cast<u32>(extension.size());
        err = gf_isom_new_generic_sample_description(file, track, nullptr, nullptr, &desc, &index);
    }
    if (err != GF_OK || !index)
        throw std::runtime_error("MP4 sample description creation failed (track=" +
                                 std::to_string(track) + "): " + gf_error_to_string(err));
    return index;
}

} // namespace mpds::container::detail

namespace mpds::container {

using detail::IOContext;

namespace {
Timestamp checked_timestamp(__int128 value) {
    if (value < INT64_MIN || value > INT64_MAX)
        throw std::overflow_error("MP4 sample timestamp exceeds signed 64-bit range");
    return static_cast<Timestamp>(value);
}

Timestamp to_mp4_ticks(utils::Fraction value, std::uint32_t timescale) {
    const auto scaled = static_cast<__int128>(value.numerator()) * timescale;
    const auto denominator = value.denominator();
    if (scaled % denominator)
        throw std::invalid_argument("timestamp is not exactly representable on MP4 track clock: " +
                                    std::to_string(value.numerator()) + "/" +
                                    std::to_string(denominator) +
                                    " (timescale=" + std::to_string(timescale) + ")");
    return checked_timestamp(scaled / denominator);
}

Timestamp sample_time(u64 dts, s32 cts_offset, Timestamp origin) {
    return checked_timestamp(static_cast<__int128>(dts) + origin + cts_offset);
}

bool independently_decodable_avc(utils::FileIO& file, std::uint64_t sample_offset,
                                 std::size_t sample_length, const std::vector<std::uint8_t>& avcc) {
    if (avcc.size() < 5 || avcc[0] != 1)
        return false;
    const auto length_bytes = static_cast<std::size_t>((avcc[4] & 3) + 1);
    std::array<std::uint8_t, 512> prefetched{};
    const auto prefetch_len = std::min(sample_length, prefetched.size());
    std::size_t prefetched_got = 0;
    if (prefetch_len > 0) {
        prefetched_got = file.read_at(sample_offset, std::span(prefetched.data(), prefetch_len));
        if (prefetched_got != prefetch_len)
            throw std::runtime_error(
                "short FileIO read while checking AVC sync sample: offset=" +
                std::to_string(sample_offset) + ", expected " +
                std::to_string(prefetch_len) + ", got " + std::to_string(prefetched_got));
    }
    std::array<std::uint8_t, 5> header{};
    std::size_t offset = 0;
    bool idr = false;
    while (offset < sample_length) {
        if (sample_length - offset <= length_bytes)
            return false;
        const std::uint8_t* prefix_ptr = nullptr;
        if (offset + length_bytes + 1 <= prefetched_got) {
            prefix_ptr = prefetched.data() + offset;
        } else {
            auto prefix = std::span(header.data(), length_bytes + 1);
            const auto got = file.read_at(sample_offset + offset, prefix);
            if (got != prefix.size())
                throw std::runtime_error(
                    "short FileIO read while checking AVC sync sample: offset=" +
                    std::to_string(sample_offset + offset) + ", expected " +
                    std::to_string(prefix.size()) + ", got " + std::to_string(got));
            prefix_ptr = header.data();
        }
        std::size_t length = 0;
        for (std::size_t i = 0; i < length_bytes; ++i)
            length = (length << 8) | prefix_ptr[i];
        offset += length_bytes;
        if (length == 0 || length > sample_length - offset)
            return false;
        const auto nal_type = prefix_ptr[length_bytes] & 0x1f;
        if (nal_type >= 1 && nal_type <= 5) {
            if (nal_type != 5)
                return false;
            idr = true;
        }
        offset += length;
    }
    return idr;
}

class GpacRuntime {
  public:
    GpacRuntime() {
        if (const auto err = gf_sys_init(GF_MemTrackerNone, nullptr); err != GF_OK)
            throw std::runtime_error(std::string("GPAC initialization failed: ") +
                                     gf_error_to_string(err));
    }

    ~GpacRuntime() {
        gf_sys_close();
    }
};

void ensure_gpac_runtime() {
    // Thread-safe C++ static initialization, once per MPDS library instance.
    static GpacRuntime runtime;
}

std::mutex& gpac_handle_mutex() {
    // GPAC's gfio:// registry is process-global. Protect registrations and
    // removals, not sample reads on already-open independent handles.
    static std::mutex mutex;
    return mutex;
}

constexpr u32 track_name_box = GF_4CC('n', 'a', 'm', 'e');

std::optional<std::string> read_track_title(GF_ISOFile* file, u32 track) {
    const auto count = gf_isom_get_user_data_count(file, track, track_name_box, nullptr);
    if (!count)
        return std::nullopt;
    if (count != 1)
        throw std::invalid_argument("ambiguous MP4 track title: track=" + std::to_string(track) +
                                    ", count=" + std::to_string(count));
    u8* payload = nullptr;
    u32 length = 0;
    const auto error =
        gf_isom_get_user_data(file, track, track_name_box, nullptr, 1, &payload, &length);
    if (error != GF_OK)
        throw std::runtime_error("cannot read MP4 track title (track=" + std::to_string(track) +
                                 "): " + gf_error_to_string(error));
    std::unique_ptr<u8, decltype(&gf_free)> owned(payload, &gf_free);
    if (length < 4 || !payload || payload[0] || payload[1] || payload[2] || payload[3])
        throw std::invalid_argument("invalid MP4 track title: track=" + std::to_string(track) +
                                    ", length=" + std::to_string(length));
    std::string title(reinterpret_cast<const char*>(payload + 4), length - 4);
    if (title.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid MP4 track title (embedded NUL): track=" +
                                    std::to_string(track));
    return title;
}

void write_track_title(GF_ISOFile* file, u32 track, std::string_view title) {
    if (title.find('\0') != std::string_view::npos || title.size() > UINT32_MAX - 4)
        throw std::invalid_argument("invalid MP4 track title: track=" + std::to_string(track) +
                                    ", size=" + std::to_string(title.size()));
    std::vector<u8> payload(4 + title.size());
    std::copy(title.begin(), title.end(), payload.begin() + 4);
    if (const auto err = gf_isom_add_user_data(file, track, track_name_box, nullptr,
                                               payload.data(), static_cast<u32>(payload.size()));
        err != GF_OK)
        throw std::runtime_error("cannot write MP4 track title (track=" + std::to_string(track) +
                                 ", title=" + std::string(title) + "): " + gf_error_to_string(err));
}

} // namespace

class MP4Container::Backend {
  public:
    explicit Backend(std::shared_ptr<utils::FileIO> file, bool writable)
        : io{std::move(file), 0, writable, {}} {}

    detail::IOContext io;
    GF_FileIO* file_io = nullptr;
    GF_ISOFile* file = nullptr;
};

MP4Container::MP4Container(std::shared_ptr<utils::FileIO> file, Mode mode)
    : MP4Container(std::move(file), mode, {}) {}

MP4Container::MP4Container(std::shared_ptr<utils::FileIO> file, Mode mode,
                           std::shared_ptr<const ReadIndex> shared_index)
    : shared_index_(std::move(shared_index)),
      backend_(std::make_unique<Backend>(std::move(file), mode == Mode::Write)), mode_(mode) {
    if (!backend_->io.file)
        throw std::invalid_argument("null file-like object");
    std::lock_guard handle_lock(gpac_handle_mutex());
    try {
        ensure_gpac_runtime();
        if (mode == Mode::Read) {
            backend_->file_io =
                gf_fileio_new(nullptr, &backend_->io, IOContext::open, IOContext::seek,
                              IOContext::read, nullptr, IOContext::tell, IOContext::eof, nullptr);
            if (!backend_->file_io)
                throw std::runtime_error("gf_fileio_new failed");
            backend_->file =
                gf_isom_open(gf_fileio_url(backend_->file_io), GF_ISOM_OPEN_READ, nullptr);
        } else {
            // GPAC opens GF_FileIO in read mode even for capture writes:
            // https://github.com/gpac/gpac/issues/4167
            backend_->file = gf_isom_open("_gpac_isobmff_redirect", GF_ISOM_OPEN_WRITE, nullptr);
        }
        backend_->io.check_io();
        if (!backend_->file) {
            const auto error = gf_isom_last_error(nullptr);
            if (backend_->file_io)
                gf_fileio_del(backend_->file_io);
            backend_->file_io = nullptr;
            throw std::runtime_error(std::string("gf_isom_open failed (") +
                                     (mode == Mode::Read ? "read" : "write") + ", " +
                                     std::to_string(backend_->io.file->size()) +
                                     " bytes): " + gf_error_to_string(error));
        }
        if (mode == Mode::Write) {
            // Suppress GPAC progress output until MPDS has its own logging.
            gf_isom_set_progress_callback(backend_->file, [](void*, u64, u64) {}, nullptr);
            if (const auto err = gf_isom_set_write_callback(backend_->file, IOContext::block_out,
                                                            IOContext::block_patch, nullptr,
                                                            &backend_->io, 65536);
                err != GF_OK)
                throw std::runtime_error(std::string("gf_isom_set_write_callback failed: ") +
                                         gf_error_to_string(err));
        }
        if (mode == Mode::Read) {
            movie_timescale_ = gf_isom_get_timescale(backend_->file);
            if (movie_timescale_ == 0)
                movie_timescale_ = 1000;
        }
        const auto count = gf_isom_get_track_count(backend_->file);
        if (shared_index_) {
            if (mode_ != Mode::Read || count != shared_index_->tracks.size())
                throw std::invalid_argument(
                    "shared MP4 index does not match reader: file tracks=" + std::to_string(count) +
                    ", index tracks=" + std::to_string(shared_index_->tracks.size()));
            infos_ = shared_index_->tracks;
            origins_ = shared_index_->origins;
            for (u32 i = 1; i <= count; ++i) {
                std::vector<std::optional<codecs::CodecConfig>> descriptions;
                const auto n = gf_isom_get_sample_description_count(backend_->file, i);
                descriptions.reserve(n);
                for (u32 j = 1; j <= n; ++j)
                    descriptions.push_back(
                        detail::read_decoder_config(backend_->file, i, j, infos_[i - 1].kind));
                descriptions_.push_back(std::move(descriptions));
            }
        } else
            for (u32 i = 1; i <= count; ++i) {
                TrackInfo t;
                t.title = read_track_title(backend_->file, i);
                switch (gf_isom_get_media_type(backend_->file, i)) {
                case GF_4CC('v', 'i', 'd', 'e'):
                    t.kind = TrackKind::Video;
                    break;
                case GF_4CC('m', 'e', 't', 'a'):
                    t.kind = TrackKind::Data;
                    break;
                default:
                    t.kind = TrackKind::Other;
                    break;
                }
                t.timescale = gf_isom_get_media_timescale(backend_->file, i);
                const auto count = gf_isom_get_sample_description_count(backend_->file, i);
                std::vector<std::optional<codecs::CodecConfig>> descriptions;
                descriptions.reserve(count);
                for (u32 j = 1; j <= count; ++j)
                    descriptions.push_back(
                        detail::read_decoder_config(backend_->file, i, j, t.kind));
                descriptions_.push_back(std::move(descriptions));
                Timestamp origin = 0;
                const auto edits = gf_isom_get_edits_count(backend_->file, i);
                if (edits == 1) {
                    u64 time = 0, duration = 0, media_time = 0;
                    GF_ISOEditType mode{};
                    if (gf_isom_get_edit(backend_->file, i, 1, &time, &duration, &media_time,
                                         &mode) == GF_OK &&
                        mode == GF_ISOM_EDIT_NORMAL && time == 0 && media_time <= INT64_MAX)
                        origin = -static_cast<Timestamp>(media_time);
                } else if (edits == 2) {
                    u64 first_time = 0, delay = 0, first_media = 0;
                    u64 second_time = 0, second_duration = 0, second_media = 0;
                    GF_ISOEditType first_mode{}, second_mode{};
                    if (gf_isom_get_edit(backend_->file, i, 1, &first_time, &delay, &first_media,
                                         &first_mode) == GF_OK &&
                        gf_isom_get_edit(backend_->file, i, 2, &second_time, &second_duration,
                                         &second_media, &second_mode) == GF_OK &&
                        first_mode == GF_ISOM_EDIT_EMPTY && first_time == 0 &&
                        second_mode == GF_ISOM_EDIT_NORMAL && second_time == delay &&
                        second_media <= INT64_MAX && movie_timescale_ != 0 &&
                        (static_cast<__int128>(delay) * t.timescale) % movie_timescale_ == 0) {
                        const auto offset =
                            static_cast<__int128>(delay) * t.timescale / movie_timescale_ -
                            static_cast<__int128>(second_media);
                        if (offset >= INT64_MIN && offset <= INT64_MAX)
                            origin = static_cast<Timestamp>(offset);
                    }
                }
                origins_.push_back(origin);
                infos_.push_back(t);
            }
        active_sample_descriptions_.resize(infos_.size());
        indices_.resize(infos_.size());
        last_dts_.resize(infos_.size());
        sorted_indices_.resize(infos_.size(), false);
        sync_indices_.resize(infos_.size());
        sync_index_ready_.resize(infos_.size(), false);
        all_samples_sync_.resize(infos_.size(), false);
        backend_->io.check_io();
    } catch (...) {
        // The destructor does not run when construction throws. Release
        // any partially opened GPAC handles, including after malformed
        // MP4 metadata or a failing user FileIO callback.
        if (backend_->file) {
            gf_isom_close(backend_->file);
            backend_->file = nullptr;
        }
        if (backend_->file_io) {
            gf_fileio_del(backend_->file_io);
            backend_->file_io = nullptr;
        }
        throw;
    }
}

std::shared_ptr<MP4Container> MP4Container::fork_reader() {
    // Snapshot publication cannot race with same-instance index or sample
    // reads. Forked instances still use independent GPAC handles.
    std::lock_guard lock(mutex_);
    std::shared_ptr<const ReadIndex> snapshot;
    {
        if (mode_ != Mode::Read || finalized_)
            throw std::logic_error("only a readable MP4 can fork readers");
        if (!shared_index_) {
            auto built = std::make_shared<ReadIndex>();
            built->tracks = infos_;
            built->origins = origins_;
            const auto n = infos_.size();
            // Finish all fallible work before moving index storage.
            built->counts.reserve(n);
            built->decode_is_presentation.reserve(n);
            built->pts.reserve(n);
            built->all_sync.reserve(n);
            built->sync.reserve(n);
            for (TrackIndex track_index = 0; track_index < n; ++track_index) {
                const bool no_ctts =
                    !sorted_indices_[track_index] && decode_order_is_presentation_order(track_index);
                built->decode_is_presentation.push_back(no_ctts);
                if (!no_ctts)
                    ensure_pts_index(track_index);
                ensure_sync_index(track_index);
                built->counts.push_back(count_samples(track_index));
            }
            for (u32 i = 0;; ++i) {
                GF_QT_UDTAKey key{};
                if (gf_isom_enum_udta_keys(backend_->file, i, &key) != GF_OK)
                    break;
                if (key.type == GF_QT_KEY_UTF8 && key.name && key.value.string)
                    built->metadata.emplace(key.name, key.value.string);
            }
            for (TrackIndex track_index = 0; track_index < n; ++track_index) {
                built->pts.push_back(std::move(indices_[track_index]));
                built->all_sync.push_back(all_samples_sync_[track_index]);
                built->sync.push_back(std::move(sync_indices_[track_index]));
            }
            shared_index_ = std::move(built);
        }
        snapshot = shared_index_;
    }
    return std::shared_ptr<MP4Container>(new MP4Container(backend_->io.file, Mode::Read, snapshot));
}

MP4Container::~MP4Container() {
    std::lock_guard handle_lock(gpac_handle_mutex());
    if (backend_->file)
        gf_isom_close(backend_->file);
    if (backend_->file_io)
        gf_fileio_del(backend_->file_io);
}

TrackIndex MP4Container::add_track(const TrackInfo& info) {
    std::lock_guard lock(mutex_);
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error(finalized_ ? "MP4 container is finalized"
                                          : "MP4 container is not writable");
    if (!info.timescale || info.kind == TrackKind::Other)
        throw std::invalid_argument("supported track kind and positive timescale required: timescale=" +
                                    std::to_string(info.timescale));

    const auto lcm = static_cast<std::uint64_t>(movie_timescale_) /
                     std::gcd(movie_timescale_, info.timescale) * info.timescale;
    if (lcm > UINT32_MAX)
        throw std::invalid_argument(
            "track timescales have no exact 32-bit common clock: movie=" +
            std::to_string(movie_timescale_) + ", track=" + std::to_string(info.timescale));
    for (std::size_t i = 0; i < origins_.size(); ++i)
        if (origins_[i] > 0 && last_dts_[i] &&
            static_cast<__int128>(origins_[i]) * (lcm / infos_[i].timescale) > UINT64_MAX)
            throw std::overflow_error("MP4 movie clock cannot represent track origin: track=" +
                                      std::to_string(i) + ", origin=" + std::to_string(origins_[i]));

    const auto media_type =
        info.kind == TrackKind::Video ? GF_4CC('v', 'i', 'd', 'e') : GF_4CC('m', 'e', 't', 'a');
    const auto track = gf_isom_new_track(backend_->file, 0, media_type, info.timescale);
    if (!track)
        throw std::runtime_error(std::string("track creation failed: ") +
                                 gf_error_to_string(gf_isom_last_error(backend_->file)));
    if (info.title)
        write_track_title(backend_->file, track, *info.title);
    movie_timescale_ = static_cast<u32>(lcm);

    infos_.push_back(info);
    descriptions_.emplace_back();
    active_sample_descriptions_.push_back(0);
    indices_.emplace_back();
    last_dts_.emplace_back();
    last_decode_duration_.emplace_back();
    origins_.push_back(0);
    sorted_indices_.push_back(false);
    sync_indices_.emplace_back();
    sync_index_ready_.push_back(false);
    all_samples_sync_.push_back(false);
    return track - 1;
}

bool MP4Container::track_configured(TrackIndex index) const {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    return !descriptions_[index].empty();
}

void MP4Container::configure_track(TrackIndex index, const codecs::CodecConfig& config) {
    const auto kind = infos_[index].kind;
    if ((kind == TrackKind::Video) != std::holds_alternative<codecs::VideoConfig>(config))
        throw std::invalid_argument("decoder configuration does not match track kind: track=" +
                                    std::to_string(index));

    auto& descriptions = descriptions_[index];
    for (std::size_t i = 0; i < descriptions.size(); ++i) {
        if (descriptions[i] == config) {
            active_sample_descriptions_[index] = static_cast<u32>(i + 1);
            return;
        }
    }
    const auto id =
        detail::create_mp4_sample_description(backend_->file, static_cast<u32>(index + 1), config);
    if (id != descriptions.size() + 1)
        throw std::runtime_error("unexpected GPAC sample-description index: got " +
                                 std::to_string(id) + ", expected " +
                                 std::to_string(descriptions.size() + 1));
    descriptions.push_back(config);
    active_sample_descriptions_[index] = id;
}

void MP4Container::validate_timestamp(TrackIndex index, utils::Fraction timestamp) const {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    (void)to_mp4_ticks(timestamp, infos_[index].timescale);
}

void MP4Container::write(TrackIndex track_index, codecs::EncodedSample sample) {
    std::lock_guard lock(mutex_);
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error(finalized_ ? "MP4 container is finalized"
                                          : "MP4 container is not writable");
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown MP4 track index: " + std::to_string(track_index) +
                                " (tracks=" + std::to_string(infos_.size()) + ")");
    if (!sample.config && !sample.packet)
        throw std::invalid_argument("empty encoded sample: track=" + std::to_string(track_index));

    // Reject invalid clocks before persisting a new description.
    if (sample.packet) {
        const auto scale = infos_[track_index].timescale;
        (void)to_mp4_ticks(sample.packet->timestamp, scale);
        if (sample.packet->decode_timestamp)
            (void)to_mp4_ticks(*sample.packet->decode_timestamp, scale);
    }
    if (sample.config)
        configure_track(track_index, *sample.config);
    if (sample.packet)
        write_sample(track_index, std::move(*sample.packet),
                     active_sample_descriptions_[track_index]);
}

codecs::EncodedSample MP4Container::read(TrackIndex track_index, std::size_t sample_index,
                                         bool include_configuration) {
    std::lock_guard lock(mutex_);
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown MP4 track index: " + std::to_string(track_index) +
                                " (tracks=" + std::to_string(infos_.size()) + ")");
    if (infos_[track_index].kind == TrackKind::Other)
        throw std::invalid_argument("unsupported MP4 track kind: track=" +
                                    std::to_string(track_index));

    auto stored = read_sample(track_index, sample_index);
    const auto index = stored.description_index;
    const auto& descriptions = descriptions_[track_index];
    if (!index || index > descriptions.size())
        throw std::invalid_argument("invalid MP4 sample description index: " +
                                    std::to_string(index) + " (descriptions=" +
                                    std::to_string(descriptions.size()) + ")");

    // Always provide the new decoder config at a stsd transition, even when
    // the caller requests packet-only reads.
    if (!include_configuration && sample_index > 0 && descriptions.size() > 1) {
        u32 previous = 0;
        GF_ISOSample info{};
        if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track_index + 1),
                                        static_cast<u32>(sample_index), &previous, nullptr, &info))
            throw std::runtime_error("previous sample description lookup failed: track=" +
                                     std::to_string(track_index) +
                                     ", sample=" + std::to_string(sample_index - 1));
        include_configuration = previous != index;
    }
    return {
        .config = include_configuration ? descriptions[index - 1] : std::nullopt,
        .packet = std::move(stored.packet),
    };
}

std::vector<TrackInfo> MP4Container::tracks() const {
    std::lock_guard lock(mutex_);
    return infos_;
}

MP4Container::TrackKind MP4Container::track_kind(TrackIndex track) const {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    return infos_[track].kind;
}

std::optional<TrackIndex> MP4Container::find_track_by_title(std::string_view title) const {
    std::lock_guard lock(mutex_);
    std::optional<TrackIndex> result;
    for (TrackIndex i = 0; i < infos_.size(); ++i) {
        if (!infos_[i].title || *infos_[i].title != title)
            continue;
        if (result)
            throw std::invalid_argument("ambiguous MP4 track title: " + std::string(title));
        result = i;
    }
    return result;
}

void MP4Container::write_sample(TrackIndex index, Packet s, u32 description) {
    std::lock_guard lock(mutex_);
    backend_->io.check_io();
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error(finalized_ ? "MP4 container is finalized"
                                          : "MP4 container is not writable");
    const auto track = index < infos_.size() ? static_cast<u32>(index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    if (!track_configured(index))
        throw std::logic_error("cannot write samples before configuring MP4 track: track=" +
                               std::to_string(index));
    if (!description || description > descriptions_[index].size())
        throw std::invalid_argument("MP4 sample requires a valid sample-description index: " +
                                    std::to_string(description) + " (descriptions=" +
                                    std::to_string(descriptions_[index].size()) + ")");
    const auto i = static_cast<std::size_t>(track - 1);
    if (s.data.size() > UINT32_MAX)
        throw std::invalid_argument("MP4 sample exceeds 32-bit size limit: " +
                                    std::to_string(s.data.size()) + " bytes");
    if (s.duration)
        throw std::invalid_argument(
            "MP4 cannot store an independent per-sample presentation duration: track=" +
            std::to_string(index));
    GF_ISOSample sample{};
    const auto pts = to_mp4_ticks(s.timestamp, infos_[i].timescale);
    const auto dts = to_mp4_ticks(s.decode_timestamp.value_or(s.timestamp), infos_[i].timescale);
    std::optional<u32> duration;
    // ISO BMFF stts stores decode-time increments, not presentation durations.
    if (s.decode_duration) {
        const auto ticks = to_mp4_ticks(*s.decode_duration, infos_[i].timescale);
        if (ticks < 0 || ticks > UINT32_MAX)
            throw std::invalid_argument("invalid MP4 sample decode duration: " +
                                        std::to_string(ticks) + " ticks");
        duration = static_cast<u32>(ticks);
    }
    if (last_dts_[i].has_value() && dts < last_dts_[i].value())
        throw std::invalid_argument("DTS must be ordered: dts=" + std::to_string(dts) +
                                    " < last_dts=" + std::to_string(last_dts_[i].value()));
    if (last_dts_[i] && last_decode_duration_[i] &&
        static_cast<__int128>(dts) - *last_dts_[i] != *last_decode_duration_[i])
        throw std::invalid_argument(
            "MP4 decode duration conflicts with next DTS: delta=" +
            std::to_string(dts - *last_dts_[i]) +
            ", expected=" + std::to_string(*last_decode_duration_[i]));
    if (pts < 0)
        throw std::invalid_argument("negative presentation time is not supported: pts=" +
                                    std::to_string(pts));
    const auto origin = last_dts_[i].has_value() ? origins_[i] : dts;
    if (origin > 0 &&
        static_cast<__int128>(origin) * (movie_timescale_ / infos_[i].timescale) > UINT64_MAX)
        throw std::overflow_error("MP4 movie clock cannot represent sample origin: origin=" +
                                  std::to_string(origin));
    const auto offset = static_cast<__int128>(pts) - dts;
    if (offset < INT32_MIN || offset > INT32_MAX ||
        static_cast<__int128>(dts) - origin > UINT64_MAX)
        throw std::invalid_argument("unsupported DTS or CTS offset: pts=" + std::to_string(pts) +
                                    ", dts=" + std::to_string(dts) +
                                    ", origin=" + std::to_string(origin));
    sample.DTS = static_cast<u64>(dts - origin);
    sample.CTS_Offset = static_cast<s32>(offset);
    sample.data = s.data.data();
    sample.dataLength = static_cast<u32>(s.data.size());
    sample.IsRAP = s.type == PacketType::Key ? RAP : RAP_NO;
    const auto err = gf_isom_add_sample(backend_->file, track, description, &sample);
    backend_->io.check_io();
    if (err != GF_OK)
        throw std::runtime_error("sample append failed (track=" + std::to_string(index) + "): " +
                                 gf_error_to_string(err));
    if (duration) {
        if (const auto dur_err = gf_isom_set_last_sample_duration(backend_->file, track, *duration);
            dur_err != GF_OK)
            throw std::runtime_error("MP4 sample duration update failed (track=" +
                                     std::to_string(index) + ", duration=" +
                                     std::to_string(*duration) + "): " +
                                     gf_error_to_string(dur_err));
    }
    indices_[i].emplace_back(pts, static_cast<u32>(indices_[i].size() + 1));
    origins_[i] = origin;
    last_dts_[i] = dts;
    last_decode_duration_[i] = duration;
    sorted_indices_[i] = false;
    sync_index_ready_[i] = false;
    all_samples_sync_[i] = false;
}

bool MP4Container::decode_order_is_presentation_order(TrackIndex index) const {
    return mode_ == Mode::Read &&
           !gf_isom_has_time_offset(backend_->file, static_cast<u32>(index + 1));
}

void MP4Container::ensure_pts_index(TrackIndex index) {
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    if (shared_index_)
        return;
    const auto track = static_cast<u32>(index + 1);
    auto& entries = indices_[index];
    if (mode_ == Mode::Read && !sorted_indices_[index]) {
        // The cache is published only after a complete scan and sort.
        // A sample-info error cannot leave a truncated index behind.
        const auto sample_count = gf_isom_get_sample_count(backend_->file, track);
        std::vector<std::pair<Timestamp, u32>> built;
        built.reserve(sample_count);
        GF_ISOSample info{};
        for (u32 n = 1; n <= sample_count; ++n) {
            if (gf_isom_get_sample_info_ex(backend_->file, track, n, nullptr, nullptr, &info) ==
                nullptr)
                throw std::runtime_error("sample info failed: track=" + std::to_string(index) +
                                         ", sample=" + std::to_string(n - 1));
            built.emplace_back(sample_time(info.DTS, info.CTS_Offset, origins_[index]), n);
        }
        backend_->io.check_io();
        if (!decode_order_is_presentation_order(index))
            std::sort(built.begin(), built.end());
        entries.swap(built);
        sorted_indices_[index] = true;
    } else if (!sorted_indices_[index]) {
        std::sort(entries.begin(), entries.end());
        sorted_indices_[index] = true;
    }
}

std::optional<std::size_t>
MP4Container::find_sample_index(TrackIndex index, utils::Fraction timestamp, SearchMode mode) {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    const bool direct_pts =
        shared_index_ ? shared_index_->decode_is_presentation[index]
                      : (!sorted_indices_[index] && decode_order_is_presentation_order(index));
    if (direct_pts) {
        const auto count = count_samples(index);
        if (count == 0)
            return std::nullopt;
        if (mode == SearchMode::Before) {
            std::size_t lo = 0;
            std::size_t hi = count;
            while (lo < hi) {
                const auto mid = lo + (hi - lo) / 2;
                if (timestamp < presentation_time(index, mid))
                    hi = mid;
                else
                    lo = mid + 1;
            }
            return lo == 0 ? std::nullopt : std::optional{lo - 1};
        }
        std::size_t lo = 0;
        std::size_t hi = count;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (presentation_time(index, mid) < timestamp)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == count || (mode == SearchMode::Exact && presentation_time(index, lo) != timestamp))
            return std::nullopt;
        return lo;
    }
    ensure_pts_index(index);
    const auto& entries = shared_index_ ? shared_index_->pts[index] : indices_[index];
    const auto scale = infos_[index].timescale;
    if (mode == SearchMode::Before) {
        const auto found = std::upper_bound(
            entries.begin(), entries.end(), timestamp,
            [scale](utils::Fraction value, const auto& entry) {
                return value < utils::Fraction(entry.first, scale);
            });
        return found == entries.begin() ? std::nullopt
                                        : std::optional{std::prev(found)->second - 1};
    }
    const auto found = std::lower_bound(
        entries.begin(), entries.end(), timestamp,
        [scale](const auto& entry, utils::Fraction value) {
            return utils::Fraction(entry.first, scale) < value;
        });
    if (found == entries.end() ||
        (mode == SearchMode::Exact && utils::Fraction(found->first, scale) != timestamp))
        return std::nullopt;
    return found->second - 1;
}

utils::Fraction MP4Container::presentation_time(TrackIndex track, std::size_t sample_index) const {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size() || sample_index >= count_samples(track) ||
        sample_index >= UINT32_MAX)
        throw std::out_of_range("unknown MP4 sample: track=" + std::to_string(track) +
                                ", sample=" + std::to_string(sample_index));
    GF_ISOSample info{};
    if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track + 1),
                                    static_cast<u32>(sample_index + 1), nullptr, nullptr, &info))
        throw std::runtime_error("MP4 sample info failed: track=" + std::to_string(track) +
                                 ", sample=" + std::to_string(sample_index));
    return utils::Fraction(sample_time(info.DTS, info.CTS_Offset, origins_[track]),
                           infos_[track].timescale);
}

std::pair<utils::Fraction, std::size_t>
MP4Container::presentation_sample_at(TrackIndex track, std::size_t presentation_index) {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    const bool direct_pts =
        shared_index_ ? shared_index_->decode_is_presentation[track]
                      : (!sorted_indices_[track] && decode_order_is_presentation_order(track));
    if (direct_pts) {
        const auto count = count_samples(track);
        if (presentation_index >= count)
            throw std::out_of_range("MP4 presentation-order index out of range: " +
                                    std::to_string(presentation_index) +
                                    " (size=" + std::to_string(count) + ")");
        return {presentation_time(track, presentation_index), presentation_index};
    }
    ensure_pts_index(track);
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    if (presentation_index >= entries.size())
        throw std::out_of_range("MP4 presentation-order index out of range: " +
                                std::to_string(presentation_index) +
                                " (size=" + std::to_string(entries.size()) + ")");
    const auto& [timestamp, sample_index] = entries[presentation_index];
    return {utils::Fraction(timestamp, infos_[track].timescale), sample_index - 1};
}

std::size_t MP4Container::presentation_index_bound(TrackIndex track,
                                                   utils::Fraction timestamp,
                                                   bool upper, std::size_t first) {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    const bool direct_pts =
        shared_index_ ? shared_index_->decode_is_presentation[track]
                      : (!sorted_indices_[track] && decode_order_is_presentation_order(track));
    if (direct_pts) {
        const auto count = count_samples(track);
        if (first > count)
            throw std::out_of_range("MP4 presentation-order index out of range: " +
                                    std::to_string(first) +
                                    " (size=" + std::to_string(count) + ")");
        std::size_t lo = first;
        std::size_t hi = count;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            const auto mid_ts = presentation_time(track, mid);
            if (upper ? (timestamp < mid_ts) : !(mid_ts < timestamp))
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
    ensure_pts_index(track);
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    const auto scale = infos_[track].timescale;
    if (first > entries.size())
        throw std::out_of_range("MP4 presentation-order index out of range: " +
                                std::to_string(first) +
                                " (size=" + std::to_string(entries.size()) + ")");
    if (upper)
        return std::upper_bound(entries.begin() + first, entries.end(), timestamp,
                                [scale](utils::Fraction value, const auto& entry) {
                                    return value < utils::Fraction(entry.first, scale);
                                }) - entries.begin();
    return std::lower_bound(entries.begin() + first, entries.end(), timestamp,
                            [scale](const auto& entry, utils::Fraction value) {
                                const auto& [timestamp, sample_index] = entry;
                                return utils::Fraction(timestamp, scale) < value;
                            }) -
           entries.begin();
}

std::vector<utils::Fraction> MP4Container::presentation_times(TrackIndex track) {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    const bool direct_pts =
        shared_index_ ? shared_index_->decode_is_presentation[track]
                      : (!sorted_indices_[track] && decode_order_is_presentation_order(track));
    if (direct_pts) {
        const auto count = count_samples(track);
        const auto track_num = static_cast<u32>(track + 1);
        const auto scale = infos_[track].timescale;
        const auto origin = origins_[track];
        std::vector<utils::Fraction> result;
        result.reserve(count);
        GF_ISOSample info{};
        for (u32 n = 1; n <= count; ++n) {
            if (!gf_isom_get_sample_info_ex(backend_->file, track_num, n, nullptr, nullptr, &info))
                throw std::runtime_error("sample info failed: track=" + std::to_string(track) +
                                         ", sample=" + std::to_string(n - 1));
            result.emplace_back(sample_time(info.DTS, info.CTS_Offset, origin), scale);
        }
        backend_->io.check_io();
        return result;
    }
    ensure_pts_index(track);
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    std::vector<utils::Fraction> result;
    result.reserve(entries.size());
    for (const auto& [pts, sample_index] : entries)
        result.emplace_back(pts, infos_[track].timescale);
    return result;
}

std::size_t MP4Container::count_samples(TrackIndex index) const {
    std::lock_guard lock(mutex_);
    const auto track = index < infos_.size() ? static_cast<u32>(index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index: " + std::to_string(index) + " (tracks=" +
                                std::to_string(infos_.size()) + ")");
    if (shared_index_)
        return shared_index_->counts[index];
    const auto result = gf_isom_get_sample_count(backend_->file, track);
    backend_->io.check_io();
    return result;
}

MP4Container::StoredSample MP4Container::read_sample(TrackIndex track_index,
                                                     std::size_t sample_index) {
    std::lock_guard lock(mutex_);
    const auto track = track_index < infos_.size() ? static_cast<u32>(track_index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index: " + std::to_string(track_index) +
                                " (tracks=" + std::to_string(infos_.size()) + ")");
    const auto sample_count = count_samples(track_index);
    if (sample_index >= sample_count)
        throw std::out_of_range("sample index out of range: " + std::to_string(sample_index) +
                                " (track=" + std::to_string(track_index) +
                                ", count=" + std::to_string(sample_count) + ")");
    // There is no need to ask GPAC to resolve stsc when only one stsd entry
    // exists; keep the inexpensive single-description read path.
    u32 description = descriptions_[track_index].size() == 1 ? 1 : 0;
    const auto sample_num = static_cast<u32>(sample_index + 1);

    // Single-allocation fast path in Read mode: query offset/metadata via
    // gf_isom_get_sample_info_ex and read payload directly into the output vector.
    if (mode_ == Mode::Read) {
        GF_ISOSample info{};
        u64 data_offset = 0;
        if (gf_isom_get_sample_info_ex(backend_->file, track, sample_num,
                                       description ? nullptr : &description, &data_offset,
                                       &info) != nullptr) {
            backend_->io.check_io();
            if (info.dataLength == 0 || data_offset > 0) {
                if (!description || description > descriptions_[track_index].size())
                    throw std::runtime_error("invalid MP4 sample-description index: " +
                                             std::to_string(description) + " (track=" +
                                             std::to_string(track_index) + ", descriptions=" +
                                             std::to_string(descriptions_[track_index].size()) +
                                             ")");
                std::vector<std::uint8_t> payload;
                if (info.dataLength) {
                    payload.resize(info.dataLength);
                    const auto got = backend_->io.file->read_at(data_offset, payload);
                    if (got != info.dataLength)
                        throw std::runtime_error(
                            "short FileIO read while reading MP4 sample: track=" +
                            std::to_string(track_index) + ", sample=" +
                            std::to_string(sample_index) + ", expected " +
                            std::to_string(info.dataLength) + ", got " + std::to_string(got));
                }
                const auto dts =
                    checked_timestamp(static_cast<__int128>(info.DTS) + origins_[track_index]);
                const auto pts = sample_time(info.DTS, info.CTS_Offset, origins_[track_index]);
                const auto scale = infos_[track_index].timescale;
                Packet result{
                    .data = std::move(payload),
                    .timestamp = utils::Fraction(pts, scale),
                    // MP4 has no general per-sample presentation-duration field.
                    .duration = std::nullopt,
                    .type = info.IsRAP != 0 ? PacketType::Key : PacketType::Delta,
                    .decode_timestamp = utils::Fraction(dts, scale),
                    .decode_duration = utils::Fraction(
                        gf_isom_get_sample_duration(backend_->file, track, sample_num), scale),
                };
                return {.packet = std::move(result), .description_index = description};
            }
        }
    }

    auto* sample = gf_isom_get_sample(backend_->file, track, sample_num,
                                      description ? nullptr : &description);
    if (backend_->io.io_failure) {
        if (sample)
            gf_isom_sample_del(&sample);
        backend_->io.check_io();
    }
    if (!sample)
        throw std::runtime_error("sample read failed: track=" + std::to_string(track_index) +
                                 ", sample=" + std::to_string(sample_index) + " (" +
                                 gf_error_to_string(gf_isom_last_error(backend_->file)) + ")");
    try {
        const auto dts =
            checked_timestamp(static_cast<__int128>(sample->DTS) + origins_[track_index]);
        const auto pts = sample_time(sample->DTS, sample->CTS_Offset, origins_[track_index]);
        std::vector<std::uint8_t> payload;
        if (sample->dataLength) {
            if (!sample->data)
                throw std::runtime_error("MP4 sample has length but no data: track=" +
                                         std::to_string(track_index) +
                                         ", sample=" + std::to_string(sample_index) +
                                         ", length=" + std::to_string(sample->dataLength));
            const auto* begin = reinterpret_cast<const u8*>(sample->data);
            payload.assign(begin, begin + sample->dataLength);
        }
        if (!description || description > descriptions_[track_index].size())
            throw std::runtime_error("invalid MP4 sample-description index: " +
                                     std::to_string(description) + " (track=" +
                                     std::to_string(track_index) + ", descriptions=" +
                                     std::to_string(descriptions_[track_index].size()) + ")");
        const auto scale = infos_[track_index].timescale;
        Packet result{
            .data = std::move(payload),
            .timestamp = utils::Fraction(pts, scale),
            // MP4 has no general per-sample presentation-duration field.
            .duration = std::nullopt,
            .type = sample->IsRAP != 0 ? PacketType::Key : PacketType::Delta,
            .decode_timestamp = utils::Fraction(dts, scale),
            .decode_duration = utils::Fraction(
                gf_isom_get_sample_duration(backend_->file, track,
                                            static_cast<u32>(sample_index + 1)),
                scale),
        };
        gf_isom_sample_del(&sample);
        return {.packet = std::move(result), .description_index = description};
    } catch (...) {
        gf_isom_sample_del(&sample);
        throw;
    }
}

void MP4Container::ensure_sync_index(TrackIndex track_index) {
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track_index) +
                                " (tracks=" + std::to_string(infos_.size()) + ")");
    if (shared_index_ || sync_index_ready_[track_index])
        return;
    const auto track = static_cast<u32>(track_index + 1);
    const auto& descriptions = descriptions_[track_index];
    const bool single_description = descriptions.size() == 1;
    const auto sync_mode = gf_isom_has_sync_points(backend_->file, track);

    // Empty stss: no samples are sync points.
    if (sync_mode == 2) {
        sync_indices_[track_index].clear();
        all_samples_sync_[track_index] = false;
        sync_index_ready_[track_index] = true;
        return;
    }

    bool any_avc = false;
    if (infos_[track_index].kind == TrackKind::Video) {
        for (u32 d = 1; d <= descriptions.size(); ++d) {
            const auto fmt = gf_isom_get_media_subtype(backend_->file, track, d);
            if (fmt == GF_4CC('a', 'v', 'c', '1') || fmt == GF_4CC('a', 'v', 'c', '3')) {
                any_avc = true;
                break;
            }
        }
    }

    // No stss box means every sample is a sync point. For non-AVC tracks (including
    // all Data tracks and intra-only HEVC/AV1/MJPEG), represent this implicitly in O(1).
    if (sync_mode == 0 && !any_avc) {
        sync_indices_[track_index].clear();
        all_samples_sync_[track_index] = true;
        sync_index_ready_[track_index] = true;
        return;
    }

    std::vector<std::size_t> built;
    const auto n = count_samples(track_index);
    if (sync_mode == 1)
        built.reserve(gf_isom_get_sync_point_count(backend_->file, track));
    else
        built.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (sync_mode == 0 ||
            gf_isom_get_sample_sync(backend_->file, track, static_cast<u32>(i + 1))) {
            u32 description = single_description ? 1 : 0;
            GF_ISOSample info{};
            u64 sample_offset = 0;
            if (!single_description &&
                !gf_isom_get_sample_info_ex(backend_->file, track, static_cast<u32>(i + 1),
                                            &description, &sample_offset, &info))
                throw std::runtime_error("MP4 sync sample description lookup failed: track=" +
                                         std::to_string(track_index) +
                                         ", sample=" + std::to_string(i));
            if (!description || description > descriptions.size())
                throw std::runtime_error("invalid MP4 sync sample-description index: " +
                                         std::to_string(description) + " (track=" +
                                         std::to_string(track_index) + ", descriptions=" +
                                         std::to_string(descriptions.size()) + ")");
            const bool avc =
                any_avc && (single_description || [&] {
                    const auto format =
                        gf_isom_get_media_subtype(backend_->file, track, description);
                    return format == GF_4CC('a', 'v', 'c', '1') ||
                           format == GF_4CC('a', 'v', 'c', '3');
                }());
            // An MP4 stss entry can refer to an open-GOP recovery picture,
            // not an independently decodable IDR. Without its roll/preroll
            // dependencies, beginning there silently loses requested frames.
            // Only AVC IDR access units are safe restart points for now.
            if (avc) {
                if (!descriptions[description - 1])
                    continue;
                if (single_description &&
                    !gf_isom_get_sample_info_ex(backend_->file, track, static_cast<u32>(i + 1),
                                                 nullptr, &sample_offset, &info))
                    throw std::runtime_error("AVC sync sample info failed: track=" +
                                             std::to_string(track_index) +
                                             ", sample=" + std::to_string(i));
                if (!independently_decodable_avc(
                        *backend_->io.file, sample_offset, info.dataLength,
                        std::get<codecs::VideoConfig>(*descriptions[description - 1])
                            .codec_privdata))
                    continue;
            }
            built.push_back(i);
        }
    }
    backend_->io.check_io();
    sync_indices_[track_index].swap(built);
    all_samples_sync_[track_index] = false;
    sync_index_ready_[track_index] = true;
}

std::optional<std::size_t> MP4Container::find_sync_sample_index(TrackIndex track_index,
                                                                std::size_t sample_index) const {
    std::lock_guard lock(mutex_);
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown track index: " + std::to_string(track_index) +
                                " (tracks=" + std::to_string(infos_.size()) + ")");
    const auto sample_count = count_samples(track_index);
    if (sample_index >= sample_count)
        throw std::out_of_range("sample index out of range: " + std::to_string(sample_index) +
                                " (track=" + std::to_string(track_index) +
                                ", count=" + std::to_string(sample_count) + ")");
    if (!shared_index_)
        const_cast<MP4Container*>(this)->ensure_sync_index(track_index);
    const bool all_sync =
        shared_index_ ? shared_index_->all_sync[track_index] : all_samples_sync_[track_index];
    if (all_sync)
        return sample_index;
    const auto& indices =
        shared_index_ ? shared_index_->sync[track_index] : sync_indices_[track_index];
    const auto next = std::upper_bound(indices.begin(), indices.end(), sample_index);
    if (next != indices.begin())
        return *std::prev(next);
    return std::nullopt;
}

std::optional<std::size_t> MP4Container::find_decode_start_index(TrackIndex track,
                                                                std::size_t target_index) const {
    std::lock_guard lock(mutex_);
    const auto target_pts = presentation_time(track, target_index);
    auto sync = find_sync_sample_index(track, target_index);
    while (sync && *sync > 0 && presentation_time(track, *sync) > target_pts)
        sync = find_sync_sample_index(track, *sync - 1);
    return sync;
}

std::optional<std::string> MP4Container::metadata(std::string_view name) const {
    std::lock_guard lock(mutex_);
    if (shared_index_) {
        const auto it = shared_index_->metadata.find(std::string(name));
        if (it == shared_index_->metadata.end())
            return std::nullopt;
        const auto& [key, value] = *it;
        return value;
    }
    for (u32 i = 0;; ++i) {
        GF_QT_UDTAKey key{};
        if (gf_isom_enum_udta_keys(backend_->file, i, &key) != GF_OK)
            break;
        if (key.name != nullptr && key.value.string != nullptr && name == key.name &&
            key.type == GF_QT_KEY_UTF8) {
            backend_->io.check_io();
            return std::string(key.value.string);
        }
    }
    backend_->io.check_io();
    return std::nullopt;
}

void MP4Container::set_metadata(std::string_view name, std::string_view value) {
    std::lock_guard lock(mutex_);
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error(finalized_ ? "MP4 container is finalized"
                                          : "MP4 container is not writable");
    std::string key_name(name);
    std::string text(value);
    GF_QT_UDTAKey key{};
    key.name = key_name.c_str();
    key.ns = GF_4CC('m', 'd', 't', 'a');
    key.type = GF_QT_KEY_UTF8;
    key.value.string = text.c_str();
    const auto err = gf_isom_set_qt_key(backend_->file, &key);
    if (err != GF_OK)
        throw std::runtime_error("MP4 metadata write failed (key=" + key_name + "): " +
                                 gf_error_to_string(err));
}

void MP4Container::finalize() {
    std::lock_guard lock(mutex_);
    if (finalized_)
        return;
    if (backend_->file) {
        if (mode_ == Mode::Write) {
            if (const auto ts_err = gf_isom_set_timescale(backend_->file, movie_timescale_);
                ts_err != GF_OK)
                throw std::runtime_error("movie timescale setup failed (timescale=" +
                                         std::to_string(movie_timescale_) + "): " +
                                         gf_error_to_string(ts_err));
            for (std::size_t i = 0; i < origins_.size(); ++i) {
                if (origins_[i] == 0 || !last_dts_[i].has_value())
                    continue;
                const auto track = static_cast<u32>(i + 1);
                const auto scale = movie_timescale_ / infos_[i].timescale;
                if (origins_[i] < 0) {
                    // Move the decode timeline into unsigned MP4 media time.
                    // An edit starting after the preroll maps presentation time
                    // zero back to the caller's original zero, without moving PTS.
                    const auto skip = -static_cast<__int128>(origins_[i]);
                    const auto media_duration =
                        static_cast<__int128>(gf_isom_get_media_duration(backend_->file, track));
                    if (skip >= media_duration)
                        throw std::invalid_argument(
                            "negative DTS exceeds MP4 media duration: track=" + std::to_string(i) +
                            ", origin=" + std::to_string(origins_[i]) + ", media_duration=" +
                            std::to_string(static_cast<std::uint64_t>(media_duration)));
                    const auto duration = (media_duration - skip) * scale;
                    if (duration > UINT64_MAX)
                        throw std::overflow_error("edit list duration overflow: track=" +
                                                  std::to_string(i));
                    if (const auto edit_err =
                            gf_isom_set_edit(backend_->file, track, 0, static_cast<u64>(duration),
                                             static_cast<u64>(skip), GF_ISOM_EDIT_NORMAL);
                        edit_err != GF_OK)
                        throw std::runtime_error("negative DTS media edit creation failed (track=" +
                                                 std::to_string(i) + "): " +
                                                 gf_error_to_string(edit_err));
                    continue;
                }
                const auto delay = static_cast<__int128>(origins_[i]) * scale;
                const auto duration =
                    static_cast<__int128>(gf_isom_get_media_duration(backend_->file, track)) *
                    scale;
                if (delay > UINT64_MAX || duration > UINT64_MAX)
                    throw std::overflow_error("edit list duration overflow: track=" +
                                              std::to_string(i));
                const auto empty_err =
                    gf_isom_set_edit(backend_->file, track, 0, static_cast<u64>(delay),
                                     static_cast<u64>(-1), GF_ISOM_EDIT_EMPTY);
                if (empty_err != GF_OK && empty_err != GF_EOS)
                    throw std::runtime_error("empty edit creation failed (track=" +
                                             std::to_string(i) + "): " +
                                             gf_error_to_string(empty_err));
                if (const auto edit_err =
                        gf_isom_set_edit(backend_->file, track, static_cast<u64>(delay),
                                         static_cast<u64>(duration), 0, GF_ISOM_EDIT_NORMAL);
                    edit_err != GF_OK)
                    throw std::runtime_error("media edit creation failed (track=" +
                                             std::to_string(i) + "): " +
                                             gf_error_to_string(edit_err));
            }
            // Workaround: closing a sample-free redirected capture otherwise writes nothing.
            // https://github.com/gpac/gpac/issues/4166
            // Already initialized captures are unaffected.
            if (const auto flush_err = FlushCaptureMode(backend_->file); flush_err != GF_OK)
                throw std::runtime_error(std::string("MP4 capture initialization failed: ") +
                                         gf_error_to_string(flush_err));
        }
        const auto err = gf_isom_close(backend_->file);
        backend_->file = nullptr;
        backend_->io.check_io();
        if (err != GF_OK)
            throw std::runtime_error(std::string("MP4 finalize failed: ") +
                                     gf_error_to_string(err));
    }
    if (mode_ == Mode::Write) {
        // The writer's FileIO is a new MP4 destination. Reusing a storage
        // object must not leave bytes from the preceding file after moov.
        // block_out advances pos and block_patch accounts for insertions.
        backend_->io.file->truncate(backend_->io.pos);
    }
    backend_->io.file->flush();
    finalized_ = true;
}
} // namespace mpds::container
