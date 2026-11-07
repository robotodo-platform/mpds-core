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
#include <stdexcept>

namespace mpds::av::detail {
class IOContext {
  public:
    std::shared_ptr<utils::FileIO> file;
    std::uint64_t pos = 0;
    bool writable;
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
                    if (self->file->read_at(end - n, {scratch.data(), n}) != n) {
                        self->io_failure = std::make_exception_ptr(
                            std::runtime_error("short FileIO read while patching MP4"));
                        return GF_IO_ERR;
                    }
                    self->file->write_at(end - n + length, {scratch.data(), n});
                    end -= n;
                }
                self->pos += length;
            }
            self->file->write_at(offset, {buffer, length});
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
        auto* s = ctx(io);
        try {
            return s->pos >= s->file->size() ? GF_TRUE : GF_FALSE;
        } catch (...) {
            s->io_failure = std::current_exception();
            // EOF is boolean in GPAC's FileIO contract; an underlying error
            // cannot be reported here, but must never escape the C callback.
            return GF_TRUE;
        }
    }
};

} // namespace mpds::av::detail

namespace mpds::av::detail {

bool read_mp4_codec_info(GF_ISOFile* file, u32 track, u32 index, SampleDescription& description) {
    if (auto* decoder_config = gf_isom_get_decoder_config(file, track, index)) {
        description.object_type = decoder_config->objectTypeIndication;
        gf_odf_desc_del(reinterpret_cast<GF_Descriptor*>(decoder_config));
    }
    const auto entry = description.format;
    u8* bytes = nullptr;
    u32 size = 0;
    GF_Err err = GF_OK;
    const bool avc = entry == GF_4CC('a', 'v', 'c', '1') || entry == GF_4CC('a', 'v', 'c', '3');
    const bool hevc = entry == GF_4CC('h', 'v', 'c', '1') || entry == GF_4CC('h', 'e', 'v', '1');
    const bool av1 = entry == GF_4CC('a', 'v', '0', '1');
    if (avc) {
        if (auto* cfg = gf_isom_avc_config_get(file, track, index)) {
            err = gf_odf_avc_cfg_write(cfg, &bytes, &size);
            gf_odf_avc_cfg_del(cfg);
        }
    } else if (hevc) {
        if (auto* cfg = gf_isom_hevc_config_get(file, track, index)) {
            err = gf_odf_hevc_cfg_write(cfg, &bytes, &size);
            gf_odf_hevc_cfg_del(cfg);
        }
    } else if (av1) {
        if (auto* cfg = gf_isom_av1_config_get(file, track, index)) {
            err = gf_odf_av1_cfg_write(cfg, &bytes, &size);
            gf_odf_av1_cfg_del(cfg);
        }
    }
    if (err != GF_OK) {
        if (bytes != nullptr)
            gf_free(bytes);
        throw std::runtime_error("MP4 codec configuration serialization failed");
    }
    if (bytes != nullptr) {
        description.codec_privdata.assign(bytes, bytes + size);
        gf_free(bytes);
    }
    gf_isom_get_visual_info(file, track, index, &description.width, &description.height);
    return avc || hevc || av1 || entry == GF_ISOM_SUBTYPE_MPEG4;
}

std::uint32_t read_u32(const Bytes& bytes, std::size_t pos) {
    return static_cast<std::uint32_t>(bytes[pos]) << 24 |
           static_cast<std::uint32_t>(bytes[pos + 1]) << 16 |
           static_cast<std::uint32_t>(bytes[pos + 2]) << 8 | bytes[pos + 3];
}

std::uint64_t read_u64(const Bytes& bytes, std::size_t pos) {
    return static_cast<std::uint64_t>(read_u32(bytes, pos)) << 32 | read_u32(bytes, pos + 4);
}

void append_u32(Bytes& bytes, std::uint32_t value) {
    bytes.insert(bytes.end(), {static_cast<u8>(value >> 24), static_cast<u8>(value >> 16),
                               static_cast<u8>(value >> 8), static_cast<u8>(value)});
}

void append_full_box(Bytes& output, std::uint32_t type, std::span<const u8> payload) {
    if (payload.size() > UINT32_MAX - 12)
        throw std::invalid_argument("MP4 URI box exceeds 32-bit size");
    append_u32(output, static_cast<std::uint32_t>(payload.size() + 12));
    append_u32(output, type);
    append_u32(output, 0); // FullBox version 0, flags 0
    output.insert(output.end(), payload.begin(), payload.end());
}

void parse_uri_boxes(SampleDescription& desc) {
    bool has_uri = false;
    for (std::size_t pos = 0; pos < desc.extension.size();) {
        if (desc.extension.size() - pos < 8)
            throw std::runtime_error("truncated MP4 URI sample-entry box");
        const auto size32 = read_u32(desc.extension, pos);
        const auto type = read_u32(desc.extension, pos + 4);
        std::size_t header = 8;
        std::uint64_t size = size32;
        if (size32 == 1) {
            if (desc.extension.size() - pos < 16)
                throw std::runtime_error("truncated extended MP4 URI box");
            size = read_u64(desc.extension, pos + 8);
            header = 16;
        } else if (size32 == 0) {
            size = desc.extension.size() - pos;
        }
        if (size < header || size > desc.extension.size() - pos)
            throw std::runtime_error("invalid MP4 URI sample-entry box size");
        if (type == GF_4CC('u', 'r', 'i', ' ') || type == GF_4CC('u', 'r', 'i', 'I')) {
            if (size < header + 4 || read_u32(desc.extension, pos + header) != 0)
                throw std::runtime_error("unsupported MP4 URI box version or flags");
            const auto begin = desc.extension.begin() + pos + header + 4;
            const auto end = desc.extension.begin() + pos + static_cast<std::size_t>(size);
            if (type == GF_4CC('u', 'r', 'i', ' ')) {
                if (has_uri || begin == end || *(end - 1) != 0 ||
                    std::find(begin, end - 1, 0) != end - 1)
                    throw std::runtime_error("invalid MP4 URI identifier");
                desc.uri.assign(begin, end - 1);
                has_uri = true;
            } else {
                if (desc.initialization_data)
                    throw std::runtime_error("duplicate MP4 URI initialization box");
                desc.initialization_data = Bytes(begin, end);
            }
        }
        pos += static_cast<std::size_t>(size);
    }
    if (!has_uri || desc.uri.find(':') == std::string::npos || desc.uri.front() == ':')
        throw std::runtime_error("MP4 urim requires an absolute URI");
}

void read_metadata_description(GF_ISOFile* file, u32 track, u32 index,
                               SampleDescription& description) {
    const char *a = nullptr, *b = nullptr, *c = nullptr;
    if (description.format == GF_ISOM_SUBTYPE_METT) {
        if (gf_isom_stxt_get_description(file, track, index, &a, &b, &c) != GF_OK)
            throw std::runtime_error("cannot read MP4 text metadata description");
        if (a)
            description.mime_type = a;
        if (b)
            description.content_encoding = b;
        if (c)
            description.text_config = c;
    } else if (description.format == GF_ISOM_SUBTYPE_METX) {
        if (gf_isom_get_xml_metadata_description(file, track, index, &a, &b, &c) != GF_OK)
            throw std::runtime_error("cannot read MP4 XML metadata description");
        if (a)
            description.xml_namespace = a;
        if (b)
            description.schema_location = b;
        if (c)
            description.content_encoding = c;
    } else if (auto* generic = gf_isom_get_generic_sample_description(file, track, index)) {
        if (generic->extension_buf && generic->extension_buf_size)
            description.extension.assign(generic->extension_buf,
                                         generic->extension_buf + generic->extension_buf_size);
        description.extension_box_type = generic->ext_box_wrap;
        gf_free(generic->extension_buf);
        gf_free(generic);
        if (description.format == GF_4CC('u', 'r', 'i', 'm'))
            parse_uri_boxes(description);
    } else if (description.format == GF_4CC('u', 'r', 'i', 'm')) {
        throw std::runtime_error("cannot read MP4 URI metadata description");
    }
}

std::string rfc6381_codec_name(GF_ISOFile* file, u32 track, u32 sample_description) {
    std::array<char, RFC6381_CODEC_NAME_SIZE_MAX> codec{};
    const auto error = gf_media_get_rfc_6381_codec_name(file, track, sample_description,
                                                        codec.data(), GF_FALSE, GF_FALSE);
    if (error != GF_OK || codec.front() == '\0')
        throw std::runtime_error("cannot determine MP4 RFC 6381 codec string");
    return codec.data();
}

u32 create_mp4_sample_description(GF_ISOFile* file, u32 track, const SampleDescription& info) {
    u32 description = 0;
    GF_Err err = GF_OK;
    if (info.format == GF_ISOM_SUBTYPE_METT) {
        if (info.mime_type.empty())
            throw std::invalid_argument("mett requires a MIME format");
        err = gf_isom_new_stxt_description(
            file, track, info.format, info.mime_type.c_str(),
            info.content_encoding.empty() ? nullptr : info.content_encoding.c_str(),
            info.text_config.empty() ? nullptr : info.text_config.c_str(), &description);
    } else if (info.format == GF_ISOM_SUBTYPE_METX) {
        if (info.xml_namespace.empty())
            throw std::invalid_argument("metx requires an XML namespace");
        err = gf_isom_new_xml_metadata_description(
            file, track, info.xml_namespace.c_str(),
            info.schema_location.empty() ? nullptr : info.schema_location.c_str(),
            info.content_encoding.empty() ? nullptr : info.content_encoding.c_str(), &description);
    } else if (info.format == GF_ISOM_SUBTYPE_MPEG4 && info.object_type == GF_CODECID_JPEG) {
        auto* esd = gf_odf_desc_esd_new(SLPredef_MP4);
        if (!esd)
            throw std::bad_alloc();
        esd->decoderConfig->streamType = GF_STREAM_VISUAL;
        esd->decoderConfig->objectTypeIndication = GF_CODECID_JPEG;
        err = gf_isom_new_mpeg4_description(file, track, esd, nullptr, nullptr, &description);
        gf_odf_desc_del(reinterpret_cast<GF_Descriptor*>(esd));
    } else if (info.format == GF_4CC('a', 'v', 'c', '1') ||
               info.format == GF_4CC('a', 'v', 'c', '3')) {
        auto* cfg = info.codec_privdata.empty()
                        ? nullptr
                        : gf_odf_avc_cfg_read(const_cast<u8*>(info.codec_privdata.data()),
                                              info.codec_privdata.size());
        if (cfg == nullptr)
            throw std::invalid_argument("valid avcC required");
        err = gf_isom_avc_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_avc_cfg_del(cfg);
    } else if (info.format == GF_4CC('h', 'v', 'c', '1') ||
               info.format == GF_4CC('h', 'e', 'v', '1')) {
        auto* cfg = info.codec_privdata.empty()
                        ? nullptr
                        : gf_odf_hevc_cfg_read(const_cast<u8*>(info.codec_privdata.data()),
                                               info.codec_privdata.size(), GF_FALSE);
        if (cfg == nullptr)
            throw std::invalid_argument("valid hvcC required");
        err = gf_isom_hevc_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_hevc_cfg_del(cfg);
    } else if (info.format == GF_4CC('a', 'v', '0', '1')) {
        auto* cfg = info.codec_privdata.empty()
                        ? nullptr
                        : gf_odf_av1_cfg_read(const_cast<u8*>(info.codec_privdata.data()),
                                              info.codec_privdata.size());
        if (cfg == nullptr)
            throw std::invalid_argument("valid av1C required");
        err = gf_isom_av1_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_av1_cfg_del(cfg);
    } else {
        GF_GenericSampleDescription desc{};
        desc.codec_tag = info.format;
        desc.width = info.width;
        desc.height = info.height;
        Bytes uri_boxes;
        if (info.format == GF_4CC('u', 'r', 'i', 'm')) {
            if (info.extension.empty()) {
                if (info.uri.empty() || info.uri.front() == ':' ||
                    info.uri.find(':') == std::string::npos ||
                    info.uri.find('\0') != std::string::npos || info.extension_box_type)
                    throw std::invalid_argument("urim requires an absolute URI");
                Bytes uri(info.uri.begin(), info.uri.end());
                uri.push_back(0);
                append_full_box(uri_boxes, GF_4CC('u', 'r', 'i', ' '), uri);
                if (info.initialization_data)
                    append_full_box(uri_boxes, GF_4CC('u', 'r', 'i', 'I'),
                                    *info.initialization_data);
            } else {
                // Remux preserves unknown child boxes; never silently ignore
                // edits to the separately exposed URI or initialization fields.
                SampleDescription parsed = info;
                parsed.uri.clear();
                parsed.initialization_data.reset();
                parse_uri_boxes(parsed);
                if ((!info.uri.empty() && info.uri != parsed.uri) ||
                    (info.initialization_data &&
                     info.initialization_data != parsed.initialization_data))
                    throw std::invalid_argument("urim fields conflict with opaque extension");
            }
        }
        const auto& extension = uri_boxes.empty() ? info.extension : uri_boxes;
        if (!extension.empty()) {
            if (extension.size() > UINT32_MAX)
                throw std::invalid_argument("MP4 sample-entry extension too large");
            desc.extension_buf = const_cast<u8*>(extension.data());
            desc.extension_buf_size = static_cast<u32>(extension.size());
            desc.ext_box_wrap = info.extension_box_type;
        }
        err = gf_isom_new_generic_sample_description(file, track, nullptr, nullptr, &desc,
                                                     &description);
    }
    if (err != GF_OK || description == 0)
        throw std::runtime_error("sample description creation failed");
    if (info.width != 0 && info.height != 0 &&
        gf_isom_set_visual_info(file, track, description, info.width, info.height) != GF_OK)
        throw std::runtime_error("visual dimensions failed");
    return description;
}

} // namespace mpds::av::detail

namespace mpds::av {

using detail::IOContext;

namespace {
Timestamp checked_timestamp(__int128 value) {
    if (value < INT64_MIN || value > INT64_MAX)
        throw std::overflow_error("MP4 sample timestamp exceeds signed 64-bit range");
    return static_cast<Timestamp>(value);
}

Timestamp sample_time(u64 dts, s32 cts_offset, Timestamp origin) {
    return checked_timestamp(static_cast<__int128>(dts) + origin + cts_offset);
}

bool independently_decodable_avc(utils::FileIO& file, std::uint64_t sample_offset,
                                 std::size_t sample_length, const Bytes& avcc) {
    if (avcc.size() < 5 || avcc[0] != 1)
        return false;
    const auto length_bytes = static_cast<std::size_t>((avcc[4] & 3) + 1);
    std::array<std::uint8_t, 5> header{};
    std::size_t offset = 0;
    bool idr = false;
    while (offset < sample_length) {
        if (sample_length - offset <= length_bytes)
            return false;
        auto prefix = std::span(header.data(), length_bytes + 1);
        if (file.read_at(sample_offset + offset, prefix) != prefix.size())
            throw std::runtime_error("short FileIO read while checking AVC sync sample");
        std::size_t length = 0;
        for (std::size_t i = 0; i < length_bytes; ++i)
            length = (length << 8) | header[i];
        offset += length_bytes;
        if (length == 0 || length > sample_length - offset)
            return false;
        const auto nal_type = header[length_bytes] & 0x1f;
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

std::string read_track_title(GF_ISOFile* file, u32 track) {
    const auto count = gf_isom_get_user_data_count(file, track, track_name_box, nullptr);
    if (!count)
        return {};
    if (count != 1)
        throw std::invalid_argument("ambiguous MP4 track title");
    u8* payload = nullptr;
    u32 length = 0;
    const auto error =
        gf_isom_get_user_data(file, track, track_name_box, nullptr, 1, &payload, &length);
    if (error != GF_OK)
        throw std::runtime_error("cannot read MP4 track title");
    std::unique_ptr<u8, decltype(&gf_free)> owned(payload, &gf_free);
    if (length < 4 || !payload || payload[0] || payload[1] || payload[2] || payload[3])
        throw std::invalid_argument("invalid MP4 track title");
    std::string title(reinterpret_cast<const char*>(payload + 4), length - 4);
    if (title.empty() || title.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid MP4 track title");
    return title;
}

void write_track_title(GF_ISOFile* file, u32 track, std::string_view title) {
    if (title.empty())
        return;
    if (title.find('\0') != std::string_view::npos || title.size() > UINT32_MAX - 4)
        throw std::invalid_argument("invalid MP4 track title");
    std::vector<u8> payload(4 + title.size());
    std::copy(title.begin(), title.end(), payload.begin() + 4);
    if (gf_isom_add_user_data(file, track, track_name_box, nullptr, payload.data(),
                              static_cast<u32>(payload.size())) != GF_OK)
        throw std::runtime_error("cannot write MP4 track title");
}

std::uint32_t sample_entry_for_codec(std::string_view codec) {
    if (codec.starts_with("avc1."))
        return GF_4CC('a', 'v', 'c', '1');
    if (codec.starts_with("avc3."))
        return GF_4CC('a', 'v', 'c', '3');
    if (codec.starts_with("hvc1."))
        return GF_4CC('h', 'v', 'c', '1');
    if (codec.starts_with("hev1."))
        return GF_4CC('h', 'e', 'v', '1');
    if (codec.starts_with("av01."))
        return GF_4CC('a', 'v', '0', '1');
    if (codec == "mp4v.6C")
        return GF_ISOM_SUBTYPE_MPEG4;
    throw std::invalid_argument("unsupported MP4 video codec string: " + std::string(codec));
}

SampleDescription mp4_video_description(const VideoDecoderConfig& config) {
    SampleDescription description;
    description.format = sample_entry_for_codec(config.codec_id);
    if (description.format == GF_ISOM_SUBTYPE_MPEG4)
        description.object_type = GF_CODECID_JPEG;
    description.width = config.coded_width;
    description.height = config.coded_height;
    description.codec_privdata = config.codec_privdata;
    return description;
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
        if (mode == Mode::Write &&
            gf_isom_set_write_callback(backend_->file, IOContext::block_out, IOContext::block_patch,
                                       nullptr, &backend_->io, 65536) != GF_OK)
            throw std::runtime_error("gf_isom_set_write_callback failed");
        movie_timescale_ = gf_isom_get_timescale(backend_->file);
        if (movie_timescale_ == 0)
            movie_timescale_ = 1000;
        const auto count = gf_isom_get_track_count(backend_->file);
        if (shared_index_) {
            if (mode_ != Mode::Read || count != shared_index_->tracks.size())
                throw std::invalid_argument("shared MP4 index does not match reader");
            infos_ = shared_index_->tracks;
            origins_ = shared_index_->origins;
        } else
            for (u32 i = 1; i <= count; ++i) {
                TrackInfo t;
                t.id = gf_isom_get_track_id(backend_->file, i);
                t.title = read_track_title(backend_->file, i);
                t.media_type = gf_isom_get_media_type(backend_->file, i);
                t.timescale = gf_isom_get_media_timescale(backend_->file, i);
                const auto count = gf_isom_get_sample_description_count(backend_->file, i);
                t.descriptions.reserve(count);
                for (u32 j = 1; j <= count; ++j) {
                    SampleDescription desc;
                    desc.format = gf_isom_get_media_subtype(backend_->file, i, j);
                    if (t.media_type != GF_4CC('v', 'i', 'd', 'e') ||
                        !detail::read_mp4_codec_info(backend_->file, i, j, desc))
                        detail::read_metadata_description(backend_->file, i, j, desc);
                    t.descriptions.push_back(std::move(desc));
                }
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
                        second_media == 0 && movie_timescale_ != 0 &&
                        (static_cast<__int128>(delay) * t.timescale) % movie_timescale_ == 0) {
                        const auto offset =
                            static_cast<__int128>(delay) * t.timescale / movie_timescale_;
                        if (offset <= INT64_MAX)
                            origin = static_cast<Timestamp>(offset);
                    }
                }
                origins_.push_back(origin);
                infos_.push_back(t);
            }
        active_video_descriptions_.resize(infos_.size());
        codec_strings_.resize(infos_.size());
        for (std::size_t i = 0; i < infos_.size(); ++i)
            codec_strings_[i].resize(infos_[i].descriptions.size());
        indices_.resize(infos_.size());
        last_dts_.resize(infos_.size());
        sorted_indices_.resize(infos_.size(), false);
        sync_indices_.resize(infos_.size());
        sync_index_ready_.resize(infos_.size(), false);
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
            built->pts.reserve(n);
            built->sync.reserve(n);
            for (TrackIndex track = 0; track < n; ++track) {
                ensure_pts_index(track);
                ensure_sync_index(track);
                built->counts.push_back(count(track));
            }
            for (u32 i = 0;; ++i) {
                GF_QT_UDTAKey key{};
                if (gf_isom_enum_udta_keys(backend_->file, i, &key) != GF_OK)
                    break;
                if (key.type == GF_QT_KEY_UTF8 && key.name && key.value.string)
                    built->metadata.emplace(key.name, key.value.string);
            }
            for (TrackIndex track = 0; track < n; ++track) {
                built->pts.push_back(std::move(indices_[track]));
                built->sync.push_back(std::move(sync_indices_[track]));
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
    if (info.descriptions.empty())
        throw std::invalid_argument("add_track requires sample descriptions");
    TrackInfo empty = info;
    empty.descriptions.clear();
    const auto index = reserve_track_info(empty);
    for (const auto& description : info.descriptions)
        add_sample_description(index, description);
    return index;
}

TrackIndex MP4Container::reserve_track_info(const TrackInfo& info) {
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    if (!info.media_type || !info.timescale)
        throw std::invalid_argument("media_type and timescale required");
    if (info.id && gf_isom_get_track_by_id(backend_->file, info.id))
        throw std::invalid_argument("duplicate track ID");
    const auto lcm = static_cast<std::uint64_t>(movie_timescale_) /
                     std::gcd(movie_timescale_, info.timescale) * info.timescale;
    if (lcm > UINT32_MAX)
        throw std::invalid_argument("track timescales have no exact 32-bit common clock");
    for (std::size_t i = 0; i < origins_.size(); ++i) {
        if (origins_[i] > 0 && last_dts_[i] &&
            static_cast<__int128>(origins_[i]) * (lcm / infos_[i].timescale) > UINT64_MAX)
            throw std::overflow_error("MP4 movie clock cannot represent existing track origin");
    }
    movie_timescale_ = static_cast<u32>(lcm);
    const auto track = gf_isom_new_track(backend_->file, info.id, info.media_type, info.timescale);
    if (!track)
        throw std::runtime_error("track creation failed");
    write_track_title(backend_->file, track, info.title);
    TrackInfo actual = info;
    actual.id = gf_isom_get_track_id(backend_->file, track);
    infos_.push_back(actual);
    active_video_descriptions_.push_back(0);
    codec_strings_.emplace_back();
    indices_.emplace_back();
    last_dts_.emplace_back();
    origins_.push_back(0);
    sorted_indices_.push_back(false);
    sync_indices_.emplace_back();
    sync_index_ready_.push_back(false);
    return track - 1;
}

TrackIndex MP4Container::add_data_track(std::optional<std::uint32_t> timescale,
                                        std::uint32_t track_id, std::string_view title) {
    std::lock_guard lock(mutex_);
    TrackInfo info{};
    info.id = track_id;
    info.title = title;
    info.timescale = timescale.value_or(DefaultTimescale);
    info.media_type = GF_4CC('m', 'e', 't', 'a');
    return reserve_track_info(info);
}

TrackIndex MP4Container::add_video_track(std::optional<std::uint32_t> timescale,
                                         std::uint32_t track_id, std::string_view title) {
    std::lock_guard lock(mutex_);
    TrackInfo info{};
    info.id = track_id;
    info.title = title;
    info.timescale = timescale.value_or(DefaultTimescale);
    info.media_type = GF_4CC('v', 'i', 'd', 'e');
    return reserve_track_info(info);
}

std::uint32_t MP4Container::add_sample_description(TrackIndex index,
                                                   SampleDescription description) {
    std::lock_guard lock(mutex_);
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (!description.format)
        throw std::invalid_argument("sample-description format is required");
    const auto id = detail::create_mp4_sample_description(backend_->file,
                                                          static_cast<u32>(index + 1), description);
    if (id != infos_[index].descriptions.size() + 1)
        throw std::runtime_error("unexpected GPAC sample-description index");
    infos_[index].descriptions.push_back(std::move(description));
    codec_strings_[index].emplace_back();
    return id;
}

bool MP4Container::track_configured(TrackIndex index) const {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    return !infos_[index].descriptions.empty();
}

void MP4Container::configure_video_track(TrackIndex index, const VideoDecoderConfig& config) {
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (infos_[index].media_type != GF_4CC('v', 'i', 'd', 'e'))
        throw std::invalid_argument("codec parameters apply only to video tracks");
    const bool nal_codec =
        config.codec_id.starts_with("avc1.") || config.codec_id.starts_with("avc3.") ||
        config.codec_id.starts_with("hvc1.") || config.codec_id.starts_with("hev1.");
    if (nal_codec && config.codec_privdata.empty())
        throw std::invalid_argument("MP4 AVC/HEVC samples require a decoder description");
    const auto description = add_sample_description(index, mp4_video_description(config));
    active_video_descriptions_[index] = description;
    codec_strings_[index][description - 1] = config.codec_id;
}

void MP4Container::validate_timescales(std::span<const std::uint32_t> scales) {
    std::uint64_t clock = 1000;
    for (auto scale : scales) {
        if (!scale)
            throw std::invalid_argument("MP4 track timescale must be positive");
        const auto factor = scale / std::gcd(clock, static_cast<std::uint64_t>(scale));
        if (clock > UINT32_MAX / factor)
            throw std::invalid_argument("track timebases have no 32-bit common MP4 timescale");
        clock *= factor;
    }
}

void MP4Container::validate_timebases(std::span<const utils::Fraction> timebases) {
    std::vector<std::uint32_t> scales;
    scales.reserve(timebases.size());
    for (const auto timebase : timebases) {
        if (timebase.numerator() <= 0 || timebase.denominator() > UINT32_MAX)
            throw std::invalid_argument("MP4 cannot represent feature timebase");
        scales.push_back(static_cast<std::uint32_t>(timebase.denominator()));
    }
    validate_timescales(scales);
}

void MP4Container::validate_timestamp(TrackIndex index, utils::Fraction timestamp) const {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    (void)timestamp.ticks_exact(infos_[index].timescale);
}

void MP4Container::write_data_sample(TrackIndex index, utils::Fraction timestamp, Bytes payload,
                                     std::uint32_t description_index) {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (infos_[index].media_type != GF_4CC('m', 'e', 't', 'a'))
        throw std::invalid_argument("data samples require a metadata track");
    const auto pts = timestamp.ticks_exact(infos_[index].timescale);
    write_sample(index, Sample{pts, std::move(payload), true, pts, description_index});
}

void MP4Container::write_video_sample(TrackIndex index, VideoSample sample) {
    std::lock_guard lock(mutex_);
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (infos_[index].media_type != GF_4CC('v', 'i', 'd', 'e'))
        throw std::invalid_argument("video samples require a video track");
    if (!sample.config && !sample.packet)
        throw std::invalid_argument("empty video sample");
    // Reject invalid packet clocks before installing a sample description.
    const auto scale = infos_[index].timescale;
    Timestamp pts = 0;
    std::optional<Timestamp> dts;
    if (sample.packet) {
        pts = sample.packet->timestamp.ticks_exact(scale);
        if (sample.packet->decode_timestamp)
            dts = sample.packet->decode_timestamp->ticks_exact(scale);
    }
    if (sample.config) {
        std::uint32_t matching = 0;
        for (std::uint32_t i = 1; i <= infos_[index].descriptions.size(); ++i) {
            if (video_config(index, i) == *sample.config) {
                matching = i;
                break;
            }
        }
        if (matching)
            active_video_descriptions_[index] = matching;
        else
            configure_video_track(index, *sample.config);
    }
    if (!sample.packet)
        return;
    auto& packet = *sample.packet;
    write_sample(index, Sample{pts, std::move(packet.data), packet.type == PacketType::Key, dts,
                               active_video_descriptions_[index]});
}

VideoSample MP4Container::read_video_sample(TrackIndex index, std::size_t sample_index,
                                            bool include_configuration) {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (infos_[index].media_type != GF_4CC('v', 'i', 'd', 'e'))
        throw std::invalid_argument("video samples require a video track");
    auto sample = read_sample(index, sample_index);
    const auto scale = infos_.at(index).timescale;
    VideoSample result;
    // Configuration is also needed when the stsc sample description changes,
    // including for sequential readers that did not request a fresh config.
    if (!include_configuration && sample_index > 0 && infos_[index].descriptions.size() > 1) {
        u32 previous = 0;
        GF_ISOSample info{};
        if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(index + 1),
                                        static_cast<u32>(sample_index), &previous, nullptr, &info))
            throw std::runtime_error("previous MP4 sample description lookup failed");
        include_configuration = previous != sample.description_index;
    }
    if (include_configuration)
        result.config = video_config(index, sample.description_index);
    result.packet =
        Packet{std::move(sample.payload), utils::Fraction::from_ticks(sample.timestamp, scale),
               std::nullopt, sample.keyframe ? PacketType::Key : PacketType::Delta,
               utils::Fraction::from_ticks(sample.dts.value_or(sample.timestamp), scale)};
    return result;
}

VideoDecoderConfig MP4Container::video_config(TrackIndex track,
                                              std::uint32_t description_index) const {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (infos_[track].media_type != GF_4CC('v', 'i', 'd', 'e'))
        throw std::invalid_argument("video configuration applies only to video tracks");
    const auto& descriptions = infos_[track].descriptions;
    if (descriptions.empty())
        throw std::logic_error("video track has no sample description");
    if (!description_index && descriptions.size() == 1)
        description_index = 1;
    if (!description_index || description_index > descriptions.size())
        throw std::invalid_argument("MP4 video sample description must be selected explicitly");
    auto& codec = codec_strings_[track][description_index - 1];
    if (!codec)
        codec = detail::rfc6381_codec_name(backend_->file, static_cast<u32>(track + 1),
                                          description_index);
    const auto& desc = descriptions[description_index - 1];
    return {*codec, desc.codec_privdata, desc.width, desc.height};
}

std::vector<TrackInfo> MP4Container::tracks() const {
    std::lock_guard lock(mutex_);
    return infos_;
}

MP4Container::TrackKind MP4Container::track_kind(TrackIndex track) const {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index");
    switch (infos_[track].media_type) {
    case GF_4CC('v', 'i', 'd', 'e'):
        return TrackKind::Video;
    case GF_4CC('m', 'e', 't', 'a'):
        return TrackKind::Data;
    default:
        return TrackKind::Other;
    }
}

std::optional<TrackIndex> MP4Container::track_for_title(std::string_view title) const {
    std::lock_guard lock(mutex_);
    if (title.empty())
        return std::nullopt;
    std::optional<TrackIndex> result;
    for (TrackIndex i = 0; i < infos_.size(); ++i) {
        if (infos_[i].title != title)
            continue;
        if (result)
            throw std::invalid_argument("ambiguous MP4 track title");
        result = i;
    }
    return result;
}

std::optional<TrackIndex> MP4Container::track_for_stream_key(std::size_t key) const {
    std::lock_guard lock(mutex_);
    std::optional<TrackIndex> result;
    for (TrackIndex i = 0; i < infos_.size(); ++i) {
        const auto id = infos_[i].id;
        const auto stream_key = id ? static_cast<std::size_t>(id - 1) : i;
        if (stream_key != key)
            continue;
        if (result)
            throw std::invalid_argument("ambiguous MP4 stream key");
        result = i;
    }
    return result;
}

void MP4Container::write_sample(TrackIndex index, Sample s) {
    std::lock_guard lock(mutex_);
    backend_->io.check_io();
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    const auto track = index < infos_.size() ? static_cast<u32>(index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index");
    if (!track_configured(index))
        throw std::logic_error("cannot write samples before configuring MP4 track");
    const auto& descriptions = infos_[index].descriptions;
    const auto description = s.description_index        ? s.description_index
                             : descriptions.size() == 1 ? 1u
                                                        : 0u;
    if (!description || description > descriptions.size())
        throw std::invalid_argument("MP4 sample requires a valid sample-description index");
    const auto i = static_cast<std::size_t>(track - 1);
    if (s.payload.size() > UINT32_MAX)
        throw std::invalid_argument("invalid sample");
    GF_ISOSample sample{};
    const auto dts = s.dts.value_or(s.timestamp);
    if (last_dts_[i].has_value() && dts < last_dts_[i].value())
        throw std::invalid_argument("DTS must be ordered");
    if (s.timestamp < 0)
        throw std::invalid_argument("negative presentation time is not supported");
    const auto origin = last_dts_[i].has_value() ? origins_[i] : dts;
    if (origin > 0 &&
        static_cast<__int128>(origin) * (movie_timescale_ / infos_[i].timescale) > UINT64_MAX)
        throw std::overflow_error("MP4 movie clock cannot represent sample origin");
    const auto offset = static_cast<__int128>(s.timestamp) - dts;
    if (offset < INT32_MIN || offset > INT32_MAX ||
        static_cast<__int128>(dts) - origin > UINT64_MAX)
        throw std::invalid_argument("unsupported DTS or CTS offset");
    sample.DTS = static_cast<u64>(dts - origin);
    sample.CTS_Offset = static_cast<s32>(offset);
    sample.data = s.payload.data();
    sample.dataLength = static_cast<u32>(s.payload.size());
    sample.IsRAP = s.keyframe ? RAP : RAP_NO;
    const auto err = gf_isom_add_sample(backend_->file, track, description, &sample);
    backend_->io.check_io();
    if (err != GF_OK)
        throw std::runtime_error(std::string("sample append failed: ") + gf_error_to_string(err));
    indices_[i].emplace_back(s.timestamp, static_cast<u32>(indices_[i].size() + 1));
    origins_[i] = origin;
    last_dts_[i] = dts;
    sorted_indices_[i] = false;
    sync_index_ready_[i] = false;
}

void MP4Container::ensure_pts_index(TrackIndex index) {
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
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
                throw std::runtime_error("sample info failed");
            built.emplace_back(sample_time(info.DTS, info.CTS_Offset, origins_[index]), n);
        }
        backend_->io.check_io();
        std::sort(built.begin(), built.end());
        entries.swap(built);
        sorted_indices_[index] = true;
    } else if (!sorted_indices_[index]) {
        std::sort(entries.begin(), entries.end());
        sorted_indices_[index] = true;
    }
}

std::optional<std::size_t> MP4Container::find_sample_index(TrackIndex index, Timestamp ts,
                                                           SearchMode mode) {
    std::lock_guard lock(mutex_);
    ensure_pts_index(index);
    const auto& entries = shared_index_ ? shared_index_->pts[index] : indices_[index];
    if (mode == SearchMode::Before) {
        const auto found = std::upper_bound(entries.begin(), entries.end(),
                                            std::pair<Timestamp, u32>{ts, UINT32_MAX});
        if (found == entries.begin())
            return std::nullopt;
        return std::prev(found)->second - 1;
    }
    const auto found =
        std::lower_bound(entries.begin(), entries.end(), std::pair<Timestamp, u32>{ts, 0});
    if (found == entries.end())
        return std::nullopt;
    if (mode == SearchMode::Exact && found->first != ts)
        return std::nullopt;
    return found->second - 1;
}

std::optional<std::size_t>
MP4Container::find_sample_index(TrackIndex index, utils::Fraction timestamp, SearchMode mode) {
    std::lock_guard lock(mutex_);
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    const auto scale = infos_[index].timescale;
    if (mode == SearchMode::Exact) {
        try {
            return find_sample_index(index, timestamp.ticks_exact(scale), mode);
        } catch (const std::invalid_argument&) {
            return std::nullopt;
        } catch (const std::overflow_error&) {
            return std::nullopt;
        }
    }
    try {
        const auto floor = timestamp.ticks_floor(scale);
        if (mode == SearchMode::Before)
            return find_sample_index(index, floor, mode);
        if (timestamp == utils::Fraction::from_ticks(floor, scale))
            return find_sample_index(index, floor, mode);
        if (floor == INT64_MAX)
            return std::nullopt;
        return find_sample_index(index, floor + 1, mode);
    } catch (const std::overflow_error&) {
        if (timestamp.numerator() < 0) {
            if (mode == SearchMode::After)
                return find_sample_index(index, INT64_MIN, SearchMode::After);
            return std::nullopt;
        }
        if (mode == SearchMode::Before)
            return find_sample_index(index, INT64_MAX, SearchMode::Before);
        return std::nullopt;
    }
}

std::vector<Timestamp> MP4Container::timestamps(TrackIndex track) {
    std::lock_guard lock(mutex_);
    ensure_pts_index(track);
    std::vector<Timestamp> result;
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    result.reserve(entries.size());
    for (const auto& [pts, sample_index] : entries)
        result.push_back(pts);
    return result;
}

utils::Fraction MP4Container::presentation_time(TrackIndex track, std::size_t sample_index) const {
    std::lock_guard lock(mutex_);
    if (track >= infos_.size() || sample_index >= count(track) || sample_index >= UINT32_MAX)
        throw std::out_of_range("unknown MP4 sample");
    GF_ISOSample info{};
    if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track + 1),
                                    static_cast<u32>(sample_index + 1), nullptr, nullptr, &info))
        throw std::runtime_error("MP4 sample info failed");
    return utils::Fraction::from_ticks(sample_time(info.DTS, info.CTS_Offset, origins_[track]),
                                       infos_[track].timescale);
}

utils::Fraction MP4Container::presentation_time_at(TrackIndex track,
                                                   std::size_t presentation_index) {
    std::lock_guard lock(mutex_);
    ensure_pts_index(track);
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    if (presentation_index >= entries.size())
        throw std::out_of_range("MP4 presentation-order index");
    return utils::Fraction::from_ticks(entries[presentation_index].first, infos_[track].timescale);
}

std::size_t MP4Container::lower_bound_presentation_index(TrackIndex track,
                                                         utils::Fraction timestamp) {
    std::lock_guard lock(mutex_);
    ensure_pts_index(track);
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    const auto scale = infos_[track].timescale;
    return std::lower_bound(entries.begin(), entries.end(), timestamp,
                            [scale](const auto& entry, utils::Fraction value) {
                                return utils::Fraction::from_ticks(entry.first, scale) < value;
                            }) -
           entries.begin();
}

std::vector<utils::Fraction> MP4Container::presentation_times(TrackIndex track) {
    std::lock_guard lock(mutex_);
    const auto ticks = timestamps(track);
    std::vector<utils::Fraction> result;
    result.reserve(ticks.size());
    const auto scale = infos_.at(track).timescale;
    for (const auto tick : ticks)
        result.push_back(utils::Fraction::from_ticks(tick, scale));
    return result;
}

std::size_t MP4Container::count(TrackIndex index) const {
    std::lock_guard lock(mutex_);
    const auto track = index < infos_.size() ? static_cast<u32>(index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index");
    if (shared_index_)
        return shared_index_->counts[index];
    const auto result = gf_isom_get_sample_count(backend_->file, track);
    backend_->io.check_io();
    return result;
}

Sample MP4Container::read_sample(TrackIndex track_index, std::size_t sample_index) {
    std::lock_guard lock(mutex_);
    const auto track = track_index < infos_.size() ? static_cast<u32>(track_index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index");
    if (sample_index >= count(track_index))
        throw std::out_of_range("sample index");
    // There is no need to ask GPAC to resolve stsc when only one stsd entry
    // exists; keep the inexpensive single-description read path.
    u32 description = infos_[track_index].descriptions.size() == 1 ? 1 : 0;
    auto* sample = gf_isom_get_sample(backend_->file, track, static_cast<u32>(sample_index + 1),
                                      description ? nullptr : &description);
    if (backend_->io.io_failure) {
        if (sample)
            gf_isom_sample_del(&sample);
        backend_->io.check_io();
    }
    if (!sample)
        throw std::runtime_error("sample read failed");
    try {
        const auto dts =
            checked_timestamp(static_cast<__int128>(sample->DTS) + origins_[track_index]);
        const auto pts = sample_time(sample->DTS, sample->CTS_Offset, origins_[track_index]);
        Bytes payload;
        if (sample->dataLength) {
            if (!sample->data)
                throw std::runtime_error("MP4 sample has length but no data");
            const auto* begin = reinterpret_cast<const u8*>(sample->data);
            payload.assign(begin, begin + sample->dataLength);
        }
        if (!description || description > infos_[track_index].descriptions.size())
            throw std::runtime_error("invalid MP4 sample-description index");
        Sample result{pts, std::move(payload), sample->IsRAP != 0, dts, description};
        gf_isom_sample_del(&sample);
        return result;
    } catch (...) {
        gf_isom_sample_del(&sample);
        throw;
    }
}

void MP4Container::ensure_sync_index(TrackIndex track_index) {
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (shared_index_ || sync_index_ready_[track_index])
        return;
    std::vector<std::size_t> built;
    const auto n = count(track_index);
    const auto& descriptions = infos_[track_index].descriptions;
    const bool single_description = descriptions.size() == 1;
    for (std::size_t i = 0; i < n; ++i) {
        if (gf_isom_get_sample_sync(backend_->file, static_cast<u32>(track_index + 1),
                                    static_cast<u32>(i + 1))) {
            u32 description = single_description ? 1 : 0;
            GF_ISOSample info{};
            u64 sample_offset = 0;
            if (!single_description &&
                !gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track_index + 1),
                                            static_cast<u32>(i + 1), &description, &sample_offset,
                                            &info))
                throw std::runtime_error("MP4 sync sample description lookup failed");
            if (!description || description > descriptions.size())
                throw std::runtime_error("invalid MP4 sync sample-description index");
            const auto& desc = descriptions[description - 1];
            const bool avc = desc.format == GF_4CC('a', 'v', 'c', '1') ||
                             desc.format == GF_4CC('a', 'v', 'c', '3');
            // An MP4 stss entry can refer to an open-GOP recovery picture,
            // not an independently decodable IDR. Without its roll/preroll
            // dependencies, beginning there silently loses requested frames.
            // Only AVC IDR access units are safe restart points for now.
            if (avc) {
                if (single_description &&
                    !gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track_index + 1),
                                                 static_cast<u32>(i + 1), nullptr, &sample_offset,
                                                 &info))
                    throw std::runtime_error("AVC sync sample info failed");
                if (!independently_decodable_avc(*backend_->io.file, sample_offset, info.dataLength,
                                                 desc.codec_privdata))
                    continue;
            }
            built.push_back(i);
        }
    }
    backend_->io.check_io();
    sync_indices_[track_index].swap(built);
    sync_index_ready_[track_index] = true;
}

std::optional<std::size_t> MP4Container::find_sync_sample_index(TrackIndex track_index,
                                                                std::size_t sample_index) const {
    std::lock_guard lock(mutex_);
    if (track_index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (sample_index >= count(track_index))
        throw std::out_of_range("sample index");
    if (!shared_index_)
        const_cast<MP4Container*>(this)->ensure_sync_index(track_index);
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
        return it == shared_index_->metadata.end() ? std::nullopt
                                                   : std::optional<std::string>(it->second);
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
        throw std::logic_error("not writable");
    std::string key_name(name);
    std::string text(value);
    GF_QT_UDTAKey key{};
    key.name = key_name.c_str();
    key.ns = GF_4CC('m', 'd', 't', 'a');
    key.type = GF_QT_KEY_UTF8;
    key.value.string = text.c_str();
    const auto err = gf_isom_set_qt_key(backend_->file, &key);
    if (err != GF_OK)
        throw std::runtime_error("MP4 metadata write failed");
}

void MP4Container::finalize() {
    std::lock_guard lock(mutex_);
    if (finalized_)
        return;
    if (mode_ == Mode::Write)
        for (std::size_t i = 0; i < infos_.size(); ++i)
            if (!track_configured(i))
                throw std::logic_error("cannot finalize an unconfigured MP4 track");
    if (backend_->file) {
        if (mode_ == Mode::Write) {
            if (gf_isom_set_timescale(backend_->file, movie_timescale_) != GF_OK)
                throw std::runtime_error("movie timescale setup failed");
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
                        throw std::invalid_argument("negative DTS exceeds MP4 media duration");
                    const auto duration = (media_duration - skip) * scale;
                    if (duration > UINT64_MAX)
                        throw std::overflow_error("edit list duration overflow");
                    if (gf_isom_set_edit(backend_->file, track, 0, static_cast<u64>(duration),
                                         static_cast<u64>(skip), GF_ISOM_EDIT_NORMAL) != GF_OK)
                        throw std::runtime_error("negative DTS media edit creation failed");
                    continue;
                }
                const auto delay = static_cast<__int128>(origins_[i]) * scale;
                const auto duration =
                    static_cast<__int128>(gf_isom_get_media_duration(backend_->file, track)) *
                    scale;
                if (delay > UINT64_MAX || duration > UINT64_MAX)
                    throw std::overflow_error("edit list duration overflow");
                const auto empty_err =
                    gf_isom_set_edit(backend_->file, track, 0, static_cast<u64>(delay),
                                     static_cast<u64>(-1), GF_ISOM_EDIT_EMPTY);
                if (empty_err != GF_OK && empty_err != GF_EOS)
                    throw std::runtime_error("empty edit creation failed");
                if (gf_isom_set_edit(backend_->file, track, static_cast<u64>(delay),
                                     static_cast<u64>(duration), 0, GF_ISOM_EDIT_NORMAL) != GF_OK)
                    throw std::runtime_error("media edit creation failed");
            }
        }
        const auto err = gf_isom_close(backend_->file);
        backend_->file = nullptr;
        backend_->io.check_io();
        if (err != GF_OK)
            throw std::runtime_error("MP4 finalize failed");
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
} // namespace mpds::av
