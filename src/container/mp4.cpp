#include "mpds/container/mp4.hpp"
#include "mpds/codecs/utils.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <gpac/constants.h>
#include <gpac/isomedia.h>
#include <gpac/mpeg4_odf.h>
#include <gpac/tools.h>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mpds::av::detail {
struct IOContext {
    std::shared_ptr<utils::FileIO> file;
    std::uint64_t pos = 0;
    bool writable;
    std::exception_ptr io_failure;

    void check_io() const {
        if (io_failure)
            std::rethrow_exception(io_failure);
    }

    static IOContext* ctx(GF_FileIO*);
    static GF_FileIO* open(GF_FileIO*, const char*, const char*, GF_Err*);
    static GF_Err seek(GF_FileIO*, u64, s32);
    static u32 read(GF_FileIO*, u8*, u32);
    static GF_Err block_out(void*, u8*, u32, void*, u32);
    static GF_Err block_patch(void*, u8*, u32, u64, Bool);
    static s64 tell(GF_FileIO*);
    static Bool eof(GF_FileIO*);
};

IOContext* IOContext::ctx(GF_FileIO* io) {
    return static_cast<IOContext*>(gf_fileio_get_udta(io));
}

GF_FileIO* IOContext::open(GF_FileIO* io, const char*, const char* mode, GF_Err* err) {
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

GF_Err IOContext::seek(GF_FileIO* io, u64 off, s32 whence) {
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

u32 IOContext::read(GF_FileIO* io, u8* data, u32 len) {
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

GF_Err IOContext::block_out(void* data, u8* buffer, u32 length, void*, u32) {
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

GF_Err IOContext::block_patch(void* data, u8* buffer, u32 length, u64 offset, Bool insert) {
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

s64 IOContext::tell(GF_FileIO* io) {
    return static_cast<s64>(ctx(io)->pos);
}

Bool IOContext::eof(GF_FileIO* io) {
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

} // namespace mpds::av::detail

namespace mpds::av::detail {

void read_mp4_codec_info(GF_ISOFile* file, u32 track, TrackInfo& info) {
    if (auto* decoder_config = gf_isom_get_decoder_config(file, track, 1)) {
        info.object_type = decoder_config->objectTypeIndication;
        gf_odf_desc_del(reinterpret_cast<GF_Descriptor*>(decoder_config));
    }
    const auto entry = info.sample_entry;
    u8* bytes = nullptr;
    u32 size = 0;
    GF_Err err = GF_OK;
    if (entry == GF_4CC('a', 'v', 'c', '1') || entry == GF_4CC('a', 'v', 'c', '3')) {
        if (auto* cfg = gf_isom_avc_config_get(file, track, 1)) {
            err = gf_odf_avc_cfg_write(cfg, &bytes, &size);
            gf_odf_avc_cfg_del(cfg);
        }
    } else if (entry == GF_4CC('h', 'v', 'c', '1') || entry == GF_4CC('h', 'e', 'v', '1')) {
        if (auto* cfg = gf_isom_hevc_config_get(file, track, 1)) {
            err = gf_odf_hevc_cfg_write(cfg, &bytes, &size);
            gf_odf_hevc_cfg_del(cfg);
        }
    } else if (entry == GF_4CC('a', 'v', '0', '1')) {
        if (auto* cfg = gf_isom_av1_config_get(file, track, 1)) {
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
        info.codec_config.assign(bytes, bytes + size);
        gf_free(bytes);
    }
    gf_isom_get_visual_info(file, track, 1, &info.width, &info.height);
}

u32 create_mp4_sample_description(GF_ISOFile* file, u32 track, const TrackInfo& info) {
    u32 description = 0;
    GF_Err err = GF_OK;
    if (info.sample_entry == GF_4CC('a', 'v', 'c', '1') ||
        info.sample_entry == GF_4CC('a', 'v', 'c', '3')) {
        auto* cfg = info.codec_config.empty()
                        ? nullptr
                        : gf_odf_avc_cfg_read(const_cast<u8*>(info.codec_config.data()),
                                              info.codec_config.size());
        if (cfg == nullptr)
            throw std::invalid_argument("valid avcC required");
        err = gf_isom_avc_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_avc_cfg_del(cfg);
    } else if (info.sample_entry == GF_4CC('h', 'v', 'c', '1') ||
               info.sample_entry == GF_4CC('h', 'e', 'v', '1')) {
        auto* cfg = info.codec_config.empty()
                        ? nullptr
                        : gf_odf_hevc_cfg_read(const_cast<u8*>(info.codec_config.data()),
                                               info.codec_config.size(), GF_FALSE);
        if (cfg == nullptr)
            throw std::invalid_argument("valid hvcC required");
        err = gf_isom_hevc_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_hevc_cfg_del(cfg);
    } else if (info.sample_entry == GF_4CC('a', 'v', '0', '1')) {
        auto* cfg = info.codec_config.empty()
                        ? nullptr
                        : gf_odf_av1_cfg_read(const_cast<u8*>(info.codec_config.data()),
                                              info.codec_config.size());
        if (cfg == nullptr)
            throw std::invalid_argument("valid av1C required");
        err = gf_isom_av1_config_new(file, track, cfg, nullptr, nullptr, &description);
        gf_odf_av1_cfg_del(cfg);
    } else {
        GF_GenericSampleDescription desc{};
        desc.codec_tag = info.sample_entry;
        desc.width = info.width;
        desc.height = info.height;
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

struct GpacRuntime {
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

CodecParameters mp4_codec_description(const TrackInfo& info) {
    CodecParameters desc;
    desc.extradata = info.codec_config;
    desc.width = info.width;
    desc.height = info.height;
    if (info.sample_entry == GF_4CC('a', 'v', 'c', '1') ||
        info.sample_entry == GF_4CC('a', 'v', 'c', '3')) {
        desc.codec = CodecId::H264;
        desc.bitstream_format = BitstreamFormat::LengthPrefixedNAL;
    } else if (info.sample_entry == GF_4CC('h', 'v', 'c', '1') ||
               info.sample_entry == GF_4CC('h', 'e', 'v', '1')) {
        desc.codec = CodecId::H265;
        desc.bitstream_format = BitstreamFormat::LengthPrefixedNAL;
    } else if (info.sample_entry == GF_4CC('a', 'v', '0', '1')) {
        desc.codec = CodecId::AV1;
        desc.bitstream_format = BitstreamFormat::AV1OBU;
    } else if (info.sample_entry == GF_4CC('j', 'p', 'e', 'g') ||
               info.sample_entry == GF_4CC('m', 'j', 'p', 'g') ||
               (info.sample_entry == GF_4CC('M', 'P', 'E', 'G') &&
                info.object_type == GF_CODECID_JPEG)) {
        desc.codec = CodecId::MJPEG;
        desc.bitstream_format = BitstreamFormat::JPEG;
    } else if (info.media_type == GF_4CC('m', 'e', 't', 'a')) {
        desc.codec = CodecId::Data;
    }
    return desc;
}

TrackInfo mp4_track_info(TrackInfo requested, const CodecParameters& negotiated) {
    if (requested.sample_entry == 0) {
        switch (negotiated.codec) {
        case CodecId::H264:
            requested.sample_entry = GF_4CC('a', 'v', 'c', '1');
            break;
        case CodecId::H265:
            requested.sample_entry = GF_4CC('h', 'v', 'c', '1');
            break;
        case CodecId::AV1:
            requested.sample_entry = GF_4CC('a', 'v', '0', '1');
            break;
        case CodecId::MJPEG:
            requested.sample_entry = GF_4CC('m', 'j', 'p', 'g');
            break;
        case CodecId::Data:
            requested.sample_entry = GF_4CC('m', 'e', 't', 't');
            break;
        default:
            throw std::invalid_argument("unsupported negotiated MP4 codec");
        }
    }
    if (requested.media_type == 0)
        requested.media_type = negotiated.codec == CodecId::Data ? GF_4CC('m', 'e', 't', 'a')
                                                                 : GF_4CC('v', 'i', 'd', 'e');
    if (mp4_codec_description(requested).codec != negotiated.codec)
        throw std::invalid_argument("negotiated codec does not match MP4 sample entry");
    if (requested.width && negotiated.width && requested.width != negotiated.width)
        throw std::invalid_argument("negotiated video width mismatch");
    if (requested.height && negotiated.height && requested.height != negotiated.height)
        throw std::invalid_argument("negotiated video height mismatch");
    if (!requested.width)
        requested.width = negotiated.width;
    if (!requested.height)
        requested.height = negotiated.height;
    if (!requested.codec_config.empty() && !negotiated.extradata.empty() &&
        requested.codec_config != negotiated.extradata)
        throw std::invalid_argument("codec extradata mismatch");
    if (requested.codec_config.empty())
        requested.codec_config = negotiated.extradata;
    return requested;
}

} // namespace

struct MP4Container::Backend {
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
                t.media_type = gf_isom_get_media_type(backend_->file, i);
                t.sample_entry = gf_isom_get_media_subtype(backend_->file, i, 1);
                t.timescale = gf_isom_get_media_timescale(backend_->file, i);
                detail::read_mp4_codec_info(backend_->file, i, t);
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
        description_ids_.resize(infos_.size(), 1);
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
    // Serialize index snapshot construction per source. The separate short
    // GPAC handle registry lock protects all sources' opens/closes without
    // serializing sample/index reads on existing reader handles.
    std::lock_guard lock(fork_mutex_);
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
    if (!info.sample_entry)
        throw std::invalid_argument("sample entry required for configured track");
    const auto index = reserve_track_info(info);
    description_ids_[index] =
        detail::create_mp4_sample_description(backend_->file, static_cast<u32>(index + 1), info);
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
    TrackInfo actual = info;
    actual.id = gf_isom_get_track_id(backend_->file, track);
    infos_.push_back(actual);
    description_ids_.push_back(0);
    indices_.emplace_back();
    last_dts_.emplace_back();
    origins_.push_back(0);
    sorted_indices_.push_back(false);
    sync_indices_.emplace_back();
    sync_index_ready_.push_back(false);
    return track - 1;
}

TrackIndex MP4Container::add_track(const TrackInfo& info, const CodecParameters& negotiated) {
    return add_track(mp4_track_info(info, negotiated));
}

TrackIndex MP4Container::reserve_track(MediaKind kind, std::uint32_t timescale,
                                       std::uint32_t track_id) {
    TrackInfo info{};
    info.id = track_id;
    info.timescale = timescale;
    info.media_type =
        kind == MediaKind::Video ? GF_4CC('v', 'i', 'd', 'e') : GF_4CC('m', 'e', 't', 'a');
    return reserve_track_info(info);
}

bool MP4Container::track_configured(TrackIndex index) const {
    if (index >= description_ids_.size())
        throw std::out_of_range("unknown track index");
    return description_ids_[index] != 0;
}

void MP4Container::configure_track(TrackIndex index, const CodecParameters& negotiated) {
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    if (track_configured(index))
        throw std::logic_error("track already configured");
    const auto info = mp4_track_info(infos_[index], negotiated);
    const auto description =
        detail::create_mp4_sample_description(backend_->file, static_cast<u32>(index + 1), info);
    infos_[index] = info;
    description_ids_[index] = description;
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

TrackIndex MP4Container::reserve_track(MediaKind kind, utils::Fraction timebase,
                                       std::uint32_t track_id) {
    if (timebase.numerator() <= 0 || timebase.denominator() > UINT32_MAX)
        throw std::invalid_argument("MP4 cannot represent feature timebase");
    return reserve_track(kind, static_cast<std::uint32_t>(timebase.denominator()), track_id);
}

void MP4Container::validate_timestamp(TrackIndex index, utils::Fraction timestamp) const {
    if (index >= infos_.size())
        throw std::out_of_range("unknown track index");
    (void)timestamp.ticks_exact(infos_[index].timescale);
}

TrackIndex MP4Container::add_data_track(std::uint32_t timescale) {
    TrackInfo info{};
    info.timescale = timescale;
    info.media_type = GF_4CC('m', 'e', 't', 'a');
    info.sample_entry = GF_4CC('m', 'e', 't', 't');
    return add_track(info);
}

TrackIndex MP4Container::add_video_track(std::uint32_t timescale, const CodecParameters& codec) {
    TrackInfo info{};
    info.timescale = timescale;
    info.media_type = GF_4CC('v', 'i', 'd', 'e');
    return add_track(info, codec);
}

void MP4Container::write_packet(TrackIndex index, EncodedVideoChunk& packet,
                                const std::optional<CodecParameters>& source) {
    // A packet must not copy every track's codec description. This is a
    // per-sample hot path in both software and hardware encoding.
    const auto scale = infos_.at(index).timescale;
    // Validate both coordinates before converting/moving the encoded bytes.
    const auto pts = packet.timestamp.ticks_exact(scale);
    const auto dts = packet.decode_timestamp
                         ? std::optional<Timestamp>(packet.decode_timestamp->ticks_exact(scale))
                         : std::nullopt;
    const auto target = codec_parameters(index);
    if (source)
        packet.data = convert_codec_packet(*source, target, std::move(packet.data));
    else if (target.codec == CodecId::H264 || target.codec == CodecId::H265 ||
             target.codec == CodecId::AV1 || target.codec == CodecId::MJPEG)
        throw std::runtime_error("encoded video codec must declare its packet format");
    write_sample(
        index, Sample{pts, std::move(packet.data), packet.type == EncodedVideoChunkType::Key, dts});
}

EncodedVideoChunk MP4Container::read_packet(TrackIndex index, std::size_t sample_index) {
    auto sample = read_sample(index, sample_index);
    const auto scale = infos_.at(index).timescale;
    return EncodedVideoChunk{
        std::move(sample.payload), utils::Fraction::from_ticks(sample.timestamp, scale),
        std::nullopt, sample.keyframe ? EncodedVideoChunkType::Key : EncodedVideoChunkType::Delta,
        utils::Fraction::from_ticks(sample.dts.value_or(sample.timestamp), scale)};
}

EncodedVideoChunk MP4Container::read_packet(TrackIndex index, std::size_t sample_index,
                                            const CodecParameters& expected) {
    auto packet = read_packet(index, sample_index);
    packet.data = convert_codec_packet(codec_parameters(index), expected, std::move(packet.data));
    return packet;
}

CodecParameters MP4Container::codec_parameters(TrackIndex track) const {
    if (track >= infos_.size())
        throw std::out_of_range("unknown track index");
    return mp4_codec_description(infos_[track]);
}

std::vector<TrackInfo> MP4Container::tracks() const {
    return infos_;
}

std::optional<TrackIndex> MP4Container::track_for_stream_key(std::size_t key) const {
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
    backend_->io.check_io();
    if (mode_ != Mode::Write || finalized_)
        throw std::logic_error("not writable");
    const auto track = index < infos_.size() ? static_cast<u32>(index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index");
    if (!track_configured(index))
        throw std::logic_error("cannot write samples before configuring MP4 track");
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
    const auto err = gf_isom_add_sample(backend_->file, track, description_ids_[i], &sample);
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
    ensure_pts_index(track);
    std::vector<Timestamp> result;
    const auto& entries = shared_index_ ? shared_index_->pts[track] : indices_[track];
    result.reserve(entries.size());
    for (const auto& [pts, sample_index] : entries)
        result.push_back(pts);
    return result;
}

utils::Fraction MP4Container::presentation_time(TrackIndex track, std::size_t sample_index) const {
    if (track >= infos_.size() || sample_index >= count(track) || sample_index >= UINT32_MAX)
        throw std::out_of_range("unknown MP4 sample");
    GF_ISOSample info{};
    if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track + 1),
                                    static_cast<u32>(sample_index + 1), nullptr, nullptr, &info))
        throw std::runtime_error("MP4 sample info failed");
    return utils::Fraction::from_ticks(sample_time(info.DTS, info.CTS_Offset, origins_[track]),
                                       infos_[track].timescale);
}

std::vector<utils::Fraction> MP4Container::presentation_times(TrackIndex track) {
    const auto ticks = timestamps(track);
    std::vector<utils::Fraction> result;
    result.reserve(ticks.size());
    const auto scale = infos_.at(track).timescale;
    for (const auto tick : ticks)
        result.push_back(utils::Fraction::from_ticks(tick, scale));
    return result;
}

std::size_t MP4Container::count(TrackIndex index) const {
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
    const auto track = track_index < infos_.size() ? static_cast<u32>(track_index + 1) : 0;
    if (!track)
        throw std::out_of_range("unknown track index");
    if (sample_index >= count(track_index))
        throw std::out_of_range("sample index");
    auto* sample =
        gf_isom_get_sample(backend_->file, track, static_cast<u32>(sample_index + 1), nullptr);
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
        Sample result{pts, std::move(payload), sample->IsRAP != 0, dts};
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
    const bool avc = infos_[track_index].sample_entry == GF_4CC('a', 'v', 'c', '1') ||
                     infos_[track_index].sample_entry == GF_4CC('a', 'v', 'c', '3');
    for (std::size_t i = 0; i < n; ++i) {
        if (gf_isom_get_sample_sync(backend_->file, static_cast<u32>(track_index + 1),
                                    static_cast<u32>(i + 1))) {
            // An MP4 stss entry can refer to an open-GOP recovery picture,
            // not an independently decodable IDR. Without its roll/preroll
            // dependencies, beginning there silently loses requested frames.
            // Only AVC IDR access units are safe restart points for now.
            if (avc) {
                GF_ISOSample info{};
                u64 sample_offset = 0;
                if (!gf_isom_get_sample_info_ex(backend_->file, static_cast<u32>(track_index + 1),
                                                static_cast<u32>(i + 1), nullptr, &sample_offset,
                                                &info))
                    throw std::runtime_error("AVC sync sample info failed");
                if (!independently_decodable_avc(*backend_->io.file, sample_offset, info.dataLength,
                                                 infos_[track_index].codec_config))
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

std::optional<std::string> MP4Container::metadata(std::string_view name) const {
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
    if (finalized_)
        return;
    if (mode_ == Mode::Write)
        for (std::size_t i = 0; i < description_ids_.size(); ++i)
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

namespace mpds::av {

namespace {

std::string codec_string(const CodecParameters& input) {
    if (input.codec == CodecId::MJPEG)
        return "mjpeg";
    if (input.codec == CodecId::H265) {
        if (input.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
            input.extradata.size() < 23 || input.extradata[0] != 1)
            throw std::invalid_argument("browser HEVC decoder requires valid hvcC");
        const auto& hvc = input.extradata;
        const auto space = (hvc[1] >> 6) & 3;
        const auto profile = hvc[1] & 31;
        std::uint32_t compatibility = (std::uint32_t(hvc[2]) << 24) |
                                      (std::uint32_t(hvc[3]) << 16) | (std::uint32_t(hvc[4]) << 8) |
                                      std::uint32_t(hvc[5]);
        // RFC 6381 / ISO BMFF HEVC compatibility flags use reversed bit
        // order in codec strings (e.g. 0x60000000 -> "6").
        std::uint32_t reversed = 0;
        for (int bit = 0; bit < 32; ++bit) {
            reversed = (reversed << 1) | (compatibility & 1);
            compatibility >>= 1;
        }
        std::string result = "hvc1.";
        if (space)
            result.push_back(" ABC"[space]);
        result += std::to_string(profile) + ".";
        constexpr char hex[] = "0123456789ABCDEF";
        auto make_hex = [&](std::uint32_t value) {
            std::string out;
            do {
                out.insert(out.begin(), hex[value & 15]);
                value >>= 4;
            } while (value);
            return out;
        };
        result += make_hex(reversed);
        result += (hvc[1] & 0x20) ? ".H" : ".L";
        result += std::to_string(hvc[12]);
        // Omit trailing zero constraint bytes but retain all meaningful
        // bytes in the original ISO-defined order.
        int last = 11;
        while (last >= 6 && hvc[last] == 0)
            --last;
        for (int i = 6; i <= last; ++i) {
            result.push_back('.');
            const auto byte = hvc[i];
            result.push_back(hex[byte >> 4]);
            result.push_back(hex[byte & 15]);
        }
        return result;
    }
    if (input.codec == CodecId::AV1) {
        if (input.bitstream_format != BitstreamFormat::AV1OBU || input.extradata.size() < 4 ||
            input.extradata[0] != 0x81)
            throw std::invalid_argument("browser AV1 decoder requires AV1OBU and valid av1C");
        const auto profile = (input.extradata[1] >> 5) & 7;
        const auto level = input.extradata[1] & 31;
        const auto tier = (input.extradata[2] & 0x80) ? 'H' : 'M';
        const auto depth = (input.extradata[2] & 0x20) ? 12 : (input.extradata[2] & 0x40) ? 10 : 8;
        if (profile > 2 || (depth == 12 && !(input.extradata[2] & 0x40)))
            throw std::invalid_argument("invalid AV1 profile/bit-depth configuration");
        auto two = [](unsigned value) {
            return std::string(value < 10 ? "0" : "") + std::to_string(value);
        };
        return "av01." + std::to_string(profile) + "." + two(level) + tier + "." + two(depth);
    }
    if (input.codec != CodecId::H264 ||
        input.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
        input.extradata.size() < 7 || input.extradata[0] != 1)
        throw std::invalid_argument("browser decoder requires H.264 avcC, HEVC hvcC or AV1 av1C");
    constexpr char digits[] = "0123456789abcdef";
    std::string result = "avc1.";
    for (int i = 1; i <= 3; ++i) {
        const auto byte = input.extradata[i];
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 15]);
    }
    return result;
}

unsigned nal_length_size(const CodecParameters& description) {
    if (description.codec == CodecId::H264 && description.extradata.size() >= 5)
        return (description.extradata[4] & 3) + 1;
    if (description.codec == CodecId::H265 && description.extradata.size() >= 22)
        return (description.extradata[21] & 3) + 1;

    throw std::invalid_argument("NAL length field unavailable without codec extradata");
}

std::size_t annexb_start(std::span<const std::uint8_t> data, std::size_t from,
                         std::size_t& prefix) {
    for (std::size_t i = from; i + 2 < data.size(); ++i) {
        if (data[i] == 0 && data[i + 1] == 0) {
            if (data[i + 2] == 1) {
                prefix = 3;
                return i;
            }
            if (i + 3 < data.size() && data[i + 2] == 0 && data[i + 3] == 1) {
                prefix = 4;
                return i;
            }
        }
    }
    return data.size();
}

} // namespace

Bytes convert_codec_packet(const CodecParameters& source, const CodecParameters& target,
                           std::span<const std::uint8_t> packet) {
    if (source.codec != target.codec)
        throw std::invalid_argument("codec mismatch");

    if (source.bitstream_format == target.bitstream_format) {
        if (source.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
            (source.codec != CodecId::H264 && source.codec != CodecId::H265))
            return {packet.begin(), packet.end()};

        const auto input_size = nal_length_size(source);
        const auto output_size = nal_length_size(target);
        if (input_size == output_size)
            return {packet.begin(), packet.end()};

        Bytes result;
        for (std::size_t pos = 0; pos < packet.size();) {
            if (packet.size() - pos < input_size)
                throw std::invalid_argument("truncated NAL length");

            std::uint32_t len = 0;
            for (unsigned i = 0; i < input_size; ++i)
                len = (len << 8) | packet[pos++];
            if (len == 0 || len > packet.size() - pos ||
                len > ((std::uint64_t{1} << (8 * output_size)) - 1))
                throw std::invalid_argument("invalid NAL length");

            for (unsigned i = output_size; i > 0; --i)
                result.push_back(static_cast<std::uint8_t>(len >> (8 * (i - 1))));

            result.insert(result.end(), packet.begin() + pos, packet.begin() + pos + len);
            pos += len;
        }

        return result;
    }

    if (source.codec != CodecId::H264 && source.codec != CodecId::H265)
        throw std::invalid_argument("unsupported codec packet conversion");

    if (source.bitstream_format == BitstreamFormat::LengthPrefixedNAL &&
        target.bitstream_format == BitstreamFormat::AnnexB) {
        const auto field_size = nal_length_size(source);
        Bytes result;
        std::size_t pos = 0;

        while (pos < packet.size()) {
            if (packet.size() - pos < field_size)
                throw std::invalid_argument("truncated NAL length");

            std::uint32_t len = 0;
            for (unsigned i = 0; i < field_size; ++i)
                len = (len << 8) | packet[pos++];
            if (len == 0 || len > packet.size() - pos)
                throw std::invalid_argument("invalid NAL length");

            result.insert(result.end(), {0, 0, 0, 1});
            result.insert(result.end(), packet.begin() + pos, packet.begin() + pos + len);
            pos += len;
        }

        return result;
    }
    if (source.bitstream_format == BitstreamFormat::AnnexB &&
        target.bitstream_format == BitstreamFormat::LengthPrefixedNAL) {
        const auto field_size = nal_length_size(target);
        std::size_t prefix = 0;
        std::size_t start = annexb_start(packet, 0, prefix);
        if (start == packet.size())
            throw std::invalid_argument("Annex B start code missing");

        for (std::size_t i = 0; i < start; ++i)
            if (packet[i] != 0)
                throw std::invalid_argument("invalid Annex B prefix");

        Bytes result;
        while (start < packet.size()) {
            const auto begin = start + prefix;
            std::size_t next_prefix = 0;
            const auto next = annexb_start(packet, begin, next_prefix);
            const auto len = next - begin;
            const auto max_len = (std::uint64_t{1} << (8 * field_size)) - 1;
            if (len == 0 || len > max_len)
                throw std::invalid_argument("NAL exceeds length field");

            for (unsigned i = field_size; i > 0; --i)
                result.push_back(static_cast<std::uint8_t>(len >> (8 * (i - 1))));

            result.insert(result.end(), packet.begin() + begin, packet.begin() + next);
            start = next;
            prefix = next_prefix;
        }

        return result;
    }

    throw std::invalid_argument("unsupported codec packet conversion");
}

Bytes convert_codec_packet(const CodecParameters& source, const CodecParameters& target,
                           Bytes&& packet) {
    if (source.codec != target.codec)
        throw std::invalid_argument("codec mismatch");

    if (source.bitstream_format == target.bitstream_format &&
        (source.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
         (source.codec != CodecId::H264 && source.codec != CodecId::H265) ||
         nal_length_size(source) == nal_length_size(target)))
        return std::move(packet);

    return convert_codec_packet(source, target,
                                std::span<const std::uint8_t>(packet.data(), packet.size()));
}

VideoDecoderConfig decoder_config(const CodecParameters& parameters) {
    auto normalized = parameters;
    if ((normalized.codec == CodecId::H264 || normalized.codec == CodecId::H265) &&
        !normalized.extradata.empty())
        normalized.bitstream_format = BitstreamFormat::LengthPrefixedNAL;
    return {codec_string(normalized), parameters.extradata, parameters.width, parameters.height};
}

CodecParameters codec_parameters(const VideoDecoderConfig& config) {
    CodecParameters result;
    result.width = config.coded_width;
    result.height = config.coded_height;
    result.extradata = config.description;
    if (config.codec.starts_with("avc1.") || config.codec.starts_with("avc3.")) {
        result.codec = CodecId::H264;
        result.bitstream_format = config.description.empty() ? BitstreamFormat::AnnexB
                                                             : BitstreamFormat::LengthPrefixedNAL;
    } else if (config.codec.starts_with("hvc1.") || config.codec.starts_with("hev1.")) {
        result.codec = CodecId::H265;
        result.bitstream_format = config.description.empty() ? BitstreamFormat::AnnexB
                                                             : BitstreamFormat::LengthPrefixedNAL;
    } else if (config.codec.starts_with("av01.")) {
        result.codec = CodecId::AV1;
        result.bitstream_format = BitstreamFormat::AV1OBU;
    } else if (config.codec == "mjpeg") {
        result.codec = CodecId::MJPEG;
        result.bitstream_format = BitstreamFormat::JPEG;
    } else {
        throw std::invalid_argument("unsupported video codec string: " + config.codec);
    }
    return result;
}

} // namespace mpds::av
