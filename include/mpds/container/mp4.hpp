#pragma once
#include "mpds/codecs/bitstream.hpp"
#include "mpds/utils/io.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mpds::av {
using Timestamp = std::int64_t;

struct Sample {
    Timestamp timestamp;
    Bytes payload;
    bool keyframe = true;
    std::optional<Timestamp> dts;
};

using TrackIndex = std::size_t;

struct TrackInfo {
    std::uint32_t id = 0; // Original MP4 track ID, metadata only
    std::uint32_t media_type = 0;
    std::uint32_t sample_entry = 0;
    std::uint32_t timescale = 0;
    Bytes codec_config; // MP4 decoder configuration record (avcC / hvcC / av1C)
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t object_type = 0; // MPEG-4 ObjectTypeIndication (e.g., JPEG in mp4v)
};

} // namespace mpds::av

namespace mpds::av {

// libisomedia-backed reader over a seekable FileIO (never a filesystem path).
class MP4Container final {
  public:
    enum class Mode { Read, Write };
    enum class SearchMode { Before, After, Exact };
    enum class MediaKind { Data, Video };
    explicit MP4Container(std::shared_ptr<utils::FileIO> file, Mode mode = Mode::Read);

    Mode mode() const noexcept {
        return mode_;
    }

    // Independent GPAC handle, shared immutable timestamp, sync and track indexes.
    // The underlying FileIO must remain immutable and support concurrent read_at().
    std::shared_ptr<MP4Container> fork_reader();
    ~MP4Container();
    MP4Container(const MP4Container&) = delete;
    MP4Container& operator=(const MP4Container&) = delete;
    // Returns the zero-based index; ISO track_ID remains in TrackInfo::id.
    TrackIndex add_track(const TrackInfo&);
    TrackIndex add_track(const TrackInfo&, const CodecParameters&);
    // Reserve a stable physical MP4 track index. Data tracks receive a
    // complete mett sample description immediately; video tracks await
    // negotiated codec parameters before samples can be written.
    TrackIndex reserve_track(MediaKind kind, std::uint32_t timescale, std::uint32_t track_id = 0);
    void configure_track(TrackIndex index, const CodecParameters& negotiated);
    bool track_configured(TrackIndex index) const;
    // Media registration accepts clock information for all tracks, and
    // negotiated codec parameters only for video tracks.
    static void validate_timebases(std::span<const utils::Fraction> timebases);
    TrackIndex reserve_track(MediaKind kind, utils::Fraction timebase, std::uint32_t track_id = 0);
    void validate_timestamp(TrackIndex index, utils::Fraction timestamp) const;
    TrackIndex add_data_track(std::uint32_t timescale);
    TrackIndex add_video_track(std::uint32_t timescale, const CodecParameters& codec);
    // Write an opaque data sample using the track's native MP4 timebase.
    void write_data_sample(TrackIndex index, utils::Fraction timestamp, Bytes payload);
    void write_packet(TrackIndex index, EncodedVideoChunk& packet,
                      const std::optional<CodecParameters>& source);
    // Preserve MP4-native encoded samples without redundant codec conversion.
    EncodedVideoChunk read_packet(TrackIndex index, std::size_t sample_index);
    CodecParameters codec_parameters(TrackIndex track) const;
    std::vector<TrackInfo> tracks() const;
    // MPDS stream key is (positive MP4 track_ID - 1), falling back to the
    // physical zero-based index if the track_ID is absent.
    std::optional<TrackIndex> track_for_stream_key(std::size_t key) const;
    void write_sample(TrackIndex track, Sample sample);
    std::size_t count(TrackIndex track) const;
    Sample read_sample(TrackIndex track, std::size_t sample_index);
    std::optional<std::size_t> find_sample_index(TrackIndex track, Timestamp timestamp,
                                                 SearchMode mode);
    std::optional<std::size_t> find_sample_index(TrackIndex track, utils::Fraction timestamp,
                                                 SearchMode mode);
    // Find a safe decode restart in decode order. For AVC, open-GOP stss
    // recovery points without the necessary preroll are not sufficient.
    std::optional<std::size_t> find_sync_sample_index(TrackIndex track,
                                                      std::size_t sample_index) const;
    std::vector<Timestamp> timestamps(TrackIndex track);
    // Read a sample's presentation timestamp without loading its payload.
    utils::Fraction presentation_time(TrackIndex track, std::size_t sample_index) const;
    std::vector<utils::Fraction> presentation_times(TrackIndex track);
    std::optional<std::string> metadata(std::string_view key) const;
    void set_metadata(std::string_view key, std::string_view value);
    void finalize();

  private:
    static void validate_timescales(std::span<const std::uint32_t> scales);

    struct ReadIndex {
        std::vector<TrackInfo> tracks;
        std::vector<Timestamp> origins;
        std::vector<std::size_t> counts;
        std::vector<std::vector<std::pair<Timestamp, std::uint32_t>>> pts;
        std::vector<std::vector<std::size_t>> sync;
        std::unordered_map<std::string, std::string> metadata;
    };

    MP4Container(std::shared_ptr<utils::FileIO> file, Mode mode,
                 std::shared_ptr<const ReadIndex> shared_index);
    std::shared_ptr<const ReadIndex> shared_index_;
    std::mutex fork_mutex_; // Protects snapshot publication only, never sample I/O.
    struct Backend;
    std::unique_ptr<Backend> backend_;
    Mode mode_;
    bool finalized_ = false;
    std::vector<std::uint32_t> description_ids_;
    std::vector<std::vector<std::pair<Timestamp, std::uint32_t>>> indices_;
    std::vector<TrackInfo> infos_;
    std::vector<std::optional<Timestamp>> last_dts_;
    std::vector<bool> sorted_indices_;
    mutable std::vector<std::vector<std::size_t>> sync_indices_;
    mutable std::vector<bool> sync_index_ready_;
    std::vector<Timestamp> origins_;
    std::uint32_t movie_timescale_ = 1000;
    TrackIndex reserve_track_info(const TrackInfo&);
    void ensure_pts_index(TrackIndex track);
    void ensure_sync_index(TrackIndex track);
};
} // namespace mpds::av
