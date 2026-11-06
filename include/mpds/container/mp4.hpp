#pragma once
#include "mpds/codecs/av_codec.hpp"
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
    Bytes codec_privdata; // MP4 decoder configuration record (avcC / hvcC / av1C)
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t object_type = 0; // MPEG-4 ObjectTypeIndication (e.g., JPEG in mp4v)
    std::string title;             // Native trak/udta/name, logical dataset column identity
};

} // namespace mpds::av

namespace mpds::av {

// libisomedia-backed container over a seekable FileIO (never a filesystem path).
// Operations on a single instance are synchronized, including lazy read indexes
// and GPAC's mutable I/O cursor. Concurrent reads on one handle are safe but
// serialized; fork_reader() enables parallel reads with independent handles.
class MP4Container final {
  public:
    static constexpr std::uint32_t DefaultTimescale = 1'000'000;
    enum class Mode { Read, Write };
    enum class SearchMode { Before, After, Exact };
    enum class TrackKind { Video, Data, Other };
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
    // Data tracks are ready immediately; video tracks retain their stable
    // index while waiting for the encoder's decoder configuration.
    TrackIndex add_data_track(std::optional<std::uint32_t> timescale = {}, std::uint32_t track_id = 0,
                              std::string_view title = {});
    TrackIndex add_video_track(std::optional<std::uint32_t> timescale = {}, std::uint32_t track_id = 0,
                               std::string_view title = {});
    bool track_configured(TrackIndex index) const;
    static void validate_timebases(std::span<const utils::Fraction> timebases);
    void validate_timestamp(TrackIndex index, utils::Fraction timestamp) const;
    // Write an opaque data sample using the track's native MP4 timebase.
    void write_data_sample(TrackIndex index, utils::Fraction timestamp, Bytes payload);
    // A config precedes its packet; config-only samples install a description
    // without creating an MP4 media sample. At least one field must be present.
    void write_video_sample(TrackIndex index, VideoSample sample);
    // Stateless sample access. Request the decoder configuration explicitly
    // when starting/restarting a decoder; another reader's progress is irrelevant.
    VideoSample read_video_sample(TrackIndex index, std::size_t sample_index,
                                  bool include_configuration = false);
    VideoDecoderConfig video_config(TrackIndex track) const;
    std::vector<TrackInfo> tracks() const;
    TrackKind track_kind(TrackIndex track) const;
    // Exact native trak/udta/name lookup. Missing titles do not match;
    // ambiguous titles are an error rather than picking a physical track.
    std::optional<TrackIndex> track_for_title(std::string_view title) const;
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
    // Safe decode restart for a presentation target, accounting for open GOPs.
    std::optional<std::size_t> find_decode_start_index(TrackIndex track,
                                                       std::size_t target_index) const;
    // Lower bound in presentation order, not decode order.
    std::size_t lower_bound_presentation_index(TrackIndex track, utils::Fraction timestamp);
    std::vector<Timestamp> timestamps(TrackIndex track);
    // Read a sample's presentation timestamp without loading its payload.
    utils::Fraction presentation_time(TrackIndex track, std::size_t sample_index) const;
    // Read a timestamp by presentation-order index (not decode-order sample index).
    utils::Fraction presentation_time_at(TrackIndex track, std::size_t presentation_index);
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
    mutable std::recursive_mutex mutex_; // One GPAC handle and its lazy caches.
    struct Backend;
    std::unique_ptr<Backend> backend_;
    Mode mode_;
    bool finalized_ = false;
    std::vector<std::uint32_t> description_ids_;
    mutable std::vector<std::optional<std::string>> codec_strings_;
    std::vector<std::vector<std::pair<Timestamp, std::uint32_t>>> indices_;
    std::vector<TrackInfo> infos_;
    std::vector<std::optional<Timestamp>> last_dts_;
    std::vector<bool> sorted_indices_;
    mutable std::vector<std::vector<std::size_t>> sync_indices_;
    mutable std::vector<bool> sync_index_ready_;
    std::vector<Timestamp> origins_;
    std::uint32_t movie_timescale_ = 1000;
    TrackIndex reserve_track_info(const TrackInfo&);
    void configure_video_track(TrackIndex track, const VideoDecoderConfig& config);
    void ensure_pts_index(TrackIndex track);
    void ensure_sync_index(TrackIndex track);
};
} // namespace mpds::av
