// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mpds/codecs/common.hpp"
#include "mpds/utils/io.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mpds::container {
using Timestamp = std::int64_t;

using TrackIndex = std::size_t;

enum class TrackKind { Video, Data, Other };

struct TrackInfo {
    std::optional<std::string> title;
    TrackKind kind = TrackKind::Other;
    std::uint32_t timescale = 1'000'000;
};

} // namespace mpds::container

namespace mpds::container {

// libisomedia-backed container over a seekable FileIO (never a filesystem path).
// Operations on a single instance are synchronized, including lazy read indexes
// and GPAC's mutable I/O cursor. Concurrent reads on one handle are safe but
// serialized; fork_reader() enables parallel reads with independent handles.
class MP4Container final {
  public:
    static constexpr std::uint32_t DefaultTimescale = 1'000'000;
    enum class Mode { Read, Write };
    enum class SearchMode { Before, After, Exact };
    using TrackKind = container::TrackKind;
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
    // Create a track; its sample descriptions are installed by write().
    TrackIndex add_track(const TrackInfo&);
    bool track_configured(TrackIndex track_index) const;
    void validate_timestamp(TrackIndex track_index, utils::Fraction timestamp) const;
    // Codec-facing API: MP4 sample-description indices remain internal.
    void write(TrackIndex track_index, codecs::EncodedSample sample);
    codecs::EncodedSample read(TrackIndex track_index, std::size_t sample_index,
                               bool include_configuration = true);
    std::vector<TrackInfo> tracks() const;
    TrackKind track_kind(TrackIndex track_index) const;
    // Exact native trak/udta/name lookup. Missing titles do not match;
    // ambiguous titles are an error rather than picking a physical track.
    std::optional<TrackIndex> find_track_by_title(std::string_view title) const;
    std::size_t count_samples(TrackIndex track_index) const;
    std::optional<std::size_t> find_sample_index(TrackIndex track_index, utils::Fraction timestamp,
                                                 SearchMode mode);
    // Find a safe decode restart in decode order. For AVC, open-GOP stss
    // recovery points without the necessary preroll are not sufficient.
    std::optional<std::size_t> find_sync_sample_index(TrackIndex track_index,
                                                      std::size_t sample_index) const;
    // Safe decode restart for a presentation target, accounting for open GOPs.
    std::optional<std::size_t> find_decode_start_index(TrackIndex track_index,
                                                       std::size_t target_index) const;
    // First presentation index at or after timestamp, or strictly after it if upper.
    std::size_t presentation_index_bound(TrackIndex track_index, utils::Fraction timestamp,
                                          bool upper = false, std::size_t first = 0);
    // Read a sample's presentation timestamp without loading its payload.
    utils::Fraction presentation_time(TrackIndex track_index, std::size_t sample_index) const;
    // Presentation timestamp and zero-based decode-order sample index.
    std::pair<utils::Fraction, std::size_t>
    presentation_sample_at(TrackIndex track_index, std::size_t presentation_index);
    std::vector<utils::Fraction> presentation_times(TrackIndex track_index);
    std::optional<std::string> metadata(std::string_view key) const;
    void set_metadata(std::string_view key, std::string_view value);
    void finalize();

  private:
    struct StoredSample {
        Packet packet;
        std::uint32_t description_index;
    };

    void write_sample(TrackIndex, Packet, std::uint32_t description_index);
    StoredSample read_sample(TrackIndex, std::size_t);
    struct ReadIndex {
        std::vector<TrackInfo> tracks;
        std::vector<Timestamp> origins;
        std::vector<std::size_t> counts;
        std::vector<bool> decode_is_presentation;
        std::vector<std::vector<std::pair<Timestamp, std::uint32_t>>> pts;
        std::vector<bool> all_sync;
        std::vector<std::vector<std::size_t>> sync;
        std::unordered_map<std::string, std::string> metadata;
    };

    MP4Container(std::shared_ptr<utils::FileIO> file, Mode mode,
                 std::shared_ptr<const ReadIndex> shared_index);
    std::shared_ptr<const ReadIndex> shared_index_;
    mutable std::recursive_mutex mutex_; // One GPAC handle and its lazy caches.
    class Backend;
    std::unique_ptr<Backend> backend_;
    Mode mode_;
    bool finalized_ = false;
    std::vector<std::uint32_t> active_sample_descriptions_;
    std::vector<std::vector<std::optional<codecs::CodecConfig>>> descriptions_;
    std::vector<std::vector<std::pair<Timestamp, std::uint32_t>>> indices_;
    std::vector<TrackInfo> infos_;
    std::vector<std::optional<Timestamp>> last_dts_;
    std::vector<std::optional<std::uint32_t>> last_decode_duration_;
    std::vector<bool> sorted_indices_;
    mutable std::vector<std::vector<std::size_t>> sync_indices_;
    mutable std::vector<bool> sync_index_ready_;
    mutable std::vector<bool> all_samples_sync_;
    std::vector<Timestamp> origins_;
    std::uint32_t movie_timescale_ = 1;
    void configure_track(TrackIndex, const codecs::CodecConfig&);
    bool decode_order_is_presentation_order(TrackIndex track_index) const;
    void ensure_pts_index(TrackIndex track_index);
    void ensure_sync_index(TrackIndex track_index);
};
} // namespace mpds::container
