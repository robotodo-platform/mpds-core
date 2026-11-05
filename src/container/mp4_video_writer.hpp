#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/task.hpp"

#include <memory>
#include <optional>

namespace mpds::av {

// One video track's encoding and sample-output lifecycle. MP4Container
// remains responsible for MP4 persistence and timestamp representation.
class MP4VideoWriter {
  public:
    MP4VideoWriter(MP4Container& storage, TrackIndex track, std::unique_ptr<VideoEncoder> encoder,
                   std::optional<std::uint64_t> bitrate, std::optional<double> framerate);
    ~MP4VideoWriter();

    void validate_timestamp(utils::Fraction timestamp) const;
    void configure(const Image& image);
    void write(utils::Fraction timestamp, std::shared_ptr<const Image> image);
    utils::Task<void> flush();
    bool configured() const;
    void close() noexcept;

  private:
    void write_outputs();

    MP4Container& storage_;
    TrackIndex track_;
    std::unique_ptr<VideoEncoder> encoder_;
    std::optional<std::uint64_t> bitrate_;
    std::optional<double> framerate_;
    std::optional<utils::Fraction> last_written_;
};

} // namespace mpds::av
