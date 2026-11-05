#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/spec.hpp"
#include "mpds/utils/task.hpp"
#include <any>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace mpds::detail {

// Decoder-aware access to one MP4 video track. The container owns indexing;
// this reader owns only decode progression and reordered output.
class VideoReader {
  public:
    VideoReader(av::MP4Container& storage, av::TrackIndex track, std::string column,
                std::string decoder, std::any options, ImageSpec image_spec,
                utils::Schedule& executor);
    ~VideoReader();

    utils::Task<std::shared_ptr<const Image>> read(utils::Fraction timestamp,
                                                    av::MP4Container::SearchMode mode);
    void close();

  private:
    void make_decoder();
    void clear_progress();

    av::MP4Container& storage_;
    av::TrackIndex track_;
    std::string column_;
    std::string decoder_name_;
    std::any decoder_options_;
    ImageSpec image_spec_;
    utils::Schedule& executor_;
    std::unique_ptr<av::VideoDecoder> decoder_;
    std::optional<std::size_t> next_;
    std::optional<av::VideoFrame> last_;
    std::map<utils::Fraction, std::shared_ptr<const Image>> future_;
    std::unique_ptr<utils::Task<void>> flush_;
    bool interrupted_ = false;
};

} // namespace mpds::detail
