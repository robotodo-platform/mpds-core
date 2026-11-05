#pragma once

#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/task.hpp"
#include <any>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace mpds::av {

// Decoder-aware access to one MP4 video track. The container owns indexing;
// this reader owns only decode progression and reordered output.
class MP4VideoReader {
  public:
    MP4VideoReader(MP4Container& storage, TrackIndex track, std::string decoder,
                std::any options, std::optional<PixelFormat> output_format,
                utils::Schedule& executor);
    ~MP4VideoReader();

    utils::Task<std::shared_ptr<const Image>> read(utils::Fraction timestamp,
                                                    MP4Container::SearchMode mode);
    void close();

  private:
    void make_decoder();
    void clear_progress();

    MP4Container& storage_;
    TrackIndex track_;
    std::string decoder_name_;
    std::any decoder_options_;
    std::optional<PixelFormat> output_format_;
    utils::Schedule& executor_;
    std::unique_ptr<VideoDecoder> decoder_;
    std::optional<std::size_t> next_;
    std::optional<VideoFrame> last_;
    std::map<utils::Fraction, std::shared_ptr<const Image>> future_;
    std::unique_ptr<utils::Task<void>> flush_;
    bool interrupted_ = false;
};

} // namespace mpds::av
