#include "video_reader.hpp"
#include "dataset_image.hpp"
#include <stdexcept>
#include <utility>

namespace mpds::detail {

VideoReader::VideoReader(av::MP4Container& storage, av::TrackIndex track, std::string column,
                         std::string decoder, std::any options, ImageSpec image_spec,
                         utils::Schedule& executor)
    : storage_(storage), track_(track), column_(std::move(column)),
      decoder_name_(std::move(decoder)), decoder_options_(std::move(options)),
      image_spec_(std::move(image_spec)), executor_(executor) {
    make_decoder();
}

VideoReader::~VideoReader() {
    close();
}

void VideoReader::make_decoder() {
    decoder_ = av::make_video_decoder(decoder_name_, decoder_options_, executor_);
    if (image_spec_.pixel_format)
        decoder_->set_output_pixel_format(*image_spec_.pixel_format);
    if (decoder_->state() == av::CodecState::Closed)
        throw std::invalid_argument("video decoder is closed: " + column_);
}

void VideoReader::clear_progress() {
    flush_.reset();
    next_.reset();
    last_.reset();
    future_.clear();
    interrupted_ = false;
}

void VideoReader::close() {
    clear_progress();
    if (decoder_)
        decoder_->close();
}

utils::Task<std::shared_ptr<const Image>>
VideoReader::read(utils::Fraction timestamp, av::MP4Container::SearchMode mode) {
    const auto target = storage_.find_sample_index(track_, timestamp, mode);
    if (!target)
        co_return nullptr;
    if (decoder_->state() == av::CodecState::Closed) {
        clear_progress();
        make_decoder();
    }

    const auto target_pts = storage_.presentation_time(track_, *target);
    const auto sync = storage_.find_decode_start_index(track_, *target);
    if (!sync)
        throw std::runtime_error("no preceding sync sample");
    const bool backwards = last_ && target_pts < last_->timestamp;
    const bool jump = next_ && *sync > *next_ && !future_.contains(target_pts);
    if (!next_ || interrupted_ || backwards || jump) {
        clear_progress();
        decoder_->reset();
        next_ = *sync;
    }

    struct ReadProgress {
        bool& interrupted;
        bool complete = false;
        ~ReadProgress() {
            if (!complete)
                interrupted = true;
        }
    } progress{interrupted_};

    try {
        decoder_->set_output_timestamp_threshold(target_pts);
        auto accept = [&](utils::Fraction pts, std::shared_ptr<const Image> image) {
            validate_image(image_spec_, image, column_);
            last_ = av::VideoFrame{std::move(image), pts, {}};
            future_.erase(future_.begin(), future_.lower_bound(pts));
            future_.erase(pts);
        };
        if (!last_ || last_->timestamp != target_pts) {
            if (auto cached = future_.find(target_pts); cached != future_.end()) {
                accept(target_pts, std::move(cached->second));
            } else {
                while (!last_ || last_->timestamp != target_pts) {
                    while (auto value = decoder_->try_receive()) {
                        const auto pts = value->timestamp;
                        auto image = std::move(value->image);
                        if (pts == target_pts) {
                            accept(pts, std::move(image));
                            break;
                        }
                        if (pts > target_pts)
                            future_.try_emplace(pts, std::move(image));
                    }
                    if (last_ && last_->timestamp == target_pts)
                        break;
                    if (flush_ && flush_->ready()) {
                        co_await std::move(*flush_);
                        flush_.reset();
                        throw std::runtime_error("decoder did not produce requested MPDS sample");
                    }
                    if (*next_ < storage_.count(track_)) {
                        auto sample = storage_.read_video_sample(
                            track_, *next_, decoder_->state() == av::CodecState::Unconfigured);
                        decoder_->decode(std::move(sample));
                        ++*next_;
                        co_await utils::schedule_on(executor_);
                    } else if (!flush_) {
                        flush_ = std::make_unique<utils::Task<void>>(decoder_->flush());
                        flush_->start();
                    } else {
                        co_await decoder_->wait_for_output();
                    }
                }
            }
        }
        progress.complete = true;
        co_return last_ ? last_->image : nullptr;
    } catch (...) {
        clear_progress();
        if (decoder_->state() != av::CodecState::Closed) {
            try {
                decoder_->reset();
            } catch (...) {
            }
        }
        throw;
    }
}

} // namespace mpds::detail
