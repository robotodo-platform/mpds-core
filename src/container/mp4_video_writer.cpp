#include "mp4_video_writer.hpp"

#include <stdexcept>
#include <utility>

namespace mpds::av {

MP4VideoWriter::MP4VideoWriter(MP4Container& storage, TrackIndex track,
                               std::unique_ptr<VideoEncoder> encoder,
                               std::optional<std::uint64_t> bitrate,
                               std::optional<double> framerate)
    : storage_(storage), track_(track), encoder_(std::move(encoder)), bitrate_(bitrate),
      framerate_(framerate) {
    if (!encoder_)
        throw std::invalid_argument("video writer requires an encoder");
}

MP4VideoWriter::~MP4VideoWriter() {
    close();
}

void MP4VideoWriter::validate_timestamp(utils::Fraction timestamp) const {
    if (last_written_ && timestamp <= *last_written_)
        throw std::invalid_argument("MPDS column timestamps must be strictly increasing");
    storage_.validate_timestamp(track_, timestamp);
}

void MP4VideoWriter::configure(const Image& image) {
    if (encoder_->state() == CodecState::Unconfigured)
        encoder_->configure(VideoEncoderConfig{"", image.width(), image.height(), bitrate_,
                                              framerate_, image.pixel_format()});
}

void MP4VideoWriter::write(utils::Fraction timestamp, std::shared_ptr<const Image> image) {
    encoder_->encode({std::move(image), timestamp, {}});
    write_outputs();
    last_written_ = timestamp;
}

void MP4VideoWriter::write_outputs() {
    while (auto sample = encoder_->try_receive())
        storage_.write_video_sample(track_, std::move(*sample));
}

utils::Task<void> MP4VideoWriter::flush() {
    co_await encoder_->flush();
    write_outputs();
}

bool MP4VideoWriter::configured() const {
    return storage_.track_configured(track_);
}

void MP4VideoWriter::close() noexcept {
    encoder_->close();
}

} // namespace mpds::av
