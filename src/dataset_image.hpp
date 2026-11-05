#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/spec.hpp"
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mpds::detail {

inline void validate_image(const ImageSpec& spec, const std::shared_ptr<const Image>& image,
                           std::string_view name) {
    if (!image || (spec.pixel_format && image->pixel_format() != *spec.pixel_format) ||
        (spec.shape && (image->height() != (*spec.shape)[0] ||
                        image->width() != (*spec.shape)[1] ||
                        (spec.shape->size() == 3 &&
                         image->pixel_format() != PixelFormat::RGB24))))
        throw std::invalid_argument("image does not match Dataset column specification: " +
                                    std::string(name));
}

} // namespace mpds::detail
