// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>

namespace mpds {

// A requested capability is unavailable or unsupported in this environment.
class UnsupportedError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

} // namespace mpds
