// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <utility>

namespace mpds::utils {

// Cleanup stays attached to the coroutine frame, including when it is cancelled.
template <class F> class ScopeExit {
  public:
    explicit ScopeExit(F cleanup) : cleanup_(std::move(cleanup)) {}

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ScopeExit(ScopeExit&&) = delete;
    ScopeExit& operator=(ScopeExit&&) = delete;

    ~ScopeExit() {
        if (active_)
            cleanup_();
    }

    void dismiss() noexcept {
        active_ = false;
    }

  private:
    F cleanup_;
    bool active_ = true;
};

} // namespace mpds::utils
