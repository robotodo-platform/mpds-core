// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/utils/task.hpp"
#include <algorithm>
#include <vector>

namespace mpds::utils {

class AsyncEvent : public std::enable_shared_from_this<AsyncEvent> {
  public:
    std::uint64_t version() const {
        std::lock_guard lock(mutex_);
        return version_;
    }

    class Waiter {
      public:
        std::shared_ptr<AsyncEvent> event;
        std::uint64_t observed;
        Schedule schedule;
        std::shared_ptr<detail::Continuation> pending;

        Waiter(std::shared_ptr<AsyncEvent> e, std::uint64_t v, Schedule s)
            : event(std::move(e)), observed(v), schedule(std::move(s)) {}

        Waiter(const Waiter&) = delete;
        Waiter(Waiter&&) = default;

        ~Waiter() {
            if (!pending)
                return;
            pending->cancel();
            std::lock_guard lock(event->mutex_);
            std::erase_if(event->waiters_, [&](const auto& waiter) {
                return waiter.continuation == pending;
            });
        }

        bool await_ready() const {
            std::lock_guard lock(event->mutex_);
            return event->version_ != observed;
        }

        template <class P> bool await_suspend(std::coroutine_handle<P> h) {
            auto state = std::make_shared<detail::Continuation>(detail::Continuation{
                .gate = h.promise().execution_gate(),
                .coroutine = h,
            });
            std::lock_guard lock(event->mutex_);
            if (event->version_ != observed)
                return false;
            pending = std::move(state);
            event->waiters_.push_back({
                .continuation = pending,
                .schedule = schedule,
            });
            return true;
        }

        void await_resume() const noexcept {}
    };

    Waiter wait(std::uint64_t observed, Schedule schedule = {}) {
        return Waiter{shared_from_this(), observed, std::move(schedule)};
    }

    void signal() {
        // Inline resumption may release the last external owner of this event.
        auto keep_alive = shared_from_this();
        std::vector<WaiterRegistration> waiters;
        {
            std::lock_guard lock(mutex_);
            ++version_;
            waiters = std::exchange(waiters_, {});
        }
        for (auto& waiter : waiters) {
            if (waiter.schedule)
                waiter.schedule(
                    [continuation = std::move(waiter.continuation)] { continuation->run(); });
            else
                waiter.continuation->run();
        }
    }

  private:
    friend class Waiter;

    struct WaiterRegistration {
        std::shared_ptr<detail::Continuation> continuation;
        Schedule schedule;
    };

    mutable std::mutex mutex_;
    std::uint64_t version_ = 0;
    std::vector<WaiterRegistration> waiters_;
};

} // namespace mpds::utils
