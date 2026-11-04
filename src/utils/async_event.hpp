#pragma once

#include "mpds/utils/task.hpp"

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
            if (event->waiter_ == pending)
                event->waiter_.reset();
        }

        bool await_ready() const {
            std::lock_guard lock(event->mutex_);
            return event->version_ != observed;
        }

        template <class P> bool await_suspend(std::coroutine_handle<P> h) {
            if (!schedule)
                throw std::invalid_argument("codec notification requires a serial executor");
            auto state = std::make_shared<detail::Continuation>(
                detail::Continuation{h.promise().execution_gate(), h});
            std::lock_guard lock(event->mutex_);
            if (event->version_ != observed)
                return false;
            if (event->waiter_)
                throw std::logic_error("concurrent codec waiters unsupported");
            pending = std::move(state);
            event->waiter_ = pending;
            event->schedule_ = schedule;
            return true;
        }

        void await_resume() const noexcept {}
    };

    Waiter wait(std::uint64_t observed, Schedule schedule) {
        return Waiter{shared_from_this(), observed, std::move(schedule)};
    }

    void signal() {
        std::shared_ptr<detail::Continuation> waiter;
        Schedule schedule;
        {
            std::lock_guard lock(mutex_);
            ++version_;
            waiter = std::exchange(waiter_, {});
            if (waiter)
                schedule = std::move(schedule_);
        }
        if (waiter)
            schedule([waiter] { waiter->run(); });
    }

  private:
    friend class Waiter;
    mutable std::mutex mutex_;
    std::uint64_t version_ = 0;
    std::shared_ptr<detail::Continuation> waiter_;
    Schedule schedule_;
};

} // namespace mpds::utils
