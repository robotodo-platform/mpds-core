#pragma once

#include <condition_variable>
#include <coroutine>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mpds::utils {

// Must enqueue callbacks for later serial execution, never invoke inline.
// The caller owns the executor and keeps it alive until all Tasks finish.
using Schedule = std::function<void(std::function<void()>)>;

namespace detail {
using ExecutionGate = std::recursive_mutex;

class Continuation {
  public:
    std::shared_ptr<ExecutionGate> gate;
    std::coroutine_handle<> coroutine;
    bool cancelled = false; // All access is under gate.

    void run() {
        std::lock_guard lock(*gate);
        if (!cancelled && coroutine)
            coroutine.resume();
    }

    void cancel() {
        std::lock_guard lock(*gate);
        cancelled = true;
        coroutine = {};
    }
};

class TaskPromiseBase {
  public:
    std::exception_ptr error;
    std::coroutine_handle<> continuation;
    std::shared_ptr<ExecutionGate> gate = std::make_shared<ExecutionGate>();
    std::mutex mutex;
    std::condition_variable completed_cv;
    bool completed = false;

    std::shared_ptr<ExecutionGate> execution_gate() const {
        return gate;
    }

    std::suspend_always initial_suspend() const noexcept {
        return {};
    }

    class FinalAwaiter {
      public:
        bool await_ready() const noexcept {
            return false;
        }

        template <class P>
        std::coroutine_handle<> await_suspend(std::coroutine_handle<P> h) const noexcept {
            auto& p = h.promise();
            const auto next = p.continuation;
            {
                std::lock_guard lock(p.mutex);
                p.completed = true;
            }
            p.completed_cv.notify_all();
            return next ? next : std::noop_coroutine();
        }

        void await_resume() const noexcept {}
    };

    FinalAwaiter final_suspend() const noexcept {
        return {};
    }

    void unhandled_exception() noexcept {
        error = std::current_exception();
    }

    void rethrow() const {
        if (error)
            std::rethrow_exception(error);
    }
};

class ScheduleAwaiter {
  public:
    const Schedule* schedule;
    std::shared_ptr<Continuation> pending;

    explicit ScheduleAwaiter(const Schedule& s) : schedule(&s) {}

    ScheduleAwaiter(const ScheduleAwaiter&) = delete;
    ScheduleAwaiter(ScheduleAwaiter&&) = default;

    ~ScheduleAwaiter() {
        if (pending)
            pending->cancel();
    }

    bool await_ready() const noexcept {
        return false;
    }

    template <class P> bool await_suspend(std::coroutine_handle<P> h) {
        if (!*schedule)
            throw std::invalid_argument("Dataset requires a serial executor");
        pending = std::make_shared<Continuation>(Continuation{h.promise().execution_gate(), h});
        auto state = pending;
        (*schedule)([state] { state->run(); });
        return true;
    }

    void await_resume() const noexcept {}
};
} // namespace detail

inline detail::ScheduleAwaiter schedule_on(const Schedule& schedule) {
    return detail::ScheduleAwaiter(schedule);
}

template <class T = void> class Task;

template <class T> class Task {
  public:
    class promise_type : public detail::TaskPromiseBase {
      public:
        std::optional<T> result;

        Task get_return_object() {
            return Task{Handle::from_promise(*this)};
        }

        template <class U> void return_value(U&& value) {
            result.emplace(std::forward<U>(value));
        }
    };

    using Handle = std::coroutine_handle<promise_type>;

    explicit Task(Handle h) : handle_(h) {}

    Task(Task&& other) noexcept
        : handle_(std::exchange(other.handle_, {})),
          started_(std::exchange(other.started_, false)) {}

    Task& operator=(Task&&) = delete;
    Task(const Task&) = delete;

    ~Task() {
        if (handle_) {
            // Keep the gate alive until after the lock guard releases it.
            auto gate = handle_.promise().gate;
            std::lock_guard lock(*gate);
            handle_.destroy();
        }
    }

    bool await_ready() const {
        return ready();
    }

    template <class P> std::coroutine_handle<> await_suspend(std::coroutine_handle<P> parent) {
        handle_.promise().continuation = parent;
        if constexpr (requires(P& p) { p.execution_gate(); })
            handle_.promise().gate = parent.promise().execution_gate();
        if (std::exchange(started_, true))
            return std::noop_coroutine();
        return handle_;
    }

    T await_resume() {
        std::lock_guard lock(*handle_.promise().gate);
        auto& p = handle_.promise();
        p.rethrow();
        return std::move(*p.result);
    }

    bool ready() const {
        std::lock_guard lock(handle_.promise().mutex);
        return handle_.promise().completed;
    }

    void start() {
        if (!std::exchange(started_, true)) {
            std::lock_guard lock(*handle_.promise().gate);
            handle_.resume();
        }
    }

    T get() {
        start();
        auto& p = handle_.promise();
        std::unique_lock lock(p.mutex);
        p.completed_cv.wait(lock, [&] { return p.completed; });
        lock.unlock();
        return await_resume();
    }

  private:
    Handle handle_;
    bool started_ = false;
};

template <> class Task<void> {
  public:
    class promise_type : public detail::TaskPromiseBase {
      public:
        Task get_return_object() {
            return Task{Handle::from_promise(*this)};
        }

        void return_void() noexcept {}
    };

    using Handle = std::coroutine_handle<promise_type>;

    explicit Task(Handle h) : handle_(h) {}

    Task(Task&& other) noexcept
        : handle_(std::exchange(other.handle_, {})),
          started_(std::exchange(other.started_, false)) {}

    Task& operator=(Task&&) = delete;
    Task(const Task&) = delete;

    ~Task() {
        if (handle_) {
            // Keep the gate alive until after the lock guard releases it.
            auto gate = handle_.promise().gate;
            std::lock_guard lock(*gate);
            handle_.destroy();
        }
    }

    bool await_ready() const {
        return ready();
    }

    template <class P> std::coroutine_handle<> await_suspend(std::coroutine_handle<P> parent) {
        handle_.promise().continuation = parent;
        if constexpr (requires(P& p) { p.execution_gate(); })
            handle_.promise().gate = parent.promise().execution_gate();
        if (std::exchange(started_, true))
            return std::noop_coroutine();
        return handle_;
    }

    void await_resume() {
        std::lock_guard lock(*handle_.promise().gate);
        handle_.promise().rethrow();
    }

    bool ready() const {
        std::lock_guard lock(handle_.promise().mutex);
        return handle_.promise().completed;
    }

    void start() {
        if (!std::exchange(started_, true)) {
            std::lock_guard lock(*handle_.promise().gate);
            handle_.resume();
        }
    }

    void get() {
        start();
        auto& p = handle_.promise();
        std::unique_lock lock(p.mutex);
        p.completed_cv.wait(lock, [&] { return p.completed; });
        lock.unlock();
        await_resume();
    }

  private:
    Handle handle_;
    bool started_ = false;
};

} // namespace mpds::utils
