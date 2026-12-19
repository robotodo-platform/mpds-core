// SPDX-License-Identifier: Apache-2.0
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
#include <vector>

namespace mpds::utils {

// Codec callbacks must be deferred, never invoked inline. The backend or
// caller supplying a schedule keeps its execution context alive.
using Schedule = std::function<void(std::function<void()>)>;

namespace detail {
// Serialize resume and cancellation. Cross-task notifications run after
// the outermost lock is released, without an executor or another thread.
class ExecutionGate {
  public:
    void lock() {
        mutex_.lock();
        ++depth_;
    }

    void unlock() noexcept {
        std::vector<std::function<void()>> callbacks;
        if (--depth_ == 0)
            callbacks.swap(deferred_);
        mutex_.unlock();
        for (auto& callback : callbacks)
            callback();
    }

    // Called while this gate is held.
    void defer(std::function<void()> callback) {
        deferred_.push_back(std::move(callback));
    }

  private:
    std::recursive_mutex mutex_;
    std::size_t depth_ = 0;
    std::vector<std::function<void()>> deferred_;
};

struct CurrentExecutionGate {
    std::shared_ptr<ExecutionGate> gate;

    bool await_ready() const noexcept {
        return false;
    }

    template <class P> bool await_suspend(std::coroutine_handle<P> h) noexcept {
        gate = h.promise().execution_gate();
        return false;
    }

    std::shared_ptr<ExecutionGate> await_resume() noexcept {
        return std::move(gate);
    }
};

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
    std::shared_ptr<ExecutionGate> gate;
    std::mutex mutex;
    std::condition_variable completed_cv;
    bool completed = false;

    std::shared_ptr<ExecutionGate> execution_gate() {
        if (!gate)
            gate = std::make_shared<ExecutionGate>();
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
            std::coroutine_handle<> next;
            {
                std::lock_guard lock(p.mutex);
                p.completed = true;
                next = p.continuation;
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
            throw std::invalid_argument("asynchronous operation requires a scheduler");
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
            if (auto gate = handle_.promise().gate) {
                std::lock_guard lock(*gate);
                handle_.destroy();
            } else {
                handle_.destroy();
            }
        }
    }

    bool await_ready() const {
        return ready();
    }

    template <class P> std::coroutine_handle<> await_suspend(std::coroutine_handle<P> parent) {
        auto& promise = handle_.promise();
        std::lock_guard lock(promise.mutex);
        if (promise.completed)
            return parent;
        promise.continuation = parent;
        if (std::exchange(started_, true))
            return std::noop_coroutine();
        if constexpr (requires(P& p) { p.execution_gate(); })
            promise.gate = parent.promise().execution_gate();
        else
            (void)promise.execution_gate();
        return handle_;
    }

    T await_resume() {
        auto& p = handle_.promise();
        if (auto gate = p.gate) {
            std::lock_guard lock(*gate);
            p.rethrow();
            return std::move(*p.result);
        }
        p.rethrow();
        return std::move(*p.result);
    }

    bool ready() const {
        std::lock_guard lock(handle_.promise().mutex);
        return handle_.promise().completed;
    }

    void start() {
        if (!std::exchange(started_, true)) {
            auto gate = handle_.promise().execution_gate();
            std::lock_guard lock(*gate);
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
            if (auto gate = handle_.promise().gate) {
                std::lock_guard lock(*gate);
                handle_.destroy();
            } else {
                handle_.destroy();
            }
        }
    }

    bool await_ready() const {
        return ready();
    }

    template <class P> std::coroutine_handle<> await_suspend(std::coroutine_handle<P> parent) {
        auto& promise = handle_.promise();
        std::lock_guard lock(promise.mutex);
        if (promise.completed)
            return parent;
        promise.continuation = parent;
        if (std::exchange(started_, true))
            return std::noop_coroutine();
        if constexpr (requires(P& p) { p.execution_gate(); })
            promise.gate = parent.promise().execution_gate();
        else
            (void)promise.execution_gate();
        return handle_;
    }

    void await_resume() {
        auto& p = handle_.promise();
        if (auto gate = p.gate) {
            std::lock_guard lock(*gate);
            p.rethrow();
            return;
        }
        p.rethrow();
    }

    bool ready() const {
        std::lock_guard lock(handle_.promise().mutex);
        return handle_.promise().completed;
    }

    void start() {
        if (!std::exchange(started_, true)) {
            auto gate = handle_.promise().execution_gate();
            std::lock_guard lock(*gate);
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

// Start all operations before awaiting any of them. No threads or executors
// are created here; individual backends control where their work resumes.
template <class T> Task<std::vector<T>> when_all(std::vector<Task<T>> tasks) {
    for (auto& task : tasks)
        task.start();
    std::vector<T> results;
    results.reserve(tasks.size());
    std::exception_ptr failure;
    for (auto& task : tasks) {
        try {
            results.push_back(co_await task);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    co_return results;
}

} // namespace mpds::utils
