// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/utils/task.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <utility>

// Deterministic, caller-owned serial dispatcher for native tests.
class TestExecutor {
  public:
    TestExecutor() : thread_([this] { run(); }) {}

    TestExecutor(const TestExecutor&) = delete;

    ~TestExecutor() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }

    void post(std::function<void()> fn) {
        {
            std::lock_guard lock(mutex_);
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    mpds::utils::Schedule schedule() {
        return [this](std::function<void()> fn) { post(std::move(fn)); };
    }

    void sync() {
        std::promise<void> done;
        auto completed = done.get_future();
        post([&] { done.set_value(); });
        completed.wait();
    }

    std::thread::id thread_id() const {
        return thread_.get_id();
    }

  private:
    void run() {
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty() && stopping_)
                    return;
                fn = std::move(queue_.front());
                queue_.pop_front();
            }
            fn();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    bool stopping_ = false;
    std::thread thread_;
};

inline TestExecutor& test_executor() {
    static TestExecutor executor;
    return executor;
}

inline mpds::utils::Schedule test_schedule() {
    return test_executor().schedule();
}
