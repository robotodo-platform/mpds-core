// SPDX-License-Identifier: Apache-2.0
#include "../../src/utils/async_event.hpp"
#include "../support/test_executor.hpp"

#include <atomic>
#include <cassert>
#include <future>
#include <memory>
#include <thread>
#include <vector>

using mpds::utils::AsyncEvent;
using mpds::utils::Schedule;
using mpds::utils::Task;

Task<int> immediate_value(int value) {
    co_return value;
}

Task<int> wait_for_value(std::shared_ptr<AsyncEvent> event, std::atomic<int>& started,
                         int value) {
    const auto observed = event->version();
    ++started;
    co_await event->wait(observed);
    co_return value;
}

Task<int> failed_value() {
    throw std::runtime_error("test failure");
    co_return 0;
}

Task<void> observe_event(std::shared_ptr<AsyncEvent> event, Schedule executor,
                         std::atomic<int>& completed, std::thread::id* resumed_on = nullptr) {
    const auto before = event->version();
    co_await event->wait(before, executor);
    if (resumed_on)
        *resumed_on = std::this_thread::get_id();
    ++completed;
}

Task<void> nested_observer(std::shared_ptr<AsyncEvent> event, Schedule executor,
                           std::atomic<int>& completed) {
    co_await observe_event(std::move(event), std::move(executor), completed);
}

Task<void> scheduled_start(Schedule executor, std::atomic<int>& entered) {
    co_await mpds::utils::schedule_on(executor);
    ++entered;
}

void test_main(int, char**) {
    auto executor = test_schedule();
    {
        std::vector<Task<int>> tasks;
        tasks.emplace_back(immediate_value(3));
        tasks.emplace_back(immediate_value(5));
        assert((mpds::utils::when_all(std::move(tasks)).get() == std::vector<int>{3, 5}));
    }
    {
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> started{0};
        std::vector<Task<int>> tasks;
        tasks.emplace_back(wait_for_value(event, started, 7));
        tasks.emplace_back(wait_for_value(event, started, 11));
        auto joined = mpds::utils::when_all(std::move(tasks));
        joined.start();
        assert(started == 2);
        event->signal();
        assert((joined.get() == std::vector<int>{7, 11}));
    }
    {
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> started{0};
        std::vector<Task<int>> tasks;
        tasks.emplace_back(failed_value());
        tasks.emplace_back(wait_for_value(event, started, 13));
        auto joined = mpds::utils::when_all(std::move(tasks));
        joined.start();
        assert(started == 1);
        event->signal();
        try {
            (void)joined.get();
            assert(false && "when_all must propagate failures");
        } catch (const std::runtime_error&) {
        }
    }
    {
        // Dataset coordination has no dispatcher: signalling resumes waiters
        // after releasing the event mutex, on the signalling thread.
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        std::thread::id resumed;
        auto first = observe_event(event, {}, completed, &resumed);
        auto second = observe_event(event, {}, completed);
        first.start();
        second.start();
        event->signal();
        first.get();
        second.get();
        assert(completed == 2);
        assert(resumed == std::this_thread::get_id());
    }
    {
        // Destroying an inline waiter must unregister it before signalling.
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        auto cancelled = std::make_unique<Task<void>>(observe_event(event, {}, completed));
        cancelled->start();
        cancelled.reset();
        event->signal();
        assert(completed == 0);
    }
    {
        // Inline notification may race cancellation from a different thread.
        // The coroutine gate must prevent a resume-after-destruction.
        std::atomic<int> completed{0};
        for (int i = 0; i < 200; ++i) {
            auto event = std::make_shared<AsyncEvent>();
            auto task = std::make_unique<Task<void>>(observe_event(event, {}, completed));
            task->start();
            std::thread signaler([&] { event->signal(); });
            task.reset();
            signaler.join();
        }
        assert(completed >= 0 && completed <= 200);
    }
    {
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        std::thread::id resumed;
        auto task = observe_event(event, executor, completed, &resumed);
        task.start();
        event->signal();
        task.get();
        assert(completed == 1);
        assert(resumed == test_executor().thread_id());
        assert(resumed != std::this_thread::get_id());
    }
    {
        // A shared availability/drain event must wake every concurrent waiter.
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        std::vector<Task<void>> tasks;
        for (int i = 0; i < 8; ++i)
            tasks.emplace_back(observe_event(event, executor, completed));
        for (auto& task : tasks)
            task.start();
        event->signal();
        for (auto& task : tasks)
            task.get();
        assert(completed == 8);
    }
    {
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        auto cancelled = std::make_unique<Task<void>>(observe_event(event, executor, completed));
        auto first = observe_event(event, executor, completed);
        auto second = observe_event(event, executor, completed);
        cancelled->start();
        first.start();
        second.start();
        cancelled.reset();
        event->signal();
        first.get();
        second.get();
        assert(completed == 2);
    }
    {
        // Hold the serial executor while the callback is queued, then cancel.
        // The pending job must not access the destroyed coroutine frame.
        std::promise<void> executor_blocked, release_executor;
        auto blocked = executor_blocked.get_future();
        auto release = release_executor.get_future();
        test_executor().post([&] {
            executor_blocked.set_value();
            release.wait();
        });
        blocked.wait();
        auto event = std::make_shared<AsyncEvent>();
        std::atomic<int> completed{0};
        {
            auto task = std::make_unique<Task<void>>(nested_observer(event, executor, completed));
            task->start();
            std::thread signaler([&] { event->signal(); });
            signaler.join();
            task.reset();
        }
        release_executor.set_value();
        test_executor().sync();
        assert(completed == 0);
    }
    {
        // A task may be cancelled while its initial dispatch is still queued.
        std::promise<void> blocked_promise, unblock_promise;
        auto blocked = blocked_promise.get_future();
        auto unblock = unblock_promise.get_future();
        test_executor().post([&] {
            blocked_promise.set_value();
            unblock.wait();
        });
        blocked.wait();
        std::atomic<int> entered{0};
        {
            auto task = scheduled_start(executor, entered);
            task.start();
        }
        unblock_promise.set_value();
        test_executor().sync();
        assert(entered == 0);
    }
    {
        // Cancellation and callback delivery from different threads may race.    {
        // Cancellation and callback delivery from different threads may race.
        // Execution and destruction must serialize through the execution gate.
        std::atomic<int> completed{0};
        for (int i = 0; i < 200; ++i) {
            auto event = std::make_shared<AsyncEvent>();
            auto task = std::make_unique<Task<void>>(nested_observer(event, executor, completed));
            task->start();
            std::thread signaler([&] { event->signal(); });
            task.reset();
            signaler.join();
        }
        test_executor().sync();
        assert(completed >= 0 && completed <= 200);
    }
}
