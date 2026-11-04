#include "mpds/utils/executor.hpp"

#include <stdexcept>
#include <utility>

namespace mpds::utils {
struct SerialExecutor::State {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::function<void()>> callbacks;
    bool stopping = false;
};

SerialExecutor::SerialExecutor()
    : state_(std::make_shared<State>()), worker_([state = state_] { run(state); }) {}

SerialExecutor::~SerialExecutor() {
    {
        std::lock_guard lock(state_->mutex);
        state_->stopping = true;
    }

    state_->ready.notify_one();
    if (worker_.get_id() == std::this_thread::get_id())
        worker_.detach();
    else
        worker_.join();
}

Schedule SerialExecutor::schedule() {
    return [state = state_](std::function<void()> callback) { post(state, std::move(callback)); };
}

void SerialExecutor::post(const std::shared_ptr<State>& state, std::function<void()> callback) {
    {
        std::lock_guard lock(state->mutex);
        if (state->stopping)
            throw std::logic_error("serial executor is stopped");

        state->callbacks.push_back(std::move(callback));
    }

    state->ready.notify_one();
}

void SerialExecutor::run(std::shared_ptr<State> state) {
    while (true) {
        std::function<void()> callback;

        {
            std::unique_lock lock(state->mutex);
            state->ready.wait(lock, [&] { return state->stopping || !state->callbacks.empty(); });

            if (state->callbacks.empty() && state->stopping)
                return;

            callback = std::move(state->callbacks.front());
            state->callbacks.pop_front();
        }

        callback();
    }
}

} // namespace mpds::utils
