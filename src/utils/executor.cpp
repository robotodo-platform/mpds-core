#include "mpds/utils/executor.hpp"

#include <stdexcept>
#include <utility>

namespace mpds::utils {

SerialExecutor::SerialExecutor() : worker_([this] { run(); }) {}

SerialExecutor::~SerialExecutor() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }

    ready_.notify_one();
    worker_.join();
}

Schedule SerialExecutor::schedule() {
    return [this](std::function<void()> callback) { post(std::move(callback)); };
}

void SerialExecutor::post(std::function<void()> callback) {
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            throw std::logic_error("serial executor is stopped");

        callbacks_.push_back(std::move(callback));
    }

    ready_.notify_one();
}

void SerialExecutor::run() {
    while (true) {
        std::function<void()> callback;

        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, [this] { return stopping_ || !callbacks_.empty(); });

            if (callbacks_.empty() && stopping_)
                return;

            callback = std::move(callbacks_.front());
            callbacks_.pop_front();
        }

        callback();
    }
}

} // namespace mpds::utils
