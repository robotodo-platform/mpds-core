#pragma once

#include "mpds/utils/task.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace mpds::utils {

// Native serial dispatcher for Dataset's asynchronous operations.
// Keep the executor alive until all Dataset tasks have completed.
class SerialExecutor {
  public:
    SerialExecutor();
    ~SerialExecutor();

    SerialExecutor(const SerialExecutor&) = delete;
    SerialExecutor& operator=(const SerialExecutor&) = delete;

    Schedule schedule();

  private:
    void post(std::function<void()> callback);
    void run();

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> callbacks_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace mpds::utils
