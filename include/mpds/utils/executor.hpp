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
    struct State;

    static void post(const std::shared_ptr<State>& state, std::function<void()> callback);
    static void run(std::shared_ptr<State> state);

    std::shared_ptr<State> state_;
    std::thread worker_;
};

} // namespace mpds::utils
