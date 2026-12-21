#pragma once

#include <CesiumAsync/ITaskProcessor.h>

#include <condition_variable>
#include <deque>
#include <mutex>

class BasicTaskProcessor final : public CesiumAsync::ITaskProcessor {
  public:
    BasicTaskProcessor(uint64_t n);
    ~BasicTaskProcessor() override;
    BasicTaskProcessor(const BasicTaskProcessor&) = delete;
    BasicTaskProcessor& operator=(const BasicTaskProcessor&) = delete;
    BasicTaskProcessor(BasicTaskProcessor&&) noexcept = delete;
    BasicTaskProcessor& operator=(BasicTaskProcessor&&) noexcept = delete;

    void startTask(std::function<void()> task) override;

  private:
    std::mutex _mutex;
    std::condition_variable _cv;
    std::deque<std::function<void()>> _tasks;
    std::vector<std::thread> _threads;
    bool _stopping{false};
};
