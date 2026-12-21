#include "cesium/omniverse/BasicTaskProcessor.h"

BasicTaskProcessor::BasicTaskProcessor(uint64_t n) {
    for (uint64_t i = 0; i < n; ++i)
        _threads.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(_mutex);
                    _cv.wait(lock, [&] { return _stopping || !_tasks.empty(); });
                    if (_tasks.empty()) {
                        return;
                    }
                    task = std::move(_tasks.front());
                    _tasks.pop_front();
                }
                task();
            }
        });
}

BasicTaskProcessor::~BasicTaskProcessor() {
    {
        std::lock_guard lock(_mutex);
        _stopping = true;
    }
    _cv.notify_all();
    for (auto& t : _threads) {
        t.join();
    }
}
void BasicTaskProcessor::startTask(std::function<void()> task) {
    {
        std::lock_guard lock(_mutex);
        _tasks.push_back(std::move(task));
    }
    _cv.notify_one();
}
