#include "cesium/omniverse/UsdTaskProcessor.h"

namespace cesium::omniverse {
void UsdTaskProcessor::startTask(std::function<void()> f) {
    _dispatcher.Run(f);
}
} // namespace cesium::omniverse
