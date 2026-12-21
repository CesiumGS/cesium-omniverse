#pragma once

#include "cesium/omniverse/AccessToken.h"

#include <cstdint>
#include <vector>

namespace cesium::omniverse {

class KitSettings {
  public:
    [[nodiscard]] std::vector<AccessToken> getAccessTokens() const;
    void setAccessToken(const AccessToken& accessToken) const;
    void removeAccessToken(const std::string& ionApiUrl) const;
    void clearTokens() const;
    [[nodiscard]] uint64_t getMaxCacheItems() const;
};

} // namespace cesium::omniverse
