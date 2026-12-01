#include "cesium/omniverse/OvstageSettings.h"

namespace cesium::omniverse {

std::vector<AccessToken> OvstageSettings::getAccessTokens() const {
    // TODO
    return {};
}

void OvstageSettings::setAccessToken(const AccessToken& accessToken) const {
    // TODO
    (void)accessToken;
}

void OvstageSettings::removeAccessToken(const std::string& ionApiUrl) const {
    // TODO
    (void)ionApiUrl;
}

void OvstageSettings::clearTokens() const {
    // TODO
}

uint64_t OvstageSettings::getMaxCacheItems() const {
    // TODO
    return 0;
}

} // namespace cesium::omniverse
