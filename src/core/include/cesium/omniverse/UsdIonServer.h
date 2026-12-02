#pragma once

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif
namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class CesiumIonSession;
class UsdManager;

class UsdIonServer {
  public:
    UsdIonServer(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdIonServer() = default;
    UsdIonServer(const UsdIonServer&) = delete;
    UsdIonServer& operator=(const UsdIonServer&) = delete;
    UsdIonServer(UsdIonServer&&) noexcept = default;
    UsdIonServer& operator=(UsdIonServer&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] std::string getIonServerUrl() const;
    [[nodiscard]] std::string getIonServerApiUrl() const;
    [[nodiscard]] int64_t getIonServerApplicationId() const;
    [[nodiscard]] CesiumIonClient::Token getToken() const;

    void setToken(const CesiumIonClient::Token& token);

  private:
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
};
} // namespace cesium::omniverse
