#include "cesium/omniverse/OvstageSubsystem.h"

#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/OvstagePrepareRenderResources.h"
#include "cesium/omniverse/SubsystemStatistics.h"

#include <Cesium3DTilesSelection/Tileset.h>

namespace cesium::omniverse {

OvstageSubsystem::OvstageSubsystem(Context* pContext, const std::filesystem::path& cesiumMdlPath)
    : _pContext(pContext)
    , _pLogger(std::make_shared<BasicLogger>()) {
    // TODO
    (void)cesiumMdlPath;
}

void OvstageSubsystem::clear() {
    // TODO
}

void OvstageSubsystem::applyDebugSettings(const DebugSettings& debugSettings) {
    // TODO
    (void)debugSettings;
}

void OvstageSubsystem::releaseStage() {
    // TODO
}

void OvstageSubsystem::acquireStage(int64_t usdStageId) {
    // TODO
    (void)usdStageId;
}

SubsystemStatistics OvstageSubsystem::getStatistics() const {
    // TODO
    return {};
}

void OvstageSubsystem::setTilesetTransform(int64_t tilesetId, const glm::dmat4& ecefToPrimWorldTransform) {
    // TODO
    (void)tilesetId;
    (void)ecefToPrimWorldTransform;
}

std::string OvstageSubsystem::printStage() const {
    // TODO
    return "";
}

std::shared_ptr<SubsystemPrepareRendererResources>
OvstageSubsystem::createPrepareRendererResources(CesiumTileset* pTileset) {
    return std::make_shared<OvstagePrepareRenderResources>(_pContext, this, pTileset);
}

bool OvstageSubsystem::materialHasCesiumNodes(const pxr::SdfPath& materialPath) const {
    // TODO
    (void)materialPath;
    return false;
}

bool OvstageSubsystem::isShaderConnectedToMaterial(const pxr::SdfPath& materialPath, const pxr::SdfPath& shaderPath)
    const {
    // TODO
    (void)materialPath;
    (void)shaderPath;
    return false;
}

void OvstageSubsystem::updateShaderInput(
    const pxr::SdfPath& materialPath,
    const pxr::SdfPath& shaderPath,
    const pxr::TfToken& property) const {
    // TODO
    (void)materialPath;
    (void)shaderPath;
    (void)property;
}

void OvstageSubsystem::updateRasterOverlayAlpha(
    const Cesium3DTilesSelection::Tileset& tileset,
    uint64_t rasterOverlayIndex,
    double alpha) const {
    // TODO
    (void)tileset;
    (void)rasterOverlayIndex;
    (void)alpha;
}

void OvstageSubsystem::updateDisplayColorAndOpacity(
    const Cesium3DTilesSelection::Tileset& tileset,
    const glm::dvec3& displayColor,
    double displayOpacity) const {
    // TODO
    (void)tileset;
    (void)displayColor;
    (void)displayOpacity;
}

void OvstageSubsystem::updateShaderInput(
    const Cesium3DTilesSelection::Tileset& tileset,
    const pxr::SdfPath& shaderPath,
    const pxr::TfToken& attributeName) const {
    // TODO
    (void)tileset;
    (void)shaderPath;
    (void)attributeName;
}

void OvstageSubsystem::setContentVisiblity(void* pRenderResources, bool visible) const {
    // TODO
    (void)pRenderResources;
    (void)visible;
}

uint64_t OvstageSubsystem::getMaxCacheItems() const {
    // TODO: eventually may want to store this value in a settings file, see KitSettings::getMaxCacheItems
    return 4096;
}

void OvstageSubsystem::tilesetInvalidToken(
    const pxr::SdfPath& path,
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    // TODO
    (void)path;
    (void)ionAssetId;
    (void)name;
    (void)errorMessage;
}

void OvstageSubsystem::rasterOverlayInvalidToken(
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    // TODO
    (void)ionAssetId;
    (void)name;
    (void)errorMessage;
}

void OvstageSubsystem::tilesetLoaded(const pxr::SdfPath& path) const {
    // TODO
    (void)path;
}

std::vector<AccessToken> OvstageSubsystem::getAccessTokens() const {
    // TODO
    return {};
}

void OvstageSubsystem::setAccessToken(const AccessToken& accessToken) const {
    // TODO
    (void)accessToken;
}

void OvstageSubsystem::removeAccessToken(const std::string& ionApiUrl) const {
    // TODO
    (void)ionApiUrl;
}

void OvstageSubsystem::connectionUpdated() const {
    // TODO
}

void OvstageSubsystem::profileUpdated() const {
    // TODO
}

void OvstageSubsystem::assetsUpdated() const {
    // TODO
}

void OvstageSubsystem::tokensUpdated() const {
    // TODO
}

} // namespace cesium::omniverse
