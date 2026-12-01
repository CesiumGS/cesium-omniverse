#include "cesium/omniverse/OvstageSubsystem.h"

#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/IBroadcast.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OvstageBroadcast.h"
#include "cesium/omniverse/OvstagePrepareRenderResources.h"
#include "cesium/omniverse/OvstageSettings.h"
#include "cesium/omniverse/SubsystemStatistics.h"

#include <Cesium3DTilesSelection/Tileset.h>

namespace cesium::omniverse {

OvstageSubsystem::OvstageSubsystem(const std::filesystem::path& cesiumMdlPath)
    : _pLogger(std::make_shared<BasicLogger>())
    , _pSettings(std::make_unique<OvstageSettings>())
    , _pBroadcast(std::make_unique<OvstageBroadcast>()) {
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
OvstageSubsystem::createPrepareRendererResources(Context* pContext, OmniTileset* pTileset) {
    return std::make_shared<OvstagePrepareRenderResources>(pContext, this, pTileset);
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

std::shared_ptr<ILogger> OvstageSubsystem::getLogger() const {
    return _pLogger;
}

const ISettings& OvstageSubsystem::getSettings() const {
    return *_pSettings;
}

const IBroadcast& OvstageSubsystem::getBroadcast() const {
    return *_pBroadcast;
}

} // namespace cesium::omniverse
