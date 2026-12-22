#include "cesium/omniverse/KitSubsystem.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/FabricGeometry.h"
#include "cesium/omniverse/FabricMaterial.h"
#include "cesium/omniverse/FabricPrepareRenderResources.h"
#include "cesium/omniverse/FabricRenderResources.h"
#include "cesium/omniverse/FabricResourceManager.h"
#include "cesium/omniverse/FabricUtil.h"
#include "cesium/omniverse/KitBroadcast.h"
#include "cesium/omniverse/KitIonServerManager.h"
#include "cesium/omniverse/KitSettings.h"
#include "cesium/omniverse/SubsystemStatistics.h"

#include <Cesium3DTilesSelection/Tileset.h>
#include <omni/fabric/FabricUSD.h>

namespace cesium::omniverse {

namespace {
void forEachFabricMaterial(
    const Cesium3DTilesSelection::Tileset& tileset,
    const std::function<void(FabricMaterial& fabricMaterial)>& callback) {
    tileset.forEachLoadedTile([&callback](const Cesium3DTilesSelection::Tile& tile) {
        if (tile.getState() != Cesium3DTilesSelection::TileLoadState::Done) {
            return;
        }
        const auto& content = tile.getContent();
        const auto pRenderContent = content.getRenderContent();
        if (!pRenderContent) {
            return;
        }
        const auto pFabricRenderResources = static_cast<FabricRenderResources*>(pRenderContent->getRenderResources());
        if (!pFabricRenderResources) {
            return;
        }
        for (const auto& fabricMesh : pFabricRenderResources->fabricMeshes) {
            if (fabricMesh.pMaterial) {
                callback(*fabricMesh.pMaterial.get());
            }
        }
    });
}
} // namespace

KitSubsystem::KitSubsystem(Context* pContext, UsdManager* pUsdManager, const std::filesystem::path& cesiumMdlPath)
    : _pContext(pContext)
    , _cesiumMdlPathToken(
          omni::fabric::Token::createImmortal(cesiumMdlPath.lexically_normal().generic_string().c_str()))
    , _pFabricResourceManager(std::make_unique<FabricResourceManager>(pContext, this))
    , _pKitSettings(std::make_unique<KitSettings>())
    , _pKitBroadcast(std::make_unique<KitBroadcast>())
    , _pKitIonServerManager(std::make_unique<KitIonServerManager>(pContext, pUsdManager, _pKitBroadcast.get())) {}

void KitSubsystem::clear() {
    _pFabricResourceManager->clear();
}

void KitSubsystem::applyDebugSettings(const DebugSettings& debugSettings) {
    _pFabricResourceManager->setDisableMaterials(debugSettings.disableMaterials);
    _pFabricResourceManager->setDisableTextures(debugSettings.disableTextures);
    _pFabricResourceManager->setDisableGeometryPool(debugSettings.disableGeometryPool);
    _pFabricResourceManager->setDisableMaterialPool(debugSettings.disableMaterialPool);
    _pFabricResourceManager->setDisableTexturePool(debugSettings.disableTexturePool);
    _pFabricResourceManager->setGeometryPoolInitialCapacity(debugSettings.geometryPoolInitialCapacity);
    _pFabricResourceManager->setMaterialPoolInitialCapacity(debugSettings.materialPoolInitialCapacity);
    _pFabricResourceManager->setTexturePoolInitialCapacity(debugSettings.texturePoolInitialCapacity);
    _pFabricResourceManager->setDebugRandomColors(debugSettings.randomColors);
}

void KitSubsystem::releaseStage() {
    _pFabricStage = nullptr;
    _fabricStageId = 0;
}

void KitSubsystem::acquireStage(int64_t usdStageId) {
    const auto iFabricStage = carb::getCachedInterface<omni::fabric::IStageReaderWriter>();
    const auto fabricStageId = iFabricStage->get(omni::fabric::UsdStageId(static_cast<uint64_t>(usdStageId)));
    _pFabricStage = std::make_unique<omni::fabric::StageReaderWriter>(fabricStageId);
    _fabricStageId = _pFabricStage->getId().id;
}

SubsystemStatistics KitSubsystem::getStatistics() const {
    if (!_pFabricStage) {
        return {};
    }

    return FabricUtil::getStatistics(getFabricStage());
}

void KitSubsystem::setTilesetTransform(int64_t tilesetId, const glm::dmat4& ecefToPrimWorldTransform) {
    FabricUtil::setTilesetTransform(getFabricStage(), tilesetId, ecefToPrimWorldTransform);
}

std::string KitSubsystem::printStage() const {
    return FabricUtil::printFabricStage(getFabricStage());
}

std::shared_ptr<SubsystemPrepareRendererResources>
KitSubsystem::createPrepareRendererResources(CesiumTileset* pTileset) {
    return std::make_shared<FabricPrepareRenderResources>(_pContext, this, pTileset);
}

bool KitSubsystem::materialHasCesiumNodes(const std::string& materialPath) const {
    const auto materialPathFabric = FabricUtil::toFabricPath(pxr::SdfPath(materialPath));
    return FabricUtil::materialHasCesiumNodes(getFabricStage(), materialPathFabric);
}

bool KitSubsystem::isShaderConnectedToMaterial(const std::string& materialPath, const std::string& shaderPath) const {
    const auto materialPathFabric = FabricUtil::toFabricPath(pxr::SdfPath(materialPath));
    const auto shaderPathFabric = FabricUtil::toFabricPath(pxr::SdfPath(shaderPath));
    return FabricUtil::isShaderConnectedToMaterial(getFabricStage(), materialPathFabric, shaderPathFabric);
}

void KitSubsystem::updateShaderInput(
    const std::string& materialPath,
    const std::string& shaderPath,
    const std::string& property) const {
    getFabricResourceManager().updateShaderInput(
        pxr::SdfPath(materialPath), pxr::SdfPath(shaderPath), pxr::TfToken(property));
}

void KitSubsystem::updateRasterOverlayAlpha(
    const Cesium3DTilesSelection::Tileset& tileset,
    uint64_t rasterOverlayIndex,
    double alpha) const {
    forEachFabricMaterial(tileset, [rasterOverlayIndex, alpha](FabricMaterial& fabricMaterial) {
        fabricMaterial.setRasterOverlayAlpha(rasterOverlayIndex, alpha);
    });
}

void KitSubsystem::updateDisplayColorAndOpacity(
    const Cesium3DTilesSelection::Tileset& tileset,
    const glm::dvec3& displayColor,
    double displayOpacity) const {
    forEachFabricMaterial(tileset, [&displayColor, &displayOpacity](FabricMaterial& fabricMaterial) {
        fabricMaterial.setDisplayColorAndOpacity(displayColor, displayOpacity);
    });
}

void KitSubsystem::updateShaderInput(
    const Cesium3DTilesSelection::Tileset& tileset,
    const std::string& shaderPath,
    const std::string& attributeName) const {
    forEachFabricMaterial(tileset, [&shaderPath, &attributeName](FabricMaterial& fabricMaterial) {
        fabricMaterial.updateShaderInput(
            FabricUtil::toFabricPath(pxr::SdfPath(shaderPath)), FabricUtil::toFabricToken(pxr::TfToken(attributeName)));
    });
}

void KitSubsystem::setContentVisiblity(void* pRenderResources, bool visible) const {
    assert(pRenderResources);
    const auto& fabricRenderResources = *static_cast<const FabricRenderResources*>(pRenderResources);

    for (const auto& fabricMesh : fabricRenderResources.fabricMeshes) {
        fabricMesh.pGeometry->setVisibility(visible);
    }
}

uint64_t KitSubsystem::getMaxCacheItems() const {
    return _pKitSettings->getMaxCacheItems();
}

bool KitSubsystem::supportsBlockCompressedTextures() const {
    return true;
}

void KitSubsystem::tilesetInvalidToken(
    const std::string& path,
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    _pKitBroadcast->showTroubleshooter(pxr::SdfPath(path), ionAssetId, name, 0, "", errorMessage);
}

void KitSubsystem::rasterOverlayInvalidToken(
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    _pKitBroadcast->showTroubleshooter({}, 0, "", ionAssetId, name, errorMessage);
}

void KitSubsystem::tilesetLoaded(const std::string& path) const {
    _pKitBroadcast->tilesetLoaded(pxr::SdfPath(path));
}

std::vector<AccessToken> KitSubsystem::getAccessTokens() const {
    return _pKitSettings->getAccessTokens();
}

void KitSubsystem::setAccessToken(const AccessToken& accessToken) const {
    _pKitSettings->setAccessToken(accessToken);
}

void KitSubsystem::removeAccessToken(const std::string& ionApiUrl) const {
    _pKitSettings->removeAccessToken(ionApiUrl);
}

void KitSubsystem::connectionUpdated() const {
    _pKitBroadcast->connectionUpdated();
}

void KitSubsystem::profileUpdated() const {
    _pKitBroadcast->profileUpdated();
}

void KitSubsystem::assetsUpdated() const {
    _pKitBroadcast->assetsUpdated();
}

void KitSubsystem::tokensUpdated() const {
    _pKitBroadcast->tokensUpdated();
}

const omni::fabric::Token& KitSubsystem::getCesiumMdlPathToken() const {
    return _cesiumMdlPathToken;
}

const FabricResourceManager& KitSubsystem::getFabricResourceManager() const {
    return *_pFabricResourceManager;
}

FabricResourceManager& KitSubsystem::getFabricResourceManager() {
    return *_pFabricResourceManager;
}

omni::fabric::StageReaderWriter& KitSubsystem::getFabricStage() const {
    return *_pFabricStage;
}

uint64_t KitSubsystem::getFabricStageId() const {
    return _fabricStageId;
}

const KitIonServerManager& KitSubsystem::getKitIonServerManager() const {
    return *_pKitIonServerManager;
}

KitIonServerManager& KitSubsystem::getKitIonServerManager() {
    return *_pKitIonServerManager;
}

} // namespace cesium::omniverse
