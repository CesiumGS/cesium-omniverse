#include "UsdUtilTests.h"

#include "testUtils.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/data.h>
#include <CesiumUsdSchemas/georeference.h>
#include <CesiumUsdSchemas/globeAnchorAPI.h>
#include <CesiumUsdSchemas/ionRasterOverlay.h>
#include <CesiumUsdSchemas/ionServer.h>
#include <CesiumUsdSchemas/tileset.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdGeom/xformable.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <doctest/doctest.h>
#include <glm/ext/matrix_double4x4.hpp>

// define prim paths globally to cut down on repeated definitions
// name the paths after the function to be tested so they can easily be paired up later
pxr::SdfPath defineCesiumDataPath;
pxr::SdfPath defineCesiumGeoreferencePath;
pxr::SdfPath defineCesiumTilesetPath;
pxr::SdfPath defineCesiumIonRasterOverlayPath;
pxr::SdfPath defineGlobeAnchorPath;

using namespace cesium::omniverse;
using namespace cesium::omniverse::UsdUtil;

const UsdManager* pUsdManager;

void setUpUsdUtilTests(cesium::omniverse::Context* context, const pxr::SdfPath& rootPath) {
    // might as well name the prims after the function as well, to ensure uniqueness and clarity
    defineCesiumDataPath = rootPath.AppendChild(pxr::TfToken("defineCesiumData"));
    defineCesiumGeoreferencePath = rootPath.AppendChild(pxr::TfToken("defineCesiumGeoreference"));
    defineCesiumIonRasterOverlayPath = rootPath.AppendChild(pxr::TfToken("defineCesiumIonRasterOverlay"));
    defineCesiumTilesetPath = rootPath.AppendChild(pxr::TfToken("defineCesiumTileset"));
    defineGlobeAnchorPath = rootPath.AppendChild(pxr::TfToken("defineGlobeAnchor"));

    pUsdManager = context->getUsdManager();

    defineCesiumData(pUsdManager->getUsdStage(), defineCesiumDataPath);
    defineCesiumGeoreference(pUsdManager->getUsdStage(), defineCesiumGeoreferencePath);
    defineCesiumTileset(pUsdManager->getUsdStage(), defineCesiumTilesetPath);
    defineCesiumIonRasterOverlay(pUsdManager->getUsdStage(), defineCesiumIonRasterOverlayPath);
}

void cleanUpUsdUtilTests(const pxr::UsdStageRefPtr& stage) {

    // might as well name the prims after the function as well, to ensure uniqueness and clarity
    stage->RemovePrim(defineCesiumDataPath);
    stage->RemovePrim(defineCesiumGeoreferencePath);
    stage->RemovePrim(defineCesiumIonRasterOverlayPath);
    stage->RemovePrim(defineCesiumTilesetPath);
    stage->RemovePrim(defineGlobeAnchorPath);
}

TEST_SUITE("UsdUtil tests") {

    TEST_CASE("Check expected initial state") {
        auto cesiumObjPath = pxr::SdfPath("/Cesium");
        CHECK(primExists(pUsdManager->getUsdStage(), cesiumObjPath));
        // TODO can we check something invisible here too?
        CHECK(isPrimVisible(pUsdManager->getUsdStage(), cesiumObjPath));
    }

    TEST_CASE("Check glm/usd conversion functions") {
        glm::dmat4 matrix(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);

        // Round-trip conversion of usd/glm matrix
        CHECK(matrix == usdToGlmMatrix(glmToUsdMatrix(matrix)));
    }

    TEST_CASE("Tests that require prim creation") {
        auto primPath =
            makeUniquePath(pUsdManager->getUsdStage(), getRootPath(pUsdManager->getUsdStage()), "CesiumTestPrim");
        auto prim = pUsdManager->getUsdStage()->DefinePrim(primPath);

        // Intentionally try the same prim name
        auto cubePath =
            makeUniquePath(pUsdManager->getUsdStage(), getRootPath(pUsdManager->getUsdStage()), "CesiumTestPrim");
        // Tests makeUniquePath actually returns unique paths
        CHECK(primPath.GetPrimPath() != cubePath.GetPrimPath());

        auto cube = pxr::UsdGeomCube::Define(pUsdManager->getUsdStage(), cubePath);

        auto xformApiCube = pxr::UsdGeomXformCommonAPI(cube);
        xformApiCube.SetRotate({30, 60, 90});
        xformApiCube.SetScale({5, 12, 13});
        xformApiCube.SetTranslate({3, 4, 5});

        auto xformableCube = pxr::UsdGeomXformable(cube);

        pxr::GfMatrix4d cubeXform;
        bool xformStackResetNeeded [[maybe_unused]];

        xformableCube.GetLocalTransformation(&cubeXform, &xformStackResetNeeded);

        CHECK(usdToGlmMatrix(cubeXform) == computePrimLocalToWorldTransform(pUsdManager->getUsdStage(), cubePath));

        pUsdManager->getUsdStage()->RemovePrim(primPath);
        pUsdManager->getUsdStage()->RemovePrim(cubePath);
    }

    TEST_CASE("Test UTF-8 path names") {
        for (int i = 0; i < NUM_TEST_REPETITIONS; ++i) {
            std::string randomUTF8String = "safe_name_test";

            randomUTF8String.reserve(64);

            for (long unsigned int ii = 0; ii < randomUTF8String.capacity() - randomUTF8String.size(); ++ii) {
                char randChar = (char)(rand() % 0xE007F);
                randomUTF8String.append(&randChar);
            }

            auto safeUniquePath =
                makeUniquePath(pUsdManager->getUsdStage(), getRootPath(pUsdManager->getUsdStage()), randomUTF8String);

            pUsdManager->getUsdStage()->DefinePrim(safeUniquePath);
            CHECK(primExists(pUsdManager->getUsdStage(), safeUniquePath));
            pUsdManager->getUsdStage()->RemovePrim(safeUniquePath);
            CHECK_FALSE(primExists(pUsdManager->getUsdStage(), safeUniquePath));
        }
    }

    TEST_CASE("Cesium helper functions") {

        auto rootPath = getRootPath(pUsdManager->getUsdStage());

        CHECK(isCesiumData(pUsdManager->getUsdStage(), defineCesiumDataPath));
        CHECK(isCesiumGeoreference(pUsdManager->getUsdStage(), defineCesiumGeoreferencePath));
        CHECK(isCesiumTileset(pUsdManager->getUsdStage(), defineCesiumTilesetPath));
        CHECK(isCesiumIonRasterOverlay(pUsdManager->getUsdStage(), defineCesiumIonRasterOverlayPath));
    }

    TEST_CASE("Smoke tests") {
        // functions for which we do not yet have better tests,
        // but we can at least verify they don't throw
        CHECK_NOTHROW(getUsdUpAxis(pUsdManager->getUsdStage()));
        CHECK(getUsdMetersPerUnit(pUsdManager->getUsdStage()) > 0);
    }
}
