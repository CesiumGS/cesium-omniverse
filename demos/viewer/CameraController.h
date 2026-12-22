#pragma once

#include "Application.h"

struct GLFWwindow;

namespace cesium::omniverse::demo {

class CameraController {
  public:
    CameraController(GLFWwindow* window, const Camera& camera);
    ~CameraController();
    CameraController(const CameraController&) = delete;
    CameraController& operator=(const CameraController&) = delete;

    void update(Application& app, double deltaSeconds);
    [[nodiscard]] double getSpeedMetersPerSecond() const;

  private:
    GLFWwindow* _window;
    Camera _initial;
    glm::dvec3 _position;
    glm::dvec2 _cursor{};
    double _yaw = 0.0;
    double _pitch = 0.0;
    double _speed = 50.0;
    bool _looking = false;
    bool _reset = false;
};

} // namespace cesium::omniverse::demo
