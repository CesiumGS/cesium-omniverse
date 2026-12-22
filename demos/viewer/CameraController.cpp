#include "CameraController.h"

#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace cesium::omniverse::demo {

CameraController::CameraController(GLFWwindow* window, const Camera& camera)
    : _window(window)
    , _initial(camera)
    , _position(camera.cameraToWorld[3]) {
    glfwSetWindowUserPointer(window, this);
    glfwSetScrollCallback(window, [](GLFWwindow* win, double, double steps) {
        auto& self = *static_cast<CameraController*>(glfwGetWindowUserPointer(win));
        self._speed = std::clamp(self._speed * std::pow(1.5, steps), 0.01, 1000000.0);
    });
    glfwSetKeyCallback(window, [](GLFWwindow* win, int key, int, int action, int) {
        if (action == GLFW_PRESS && key == GLFW_KEY_HOME) {
            static_cast<CameraController*>(glfwGetWindowUserPointer(win))->_reset = true;
        } else if (action == GLFW_PRESS && key == GLFW_KEY_ESCAPE) {
            glfwSetWindowShouldClose(win, GLFW_TRUE);
        }
    });
}

CameraController::~CameraController() {
    glfwSetKeyCallback(_window, nullptr);
    glfwSetScrollCallback(_window, nullptr);
    glfwSetWindowUserPointer(_window, nullptr);
    if (_looking) {
        glfwSetInputMode(_window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }
}

double CameraController::getSpeedMetersPerSecond() const {
    const bool boosted = glfwGetKey(_window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                         glfwGetKey(_window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    return boosted ? _speed * 10.0 : _speed;
}

void CameraController::update(Application& app, double deltaSeconds) {
    const bool looking = glfwGetMouseButton(_window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (looking != _looking) {
        _looking = looking;
        glfwSetInputMode(_window, GLFW_CURSOR, looking ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        glfwGetCursorPos(_window, &_cursor.x, &_cursor.y);
    }
    glm::dvec2 cursor;
    glfwGetCursorPos(_window, &cursor.x, &cursor.y);
    const auto drag = cursor - _cursor;
    _cursor = cursor;
    if (_reset) {
        _reset = false;
        _position = glm::dvec3(_initial.cameraToWorld[3]);
        _yaw = 0.0;
        _pitch = 0.0;
        app.setCameraTransform(_initial.cameraToWorld);
        return;
    }

    const auto pressed = [&](int key) { return glfwGetKey(_window, key) == GLFW_PRESS; };
    const int forward = pressed(GLFW_KEY_W) - pressed(GLFW_KEY_S);
    const int right = pressed(GLFW_KEY_D) - pressed(GLFW_KEY_A);
    const int up = pressed(GLFW_KEY_E) - pressed(GLFW_KEY_Q);
    const bool rotating = _looking && drag != glm::dvec2(0.0);
    if (!rotating && !forward && !right && !up) {
        return;
    }

    const auto& axis = _initial.upAxis;
    const glm::dmat3 initialRotation(_initial.cameraToWorld);
    if (rotating) {
        constexpr double sensitivity = 0.003;
        _yaw -= drag.x * sensitivity;
        const double elevation = std::asin(std::clamp(glm::dot(-initialRotation[2], axis), -1.0, 1.0));
        const double limit = glm::radians(89.9);
        _pitch = std::clamp(_pitch - drag.y * sensitivity, -limit - elevation, limit - elevation);
    }
    // Yaw about the stage up axis and pitch about the camera's local right axis.
    auto transform = glm::rotate(glm::dmat4(1.0), _yaw, axis) * glm::dmat4(initialRotation);
    transform = glm::rotate(transform, _pitch, glm::dvec3(1, 0, 0));
    const auto direction =
        double(right) * glm::dvec3(transform[0]) - double(forward) * glm::dvec3(transform[2]) + double(up) * axis;
    if (glm::length(direction) > 1e-10) {
        const double distance = getSpeedMetersPerSecond() * std::min(deltaSeconds, 0.1) / _initial.metersPerUnit;
        _position += glm::normalize(direction) * distance;
    }
    transform[3] = glm::dvec4(_position, 1.0);
    app.setCameraTransform(transform);
}

} // namespace cesium::omniverse::demo
