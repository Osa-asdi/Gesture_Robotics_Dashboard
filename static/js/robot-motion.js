/* Pure planar robot-motion math shared by the preview and its tests. */
(function attachRobotMotion(root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.GestureRobotMotion = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function createRobotMotion() {
  'use strict';

  function normalizeAngle(angle) {
    return Math.atan2(Math.sin(angle), Math.cos(angle));
  }

  // Robot front is local -Z. This is the result of the WebGL rotateY matrix
  // used to orient the chassis, so the movement vector must use this exact sign.
  function forwardVector(yaw) {
    return {
      x: -Math.sin(yaw),
      z: -Math.cos(yaw),
    };
  }

  function move(position, yaw, direction, distance) {
    const heading = forwardVector(yaw);
    return [
      position[0] + heading.x * direction * distance,
      position[1],
      position[2] + heading.z * direction * distance,
    ];
  }

  return Object.freeze({ normalizeAngle, forwardVector, move });
});
