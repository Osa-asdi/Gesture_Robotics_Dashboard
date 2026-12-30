'use strict';
const assert = require('node:assert/strict');
const motion = require('../static/js/robot-motion.js');

function near(actual, expected, epsilon = 1e-9) {
  assert.ok(Math.abs(actual - expected) <= epsilon, `${actual} is not close to ${expected}`);
}

// Nose points down local -Z at zero yaw.
let heading = motion.forwardVector(0);
near(heading.x, 0);
near(heading.z, -1);

// Positive yaw is LEFT: nose rotates toward world -X.
heading = motion.forwardVector(Math.PI / 2);
near(heading.x, -1);
near(heading.z, 0);

// Negative yaw is RIGHT: nose rotates toward world +X.
heading = motion.forwardVector(-Math.PI / 2);
near(heading.x, 1);
near(heading.z, 0);

// Translation after either turn must be parallel to the visible nose heading.
for (const yaw of [-2.4, -Math.PI / 2, -0.2, 0, 0.8, Math.PI / 2, 2.7]) {
  const start = [2, 0, -3];
  const end = motion.move(start, yaw, 1, 0.75);
  const direction = motion.forwardVector(yaw);
  const dx = end[0] - start[0];
  const dz = end[2] - start[2];
  near(dx, direction.x * 0.75);
  near(dz, direction.z * 0.75);
  near(dx * direction.x + dz * direction.z, 0.75);
}

const movedBackward = motion.move([0, 0, 0], 0, -1, 1);
near(movedBackward[2], 1);
near(movedBackward[0], 0);

const wrapped = motion.normalizeAngle(11 * Math.PI);
near(Math.abs(wrapped), Math.PI);

console.log('Robot motion tests passed.');
