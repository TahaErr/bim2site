// models.js -- CMP 728 3D simulator: the ground vehicle and drone models seen in the 3rd-person view.
//
// three.js frame of a model: x forward, y up, z to the right (the page turns it by the heading about y). The origin is
// the ground vehicle's floor contact point and the drone's centre, the reference points of vehicles.js and of the
// LiDAR mounts in lidar.js (ugv_3d at x 0.1, height 0.75; ugv_2d at x 0.3, height 0.25; drone_3d 0.12 m under the
// centre), so the drawn sensors sit where the simulated ones are. Sizes keep inside the collision disc (r 0.30 m)
// and sphere (r 0.35 m); the rotors reach a little past the sphere.

import * as THREE from 'three';

const std = (color, roughness = 0.6, metalness = 0, extra = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });

function box(sx, sy, sz, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
  m.position.set(x, y, z);
  return m;
}
function cyl(r, h, mat, x = 0, y = 0, z = 0, seg = 20) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), mat);
  m.position.set(x, y, z);
  return m;
}
function shadows(g) {
  g.traverse((c) => { if (c.isMesh && !c.userData.noShadow) { c.castShadow = true; c.receiveShadow = true; } });
  return g;
}

// a spinning 3D LiDAR puck: grey housing, black window band, centred on its optical centre
function lidarPuck(r, h) {
  const g = new THREE.Group();
  const housing = std(0x2b2d31, 0.45, 0.35), glass = std(0x07080a, 0.12, 0.1), cap = std(0x9aa0a8, 0.4, 0.5);
  g.add(cyl(r, h * 0.28, housing, 0, -h * 0.36));
  g.add(cyl(r * 1.005, h * 0.44, glass, 0, 0));
  g.add(cyl(r, h * 0.28, housing, 0, h * 0.36));
  g.add(cyl(r * 0.55, 0.004, cap, 0, h * 0.5 + 0.002));
  return g;
}

export function makeRobotModel() {
  const g = new THREE.Group();
  const yellow = std(0xd8a31a, 0.5, 0.15), dark = std(0x26272b, 0.7, 0.1), rubber = std(0x151515, 0.92);
  const alu = std(0xb9bec4, 0.35, 0.6), hub = std(0x7d838a, 0.4, 0.5);
  g.add(box(0.56, 0.14, 0.40, yellow, 0, 0.17, 0));                   // chassis
  g.add(box(0.50, 0.02, 0.36, dark, 0, 0.25, 0));                     // deck plate
  g.add(box(0.04, 0.08, 0.42, rubber, 0.30, 0.14, 0));                // bumpers
  g.add(box(0.04, 0.08, 0.42, rubber, -0.30, 0.14, 0));
  const wheels = [];
  for (const [x, z] of [[0.19, 0.235], [-0.19, 0.235], [0.19, -0.235], [-0.19, -0.235]]) {
    const w = new THREE.Group();
    w.position.set(x, 0.10, z);
    const tyre = cyl(0.10, 0.07, rubber, 0, 0, 0, 28);
    tyre.rotation.x = Math.PI / 2;
    const cap = cyl(0.045, 0.074, hub, 0, 0, 0, 16);
    cap.rotation.x = Math.PI / 2;
    const spoke = box(0.16, 0.012, 0.075, hub);                       // shows the wheel turning
    w.add(tyre, cap, spoke);
    g.add(w);
    wheels.push(w);
  }
  // mast, camera head (1.43 m, pitched by the page) and the 3D LiDAR on a bracket at 0.75 m
  g.add(cyl(0.018, 1.12, alu, -0.06, 0.26 + 0.56, 0, 12));
  const head = new THREE.Group();
  head.position.set(0, 1.43, 0);
  head.add(box(0.09, 0.07, 0.15, dark, 0, 0, 0));
  const lens = cyl(0.022, 0.03, std(0x050608, 0.1, 0.2), 0.055, 0, 0, 16);
  lens.rotation.z = Math.PI / 2;
  head.add(lens);
  g.add(head);
  g.add(box(0.17, 0.016, 0.04, alu, 0.015, 0.705, 0));
  const puck = lidarPuck(0.052, 0.072);
  puck.position.set(0.1, 0.75, 0);
  g.add(puck);
  // 2D safety LiDAR at the front (0.25 m), antenna, emergency stop and a status light
  g.add(box(0.06, 0.062, 0.06, std(0xe0b21a, 0.5, 0.1), 0.30, 0.201, 0));
  g.add(cyl(0.03, 0.035, std(0x07080a, 0.15, 0.1), 0.30, 0.25, 0, 20));
  g.add(cyl(0.004, 0.26, dark, -0.22, 0.39, 0.15, 6));
  g.add(cyl(0.018, 0.02, std(0xc62a24, 0.4), -0.2, 0.27, 0.12, 16));
  const led = box(0.03, 0.012, 0.03, std(0x1baf7a, 0.4, 0, { emissive: 0x1baf7a, emissiveIntensity: 1.4 }), -0.2, 0.266, -0.12);
  led.userData.noShadow = true;
  g.add(led);
  g.userData = { wheels, head, wheelRadius: 0.10 };
  return shadows(g);
}

export function makeDroneModel() {
  const g = new THREE.Group();
  const body = new THREE.Group();                                     // tilted by the page with the acceleration
  g.add(body);
  const dark = std(0x2a2b2f, 0.55, 0.25), cover = std(0x3b3e45, 0.45, 0.3), motorM = std(0x1d1e21, 0.4, 0.6);
  body.add(box(0.24, 0.07, 0.16, dark, 0, 0, 0));
  body.add(box(0.18, 0.03, 0.12, cover, -0.01, 0.05, 0));
  const rotors = [];
  const motors = [[0.2, 0.2, 1], [-0.2, -0.2, 1], [0.2, -0.2, -1], [-0.2, 0.2, -1]];   // x, z, spin direction
  for (const [x, z, dir] of motors) {
    const len = Math.hypot(x, z);
    const arm = box(len, 0.022, 0.03, dark, x / 2, 0, z / 2);
    arm.rotation.y = -Math.atan2(z, x);
    body.add(arm);
    body.add(cyl(0.022, 0.035, motorM, x, 0.02, z, 16));
    const rotor = new THREE.Group();
    rotor.position.set(x, 0.045, z);
    rotor.add(box(0.24, 0.003, 0.022, std(0x15161a, 0.4)));
    const blur = cyl(0.12, 0.002, std(0x9aa3ad, 0.3, 0, { transparent: true, opacity: 0.14, depthWrite: false }), 0, 0, 0, 32);
    blur.userData.noShadow = true;
    rotor.add(blur);
    rotor.userData.dir = dir;
    body.add(rotor);
    rotors.push(rotor);
    const front = x > 0;
    const light = new THREE.Mesh(new THREE.SphereGeometry(0.008, 8, 6),
      std(front ? 0x22dd55 : 0xdd2222, 0.4, 0, { emissive: front ? 0x22dd55 : 0xdd2222, emissiveIntensity: 1.6 }));
    light.position.set(x, -0.006, z);
    light.userData.noShadow = true;
    body.add(light);
  }
  // landing gear
  for (const z of [0.085, -0.085]) {
    body.add(box(0.28, 0.012, 0.012, dark, 0, -0.17, z));
    for (const x of [0.07, -0.07]) {
      const leg = cyl(0.005, 0.135, dark, x, -0.1, z, 6);
      body.add(leg);
    }
  }
  // gimbal camera under the nose (pitched by the page) and the 3D LiDAR 0.12 m under the centre
  const gimbal = new THREE.Group();
  gimbal.position.set(0.12, -0.06, 0);
  gimbal.add(box(0.05, 0.045, 0.05, dark, 0, 0, 0));
  const lens = cyl(0.014, 0.02, std(0x050608, 0.1, 0.2), 0.03, 0, 0, 16);
  lens.rotation.z = Math.PI / 2;
  gimbal.add(lens);
  body.add(box(0.02, 0.03, 0.03, cover, 0.12, -0.03, 0));
  body.add(gimbal);
  const puck = lidarPuck(0.045, 0.06);
  puck.position.set(0, -0.12, 0);
  body.add(box(0.03, 0.05, 0.03, cover, 0, -0.065, 0));
  body.add(puck);
  g.userData = { rotors, gimbal, body };
  return shadows(g);
}

/** Per-frame motion of the drawn parts: wheel spin from the speed, rotor spin, the camera head and gimbal pitch. */
export function animateRobot(g, v, pitchUp, dt) {
  const u = g.userData;
  for (const w of u.wheels) w.rotation.z -= (v * dt) / u.wheelRadius;
  u.head.rotation.z = pitchUp;
}

export function animateDrone(g, gimbalUp, tiltPitch, tiltRoll, dt, spinning = true) {
  const u = g.userData;
  if (spinning) for (const r of u.rotors) r.rotation.y += r.userData.dir * 62 * dt;
  u.gimbal.rotation.z = gimbalUp - tiltPitch;                         // the gimbal holds its angle against the tilt
  u.body.rotation.set(tiltRoll, 0, tiltPitch, 'YZX');
}
