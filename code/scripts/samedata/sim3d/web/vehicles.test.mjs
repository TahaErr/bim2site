// Tests of vehicles.js. Run from the project root: node --test "scripts/cmp728/sim3d/web/*.test.mjs" (the quoted
// glob; Node 24 does not expand a folder argument). Small synthetic scenes only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32, resolveStates, resolveStoreys, verticalParts } from './stages.js';
import { GROUND, DRONE, DT_MAX, CollisionWorld, GroundVehicle, Drone, unicycleStep, wrapAngle } from './vehicles.js';

const EPS = 1e-9;
const rect = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];

// Two storeys on a 20 x 10 m slab. Storey 0 (floor 0.0): a hole [12, 14] x [4, 6], a 0.5 m square column at (5, 3),
// a wall along x at y = 9 (x 6..14, 0.2 m thick). Storey 1 (floor 3.6): its floor slab (z 3.35..3.6) has a hole
// [5, 7] x [6, 8]; a beam under it at y = 1 (z 2.85..3.35); a column at (15, 3). The slab above storey 1 is id 6.
function makeScene() {
  const storeys = [
    { index: 0, name: 'Kat 1', elevation: 0, next_elevation: 3.6, floor_top: 0.0, soffit: 2.85 },
    { index: 1, name: 'Kat 2', elevation: 3.6, next_elevation: 7.2, floor_top: 3.6, soffit: 6.95 },
  ];
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: -0.25, z1: 0.0, obb: null, footprint: rect(0, 0, 20, 10), holes: [rect(12, 4, 14, 6)] },
    { id: 1, role: 'slab', storey: 1, z0: 3.35, z1: 3.6, obb: null, footprint: rect(0, 0, 20, 10), holes: [rect(5, 6, 7, 8)] },
    { id: 2, role: 'column', storey: 0, z0: 0.0, z1: 3.35, obb: { cx: 5, cy: 3, ux: 1, uy: 0, a: 0.25, b: 0.25 } },
    { id: 3, role: 'wall', storey: 0, z0: 0.0, z1: 3.35, obb: { cx: 10, cy: 9, ux: 1, uy: 0, a: 4, b: 0.1 } },
    { id: 4, role: 'column', storey: 1, z0: 3.6, z1: 6.95, obb: { cx: 15, cy: 3, ux: 1, uy: 0, a: 0.25, b: 0.25 } },
    { id: 5, role: 'beam', storey: 1, z0: 2.85, z1: 3.35, obb: { cx: 10, cy: 1, ux: 1, uy: 0, a: 5, b: 0.15 } },
    { id: 6, role: 'slab', storey: 2, z0: 6.95, z1: 7.2, obb: null, footprint: rect(0, 0, 20, 10), holes: [] },
  ];
  return { format: 'cmp728-sim3d-scene/1', units: 'm', storeys, elements,
    bounds: { min: [0, 0, -0.25], max: [20, 10, 7.2] }, start: { storey: 0, x: 2, y: 5, psi: 0 } };
}

function worldFor(requested, slabAboveTop = true, seed = 1, extra = {}) {
  const scene = makeScene();
  const eff = { ...resolveStates(scene.storeys, requested, slabAboveTop), ...extra };
  return new CollisionWorld(scene, eff, seed);
}

function drive(g, keys, seconds, world, dt = 0.05) {
  let bumped = false;
  const n = Math.round(seconds / dt);
  for (let i = 0; i < n; i++) bumped = g.step(keys, dt, world).bumped || bumped;
  return bumped;
}

function boxDistance(o, x, y, z) {
  const dx = x - o.cx;
  const dy = y - o.cy;
  const lu = dx * o.ux + dy * o.uy;
  const lv = -dx * o.uy + dy * o.ux;
  const qu = Math.max(Math.abs(lu) - o.a, 0);
  const qv = Math.max(Math.abs(lv) - o.b, 0);
  const qz = z < o.z0 ? o.z0 - z : z > o.z1 ? z - o.z1 : 0;
  return Math.hypot(qu, qv, qz);
}

// ------------------------------------------------------------------------------------------------ limits

test('the limit objects carry the contract numbers', () => {
  assert.equal(GROUND.radius, 0.30);
  assert.equal(GROUND.cameraHeight, 1.43);
  assert.deepEqual([GROUND.vMax, GROUND.wMax, GROUND.aMax, GROUND.alphaMax], [0.5, 1.0, 0.5, 2.0]);
  assert.deepEqual([GROUND.bandLow, GROUND.bandHigh], [0.05, 1.6]);
  assert.equal(DRONE.radius, 0.35);
  assert.deepEqual([DRONE.vHorizontal, DRONE.vVertical, DRONE.aHorizontal, DRONE.aVertical], [2.0, 1.0, 2.0, 1.5]);
  assert.ok(Math.abs(DRONE.yawRate - Math.PI / 2) < EPS && DRONE.yawRateDeg === 90);
  assert.ok(Math.abs(DRONE.gimbalMin + Math.PI / 2) < EPS && Math.abs(DRONE.gimbalMax - Math.PI / 6) < EPS);
  assert.equal(DT_MAX, 0.1);
  assert.ok(Object.isFrozen(GROUND) && Object.isFrozen(DRONE));
});

test('ground vehicle: speed, turn rate and accelerations stay within the limits and it never reverses', () => {
  const g = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  const r = mulberry32(7);
  let keys = {};
  for (let i = 0; i < 20000; i++) {
    if (i % 15 === 0) {
      keys = { fwd: r() < 0.6, back: r() < 0.2, left: r() < 0.3, right: r() < 0.3, up: r() < 0.2, down: r() < 0.2 };
    }
    const dt = r() < 0.02 ? NaN : r() * 0.15;
    const s0 = { x: g.x, y: g.y, psi: g.psi, v: g.v, w: g.w, pitch: g.pitch };
    g.step(keys, dt, null);
    const h = Number.isFinite(dt) ? Math.min(Math.max(dt, 0), 0.1) : 0;
    assert.ok(g.v >= 0 && g.v <= 0.5);
    assert.ok(Math.abs(g.w) <= 1.0);
    assert.ok(Math.abs(g.v - s0.v) <= 0.5 * h + 1e-12);
    assert.ok(Math.abs(g.w - s0.w) <= 2.0 * h + 1e-12);
    assert.ok(g.pitch >= GROUND.pitchMin && g.pitch <= GROUND.pitchMax);
    assert.ok(Math.abs(g.pitch - s0.pitch) <= GROUND.pitchRate * h + 1e-12);
    const mid = s0.psi + 0.5 * g.w * h;                 // the chord of an arc points along the mid-step heading
    assert.ok((g.x - s0.x) * Math.cos(mid) + (g.y - s0.y) * Math.sin(mid) >= -1e-12);
    if (h === 0) assert.deepEqual({ x: g.x, y: g.y, psi: g.psi, v: g.v, w: g.w, pitch: g.pitch }, s0);
  }
});

test("ground vehicle: 'back' brakes at 0.5 m/s^2 down to a stop, never below 0", () => {
  const g = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  drive(g, { fwd: true }, 2.0, null);
  assert.equal(g.v, 0.5);
  let prev = g.v;
  let x = g.x;
  for (let i = 0; i < 40; i++) {
    g.step({ back: true }, 0.05, null);
    assert.ok(Math.abs(prev - g.v - Math.min(prev, 0.025)) < 1e-12);
    assert.ok(g.v >= 0 && g.x >= x);
    prev = g.v;
    x = g.x;
  }
  assert.equal(g.v, 0);
  drive(g, { fwd: true, back: true }, 1.0, null);
  assert.equal(g.v, 0);
});

test('ground vehicle: exact arc integration (a circle of radius v/w at the limits)', () => {
  const g = new GroundVehicle({ x: 1, y: 2, psi: 0.3 }, 0);
  drive(g, { fwd: true, left: true }, 2.0, null);
  assert.equal(g.v, 0.5);
  assert.equal(g.w, 1.0);
  const R = 0.5;
  const cx = g.x - R * Math.sin(g.psi);
  const cy = g.y + R * Math.cos(g.psi);
  for (let i = 0; i < 400; i++) {
    g.step({ fwd: true, left: true }, 0.05 + 0.04 * Math.sin(i), null);
    assert.ok(Math.abs(Math.hypot(g.x - cx, g.y - cy) - R) < 1e-9);
    assert.ok(Math.abs(g.x - R * Math.sin(g.psi) - cx) < 1e-9 && Math.abs(g.y + R * Math.cos(g.psi) - cy) < 1e-9);
  }
  // one step of 0.1 s equals two of 0.05 s, and the closed form of the arc
  const a = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  const b = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  for (const v of [a, b]) drive(v, { fwd: true, right: true }, 2.0, null);
  const [x0, y0, p0] = [a.x, a.y, a.psi];
  a.step({ fwd: true, right: true }, 0.1, null);
  b.step({ fwd: true, right: true }, 0.05, null);
  b.step({ fwd: true, right: true }, 0.05, null);
  assert.ok(Math.abs(a.x - b.x) < 1e-12 && Math.abs(a.y - b.y) < 1e-12);
  const [ex, ey] = unicycleStep(x0, y0, p0, 0.5, -1.0, 0.1);
  assert.ok(Math.abs(a.x - ex) < 1e-15 && Math.abs(a.y - ey) < 1e-15);
  const [sx, sy, sp] = unicycleStep(1, 1, 0.5, 0.4, 0, 2);
  assert.ok(Math.abs(sx - (1 + 0.8 * Math.cos(0.5))) < 1e-15 && Math.abs(sy - (1 + 0.8 * Math.sin(0.5))) < 1e-15);
  assert.equal(sp, 0.5);
});

test('ground vehicle: dt is clamped to [0, 0.1] and non-finite dt is ignored', () => {
  const a = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  const b = new GroundVehicle({ x: 0, y: 0, psi: 0 }, 0);
  a.step({ fwd: true }, 5, null);
  b.step({ fwd: true }, 0.1, null);
  assert.deepEqual([a.x, a.y, a.v], [b.x, b.y, b.v]);
  assert.ok(Math.abs(a.v - 0.05) < 1e-15);
  for (const dt of [NaN, Infinity, -Infinity, -1, 0, undefined, 'x']) {
    const s = [a.x, a.y, a.psi, a.v, a.w];
    a.step({ fwd: true, left: true }, dt, null);
    assert.deepEqual([a.x, a.y, a.psi, a.v, a.w], s);
  }
  const c = new GroundVehicle({ x: NaN, y: 'a', psi: Infinity }, 0);
  assert.deepEqual([c.x, c.y, c.psi], [0, 0, 0]);
});

test('ground vehicle: pitch moves at 45 deg/s within [-40, 40] deg and the camera is 1.43 m above the floor', () => {
  const g = new GroundVehicle({ x: 2, y: 2, psi: 1.0 }, 1);
  g.step({ up: true }, 0.1, null);
  assert.ok(Math.abs(g.pitchDeg - 4.5) < 1e-12);
  drive(g, { up: true }, 2.0, null);
  assert.ok(Math.abs(g.pitchDeg - 40) < 1e-12);
  drive(g, { down: true }, 3.0, null);
  assert.ok(Math.abs(g.pitchDeg + 40) < 1e-12);
  const w = worldFor(['concrete', 'concrete']);
  const cam = g.camera(w);
  assert.ok(Math.abs(cam.z - (3.6 + 1.43)) < 1e-12);
  assert.equal(cam.yaw, g.psi);
  assert.equal(cam.pitch, g.pitch);
  g.step({}, 0.05, w);
  assert.ok(Math.abs(g.camera().z - 5.03) < 1e-12);
});

// ------------------------------------------------------------------------------------------------ ground collisions

test('ground vehicle cannot drive through a column, in every state that leaves one standing', () => {
  for (const [state, grow] of [['concrete', 0], ['formwork', 0.12], ['starter_bars', 0.05]]) {
    const w = worldFor([state, 'none'], false);
    const g = new GroundVehicle({ x: 2, y: 3, psi: 0 }, 0);
    let bumped = false;
    for (let i = 0; i < 400; i++) {
      bumped = g.step({ fwd: true }, 0.05, w).bumped || bumped;
      assert.ok(g.x <= 5 - 0.25 - grow - 0.30 + 1e-12, `${state}: x ${g.x}`);
    }
    assert.ok(bumped);
    assert.ok(g.x > 5 - 0.25 - grow - 0.30 - 0.01);
    const turned = g.psi;
    drive(g, { fwd: true, left: true }, 0.5, w);       // turning goes on while blocked
    assert.ok(Math.abs(wrapAngle(g.psi - turned)) > 0.1);
  }
  const none = worldFor(['none', 'none'], false);
  const g = new GroundVehicle({ x: 2, y: 3, psi: 0 }, 0);
  drive(g, { fwd: true }, 20, none);
  assert.ok(g.x > 7);                                   // no column on an empty storey
});

test('ground vehicle cannot leave the slab or enter a hole (its centre keeps within 3 cm of the floor)', () => {
  const w = worldFor(['concrete', 'concrete']);
  const T = GROUND.floorTol;
  assert.equal(T, 0.03);
  const edge = new GroundVehicle({ x: 17, y: 2, psi: 0 }, 0);
  for (let i = 0; i < 400; i++) {
    edge.step({ fwd: true }, 0.05, w);
    assert.ok(edge.x <= 20 + T + 1e-12);
  }
  assert.ok(edge.x > 20 + T - 0.01);
  const hole = new GroundVehicle({ x: 9, y: 5, psi: 0 }, 0);
  for (let i = 0; i < 400; i++) {
    hole.step({ fwd: true }, 0.05, w);
    assert.ok(hole.x <= 12 + T + 1e-12);
  }
  assert.ok(hole.x > 12 + T - 0.01);
  const side = new GroundVehicle({ x: 13, y: 2, psi: Math.PI / 2 }, 0);
  for (let i = 0; i < 400; i++) {
    side.step({ fwd: true }, 0.05, w);
    assert.ok(side.y <= 4 + T + 1e-12);
  }
  assert.ok(side.y > 4 + T - 0.01);
  // the beam at y = 1 hangs above the band (z 2.85..3.35 over a floor at 0): the vehicle drives under it
  const under = new GroundVehicle({ x: 1, y: 1, psi: 0 }, 0);
  drive(under, { fwd: true }, 40, w);
  assert.ok(under.x > 16);
  // storey 1: its floor exists with the slab above storey 0, and has its own hole
  const up = new GroundVehicle({ x: 6, y: 2, psi: Math.PI / 2 }, 1);
  for (let i = 0; i < 400; i++) {
    up.step({ fwd: true }, 0.05, w);
    assert.ok(up.y <= 6 + T + 1e-12);
  }
  assert.equal(w.groundFree(6, 7, 1), false);
  assert.equal(w.groundFree(2, 2, 1), true);
  assert.equal(w.groundFree(6, 7, 0), true);
  assert.equal(w.groundFree(13, 5, 0), false);
  assert.equal(w.groundFree(25, 5, 0), false);
});

test('ground vehicle: no floor on a storey whose floor slab does not exist', () => {
  const w = worldFor(['concrete', 'none'], false);
  assert.equal(w.floorExists(1), false);
  assert.equal(w.floorExists(0), true);
  assert.equal(w.groundFree(2, 2, 1), false);
  assert.deepEqual(w.groundStatus(2, 2, 1), { onFloor: false, clear: true });
  assert.equal(worldFor(['concrete', 'none'], true).groundFree(2, 2, 1), true);
});

test('ground vehicle: an obstacle inside the height band blocks it, one above does not', () => {
  const scene = makeScene();
  scene.elements.push({ id: 7, role: 'other', storey: 0, z0: 1.2, z1: 1.5, obb: { cx: 3, cy: 7, ux: 1, uy: 0, a: 0.5, b: 0.5 } });
  scene.elements.push({ id: 8, role: 'other', storey: 0, z0: 1.65, z1: 2.0, obb: { cx: 3, cy: 5, ux: 1, uy: 0, a: 0.5, b: 0.5 } });
  scene.elements.push({ id: 9, role: 'slab', storey: 0, z0: 0.0, z1: 0.3, footprint: rect(16, 6, 18, 8), holes: [] });
  const w = new CollisionWorld(scene, resolveStates(scene.storeys, ['concrete', 'concrete'], true), 1);
  assert.equal(w.groundFree(3, 7.75, 0), false);        // 0.25 m from a box inside the band
  assert.equal(w.groundFree(3, 7.85, 0), true);
  assert.equal(w.groundFree(3, 5, 0), true);            // above the band
  assert.equal(w.groundFree(15.75, 7, 0), false);       // a raised slab inside the band
  assert.equal(w.groundFree(15.65, 7, 0), true);
});

test('ground vehicle: placed inside a column it can drive out, then not back in', () => {
  const w = worldFor(['concrete', 'concrete']);
  const g = new GroundVehicle({ x: 5, y: 3, psi: 0 }, 0);
  const r = g.step({ fwd: true }, 0.05, w);
  assert.equal(r.stuck, true);
  drive(g, { fwd: true }, 3.0, w);
  assert.ok(g.x > 5.55 && w.groundFree(g.x, g.y, 0));
  const back = new GroundVehicle({ x: g.x, y: g.y, psi: Math.PI }, 0);
  for (let i = 0; i < 300; i++) {
    back.step({ fwd: true }, 0.05, w);
    assert.ok(back.x >= 5 + 0.25 + 0.30 - 1e-12);
  }
  assert.ok(back.x < 5.56);
  // a free vehicle whose floor goes away (the states changed) may still drive, but never onto a missing floor
  const off = worldFor(['concrete', 'none'], false);
  const h = new GroundVehicle({ x: 2, y: 2, psi: 0 }, 1);
  assert.equal(h.step({ fwd: true }, 0.05, off).stuck, true);
});

test('ground vehicle: a seam of a few millimetres between two floor slabs does not stop it, a real gap does', () => {
  const seamWorld = (gap) => {
    const storeys = [{ index: 0, name: 'Kat 1', elevation: 0, next_elevation: 3.6, floor_top: 0, soffit: 3.35 }];
    const elements = [
      { id: 0, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null, footprint: rect(0, 0, 10, 10), holes: [] },
      { id: 1, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null, footprint: rect(10 + gap, 0, 20, 10), holes: [] },
    ];
    const scene = { storeys, elements, bounds: { min: [0, 0, -0.2], max: [20, 10, 3.6] } };
    return new CollisionWorld(scene, resolveStates(storeys, ['concrete'], true), 1);
  };
  for (const gap of [0.001, 0.003, 0.005, 0.05]) {
    const w = seamWorld(gap);
    assert.equal(w.groundFree(10 + gap / 2, 5, 0), true);              // the middle of the seam counts as floor
    const n = gap === 0.05 ? 40 : 200;
    for (let t = 0; t < n; t++) {
      const x0 = 7 + t * (1.45 / n);
      const g = new GroundVehicle({ x: x0, y: 5, psi: 0 }, 0);
      for (let i = 0; i < 60 * 8; i++) g.step({ fwd: true }, 1 / 60, w);   // 8 s at the page's 60 fps sub-step
      assert.ok(g.x > 10.5, `seam ${gap} m, start x ${x0}: stopped at x ${g.x}`);
    }
  }
  // a gap wider than twice the tolerance is a real gap: the centre stops at most 3 cm past the edge
  const T = GROUND.floorTol;
  const w = seamWorld(0.10);
  assert.equal(w.groundFree(10.05, 5, 0), false);
  assert.equal(w.groundFree(10 + T - 1e-6, 5, 0), true);
  assert.equal(w.groundFree(10 + T + 1e-6, 5, 0), false);
  const g = new GroundVehicle({ x: 8, y: 5, psi: 0 }, 0);
  for (let i = 0; i < 60 * 10; i++) {
    g.step({ fwd: true }, 1 / 60, w);
    assert.ok(g.x <= 10 + T + 1e-12);
  }
  assert.ok(g.x > 10 + T - 0.01);
});

test("ground vehicle: only the slabs at its storey's floor level are floor, not a canopy or a pit", () => {
  const scene = makeScene();
  scene.bounds.max[0] = 22;
  // storey 1: a sunshade 2.25 m above its floor, beyond the building edge at x = 20
  scene.elements.push({ id: 7, role: 'slab', storey: 1, z0: 5.85, z1: 6.0, obb: null, footprint: rect(20, 0, 22, 10), holes: [] });
  // storey 0, beyond the same edge: a slab sunk 0.10 m (floor) and a pit floor 0.60 m down (not floor)
  scene.elements.push({ id: 8, role: 'slab', storey: 0, z0: -0.35, z1: -0.1, obb: null, footprint: rect(20, 0, 22, 5), holes: [] });
  scene.elements.push({ id: 9, role: 'slab', storey: 0, z0: -0.85, z1: -0.6, obb: null, footprint: rect(20, 5, 22, 10), holes: [] });
  const w = new CollisionWorld(scene, resolveStates(scene.storeys, ['concrete', 'concrete'], true), 1);
  assert.deepEqual(w.groundStatus(21, 5.5, 1), { onFloor: false, clear: true });
  assert.equal(w.groundFree(21, 2, 0), true);
  assert.equal(w.groundFree(21, 8, 0), false);
  assert.equal(GROUND.floorLevelTol, 0.30);
  const g = new GroundVehicle({ x: 19, y: 5.5, psi: 0 }, 1);
  for (let i = 0; i < 400; i++) {
    g.step({ fwd: true }, 0.05, w);
    assert.ok(g.x <= 20 + GROUND.floorTol + 1e-12, `drove off the floor to x ${g.x}`);
  }
  assert.ok(g.x > 20);
  const low = new GroundVehicle({ x: 19, y: 2, psi: 0 }, 0);
  drive(low, { fwd: true }, 10, w);
  assert.ok(low.x > 21.5);                              // onto the sunk slab
  // the sunshade is still an obstacle for the drone
  assert.equal(w.sphereFree(21, 5, 5.7), false);
  assert.equal(w.sphereFree(21, 5, 5.4), true);
});

test('ground vehicle: starting inside a wall or a column it can back out but never come out on the far side', () => {
  // free beside the concrete wall at y = 9 (y 8.9..9.1); its formwork (y 8.78..9.22) overlaps the disc by 7 cm
  assert.equal(worldFor(['concrete', 'concrete']).groundFree(10, 8.55, 0), true);
  const w = worldFor(['formwork', 'concrete']);
  assert.equal(w.groundFree(10, 8.55, 0), false);
  const g = new GroundVehicle({ x: 10, y: 8.55, psi: Math.PI / 2 }, 0);
  for (let i = 0; i < 400; i++) {
    const r = g.step({ fwd: true }, 0.05, w);
    assert.ok(g.y <= 8.55 + 1e-12, `drove into the wall to y ${g.y}`);
    assert.equal(r.stuck, true);
  }
  drive(g, { left: true }, 3.2, w);                    // turn round on the spot
  drive(g, { fwd: true }, 3, w);
  assert.ok(w.groundFree(g.x, g.y, 0) && g.y < 8.5, `still stuck at (${g.x}, ${g.y})`);
  // the centre inside the column at (5, 3) (x 4.75..5.25), 0.10 m from its -x face
  const c = worldFor(['concrete', 'concrete']);
  const h = new GroundVehicle({ x: 4.85, y: 3, psi: 0 }, 0);
  for (let i = 0; i < 400; i++) {
    h.step({ fwd: true }, 0.05, c);
    assert.ok(h.x <= 4.85 + 1e-12, `drove through the column to x ${h.x}`);
  }
  // just short of the middle and already at full speed: the path is checked, so it cannot cross the middle
  const fast = new GroundVehicle({ x: 4.99, y: 3, psi: 0 }, 0);
  fast.v = GROUND.vMax;
  for (let i = 0; i < 400; i++) {
    fast.step({ fwd: true }, 0.05, c);
    assert.ok(fast.x <= 4.99 + 1e-12, `crossed the column's middle to x ${fast.x}`);
  }
  const back = new GroundVehicle({ x: 4.85, y: 3, psi: Math.PI }, 0);
  drive(back, { fwd: true }, 4, c);
  assert.ok(c.groundFree(back.x, back.y, 0) && back.x <= 4.45 + 1e-12);
  // the centre on a raised slab inside the band (a plinth, z 0..0.3 over x 16..18), 0.10 m in from its -x edge
  const scene = makeScene();
  scene.elements.push({ id: 7, role: 'slab', storey: 0, z0: 0.0, z1: 0.3, obb: null, footprint: rect(16, 6, 18, 8), holes: [] });
  const pw = new CollisionWorld(scene, resolveStates(scene.storeys, ['concrete', 'concrete'], true), 1);
  const on = new GroundVehicle({ x: 16.1, y: 7, psi: 0 }, 0);
  for (let i = 0; i < 400; i++) {
    on.step({ fwd: true }, 0.05, pw);
    assert.ok(on.x <= 16.1 + 1e-12, `drove across the plinth to x ${on.x}`);
  }
  const off = new GroundVehicle({ x: 16.1, y: 7, psi: Math.PI }, 0);
  drive(off, { fwd: true }, 4, pw);
  assert.ok(pw.groundFree(off.x, off.y, 0) && off.x <= 15.7 + 1e-12);
});

test('the stuck flag says whether the vehicle is free where it stands, also when it does not move', () => {
  const w = worldFor(['concrete', 'concrete']);
  const g = new GroundVehicle({ x: 5, y: 3, psi: 0 }, 0);                 // the centre of the column at (5, 3)
  assert.deepEqual(g.step({ left: true }, 0.05, w), { bumped: false, stuck: true });
  assert.deepEqual(g.step({}, 0.05, w), { bumped: false, stuck: true });
  assert.deepEqual(g.step({ fwd: true }, 0, w), { bumped: false, stuck: true });
  const free = new GroundVehicle({ x: 2, y: 5, psi: 0 }, 0);
  assert.deepEqual(free.step({ left: true }, 0.05, w), { bumped: false, stuck: false });
  assert.deepEqual(free.step({}, 0, w), { bumped: false, stuck: false });
  assert.equal(new GroundVehicle({ x: 5, y: 3 }, 0).step({}, 0.05, null).stuck, false);   // no world: never stuck
  const d = new Drone({ x: 5, y: 3, z: 1.5 });
  assert.equal(d.step({}, 0, w).stuck, true);
  assert.equal(d.step({ yawLeft: true }, 0.05, w).stuck, true);
  assert.equal(new Drone({ x: 2, y: 5, z: 1.5 }).step({}, 0, w).stuck, false);
});

// ------------------------------------------------------------------------------------------------ drone

test('drone: speeds, accelerations, yaw rate and gimbal stay within the limits', () => {
  const d = new Drone({ x: 0, y: 0, z: 5, yaw: 0 });
  const r = mulberry32(11);
  let keys = {};
  const names = ['fwd', 'back', 'left', 'right', 'up', 'down', 'yawLeft', 'yawRight', 'gimbalUp', 'gimbalDown'];
  for (let i = 0; i < 20000; i++) {
    if (i % 12 === 0) keys = Object.fromEntries(names.map((n) => [n, r() < 0.3]));
    const dt = r() < 0.02 ? NaN : r() * 0.15;
    const s0 = { x: d.x, y: d.y, z: d.z, vx: d.vx, vy: d.vy, vz: d.vz, yaw: d.yaw, gimbal: d.gimbal };
    d.step(keys, dt, null);
    const h = Number.isFinite(dt) ? Math.min(Math.max(dt, 0), 0.1) : 0;
    assert.ok(Math.hypot(d.vx, d.vy) <= 2.0 + 1e-12);
    assert.ok(Math.abs(d.vz) <= 1.0 + 1e-12);
    assert.ok(Math.hypot(d.vx - s0.vx, d.vy - s0.vy) <= 2.0 * h + 1e-12);
    assert.ok(Math.abs(d.vz - s0.vz) <= 1.5 * h + 1e-12);
    assert.ok(Math.abs(wrapAngle(d.yaw - s0.yaw)) <= (Math.PI / 2) * h + 1e-12);
    assert.ok(Math.abs(d.wz) <= Math.PI / 2 + 1e-12);
    assert.ok(d.gimbal >= -Math.PI / 2 - 1e-12 && d.gimbal <= Math.PI / 6 + 1e-12);
    assert.ok(Math.abs(d.gimbal - s0.gimbal) <= (Math.PI / 3) * h + 1e-12);
    // displacement of the constant acceleration over the step
    assert.ok(Math.abs(d.x - s0.x - 0.5 * (s0.vx + d.vx) * h) < 1e-12);
    assert.ok(Math.abs(d.z - s0.z - 0.5 * (s0.vz + d.vz) * h) < 1e-12);
    if (h === 0) assert.deepEqual({ x: d.x, y: d.y, z: d.z, vx: d.vx, vy: d.vy, vz: d.vz, yaw: d.yaw, gimbal: d.gimbal }, s0);
  }
});

test('drone: commands are body-frame and reach the limits; the velocity is kept in the world frame', () => {
  const d = new Drone({ x: 0, y: 0, z: 5, yaw: 0 });
  drive(d, { fwd: true }, 0.5, null);
  assert.ok(Math.abs(d.x - 0.25) < 1e-12 && Math.abs(d.vx - 1.0) < 1e-12);   // x = a t^2 / 2
  drive(d, { fwd: true }, 1.0, null);
  assert.ok(Math.abs(d.vx - 2.0) < 1e-12 && Math.abs(d.vy) < 1e-12);
  // yawing while flying: the world velocity turns with the acceleration limit, not at once
  d.step({ fwd: true, yawLeft: true }, 0.1, null);
  d.step({ fwd: true }, 0.1, null);
  const heading = Math.atan2(d.vy, d.vx);
  assert.ok(heading > 0 && heading < d.yaw);
  const e = new Drone({ x: 0, y: 0, z: 5, yaw: Math.PI / 2 });
  drive(e, { fwd: true }, 2, null);
  assert.ok(Math.abs(e.vy - 2) < 1e-12 && Math.abs(e.vx) < 1e-12 && e.y > 0);
  assert.ok(Math.abs(e.bodyVelocity().forward - 2) < 1e-12);
  const l = new Drone({ x: 0, y: 0, z: 5, yaw: Math.PI / 2 });
  drive(l, { left: true }, 2, null);
  assert.ok(Math.abs(l.vx + 2) < 1e-12 && l.x < 0);
  const diag = new Drone({ x: 0, y: 0, z: 5, yaw: 0 });
  drive(diag, { fwd: true, left: true }, 3, null);
  assert.ok(Math.abs(Math.hypot(diag.vx, diag.vy) - 2) < 1e-12 && Math.abs(diag.vx - diag.vy) < 1e-12);
  const v = new Drone({ x: 0, y: 0, z: 5, yaw: 0 });
  drive(v, { up: true }, 0.5, null);
  assert.ok(Math.abs(v.vz - 0.75) < 1e-12);
  drive(v, { up: true }, 1.0, null);
  assert.ok(Math.abs(v.vz - 1.0) < 1e-12);
});

test('drone: yaw rate 90 deg/s, gimbal from -90 to +30 deg at 60 deg/s, camera pitch = gimbal', () => {
  const d = new Drone({ x: 0, y: 0, z: 2, yaw: 0 });
  drive(d, { yawLeft: true }, 1.0, null);
  assert.ok(Math.abs(d.yaw - Math.PI / 2) < 1e-12);
  drive(d, { yawRight: true }, 2.0, null);
  assert.ok(Math.abs(d.yaw + Math.PI / 2) < 1e-12);
  d.step({ gimbalDown: true }, 0.1, null);
  assert.ok(Math.abs(d.gimbalDeg + 6) < 1e-12);
  drive(d, { gimbalDown: true }, 2.0, null);
  assert.ok(Math.abs(d.gimbalDeg + 90) < 1e-12);
  drive(d, { gimbalUp: true }, 3.0, null);
  assert.ok(Math.abs(d.gimbalDeg - 30) < 1e-12);
  const cam = d.camera();
  assert.deepEqual(cam, { x: d.x, y: d.y, z: d.z, yaw: d.yaw, pitch: d.gimbal, pitchDeg: d.gimbalDeg });
  const a = new Drone({ x: 0, y: 0, z: 2 });
  a.step({ fwd: true }, 1e9, null);
  assert.ok(Math.abs(a.vx - 0.2) < 1e-12);            // dt clamped to 0.1 s
  a.step({ fwd: true }, NaN, null);
  assert.ok(Math.abs(a.vx - 0.2) < 1e-12);
});

// ------------------------------------------------------------------------------------------------ drone collisions

test('drone cannot fly through a column', () => {
  const w = worldFor(['concrete', 'concrete']);
  const d = new Drone({ x: 2, y: 3, z: 1.5, yaw: 0 });
  let bumped = false;
  const col = w.boxes.find((b) => b.id === 2);
  for (let i = 0; i < 300; i++) {
    const r = d.step({ fwd: true }, 0.05, w);
    if (r.bumped) {
      bumped = true;
      assert.equal(d.vx, 0);
    }
    assert.ok(boxDistance(col, d.x, d.y, d.z) >= 0.35 - 1e-12);
  }
  assert.ok(bumped && d.x > 4.3);
  // over a starter-bar column (1.4 m high) the drone passes at 2.0 m
  const s = worldFor(['starter_bars', 'none'], false);
  const o = new Drone({ x: 2, y: 3, z: 2.0, yaw: 0 });
  drive(o, { fwd: true }, 5, s);
  assert.ok(o.x > 7);
  // but not at 1.5 m: 0.1 m above the prism top the sphere reaches sqrt(0.35^2 - 0.1^2) in plan
  const lo = new Drone({ x: 2, y: 3, z: 1.5, yaw: 0 });
  drive(lo, { fwd: true }, 5, s);
  const reach = Math.sqrt(0.35 ** 2 - 0.1 ** 2);
  assert.ok(lo.x <= 5 - 0.30 - reach + 1e-12 && lo.x > 5 - 0.30 - reach - 0.02);
});

test('drone slides along a wall', () => {
  const w = worldFor(['concrete', 'concrete']);
  const d = new Drone({ x: 7, y: 7.6, z: 1.5, yaw: Math.PI / 4 });
  let bumps = 0;
  for (let i = 0; i < 60; i++) {
    if (d.step({ fwd: true }, 0.05, w).bumped) bumps++;
    assert.ok(d.y <= 9 - 0.1 - 0.35 + 1e-12);
  }
  assert.ok(bumps > 10);
  assert.ok(d.y > 8.5);                                 // pressed against the wall
  assert.ok(d.x > 8.5);                                 // and still moving along it
  assert.ok(d.vx > 1.0 && Math.abs(d.vy) <= 0.1 + 1e-12);
});

test('drone flies up through a slab hole but not through the slab', () => {
  const w = worldFor(['concrete', 'concrete']);
  const d = new Drone({ x: 6, y: 7, z: 2.0 });
  drive(d, { up: true }, 4, w);
  assert.ok(d.z > 3.6 + 0.35 + 1.0);
  const e = new Drone({ x: 2, y: 5, z: 2.0 });
  for (let i = 0; i < 200; i++) {
    e.step({ up: true }, 0.05, w);
    assert.ok(e.z <= 3.35 - 0.35 + 1e-12);
  }
  assert.ok(e.z > 2.95);
  // near the hole edge the sphere meets the slab corner: dz < sqrt(r^2 - 0.2^2)
  const c = new Drone({ x: 5.2, y: 7, z: 2.0 });
  drive(c, { up: true }, 4, w);
  const limit = 3.35 - Math.sqrt(0.35 ** 2 - 0.2 ** 2);
  assert.ok(c.z <= limit + 1e-12 && c.z > limit - 0.06);
  assert.equal(w.sphereFree(5.2, 7, limit - 1e-6), true);
  assert.equal(w.sphereFree(5.2, 7, limit + 1e-6), false);
  // without the slab above storey 0 the drone rises freely
  const open = worldFor(['concrete', 'none'], false);
  const f = new Drone({ x: 2, y: 5, z: 2.0 });
  drive(f, { up: true }, 4, open);
  assert.ok(f.z > 4.5);
  // the beam under the slab stops it at y = 1
  const b = new Drone({ x: 8, y: 1, z: 2.0 });
  drive(b, { up: true }, 4, w);
  assert.ok(b.z <= 2.85 - 0.35 + 1e-12);
});

test('drone cannot go below the lowest floor, nor leave the bounds grown by 20 m', () => {
  const w = worldFor(['concrete', 'concrete']);
  for (const [x, y] of [[2, 2], [13, 5], [25, 5], [-10, -10]]) {
    const d = new Drone({ x, y, z: 1.0 });
    for (let i = 0; i < 100; i++) {
      d.step({ down: true }, 0.05, w);
      assert.ok(d.z >= 0.35);
    }
    assert.ok(d.z < 0.45);
  }
  assert.equal(w.groundZ, 0);
  const far = new Drone({ x: 10, y: 5, z: 1.5 });
  drive(far, { fwd: true }, 30, w);
  assert.ok(far.x <= 40 - 0.35 + 1e-12 && far.x > 39.4);
  assert.equal(w.sphereFree(39.64, 5, 1.5), true);
  assert.equal(w.sphereFree(39.66, 5, 1.5), false);
});

test('drone: placed inside a column it can fly out, then not back in', () => {
  const w = worldFor(['concrete', 'concrete']);
  const d = new Drone({ x: 5, y: 3, z: 1.5, yaw: 0 });
  assert.equal(d.step({ fwd: true }, 0.05, w).stuck, true);
  drive(d, { fwd: true }, 2, w);
  assert.ok(w.sphereFree(d.x, d.y, d.z));
  const col = w.boxes.find((b) => b.id === 2);
  for (let i = 0; i < 100; i++) {
    d.step({ back: true }, 0.05, w);
    assert.ok(boxDistance(col, d.x, d.y, d.z) >= 0.35 - 1e-12);
  }
  const low = new Drone({ x: 2, y: 2, z: 0.1 });         // below the ground clearance
  low.step({}, 0.05, w);
  assert.ok(low.z >= 0.35);
  // under the ground slab (z -0.25..0) it is clamped back above it: the envelope rule is not held up by the slab
  const under = new Drone({ x: 2, y: 2, z: -1.0 });
  assert.equal(under.step({}, 0.05, w).stuck, true);
  assert.ok(under.z >= 0.35 && w.sphereFree(under.x, under.y, under.z));
});

test('drone: starting inside a slab or a column it can back out but never come out on the far side', () => {
  const w = worldFor(['concrete', 'concrete']);
  // 5 cm into the underside of the storey-1 slab (z 3.35..3.6): 'up' never lifts it through
  const d = new Drone({ x: 3, y: 5, z: 3.05 });
  assert.equal(w.sphereFree(3, 5, 3.05), false);
  for (let i = 0; i < 100; i++) {
    assert.equal(d.step({ up: true, fwd: true }, 0.05, w).stuck, true);
    assert.ok(d.z <= 3.05 + 1e-12, `rose into the slab to z ${d.z}`);
  }
  assert.ok(d.x > 3.5);                                 // it slides along the underside meanwhile
  drive(d, { down: true }, 1, w);
  assert.ok(w.sphereFree(d.x, d.y, d.z) && d.z <= 3.0 + 1e-12);
  // the centre in the slab, 0.10 m above its underside, rising at full speed: it cannot cross the slab's middle
  const s = new Drone({ x: 3, y: 5, z: 3.45 });
  s.vz = DRONE.vVertical;
  let top = s.z;
  for (let i = 0; i < 100; i++) {
    s.step({ up: true }, 0.05, w);
    top = Math.max(top, s.z);
  }
  assert.ok(top <= 3.45 + 1e-12, `rose through the slab to z ${top}`);
  drive(s, { down: true }, 2, w);
  assert.ok(w.sphereFree(s.x, s.y, s.z) && s.z <= 3.35 - 0.35 + 1e-12);
  // the centre in the column at (5, 3) (x 4.75..5.25), flying in at full speed from near its -x face
  for (const x0 of [4.85, 4.97]) {
    const c = new Drone({ x: x0, y: 3, z: 1.5, yaw: 0 });
    c.vx = DRONE.vHorizontal;
    let far = c.x;
    for (let i = 0; i < 100; i++) {
      assert.equal(c.step({ fwd: true }, 0.05, w).stuck, true);
      far = Math.max(far, c.x);
    }
    assert.ok(far <= x0 + 1e-12, `from x ${x0} it flew through the column to x ${far}`);
  }
  const b = new Drone({ x: 4.85, y: 3, z: 1.5, yaw: 0 });
  drive(b, { back: true }, 2, w);
  assert.ok(w.sphereFree(b.x, b.y, b.z) && b.x <= 4.75 - 0.35 + 1e-12);
});

test('drone: in a scene of upper storeys only the ground is the IFC 0 level, not the lowest floor', () => {
  const storeys = [
    { index: 0, name: 'Kat 3', elevation: 7.2, next_elevation: 10.8, floor_top: 7.2, soffit: 10.55 },
    { index: 1, name: 'Kat 4', elevation: 10.8, next_elevation: 14.4, floor_top: 10.8, soffit: 14.15 },
  ];
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: 6.95, z1: 7.2, obb: null, footprint: rect(0, 0, 20, 10), holes: [] },
    { id: 1, role: 'slab', storey: 1, z0: 10.55, z1: 10.8, obb: null, footprint: rect(0, 0, 20, 10), holes: [] },
  ];
  const scene = { storeys, elements, bounds: { min: [0, 0, 6.95], max: [20, 10, 14.4] } };
  const w = new CollisionWorld(scene, resolveStates(storeys, ['concrete', 'concrete'], true), 1);
  assert.equal(w.groundZ, 0);
  assert.equal(w.sphereFree(30, 5, 3.0), true);         // 10 m outside the building, 3 m above the ground
  const out = new Drone({ x: 30, y: 5, z: 9.0 });
  drive(out, { down: true }, 12, w);
  assert.ok(out.z >= 0.35 && out.z < 0.45, `stopped at z ${out.z}`);
  // over the lowest slab its own collision keeps the sphere 0.35 m above that floor
  const over = new Drone({ x: 5, y: 5, z: 9.0 });
  drive(over, { down: true }, 4, w);
  assert.ok(over.z >= 7.2 + 0.35 - 1e-12 && over.z < 7.2 + 0.45, `stopped at z ${over.z}`);
  // a lowest floor below the 0 level (a basement) stays the ground; one above it does not
  for (const [ft, gz] of [[-3.05, -3.05], [0, 0], [0.1, 0], [3.6, 0]]) {
    const one = { storeys: [{ index: 0, name: 'Kat', floor_top: ft }], elements: [],
      bounds: { min: [0, 0, ft - 0.25], max: [10, 10, ft + 3] } };
    assert.equal(new CollisionWorld(one, resolveStates(one.storeys, ['concrete'], true)).groundZ, gz);
  }
});

test('drone: outside a scene of high storeys it flies down to the ground, not to the bounds margin', () => {
  const storeys = [{ index: 0, name: 'Kat 8', elevation: 27.6, next_elevation: 31.2, floor_top: 27.6, soffit: 30.95 }];
  const elements = [{ id: 0, role: 'slab', storey: 0, z0: 27.35, z1: 27.6, obb: null, footprint: rect(0, 0, 20, 10), holes: [] }];
  const scene = { storeys, elements, bounds: { min: [0, 0, 27.0], max: [20, 10, 31.2] } };
  const w = new CollisionWorld(scene, resolveStates(storeys, ['concrete'], true), 1);
  assert.equal(w.groundZ, 0);
  assert.equal(w.bounds.min[2], 0);
  const out = new Drone({ x: -10, y: 10, z: 20 });
  drive(out, { down: true }, 30, w);
  assert.ok(out.z >= 0.35 && out.z < 0.45, `stopped at z ${out.z}`);
  const over = new Drone({ x: 5, y: 5, z: 29.5 });
  drive(over, { down: true }, 4, w);
  assert.ok(over.z >= 27.6 + 0.35 - 1e-12 && over.z < 27.6 + 0.45, `stopped at z ${over.z}`);
});

test('a world built without a scene seed collides with the formwork drawn without one', () => {
  const scene = makeScene();
  const w = new CollisionWorld(scene, resolveStates(scene.storeys, ['formwork', 'none'], false));   // no seed
  const top = verticalParts(scene.elements[2], scene.storeys[0], 'formwork', false).top;
  assert.ok(top < 3.3);
  assert.equal(w.boxes.find((b) => b.id === 2).z1, top);
  assert.equal(w.sphereFree(5, 3, top + 0.35 + 0.01), true);
  assert.equal(w.sphereFree(5, 3, top + 0.35 - 0.01), false);
});

test('per-element existence from the page overrides the default', () => {
  const w = worldFor(['concrete', 'concrete'], true, 1, { exists: (e) => e.id !== 2 });
  const d = new Drone({ x: 2, y: 3, z: 1.5, yaw: 0 });
  drive(d, { fwd: true }, 4, w);
  assert.ok(d.x > 6);
  const a = worldFor(['concrete', 'concrete'], true, 1, { exists: [true, false] });   // slab 1 hidden
  assert.equal(a.sphereFree(2, 5, 3.5), true);
  assert.equal(a.sphereFree(5, 3, 1.5), false);         // the column (no array entry) follows the default
  const s = worldFor(['concrete', 'concrete'], true, 1, { exists: new Set([0]) });
  assert.equal(s.boxes.length, 0);
  assert.equal(s.slabs.length, 1);
});

test('without an effective object the world keeps the legacy all-concrete one', () => {
  const scene = makeScene();
  const legacy = resolveStates(scene.storeys, ['concrete', 'concrete'], true);
  const w = new CollisionWorld(scene, null, 1);
  assert.deepEqual(w.effective, legacy);
  assert.deepEqual(w.boxes, new CollisionWorld(scene, legacy, 1).boxes);
  assert.deepEqual(w.boxes.map((b) => b.id), [2, 3, 4, 5]);   // the columns, the wall and the beam
});

// ------------------------------------------------------------------------------------------------ element states

// Three storeys of 3.0 m on a 12 x 6 m slab without holes, for the model-2 states. Storey 1 (floor 3.0, soffit 5.75)
// holds three 0.4 m columns at (2, 3), (6, 3) and (10, 3) (ids 4, 5, 6) and a wall along x at y = 5 (x 4..8, 0.2 m
// thick; id 7); storeys 0 and 2 one column each at (6, 3) (ids 8 and 9). The vertical elements run from their
// storey's floor_top to its soffit.
function makeThreeStoreys() {
  const storeys = [0, 1, 2].map((k) => ({ index: k, name: `Kat ${k + 1}`, elevation: 3 * k, next_elevation: 3 * k + 3,
    floor_top: 3 * k, soffit: 3 * k + 2.75 }));
  const elements = [0, 1, 2, 3].map((k) => ({ id: k, role: 'slab', storey: k, z0: 3 * k - 0.25, z1: 3 * k, obb: null,
    footprint: rect(0, 0, 12, 6), holes: [] }));
  const vertical = (role, k, cx, cy, a, b) => elements.push({ id: elements.length, role, storey: k, z0: 3 * k,
    z1: 3 * k + 2.75, obb: { cx, cy, ux: 1, uy: 0, a, b } });
  for (const x of [2, 6, 10]) vertical('column', 1, x, 3, 0.2, 0.2);
  vertical('wall', 1, 6, 5, 2, 0.1);
  vertical('column', 0, 6, 3, 0.2, 0.2);
  vertical('column', 2, 6, 3, 0.2, 0.2);
  return { format: 'cmp728-sim3d-scene/1', units: 'm', storeys, elements,
    bounds: { min: [0, 0, -0.25], max: [12, 6, 9] }, start: { storey: 0, x: 1, y: 1, psi: 0 } };
}

test("CollisionWorld uses each element's own state on a mixed storey", () => {
  const scene = makeThreeStoreys();
  // storey 1 strips its formwork under its cast slab, with a fixed Map: one column per state of a stripping front, and
  // the wall stripped (without an entry it would still be in its formwork); storey 2 is formwork with an open top
  const element = new Map([[4, { state: 'concrete', openFaces: [] }], [5, { state: 'formwork', openFaces: [] }],
    [6, { state: 'stripping_partial', openFaces: ['+u', '-v'] }], [7, { state: 'concrete', openFaces: [] }]]);
  const eff = { ...resolveStoreys(scene.storeys, ['concrete', 'stripping', 'formwork_open']), element, sceneSeed: 1 };
  assert.deepEqual([eff.slabAbove, eff.warnings], [[true, true, false], []]);
  const w = new CollisionWorld(scene, eff, 1);
  const boxOf = (id) => w.boxes.find((b) => b.id === id);
  const growOf = (id) => {
    const b = boxOf(id);
    assert.ok(b, `element ${id} collides`);
    const o = scene.elements[id].obb;
    assert.ok(Math.abs(b.a - o.a - (b.b - o.b)) < 1e-12, `element ${id}: grown alike along and across`);
    return b.a - o.a;
  };
  // grows 0, 0.12 and 0.12 (a half state collides as formwork), the wall 0; all from floor_top to the cast slab
  for (const [id, grow] of [[4, 0], [5, 0.12], [6, 0.12], [7, 0]]) {
    assert.ok(Math.abs(growOf(id) - grow) < 1e-12, `element ${id}: grown by ${grow}`);
    assert.deepEqual([boxOf(id).z0, boxOf(id).z1], [3, 5.75], `element ${id}: its z range`);
  }
  // the storeys that are not mixed, by their state's element state: concrete, and formwork_open -> formwork with its
  // top drawn as the page draws it without a slab above
  assert.ok(Math.abs(growOf(8)) < 1e-12);
  assert.ok(Math.abs(growOf(9) - 0.12) < 1e-12);
  assert.equal(boxOf(9).z1, verticalParts(scene.elements[9], scene.storeys[2], 'formwork', false, 1).top);
  // the ground vehicle's disc 0.36 m off a column face: clear of the concrete column, not of the formwork ones
  for (const [id, free] of [[4, true], [5, false], [6, false]]) {
    const o = scene.elements[id].obb;
    assert.equal(w.groundFree(o.cx, o.cy - o.b - 0.36, 1), free, `beside element ${id}`);
  }
});

test('the spatial hash finds exactly what a brute-force search finds', () => {
  const r = mulberry32(2026);
  const U = (lo, hi) => lo + (hi - lo) * r();
  const elements = [];
  for (let i = 0; i < 80; i++) {
    const t = U(0, Math.PI);
    const z0 = U(-0.5, 3);
    elements.push({ id: i, role: 'beam', storey: 0, z0, z1: z0 + U(0.1, 2),
      obb: { cx: U(0, 30), cy: U(0, 20), ux: Math.cos(t), uy: Math.sin(t), a: U(0.1, 3), b: U(0.05, 0.5) } });
  }
  const outer = [[0, 0], [30, 0], [30, 8], [18, 8], [18, 20], [0, 20]];
  const holes = [rect(2, 2, 5, 4), [[8, 10], [12, 11], [10, 14]], rect(20, 2, 26, 3)];
  // the slab is an obstacle in storey 0's band (0.05..1.6) and the floor of storey 1 (floor_top 1.3)
  elements.push({ id: 80, role: 'slab', storey: 1, z0: 1.0, z1: 1.3, footprint: outer, holes });
  const storeys = [{ index: 0, name: 'Kat 1', elevation: 0, next_elevation: 1.3, floor_top: 0, soffit: 1.0 },
    { index: 1, name: 'Kat 2', elevation: 1.3, next_elevation: 3, floor_top: 1.3, soffit: 3 }];
  const scene = { storeys, elements, bounds: { min: [0, 0, 0], max: [30, 20, 3] } };
  const w = new CollisionWorld(scene, resolveStates(storeys, ['concrete', 'concrete'], true), 1);
  const T = GROUND.floorTol;
  const pip = (ring, x, y) => {
    let c = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i];
      const [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < xi + ((y - yi) * (xj - xi)) / (yj - yi)) c = !c;
    }
    return c;
  };
  const seg = (p, q, x, y) => {
    const dx = q[0] - p[0];
    const dy = q[1] - p[1];
    const t = Math.min(Math.max(((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy), 0), 1);
    return Math.hypot(p[0] + t * dx - x, p[1] + t * dy - y);
  };
  const slabDist = (x, y) => {
    if (pip(outer, x, y) && !holes.some((h) => pip(h, x, y))) return 0;
    let d = Infinity;
    for (const ring of [outer, ...holes]) {
      for (let i = 0; i < ring.length; i++) d = Math.min(d, seg(ring[i], ring[(i + 1) % ring.length], x, y));
    }
    return d;
  };
  const boxes = elements.slice(0, 80).map((e) => ({ ...e.obb, z0: e.z0, z1: e.z1 }));
  let hits = 0;
  for (let i = 0; i < 20000; i++) {
    const x = U(-2, 32);
    const y = U(-2, 22);
    const z = U(-1, 4);
    const rr = U(0.05, 0.8);
    let brute = boxes.some((b) => boxDistance(b, x, y, z) < rr);
    const dz = z < 1.0 ? 1.0 - z : z > 1.3 ? z - 1.3 : 0;
    if (!brute && dz < rr) brute = slabDist(x, y) < Math.sqrt(rr * rr - dz * dz);
    assert.equal(w.sphereClear(x, y, z, rr), !brute);
    if (brute) hits++;
    // the ground disc on the same scene: band 0.05..1.6 above floor 0
    let gb = boxes.some((b) => b.z0 < 1.6 && b.z1 > 0.05 && boxDistance(b, x, y, b.z0) < rr);
    if (!gb) gb = slabDist(x, y) < rr;
    assert.equal(w.groundStatus(x, y, 0, rr).clear, !gb);
    assert.equal(w.groundStatus(x, y, 0, rr).onFloor, false);            // the slab is not at storey 0's level
    assert.equal(w.groundStatus(x, y, 1, rr).onFloor, slabDist(x, y) <= T);   // inside, or within 3 cm of it
  }
  assert.ok(hits > 2000 && hits < 18000);
  // huge query discs (more cells than the hash holds) walk the filled cells and still agree
  for (const [x, y, z, rr] of [[500, 500, 1.2, 700], [-400, 10, 0.5, 300], [15, 10, 50, 49.5], [15, 10, 50, 48]]) {
    let brute = boxes.some((b) => boxDistance(b, x, y, z) < rr);
    const dz = z < 1.0 ? 1.0 - z : z > 1.3 ? z - 1.3 : 0;
    if (!brute && dz < rr) brute = slabDist(x, y) < Math.sqrt(rr * rr - dz * dz);
    assert.equal(w.sphereClear(x, y, z, rr), !brute);
  }
  assert.equal(w.sphereClear(500, 500, 1.2, 700), false);
  assert.equal(w.groundStatus(-400, 10, 0, 300).clear, true);
  assert.equal(w.groundStatus(-400, 10, 0, 500).clear, false);
});
