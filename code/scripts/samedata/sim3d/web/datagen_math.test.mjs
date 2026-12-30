// Tests of datagen_math.js (DATAGEN_PLAN.md Task 7). Run from the project root: node --test
// "scripts/cmp728/sim3d/web/*.test.mjs". Synthetic footprints, poses and buffers only. fixtures/crop_windows.json was
// made once by a python -B one-off from the frozen crop rule (croprule.cam_matrix, silhouette_points, np.round(..., 2)
// and window_of); its generator path and seed are recorded in the file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  FRAME_W, FRAME_H, FX, FY, CX, CY, FOV_DEG, NEAR, Z_LEVELS, VIS_MIN, OCC_MARGIN, DRAW_EVERY,
  rad, roundEdge, pyRound, camMatrix, projectPoint, silhouettePoints, windowOf, visibleShare, toThreeCamera,
  poseMatrix, obbCorners, sampleTargetPose, sampleWalkPose, sampleDronePose, PoseError, pickTargetPose, framePlan, cameraStoreys,
  drawSettings, seedOf, rngOf, DEFAULT_CAMERA, cameraOf, projectionElements,
} from './datagen_math.js';
import { mulberry32 } from './stages.js';

const FIX = JSON.parse(readFileSync(new URL('./fixtures/crop_windows.json', import.meta.url), 'utf8'));
const maxAbs = (a, b) => Math.max(...a.flat().map((v, i) => Math.abs(v - b.flat()[i])));
const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
const sd = (xs) => { const m = mean(xs); return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1)); };
const wrap180 = (a) => a - 360 * Math.floor((a + 180) / 360);
const bearingDeg = (fx, fy, tx, ty) => (Math.atan2(ty - fy, tx - fx) * 180) / Math.PI;

// the means of N draws must lie within 0.1 of the specified value, or within 4 standard errors where 0.1 is less than
// that (a 0.1 deg bound on the mean of 2000 N(0, 6 deg) draws would fail one seed in two for a correct sampler)
function checkStats(name, xs, mu, sigma) {
  const tol = Math.max(0.1, (4 * sigma) / Math.sqrt(xs.length));
  assert.ok(Math.abs(mean(xs) - mu) <= tol, `${name}: mean ${mean(xs)} not within ${tol} of ${mu}`);
  assert.ok(Math.abs(sd(xs) - sigma) <= 0.15 * sigma, `${name}: sd ${sd(xs)} far from ${sigma}`);
}

test('camera constants: 1920 x 1080 pinhole and its vertical field of view', () => {
  assert.deepEqual([FRAME_W, FRAME_H, FX, FY, CX, CY, NEAR], [1920, 1080, 976.9, 976.9, 960, 540, 0.05]);
  assert.equal(FOV_DEG.toFixed(4), '57.8649');
  assert.equal(FOV_DEG, (2 * Math.atan(540 / 976.9) * 180) / Math.PI);
  assert.equal(Z_LEVELS.length, 12);
  assert.equal(Z_LEVELS[0], 0.2);
  assert.equal(Z_LEVELS[11], 3.2);
  assert.deepEqual([VIS_MIN, OCC_MARGIN, DRAW_EVERY], [0.5, 0.01, 5]);
  for (const c of FIX.cases) {                       // math.radians, bit for bit
    assert.equal(rad(c.yaw_deg), c.yaw);
    assert.equal(rad(c.pitch_deg), c.pitch);
    assert.equal(rad(c.roll_deg), c.roll);
  }
});

test('camMatrix equals croprule.cam_matrix', () => {
  assert.equal(FIX.cases.length, 200);
  for (const c of [...FIX.cases, ...FIX.behind]) {
    const R = camMatrix(c.yaw, c.pitch, c.roll);
    assert.equal(R.length, 9);
    R.forEach((v, i) => assert.ok(Math.abs(v - c.rot[i]) <= 1e-12, `row-major entry ${i}: ${v} vs ${c.rot[i]}`));
  }
});

test('projectPoint: pinhole 976.9 / 960 / 540, null at or behind 0.05 m', () => {
  const R = camMatrix(0, 0, 0);                      // looking along +x: right is -y, down is -z
  assert.deepEqual(projectPoint(R, [0, 0, 0], [5, 0, 0]), [960, 540]);
  const [u, v] = projectPoint(R, [0, 0, 0], [5, -1, 0.5]);
  assert.ok(Math.abs(u - (960 + 976.9 / 5)) < 1e-9 && Math.abs(v - (540 - 976.9 * 0.1)) < 1e-9);
  assert.equal(projectPoint(R, [0, 0, 0], [0.05, 0, 0]), null);
  assert.equal(projectPoint(R, [0, 0, 0], [-3, 0, 0]), null);
  assert.notEqual(projectPoint(R, [1, 2, 3], [1.06, 2, 3]), null);
});

test('silhouettePoints follows croprule.silhouette_points (12 levels over 0.20..3.20 m)', () => {
  assert.equal(FIX.coverage.near_tie_edge, 0, 'no fixture edge lies near a rounding tie');
  for (const c of FIX.cases) {
    const sp = silhouettePoints(c.corners, c.center, c.cam, camMatrix(c.yaw, c.pitch, c.roll));
    assert.ok(sp, 'in front of the camera');
    assert.equal(sp.L.length, 12);
    assert.ok(maxAbs(sp.L, c.left) < 1e-6 && maxAbs(sp.R, c.right) < 1e-6);
    assert.deepEqual(windowOf(sp.L, sp.R), c.window);
  }
  assert.ok(FIX.behind.length >= 10);
  for (const c of FIX.behind) assert.equal(silhouettePoints(c.corners, c.center, c.cam, camMatrix(c.yaw, c.pitch, c.roll)), null);
  assert.equal(FIX.silhouette_ties.length, 2);
  for (const c of FIX.silhouette_ties) {             // two corners at the same extreme bearing: the first is taken
    const a = c.angles;
    assert.ok(a.filter((x) => x === Math.max(...a)).length === 2 || a.filter((x) => x === Math.min(...a)).length === 2);
    const sp = silhouettePoints(c.corners, c.center, c.cam, camMatrix(c.yaw, c.pitch, c.roll));
    assert.ok(maxAbs(sp.L, c.left) < 1e-6 && maxAbs(sp.R, c.right) < 1e-6, c.name);
    assert.deepEqual(windowOf(sp.L, sp.R), c.window, c.name);
  }
});

test("windowOf equals real_frames' rounded window on 200 seeded cases", () => {
  const cov = FIX.coverage;                          // the fixture reaches every branch of the window rule
  for (const k of ['x0_negative', 'x1_past_frame', 'y0_clamped_top', 'y1_clamped_bottom', 'tall_window_Hc_gt_H', 'margin_min_48px']) {
    assert.ok(cov[k] > 0, k);
  }
  for (const c of FIX.cases) {
    assert.deepEqual(windowOf(c.left, c.right), c.window);
    assert.deepEqual(windowOf(c.left2, c.right2), c.window);
  }
});

test('edges round half to even as np.round(x, 2) and windows as Python round()', () => {
  for (const c of [...FIX.cases, ...FIX.ties]) {
    for (const [raw, want] of [[c.left, c.left2], [c.right, c.right2]]) {
      raw.flat().forEach((v, i) => assert.ok(Object.is(roundEdge(v), want.flat()[i]), `np.round(${v}, 2)`));
    }
  }
  assert.equal(FIX.ties.length, 5);
  for (const t of FIX.ties) assert.deepEqual(windowOf(t.left, t.right), t.window, t.name);
  assert.deepEqual([pyRound(2.5), pyRound(3.5), pyRound(-2.5), pyRound(-3.5), pyRound(0.49999999999999994)], [2, 4, -2, -4, 0]);
  assert.ok(Object.is(pyRound(-0.5), 0) && Object.is(pyRound(-0.2), 0));
  assert.deepEqual([roundEdge(0.125), roundEdge(0.375), roundEdge(-0.125)], [0.12, 0.38, -0.12]);
  const w = windowOf(Array.from({ length: 12 }, (_, i) => [-40.3, 300 + i]), Array.from({ length: 12 }, (_, i) => [-20.1, 300 + i]));
  assert.ok(w[0] < 0, 'x0 is not clamped');
});

// a 6 x 4 frame, written top row first here: the target (id 7) has its prism at depth 5 m on u 1..4, v 0..2
function shareBuffers() {
  const W = 6, H = 4, own = 8, slab = 4, occA = 21, occB = 22;
  const prism = [[0, 5, 5, 5, 5, 0], [0, 5, 5, 5, 5, 0], [0, 5, 5, 5, 5, 0], [0, 0, 0, 0, 0, 0]];
  const inst = [[occB, own, slab, occA, occB, occB], [occB, own, 0, occA, occB, occB], [occB, own, own, own, own, occB], [occB, occB, occB, occB, occB, occB]];
  const depth = [[1, 4.0, 3.0, 4.995, 4.98, 1], [1, 5, 2.0, 6.0, 4.98, 1], [1, 5, 5, 5, 5, 1], [1, 1, 1, 1, 1, 1]];
  const top = (rows, T) => T.from(rows.flat());
  const bottom = (rows, T) => T.from([...rows].reverse().flat());
  return {
    topDown: { inst: top(inst, Uint16Array), depth: top(depth, Float32Array), prism: top(prism, Float32Array), width: W, height: H, bottomUp: false },
    webgl: { inst: bottom(inst, Uint16Array), depth: bottom(depth, Float32Array), prism: bottom(prism, Float32Array), width: W, height: H },
  };
}

test('visibleShare counts the sim_render way', () => {
  const { topDown, webgl } = shareBuffers();
  const slabs = new Set([3]);
  // own parts in front, the slab in front, an occluder 0.005 m nearer and others behind are visible; 0.02 m nearer is not
  assert.deepEqual(visibleShare(webgl, 7, [0, 0, 6, 4], slabs), { solo: 12, vis: 10, share: 10 / 12 });
  assert.deepEqual(visibleShare(topDown, 7, [0, 0, 6, 4], slabs), { solo: 12, vis: 10, share: 10 / 12 });
  assert.deepEqual(visibleShare(webgl, 7, [-2, 1, 4, 9], slabs), { solo: 6, vis: 6, share: 1 });     // window part in the frame
  assert.deepEqual(visibleShare(webgl, 7, [3, 0, 6, 2], slabs), { solo: 4, vis: 2, share: 0.5 });
  assert.deepEqual(visibleShare(webgl, 7, [0, 0, 6, 4], slabs, 0.001), { solo: 12, vis: 9, share: 9 / 12 });
  assert.deepEqual(visibleShare(webgl, 7, [0, 0, 6, 4], new Set()), { solo: 12, vis: 9, share: 9 / 12 });   // slab counted
  assert.deepEqual(visibleShare(webgl, 7, [10, 10, 20, 20], slabs), { solo: 0, vis: 0, share: 0 });
});

test('toThreeCamera: crop-rule pose to three.js, roll about the optical axis', () => {
  const s = Math.SQRT1_2;
  const t = toThreeCamera({ x: 1, y: 2, z: 3, yaw_deg: 0, pitch_deg: 0, roll_deg: 0 });
  assert.deepEqual(t.position, [1, 3, -2]);
  const q0 = t.quaternion;
  assert.ok(Math.abs(Math.abs(q0[1]) - s) < 1e-12 && Math.abs(Math.abs(q0[3]) - s) < 1e-12 && Math.sign(q0[1]) !== Math.sign(q0[3]));
  const rot = (q, v) => {                                // v rotated by the unit quaternion q = [x, y, z, w]
    const [x, y, z, w] = q, [a, b, c] = v;
    const ix = w * a + y * c - z * b, iy = w * b + z * a - x * c, iz = w * c + x * b - y * a, iw = -x * a - y * b - z * c;
    return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
  };
  const rng = mulberry32(5);
  for (let i = 0; i < 60; i++) {
    const pose = { x: 40 * rng() - 20, y: 40 * rng() - 20, z: 10 * rng(), yaw_deg: 360 * rng() - 180,
      pitch_deg: 90 * rng() - 30, roll_deg: 20 * rng() - 10 };
    const C = [pose.x, pose.y, pose.z], R = poseMatrix(pose), cam = toThreeCamera(pose);
    assert.ok(Math.abs(Math.hypot(...cam.quaternion) - 1) < 1e-12);
    for (let j = 0; j < 5; j++) {                        // points in front: projected both ways
      const Xc = [6 * rng() - 3, 4 * rng() - 2, 1 + 20 * rng()];
      const X = [0, 1, 2].map((k) => C[k] + R[k] * Xc[0] + R[3 + k] * Xc[1] + R[6 + k] * Xc[2]);
      const [u, v] = projectPoint(R, C, X);
      const d = [X[0] - C[0], X[2] - C[2], -X[1] + C[1]];
      const p = rot([-cam.quaternion[0], -cam.quaternion[1], -cam.quaternion[2], cam.quaternion[3]], d);
      assert.ok(Math.abs(CX + (FX * p[0]) / -p[2] - u) < 1e-6 && Math.abs(CY - (FY * p[1]) / -p[2] - v) < 1e-6);
    }
    // without roll, the page's own vehicle camera: Euler YXZ (pitch up = -pitch nose down, yaw - 90 deg, 0)
    const flat = toThreeCamera({ ...pose, roll_deg: 0 }).quaternion;
    const ex = -rad(pose.pitch_deg) / 2, ey = (rad(pose.yaw_deg) - Math.PI / 2) / 2;
    const e = [Math.sin(ex) * Math.cos(ey), Math.cos(ex) * Math.sin(ey), -Math.sin(ex) * Math.sin(ey), Math.cos(ex) * Math.cos(ey)];
    assert.ok(Math.abs(Math.abs(e.reduce((sum, v, k) => sum + v * flat[k], 0)) - 1) < 1e-12);
  }
});

test('samplers respect the frozen statistics', () => {
  const n = 2000;
  const target = { center: [10, 5], corners: obbCorners({ cx: 10, cy: 5, ux: 1, uy: 0, a: 0.3, b: 0.3 }) };
  const storey = { floor_top: 3.6 };
  let rng = mulberry32(20261130);
  const tp = Array.from({ length: n }, () => sampleTargetPose(rng, target, storey, () => true));
  for (const p of tp) {
    assert.ok(p && p.h >= 1.30 && p.h <= 1.55 && Math.abs(p.z - (3.6 + p.h)) < 1e-12);
    assert.ok(p.pitch_deg >= -6 && p.pitch_deg <= 12 && p.roll_deg >= -5 && p.roll_deg <= 5);
    const d = Math.hypot(p.x - 10, p.y - 5);
    assert.ok(d >= 1.5 && d <= 9);
    assert.ok(Math.abs(wrap180(p.yaw_deg - bearingDeg(p.x, p.y, 10, 5))) <= 15 + 1e-9);
  }
  checkStats('height', tp.map((p) => p.h), 1.425, 0.25 / Math.sqrt(12));
  checkStats('pitch', tp.map((p) => p.pitch_deg), 3, 3);
  checkStats('roll', tp.map((p) => p.roll_deg), 0, 1.5);
  checkStats('distance', tp.map((p) => Math.hypot(p.x - 10, p.y - 5)), 5.25, 7.5 / Math.sqrt(12));
  checkStats('heading', tp.map((p) => wrap180(p.yaw_deg - bearingDeg(p.x, p.y, 10, 5))), 0, 6);

  const bounds = { min: [0, 0, -3], max: [40, 20, 12] };
  const free = (x, y) => !(x > 10 && x < 20);
  rng = mulberry32(7);
  const wp = Array.from({ length: n }, () => sampleWalkPose(rng, { floor_top: 0.6 }, bounds, free));
  for (const p of wp) {
    assert.ok(p.x >= 0 && p.x <= 40 && p.y >= 0 && p.y <= 20 && free(p.x, p.y));
    assert.ok(p.h >= 1.30 && p.h <= 1.55 && Math.abs(p.z - (0.6 + p.h)) < 1e-12);
    assert.ok(p.pitch_deg >= -6 && p.pitch_deg <= 12 && p.roll_deg >= -5 && p.roll_deg <= 5);
    assert.ok(p.yaw_deg >= -180 && p.yaw_deg < 180);
  }
  checkStats('walk height', wp.map((p) => p.h), 1.425, 0.25 / Math.sqrt(12));
  checkStats('walk pitch', wp.map((p) => p.pitch_deg), 3, 3);
  checkStats('walk roll', wp.map((p) => p.roll_deg), 0, 1.5);

  rng = mulberry32(11);
  const dp = Array.from({ length: n }, () => sampleDronePose(rng, bounds, 12, () => true));
  const outside = [], above = [];
  for (const p of dp) {
    assert.ok(p.pitch_deg >= 0 && p.pitch_deg <= 60 && p.roll_deg === 0 && p.h === null);
    const gap = Math.hypot(Math.max(0 - p.x, 0, p.x - 40), Math.max(0 - p.y, 0, p.y - 20));
    if (gap > 0) {
      assert.ok(gap >= 3 - 1e-9 && gap <= 15 + 1e-9 && p.z - 12 >= 2 && p.z - 12 <= 12);
      outside.push(p);
    } else {
      assert.ok(p.z - 12 >= 3 && p.z - 12 <= 8);
      above.push(p);
    }
  }
  assert.ok(Math.abs(outside.length - n / 2) <= 4 * Math.sqrt(n / 4), `${outside.length} outside of ${n}`);
  checkStats('drone gap', outside.map((p) => Math.hypot(Math.max(-p.x, 0, p.x - 40), Math.max(-p.y, 0, p.y - 20))), 9, 12 / Math.sqrt(12));
  checkStats('drone height outside', outside.map((p) => p.z - 12), 7, 10 / Math.sqrt(12));
  checkStats('drone height above', above.map((p) => p.z - 12), 5.5, 5 / Math.sqrt(12));
  checkStats('drone gimbal', dp.map((p) => p.pitch_deg), 30, 60 / Math.sqrt(12));
  checkStats('drone heading', dp.map((p) => wrap180(p.yaw_deg - bearingDeg(p.x, p.y, 20, 10))), 0, 20);
});

test('samplers honour the free tests and the try limits', () => {
  const target = { center: [0, 0], corners: obbCorners({ cx: 0, cy: 0, ux: 0, uy: 1, a: 0.4, b: 0.2 }) };
  let calls = 0;
  assert.equal(sampleTargetPose(mulberry32(1), target, { floor_top: 0 }, () => { calls++; return false; }), null);
  assert.equal(calls, 400);
  const east = sampleTargetPose(mulberry32(2), target, { floor_top: 0 }, (x) => x > 0);
  assert.ok(east && east.x > 0);
  const a = sampleTargetPose(mulberry32(3), target, { floor_top: 0 }, () => true);
  assert.deepEqual(sampleTargetPose(mulberry32(3), target, { floor_top: 0 }, () => true), a);
  assert.throws(() => sampleWalkPose(mulberry32(4), { floor_top: 0 }, { min: [0, 0], max: [5, 5] }, () => false));
  // a sampler that runs out of tries throws a PoseError (the generator leaves that frame out; any other error stops it)
  assert.throws(() => sampleWalkPose(mulberry32(4), { floor_top: 0 }, { min: [0, 0], max: [5, 5] }, () => false), PoseError);
  assert.throws(() => sampleDronePose(mulberry32(5), { min: [0, 0], max: [10, 10] }, 3, () => false), PoseError);
  assert.ok(new PoseError('x') instanceof Error);
  assert.equal(new PoseError('x').name, 'PoseError');
  const seen = [];
  const dp = sampleDronePose(mulberry32(5), { min: [0, 0], max: [10, 10] }, 3, (x, y, z) => { seen.push(z); return seen.length > 3; });
  assert.equal(seen.length, 4);
  assert.equal(dp.z, seen[3]);
});

test('pickTargetPose gives up after its tries', async () => {
  const targets = Array.from({ length: 7 }, (_, i) => ({ id: i, center: [3 * i, 0],
    corners: obbCorners({ cx: 3 * i, cy: 0, ux: 1, uy: 0, a: 0.2, b: 0.2 }) }));
  const opts = { cameraStorey: { floor_top: 0 }, isFree: () => true };
  const seen = [];
  const never = async (pose, t) => { seen.push(t.id); return 0; };
  assert.equal(await pickTargetPose(mulberry32(1), targets, never, opts), null);
  assert.equal(seen.length, 5 * 30);
  assert.deepEqual([...new Set(seen)], [0, 1, 2, 3, 4]);
  assert.ok(seen.every((id, i) => id === Math.floor(i / 30)));
  seen.length = 0;
  assert.equal(await pickTargetPose(mulberry32(1), targets.slice(0, 3), never, opts), null);
  assert.equal(seen.length, 90);
  seen.length = 0;
  assert.equal(await pickTargetPose(mulberry32(1), targets, never, { ...opts, maxTargets: 2, maxTries: 3 }), null);
  assert.equal(seen.length, 6);
  let calls = 0;                                    // the first pose at or above 0.5 is kept
  const r = await pickTargetPose(mulberry32(2), targets, async () => (++calls > 40 ? 0.5 : 0.49), opts);
  assert.equal(calls, 41);
  assert.equal(r.target, targets[1]);
  assert.equal(r.share, 0.5);
  assert.ok(r.pose && Number.isFinite(r.pose.x));
  calls = 0;                                        // a target with no free spot is skipped without a render
  assert.equal(await pickTargetPose(mulberry32(3), targets, async () => { calls++; return 1; }, { ...opts, isFree: () => false }), null);
  assert.equal(calls, 0);
});

const PLAN_CONFIG = {
  version: 1, scene: '68e8e7ff5377dbdf', chosen: [2, 5], list: 'realistic', seed: 7, estimateBytes: 0,
  combinations: [['concrete', 'stripping', 'formwork_cast', 'starter_bars']], framesPerCombination: 50,
  modeShares: { target: 0.6, walk: 0.3, drone: 0.1 },
};

test('framePlan is exact and deterministic', () => {
  const plan = framePlan(PLAN_CONFIG);
  assert.equal(plan.length, 50);
  const count = (m) => plan.filter((p) => p.mode === m).length;
  assert.deepEqual([count('target'), count('walk'), count('drone')], [30, 15, 5]);
  assert.deepEqual(plan.map((p) => p.frame), Array.from({ length: 50 }, (_, i) => i));
  assert.ok(plan.every((p) => p.combo === 0 && p.draw === Math.floor(p.frame / 5)));
  assert.deepEqual([...new Set(plan.map((p) => p.draw))], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  assert.deepEqual(framePlan(PLAN_CONFIG), plan);
  assert.notDeepEqual(framePlan({ ...PLAN_CONFIG, seed: 8 }).map((p) => p.mode), plan.map((p) => p.mode));
  for (const p of plan) assert.ok(p.mode === 'drone' ? p.cameraStorey === null : [2, 3, 4, 5].includes(p.cameraStorey));
  const spread = (ps) => { const c = [2, 3, 4, 5].map((k) => ps.filter((p) => p.cameraStorey === k).length); return Math.max(...c) - Math.min(...c); };
  assert.ok(spread(plan.filter((p) => p.mode === 'target')) <= 1 && spread(plan.filter((p) => p.mode === 'walk')) <= 1);
  assert.ok(spread(plan.filter((p) => p.mode !== 'drone')) <= 1);
});

test('framePlan: camera storeys are chosen, non-empty and floor cast; the rounding remainder goes to walk', () => {
  // the storeys below the range are fixed concrete: the lowest chosen floor is cast
  assert.deepEqual(cameraStoreys(['concrete', 'stripping', 'formwork_cast', 'starter_bars'], 2), [2, 3, 4, 5]);
  assert.deepEqual(cameraStoreys(['concrete', 'empty', 'empty', 'empty'], 3), [3]);              // rules list
  assert.deepEqual(cameraStoreys(['concrete', 'formwork_open', 'starter_bars', 'empty'], 0), [0, 1]);   // no floor
  assert.deepEqual(cameraStoreys(['concrete_open', 'erection'], 1), [1]);
  const plan = framePlan({ ...PLAN_CONFIG, chosen: [1, 4], framesPerCombination: 7, combinations: [
    ['concrete', 'formwork_open', 'empty', 'empty'], ['concrete', 'erection', 'empty', 'empty'],
    ['stripping', 'formwork_cast', 'starter_bars', 'empty'], ['concrete', 'empty', 'empty', 'empty']] });
  assert.equal(plan.length, 28);
  assert.deepEqual(plan.map((p) => p.combo), [0, 1, 2, 3].flatMap((c) => Array(7).fill(c)));
  for (let c = 0; c < 4; c++) {
    const ps = plan.filter((p) => p.combo === c);
    const count = (m) => ps.filter((p) => p.mode === m).length;
    assert.deepEqual([count('target'), count('walk'), count('drone')], [4, 2, 1]);     // round(4.2), 7 - 4 - 1, round(0.7)
    const cams = new Set(ps.filter((p) => p.mode !== 'drone').map((p) => p.cameraStorey));
    assert.deepEqual([...cams].sort(), [[1, 2], [1, 2], [1, 2, 3], [1]][c]);
  }
  assert.throws(() => framePlan({ ...PLAN_CONFIG, modeShares: { target: 0.6, walk: 0.2, drone: 0.1 } }));
  assert.throws(() => framePlan({ ...PLAN_CONFIG, framesPerCombination: 0 }));
  assert.throws(() => framePlan({ ...PLAN_CONFIG, combinations: [['concrete', 'stripping']] }));
  assert.throws(() => framePlan({ ...PLAN_CONFIG, combinations: [] }));
});

test('drawSettings stays in its ranges and is deterministic', () => {
  const rng = mulberry32(99);
  for (let i = 0; i < 500; i++) {
    const s = drawSettings(rng);
    assert.ok(s.sunElevation >= 15 && s.sunElevation <= 75 && s.sunAzimuth >= 0 && s.sunAzimuth < 360);
    assert.ok(s.exposure >= 0.9 * 2 ** -0.3 && s.exposure <= 0.9 * 2 ** 0.3);
    assert.ok(s.clutterDensity >= 0.6 && s.clutterDensity <= 3.0);
    for (const k of ['clutterSeed', 'geometrySeed', 'plywoodSeed']) assert.ok(Number.isInteger(s[k]) && s[k] >= 0 && s[k] < 2 ** 32);
    const m = s.mixed;
    assert.ok(m.share >= 0.1 && m.share <= 0.9 && m.frontDir >= 0 && m.frontDir < 2 * Math.PI);
    assert.ok(m.halfShare >= 0.1 && m.halfShare <= 0.2 && Number.isInteger(m.frontSeed) && m.frontSeed >= 0 && m.frontSeed < 2 ** 32);
  }
  assert.deepEqual(drawSettings(mulberry32(3)), drawSettings(mulberry32(3)));
  assert.notDeepEqual(drawSettings(mulberry32(3)), drawSettings(mulberry32(4)));
});

test('seedOf and rngOf give stable, distinct streams', () => {
  assert.equal(seedOf(7, 'pose', 0, 3), seedOf(7, 'pose', 0, 3));
  assert.notEqual(seedOf(7, 'pose', 0, 3), seedOf(7, 'pose', 0, 4));
  assert.notEqual(seedOf(7, 'pose', 0, 3), seedOf(7, 'draw', 0, 3));
  assert.notEqual(seedOf(7, 'pose', 0, 3), seedOf(8, 'pose', 0, 3));
  assert.ok(Number.isInteger(seedOf(7)) && seedOf(7) >= 0 && seedOf(7) < 2 ** 32);
  const a = rngOf(7, 'pose', 1, 2), b = rngOf(7, 'pose', 1, 2);
  assert.deepEqual([a(), a(), a()], [b(), b(), b()]);
});

test('obbCorners gives the plan rectangle of an obb', () => {
  const c = obbCorners({ cx: 1, cy: 2, ux: 0, uy: 1, a: 0.5, b: 0.25 });
  assert.equal(c.length, 4);
  const want = [[1.25, 1.5], [1.25, 2.5], [0.75, 2.5], [0.75, 1.5]];
  c.forEach((p, i) => assert.ok(Math.abs(p[0] - want[i][0]) < 1e-12 && Math.abs(p[1] - want[i][1]) < 1e-12, JSON.stringify(c)));
});

test('cameraOf defaults to the frozen numbers', () => {
  assert.deepEqual({ ...DEFAULT_CAMERA }, { width: 1920, height: 1080, fx: 976.9, fy: 976.9, cx: 960, cy: 540 });
  assert.ok(Object.isFrozen(DEFAULT_CAMERA));
  const d = cameraOf();
  assert.deepEqual({ ...d }, { ...DEFAULT_CAMERA });
  assert.ok(Object.isFrozen(d));
  assert.deepEqual({ ...cameraOf({ fx: 976.0772588472522, fy: 986.3235067609775 }) },
    { width: 1920, height: 1080, fx: 976.0772588472522, fy: 986.3235067609775, cx: 960, cy: 540 });
  assert.throws(() => cameraOf({ fx: 0 }), /fx/);
  assert.throws(() => cameraOf({ fy: NaN }), /fy/);
  assert.throws(() => cameraOf({ cx: Infinity }), /cx/);
  assert.throws(() => cameraOf({ width: -1 }), /width/);
});

test('projectPoint with fx != fy and cx, cy off centre', () => {
  const cam = cameraOf({ fx: 976.0773, fy: 986.3235, cx: 950, cy: 548 });
  const R = camMatrix(0, 0, 0);
  const [u, v] = projectPoint(R, [0, 0, 0], [5, -1, 0.5], cam);
  assert.ok(Math.abs(u - (950 + 976.0773 / 5)) < 1e-9 && Math.abs(v - (548 - 986.3235 * 0.1)) < 1e-9);
  assert.deepEqual(projectPoint(R, [0, 0, 0], [5, 0, 0], cam), [950, 548]);
  assert.deepEqual(projectPoint(R, [0, 0, 0], [5, 0, 0]), [960, 540]);        // default unchanged
});

test('windowOf uses the camera height', () => {
  const L = [[100, 300], [100, 700]], R = [[400, 300], [400, 700]];
  assert.deepEqual(windowOf(L, R), windowOf(L, R, DEFAULT_CAMERA));
  const tall = cameraOf({ height: 2160, cy: 1080 });
  const a = windowOf(L, R, tall);
  assert.notDeepEqual(a, windowOf(L, R));
});

test('projection matrix agrees with projectPoint', () => {
  const cam = cameraOf({ fx: 976.0772588472522, fy: 986.3235067609775, cx: 950, cy: 548 });
  const near = 0.05, far = 4000;
  const P = projectionElements(cam, near, far);
  assert.equal(P.length, 16);
  assert.deepEqual([P[1], P[3], P[4], P[7], P[8], P[9], P[12], P[13], P[15]], [0, 0, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(P[10], -(far + near) / (far - near));
  assert.equal(P[11], -2 * far * near / (far - near));
  assert.equal(P[14], -1);
  assert.equal(P[0], 2 * cam.fx / cam.width);
  assert.equal(P[2], 1 - 2 * cam.cx / cam.width);
  assert.equal(P[5], 2 * cam.fy / cam.height);
  assert.equal(P[6], 2 * cam.cy / cam.height - 1);
  const rng = mulberry32(7);
  const C = [1, 2, 3], R = camMatrix(rad(40), rad(5), rad(2));
  let n = 0;
  while (n < 20) {
    const X = [C[0] + (rng() - 0.5) * 30, C[1] + (rng() - 0.5) * 30, C[2] + (rng() - 0.5) * 8];
    const uv = projectPoint(R, C, X, cam);
    if (!uv) continue;
    n++;
    const dx = X[0] - C[0], dy = X[1] - C[1], dz = X[2] - C[2];
    const zc = R[6] * dx + R[7] * dy + R[8] * dz;
    // three.js view space: x right, y up, looking down -z
    const v = [R[0] * dx + R[1] * dy + R[2] * dz, -(R[3] * dx + R[4] * dy + R[5] * dz), -zc];
    const clip = [0, 4, 8, 12].map((r) => P[r] * v[0] + P[r + 1] * v[1] + P[r + 2] * v[2] + P[r + 3]);
    const ndcX = clip[0] / clip[3], ndcY = clip[1] / clip[3];
    const u2 = ((ndcX + 1) / 2) * cam.width, v2 = ((1 - ndcY) / 2) * cam.height;
    assert.ok(Math.abs(u2 - uv[0]) < 1e-6 && Math.abs(v2 - uv[1]) < 1e-6, `${u2},${v2} vs ${uv}`);
  }
});
