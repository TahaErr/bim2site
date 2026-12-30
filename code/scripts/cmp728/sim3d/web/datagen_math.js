// datagen_math.js -- CMP 728 3D simulator, data generation: the pure part (DATAGEN_DESIGN.md §4, §8; DATAGEN_PLAN.md
// Task 7). The frozen crop rule's camera and window (a port of scripts/cmp728/croprule.py), the visible share
// (sim_render.visibility's rule), the pose samplers (sim_render.sample_camera's statistics), the frame plan and the
// scene-draw settings. No three.js and no DOM: node tests it (datagen_math.test.mjs); datagen_render.js and datagen.js
// use it in the page.
//
// Conventions (croprule.py, CONTRACT.md):
// - A pose is {x, y, z, h, yaw_deg, pitch_deg, roll_deg}: the camera centre in plan metres (scene frame, z up) and
//   its world z; h its height above the camera storey's walking surface (null for a drone pose); yaw counter-clockwise
//   from +x, +pitch = nose down and roll about the optical axis, all three in DEGREES (the crop rule's convention;
//   vehicles.js uses +pitch = up).
// - camMatrix takes RADIANS, as croprule.cam_matrix; rad() is Python's math.radians bit for bit, so a pose read back
//   from meta.json gives the same matrix in Python.
// - The camera: 1920 x 1080 pinhole, fx = fy = 976.9, cx = 960, cy = 540; pixel u right, v down; a window is
//   [x0, y0, x1, y1), as croprule.window_of.
// - Pixel buffers (visibleShare): row-major width x height, bottom row first (WebGL's readPixels order) unless the
//   buffers say bottomUp: false.
// - Random numbers come from stages.js mulberry32 streams, never from Math.random.

import { mulberry32, seedFor, uniform, SLAB_CAST } from './stages.js';

export const FRAME_W = 1920, FRAME_H = 1080;
export const FX = 976.9, FY = 976.9, CX = 960, CY = 540;
/** The default camera: 1920 x 1080, fx = fy = 976.9, centre (960, 540). A twin or replay frame passes its own (cameraOf). */
export const DEFAULT_CAMERA = Object.freeze({ width: 1920, height: 1080, fx: 976.9, fy: 976.9, cx: 960, cy: 540 });
/** A frozen camera from a partial one: missing keys take the defaults; a non-finite or non-positive value throws. */
export function cameraOf(c = {}) {
  const out = {};
  for (const k of Object.keys(DEFAULT_CAMERA)) {
    const v = c[k] === undefined || c[k] === null ? DEFAULT_CAMERA[k] : c[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || !(v > 0)) throw new RangeError(`camera ${k} must be a positive finite number, got ${v}`);
    out[k] = v;
  }
  return Object.freeze(out);
}
/**
 * The GL projection matrix of a camera as THREE.Matrix4.set takes it (row-major, number[16]): the pinhole's fx, fy, cx, cy
 * on a W x H image, so that NDC x -> u = (x + 1) / 2 W and NDC y -> v = (1 - y) / 2 H equal projectPoint's pixels.
 */
export function projectionElements(cam, near, far) {
  const { width: W, height: H, fx, fy, cx, cy } = cameraOf(cam);
  return [2 * fx / W, 0, 1 - 2 * cx / W, 0,
    0, 2 * fy / H, 2 * cy / H - 1, 0,
    0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
    0, 0, -1, 0];
}
/** The vertical field of view in degrees, 2 atan(540 / 976.9) = 57.8649 (16:9, so the horizontal one is 89 deg). */
export const FOV_DEG = (2 * Math.atan(CY / FY) * 180) / Math.PI;
/** croprule.silhouette_points: a sample with camera z <= 0.05 m counts as behind the camera. */
export const NEAR = 0.05;
/** croprule.Z_LEVELS, np.linspace(0.20, 3.20, 12) as numpy computes it: start + i * step, the last one exactly 3.20. */
export const Z_LEVELS = Object.freeze(Array.from({ length: 12 }, (_, i) => (i === 11 ? 3.2 : i * ((3.2 - 0.2) / 11) + 0.2)));
export const VIS_MIN = 0.5;            // a target pose is kept at a visible share of at least this (D7)
export const OCC_MARGIN = 0.01;        // m: an occluder must lie this much nearer than the prism (sim_render OCC_MARGIN)
export const DRAW_EVERY = 5;           // frames per scene draw
/** The frozen sampler's pose statistics (sim_render.sample_camera; DATAGEN_DESIGN.md §4). Degrees and metres. */
export const POSE = Object.freeze({
  height: [1.30, 1.55], pitch: { mean: 3, sd: 3, lo: -6, hi: 12 }, roll: { mean: 0, sd: 1.5, lo: -5, hi: 5 },
  distance: [1.5, 9.0], heading: { sd: 6, lim: 15 }, tries: 400,
});
/** Drone poses: half 3-15 m outside the plan box and 2-12 m above the top floor, half over it 3-8 m above the top floor. */
export const DRONE_POSE = Object.freeze({ out: [3, 15], outHeight: [2, 12], aboveHeight: [3, 8], gimbal: [0, 60],
  headingSd: 20, tries: 4000 });
export const WALK_TRIES = 4000;

const DEG2RAD = Math.PI / 180, RAD2DEG = 180 / Math.PI;
/** Degrees to radians, as Python's math.radians (x * (pi / 180)). */
export const rad = (d) => d * DEG2RAD;
/** Radians to degrees, as Python's math.degrees. */
export const deg = (r) => r * RAD2DEG;
/** An angle in degrees wrapped into [-180, 180). */
export const wrap180 = (a) => a - 360 * Math.floor((a + 180) / 360);

// ------------------------------------------------------------------------------------------------ rounding

// Round half to even, as numpy's rint (sign of zero included); x - floor(x) is exact for every double.
function rint(x) {
  const f = Math.floor(x), d = x - f;
  const r = d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1);
  return r === 0 && (x < 0 || Object.is(x, -0)) ? -0 : r;
}
/** Python's round(x) for a float: the nearest integer, halves to the even one (never -0). */
export const pyRound = (x) => rint(x) + 0;
/** np.round(x, 2) as numpy computes it, rint(x * 100) / 100 (real_frames.window_of_edges, EDGE_DECIMALS = 2). */
export const roundEdge = (x) => rint(x * 100) / 100;

// ------------------------------------------------------------------------------------------------ camera

/**
 * World-to-camera rotation of croprule.cam_matrix: radians, +pitch looks down. Returns the 3 x 3 matrix row-major,
 * rows right, down, forward (number[9]).
 */
export function camMatrix(yaw, pitch, roll) {
  const cp = Math.cos(pitch);
  const f = [Math.cos(yaw) * cp, Math.sin(yaw) * cp, -Math.sin(pitch)];
  let r = [f[1], -f[0], 0];                              // np.cross(fwd, [0, 0, 1])
  const n = Math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  r = n > 1e-9 ? [r[0] / n, r[1] / n, r[2] / n] : [1, 0, 0];
  const d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];   // np.cross(fwd, right)
  const cr = Math.cos(roll), sr = Math.sin(roll);
  return [cr * r[0] + sr * d[0], cr * r[1] + sr * d[1], cr * r[2] + sr * d[2],
    -sr * r[0] + cr * d[0], -sr * r[1] + cr * d[1], -sr * r[2] + cr * d[2],
    f[0], f[1], f[2]];
}

/** The camera matrix of a pose (its angles in degrees). */
export const poseMatrix = (pose) => camMatrix(rad(pose.yaw_deg), rad(pose.pitch_deg), rad(pose.roll_deg));

/**
 * Pixel [u, v] of the point X seen from a camera at C with rotation R (camMatrix), both in the scene frame (z up):
 * the pinhole 976.9 / 960 / 540 of croprule.Camera() (no distortion). null when the point's camera z is at most NEAR
 * (0.05 m, croprule's behind-the-camera limit).
 */
export function projectPoint(R, C, X, cam = DEFAULT_CAMERA) {
  const dx = X[0] - C[0], dy = X[1] - C[1], dz = X[2] - C[2];
  const z = R[6] * dx + R[7] * dy + R[8] * dz;
  if (!(z > NEAR)) return null;
  const x = R[0] * dx + R[1] * dy + R[2] * dz, y = R[3] * dx + R[4] * dy + R[5] * dz;
  return [cam.fx * (x / z) + cam.cx, cam.fy * (y / z) + cam.cy];
}

/**
 * Three.js camera of a crop-rule pose: position [x, z, -y] (three.js is y-up) and the quaternion [x, y, z, w] whose
 * camera looks along the pose's forward row, with its x along the right row and its y along -down, so the roll turns
 * the image about the optical axis exactly as croprule.cam_matrix does.
 */
export function toThreeCamera(pose) {
  const R = poseMatrix(pose);
  const three = (a, b, c) => [a, c, -b];                // scene (x, y, z) -> three.js (x, z, -y)
  const ax = three(R[0], R[1], R[2]), ay = three(-R[3], -R[4], -R[5]), az = three(-R[6], -R[7], -R[8]);
  // the rotation matrix with columns ax, ay, az as a quaternion (THREE.Quaternion.setFromRotationMatrix)
  const m11 = ax[0], m12 = ay[0], m13 = az[0], m21 = ax[1], m22 = ay[1], m23 = az[1], m31 = ax[2], m32 = ay[2], m33 = az[2];
  const tr = m11 + m22 + m33;
  let q;
  if (tr > 0) {
    const s = 0.5 / Math.sqrt(tr + 1);
    q = [(m32 - m23) * s, (m13 - m31) * s, (m21 - m12) * s, 0.25 / s];
  } else if (m11 > m22 && m11 > m33) {
    const s = 2 * Math.sqrt(1 + m11 - m22 - m33);
    q = [0.25 * s, (m12 + m21) / s, (m13 + m31) / s, (m32 - m23) / s];
  } else if (m22 > m33) {
    const s = 2 * Math.sqrt(1 + m22 - m11 - m33);
    q = [(m12 + m21) / s, 0.25 * s, (m23 + m32) / s, (m13 - m31) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m33 - m11 - m22);
    q = [(m13 + m31) / s, (m23 + m32) / s, 0.25 * s, (m21 - m12) / s];
  }
  return { position: [pose.x, pose.z, 0 - pose.y], quaternion: q };
}

// ------------------------------------------------------------------------------------------------ crop window

/** The plan corners of an obb {cx, cy, ux, uy, a, b}: (-a, -b), (a, -b), (a, b), (-a, b) in its (u, v) frame. */
export function obbCorners(o) {
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([s, t]) => [o.cx + s * o.a * o.ux - t * o.b * o.uy,
    o.cy + s * o.a * o.uy + t * o.b * o.ux]);
}

// croprule.silhouette_corners: indices (left, right) of the footprint corners with the extreme bearings from p
// (np.argmax / np.argmin: the first one on a tie)
function silhouetteCorners(p, corners, center) {
  const dcx = center[0] - p[0], dcy = center[1] - p[1];
  let iL = 0, iR = 0, hi = -Infinity, lo = Infinity;
  corners.forEach(([x, y], i) => {
    const qx = x - p[0], qy = y - p[1];
    const a = Math.atan2(dcx * qy - dcy * qx, qx * dcx + qy * dcy);
    if (a > hi) { hi = a; iL = i; }
    if (a < lo) { lo = a; iR = i; }
  });
  return [iL, iR];
}

/**
 * croprule.silhouette_points: the left and right silhouette edges {L, R} (12 [u, v] each, at Z_LEVELS above the
 * walking surface) of the prism over a plan footprint (corners [[x, y], ...], centre [x, y]), seen from camXYZ = [x, y,
 * height above the same walking surface] with rotation R (camMatrix). null if any sample is behind the camera.
 */
export function silhouettePoints(corners, center, camXYZ, R, cam = DEFAULT_CAMERA) {
  const out = [];
  for (const i of silhouetteCorners(camXYZ, corners, center)) {
    const edge = [];
    for (const z of Z_LEVELS) {
      const uv = projectPoint(R, camXYZ, [corners[i][0], corners[i][1], z], cam);
      if (!uv) return null;
      edge.push(uv);
    }
    out.push(edge);
  }
  return { L: out[0], R: out[1] };
}

const MARGIN_W = 1.0, MARGIN_W_MIN = 48.0, MARGIN_V = 0.08, MARGIN_V_MIN = 48.0;   // croprule (w6_zoom P)

/**
 * The P0 crop window [x0, y0, x1, y1) of silhouette edges L and R ([[u, v], ...] each), as the real crops get it
 * (real_frames.window_of_edges): the edges rounded with np.round(..., 2), then croprule.natural_window and
 * fixed_window with Python's round. x0 and x1 are not clamped; y0 is moved into the frame when the window fits.
 */
export function windowOf(L, R, cam = DEFAULT_CAMERA) {
  const FRAME_H = cam.height;
  const l = L.map(([u, v]) => [roundEdge(u), roundEdge(v)]), r = R.map(([u, v]) => [roundEdge(u), roundEdge(v)]);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;          // item_box
  for (const [u, v] of l.concat(r)) {
    x0 = Math.min(x0, u); x1 = Math.max(x1, u);
    y0 = Math.min(y0, v); y1 = Math.max(y1, v);
  }
  const m = l.length >> 1, dx = r[m][0] - l[m][0], dy = r[m][1] - l[m][1];
  const wMid = Math.sqrt(dx * dx + dy * dy);
  const mx = Math.max(MARGIN_W * wMid, MARGIN_W_MIN);                       // natural_window
  const yc0 = Math.max(y0, 0), yc1 = Math.min(y1, FRAME_H - 1);
  const my = Math.max(MARGIN_V * Math.max(yc1 - yc0, 1), MARGIN_V_MIN);
  const top = Math.max(yc0 - my, 0), bot = Math.min(yc1 + my, FRAME_H);
  const k = Math.ceil(Math.max(((x1 - x0) + 2 * mx) / 3, (bot - top) / 4));  // fixed_window, aspect 3:4
  const Wc = 3 * k, Hc = 4 * k;
  const wx0 = pyRound(0.5 * (x0 + x1) - Wc / 2);
  const wy0 = pyRound(0.5 * (top + bot) - Hc / 2);
  const y = Hc <= FRAME_H ? Math.min(Math.max(wy0, 0), FRAME_H - Hc) : Math.min(Math.max(wy0, FRAME_H - Hc), 0);
  return [wx0, y, wx0 + Wc, y + Hc];
}

// ------------------------------------------------------------------------------------------------ visible share

const NO_IDS = new Set();

/**
 * The target's visible share in a window, sim_render.visibility's rule. buffers: {inst (id + 1, 0 none), depth (m
 * along the optical axis), prism (the target's BIM prism drawn alone: its depth, 0 where it is not drawn), width,
 * height, bottomUp = true}. Counts the prism pixels (prism > 0) of win ∩ frame; such a pixel is hidden iff the scene's
 * nearest surface there belongs to another instance (inst not targetId + 1 and not 0), not one of `ignore` (element
 * ids that never occlude: the slabs), and lies more than `margin` nearer (depth < prism - margin).
 * Returns {solo, vis, share} (share 0 when solo is 0, as sim_render).
 */
export function visibleShare(buffers, targetId, win, ignore = NO_IDS, margin = OCC_MARGIN) {
  const { inst, depth, prism, width: W, height: H, bottomUp = true } = buffers;
  const skip = ignore || NO_IDS, own = targetId + 1;
  const u0 = Math.max(0, win[0]), u1 = Math.min(W, win[2]), v0 = Math.max(0, win[1]), v1 = Math.min(H, win[3]);
  let solo = 0, hidden = 0;
  for (let v = v0; v < v1; v++) {
    const row = (bottomUp ? H - 1 - v : v) * W;
    for (let u = u0; u < u1; u++) {
      const i = row + u, p = prism[i];
      if (!(p > 0)) continue;
      solo++;
      const q = inst[i];
      if (q !== own && q !== 0 && !skip.has(q - 1) && depth[i] < p - margin) hidden++;
    }
  }
  const vis = solo - hidden;
  return { solo, vis, share: solo > 0 ? vis / solo : 0 };
}

// ------------------------------------------------------------------------------------------------ pose samplers

const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
// a normal draw by Box-Muller from two uniforms (no cached second value: one draw, two rng calls)
function normal(rng, mean, sd) {
  const u = 1 - rng(), v = rng();
  return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
// height above the walking surface, pitch and roll of the frozen sampler, drawn in its order
function attitude(rng) {
  const P = POSE;
  return { h: uniform(rng, P.height[0], P.height[1]),
    pitch_deg: clip(normal(rng, P.pitch.mean, P.pitch.sd), P.pitch.lo, P.pitch.hi),
    roll_deg: clip(normal(rng, P.roll.mean, P.roll.sd), P.roll.lo, P.roll.hi) };
}

/**
 * A target-centred pose (sim_render.sample_camera): 1.5-9 m from target.center at a uniform bearing, at a spot where
 * isFree(x, y) holds (on the floor, outside openings, >= 0.5 m from every element footprint: the caller's test),
 * heading at the target + N(0, 6) deg clipped to +-15, height U(1.30, 1.55) m above cameraStorey.floor_top, pitch N(3, 3)
 * deg clipped to [-6, 12], roll N(0, 1.5) deg clipped to +-5. With target.corners (its footprint) the silhouette must
 * lie in front of the camera, as croprule's window needs. null after 400 tries.
 */
export function sampleTargetPose(rng, target, cameraStorey, isFree) {
  const P = POSE, [cx, cy] = target.center, floor = Number(cameraStorey.floor_top);
  for (let i = 0; i < P.tries; i++) {
    const d = uniform(rng, P.distance[0], P.distance[1]);
    const phi = uniform(rng, -Math.PI, Math.PI);
    const x = cx + d * Math.cos(phi), y = cy + d * Math.sin(phi);
    if (!isFree(x, y)) continue;
    const jitter = clip(normal(rng, 0, P.heading.sd), -P.heading.lim, P.heading.lim);
    const yaw_deg = wrap180(deg(Math.atan2(cy - y, cx - x)) + jitter);
    const { h, pitch_deg, roll_deg } = attitude(rng);
    const pose = { x, y, z: floor + h, h, yaw_deg, pitch_deg, roll_deg };
    if (target.corners && !silhouettePoints(target.corners, target.center, [x, y, h], poseMatrix(pose))) continue;
    return pose;
  }
  return null;
}

/**
 * A pose sampler ran out of tries (sampleWalkPose, sampleDronePose). The draws are seeded, so the same frame fails
 * the same way on every resume: the generator leaves such a frame out (datagen.js renderFrame) instead of stopping.
 */
export class PoseError extends Error {
  constructor(message) { super(message); this.name = 'PoseError'; }
}

/**
 * A walk pose on a storey: a uniform spot in the plan box bounds ({min: [x, y, ...], max: [x, y, ...]}) where
 * isFree(x, y) holds, a uniform heading, and the frozen sampler's height, pitch and roll. Throws a PoseError when no free spot
 * turns up in WALK_TRIES tries (a storey without free floor).
 */
export function sampleWalkPose(rng, storey, bounds, isFree) {
  const [x0, y0] = bounds.min, [x1, y1] = bounds.max, floor = Number(storey.floor_top);
  for (let i = 0; i < WALK_TRIES; i++) {
    const x = uniform(rng, x0, x1), y = uniform(rng, y0, y1);
    if (!isFree(x, y)) continue;
    const yaw_deg = uniform(rng, -180, 180);
    const { h, pitch_deg, roll_deg } = attitude(rng);
    return { x, y, z: floor + h, h, yaw_deg, pitch_deg, roll_deg };
  }
  throw new PoseError(`no free spot on the storey in ${WALK_TRIES} tries`);
}

// a point at distance d outside the plan box [x0, x1] x [y0, y1], at the share t (0..1) of the way round its offset
// outline (sides and quarter arcs, counter-clockwise from the bottom-left corner): uniform in arc length
function aroundBox(x0, y0, x1, y1, d, t) {
  const W = x1 - x0, H = y1 - y0, q = (Math.PI / 2) * d;
  const arc = (cx, cy, a) => [cx + d * Math.cos(a), cy + d * Math.sin(a)];
  const legs = [
    [W, (s) => [x0 + s, y0 - d]], [q, (s) => arc(x1, y0, -Math.PI / 2 + s / d)],
    [H, (s) => [x1 + d, y0 + s]], [q, (s) => arc(x1, y1, s / d)],
    [W, (s) => [x1 - s, y1 + d]], [q, (s) => arc(x0, y1, Math.PI / 2 + s / d)],
    [H, (s) => [x0 - d, y1 - s]], [q, (s) => arc(x0, y0, Math.PI + s / d)],
  ];
  let s = t * (2 * (W + H) + 4 * q);
  for (const [len, at] of legs) {
    if (s < len) return at(s);
    s -= len;
  }
  return [x0, y0 - d];
}

/**
 * A drone pose (no camera storey): half of them (one draw per pose, so the split holds whatever the free test
 * rejects) 3-15 m outside the plan box bounds and 2-12 m above topFloorZ, half over the box 3-8 m above topFloorZ;
 * the gimbal U(0, 60) deg nose down, no roll, the heading at the box centre + N(0, 20) deg. The spot must pass
 * isFreeSphere(x, y, z) (the page's drone test, its envelope included). Throws a PoseError after DRONE_POSE.tries tries.
 */
export function sampleDronePose(rng, bounds, topFloorZ, isFreeSphere) {
  const D = DRONE_POSE, [x0, y0] = bounds.min, [x1, y1] = bounds.max;
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, top = Number(topFloorZ);
  const outside = rng() < 0.5;
  for (let i = 0; i < D.tries; i++) {
    let x, y, z;
    if (outside) {
      const d = uniform(rng, D.out[0], D.out[1]);
      [x, y] = aroundBox(x0, y0, x1, y1, d, rng());
      z = top + uniform(rng, D.outHeight[0], D.outHeight[1]);
    } else {
      x = uniform(rng, x0, x1);
      y = uniform(rng, y0, y1);
      z = top + uniform(rng, D.aboveHeight[0], D.aboveHeight[1]);
    }
    if (!isFreeSphere(x, y, z)) continue;
    const yaw_deg = wrap180(deg(Math.atan2(my - y, mx - x)) + normal(rng, 0, D.headingSd));
    return { x, y, z, h: null, yaw_deg, pitch_deg: uniform(rng, D.gimbal[0], D.gimbal[1]), roll_deg: 0 };
  }
  throw new PoseError(`no free drone spot in ${D.tries} tries`);
}

/**
 * The pose of a target frame: for each of the first maxTargets targets in order ({center, corners, ...}), up to
 * maxTries poses from sampleTargetPose(rng, target, cameraStorey, isFree); tryPose(pose, target) renders one and
 * resolves to its visible share. Resolves to the first {pose, target, share} with share >= minShare (VIS_MIN), or null
 * when every try failed (the caller falls back to a walk pose). A target with no free spot in reach is left after its
 * first failed sample, without a render.
 */
export async function pickTargetPose(rng, targets, tryPose, opts = {}) {
  const { maxTargets = 5, maxTries = 30, minShare = VIS_MIN, cameraStorey, isFree } = opts;
  if (!cameraStorey || typeof isFree !== 'function') throw new TypeError('pickTargetPose needs cameraStorey and isFree');
  for (const target of targets.slice(0, maxTargets)) {
    for (let i = 0; i < maxTries; i++) {
      const pose = sampleTargetPose(rng, target, cameraStorey, isFree);
      if (!pose) break;
      const share = await tryPose(pose, target);
      if (share >= minShare) return { pose, target, share };
    }
  }
  return null;
}

// ------------------------------------------------------------------------------------------------ plan and draws

/** A 32-bit seed from a chain of parts (numbers or strings): stages.seedFor folded over them. */
export function seedOf(...parts) {
  let s = 0x6a09e667;
  for (const p of parts) s = seedFor(s, p);
  return s;
}
/** A mulberry32 stream of seedOf(...parts): e.g. rngOf(config.seed, 'pose', combo, frame). */
export const rngOf = (...parts) => mulberry32(seedOf(...parts));

/**
 * The camera storeys of a combination (DATAGEN_DESIGN.md §8): the chosen storeys (states, bottom to top, the first one
 * at scene storey lo) that are not empty and whose floor is cast. The storeys below the range are fixed concrete, so
 * the lowest chosen floor always is.
 */
export function cameraStoreys(states, lo) {
  const out = [];
  states.forEach((s, i) => {
    if (s !== 'empty' && (i === 0 || SLAB_CAST.includes(states[i - 1]))) out.push(lo + i);
  });
  return out;
}

/**
 * The frames of a dataset config (server.py's: chosen [lo, hi], combinations, framesPerCombination, modeShares
 * {target, walk, drone} summing to 1, seed): one {combo, frame, draw, mode, cameraStorey} per frame, by combination
 * then frame. Per combination exactly Math.round(share x F) target and drone frames (halves up) and the rest walk,
 * in an order shuffled from the seed; a new scene draw every DRAW_EVERY frames; target frames and walk frames each go
 * round-robin over the camera storeys (walk continuing where target stopped, so the totals are even too); drone
 * frames have cameraStorey null. Deterministic: the same config gives the same plan.
 */
export function framePlan(config) {
  const F = config.framesPerCombination, combos = config.combinations, chosen = config.chosen;
  const ms = config.modeShares || {};
  if (!Number.isInteger(F) || F < 1) throw new RangeError('framesPerCombination must be a positive integer');
  if (!Array.isArray(combos) || !combos.length) throw new RangeError('no combination');
  if (!Array.isArray(chosen) || !Number.isInteger(chosen[0]) || !Number.isInteger(chosen[1]) || chosen[1] < chosen[0]) {
    throw new RangeError('chosen must be [lo, hi]');
  }
  const shares = ['target', 'walk', 'drone'].map((k) => ms[k]);
  if (!shares.every((s) => Number.isFinite(s) && s >= 0 && s <= 1) || Math.abs(shares[0] + shares[1] + shares[2] - 1) > 1e-6) {
    throw new RangeError('modeShares must be fractions that sum to 1');
  }
  const out = [];
  combos.forEach((states, c) => {
    if (!Array.isArray(states) || states.length !== chosen[1] - chosen[0] + 1) {
      throw new RangeError(`combination ${c} does not match the chosen storeys`);
    }
    const nT = Math.min(F, Math.round(ms.target * F)), nD = Math.min(F - nT, Math.round(ms.drone * F));
    const modes = [...Array(nT).fill('target'), ...Array(F - nT - nD).fill('walk'), ...Array(nD).fill('drone')];
    const rng = rngOf(config.seed, 'modes', c);
    for (let i = modes.length - 1; i > 0; i--) {                      // Fisher-Yates
      const j = Math.floor(rng() * (i + 1));
      [modes[i], modes[j]] = [modes[j], modes[i]];
    }
    const cams = cameraStoreys(states, chosen[0]);
    if (!cams.length && nD < F) throw new RangeError(`combination ${c} has no camera storey`);
    let ti = 0, wi = nT;
    modes.forEach((mode, frame) => {
      const cameraStorey = mode === 'target' ? cams[ti++ % cams.length] : mode === 'walk' ? cams[wi++ % cams.length] : null;
      out.push({ combo: c, frame, draw: Math.floor(frame / DRAW_EVERY), mode, cameraStorey });
    });
  });
  return out;
}

// a mulberry32 draw is k / 2^32: this gives k, a uint32 seed
const seed32 = (rng) => Math.floor(rng() * 4294967296);

/**
 * The settings of one scene draw (DATAGEN_DESIGN.md §8), in this draw order: sun elevation U(15, 75) and azimuth
 * U(0, 360) deg, exposure 0.9 x 2^U(-0.3, 0.3), clutter density U(0.6, 3.0) items per 100 m^2, the clutter, geometry and
 * plywood seeds (uint32), and the mixed storeys' settings {share U(0.1, 0.9), frontDir U(0, 2 pi) rad, halfShare
 * U(0.10, 0.20), frontSeed}.
 */
export function drawSettings(rng) {
  const sunElevation = uniform(rng, 15, 75);
  const sunAzimuth = uniform(rng, 0, 360);
  const exposure = 0.9 * 2 ** uniform(rng, -0.3, 0.3);
  const clutterDensity = uniform(rng, 0.6, 3.0);
  const clutterSeed = seed32(rng), geometrySeed = seed32(rng), plywoodSeed = seed32(rng);
  const share = uniform(rng, 0.1, 0.9), frontDir = uniform(rng, 0, 2 * Math.PI), halfShare = uniform(rng, 0.10, 0.20);
  return { sunElevation, sunAzimuth, exposure, clutterDensity, clutterSeed, geometrySeed, plywoodSeed,
    mixed: { share, frontDir, halfShare, frontSeed: seed32(rng) } };
}
