/**
 * lidar.js -- CMP 728 3D simulator: the pure core of the vehicles' sensors (LiDAR, point map, IMU, proximity).
 *
 * Plain ES module: no imports, no dependencies, no DOM, no three.js (browser and node alike). Data contract:
 * scripts/cmp728/sim3d/CONTRACT.md (version 1). Tests: lidar.test.mjs (node --test).
 *
 * Frames, units and angles
 * - Everything is in the scene LOCAL frame: metres, z up, yaw counter-clockwise from +x (CONTRACT.md). Vehicle angles
 *   are radians, as in vehicles.js; the presets' angles are degrees (*Deg).
 * - Body and sensor frames: x forward, y left, z up.
 * - A vehicle pose is {x, y, z, yaw, pitch, roll}: pitch positive nose-up, roll positive right side down; `psi` is
 *   accepted for yaw (GroundVehicle's name); missing or non-finite values count as 0. z is the body's reference point:
 *   the ground vehicle's floor contact point (floor_top of its storey), the drone's centre. GroundVehicle.pitch and
 *   Drone.gimbal are CAMERA angles, not body attitudes (both bodies stay level in vehicles.js): pass pitch = roll = 0.
 * - rotationMatrix(yaw, pitch, roll) = Rz(yaw) * Ry(-pitch) * Rx(roll), a row-major 3x3 array [r00, r01, r02, r10, ...,
 *   r22] used as v_local = R * v_body: turn by yaw about z, then by pitch about the new y, then by roll about the newest
 *   x (intrinsic z-y'-x''). Ry takes -pitch because a right-handed turn about +y (left) lowers the nose; Rx takes +roll
 *   because a right-handed turn about +x (forward) lowers the right side. The body's forward axis (column 0) is
 *   (cos yaw cos pitch, sin yaw cos pitch, sin pitch).
 * - sensorPose(vehiclePose, preset) -> {origin [x, y, z], R}: R = R_body * R_mount maps sensor coordinates to local ones
 *   (the mount's yawDeg, pitchDeg, rollDeg in the same convention), and origin = position + R_body * (mount.x, mount.y,
 *   mount.z). So yaw 90 deg maps the sensor's forward axis to +y.
 *
 * Exports
 * - mulberry32(seed) (the same streams as stages.js's), gaussian(rng) (Box-Muller; the second value of each pair is
 *   kept per generator in a WeakMap; a missing rng means Math.random), GRAVITY = 9.81, RAY_EPS, IMU_NOISE.
 * - TriangleBVH(positions, ids, options?): positions holds 9 floats per triangle (ax ay az bx by bz cx cy cz), ids one
 *   integer per triangle (the caller's element or class code; missing ids default to the triangle's own index).
 *   - raycast(ox, oy, oz, dx, dy, dz, tMin = 0, tMax = Infinity) -> nearest hit {t, tri, id, nx, ny, nz, x, y, z} or
 *     null. t is the ray parameter (the distance when d is unit), tri the triangle's index in `positions`, (nx, ny, nz)
 *     the unit geometric normal turned against the ray, (x, y, z) the hit point. Both sides of a triangle count.
 *   - raycastBatch(origin, dirs, tMin, tMax, outT, outId, outCos) -> number of hits, for unit directions (3 per ray):
 *     outT the distance, outId the id, outCos |cos| of the incidence angle (outCos may be null); a miss writes
 *     t = Infinity, id = -1, cos = 0.
 *   - triangleCount (triangles in the tree: those with 9 finite coordinates), inputCount, nodeCount, depth, bounds.
 *   - static fromMeshes(list, options?): one tree from mixed items (see fromMeshes below).
 * - boxTriangles(box): the 12 triangles (Float32Array of 108) of a stages.js box part {cx, cy, cz, sx, sy, sz, yaw}.
 * - THREE_TO_LOCAL: the 4x4 column-major matrix (three.js Matrix4.elements order) taking three.js coordinates, where
 *   the page draws local (x, y, z) at (x, z, -y), back to local ones; for fromMeshes' `matrix`.
 * - LIDAR_PRESETS (frozen): ugv_3d, ugv_2d, drone_3d; each {key, name, vehicle, channels, vMinDeg, vMaxDeg, hFovDeg,
 *   hResDeg, rangeMin, rangeMax (m), noiseSigma (m), dropoutCos, rateHz, mount {x, y, z (m), yawDeg, pitchDeg,
 *   rollDeg}}. The mount is in the body frame, z measured from the body's reference point.
 * - beamDirections(preset) -> Float32Array of unit directions in the SENSOR frame, 3 per beam; beamCount(preset);
 *   beamAngles(preset) -> {channels, columns, elevationDeg, azimuthDeg}. A preset may be given by its key.
 * - scan(bvh, preset, vehiclePose, rng, options?) -> one sweep (see Scan below).
 * - PointMap({voxel = 0.05, capacity = 1500000}): the accumulated map (see PointMap below).
 * - imuFrom(prev, cur, dt, rng, noise = IMU_NOISE) -> {accel, gyro} (see IMU below).
 * - proximity(scanResult, sectors = 8, maxRange = Infinity, options?) -> nearest horizontal distance per sector.
 * - rotationMatrix(yaw, pitch, roll) (above).
 *
 * BVH (TriangleBVH)
 * - Binned SAH over all three axes (16 bins on the centroids), leaves of at most 4 triangles (options.leafSize, 1-32).
 *   When no axis can split a node (all centroids equal) it is halved by index, so the leaf limit always holds. The
 *   tree lives in typed arrays: node boxes in a Float64Array (6 per node), the child or first-triangle index in an
 *   Int32Array, the leaf counts in a Uint8Array; the two children of a node are adjacent. The triangles are copied
 *   in leaf order as float32 (the geometry's own precision), with their ids and their original indices.
 * - Traversal: both child boxes are slab-tested with inverse directions (a zero component gives an infinite inverse;
 *   the NaN of 0 * Infinity, an origin on a slab plane, fails every comparison and so leaves that axis unbounded), the
 *   nearer child is taken first and the farther one is stacked with its entry distance and skipped if a nearer hit has
 *   been found by then. Node boxes are grown by RAY_EPS.pad = 1 um so rounding never culls a hit that the triangle
 *   test accepts.
 * - Triangle test: Moller-Trumbore. |det| < RAY_EPS.det * |d| (1e-12 m^2 per unit |d|: the ray is parallel to the
 *   triangle, or lies in its plane) is no hit; the barycentric tolerance RAY_EPS.bary = 1e-9 lets a ray through a
 *   shared edge hit at least one of its two triangles. Hits count for tMin <= t <= tMax (both inclusive). Exact ties
 *   (equal t) go to the lower original triangle index, so the result never depends on the tree.
 *
 * Beams
 * - A beam at elevation el (positive up) and azimuth az (counter-clockwise from the sensor's +x towards +y) has the
 *   direction (cos el cos az, cos el sin az, sin el).
 * - Channels run evenly from vMinDeg to vMaxDeg inclusive (one channel: at vMinDeg). Azimuths ("columns"): for
 *   hFovDeg >= 360, n = round(360 / hResDeg) columns from -180 deg in steps of 360 / n (+180 excluded); below 360,
 *   n = round(hFovDeg / hResDeg) + 1 columns from -hFovDeg/2 to +hFovDeg/2 inclusive, centred on 0.
 * - Order: CHANNEL-MAJOR. Beam index = channel * columns + column; channel 0 is the lowest (vMinDeg), column 0 the
 *   first azimuth. The presets give 16 x 900, 1 x 1081 and 32 x 720 beams.
 *
 * Scan (scan)
 * - The beams are turned into the local frame by sensorPose and cast from its origin over [0, rangeMax].
 * - A beam whose first surface lies nearer than rangeMin gives no return (the blind zone): the surface still stops the
 *   beam, so a sensor pressed against a wall does not see through it. It counts in `misses` and in `near`.
 * - With noise (the default): a return whose |cos incidence| is below dropoutCos is dropped (`dropped`); the others get
 *   Gaussian range noise of noiseSigma along the beam, clamped to [rangeMin, rangeMax]. options.noise === false turns
 *   noise and dropout off (exact ranges, for tests).
 * - options.columns = [first, end): only these azimuth columns (all channels; end exclusive; end < first wraps round),
 *   e.g. one slice of the revolution per frame. options.maxBeams: at most this many beams, taken evenly through the
 *   beam order (beam floor((k + 0.5) * total / maxBeams), k = 0 .. maxBeams - 1), after `columns`.
 * - Result: {count, points (Float32Array, 3 per return, LOCAL frame), ranges, ids, intensity (|cos incidence|, 0..1),
 *   beam (the preset's beam index of each return), beams (beams cast), misses, dropped, near, origin, R, preset (key)}.
 *   count + misses + dropped = beams. Noise is drawn in beam order, one Gaussian per kept return, from rng (a
 *   function giving floats in [0, 1), e.g. mulberry32(seed); a missing rng means Math.random).
 * - bvh may be null (nothing loaded yet: every beam misses) or any object with a compatible raycastBatch.
 *
 * PointMap
 * - One point per voxel of side `voxel` (cells floor(x / voxel), ...; voxel indices must fit in 31 bits): add() keeps
 *   the LATEST point (and id) of each voxel. Points with a non-finite coordinate are skipped.
 * - Capacity: at most `capacity` voxels. When a new voxel arrives at a full map, the voxel whose latest point is the
 *   oldest goes first: every add() that lands in a voxel makes it the newest (least-recently-updated eviction). A
 *   voxel that the sensor keeps seeing stays; places not seen for the longest time are forgotten first.
 * - add(points, ids, count) -> points taken; size; toArrays() -> {points, ids}, oldest first; clear(). ids may be
 *   null or short: the missing ones are stored as -1.
 * - Storage: an open-addressing hash table (linear probing, backward-shift deletion) and slot arrays, all typed, grown
 *   by doubling up to the capacity: about 50 bytes per voxel with the table, so some 75 MB at the default 1.5 M.
 *
 * IMU (imuFrom)
 * - prev and cur are poses {x, y, z, yaw, pitch, roll, vx?, vy?, vz?} dt seconds apart; velocities are LOCAL-frame
 *   m/s (a missing vz counts as 0; vx and vy must both be finite to count).
 * - gyro = log(R_prev^T R_cur) / dt: the body rates (rad/s about body x, y, z, right-handed), exact for constant body
 *   rates; the angle wrap needs no care, since the rotations are compared as matrices. With this module's angles a
 *   pure yaw rate gives +gyro z, nose-up pitching -gyro y, right-side-down rolling +gyro x.
 * - The world acceleration a by finite differences: (v_cur - v_prev) / dt with both velocities; 2 (v_cur - dp/dt) / dt
 *   with only cur's, 2 (dp/dt - v_prev) / dt with only prev's (dp/dt is the mean velocity, i.e. the one at the
 *   midpoint); 0 with neither (two positions alone say nothing about acceleration).
 * - accel = R_mid^T (a + (0, 0, GRAVITY)): the specific force in the body frame, +9.81 on z at rest and level. R_mid is
 *   the attitude half-way along the rotation from prev to cur, the time of the finite difference.
 * - dt <= 0 or not finite: no motion information, gyro = 0 and accel = gravity in cur's body frame. Then, unless
 *   noise === false: Gaussian noise of noise.accelSigma (m/s^2) and noise.gyroSigma (rad/s) on every axis, drawn from
 *   rng (Math.random when missing) in the order ax, ay, az, gx, gy, gz.
 *
 * Proximity (proximity)
 * - Sectors around the sensor, in plan: sector k is centred on k * 360 / sectors deg counter-clockwise from the sensor's
 *   heading (its x axis projected on the local xy plane), so with 8 sectors 0 is the front, 2 the left, 4 the back
 *   and 6 the right; each covers [centre - w/2, centre + w/2). The distance is the horizontal distance from the sensor
 *   origin; returns beyond maxRange, or outside options {zMin, zMax} (local z, e.g. to leave out the floor of a 3D
 *   scan), are ignored. Returns an Array of distances, Infinity for an empty sector.
 *
 * fromMeshes(list) items (every triangle of an item gets the item's id, unless `ids` gives one per triangle; a
 * missing id is the item's position in the list):
 * - {positions, stride = 3, offset = 0, first = 0, count, index, matrix, id, ids}: vertex v is positions[(first + v) *
 *   stride + offset ...]; without `index`, consecutive vertex triples (count vertices, default: all after `first`);
 *   with `index`, its triples. For geometry.bin: {positions: f32, stride: 8, first: el.geom[0], count: el.geom[1],
 *   id: el.id}. matrix: 16 numbers, column-major (three.js Matrix4.elements), applied to each vertex.
 * - {box: {cx, cy, cz, sx, sy, sz, yaw}, id}: a stages.js box part (centre and full sizes, sx along yaw).
 * - {bar: {x, y, z0, z1, size, yaw}, id}: a stages.js bar, as a square box.
 *
 * Example (the page)
 *   const bvh = TriangleBVH.fromMeshes([{positions: geometryF32, stride: 8, first: v0, count: n, id: el.id}, ...]);
 *   const pose = {x: g.x, y: g.y, z: world.floorTop(g.storey), yaw: g.psi, vx: g.v * Math.cos(g.psi),
 *     vy: g.v * Math.sin(g.psi)};       // a GroundVehicle; a Drone: {x, y, z, yaw, vx, vy, vz} as they are
 *   const s = scan(bvh, 'ugv_3d', pose, rng, {columns: [c0, c1]});   // or the whole sweep without options
 *   map.add(s.points, s.ids, s.count);   // s.points are local (x, y, z); three.js draws them at (x, z, -y)
 *   const imu = imuFrom(lastPose, pose, dt, rng);
 *   const near = proximity(scan(bvh, 'ugv_2d', pose, rng));   // 8 sectors, front first, counter-clockwise
 */

const DEG = Math.PI / 180;
const TWO32 = 4294967296;

export const GRAVITY = 9.81;

/** The ray-test tolerances (see the header): det in m^2 per unit |d|, bary unitless, pad in m. */
export const RAY_EPS = Object.freeze({ det: 1e-12, bary: 1e-9, pad: 1e-6 });

/** The default IMU noise: m/s^2 and rad/s, per axis. */
export const IMU_NOISE = Object.freeze({ accelSigma: 0.02, gyroSigma: 0.002 });

/** three.js coordinates (x, z, -y) back to local (x, y, z), as a column-major 4x4 matrix. */
export const THREE_TO_LOCAL = Object.freeze([1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1]);

const EPS_DET = RAY_EPS.det;
const EPS_BARY = RAY_EPS.bary;
const ONE_BARY = 1 + EPS_BARY;
const BOX_PAD = RAY_EPS.pad;
const LEAF_SIZE = 4;
const SAH_BINS = 16;

function deepFreeze(o) {
  for (const v of Object.values(o)) if (v && typeof v === 'object') deepFreeze(v);
  return Object.freeze(o);
}

/** A finite number, or d (null, undefined and '' count as missing). */
function num(x, d) {
  if (x === undefined || x === null || x === '') return d;
  const v = Number(x);
  return Number.isFinite(v) ? v : d;
}

function clampInt(x, lo, hi, d) {
  const v = Math.floor(num(x, d));
  return v < lo ? lo : v > hi ? hi : v;
}

// ------------------------------------------------------------------------------------------------ random numbers

function hashString(s) {
  let h = 0x811c9dc5;                                   // FNV-1a over UTF-16 code units (as stages.js)
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Any seed value as an unsigned 32-bit integer (as stages.js): 32-bit integers as they are, the rest hashed. */
function toU32(x) {
  if (typeof x === 'string') return hashString(x);
  if (typeof x === 'bigint') return Number(BigInt.asUintN(32, x));
  const v = Number(x);
  if (!Number.isFinite(v)) return 0;
  if (Number.isInteger(v) && v >= -0x80000000 && v <= 0xffffffff) return v >>> 0;
  return hashString(String(v));
}

/** mulberry32: a small, fast 32-bit generator (the same streams as stages.js). Returns floats in [0, 1). */
export function mulberry32(seed) {
  let a = toU32(seed) | 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / TWO32;
  };
}

const SPARE = new WeakMap();

/** A standard normal draw (Box-Muller; the pair's second value is kept for the next call with the same rng). */
export function gaussian(rng) {
  const f = typeof rng === 'function' ? rng : Math.random;
  const s = SPARE.get(f);
  if (s !== undefined) {
    SPARE.delete(f);
    return s;
  }
  const u = 1 - f();                                    // (0, 1]: the log is finite
  const v = f();
  const r = Math.sqrt(-2 * Math.log(u > 0 ? u : 1e-300));
  const a = 2 * Math.PI * v;
  SPARE.set(f, r * Math.sin(a));
  return r * Math.cos(a);
}

// ------------------------------------------------------------------------------------------------ rotations

/** Rz(yaw) * Ry(-pitch) * Rx(roll), row-major (see the header). */
export function rotationMatrix(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  return [
    cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr,
    sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr,
    sp, cp * sr, cp * cr,
  ];
}

function mul3(A, B) {
  const C = new Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
  }
  return C;
}

/** A^T * B. */
function mulT3(A, B) {
  const C = new Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) C[3 * i + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
  }
  return C;
}

/** The rotation vector (axis * angle, angle in [0, pi]) of a rotation matrix. */
function logRotation(R) {
  const rx = R[7] - R[5], ry = R[2] - R[6], rz = R[3] - R[1];   // 2 sin(angle) * axis
  const s = 0.5 * Math.hypot(rx, ry, rz);
  const c = 0.5 * (R[0] + R[4] + R[8] - 1);
  const angle = Math.atan2(s, c);
  if (s > 1e-9) {
    const k = angle / (2 * s);
    return [rx * k, ry * k, rz * k];
  }
  if (c > 0) return [0.5 * rx, 0.5 * ry, 0.5 * rz];             // angle ~ 0: first order
  // angle ~ pi: R ~ 2 a a^T - I, the axis from the largest diagonal entry, its sign from (rx, ry, rz)
  const d = [R[0], R[4], R[8]];
  const i = d[0] >= d[1] && d[0] >= d[2] ? 0 : d[1] >= d[2] ? 1 : 2;
  const a = [0, 0, 0];
  a[i] = Math.sqrt(Math.max(0, 0.5 * (d[i] + 1)));
  const j = (i + 1) % 3, k = (i + 2) % 3;
  a[j] = (R[3 * i + j] + R[3 * j + i]) / (4 * a[i]);
  a[k] = (R[3 * i + k] + R[3 * k + i]) / (4 * a[i]);
  const sg = a[0] * rx + a[1] * ry + a[2] * rz < 0 ? -1 : 1;
  return [sg * a[0] * angle, sg * a[1] * angle, sg * a[2] * angle];
}

/** The rotation matrix of a rotation vector (Rodrigues). */
function expRotation(wx, wy, wz) {
  const th = Math.hypot(wx, wy, wz);
  if (th < 1e-12) return [1, -wz, wy, wz, 1, -wx, -wy, wx, 1];
  const kx = wx / th, ky = wy / th, kz = wz / th;
  const s = Math.sin(th), c = Math.cos(th), v = 1 - c;
  return [
    c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
    ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
    kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v,
  ];
}

function poseValues(p) {
  const o = p && typeof p === 'object' ? p : {};
  const vx = num(o.vx, NaN), vy = num(o.vy, NaN);
  return {
    x: num(o.x, 0), y: num(o.y, 0), z: num(o.z, 0),
    yaw: num(o.yaw, num(o.psi, 0)), pitch: num(o.pitch, 0), roll: num(o.roll, 0),
    hasV: Number.isFinite(vx) && Number.isFinite(vy), vx, vy, vz: num(o.vz, 0),
  };
}

// ------------------------------------------------------------------------------------------------ BVH

export class TriangleBVH {
  /**
   * positions: 9 numbers per triangle (kept as float32); ids: one integer per triangle (default: the triangle's
   * index); options: {leafSize = 4 (1-32), bins = 16 (2-64)}.
   */
  constructor(positions, ids, options) {
    const src = positions === undefined || positions === null ? [] : positions;
    if (typeof src.length !== 'number' || src.length % 9 !== 0) {
      throw new TypeError('TriangleBVH: positions must hold 9 numbers per triangle (ax ay az bx by bz cx cy cz)');
    }
    const nIn = src.length / 9;
    const hasIds = ids !== undefined && ids !== null;
    if (hasIds && !(ids.length >= nIn)) throw new TypeError('TriangleBVH: ids must hold one integer per triangle');
    const o = options && typeof options === 'object' ? options : {};
    const leafSize = clampInt(o.leafSize, 1, 32, LEAF_SIZE);
    const bins = clampInt(o.bins, 2, 64, SAH_BINS);
    this.inputCount = nIn;
    this._t = Infinity;
    this._build(src instanceof Float32Array ? src : new Float32Array(src), hasIds ? ids : null, nIn, leafSize, bins);
  }

  /** Triangles in the tree (those with 9 finite coordinates). */
  get triangleCount() {
    return this._n;
  }

  get nodeCount() {
    return this._nodes;
  }

  /** The box of all triangles [minx, miny, minz, maxx, maxy, maxz], or null when empty. */
  get bounds() {
    return this._bounds ? this._bounds.slice() : null;
  }

  _build(v, ids, nIn, leafSize, bins) {
    // the finite triangles
    const keep = new Uint32Array(nIn);
    let n = 0;
    for (let i = 0; i < nIn; i++) {
      const o = 9 * i;
      let ok = true;
      for (let j = 0; j < 9; j++) {
        const x = v[o + j];
        if (x - x !== 0) {                              // NaN or +-Infinity
          ok = false;
          break;
        }
      }
      if (ok) keep[n++] = i;
    }
    const order = n === nIn ? keep : keep.slice(0, n);
    this._n = n;
    this._bounds = null;
    if (n === 0) {
      this._nodes = 0;
      this.depth = 0;
      this._tr = new Float32Array(0);
      this._ids = new Int32Array(0);
      this._orig = new Uint32Array(0);
      this._nb = new Float64Array(0);
      this._nl = new Int32Array(0);
      this._nn = new Uint8Array(0);
      this._stackN = new Int32Array(1);
      this._stackT = new Float64Array(1);
      return;
    }
    // per-triangle boxes and centroids, by original index (float32 values, so the boxes are exact)
    const tb = new Float32Array(6 * nIn);
    const tc = new Float32Array(3 * nIn);
    for (let k = 0; k < n; k++) {
      const i = order[k];
      const o = 9 * i;
      const b = 6 * i;
      const c = 3 * i;
      for (let a = 0; a < 3; a++) {
        const p = v[o + a], q = v[o + 3 + a], r = v[o + 6 + a];
        tb[b + a] = p < q ? (p < r ? p : r) : (q < r ? q : r);
        tb[b + 3 + a] = p > q ? (p > r ? p : r) : (q > r ? q : r);
        tc[c + a] = (p + q + r) / 3;
      }
    }
    // nodes, grown by doubling
    let cap = Math.max(1, 2 * Math.ceil(n / leafSize));
    let nb = new Float64Array(6 * cap);
    let nl = new Int32Array(cap);
    let nn = new Uint8Array(cap);
    const ensure = (need) => {
      if (need <= cap) return;
      while (cap < need) cap *= 2;
      const b2 = new Float64Array(6 * cap); b2.set(nb); nb = b2;
      const l2 = new Int32Array(cap); l2.set(nl); nl = l2;
      const n2 = new Uint8Array(cap); n2.set(nn); nn = n2;
    };
    const binCount = new Int32Array(3 * bins);
    const binBox = new Float64Array(3 * bins * 6);
    const rightCount = new Int32Array(bins);
    const rightArea = new Float64Array(bins);
    const cmin = new Float64Array(3);
    const scale = new Float64Array(3);
    let used = 1;
    let maxDepth = 0;
    const tasks = [0, 0, n, 0];                         // node, start, end, depth
    while (tasks.length) {
      const depth = tasks.pop();
      const end = tasks.pop();
      const start = tasks.pop();
      const node = tasks.pop();
      if (depth > maxDepth) maxDepth = depth;
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
      for (let k = start; k < end; k++) {
        const i = order[k];
        const b = 6 * i;
        const c = 3 * i;
        if (tb[b] < x0) x0 = tb[b];
        if (tb[b + 1] < y0) y0 = tb[b + 1];
        if (tb[b + 2] < z0) z0 = tb[b + 2];
        if (tb[b + 3] > x1) x1 = tb[b + 3];
        if (tb[b + 4] > y1) y1 = tb[b + 4];
        if (tb[b + 5] > z1) z1 = tb[b + 5];
        const px = tc[c], py = tc[c + 1], pz = tc[c + 2];
        if (px < cx0) cx0 = px;
        if (px > cx1) cx1 = px;
        if (py < cy0) cy0 = py;
        if (py > cy1) cy1 = py;
        if (pz < cz0) cz0 = pz;
        if (pz > cz1) cz1 = pz;
      }
      const nbo = 6 * node;
      nb[nbo] = x0 - BOX_PAD;
      nb[nbo + 1] = y0 - BOX_PAD;
      nb[nbo + 2] = z0 - BOX_PAD;
      nb[nbo + 3] = x1 + BOX_PAD;
      nb[nbo + 4] = y1 + BOX_PAD;
      nb[nbo + 5] = z1 + BOX_PAD;
      if (node === 0) this._bounds = [x0, y0, z0, x1, y1, z1];
      const count = end - start;
      if (count <= leafSize) {
        nl[node] = start;
        nn[node] = count;
        continue;
      }
      // binned SAH on the centroids, all three axes in one pass
      cmin[0] = cx0; cmin[1] = cy0; cmin[2] = cz0;
      const ex = [cx1 - cx0, cy1 - cy0, cz1 - cz0];
      let any = false;
      for (let a = 0; a < 3; a++) {
        scale[a] = ex[a] > 0 ? bins / ex[a] : 0;
        if (scale[a] > 0 && Number.isFinite(scale[a])) any = true;
        else scale[a] = 0;
      }
      let bestAxis = -1, bestSplit = 0, bestCost = Infinity;
      if (any) {
        binCount.fill(0);
        for (let s = 0; s < 3 * bins; s++) {
          const o = 6 * s;
          binBox[o] = binBox[o + 1] = binBox[o + 2] = Infinity;
          binBox[o + 3] = binBox[o + 4] = binBox[o + 5] = -Infinity;
        }
        for (let k = start; k < end; k++) {
          const i = order[k];
          const b = 6 * i;
          const c = 3 * i;
          const b0 = tb[b], b1 = tb[b + 1], b2 = tb[b + 2], b3 = tb[b + 3], b4 = tb[b + 4], b5 = tb[b + 5];
          for (let a = 0; a < 3; a++) {
            const sc = scale[a];
            if (sc === 0) continue;
            let bi = Math.floor((tc[c + a] - cmin[a]) * sc);
            if (bi >= bins) bi = bins - 1;
            const slot = a * bins + bi;
            binCount[slot]++;
            const o = 6 * slot;
            if (b0 < binBox[o]) binBox[o] = b0;
            if (b1 < binBox[o + 1]) binBox[o + 1] = b1;
            if (b2 < binBox[o + 2]) binBox[o + 2] = b2;
            if (b3 > binBox[o + 3]) binBox[o + 3] = b3;
            if (b4 > binBox[o + 4]) binBox[o + 4] = b4;
            if (b5 > binBox[o + 5]) binBox[o + 5] = b5;
          }
        }
        for (let a = 0; a < 3; a++) {
          if (scale[a] === 0) continue;
          // right side of split s: bins [s, bins)
          let rc = 0;
          let r0 = Infinity, r1 = Infinity, r2 = Infinity, r3 = -Infinity, r4 = -Infinity, r5 = -Infinity;
          for (let s = bins - 1; s >= 1; s--) {
            const slot = a * bins + s;
            if (binCount[slot] > 0) {
              rc += binCount[slot];
              const o = 6 * slot;
              if (binBox[o] < r0) r0 = binBox[o];
              if (binBox[o + 1] < r1) r1 = binBox[o + 1];
              if (binBox[o + 2] < r2) r2 = binBox[o + 2];
              if (binBox[o + 3] > r3) r3 = binBox[o + 3];
              if (binBox[o + 4] > r4) r4 = binBox[o + 4];
              if (binBox[o + 5] > r5) r5 = binBox[o + 5];
            }
            rightCount[s] = rc;
            rightArea[s] = rc > 0 ? (r3 - r0) * (r4 - r1) + (r4 - r1) * (r5 - r2) + (r5 - r2) * (r3 - r0) : 0;
          }
          // left side: bins [0, s)
          let lc = 0;
          let l0 = Infinity, l1 = Infinity, l2 = Infinity, l3 = -Infinity, l4 = -Infinity, l5 = -Infinity;
          for (let s = 1; s < bins; s++) {
            const slot = a * bins + s - 1;
            if (binCount[slot] > 0) {
              lc += binCount[slot];
              const o = 6 * slot;
              if (binBox[o] < l0) l0 = binBox[o];
              if (binBox[o + 1] < l1) l1 = binBox[o + 1];
              if (binBox[o + 2] < l2) l2 = binBox[o + 2];
              if (binBox[o + 3] > l3) l3 = binBox[o + 3];
              if (binBox[o + 4] > l4) l4 = binBox[o + 4];
              if (binBox[o + 5] > l5) l5 = binBox[o + 5];
            }
            const rcs = rightCount[s];
            if (lc === 0 || rcs === 0) continue;
            const la = (l3 - l0) * (l4 - l1) + (l4 - l1) * (l5 - l2) + (l5 - l2) * (l3 - l0);
            const cost = lc * la + rcs * rightArea[s];
            if (cost < bestCost) {
              bestCost = cost;
              bestAxis = a;
              bestSplit = s;
            }
          }
        }
      }
      let mid = (start + end) >> 1;                     // no usable axis: halve by index
      if (bestAxis >= 0) {
        const a = bestAxis, sc = scale[a], cm = cmin[a];
        let i = start, j = end - 1;
        while (i <= j) {
          const t = order[i];
          let bi = Math.floor((tc[3 * t + a] - cm) * sc);
          if (bi >= bins) bi = bins - 1;
          if (bi < bestSplit) {
            i++;
          } else {
            order[i] = order[j];
            order[j] = t;
            j--;
          }
        }
        if (i > start && i < end) mid = i;
      }
      ensure(used + 2);
      const left = used;
      used += 2;
      nl[node] = left;
      nn[node] = 0;
      tasks.push(left + 1, mid, end, depth + 1);
      tasks.push(left, start, mid, depth + 1);
    }
    // the triangles in leaf order
    const tr = new Float32Array(9 * n);
    const tid = new Int32Array(n);
    for (let k = 0; k < n; k++) {
      const i = order[k];
      const s = 9 * i;
      const d = 9 * k;
      for (let j = 0; j < 9; j++) tr[d + j] = v[s + j];
      tid[k] = ids ? ids[i] | 0 : i;
    }
    this._tr = tr;
    this._ids = tid;
    this._orig = order;
    this._nb = nb.slice(0, 6 * used);
    this._nl = nl.slice(0, used);
    this._nn = nn.slice(0, used);
    this._nodes = used;
    this.depth = maxDepth;
    this._stackN = new Int32Array(maxDepth + 2);
    this._stackT = new Float64Array(maxDepth + 2);
  }

  /**
   * The nearest hit as an internal (leaf-order) triangle index, or -1; its t is left in this._t. All arguments are
   * numbers.
   */
  _cast(ox, oy, oz, dx, dy, dz, tMin, tMax) {
    if (this._nodes === 0 || !(tMax >= tMin)) return -1;
    const len2 = dx * dx + dy * dy + dz * dz;
    if (!(len2 > 0 && len2 < Infinity) || ox - ox !== 0 || oy - oy !== 0 || oz - oz !== 0) return -1;
    const detEps = EPS_DET * Math.sqrt(len2);
    const ix = 1 / dx, iy = 1 / dy, iz = 1 / dz;          // +-Infinity for a zero component (-0 gives -Infinity)
    const xn = ix < 0 ? 3 : 0, xf = 3 - xn;                // near and far planes per axis
    const yn = iy < 0 ? 4 : 1, yf = 5 - yn;
    const zn = iz < 0 ? 5 : 2, zf = 7 - zn;
    const nb = this._nb, nl = this._nl, nn = this._nn, tr = this._tr, orig = this._orig;
    const stN = this._stackN, stT = this._stackT;
    let best = tMax < Infinity ? tMax : Number.MAX_VALUE;  // finite, so a box at infinity never passes tn <= tf
    let bestK = -1;
    let sp = 0;
    let node = 0;
    for (;;) {
      const cnt = nn[node];
      if (cnt !== 0) {
        for (let k = nl[node], end = k + cnt; k < end; k++) {
          const o = 9 * k;
          const ax = tr[o], ay = tr[o + 1], az = tr[o + 2];
          const e1x = tr[o + 3] - ax, e1y = tr[o + 4] - ay, e1z = tr[o + 5] - az;
          const e2x = tr[o + 6] - ax, e2y = tr[o + 7] - ay, e2z = tr[o + 8] - az;
          const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (det < detEps && det > -detEps) continue;
          const inv = 1 / det;
          const sx = ox - ax, sy = oy - ay, sz = oz - az;
          const u = (sx * px + sy * py + sz * pz) * inv;
          if (u < -EPS_BARY || u > ONE_BARY) continue;
          const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
          const w = (dx * qx + dy * qy + dz * qz) * inv;
          if (w < -EPS_BARY || u + w > ONE_BARY) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
          if (t < tMin || t > best) continue;
          if (t === best && bestK >= 0 && orig[k] > orig[bestK]) continue;
          best = t;
          bestK = k;
        }
      } else {
        const l = nl[node];
        let b = 6 * l;
        let tn = tMin, tf = best, a0, a1;
        a0 = (nb[b + xn] - ox) * ix; a1 = (nb[b + xf] - ox) * ix;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        a0 = (nb[b + yn] - oy) * iy; a1 = (nb[b + yf] - oy) * iy;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        a0 = (nb[b + zn] - oz) * iz; a1 = (nb[b + zf] - oz) * iz;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        const hitL = tn <= tf;
        const tl = tn;
        b += 6;
        tn = tMin;
        tf = best;
        a0 = (nb[b + xn] - ox) * ix; a1 = (nb[b + xf] - ox) * ix;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        a0 = (nb[b + yn] - oy) * iy; a1 = (nb[b + yf] - oy) * iy;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        a0 = (nb[b + zn] - oz) * iz; a1 = (nb[b + zf] - oz) * iz;
        if (a0 > tn) tn = a0;
        if (a1 < tf) tf = a1;
        const hitR = tn <= tf;
        if (hitL) {
          if (hitR) {
            if (tl <= tn) {
              stN[sp] = l + 1;
              stT[sp] = tn;
              node = l;
            } else {
              stN[sp] = l;
              stT[sp] = tl;
              node = l + 1;
            }
            sp++;
          } else {
            node = l;
          }
          continue;
        }
        if (hitR) {
          node = l + 1;
          continue;
        }
      }
      let next = -1;
      while (sp > 0) {
        sp--;
        if (stT[sp] <= best) {
          next = stN[sp];
          break;
        }
      }
      if (next < 0) break;
      node = next;
    }
    this._t = best;
    return bestK;
  }

  /** The nearest hit {t, tri, id, nx, ny, nz, x, y, z} of the ray o + t d, tMin <= t <= tMax, or null. */
  raycast(ox, oy, oz, dx, dy, dz, tMin = 0, tMax = Infinity) {
    const lo = tMin === undefined || tMin === null ? 0 : +tMin;
    const hi = tMax === undefined || tMax === null ? Infinity : +tMax;
    const Dx = +dx, Dy = +dy, Dz = +dz;
    const Ox = +ox, Oy = +oy, Oz = +oz;
    const k = this._cast(Ox, Oy, Oz, Dx, Dy, Dz, lo, hi);
    if (k < 0) return null;
    const t = this._t + 0;                              // -0 (an origin on the triangle) as +0
    const tr = this._tr;
    const o = 9 * k;
    const ax = tr[o], ay = tr[o + 1], az = tr[o + 2];
    const e1x = tr[o + 3] - ax, e1y = tr[o + 4] - ay, e1z = tr[o + 5] - az;
    const e2x = tr[o + 6] - ax, e2y = tr[o + 7] - ay, e2z = tr[o + 8] - az;
    let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const L = Math.hypot(nx, ny, nz);
    nx /= L;
    ny /= L;
    nz /= L;
    if (nx * Dx + ny * Dy + nz * Dz > 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    return { t, tri: this._orig[k], id: this._ids[k], nx, ny, nz, x: Ox + t * Dx, y: Oy + t * Dy, z: Oz + t * Dz };
  }

  /**
   * Casts every ray origin + t * dirs[r] (unit directions, 3 per ray) over [tMin, tMax]. Writes outT (distance or
   * Infinity), outId (id or -1) and outCos (|cos| of the incidence angle, or 0; may be null). Returns the hit count.
   */
  raycastBatch(origin, dirs, tMin, tMax, outT, outId, outCos) {
    const ox = +origin[0], oy = +origin[1], oz = +origin[2];
    const lo = tMin === undefined || tMin === null ? 0 : +tMin;
    const hi = tMax === undefined || tMax === null ? Infinity : +tMax;
    const n = Math.floor(dirs.length / 3);
    const tr = this._tr, ids = this._ids;
    const withCos = Boolean(outCos);
    let hits = 0;
    for (let r = 0; r < n; r++) {
      const dx = +dirs[3 * r], dy = +dirs[3 * r + 1], dz = +dirs[3 * r + 2];
      const k = this._cast(ox, oy, oz, dx, dy, dz, lo, hi);
      if (k < 0) {
        outT[r] = Infinity;
        outId[r] = -1;
        if (withCos) outCos[r] = 0;
        continue;
      }
      hits++;
      outT[r] = this._t + 0;
      outId[r] = ids[k];
      if (withCos) {
        const o = 9 * k;
        const ax = tr[o], ay = tr[o + 1], az = tr[o + 2];
        const e1x = tr[o + 3] - ax, e1y = tr[o + 4] - ay, e1z = tr[o + 5] - az;
        const e2x = tr[o + 6] - ax, e2y = tr[o + 7] - ay, e2z = tr[o + 8] - az;
        const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const c = Math.abs(nx * dx + ny * dy + nz * dz) / Math.sqrt((nx * nx + ny * ny + nz * nz) * (dx * dx + dy * dy + dz * dz));
        outCos[r] = c > 1 ? 1 : c;
      }
    }
    return hits;
  }

  /** One tree from mixed items: meshes (interleaved or not, indexed or not), stages.js boxes and bars (header). */
  static fromMeshes(list, options) {
    const items = Array.isArray(list) ? list : [];
    let total = 0;
    const counts = items.map((it) => {
      const c = meshTriangleCount(it);
      total += c;
      return c;
    });
    const pos = new Float32Array(9 * total);
    const ids = new Int32Array(total);
    let t = 0;
    items.forEach((it, idx) => {
      if (counts[idx] > 0) t = writeMesh(it, idx, counts[idx], pos, ids, t);
    });
    return new TriangleBVH(pos, ids, options);
  }
}

function boxOfBar(r) {
  const z0 = num(r.z0, NaN), z1 = num(r.z1, NaN);
  return { cx: num(r.x, NaN), cy: num(r.y, NaN), cz: 0.5 * (z0 + z1), sx: num(r.size, NaN), sy: num(r.size, NaN),
    sz: z1 - z0, yaw: num(r.yaw, 0) };
}

function boxValid(b) {
  return Boolean(b) && [b.cx, b.cy, b.cz, b.sx, b.sy, b.sz].every((x) => Number.isFinite(Number(x)));
}

function meshTriangleCount(it) {
  if (!it || typeof it !== 'object') return 0;
  if (it.box) return boxValid(it.box) ? 12 : 0;
  if (it.bar) return boxValid(boxOfBar(it.bar)) ? 12 : 0;
  const p = it.positions;
  if (!p || typeof p.length !== 'number') return 0;
  if (it.index && typeof it.index.length === 'number') return Math.floor(it.index.length / 3);
  const stride = clampInt(it.stride, 1, 1 << 20, 3);
  const offset = clampInt(it.offset, 0, stride - 1, 0);
  const first = clampInt(it.first, 0, Number.MAX_SAFE_INTEGER, 0);
  const avail = Math.max(0, Math.floor((p.length - offset + (stride - 3)) / stride) - first);
  const count = it.count === undefined || it.count === null ? avail : Math.min(avail, clampInt(it.count, 0, avail, 0));
  return Math.floor(count / 3);
}

function writeMesh(it, idx, nTri, pos, ids, t0) {
  const id = Number.isInteger(it.id) ? it.id : idx;
  const per = it.ids && typeof it.ids.length === 'number' ? it.ids : null;
  if (it.box || it.bar) {
    pos.set(boxTriangles(it.box ? it.box : boxOfBar(it.bar)), 9 * t0);
    for (let k = 0; k < 12; k++) ids[t0 + k] = per && k < per.length ? per[k] | 0 : id;
    return t0 + 12;
  }
  const p = it.positions;
  const stride = clampInt(it.stride, 1, 1 << 20, 3);
  const offset = clampInt(it.offset, 0, stride - 1, 0);
  const first = clampInt(it.first, 0, Number.MAX_SAFE_INTEGER, 0);
  const m = Array.isArray(it.matrix) || ArrayBuffer.isView(it.matrix) ? it.matrix : null;
  const index = it.index && typeof it.index.length === 'number' ? it.index : null;
  let t = t0;
  for (let k = 0; k < nTri; k++) {
    for (let c = 0; c < 3; c++) {
      const vtx = index ? Number(index[3 * k + c]) : 3 * k + c;
      const s = (first + vtx) * stride + offset;
      let x = Number(p[s]), y = Number(p[s + 1]), z = Number(p[s + 2]);   // out of range: NaN, so the tree drops it
      if (m) {
        const X = m[0] * x + m[4] * y + m[8] * z + m[12];
        const Y = m[1] * x + m[5] * y + m[9] * z + m[13];
        const Z = m[2] * x + m[6] * y + m[10] * z + m[14];
        x = X;
        y = Y;
        z = Z;
      }
      const d = 9 * t + 3 * c;
      pos[d] = x;
      pos[d + 1] = y;
      pos[d + 2] = z;
    }
    ids[t] = per && k < per.length ? per[k] | 0 : id;
    t++;
  }
  return t;
}

/** The 12 triangles of a box part {cx, cy, cz, sx, sy, sz, yaw} (stages.js), wound outwards; Float32Array(108). */
export function boxTriangles(b) {
  const out = new Float32Array(108);
  const cx = num(b.cx, 0), cy = num(b.cy, 0), cz = num(b.cz, 0);
  const hx = 0.5 * num(b.sx, 0), hy = 0.5 * num(b.sy, 0), hz = 0.5 * num(b.sz, 0);
  const c = Math.cos(num(b.yaw, 0)), s = Math.sin(num(b.yaw, 0));
  const P = (lx, ly, lz) => [cx + lx * c - ly * s, cy + lx * s + ly * c, cz + lz];
  const faces = [
    [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
    [[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]],
    [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
    [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
    [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
    [[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]],
  ];
  let o = 0;
  for (const f of faces) {
    const q = f.map((p) => P(p[0], p[1], p[2]));
    for (const i of [0, 1, 2, 0, 2, 3]) {
      out[o++] = q[i][0];
      out[o++] = q[i][1];
      out[o++] = q[i][2];
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ presets and beams

export const LIDAR_PRESETS = deepFreeze({
  ugv_3d: {
    key: 'ugv_3d', name: 'Kara aracı 3B LiDAR (16 kanal)', vehicle: 'ground',
    channels: 16, vMinDeg: -15, vMaxDeg: 15, hFovDeg: 360, hResDeg: 0.4,
    rangeMin: 0.3, rangeMax: 60, noiseSigma: 0.015, dropoutCos: 0.08, rateHz: 10,
    mount: { x: 0.1, y: 0, z: 0.75, yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
  },
  ugv_2d: {
    key: 'ugv_2d', name: "Kara aracı 2B güvenlik LiDAR'ı", vehicle: 'ground',
    channels: 1, vMinDeg: 0, vMaxDeg: 0, hFovDeg: 270, hResDeg: 0.25,
    rangeMin: 0.1, rangeMax: 25, noiseSigma: 0.01, dropoutCos: 0.05, rateHz: 15,
    mount: { x: 0.3, y: 0, z: 0.25, yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
  },
  drone_3d: {
    key: 'drone_3d', name: 'Drone 3B LiDAR (32 kanal, aşağı bakan)', vehicle: 'drone',
    channels: 32, vMinDeg: -52, vMaxDeg: 7, hFovDeg: 360, hResDeg: 0.5,
    rangeMin: 0.1, rangeMax: 70, noiseSigma: 0.02, dropoutCos: 0.08, rateHz: 10,
    mount: { x: 0, y: 0, z: -0.12, yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
  },
});

function presetOf(preset) {
  const p = typeof preset === 'string' ? LIDAR_PRESETS[preset] : preset;
  if (!p || typeof p !== 'object') throw new TypeError(`lidar: unknown preset ${String(preset)}`);
  return p;
}

const BEAM_CACHE = new Map();

/** {channels, columns, count, elev (deg), az (deg), dirs (sensor frame)} of a preset; cached by its beam values. */
function beamGeometry(preset) {
  const p = presetOf(preset);
  const channels = clampInt(p.channels, 1, 4096, 1);
  const vMin = num(p.vMinDeg, 0);
  const vMax = num(p.vMaxDeg, vMin);
  const hFov = num(p.hFovDeg, 360);
  const hResRaw = num(p.hResDeg, 1);
  const hRes = hResRaw > 0 ? hResRaw : 1;
  const key = `${channels}|${vMin}|${vMax}|${hFov}|${hRes}`;
  const hit = BEAM_CACHE.get(key);
  if (hit) return hit;
  let columns, az0, step;
  if (hFov >= 360) {
    columns = clampInt(Math.round(360 / hRes), 1, 360000, 1);
    step = 360 / columns;
    az0 = -180;
  } else if (hFov > 0) {
    columns = clampInt(Math.round(hFov / hRes) + 1, 1, 360001, 1);
    step = columns > 1 ? hFov / (columns - 1) : 0;
    az0 = columns > 1 ? -hFov / 2 : 0;
  } else {
    columns = 1;
    step = 0;
    az0 = 0;
  }
  const elev = new Float64Array(channels);
  for (let c = 0; c < channels; c++) elev[c] = channels > 1 ? vMin + (c * (vMax - vMin)) / (channels - 1) : vMin;
  const az = new Float64Array(columns);
  for (let a = 0; a < columns; a++) az[a] = az0 + a * step;
  const ca = new Float64Array(columns), sa = new Float64Array(columns);
  for (let a = 0; a < columns; a++) {
    ca[a] = Math.cos(az[a] * DEG);
    sa[a] = Math.sin(az[a] * DEG);
  }
  const count = channels * columns;
  const dirs = new Float32Array(3 * count);
  for (let c = 0; c < channels; c++) {
    const ce = Math.cos(elev[c] * DEG), se = Math.sin(elev[c] * DEG);
    for (let a = 0; a < columns; a++) {
      const o = 3 * (c * columns + a);
      dirs[o] = ce * ca[a];
      dirs[o + 1] = ce * sa[a];
      dirs[o + 2] = se;
    }
  }
  const g = { channels, columns, count, elev, az, dirs };
  if (BEAM_CACHE.size >= 32) BEAM_CACHE.clear();
  BEAM_CACHE.set(key, g);
  return g;
}

/** Unit beam directions in the sensor frame, 3 per beam, channel-major (header). */
export function beamDirections(preset) {
  return beamGeometry(preset).dirs.slice();
}

export function beamCount(preset) {
  return beamGeometry(preset).count;
}

/** {channels, columns, elevationDeg (per channel), azimuthDeg (per column)}. */
export function beamAngles(preset) {
  const g = beamGeometry(preset);
  return { channels: g.channels, columns: g.columns, elevationDeg: g.elev.slice(), azimuthDeg: g.az.slice() };
}

/** {origin [x, y, z], R (row-major 3x3, sensor -> local)} of a sensor on a vehicle (header). */
export function sensorPose(vehiclePose, preset) {
  const v = poseValues(vehiclePose);
  const Rb = rotationMatrix(v.yaw, v.pitch, v.roll);
  const p = preset === undefined || preset === null ? null : presetOf(preset);
  const m = p && p.mount && typeof p.mount === 'object' ? p.mount : {};
  const mx = num(m.x, 0), my = num(m.y, 0), mz = num(m.z, 0);
  const Rm = rotationMatrix(num(m.yawDeg, 0) * DEG, num(m.pitchDeg, 0) * DEG, num(m.rollDeg, 0) * DEG);
  const origin = [
    v.x + Rb[0] * mx + Rb[1] * my + Rb[2] * mz,
    v.y + Rb[3] * mx + Rb[4] * my + Rb[5] * mz,
    v.z + Rb[6] * mx + Rb[7] * my + Rb[8] * mz,
  ];
  return { origin, R: mul3(Rb, Rm) };
}

// ------------------------------------------------------------------------------------------------ scan

const SCR = { n: 0 };

function scratch(n) {
  if (SCR.n < n) {
    const m = Math.max(n, 2 * SCR.n, 1024);
    SCR.n = m;
    SCR.dirs = new Float64Array(3 * m);
    SCR.t = new Float64Array(m);
    SCR.id = new Int32Array(m);
    SCR.cos = new Float64Array(m);
    SCR.pts = new Float32Array(3 * m);
    SCR.rg = new Float32Array(m);
    SCR.oid = new Int32Array(m);
    SCR.int = new Float32Array(m);
    SCR.beam = new Int32Array(m);
  }
  return SCR;
}

/** One LiDAR sweep (see Scan in the header). */
export function scan(bvh, preset, vehiclePose, rng, options) {
  const p = presetOf(preset);
  const g = beamGeometry(p);
  const opt = options && typeof options === 'object' ? options : {};
  const noisy = opt.noise !== false;
  const rand = typeof rng === 'function' ? rng : Math.random;
  const { origin, R } = sensorPose(vehiclePose, p);
  const rMin = Math.max(0, num(p.rangeMin, 0));
  const rMax = p.rangeMax === Infinity ? Infinity : num(p.rangeMax, 100);
  const sigma = noisy ? Math.max(0, num(p.noiseSigma, 0)) : 0;
  const dropCos = noisy ? num(p.dropoutCos, 0) : -Infinity;
  // the beams to cast: a column range, then an even subsample
  let sel = null;
  let nb = g.count;
  const cols = opt.columns;
  if (cols && typeof cols.length === 'number' && cols.length >= 2) {
    const c0 = clampInt(cols[0], 0, g.columns, 0);
    const c1 = clampInt(cols[1], 0, g.columns, g.columns);
    if (!(c0 === 0 && c1 === g.columns)) {
      const list = [];
      if (c1 >= c0) for (let a = c0; a < c1; a++) list.push(a);
      else {
        for (let a = c0; a < g.columns; a++) list.push(a);
        for (let a = 0; a < c1; a++) list.push(a);
      }
      nb = g.channels * list.length;
      sel = new Int32Array(nb);
      let k = 0;
      for (let c = 0; c < g.channels; c++) for (const a of list) sel[k++] = c * g.columns + a;
    }
  }
  const mb = Math.floor(num(opt.maxBeams, 0));
  if (mb > 0 && mb < nb) {
    const s2 = new Int32Array(mb);
    for (let k = 0; k < mb; k++) {
      const j = Math.floor(((k + 0.5) * nb) / mb);
      s2[k] = sel ? sel[j] : j;
    }
    sel = s2;
    nb = mb;
  }
  const S = scratch(Math.max(1, nb));
  const dirs = S.dirs;
  const sd = g.dirs;
  const [R0, R1, R2, R3, R4, R5, R6, R7, R8] = R;
  for (let k = 0; k < nb; k++) {
    const o = 3 * (sel ? sel[k] : k);
    const x = sd[o], y = sd[o + 1], z = sd[o + 2];
    dirs[3 * k] = R0 * x + R1 * y + R2 * z;
    dirs[3 * k + 1] = R3 * x + R4 * y + R5 * z;
    dirs[3 * k + 2] = R6 * x + R7 * y + R8 * z;
  }
  const T = S.t, ID = S.id, CS = S.cos;
  if (bvh && typeof bvh.raycastBatch === 'function' && nb > 0) {
    bvh.raycastBatch(origin, dirs.subarray(0, 3 * nb), 0, rMax, T, ID, CS);
  } else {
    T.fill(Infinity, 0, nb);
    ID.fill(-1, 0, nb);
    CS.fill(0, 0, nb);
  }
  const P = S.pts, RG = S.rg, OID = S.oid, IN = S.int, BM = S.beam;
  const [ox, oy, oz] = origin;
  let count = 0, misses = 0, dropped = 0, near = 0;
  let spare = 0, haveSpare = false;
  for (let k = 0; k < nb; k++) {
    const t = T[k];
    if (!(t < Infinity)) {
      misses++;
      continue;
    }
    if (t < rMin) {
      misses++;
      near++;
      continue;
    }
    const c = CS[k];
    if (c < dropCos) {
      dropped++;
      continue;
    }
    let r = t;
    if (sigma > 0) {
      let z;
      if (haveSpare) {
        z = spare;
        haveSpare = false;
      } else {
        const u = 1 - rand();
        const w = rand();
        const rr = Math.sqrt(-2 * Math.log(u > 0 ? u : 1e-300));
        z = rr * Math.cos(2 * Math.PI * w);
        spare = rr * Math.sin(2 * Math.PI * w);
        haveSpare = true;
      }
      r += sigma * z;
      if (r < rMin) r = rMin;
      else if (r > rMax) r = rMax;
    }
    P[3 * count] = ox + r * dirs[3 * k];
    P[3 * count + 1] = oy + r * dirs[3 * k + 1];
    P[3 * count + 2] = oz + r * dirs[3 * k + 2];
    RG[count] = r;
    OID[count] = ID[k];
    IN[count] = c;
    BM[count] = sel ? sel[k] : k;
    count++;
  }
  return {
    count, points: P.slice(0, 3 * count), ranges: RG.slice(0, count), ids: OID.slice(0, count),
    intensity: IN.slice(0, count), beam: BM.slice(0, count), beams: nb, misses, dropped, near, origin, R,
    preset: typeof p.key === 'string' ? p.key : null,
  };
}

// ------------------------------------------------------------------------------------------------ point map

const VOXEL_LIMIT = 1073741823;   // |voxel index| < 2^30

function hash3(ix, iy, iz) {
  let h = Math.imul(ix, 0x9e3779b1) ^ Math.imul(iy, 0x85ebca77) ^ Math.imul(iz, 0xc2b2ae3d);
  h ^= h >>> 15;
  h = Math.imul(h, 0x2c1b3c6d);
  h ^= h >>> 12;
  h = Math.imul(h, 0x297a2d39);
  h ^= h >>> 15;
  return h | 0;
}

export class PointMap {
  /** options: {voxel = 0.05 (m), capacity = 1500000 (voxels)}. */
  constructor(options) {
    const o = options && typeof options === 'object' ? options : {};
    const v = num(o.voxel, 0.05);
    this.voxel = v > 0 ? v : 0.05;
    this.capacity = clampInt(o.capacity, 1, 1 << 30, 1500000);
    this._inv = 1 / this.voxel;
    this._size = 0;
    this._head = -1;                                    // oldest
    this._tail = -1;                                    // newest
    this._slots = 0;
    this._alloc(Math.min(this.capacity, 1024));
  }

  get size() {
    return this._size;
  }

  _alloc(slots) {
    const n = this._size;
    const pts = new Float32Array(3 * slots);
    const keys = new Int32Array(3 * slots);
    const hs = new Int32Array(slots);
    const ids = new Int32Array(slots);
    const prev = new Int32Array(slots);
    const next = new Int32Array(slots);
    if (this._slots) {
      pts.set(this._pts.subarray(0, 3 * n));
      keys.set(this._keys.subarray(0, 3 * n));
      hs.set(this._hs.subarray(0, n));
      ids.set(this._ids.subarray(0, n));
      prev.set(this._prev.subarray(0, n));
      next.set(this._next.subarray(0, n));
    }
    this._pts = pts;
    this._keys = keys;
    this._hs = hs;
    this._ids = ids;
    this._prev = prev;
    this._next = next;
    this._slots = slots;
    let size = 16;
    while (size < 2 * slots) size *= 2;                 // load factor <= 1/2
    this._table = new Int32Array(size);                 // slot + 1, 0 = empty
    this._mask = size - 1;
    for (let s = 0; s < n; s++) {
      let pos = hs[s] & this._mask;
      while (this._table[pos] !== 0) pos = (pos + 1) & this._mask;
      this._table[pos] = s + 1;
    }
  }

  /** Removes a slot's entry from the table (linear probing, backward-shift deletion). */
  _unhash(s) {
    const table = this._table, mask = this._mask, hs = this._hs;
    let i = hs[s] & mask;
    while (table[i] !== s + 1) i = (i + 1) & mask;
    let j = i;
    for (;;) {
      j = (j + 1) & mask;
      const e = table[j];
      if (e === 0) break;
      const home = hs[e - 1] & mask;
      // the entry at j may stay if its home lies cyclically in (i, j]
      if (i <= j ? i < home && home <= j : i < home || home <= j) continue;
      table[i] = e;
      i = j;
    }
    table[i] = 0;
  }

  _unlink(s) {
    const p = this._prev[s], n = this._next[s];
    if (p >= 0) this._next[p] = n;
    else this._head = n;
    if (n >= 0) this._prev[n] = p;
    else this._tail = p;
  }

  _append(s) {
    this._prev[s] = this._tail;
    this._next[s] = -1;
    if (this._tail >= 0) this._next[this._tail] = s;
    else this._head = s;
    this._tail = s;
  }

  /** Adds count points (3 floats each) with their ids (may be null: -1). Returns the points taken. */
  add(points, ids, count) {
    if (!points || typeof points.length !== 'number') return 0;
    const avail = Math.floor(points.length / 3);
    const n = count === undefined || count === null ? avail : Math.min(avail, Math.max(0, Math.floor(num(count, 0))));
    const inv = this._inv;
    let taken = 0;
    for (let i = 0; i < n; i++) {
      const x = +points[3 * i], y = +points[3 * i + 1], z = +points[3 * i + 2];
      if (x - x !== 0 || y - y !== 0 || z - z !== 0) continue;
      const fx = Math.floor(x * inv), fy = Math.floor(y * inv), fz = Math.floor(z * inv);
      if (fx < -VOXEL_LIMIT || fx > VOXEL_LIMIT || fy < -VOXEL_LIMIT || fy > VOXEL_LIMIT
        || fz < -VOXEL_LIMIT || fz > VOXEL_LIMIT) continue;
      const ix = fx | 0, iy = fy | 0, iz = fz | 0;
      const h = hash3(ix, iy, iz);
      const id = ids && i < ids.length ? ids[i] | 0 : -1;
      taken++;
      // look the voxel up
      let table = this._table, mask = this._mask;
      const keys = this._keys, hs = this._hs;
      let pos = h & mask;
      let s = -1;
      for (;;) {
        const e = table[pos];
        if (e === 0) break;
        const c = e - 1;
        if (hs[c] === h && keys[3 * c] === ix && keys[3 * c + 1] === iy && keys[3 * c + 2] === iz) {
          s = c;
          break;
        }
        pos = (pos + 1) & mask;
      }
      if (s >= 0) {
        this._pts[3 * s] = x;
        this._pts[3 * s + 1] = y;
        this._pts[3 * s + 2] = z;
        this._ids[s] = id;
        if (s !== this._tail) {
          this._unlink(s);
          this._append(s);
        }
        continue;
      }
      // a new voxel: a fresh slot, more room, or the oldest voxel's slot
      if (this._size < this.capacity) {
        if (this._size === this._slots) this._alloc(Math.min(this.capacity, 2 * this._slots));
        s = this._size++;
      } else {
        s = this._head;
        this._unhash(s);
        this._unlink(s);
      }
      table = this._table;
      mask = this._mask;
      pos = h & mask;
      while (table[pos] !== 0) pos = (pos + 1) & mask;
      table[pos] = s + 1;
      const K = this._keys;
      K[3 * s] = ix;
      K[3 * s + 1] = iy;
      K[3 * s + 2] = iz;
      this._hs[s] = h;
      this._pts[3 * s] = x;
      this._pts[3 * s + 1] = y;
      this._pts[3 * s + 2] = z;
      this._ids[s] = id;
      this._append(s);
    }
    return taken;
  }

  /** {points (Float32Array, 3 per voxel), ids (Int32Array)}, oldest first. */
  toArrays() {
    const n = this._size;
    const points = new Float32Array(3 * n);
    const ids = new Int32Array(n);
    let k = 0;
    for (let s = this._head; s >= 0 && k < n; s = this._next[s]) {
      points[3 * k] = this._pts[3 * s];
      points[3 * k + 1] = this._pts[3 * s + 1];
      points[3 * k + 2] = this._pts[3 * s + 2];
      ids[k] = this._ids[s];
      k++;
    }
    return { points, ids };
  }

  clear() {
    this._size = 0;
    this._head = -1;
    this._tail = -1;
    this._table.fill(0);
  }
}

// ------------------------------------------------------------------------------------------------ IMU

/** {accel [ax, ay, az] (m/s^2, body frame, with gravity), gyro [gx, gy, gz] (rad/s, body rates)} (see the header). */
export function imuFrom(prev, cur, dt, rng, noise = IMU_NOISE) {
  const a = poseValues(prev);
  const b = poseValues(cur);
  const Rb = rotationMatrix(b.yaw, b.pitch, b.roll);
  let Rm = Rb;
  let gx = 0, gy = 0, gz = 0, ax = 0, ay = 0, az = 0;
  const h = Number(dt);
  if (h > 0 && Number.isFinite(h)) {
    const Ra = rotationMatrix(a.yaw, a.pitch, a.roll);
    const w = logRotation(mulT3(Ra, Rb));
    gx = w[0] / h;
    gy = w[1] / h;
    gz = w[2] / h;
    Rm = mul3(Ra, expRotation(0.5 * w[0], 0.5 * w[1], 0.5 * w[2]));
    const mx = (b.x - a.x) / h, my = (b.y - a.y) / h, mz = (b.z - a.z) / h;
    if (a.hasV && b.hasV) {
      ax = (b.vx - a.vx) / h;
      ay = (b.vy - a.vy) / h;
      az = (b.vz - a.vz) / h;
    } else if (b.hasV) {
      ax = (2 * (b.vx - mx)) / h;
      ay = (2 * (b.vy - my)) / h;
      az = (2 * (b.vz - mz)) / h;
    } else if (a.hasV) {
      ax = (2 * (mx - a.vx)) / h;
      ay = (2 * (my - a.vy)) / h;
      az = (2 * (mz - a.vz)) / h;
    }
  }
  const fz = az + GRAVITY;
  const accel = [
    Rm[0] * ax + Rm[3] * ay + Rm[6] * fz,
    Rm[1] * ax + Rm[4] * ay + Rm[7] * fz,
    Rm[2] * ax + Rm[5] * ay + Rm[8] * fz,
  ];
  const gyro = [gx, gy, gz];
  if (noise !== false) {
    const nz = noise && typeof noise === 'object' ? noise : IMU_NOISE;
    const sa = Math.max(0, num(nz.accelSigma, IMU_NOISE.accelSigma));
    const sg = Math.max(0, num(nz.gyroSigma, IMU_NOISE.gyroSigma));
    if (sa > 0 || sg > 0) {
      const f = typeof rng === 'function' ? rng : Math.random;
      for (let i = 0; i < 3; i++) accel[i] += sa * gaussian(f);
      for (let i = 0; i < 3; i++) gyro[i] += sg * gaussian(f);
    }
  }
  return { accel, gyro };
}

// ------------------------------------------------------------------------------------------------ proximity

/** The nearest horizontal distance per sector around the sensor (see the header). */
export function proximity(scanResult, sectors = 8, maxRange = Infinity, options) {
  const S = clampInt(sectors, 1, 4096, 8);
  const out = new Array(S).fill(Infinity);
  const r = scanResult && typeof scanResult === 'object' ? scanResult : null;
  if (!r || !r.points) return out;
  const n = Math.min(clampInt(r.count, 0, Number.MAX_SAFE_INTEGER, 0), Math.floor(r.points.length / 3));
  const o = Array.isArray(r.origin) || ArrayBuffer.isView(r.origin) ? r.origin : [0, 0, 0];
  const ox = num(o[0], 0), oy = num(o[1], 0);
  const R = r.R;
  const hx = R ? num(R[0], 1) : 1, hy = R ? num(R[3], 0) : 0;
  const heading = hx === 0 && hy === 0 ? 0 : Math.atan2(hy, hx);
  const lim = num(maxRange, Infinity);
  const opt = options && typeof options === 'object' ? options : {};
  const zMin = num(opt.zMin, -Infinity), zMax = num(opt.zMax, Infinity);
  const w = (2 * Math.PI) / S;
  const P = r.points;
  for (let i = 0; i < n; i++) {
    const z = P[3 * i + 2];
    if (!(z >= zMin && z <= zMax)) continue;
    const dx = P[3 * i] - ox, dy = P[3 * i + 1] - oy;
    const d = Math.hypot(dx, dy);
    if (!(d <= lim)) continue;
    let rel = (Math.atan2(dy, dx) - heading + 0.5 * w) / (2 * Math.PI);
    rel -= Math.floor(rel);
    let k = Math.floor(rel * S);
    if (k >= S) k = S - 1;
    if (d < out[k]) out[k] = d;
  }
  return out;
}
