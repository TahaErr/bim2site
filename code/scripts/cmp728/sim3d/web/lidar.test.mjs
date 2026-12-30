// Tests of lidar.js. Run from the project root: node --test scripts/cmp728/sim3d/web/lidar.test.mjs
// (or the quoted glob "scripts/cmp728/sim3d/web/*.test.mjs"). Synthetic geometry only; the last test prints timings.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GRAVITY, RAY_EPS, IMU_NOISE, THREE_TO_LOCAL, LIDAR_PRESETS,
  mulberry32, gaussian, rotationMatrix, TriangleBVH, boxTriangles,
  beamDirections, beamCount, beamAngles, sensorPose, scan, PointMap, imuFrom, proximity,
} from './lidar.js';

const DEG = Math.PI / 180;

// ------------------------------------------------------------------------------------------------ helpers

/** Two triangles of the quad a-b-c-d (a, b, c, d in order round it). */
function quad(a, b, c, d) {
  return [...a, ...b, ...c, ...a, ...c, ...d];
}

// face codes of an axis-aligned box: the face with outward normal -x, +x, -y, +y, -z, +z
const FACE = { x0: 3, x1: 4, y0: 5, y1: 6, z0: 1, z1: 2 };
// the axis of each face's normal
const FACE_AXIS = { [FACE.x0]: 0, [FACE.x1]: 0, [FACE.y0]: 1, [FACE.y1]: 1, [FACE.z0]: 2, [FACE.z1]: 2 };

/** The 12 triangles of the box [x0, x1] x [y0, y1] x [z0, z1], two per face, with the face codes as ids. */
function boxSoup(x0, y0, z0, x1, y1, z1) {
  const P = (x, y, z) => [x, y, z];
  const pos = [];
  const ids = [];
  const face = (code, ...q) => {
    pos.push(...quad(...q));
    ids.push(code, code);
  };
  face(FACE.x0, P(x0, y0, z0), P(x0, y1, z0), P(x0, y1, z1), P(x0, y0, z1));
  face(FACE.x1, P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1));
  face(FACE.y0, P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1));
  face(FACE.y1, P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1));
  face(FACE.z0, P(x0, y0, z0), P(x1, y0, z0), P(x1, y1, z0), P(x0, y1, z0));
  face(FACE.z1, P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1));
  return { pos: new Float32Array(pos), ids: new Int32Array(ids) };
}

const ROOM = [0, 0, 0, 10, 10, 3];
function roomBVH() {
  const { pos, ids } = boxSoup(...ROOM);
  return new TriangleBVH(pos, ids);
}

/** The exit of a ray from inside an axis-aligned box: {t, face, tie} (tie: two faces within 1e-9, an edge). */
function boxExit(o, d, b = ROOM) {
  let best = Infinity, second = Infinity, face = -1;
  const lo = [FACE.x0, FACE.y0, FACE.z0];
  const hi = [FACE.x1, FACE.y1, FACE.z1];
  for (let a = 0; a < 3; a++) {
    let t, f;
    if (d[a] > 0) { t = (b[3 + a] - o[a]) / d[a]; f = hi[a]; }
    else if (d[a] < 0) { t = (b[a] - o[a]) / d[a]; f = lo[a]; }
    else continue;
    if (t < best) { second = best; best = t; face = f; }
    else if (t < second) second = t;
  }
  return { t: best, face, tie: second - best < 1e-9 };
}

/**
 * Moller-Trumbore over every triangle, no tree: the module's documented tolerances and tie rule, and its arithmetic
 * (the same operations in the same order, times 1 / det), so that the t of each triangle is bit for bit the module's
 * and near-ties (overlapping coplanar triangles, a shared edge) resolve the same way. It checks the traversal.
 */
function bruteForce(pos, ids, o, d, tMin = 0, tMax = Infinity) {
  const n = pos.length / 9;
  const [ox, oy, oz] = o;
  const [dx, dy, dz] = d;
  const detEps = RAY_EPS.det * Math.sqrt(dx * dx + dy * dy + dz * dz);
  let best = tMax, tri = -1;
  for (let i = 0; i < n; i++) {
    const v = pos.subarray(9 * i, 9 * i + 9);
    if (!v.every(Number.isFinite)) continue;
    const ax = v[0], ay = v[1], az = v[2];
    const e1x = v[3] - ax, e1y = v[4] - ay, e1z = v[5] - az;
    const e2x = v[6] - ax, e2y = v[7] - ay, e2z = v[8] - az;
    const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < detEps) continue;
    const inv = 1 / det;
    const sx = ox - ax, sy = oy - ay, sz = oz - az;
    const u = (sx * px + sy * py + sz * pz) * inv;
    if (u < -RAY_EPS.bary || u > 1 + RAY_EPS.bary) continue;
    const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
    const w = (dx * qx + dy * qy + dz * qz) * inv;
    if (w < -RAY_EPS.bary || u + w > 1 + RAY_EPS.bary) continue;
    const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if (t < tMin || t > best) continue;
    if (t === best && tri >= 0) continue;          // exact ties keep the lower index (ascending loop)
    best = t;
    tri = i;
  }
  return tri < 0 ? null : { t: best + 0, tri, id: ids ? ids[tri] : tri };
}

function randomSoup(rng, n, span, size) {
  const pos = new Float32Array(9 * n);
  for (let i = 0; i < n; i++) {
    const c = [rng() * span, rng() * span, rng() * span];
    const s = size * (0.2 + rng());
    for (let v = 0; v < 3; v++) for (let a = 0; a < 3; a++) pos[9 * i + 3 * v + a] = c[a] + (rng() - 0.5) * s;
  }
  return pos;
}

function randomUnit(rng) {
  for (;;) {
    const d = [2 * rng() - 1, 2 * rng() - 1, 2 * rng() - 1];
    const L = Math.hypot(...d);
    if (L > 0.05 && L <= 1) return d.map((x) => x / L);
  }
}

function assertSameHit(a, b, msg) {
  if (b === null) {
    assert.equal(a, null, msg);
    return;
  }
  assert.ok(a, `${msg}: the BVH missed a hit at t = ${b.t}`);
  assert.ok(Math.abs(a.t - b.t) <= 1e-6, `${msg}: t ${a.t} vs ${b.t}`);
  assert.equal(a.tri, b.tri, msg);
  assert.equal(a.id, b.id, msg);
}

function checkNormal(h, d) {
  assert.ok(Math.abs(Math.hypot(h.nx, h.ny, h.nz) - 1) < 1e-9, 'the normal is unit');
  assert.ok(h.nx * d[0] + h.ny * d[1] + h.nz * d[2] <= 1e-12, 'the normal faces against the ray');
}

/** The local direction of beam b of a scan (as scan computes it). */
function beamDir(dirsS, R, b) {
  const x = dirsS[3 * b], y = dirsS[3 * b + 1], z = dirsS[3 * b + 2];
  return [R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z];
}

function stats(xs) {
  let m = 0;
  for (const x of xs) m += x;
  m /= xs.length;
  let v = 0;
  for (const x of xs) v += (x - m) ** 2;
  return { mean: m, std: Math.sqrt(v / (xs.length - 1)) };
}

// ------------------------------------------------------------------------------------------------ random numbers

test('mulberry32 gives the stages.js streams; gaussian has mean 0 and variance 1', () => {
  // reference values from stages.js mulberry32 (same algorithm and seed conversion)
  const ref = [
    [0, [0.26642920868471265, 0.0003297457005828619, 0.2232720274478197]],
    [42, [0.6011037519201636, 0.44829055899754167, 0.8524657934904099]],
    [-7, [0.43306733411736786, 0.32539576734416187, 0.5442695003002882]],
    ['kat', [0.2500440417788923, 0.9037606583442539, 0.6777520370669663]],
  ];
  for (const [seed, vals] of ref) {
    const r = mulberry32(seed);
    assert.deepEqual([r(), r(), r()], vals, `seed ${seed}`);
  }
  const r = mulberry32(5);
  const xs = [];
  for (let i = 0; i < 200000; i++) xs.push(gaussian(r));
  const s = stats(xs);
  assert.ok(Math.abs(s.mean) < 0.01, `mean ${s.mean}`);
  assert.ok(Math.abs(s.std - 1) < 0.01, `std ${s.std}`);
  assert.ok(xs.every(Number.isFinite));
  // the spare value is kept per generator: two interleaved generators give their own streams
  const a1 = mulberry32(9), a2 = mulberry32(9), b = mulberry32(10);
  const solo = [gaussian(a1), gaussian(a1), gaussian(a1), gaussian(a1)];
  const mixed = [];
  for (let i = 0; i < 4; i++) {
    mixed.push(gaussian(a2));
    gaussian(b);
  }
  assert.deepEqual(mixed, solo);
  assert.ok(Number.isFinite(gaussian()), 'a missing rng uses Math.random');
});

// ------------------------------------------------------------------------------------------------ BVH

test('BVH: the nearest hit equals brute force on random triangle soups and random rays', () => {
  const rng = mulberry32(2024);
  const soups = [];
  for (const [n, span, size] of [[1, 2, 1.5], [3, 2, 1.5], [9, 4, 2], [60, 6, 1.5], [700, 10, 1.2], [4000, 20, 1.5]]) {
    soups.push({ name: `random ${n}`, pos: randomSoup(rng, n, span, size) });
  }
  // clustered, planar (axis-aligned), duplicated (ties), degenerate and non-finite triangles
  const cl = randomSoup(rng, 800, 1, 0.3);
  soups.push({ name: 'clustered', pos: cl });
  const planar = randomSoup(rng, 500, 8, 1.5);
  for (let i = 0; i < 500; i++) for (let v = 0; v < 3; v++) planar[9 * i + 3 * v + 2] = (i % 3) * 0.5;
  soups.push({ name: 'planar', pos: planar });
  const half = randomSoup(rng, 300, 6, 1.5);
  const dup = new Float32Array(1800 * 3);
  dup.set(half, 0);
  dup.set(half, half.length);
  soups.push({ name: 'duplicates', pos: dup });
  const deg = randomSoup(rng, 400, 6, 1.5);
  for (let i = 0; i < 400; i += 5) {                // collinear and point triangles
    for (let a = 0; a < 3; a++) {
      deg[9 * i + 6 + a] = 2 * deg[9 * i + 3 + a] - deg[9 * i + a];
      if (i % 10 === 0) deg[9 * i + 3 + a] = deg[9 * i + 6 + a] = deg[9 * i + a];
    }
  }
  for (let i = 3; i < 400; i += 37) deg[9 * i + 4] = NaN;
  deg[9 * 7 + 8] = Infinity;
  soups.push({ name: 'degenerate', pos: deg });
  let total = 0, hits = 0;
  for (const s of soups) {
    const n = s.pos.length / 9;
    const ids = new Int32Array(n);
    for (let i = 0; i < n; i++) ids[i] = (i * 7919) % 1009 - 100;   // arbitrary codes, some negative
    const bvh = new TriangleBVH(s.pos, ids);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < s.pos.length; i++) {
      const x = s.pos[i];
      if (!Number.isFinite(x)) continue;
      lo[i % 3] = Math.min(lo[i % 3], x);
      hi[i % 3] = Math.max(hi[i % 3], x);
    }
    for (let r = 0; r < 1200; r++) {
      const o = [0, 1, 2].map((a) => lo[a] - 2 + (hi[a] - lo[a] + 4) * rng());
      let d;
      if (r % 2 === 0) {
        d = randomUnit(rng);
      } else {                                       // aimed at a random point of a random triangle
        const i = Math.floor(rng() * n);
        let u = rng(), v = rng();
        if (u + v > 1) { u = 1 - u; v = 1 - v; }
        const q = [0, 1, 2].map((a) => s.pos[9 * i + a] * (1 - u - v) + s.pos[9 * i + 3 + a] * u + s.pos[9 * i + 6 + a] * v);
        d = q.map((x, a) => x - o[a]);
        const L = Math.hypot(...d);
        if (!(L > 1e-6) || !Number.isFinite(L)) d = randomUnit(rng);
        else d = d.map((x) => x / L);
      }
      if (r % 7 === 3) d = d.map((x) => x * 3.5);   // a direction that is not unit
      const tMin = r % 3 === 0 ? 0 : 0.3 * rng();
      const tMax = r % 4 === 0 ? 2 + 10 * rng() : Infinity;
      const a = bvh.raycast(o[0], o[1], o[2], d[0], d[1], d[2], tMin, tMax);
      const b = bruteForce(s.pos, ids, o, d, tMin, tMax);
      assertSameHit(a, b, `${s.name} ray ${r}`);
      total++;
      if (a) {
        hits++;
        checkNormal(a, d);
        const p = [a.x, a.y, a.z];
        assert.ok(p.every((x, k) => Math.abs(x - (o[k] + a.t * d[k])) < 1e-9), `${s.name} ray ${r}: hit point ${p}`);
      }
    }
  }
  assert.ok(hits > 0.3 * total, `enough hits to mean something (${hits} of ${total})`);
});

test('BVH edge cases: parallel rays, origin on a triangle, zero direction components, tMin/tMax, empty trees', () => {
  // a ray parallel to a triangle, above it or in its plane, never hits it
  const tri = new TriangleBVH(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), new Int32Array([5]));
  assert.equal(tri.raycast(0.2, 0.2, 0.5, 1, 0, 0), null);
  assert.equal(tri.raycast(-1, 0.2, 0, 1, 0, 0), null, 'coplanar');
  assert.equal(tri.raycast(-1, 0.2, 1e-13, 1, 0, 0), null, 'nearly coplanar');
  assert.equal(tri.raycast(0.2, 0.2, 1, 0, 0, -1).id, 5);
  // near misses, an absolute check of the barycentric tolerance (bruteForce reads RAY_EPS, so it cannot pin it):
  // vertical rays 0.1 mm outside each edge of a 10 m triangle miss it, and 0.1 mm inside they hit it
  const big = new TriangleBVH(new Float32Array([0, 0, 0, 10, 0, 0, 0, 10, 0]), new Int32Array([6]));
  const gap = 1e-4, diag = gap / Math.SQRT2;
  // (outside, inside) in plan, at the edges y = 0, x = 0 and x + y = 10
  const nearEdges = [[[5, -gap], [5, gap]], [[-gap, 5], [gap, 5]], [[5 + diag, 5 + diag], [5 - diag, 5 - diag]]];
  for (const [out, inside] of nearEdges) {
    assert.equal(big.raycast(out[0], out[1], 1, 0, 0, -1), null, `0.1 mm outside an edge, at ${out}`);
    const hit = big.raycast(inside[0], inside[1], 1, 0, 0, -1);
    assert.ok(hit && hit.id === 6 && Math.abs(hit.t - 1) < 1e-12, `0.1 mm inside an edge, at ${inside}`);
  }
  // origin on a triangle: tMin = 0 reports it at t = 0, a tMin above 0 skips it
  const floorCeil = new TriangleBVH(new Float32Array([
    ...quad([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]),
    ...quad([0, 0, 2], [1, 0, 2], [1, 1, 2], [0, 1, 2]),
  ]), new Int32Array([1, 1, 2, 2]));
  let h = floorCeil.raycast(0.25, 0.3, 0, 0, 0, 1, 0, Infinity);
  assert.equal(h.t, 0);
  assert.equal(h.id, 1);
  h = floorCeil.raycast(0.25, 0.3, 0, 0, 0, 1, 1e-9, Infinity);
  assert.equal(h.id, 2);
  assert.ok(Math.abs(h.t - 2) < 1e-12);
  assert.deepEqual([h.nx, h.ny, h.nz].map((x) => x + 0), [0, 0, -1], 'the ceiling seen from below faces down');
  assert.equal(floorCeil.raycast(0.25, 0.3, 0, 0, 0, -1, 1e-9, Infinity), null);
  // tMin and tMax are inclusive limits
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 0, 1).t, 1, 'a hit at exactly tMax counts');
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 0, 0.999), null);
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 1, 10).t, 1, 'a hit at exactly tMin counts');
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 1.001, 10).id, 2);
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 3.001, 10), null);
  assert.equal(floorCeil.raycast(0.5, 0.5, -1, 0, 0, 1, 5, 2), null, 'tMax < tMin');
  // axis-aligned rays with zero (and negative zero) components, also along the box planes (0 * Infinity = NaN)
  const lattice = [];
  const lids = [];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      for (let k = 0; k < 3; k++) {
        const b = boxSoup(2 * i, 2 * j, 2 * k, 2 * i + 1, 2 * j + 1, 2 * k + 1);
        lattice.push(...b.pos);
        for (const c of b.ids) lids.push(100 * (9 * i + 3 * j + k) + c);
      }
    }
  }
  const lpos = new Float32Array(lattice);
  const lid = new Int32Array(lids);
  const lb = new TriangleBVH(lpos, lid);
  const coords = [-1, 0, 0.5, 1, 1.5, 2, 2.25, 3, 4.5, 5, 6];
  const axisDirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [-0, -0, 1], [1, -0, -0],
    [-0, 1, 0], [0.5, 0.5, 0], [0, -0.6, 0.8]];
  let checked = 0, lhits = 0;
  for (const d of axisDirs) {
    for (const y of coords) {
      for (const z of coords) {
        for (const x of [-1, 0, 3]) {
          const o = d[0] !== 0 ? [x, y, z] : d[1] !== 0 ? [y, x, z] : [y, z, x];
          const a = lb.raycast(o[0], o[1], o[2], d[0], d[1], d[2]);
          const b = bruteForce(lpos, lid, o, d);
          assertSameHit(a, b, `axis ray o ${o} d ${d}`);
          checked++;
          if (a) lhits++;
        }
      }
    }
  }
  assert.ok(lhits > checked / 4, `${lhits} of ${checked}`);
  // a ray along the plane y = 0 of a cube's -y face hits the -x face's edge
  const cube = boxSoup(0, 0, 0, 1, 1, 1);
  const cb = new TriangleBVH(cube.pos, cube.ids);
  h = cb.raycast(-1, 0, 0.5, 1, 0, 0);
  assert.equal(h.id, FACE.x0);
  assert.equal(h.t, 1);
  h = cb.raycast(-1, 0, 0.5, 1, -0, 0);
  assert.equal(h.id, FACE.x0);
  // empty trees and invalid rays
  for (const e of [new TriangleBVH(new Float32Array(0), new Int32Array(0)), new TriangleBVH(),
    new TriangleBVH(new Float32Array([NaN, 0, 0, 1, 0, 0, 0, 1, 0]))]) {
    assert.equal(e.triangleCount, 0);
    assert.equal(e.nodeCount, 0);
    assert.equal(e.bounds, null);
    assert.equal(e.raycast(0, 0, 0, 1, 0, 0), null);
    const outT = new Float32Array(2).fill(7), outId = new Int32Array(2).fill(7), outCos = new Float32Array(2).fill(7);
    assert.equal(e.raycastBatch([0, 0, 0], new Float32Array([1, 0, 0, 0, 1, 0]), 0, 10, outT, outId, outCos), 0);
    assert.deepEqual([...outT], [Infinity, Infinity]);
    assert.deepEqual([...outId], [-1, -1]);
    assert.deepEqual([...outCos], [0, 0]);
  }
  assert.equal(cb.raycast(0.5, 0.5, -1, 0, 0, 0), null, 'zero direction');
  assert.equal(cb.raycast(NaN, 0.5, -1, 0, 0, 1), null, 'NaN origin');
  assert.equal(cb.raycast(0.5, 0.5, -1, 0, Infinity, 1), null, 'infinite direction');
  assert.throws(() => new TriangleBVH(new Float32Array(10)), TypeError);
  assert.throws(() => new TriangleBVH(new Float32Array(18), new Int32Array(1)), TypeError);
  // ids default to the triangle index; the tree is deterministic
  const r = mulberry32(3);
  const soup = randomSoup(r, 500, 5, 1);
  const t1 = new TriangleBVH(soup), t2 = new TriangleBVH(Array.from(soup));
  assert.equal(t1.nodeCount, t2.nodeCount);
  assert.equal(t1.triangleCount, 500);
  assert.ok(t1.depth > 0 && t1.depth < 40);
  for (let i = 0; i < 200; i++) {
    const o = [r() * 5, r() * 5, -3], d = randomUnit(r);
    const a = t1.raycast(...o, ...d);
    assert.deepEqual(a, t2.raycast(...o, ...d));
    if (a) assert.equal(a.id, a.tri);
  }
});

test('BVH: a ray through a unit cube made of 12 triangles hits the right face', () => {
  const { pos, ids } = boxSoup(0, 0, 0, 1, 1, 1);
  assert.equal(pos.length, 12 * 9);
  const bvh = new TriangleBVH(pos, ids);
  assert.equal(bvh.triangleCount, 12);
  assert.deepEqual(bvh.bounds, [0, 0, 0, 1, 1, 1]);
  const cases = [
    // origin, direction, face, t, outward normal of the face hit
    [[-2, 0.5, 0.5], [1, 0, 0], FACE.x0, 2, [-1, 0, 0]],
    [[3, 0.3, 0.7], [-1, 0, 0], FACE.x1, 2, [1, 0, 0]],
    [[0.2, -1, 0.9], [0, 1, 0], FACE.y0, 1, [0, -1, 0]],
    [[0.6, 4, 0.1], [0, -1, 0], FACE.y1, 3, [0, 1, 0]],
    [[0.7, 0.2, -0.5], [0, 0, 1], FACE.z0, 0.5, [0, 0, -1]],
    [[0.5, 0.5, 2], [0, 0, -1], FACE.z1, 1, [0, 0, 1]],
    [[-1, -1, 0.5], [Math.SQRT1_2, Math.SQRT1_2, 0].map((x) => x * 1), null, Math.SQRT2, null],   // the vertical edge
    [[-1, 0.4, 0.6], [1, 0.1, 0.05], FACE.x0, 1, [-1, 0, 0]],
  ];
  for (const [o, d, face, t, n] of cases) {
    const h = bvh.raycast(...o, ...d);
    assert.ok(h, `ray ${o} ${d}`);
    assert.ok(Math.abs(h.t - t) < 1e-12, `t ${h.t} vs ${t}`);
    if (face !== null) {
      assert.equal(h.id, face);
      assert.deepEqual([h.nx, h.ny, h.nz].map((x) => Math.round(x * 1e12) / 1e12 + 0), n);
    } else {
      assert.ok(h.id === FACE.x0 || h.id === FACE.y0, 'the edge belongs to one of its two faces');
    }
  }
  // from inside, the far face is hit and its normal faces back against the ray (both sides count)
  const h = bvh.raycast(0.5, 0.5, 0.5, 1, 0, 0);
  assert.equal(h.id, FACE.x1);
  assert.equal(h.t, 0.5);
  assert.deepEqual([h.nx + 0, h.ny + 0, h.nz + 0], [-1, 0, 0]);
  // the same cube from boxTriangles (stages.js box parts) through fromMeshes, and a turned box
  const viaBox = TriangleBVH.fromMeshes([{ box: { cx: 0.5, cy: 0.5, cz: 0.5, sx: 1, sy: 1, sz: 1, yaw: 0 }, id: 9 }]);
  assert.equal(viaBox.triangleCount, 12);
  assert.equal(viaBox.raycast(-2, 0.5, 0.5, 1, 0, 0).t, 2);
  const tb = boxTriangles({ cx: 0, cy: 0, cz: 1, sx: 4, sy: 1, sz: 2, yaw: 30 * DEG });
  // every face is wound outwards: its normal points away from the centre
  for (let i = 0; i < 12; i++) {
    const v = Array.from(tb.subarray(9 * i, 9 * i + 9));
    const e1 = [v[3] - v[0], v[4] - v[1], v[5] - v[2]], e2 = [v[6] - v[0], v[7] - v[1], v[8] - v[2]];
    const nrm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const c = [(v[0] + v[3] + v[6]) / 3, (v[1] + v[4] + v[7]) / 3, (v[2] + v[5] + v[8]) / 3 - 1];
    assert.ok(nrm[0] * c[0] + nrm[1] * c[1] + nrm[2] * c[2] > 0, `face ${i} wound outwards`);
  }
  const turned = new TriangleBVH(tb);
  const dir = [Math.cos(30 * DEG), Math.sin(30 * DEG), 0];   // along the box's long axis from the centre
  assert.ok(Math.abs(turned.raycast(0, 0, 1, ...dir).t - 2) < 1e-6);
  const side = [-Math.sin(30 * DEG), Math.cos(30 * DEG), 0];
  assert.ok(Math.abs(turned.raycast(0, 0, 1, ...side).t - 0.5) < 1e-6);
});

test('raycastBatch matches raycast and reports |cos| of the incidence angle', () => {
  const rng = mulberry32(77);
  const pos = randomSoup(rng, 2000, 12, 1.5);
  const ids = new Int32Array(2000).map((_, i) => i % 17);
  const bvh = new TriangleBVH(pos, ids);
  const n = 3000;
  const dirs = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) dirs.set(randomUnit(rng), 3 * i);
  const o = [6, 6, 6];
  const outT = new Float64Array(n), outId = new Int32Array(n), outCos = new Float32Array(n);
  const hits = bvh.raycastBatch(o, dirs, 0.1, 9, outT, outId, outCos);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const d = [dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]];
    const h = bvh.raycast(...o, ...d, 0.1, 9);
    if (!h) {
      assert.equal(outT[i], Infinity);
      assert.equal(outId[i], -1);
      assert.equal(outCos[i], 0);
      continue;
    }
    count++;
    assert.equal(outT[i], h.t);
    assert.equal(outId[i], h.id);
    const c = Math.abs(h.nx * d[0] + h.ny * d[1] + h.nz * d[2]) / Math.hypot(...d);
    assert.ok(Math.abs(outCos[i] - c) < 1e-6, `cos ${outCos[i]} vs ${c}`);
    assert.ok(outCos[i] >= 0 && outCos[i] <= 1);
  }
  assert.equal(hits, count);
  assert.ok(hits > 300);
  // outCos may be left out; Float32 outputs work
  const t32 = new Float32Array(n);
  assert.equal(bvh.raycastBatch(o, dirs, 0.1, 9, t32, outId, null), hits);
  for (let i = 0; i < n; i++) assert.equal(t32[i], Math.fround(outT[i]));
});

test('fromMeshes: interleaved geometry.bin vertices, indexed meshes, matrices, stages.js boxes and bars', () => {
  // geometry.bin layout: 8 floats per vertex; a quad at z = 1 (x, y in [0, 2]) after 3 unrelated vertices
  const quadV = [[0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 0, 1], [2, 2, 1], [0, 2, 1]];
  const f32 = new Float32Array(8 * 9);
  for (let i = 0; i < 3; i++) f32.set([50, 50, 50, 0, 0, 1, 0, 0], 8 * i);
  quadV.forEach((p, i) => f32.set([...p, 0, 0, 1, p[0], p[1]], 8 * (3 + i)));
  let b = TriangleBVH.fromMeshes([{ positions: f32, stride: 8, first: 3, count: 6, id: 42 }]);
  assert.equal(b.triangleCount, 2);
  let h = b.raycast(1.5, 0.5, 0, 0, 0, 1);
  assert.equal(h.id, 42);
  assert.equal(h.t, 1);
  assert.equal(b.raycast(50.1, 50.1, 0, 0, 0, 1), null, 'the vertices before `first` are not used');
  // indexed, with per-triangle ids
  b = TriangleBVH.fromMeshes([{ positions: [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], index: [0, 1, 2, 0, 2, 3], ids: [7, 8] }]);
  assert.equal(b.raycast(0.9, 0.1, 1, 0, 0, -1).id, 7);
  assert.equal(b.raycast(0.1, 0.9, 1, 0, 0, -1).id, 8);
  // a three.js-frame mesh (x, z, -y) taken back to the local frame by THREE_TO_LOCAL: a ceiling at local z = 2
  const local = [[0, 0, 2], [4, 0, 2], [4, 4, 2]];
  const three = local.flatMap(([x, y, z]) => [x, z, -y]);
  b = TriangleBVH.fromMeshes([{ positions: three, matrix: THREE_TO_LOCAL, id: 3 }]);
  h = b.raycast(3, 1, 0, 0, 0, 1);
  assert.equal(h.id, 3);
  assert.ok(Math.abs(h.t - 2) < 1e-12);
  // boxes and bars (stages.js parts); a missing id is the item's position in the list
  b = TriangleBVH.fromMeshes([
    { box: { cx: 5, cy: 0, cz: 1, sx: 0.2, sy: 2, sz: 2, yaw: 0 }, id: 11 },
    { bar: { x: 3, y: 0, z0: 0, z1: 1.2, size: 0.02, yaw: 0.3 } },
    null,
    { box: { cx: NaN } },
  ]);
  assert.equal(b.triangleCount, 24);
  h = b.raycast(0, 0, 1.5, 1, 0, 0);
  assert.equal(h.id, 11, 'above the 1.2 m bar the ray reaches the box');
  assert.ok(Math.abs(h.t - 4.9) < 1e-6);
  h = b.raycast(0, 0, 0.5, 1, 0, 0);
  assert.equal(h.id, 1, 'the bar (item 1, no id)');
  assert.ok(Math.abs(h.t - 3) < 0.02);
  assert.equal(b.raycast(0, 0, 1.25, 1, 0, 0).id, 11, 'just above the bar');
  assert.equal(b.raycast(0, 0, 1.15, 1, 0, 0).id, 1, 'just below its top');
});

// ------------------------------------------------------------------------------------------------ presets, beams, poses

test('presets: the documented beam counts and angles, frozen, with Turkish names', () => {
  assert.ok(Object.isFrozen(LIDAR_PRESETS));
  for (const p of Object.values(LIDAR_PRESETS)) {
    assert.ok(Object.isFrozen(p) && Object.isFrozen(p.mount));
    assert.equal(LIDAR_PRESETS[p.key], p);
  }
  assert.equal(LIDAR_PRESETS.ugv_3d.name, 'Kara aracı 3B LiDAR (16 kanal)');
  assert.equal(LIDAR_PRESETS.ugv_2d.name, "Kara aracı 2B güvenlik LiDAR'ı");
  assert.equal(LIDAR_PRESETS.drone_3d.name, 'Drone 3B LiDAR (32 kanal, aşağı bakan)');
  const u3 = LIDAR_PRESETS.ugv_3d, u2 = LIDAR_PRESETS.ugv_2d, d3 = LIDAR_PRESETS.drone_3d;
  assert.deepEqual([u3.rangeMin, u3.rangeMax, u3.noiseSigma, u3.dropoutCos, u3.rateHz], [0.3, 60, 0.015, 0.08, 10]);
  assert.deepEqual({ ...u3.mount }, { x: 0.1, y: 0, z: 0.75, yawDeg: 0, pitchDeg: 0, rollDeg: 0 });
  assert.deepEqual([u2.rangeMin, u2.rangeMax, u2.noiseSigma, u2.dropoutCos, u2.rateHz], [0.1, 25, 0.01, 0.05, 15]);
  assert.deepEqual({ ...u2.mount }, { x: 0.3, y: 0, z: 0.25, yawDeg: 0, pitchDeg: 0, rollDeg: 0 });
  assert.deepEqual([d3.rangeMin, d3.rangeMax, d3.noiseSigma, d3.dropoutCos, d3.rateHz], [0.1, 70, 0.02, 0.08, 10]);
  assert.deepEqual({ ...d3.mount }, { x: 0, y: 0, z: -0.12, yawDeg: 0, pitchDeg: 0, rollDeg: 0 });

  assert.equal(beamCount('ugv_3d'), 16 * 900);
  assert.equal(beamCount(LIDAR_PRESETS.ugv_2d), 1 * 1081);
  assert.equal(beamCount('drone_3d'), 32 * 720);
  const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;
  let A = beamAngles('ugv_3d');
  assert.equal(A.channels, 16);
  assert.equal(A.columns, 900);
  A.elevationDeg.forEach((e, c) => assert.ok(near(e, -15 + 2 * c), `channel ${c}: ${e}`));
  A.azimuthDeg.forEach((a, i) => assert.ok(near(a, -180 + 0.4 * i, 1e-9)));
  assert.ok(near(A.azimuthDeg[450], 0) && near(A.azimuthDeg[899], 179.6));
  A = beamAngles('ugv_2d');
  assert.deepEqual([A.channels, A.columns, A.elevationDeg[0]], [1, 1081, 0]);
  assert.deepEqual([A.azimuthDeg[0], A.azimuthDeg[540], A.azimuthDeg[1080]], [-135, 0, 135]);
  A = beamAngles('drone_3d');
  assert.deepEqual([A.channels, A.columns], [32, 720]);
  assert.ok(near(A.elevationDeg[0], -52) && near(A.elevationDeg[31], 7) && near(A.elevationDeg[1], -52 + 59 / 31));
  assert.ok(near(A.azimuthDeg[0], -180) && near(A.azimuthDeg[719], 179.5));
  // channel-major unit directions: beam c * columns + a
  for (const key of Object.keys(LIDAR_PRESETS)) {
    const D = beamDirections(key);
    const G = beamAngles(key);
    assert.equal(D.length, 3 * beamCount(key));
    for (let c = 0; c < G.channels; c++) {
      for (let a = 0; a < G.columns; a += 37) {
        const i = c * G.columns + a;
        const el = G.elevationDeg[c] * DEG, az = G.azimuthDeg[a] * DEG;
        const want = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
        for (let k = 0; k < 3; k++) assert.ok(Math.abs(D[3 * i + k] - want[k]) < 1e-7);
        assert.ok(Math.abs(Math.hypot(D[3 * i], D[3 * i + 1], D[3 * i + 2]) - 1) < 1e-6);
      }
    }
  }
  // a custom preset: one channel sits at vMin; a 360 deg field of view excludes +180
  const custom = { channels: 1, vMinDeg: -3, vMaxDeg: 9, hFovDeg: 360, hResDeg: 1 };
  A = beamAngles(custom);
  assert.deepEqual([A.channels, A.columns, A.elevationDeg[0], A.azimuthDeg[0], A.azimuthDeg[359]], [1, 360, -3, -180, 179]);
  assert.throws(() => beamCount('no_such_lidar'), TypeError);
});

test('sensorPose: yaw 90 deg maps the forward axis to +y; pitch is nose-up, roll right side down; the mount turns with the body', () => {
  const apply = (R, v) => [0, 1, 2].map((i) => R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2]);
  const close = (a, b, tol = 1e-12) => a.every((x, i) => Math.abs(x - b[i]) <= tol);
  let s = sensorPose({ x: 2, y: 3, z: 0.5, yaw: Math.PI / 2 }, 'ugv_3d');
  assert.ok(close(apply(s.R, [1, 0, 0]), [0, 1, 0]), 'forward -> +y');
  assert.ok(close(apply(s.R, [0, 1, 0]), [-1, 0, 0]), 'left -> -x');
  assert.ok(close(s.origin, [2, 3.1, 1.25]), `mount 0.1 m forward is +y: ${s.origin}`);
  s = sensorPose({ x: 2, y: 3, z: 0.5, psi: Math.PI / 2 }, 'ugv_3d');
  assert.ok(close(s.origin, [2, 3.1, 1.25]), 'psi is accepted for yaw');
  // pitch positive nose-up, roll positive right side down
  const p = 0.3, r = 0.2;
  s = sensorPose({ pitch: p }, null);
  assert.ok(close(apply(s.R, [1, 0, 0]), [Math.cos(p), 0, Math.sin(p)]));
  s = sensorPose({ roll: r }, null);
  const right = apply(s.R, [0, -1, 0]);
  assert.ok(right[2] < 0 && Math.abs(right[2] + Math.sin(r)) < 1e-12, 'the right side goes down');
  // a drone's sensor 0.12 m under its centre stays under it whatever the yaw
  s = sensorPose({ x: 1, y: 1, z: 5, yaw: 1.234 }, 'drone_3d');
  assert.ok(close(s.origin, [1, 1, 4.88]));
  // mount angles (degrees) compose after the body: a sensor turned 90 deg left looks along the body's left axis
  const side = { ...LIDAR_PRESETS.ugv_2d, mount: { x: 0, y: 0.2, z: 0.4, yawDeg: 90, pitchDeg: -10, rollDeg: 0 } };
  s = sensorPose({ x: 0, y: 0, z: 0, yaw: Math.PI }, side);
  const fwd = apply(s.R, [1, 0, 0]);
  assert.ok(close(fwd, [0, -Math.cos(10 * DEG), -Math.sin(10 * DEG)]), `${fwd}`);
  assert.ok(close(s.origin, [0, -0.2, 0.4]));
  // the mount's roll (degrees, right side down) lifts the sensor's left side: rollDeg 90 takes sensor +y to +z and
  // sensor +z to the body's right (-y), which a body yaw of 90 deg then turns to local +x
  const rolled = { mount: { x: 0, y: 0, z: 0, yawDeg: 0, pitchDeg: 0, rollDeg: 90 } };
  s = sensorPose({}, rolled);
  assert.ok(close(apply(s.R, [0, 1, 0]), [0, 0, 1]), `rolled mount, sensor +y: ${s.R}`);
  assert.ok(close(apply(s.R, [0, 0, 1]), [0, -1, 0]), `rolled mount, sensor +z: ${s.R}`);
  s = sensorPose({ yaw: Math.PI / 2 }, rolled);
  assert.ok(close(apply(s.R, [0, 1, 0]), [0, 0, 1]), `rolled mount, yaw 90 deg, sensor +y: ${s.R}`);
  assert.ok(close(apply(s.R, [0, 0, 1]), [1, 0, 0]), `rolled mount, yaw 90 deg, sensor +z: ${s.R}`);
  // orthonormal, determinant +1, the order yaw-pitch-roll
  const rng = mulberry32(4);
  for (let i = 0; i < 100; i++) {
    const [y, pp, rr] = [rng() * 7 - 3.5, rng() * 3 - 1.5, rng() * 6 - 3];
    const R = rotationMatrix(y, pp, rr);
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        const dot = R[a] * R[b] + R[3 + a] * R[3 + b] + R[6 + a] * R[6 + b];
        assert.ok(Math.abs(dot - (a === b ? 1 : 0)) < 1e-12);
      }
    }
    const det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
    assert.ok(Math.abs(det - 1) < 1e-12);
    assert.ok(close([R[0], R[3], R[6]], [Math.cos(y) * Math.cos(pp), Math.sin(y) * Math.cos(pp), Math.sin(pp)]));
  }
  s = sensorPose(undefined, null);
  assert.deepEqual(s.origin, [0, 0, 0]);
  assert.deepEqual(s.R.map((x) => x + 0), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});

// ------------------------------------------------------------------------------------------------ scans

test('scan from the centre of a closed 10 x 10 x 3 m room: ranges near 5 m at 0/90/180/270 deg, floor and ceiling where expected', () => {
  const bvh = roomBVH();
  // ugv_3d: the sensor at the centre (5, 5, 1.5): mount 0.1 m forward and 0.75 m up
  let s = scan(bvh, 'ugv_3d', { x: 4.9, y: 5, z: 0.75, yaw: 0 }, null, { noise: false });
  assert.deepEqual(s.origin, [5, 5, 1.5]);
  assert.equal(s.beams, 14400);
  assert.deepEqual([s.count, s.misses, s.dropped, s.near], [14400, 0, 0, 0], 'a closed room returns every beam');
  assert.equal(s.preset, 'ugv_3d');
  const D3 = beamDirections('ugv_3d');
  const byFace = {};
  for (let i = 0; i < s.count; i++) {
    const d = beamDir(D3, s.R, s.beam[i]);
    const e = boxExit(s.origin, d);
    assert.ok(Math.abs(s.ranges[i] - e.t) < 1e-5, `beam ${s.beam[i]}: ${s.ranges[i]} vs ${e.t}`);
    if (!e.tie) {
      assert.equal(s.ids[i], e.face, `beam ${s.beam[i]}`);
      // the intensity is |cos| of the incidence angle: the beam's component along the normal of the face it meets
      const c = Math.abs(d[FACE_AXIS[e.face]]);
      assert.ok(Math.abs(s.intensity[i] - c) < 1e-6, `beam ${s.beam[i]}: intensity ${s.intensity[i]} vs ${c}`);
    }
    for (let k = 0; k < 3; k++) assert.ok(Math.abs(s.points[3 * i + k] - (s.origin[k] + e.t * d[k])) < 1e-4);
    assert.ok(s.intensity[i] > 0 && s.intensity[i] <= 1);
    byFace[s.ids[i]] = (byFace[s.ids[i]] || 0) + 1;
  }
  // the -15 and -13 deg channels reach the floor away from the walls' middles (366 + 106 beams), the ceiling alike
  assert.ok(byFace[FACE.z0] > 400 && byFace[FACE.z1] > 400, `floor and ceiling returns ${JSON.stringify(byFace)}`);
  const at = (channel, column) => {
    const i = Array.prototype.indexOf.call(s.beam, channel * 900 + column);
    assert.ok(i >= 0);
    return { r: s.ranges[i], id: s.ids[i], h: Math.hypot(s.points[3 * i] - 5, s.points[3 * i + 1] - 5), z: s.points[3 * i + 2] };
  };
  // azimuth 0, 90, 180 (= -180), 270 (= -90) deg are columns 450, 675, 0, 225; channels 7 and 8 are -1 and +1 deg
  for (const [column, face] of [[450, FACE.x1], [675, FACE.y1], [0, FACE.x0], [225, FACE.y0]]) {
    for (const ch of [7, 8]) {
      const b = at(ch, column);
      assert.equal(b.id, face);
      assert.ok(Math.abs(b.h - 5) < 1e-5, `horizontal distance ${b.h}`);
      assert.ok(Math.abs(b.r - 5 / Math.cos(DEG)) < 1e-5, `range ${b.r}`);
    }
  }
  // towards a corner (azimuth 44.8 deg) the lowest channel (-15 deg) meets the floor and the highest the ceiling
  let b = at(0, 562);
  assert.equal(b.id, FACE.z0);
  assert.ok(Math.abs(b.z) < 1e-5 && Math.abs(b.r - 1.5 / Math.sin(15 * DEG)) < 1e-5);
  b = at(15, 562);
  assert.equal(b.id, FACE.z1);
  assert.ok(Math.abs(b.z - 3) < 1e-5);
  // but straight at a wall (azimuth 0) the +-15 deg channels still hit the wall, below the ceiling
  b = at(15, 450);
  assert.equal(b.id, FACE.x1);
  assert.ok(Math.abs(b.z - (1.5 + 5 * Math.tan(15 * DEG))) < 1e-5);

  // ugv_2d: one horizontal channel over 270 deg; exactly 5 m at 0 and +-90 deg
  s = scan(bvh, 'ugv_2d', { x: 4.7, y: 5, z: 1.25, yaw: 0 }, null, { noise: false });
  assert.deepEqual(s.origin, [5, 5, 1.5]);
  assert.deepEqual([s.beams, s.count], [1081, 1081]);
  for (const [column, face] of [[540, FACE.x1], [900, FACE.y1], [180, FACE.y0]]) {
    const i = Array.prototype.indexOf.call(s.beam, column);
    assert.equal(s.ids[i], face);
    assert.ok(Math.abs(s.ranges[i] - 5) < 1e-6, `${s.ranges[i]}`);
    assert.ok(Math.abs(s.points[3 * i + 2] - 1.5) < 1e-6);
  }
  // facing +y (yaw 90 deg), azimuth 0 looks at the y = 10 wall
  s = scan(bvh, 'ugv_2d', { x: 5, y: 4.7, z: 1.25, yaw: Math.PI / 2 }, null, { noise: false });
  let i0 = Array.prototype.indexOf.call(s.beam, 540);
  assert.equal(s.ids[i0], FACE.y1);
  assert.ok(Math.abs(s.ranges[i0] - 5) < 1e-6);

  // drone_3d at the centre: its lowest channel (-52 deg) meets the floor all round, 1.5 / sin(52 deg) away
  s = scan(bvh, 'drone_3d', { x: 5, y: 5, z: 1.62, yaw: 0.4 }, null, { noise: false });
  assert.ok(Math.abs(s.origin[2] - 1.5) < 1e-12);
  assert.equal(s.count, 23040);
  let low = 0;
  for (let i = 0; i < s.count; i++) {
    if (s.beam[i] >= 720) continue;
    low++;
    assert.equal(s.ids[i], FACE.z0);
    assert.ok(Math.abs(s.ranges[i] - 1.5 / Math.sin(52 * DEG)) < 1e-5);
    assert.ok(Math.abs(s.points[3 * i + 2]) < 1e-5);
    assert.ok(Math.abs(s.intensity[i] - Math.sin(52 * DEG)) < 1e-6, `the floor 52 deg down: ${s.intensity[i]}`);
  }
  assert.equal(low, 720);
});

test('scan: the range noise has the preset sigma; returns at grazing incidence are dropped', () => {
  const bvh = roomBVH();
  for (const [key, pose] of [['ugv_3d', { x: 4.9, y: 5, z: 0.75 }], ['ugv_2d', { x: 4.7, y: 5, z: 1.25 }],
    ['drone_3d', { x: 5, y: 5, z: 1.62 }]]) {
    const P = LIDAR_PRESETS[key];
    const D = beamDirections(key);
    const rng = mulberry32(11);
    const res = [];
    for (let rep = 0; rep < (key === 'ugv_2d' ? 20 : 2); rep++) {
      const s = scan(bvh, key, pose, rng);
      assert.equal(s.dropped, 0, 'no grazing incidence from the centre of the room');
      assert.equal(s.count + s.misses + s.dropped, s.beams);
      for (let i = 0; i < s.count; i++) res.push(s.ranges[i] - boxExit(s.origin, beamDir(D, s.R, s.beam[i])).t);
    }
    const st = stats(res);
    assert.ok(Math.abs(st.std - P.noiseSigma) < 0.2 * P.noiseSigma, `${key}: std ${st.std} vs ${P.noiseSigma}`);
    assert.ok(Math.abs(st.mean) < 0.1 * P.noiseSigma, `${key}: mean ${st.mean}`);
  }
  // the same seed gives the same sweep, another seed another one
  const a = scan(bvh, 'ugv_3d', { x: 4.9, y: 5, z: 0.75 }, mulberry32(5));
  const b = scan(bvh, 'ugv_3d', { x: 4.9, y: 5, z: 0.75 }, mulberry32(5));
  const c = scan(bvh, 'ugv_3d', { x: 4.9, y: 5, z: 0.75 }, mulberry32(6));
  assert.deepEqual(a.ranges, b.ranges);
  assert.notDeepEqual(a.ranges, c.ranges);
  // grazing incidence: a 200 x 200 m floor under ugv_3d (sensor 0.75 m up). The -1 and -3 deg channels meet it at
  // |cos| = sin(1 deg) = 0.017 and sin(3 deg) = 0.052 < 0.08 (dropped); -5 deg and lower at >= 0.087 (kept).
  const floor = new TriangleBVH(new Float32Array(quad([-100, -100, 0], [100, -100, 0], [100, 100, 0], [-100, 100, 0])),
    new Int32Array([1, 1]));
  const exact = scan(floor, 'ugv_3d', { x: 0, y: 0, z: 0 }, null, { noise: false });
  assert.deepEqual([exact.count, exact.misses, exact.dropped], [8 * 900, 8 * 900, 0]);
  const noisy = scan(floor, 'ugv_3d', { x: 0, y: 0, z: 0 }, mulberry32(1));
  assert.deepEqual([noisy.count, noisy.misses, noisy.dropped], [6 * 900, 8 * 900, 2 * 900]);
  const channels = new Set(Array.from(noisy.beam, (bi) => Math.floor(bi / 900)));
  assert.deepEqual([...channels].sort((x, y) => x - y), [0, 1, 2, 3, 4, 5]);
  assert.ok(Math.min(...noisy.intensity) >= 0.08);
  // the noise moves each point along its own beam (off the floor plane, on the beam's line)
  const D = beamDirections('ugv_3d');
  let off = 0;
  for (let i = 0; i < noisy.count; i++) {
    const d = beamDir(D, noisy.R, noisy.beam[i]);
    const v = [0, 1, 2].map((k) => noisy.points[3 * i + k] - noisy.origin[k]);
    const cr = Math.hypot(v[1] * d[2] - v[2] * d[1], v[2] * d[0] - v[0] * d[2], v[0] * d[1] - v[1] * d[0]);
    assert.ok(cr < 1e-5 * (1 + noisy.ranges[i]), 'the point lies on its beam');
    assert.ok(Math.abs(Math.hypot(...v) - noisy.ranges[i]) < 1e-4 * (1 + noisy.ranges[i]));
    assert.ok(Math.abs(noisy.intensity[i] - Math.abs(d[2])) < 1e-6, 'intensity |cos| on the floor, noise or not');
    off = Math.max(off, Math.abs(noisy.points[3 * i + 2]));
  }
  assert.ok(off > 0.001, 'noisy floor points leave the floor plane');
});

test('scan: noisy ranges are clamped to [rangeMin, rangeMax]', () => {
  // walls 2 mm inside each range limit in front of the ugv_2d sensor (its origin is (0.3, 0, 0.25)): with a sigma of
  // 1 cm, about 40 % of the draws near the wall's normal would fall outside the limit. Every range stays within the
  // limits (as stored, float32), and some sit on them.
  const P = LIDAR_PRESETS.ugv_2d;
  const lo = Math.fround(P.rangeMin), hi = Math.fround(P.rangeMax);
  for (const [range, limit] of [[P.rangeMax - 0.002, hi], [P.rangeMin + 0.002, lo]]) {
    const x = 0.3 + range;
    const wall = new TriangleBVH(new Float32Array(quad([x, -50, -50], [x, 50, -50], [x, 50, 50], [x, -50, 50])));
    let returns = 0, onLimit = 0;
    for (let seed = 0; seed < 100; seed++) {
      const s = scan(wall, 'ugv_2d', { x: 0, y: 0, z: 0 }, mulberry32(seed));
      for (let i = 0; i < s.count; i++) {
        const r = s.ranges[i];
        assert.ok(r >= lo && r <= hi, `wall ${range.toFixed(3)} m away, seed ${seed}: range ${r}`);
        returns++;
        if (r === limit) onLimit++;
      }
    }
    assert.ok(returns >= 500 && onLimit >= 100, `wall ${range.toFixed(3)} m: ${onLimit} of ${returns} on the limit`);
  }
});

test('scan options: maxBeams and columns pick beams; no tree means no returns; the blind zone stops the beam', () => {
  const bvh = roomBVH();
  const pose = { x: 4.9, y: 5, z: 0.75 };
  let s = scan(bvh, 'ugv_3d', pose, null, { noise: false, maxBeams: 1000 });
  assert.deepEqual([s.beams, s.count], [1000, 1000]);
  assert.deepEqual(Array.from(s.beam), Array.from({ length: 1000 }, (_, k) => Math.floor(((k + 0.5) * 14400) / 1000)));
  s = scan(bvh, 'ugv_3d', pose, null, { noise: false, columns: [0, 90] });
  assert.equal(s.beams, 16 * 90);
  assert.ok(Array.from(s.beam).every((bi) => bi % 900 < 90));
  s = scan(bvh, 'ugv_3d', pose, null, { noise: false, columns: [850, 50] });
  assert.equal(s.beams, 16 * 100, 'a column range may wrap round');
  assert.ok(Array.from(s.beam).every((bi) => bi % 900 >= 850 || bi % 900 < 50));
  s = scan(bvh, 'ugv_3d', pose, null, { noise: false, columns: [10, 90], maxBeams: 100 });
  assert.equal(s.beams, 100);
  assert.ok(Array.from(s.beam).every((bi) => bi % 900 >= 10 && bi % 900 < 90));
  s = scan(bvh, 'ugv_3d', pose, null, { columns: [5, 5] });
  assert.deepEqual([s.beams, s.count], [0, 0]);
  s = scan(null, 'ugv_2d', pose, mulberry32(1));
  assert.deepEqual([s.beams, s.count, s.misses], [1081, 0, 1081]);
  assert.equal(s.points.length, 0);
  // a wall 0.2 m in front of the sensor (inside its 0.3 m minimum range) and another at 1 m behind it: the beams
  // that meet the near wall within 0.3 m give no return, and none sees through it to the far wall
  const walls = new TriangleBVH(new Float32Array([
    ...quad([0.2, -50, -50], [0.2, 50, -50], [0.2, 50, 50], [0.2, -50, 50]),
    ...quad([1, -50, -50], [1, 50, -50], [1, 50, 50], [1, -50, 50]),
  ]), new Int32Array([1, 1, 2, 2]));
  s = scan(walls, 'ugv_3d', { x: -0.1, y: 0, z: -0.75 }, null, { noise: false });
  assert.deepEqual(s.origin, [0, 0, 0]);
  const D = beamDirections('ugv_3d');
  let blind = 0, front = 0;
  for (let bI = 0; bI < 14400; bI++) {
    const dx = D[3 * bI];
    if (dx <= 1e-9) continue;
    front++;
    if (0.2 / dx < 0.3) blind++;
  }
  assert.ok(blind > 1000);
  assert.equal(s.near, blind);
  assert.equal(s.count, front - blind);
  assert.equal(s.misses, 14400 - front + blind);
  assert.ok(Array.from(s.ids).every((id) => id === 1), 'only the near wall returns');
  // a custom preset object works like a key
  s = scan(bvh, { ...LIDAR_PRESETS.ugv_2d, hFovDeg: 360, key: 'custom' }, pose, null, { noise: false });
  assert.deepEqual([s.beams, s.count, s.preset], [1440, 1440, 'custom']);
});

// ------------------------------------------------------------------------------------------------ point map

test('PointMap keeps the latest point per voxel and evicts the least recently updated voxels when full', () => {
  let m = new PointMap();
  assert.deepEqual([m.voxel, m.capacity, m.size], [0.05, 1500000, 0]);
  m = new PointMap({ voxel: 0.1, capacity: 100 });
  assert.equal(m.add(new Float32Array([0.01, 0.01, 0.01, 0.05, 0.02, 0.09]), new Int32Array([1, 2])), 2);
  assert.equal(m.size, 1, 'one voxel');
  let A = m.toArrays();
  assert.deepEqual(Array.from(A.ids), [2]);
  assert.deepEqual(Array.from(A.points), [0.05, 0.02, 0.09].map(Math.fround), 'the latest point');
  m.add([-0.01, 0, 0, 0.1, 0, 0, NaN, 0, 0, 0, Infinity, 0], null);
  assert.equal(m.size, 3, 'the voxels at x = -0.1 and 0.1 are new; non-finite points are skipped');
  assert.deepEqual(Array.from(m.toArrays().ids), [2, -1, -1]);
  assert.equal(m.add([0, 0, 0, 1, 1, 1], [5, 6], 1), 1, 'count limits the points taken');
  assert.equal(m.size, 3);
  // capacity: A, B, C, then A again (newest), then D evicts B, the least recently updated
  m = new PointMap({ voxel: 1, capacity: 3 });
  m.add([0.5, 0.5, 0.5], [1]);
  m.add([1.5, 0.5, 0.5], [2]);
  m.add([2.5, 0.5, 0.5], [3]);
  m.add([0.7, 0.7, 0.7], [11]);
  m.add([3.5, 0.5, 0.5], [4]);
  A = m.toArrays();
  assert.equal(m.size, 3);
  assert.deepEqual(Array.from(A.ids), [3, 11, 4], 'oldest first');
  assert.deepEqual(Array.from(A.points.subarray(3, 6)), [0.7, 0.7, 0.7].map(Math.fround));
  // an eviction must shift the rest of its probe chain back. With capacity 4 (a 16-cell table) and this module's
  // hash, voxels x = 0 and x = 6 share a home cell, so 6 sits behind 0; once 0 is evicted, 6 must still be found,
  // or its next point would store it a second time and evict voxel 1 in its place
  m = new PointMap({ voxel: 1, capacity: 4 });
  for (const [x, id] of [[0, 1], [6, 2], [1, 3], [2, 4], [6, 22], [4, 5], [6, 222]]) m.add([x + 0.5, 0.5, 0.5], [id]);
  A = m.toArrays();
  assert.deepEqual(Array.from(A.ids), [3, 4, 5, 222], 'voxels 1, 2, 4 and 6, oldest first');
  assert.deepEqual([0, 1, 2, 3].map((k) => A.points[3 * k]), [1.5, 2.5, 4.5, 6.5]);
  // random workouts against a plain Map-based reference with the same policy, compared after every add() (the order,
  // ids and points, not only the size): 0.5 m voxels in a 16 m cube with 400 kept; dense ones, 27 voxels with 8 kept
  // in a 16-cell table, so that probe chains collide and wrap round the table all the time (and a clear() midway);
  // and one whose table grows from 1024 to 1500 slots while voxels are revisited
  const workout = (seed, { voxel, capacity, lo, span, rounds, per, clearAt = -1 }) => {
    const rng = mulberry32(seed);
    const pmap = new PointMap({ voxel, capacity });
    const ref = new Map();
    let id = 0;
    for (let round = 0; round < rounds; round++) {
      const tag = `voxel ${voxel}, capacity ${capacity}, seed ${seed}, round ${round}`;
      if (round === clearAt) {
        pmap.clear();
        ref.clear();
      }
      const n = typeof per === 'function' ? per(rng) : per;
      const pts = new Float32Array(3 * n);
      const ids = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        for (let a = 0; a < 3; a++) pts[3 * i + a] = lo + rng() * span;
        ids[i] = id++;
      }
      assert.equal(pmap.add(pts, ids, n), n);
      for (let i = 0; i < n; i++) {
        const key = [0, 1, 2].map((a) => Math.floor(pts[3 * i + a] / voxel)).join(',');
        ref.delete(key);
        ref.set(key, { p: pts.subarray(3 * i, 3 * i + 3), id: ids[i] });
        if (ref.size > capacity) ref.delete(ref.keys().next().value);
      }
      assert.equal(pmap.size, ref.size, `${tag}: size`);
      const got = pmap.toArrays();
      let k = 0;
      for (const e of ref.values()) {
        const same = got.ids[k] === e.id && [0, 1, 2].every((a) => got.points[3 * k + a] === e.p[a]);
        if (!same) assert.fail(`${tag}: entry ${k} (oldest first) holds id ${got.ids[k]}, the reference id ${e.id}`);
        k++;
      }
    }
  };
  workout(99, { voxel: 0.5, capacity: 400, lo: -8, span: 16, rounds: 60, per: (r) => 1 + Math.floor(r() * 400) });
  for (let seed = 0; seed < 5; seed++) {
    workout(seed, { voxel: 1, capacity: 8, lo: 0, span: 3, rounds: 400, per: 4, clearAt: 200 });
    workout(seed, { voxel: 1, capacity: 1500, lo: 0, span: 14, rounds: 40, per: 300 });
  }
  // growing past the first slots, and the capacity of a long drive
  m = new PointMap({ voxel: 0.05, capacity: 60000 });
  const many = new Float32Array(3 * 100000);
  for (let i = 0; i < 100000; i++) many.set([0.05 * (i % 1000) + 0.01, 0.05 * Math.floor(i / 1000) + 0.01, 1.01], 3 * i);
  const mids = new Int32Array(100000).map((_, i) => i);
  m.add(many, mids, 100000);
  assert.equal(m.size, 60000);
  A = m.toArrays();
  assert.equal(A.ids[0], 40000);
  assert.equal(A.ids[59999], 99999);
  m.clear();
  assert.equal(m.size, 0);
  assert.equal(m.toArrays().points.length, 0);
  m.add(many, mids, 10);
  assert.equal(m.size, 10);
  // a scan goes straight in
  const s = scan(roomBVH(), 'ugv_3d', { x: 4.9, y: 5, z: 0.75 }, mulberry32(2));
  const pm = new PointMap();
  pm.add(s.points, s.ids, s.count);
  assert.ok(pm.size > 0.9 * s.count && pm.size <= s.count);
});

// ------------------------------------------------------------------------------------------------ IMU

test('imuFrom: gravity at rest, the yaw rate and centripetal acceleration of a constant turn, the angle wrap', () => {
  const close = (a, b, tol) => a.every((x, i) => Math.abs(x - b[i]) <= tol);
  let m = imuFrom({ x: 1, y: 2, z: 0 }, { x: 1, y: 2, z: 0 }, 0.05, null, false);
  assert.deepEqual(m.accel, [0, 0, GRAVITY]);
  assert.deepEqual(m.gyro, [0, 0, 0]);
  assert.equal(GRAVITY, 9.81);
  // at rest but tilted: nose up 30 deg, or the right side down 20 deg
  m = imuFrom({ pitch: 30 * DEG }, { pitch: 30 * DEG }, 0.05, null, false);
  assert.ok(close(m.accel, [GRAVITY * 0.5, 0, GRAVITY * Math.cos(30 * DEG)], 1e-12), `${m.accel}`);
  m = imuFrom({ roll: 20 * DEG }, { roll: 20 * DEG }, 0.05, null, false);
  assert.ok(close(m.accel, [0, GRAVITY * Math.sin(20 * DEG), GRAVITY * Math.cos(20 * DEG)], 1e-12), `${m.accel}`);
  // a constant left turn of the ground vehicle (v = 0.5 m/s, w = 0.8 rad/s), poses with world velocities
  const v = 0.5, w = 0.8, dt = 0.05;
  const pose = (t) => {
    const psi = 0.3 + w * t;
    return { x: (v / w) * (Math.sin(psi) - Math.sin(0.3)), y: -(v / w) * (Math.cos(psi) - Math.cos(0.3)), z: 0,
      yaw: psi, vx: v * Math.cos(psi), vy: v * Math.sin(psi) };
  };
  for (const t of [0, 1.3, 7.7]) {
    m = imuFrom(pose(t), pose(t + dt), dt, null, false);
    assert.ok(close(m.gyro, [0, 0, w], 1e-9), `gyro ${m.gyro}`);
    assert.ok(Math.abs(m.accel[0]) < 1e-9, `no forward acceleration: ${m.accel[0]}`);
    assert.ok(Math.abs(m.accel[1] - v * w) < 1e-4, `centripetal ${m.accel[1]} vs ${v * w}`);
    assert.ok(Math.abs(m.accel[2] - GRAVITY) < 1e-12);
  }
  // across the +-pi wrap of the yaw
  m = imuFrom({ yaw: Math.PI - 0.01 }, { yaw: -Math.PI + 0.01 }, 0.1, null, false);
  assert.ok(close(m.gyro, [0, 0, 0.2], 1e-9), `${m.gyro}`);
  m = imuFrom({ yaw: -Math.PI + 0.01 }, { yaw: Math.PI - 0.01 }, 0.1, null, false);
  assert.ok(close(m.gyro, [0, 0, -0.2], 1e-9), `${m.gyro}`);
  // constant body rates are recovered exactly from any attitude (R1 = R0 exp([w] dt), back to yaw, pitch, roll)
  const rr = mulberry32(12);
  for (let i = 0; i < 50; i++) {
    const w = [rr() - 0.5, rr() - 0.5, rr() - 0.5].map((x) => 3 * x);
    const p0 = { yaw: 6 * rr() - 3, pitch: 2 * rr() - 1, roll: 4 * rr() - 2 };
    const R0 = rotationMatrix(p0.yaw, p0.pitch, p0.roll);
    const th = Math.hypot(...w) * 0.05;
    const k = w.map((x) => (x * 0.05) / th);
    const K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0];
    const K2 = [0, 1, 2].flatMap((a) => [0, 1, 2].map((b) => K[3 * a] * K[b] + K[3 * a + 1] * K[3 + b] + K[3 * a + 2] * K[6 + b]));
    const E = K.map((x, j) => (j % 4 === 0 ? 1 : 0) + Math.sin(th) * x + (1 - Math.cos(th)) * K2[j]);
    const R1 = [0, 1, 2].flatMap((a) => [0, 1, 2].map((b) => R0[3 * a] * E[b] + R0[3 * a + 1] * E[3 + b] + R0[3 * a + 2] * E[6 + b]));
    const p1 = { yaw: Math.atan2(R1[3], R1[0]), pitch: Math.asin(R1[6]), roll: Math.atan2(R1[7], R1[8]) };
    m = imuFrom(p0, p1, 0.05, null, false);
    assert.ok(close(m.gyro, w, 1e-9), `gyro ${m.gyro} vs ${w}`);
  }
  // pitching nose-up is a negative rate about +y (left); rolling right side down a positive rate about +x
  m = imuFrom({ pitch: 0 }, { pitch: 0.1 }, 0.1, null, false);
  assert.ok(close(m.gyro, [0, -1, 0], 1e-9), `${m.gyro}`);
  m = imuFrom({ roll: 0 }, { roll: 0.1 }, 0.1, null, false);
  assert.ok(close(m.gyro, [1, 0, 0], 1e-9), `${m.gyro}`);
  // straight acceleration from rest along the heading (yaw 90 deg: +y), a = 1.2 m/s^2: with both velocities, with
  // only the current one (exact for a constant acceleration), and with positions only (no information: gravity)
  const a = 1.2, h = 0.1;
  const p0 = { x: 0, y: 0, z: 0, yaw: Math.PI / 2, vx: 0, vy: 0 };
  const p1 = { x: 0, y: 0.5 * a * h * h, z: 0, yaw: Math.PI / 2, vx: 0, vy: a * h };
  assert.ok(close(imuFrom(p0, p1, h, null, false).accel, [a, 0, GRAVITY], 1e-9));
  const { vx: _vx, vy: _vy, ...p0bare } = p0;
  assert.ok(close(imuFrom(p0bare, p1, h, null, false).accel, [a, 0, GRAVITY], 1e-9));
  const { vx: _vx1, vy: _vy1, ...p1bare } = p1;
  assert.ok(close(imuFrom(p0, p1bare, h, null, false).accel, [a, 0, GRAVITY], 1e-9));
  assert.ok(close(imuFrom(p0bare, p1bare, h, null, false).accel, [0, 0, GRAVITY], 1e-12));
  // a climbing drone: vz counts, gravity adds to it
  m = imuFrom({ z: 2, vx: 0, vy: 0, vz: 0 }, { z: 2.0075, vx: 0, vy: 0, vz: 0.15 }, 0.1, null, false);
  assert.ok(close(m.accel, [0, 0, GRAVITY + 1.5], 1e-9));
  // dt <= 0 or not finite: no motion information
  for (const bad of [0, -0.1, NaN, undefined]) {
    m = imuFrom({ yaw: 0 }, { yaw: 1, pitch: 30 * DEG }, bad, null, false);
    assert.deepEqual(m.gyro, [0, 0, 0]);
    assert.ok(close(m.accel, [GRAVITY * 0.5, 0, GRAVITY * Math.cos(30 * DEG)], 1e-12));
  }
  // noise: the default sigmas, custom ones, and the same stream for the same seed
  const rng = mulberry32(8);
  const ax = [], gz = [];
  for (let i = 0; i < 20000; i++) {
    m = imuFrom({}, {}, 0.02, rng);
    ax.push(m.accel[0]);
    gz.push(m.gyro[2]);
  }
  let st = stats(ax);
  assert.ok(Math.abs(st.std - IMU_NOISE.accelSigma) < 0.1 * IMU_NOISE.accelSigma && Math.abs(st.mean) < 0.002);
  st = stats(gz);
  assert.ok(Math.abs(st.std - IMU_NOISE.gyroSigma) < 0.1 * IMU_NOISE.gyroSigma && Math.abs(st.mean) < 0.0002);
  const zs = [];
  const r2 = mulberry32(9);
  for (let i = 0; i < 5000; i++) zs.push(imuFrom({}, {}, 0.02, r2, { accelSigma: 0.5, gyroSigma: 0 }).accel[2]);
  st = stats(zs);
  assert.ok(Math.abs(st.std - 0.5) < 0.05 && Math.abs(st.mean - GRAVITY) < 0.03);
  assert.deepEqual(imuFrom({}, {}, 0.02, r2, { accelSigma: 0, gyroSigma: 0 }), { accel: [0, 0, GRAVITY], gyro: [0, 0, 0] });
  assert.deepEqual(imuFrom({}, { yaw: 0.1 }, 0.1, mulberry32(3)), imuFrom({}, { yaw: 0.1 }, 0.1, mulberry32(3)));
});

// ------------------------------------------------------------------------------------------------ proximity

test('proximity: the nearest horizontal return per sector around the sensor', () => {
  const bvh = roomBVH();
  // ugv_2d at the centre facing +x: front, left and right walls 5 m away, the back is outside its 270 deg
  let s = scan(bvh, 'ugv_2d', { x: 4.7, y: 5, z: 1.25, yaw: 0 }, null, { noise: false });
  let p = proximity(s);
  assert.equal(p.length, 8);
  for (const k of [0, 2, 6]) assert.ok(Math.abs(p[k] - 5) < 1e-6, `sector ${k}: ${p[k]}`);
  assert.equal(p[4], Infinity);
  // the diagonal sectors' nearest returns lie at their edges (22.5 deg from a wall's normal): 5 / cos(22.5 deg), or
  // the next beam 0.25 deg inside when the edge beam itself falls in the neighbouring sector
  for (const k of [1, 3, 5, 7]) {
    assert.ok(p[k] >= 5 / Math.cos(22.5 * DEG) - 1e-6 && p[k] <= 5 / Math.cos(22.75 * DEG) + 1e-6, `sector ${k}: ${p[k]}`);
  }
  p = proximity(s, 8, 5.2);
  assert.deepEqual(p.map((x) => (x === Infinity ? 'inf' : Math.round(x))), [5, 'inf', 5, 'inf', 'inf', 'inf', 5, 'inf']);
  p = proximity(s, 4);
  assert.equal(p.length, 4);
  assert.ok(Math.abs(p[0] - 5) < 1e-6 && Math.abs(p[1] - 5) < 1e-6 && Math.abs(p[3] - 5) < 1e-6);
  // sectors follow the sensor's heading: off-centre at x = 3, facing +x the front wall is 7 m away, facing -x 3 m
  s = scan(bvh, 'ugv_2d', { x: 2.7, y: 5, z: 1.25, yaw: 0 }, null, { noise: false });
  p = proximity(s);
  assert.ok(Math.abs(p[0] - 7) < 1e-6 && Math.abs(p[2] - 5) < 1e-6 && Math.abs(p[6] - 5) < 1e-6);
  s = scan(bvh, 'ugv_2d', { x: 3.3, y: 5, z: 1.25, yaw: Math.PI }, null, { noise: false });
  p = proximity(s);
  assert.ok(Math.abs(p[0] - 3) < 1e-6, `${p[0]}`);
  assert.ok(Math.abs(p[2] - 5) < 1e-6 && Math.abs(p[6] - 5) < 1e-6);
  // a 3D scan from the vehicle on the floor (sensor 0.75 m up): the -15 deg ring meets the floor 0.75 / tan(15 deg)
  // = 2.80 m away in plan, nearer than any wall; a height band round the sensor leaves the floor out
  s = scan(bvh, 'ugv_3d', { x: 4.9, y: 5, z: 0, yaw: 0 }, null, { noise: false });
  p = proximity(s);
  for (const x of p) assert.ok(Math.abs(x - 0.75 / Math.tan(15 * DEG)) < 1e-4, `the floor ring: ${p}`);
  p = proximity(s, 8, Infinity, { zMin: 0.5, zMax: 1.0 });
  for (const k of [0, 2, 4, 6]) assert.ok(Math.abs(p[k] - 5) < 1e-5, `sector ${k}: ${p}`);
  // nothing to show
  assert.deepEqual(proximity(null), new Array(8).fill(Infinity));
  assert.deepEqual(proximity(scan(null, 'ugv_2d', {}, null), 3), [Infinity, Infinity, Infinity]);
});

// ------------------------------------------------------------------------------------------------ performance

/** A building-like scene: 4 storeys of 40 x 20 m, columns every 5 m with formwork-like clutter and bars. */
function buildingItems(rng) {
  const items = [];
  let id = 0;
  for (let s = 0; s <= 4; s++) {
    const z = 3.6 * s;
    items.push({ box: { cx: 20, cy: 10, cz: z - 0.125, sx: 40, sy: 20, sz: 0.25, yaw: 0 }, id: id++ });
    if (s === 4) break;
    for (const [cx, cy, sx, sy] of [[20, 0, 40, 0.2], [20, 20, 40, 0.2], [0, 10, 0.2, 20], [40, 10, 0.2, 20]]) {
      if (rng() < 0.5) items.push({ box: { cx, cy, cz: z + 1.675, sx, sy, sz: 3.35, yaw: 0 }, id: id++ });
    }
    for (let i = 0; i <= 8; i++) {
      for (let j = 0; j <= 4; j++) {
        const cid = id++;
        const cx = 5 * i, cy = 5 * j;
        if (rng() < 0.5) {
          items.push({ box: { cx, cy, cz: z + 1.675, sx: 0.5, sy: 0.5, sz: 3.35, yaw: 0 }, id: cid });
          continue;
        }
        for (let k = 0; k < 40; k++) {                // soldiers and clamps
          const a = rng() * 2 * Math.PI;
          items.push({ box: { cx: cx + 0.32 * Math.cos(a), cy: cy + 0.32 * Math.sin(a), cz: z + 0.2 + 3 * rng(),
            sx: 0.07, sy: 0.07, sz: k % 2 ? 2.8 : 0.06, yaw: a }, id: cid });
        }
        for (let k = 0; k < 16; k++) {                // bars
          items.push({ bar: { x: cx - 0.2 + 0.4 * rng(), y: cy - 0.2 + 0.4 * rng(), z0: z, z1: z + 0.5 + 0.8 * rng(),
            size: 0.02, yaw: 0 }, id: cid });
        }
      }
    }
  }
  return items;
}

test('performance: a BVH of 150000 random small triangles and 15000 rays (times printed)', (t) => {
  const rng = mulberry32(150000);
  const pos = randomSoup(rng, 150000, 40, 0.5);
  let t0 = performance.now();
  const bvh = new TriangleBVH(pos);
  const build = performance.now() - t0;
  const n = 15000;
  const origins = new Float64Array(3 * n), dirs = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    origins.set([40 * rng(), 40 * rng(), 40 * rng()], 3 * i);
    dirs.set(randomUnit(rng), 3 * i);
  }
  t0 = performance.now();
  let hits = 0;
  const sample = [];
  for (let i = 0; i < n; i++) {
    const h = bvh.raycast(origins[3 * i], origins[3 * i + 1], origins[3 * i + 2], dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]);
    if (h) hits++;
    if (i < 100) sample.push(h);
  }
  const cast = performance.now() - t0;
  // one origin, as a sensor casts (raycastBatch)
  const outT = new Float32Array(n), outId = new Int32Array(n), outCos = new Float32Array(n);
  t0 = performance.now();
  const bh = bvh.raycastBatch([20, 20, 20], dirs, 0, Infinity, outT, outId, outCos);
  const batch = performance.now() - t0;
  // the first 100 random rays against brute force over all 150000 triangles
  for (let i = 0; i < 100; i++) {
    const o = [origins[3 * i], origins[3 * i + 1], origins[3 * i + 2]];
    const d = [dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]];
    assertSameHit(sample[i], bruteForce(pos, null, o, d), `perf ray ${i}`);
  }
  // a building-like scene and full sweeps of the presets
  const items = buildingItems(mulberry32(1));
  t0 = performance.now();
  const bld = TriangleBVH.fromMeshes(items);
  const bBuild = performance.now() - t0;
  const sweeps = {};
  for (const [key, pose] of [['ugv_3d', { x: 12.5, y: 7.5, z: 0, yaw: 0.3 }], ['ugv_2d', { x: 12.5, y: 7.5, z: 0 }],
    ['drone_3d', { x: 22.5, y: 12.5, z: 5.4, yaw: 1 }], ['drone_3d', { x: 20, y: 10, z: 20, yaw: 0 }]]) {
    scan(bld, key, pose, mulberry32(1));            // warm-up
    t0 = performance.now();
    const s = scan(bld, key, pose, mulberry32(1));
    sweeps[`${key} at z ${pose.z}`] = `${(performance.now() - t0).toFixed(1)} ms (${s.beams} beams, ${s.count} returns)`;
  }
  const lines = [
    `BVH build, 150000 random small triangles: ${build.toFixed(1)} ms (${bvh.nodeCount} nodes, depth ${bvh.depth})`,
    `15000 rays, random origins (raycast): ${cast.toFixed(1)} ms (${hits} hits)`,
    `15000 rays, one origin (raycastBatch): ${batch.toFixed(1)} ms (${bh} hits)`,
    `building-like scene: ${bld.triangleCount} triangles, build ${bBuild.toFixed(1)} ms (${bld.nodeCount} nodes)`,
    ...Object.entries(sweeps).map(([k, v]) => `sweep ${k}: ${v}`),
  ];
  for (const l of lines) {
    t.diagnostic(l);
    console.log(l);
  }
  assert.ok(hits > 0 && bh > 0);
});
