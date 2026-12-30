// The lidar.js and sensors.js oracle of the Python ports of the browser's sensors (scripts/isaac/imu.py,
// odometry.py, lidar_model.py and pointmap.py, M4 Tasks 8 to 11).
//
// Usage: node scripts/isaac/node/sensors_ref.mjs <request.json> <response.json>
//
// The request is one object whose fn is:
// - "imuFrom" with seed and calls (a list of [prev, cur, dt, noise]): lidar.js imuFrom of each call in order, all on
//   one mulberry32(seed) generator, so that the Gaussian spares carry over as they do on the page; noise null means
//   the default sigmas and false none;
// - "gaussian" with seeds (two seeds) and order (a list of 0 and 1): one lidar.js gaussian draw from generator
//   order[i] at a time, so that each generator keeps its own spare;
// - "odometry" with seed and ops (a list of [kind, ...args], kind "reset" (x, y, yaw), "ground" (v, w, dt) or "path"
//   (d)): sensors.js Odometry on mulberry32(seed), one result [x, y, yaw, dist, scale, bias] after each op;
// - "pointMap" with voxel, capacity and batches (a list of {points, ids, count}): lidar.js PointMap, adding each
//   batch's points as a Float32Array, giving {taken (one count per batch), size, points, ids};
// - "sectorDistances" with cases (a list of {points (read as a Float32Array), count, pose, n, zBand}): sensors.js
//   sectorDistances of each case;
// - "presets" without arguments: lidar.js LIDAR_PRESETS;
// - "beamAngles" with presets (a list of preset names): lidar.js beamAngles of each, giving {channels, columns,
//   elevationDeg, azimuthDeg};
// - "constants" without arguments: {GRAVITY, IMU_NOISE};
// - "scan" with positions_b64 (the base64 of a little-endian Float32Array, 9 numbers per triangle: the page's LiDAR
//   triangle list, m4_checks.page_soup), preset (a LIDAR_PRESETS key), zero_mount (true: the preset with its mount at
//   0, since each pose is the stored sensor pose) and poses (a list of lidar.js vehicle poses): lidar.js scan of each
//   pose with {noise: false} on one TriangleBVH of the triangles, built without ids, so that each kept return names
//   its triangle's index; per pose {beams, count, misses, dropped, near, origin, R, beam_b64 (Int32), range_b64
//   (Float32) and tri_b64 (Int32)}, the base64 of each kept return's beam, range and triangle, little-endian.
// This module first imports node/three_hook.mjs, which registers the resolution of 'three' to the vendored three.js,
// and then imports sensors.js dynamically (it imports 'three'); lidar.js has no imports. Both lie in
// scripts/cmp728/sim3d/web (frozen) and are only read. Numbers that JSON cannot hold are written as the strings "-0",
// "NaN", "Infinity" and "-Infinity", in the request (every value of the request, at any depth, is decoded before
// the fn runs) and in the response. The response is {"node": process.version, lidar_sha256, sensors_sha256 and
// three_sha256 (the vendored build/three.module.js), "results"}; it is opened with the 'wx' flag, so an existing file
// is never overwritten, and a failing request writes nothing.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

await import('./three_hook.mjs');
const WEB = new URL('../../cmp728/sim3d/web/', import.meta.url);
const THREE_JS = new URL('../../cmp728/sim3d/vendor/node_modules/three/build/three.module.js', import.meta.url);
const L = await import(new URL('lidar.js', WEB).href);
const S = await import(new URL('sensors.js', WEB).href);

function run(request) {
  const { fn } = request;
  if (fn === 'imuFrom') {
    const rng = L.mulberry32(request.seed);
    return request.calls.map(([prev, cur, dt, noise]) => L.imuFrom(prev, cur, dt, rng, noise === null ? undefined
      : noise));
  }
  if (fn === 'gaussian') {
    const gens = request.seeds.map((s) => L.mulberry32(s));
    return request.order.map((i) => L.gaussian(gens[i]));
  }
  if (fn === 'odometry') {
    const odo = new S.Odometry(L.mulberry32(request.seed));
    const step = {
      reset: (a) => odo.reset(...a), ground: (a) => odo.stepGround(...a), path: (a) => odo.stepPath(...a),
    };
    return request.ops.map(([kind, ...args]) => {
      if (!step[kind]) throw new Error(`no odometry op ${JSON.stringify(kind)}`);
      step[kind](args);
      return [odo.x, odo.y, odo.yaw, odo.dist, odo.scale, odo.bias];
    });
  }
  if (fn === 'pointMap') {
    const pm = new L.PointMap({ voxel: request.voxel, capacity: request.capacity });
    const taken = request.batches.map((b) => pm.add(Float32Array.from(b.points.map(Number)), b.ids, b.count));
    const a = pm.toArrays();
    return { taken, size: pm.size, points: Array.from(a.points), ids: Array.from(a.ids) };
  }
  if (fn === 'sectorDistances') {
    return request.cases.map((c) => S.sectorDistances(Float32Array.from(c.points), c.count, c.pose, c.n, c.zBand));
  }
  if (fn === 'presets') return JSON.parse(JSON.stringify(L.LIDAR_PRESETS));
  if (fn === 'beamAngles') {
    return request.presets.map((name) => {
      const a = L.beamAngles(L.LIDAR_PRESETS[name]);
      return { channels: a.channels, columns: a.columns, elevationDeg: Array.from(a.elevationDeg),
        azimuthDeg: Array.from(a.azimuthDeg) };
    });
  }
  if (fn === 'constants') return { GRAVITY: L.GRAVITY, IMU_NOISE: { ...L.IMU_NOISE } };
  if (fn === 'scan') {
    const bytes = Buffer.from(request.positions_b64, 'base64');
    if (bytes.byteLength % 36 !== 0) throw new Error('scan: positions_b64 must hold 9 float32 per triangle');
    const positions = new Float32Array(bytes.byteLength / 4);
    new Uint8Array(positions.buffer).set(bytes);
    const bvh = new L.TriangleBVH(positions);
    const base = L.LIDAR_PRESETS[request.preset];
    if (!base) throw new Error(`scan: no preset ${JSON.stringify(request.preset)}`);
    const preset = request.zero_mount === true
      ? { ...base, mount: { x: 0, y: 0, z: 0, yawDeg: 0, pitchDeg: 0, rollDeg: 0 } } : base;
    const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
    return request.poses.map((pose) => {
      const s = L.scan(bvh, preset, pose, null, { noise: false });
      return {
        beams: s.beams, count: s.count, misses: s.misses, dropped: s.dropped, near: s.near, origin: s.origin,
        R: Array.from(s.R), beam_b64: b64(Int32Array.from(s.beam)), range_b64: b64(Float32Array.from(s.ranges)),
        tri_b64: b64(Int32Array.from(s.ids)),
      };
    });
  }
  throw new Error(`sensors_ref.mjs has no fn ${JSON.stringify(fn)}`);
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node sensors_ref.mjs <request.json> <response.json>');
const DECODED = { '-0': -0, NaN: NaN, Infinity: Infinity, '-Infinity': -Infinity };
const decode = (v) => (typeof v === 'string' && Object.hasOwn(DECODED, v) ? DECODED[v]
  : Array.isArray(v) ? v.map(decode)
    : v !== null && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, decode(x)])) : v);
const request = decode(JSON.parse(readFileSync(requestPath, 'utf8')));
const results = run(request);
const sha = (url) => createHash('sha256').update(readFileSync(url)).digest('hex');
const response = {
  node: process.version, lidar_sha256: sha(new URL('lidar.js', WEB)), sensors_sha256: sha(new URL('sensors.js', WEB)),
  three_sha256: sha(THREE_JS), sensors_exports: Object.keys(S).sort(), results,
};
const special = (v) => (Object.is(v, -0) ? '-0' : Number.isNaN(v) ? 'NaN' : v === Infinity ? 'Infinity'
  : v === -Infinity ? '-Infinity' : v);
const text = JSON.stringify(response, (_, v) => (v === undefined ? null : typeof v === 'number' ? special(v) : v));
writeFileSync(responsePath, text, { flag: 'wx' });
