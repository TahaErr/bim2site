// sensor_worker.js -- CMP 728 3D simulator: the LiDAR scans, off the page's main thread.
//
// Messages from the page:
//   {type: 'build', gen, positions, ids}    the scene's triangle soup (sensors.buildSoup): build lidar.js's BVH
//   {type: 'scan', key, gen, preset, pose, toMap, maxBeams}   one scan of a LIDAR_PRESETS preset from a vehicle pose
//   {type: 'map'}, {type: 'clearMap'}      the accumulated point map (lidar.js PointMap, 5 cm voxels)
// Replies: {type: 'built', gen, triangles, ms}, {type: 'scan', key, gen, count, points, ids, ...},
// {type: 'map', epoch, points, ids, size}, {type: 'error', key, message}. Scan replies echo the request's epoch,
// mapEpoch and pose, so the page can drop replies requested before a clear or a move. A scan for an old geometry
// generation is answered with count 0 and stale: true, so the page never waits forever.

import * as L from './lidar.js';

let bvh = null, gen = -1;
const rng = L.mulberry32(20261129);
const map = new L.PointMap({ voxel: 0.05, capacity: 800000 });
const sizeOf = (m) => (typeof m.size === 'function' ? m.size() : m.size);

self.onmessage = (ev) => {
  const m = ev.data || {};
  try {
    if (m.type === 'build') {
      const t0 = performance.now();
      bvh = new L.TriangleBVH(m.positions, m.ids);
      gen = m.gen;
      map.clear();
      self.postMessage({ type: 'built', gen, triangles: bvh.triangleCount, ms: performance.now() - t0 });
    } else if (m.type === 'scan') {
      if (!bvh || m.gen !== gen) { self.postMessage({ type: 'scan', key: m.key, gen: m.gen, epoch: m.epoch, count: 0, stale: true }); return; }
      const preset = L.LIDAR_PRESETS[m.preset];
      const t0 = performance.now();
      const r = L.scan(bvh, preset, m.pose, rng, m.maxBeams ? { maxBeams: m.maxBeams } : {});
      const count = r.count;
      const points = r.points.slice(0, count * 3), ids = r.ids.slice(0, count);
      if (m.toMap && count) map.add(points, ids, count);
      self.postMessage({ type: 'scan', key: m.key, gen, epoch: m.epoch, mapEpoch: m.mapEpoch, pose: m.pose, count, points,
        ids, beams: r.beams, misses: r.misses, dropped: r.dropped, ms: performance.now() - t0, mapSize: sizeOf(map) },
      [points.buffer, ids.buffer]);
    } else if (m.type === 'map') {
      const a = map.toArrays();
      const points = new Float32Array(a.points), ids = new Int32Array(a.ids);   // copies: the map keeps its own
      self.postMessage({ type: 'map', gen, epoch: m.epoch, points, ids, size: ids.length }, [points.buffer, ids.buffer]);
    } else if (m.type === 'clearMap') {
      map.clear();
    }
  } catch (e) {
    self.postMessage({ type: 'error', key: m.key, gen: m.gen, message: String((e && e.message) || e) });
  }
};
