// The three.js oracle of the Python port's meshes (scripts/isaac/meshes.py): the attribute arrays of the geometries
// that app.js draws its instanced parts with, unitBox = BoxGeometry(1, 1, 1) and unitBar = CylinderGeometry(0.5, 0.5,
// 1, 8, 1) (app.js:470-471).
//
// Usage: node scripts/isaac/node/three_ref.mjs <request.json> <response.json>
//
// The request is {"cases": [{"geometry": "BoxGeometry" or "CylinderGeometry", "args": [...]}, ...]}, and a case is
// `new THREE[geometry](...args)`. The response is {"node": process.version, "three": THREE.REVISION, "three_sha256":
// the sha256 of three.module.js, "results": [one per case]}, where a result {"position", "normal", "uv", "index"}
// holds the arrays as three.js stores them, flat: 3 position, 3 normal and 2 uv float32 values per vertex (written as
// the doubles they equal) and the triangles' vertex indices. three.module.js is imported by its file URL from the
// vendored package (scripts/cmp728/sim3d/vendor/node_modules/three/build, frozen) and only read; these classes need
// no DOM. The response is opened with the 'wx' flag, so an existing file is never overwritten; nothing else is
// written, and a failing case writes nothing at all.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

const THREE_JS = new URL('../../cmp728/sim3d/vendor/node_modules/three/build/three.module.js', import.meta.url);
const THREE = await import(THREE_JS.href);
const GEOMETRIES = ['BoxGeometry', 'CylinderGeometry'];       // the two that app.js makes its instanced parts of

function arrays({ geometry, args = [] }) {
  if (!GEOMETRIES.includes(geometry)) throw new Error(`three_ref.mjs makes no ${JSON.stringify(geometry)}`);
  const g = new THREE[geometry](...args);
  const of = (name) => Array.from(g.getAttribute(name).array);
  return { position: of('position'), normal: of('normal'), uv: of('uv'), index: Array.from(g.getIndex().array) };
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node three_ref.mjs <request.json> <response.json>');
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const results = request.cases.map(arrays);
const response = {
  node: process.version,
  three: THREE.REVISION,
  three_sha256: createHash('sha256').update(readFileSync(THREE_JS)).digest('hex'),
  results,
};
writeFileSync(responsePath, JSON.stringify(response), { flag: 'wx' });
