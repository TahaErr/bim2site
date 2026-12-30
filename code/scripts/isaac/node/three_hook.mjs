// Resolves the bare specifiers of the page's import map in Node, so that the frozen browser modules
// (scripts/cmp728/sim3d/web) run unchanged: 'three' becomes the vendored build/three.module.js and
// 'three/addons/<path>' the vendored examples/jsm/<path> (scripts/cmp728/sim3d/vendor/node_modules/three, frozen and
// only read).
//
// Usage: node --import ./scripts/isaac/node/three_hook.mjs <script> (from the project root; textures.py runs the bake
// this way). Imported on the main thread, this module registers itself as a hooks module (node:module register); Node
// then loads it again on its hooks thread, where it registers nothing and only provides resolve. Every other
// specifier goes on to Node's own resolution.
import { register } from 'node:module';
import { isMainThread } from 'node:worker_threads';

const THREE = new URL('../../cmp728/sim3d/vendor/node_modules/three/', import.meta.url);
const THREE_JS = new URL('build/three.module.js', THREE).href;
const ADDONS = new URL('examples/jsm/', THREE).href;
const ADDONS_PREFIX = 'three/addons/';

export async function resolve(specifier, context, nextResolve) {
  if (specifier === 'three') return { url: THREE_JS, shortCircuit: true };
  if (specifier.startsWith(ADDONS_PREFIX)) {
    const url = new URL(specifier.slice(ADDONS_PREFIX.length), ADDONS).href;
    // as an import map does, refuse a path that leaves the folder it is mapped to
    if (!url.startsWith(ADDONS)) throw new Error(`${specifier} leaves three's examples/jsm folder`);
    return { url, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}

if (isMainThread) register(import.meta.url);
