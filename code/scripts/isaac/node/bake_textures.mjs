// The texture bake of scripts/isaac/textures.py: the procedural textures of the browser's materials, made by the
// frozen materials.js itself (scripts/cmp728/sim3d/web, imported from where it lies and only read).
//
// Usage: node --import ./scripts/isaac/node/three_hook.mjs scripts/isaac/node/bake_textures.mjs <out_folder>
// (from the project root; three_hook.mjs resolves materials.js's import of 'three' to the vendored three.js).
//
// globalThis.document is a stand-in whose createElement('canvas') returns a canvas with a 2d context of two methods:
// createImageData(w, h) returns {width, height, data: new Uint8ClampedArray(w * h * 4)}, so the bytes are clamped and
// rounded as the browser's ImageData does it, and putImageData records the bytes of its data. makeMaterials runs with a
// renderer stand-in whose capabilities.getMaxAnisotropy() is 1. Each map of each texture set of SETS is checked before
// anything is written: its canvas is one of those makeMaterials made and holds n x n x 4 bytes (n its width and height,
// one n per set), its repeat is 1 / tile, and the 27 canvases are all the canvases that makeMaterials made. Each
// material of makeMaterials takes the set whose three maps it holds. Then <out_folder> (which must exist) receives
// <set>_<map>.rgba for each set and map, n x n x 4 bytes of RGBA with row 0 the canvas top, in SETS order, and last
// bake.json: {node (process.version), three (the vendored package.json's version), materials_sha256 (the sha256 of
// materials.js), sets: [{set, seed, n, tile_m, maps: {map: {colour_space}}}], materials: {key: {set, metalness,
// color}}}, where colour_space is three's colorSpace of the map ('srgb' for SRGBColorSpace, '' for NoColorSpace) and
// color the material's colour as three holds it (linear r, g, b). Every file is opened with the 'wx' flag, so an
// existing file is never overwritten. A failure prints its stack and then, as the last line of stderr,
// "bake_textures.mjs stopped: <message>", and node exits with status 1.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const MATERIALS = new URL('../../cmp728/sim3d/web/materials.js', import.meta.url);
const THREE_PACKAGE = new URL('../../cmp728/sim3d/vendor/node_modules/three/package.json', import.meta.url);
// makeMaterials' texture sets in its order (materials.js:326-334): the set, its seed, its tile in metres and the
// material whose maps are the set's
const SETS = [
  ['concrete', 11, 2.4, 'concrete'], ['beam', 23, 2.4, 'beam'], ['slab', 31, 4.0, 'slab'],
  ['film', 41, 2.5, 'plywoodFilm'], ['raw', 43, 2.5, 'plywoodRaw'], ['timber', 51, 1.0, 'timber'],
  ['steel', 61, 0.5, 'steel'], ['rebar', 71, 0.2, 'rebar'], ['soil', 81, 6.0, 'soil'],
];
const MAPS = { map: 'map', rough: 'roughnessMap', normal: 'normalMap' };   // a set's maps and their material slots

/** The canvas stand-in: a 2d context whose putImageData keeps a copy of the bytes it is given. */
class Canvas {
  width = 0;
  height = 0;
  bytes = null;

  getContext(kind) {
    if (kind !== '2d') throw new Error(`the canvas stand-in has no ${kind} context`);
    const canvas = this;
    return {
      createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
      putImageData(image, dx, dy) {
        if (dx !== 0 || dy !== 0 || image.width !== canvas.width || image.height !== canvas.height) {
          throw new Error('putImageData must cover the whole canvas');
        }
        canvas.bytes = new Uint8Array(image.data);
      },
    };
  }
}

const canvases = [];
globalThis.document = {
  createElement(tag) {
    if (tag !== 'canvas') throw new Error(`the document stand-in makes no ${tag}`);
    const canvas = new Canvas();
    canvases.push(canvas);
    return canvas;
  },
};
const renderer = { capabilities: { getMaxAnisotropy: () => 1 } };

/** The checked sets of makeMaterials' materials mats: [{set, seed, n, tile_m, maps: {map: texture}}]. */
function textureSets(mats) {
  const seen = new Set();
  const sets = SETS.map(([set, seed, tile, key]) => {
    const maps = Object.fromEntries(Object.entries(MAPS).map(([map, slot]) => [map, mats[key][slot]]));
    const n = maps.map.image.width;
    for (const [map, t] of Object.entries(maps)) {
      const where = `${set} ${map}`;
      if (!canvases.includes(t.image) || seen.has(t.image)) throw new Error(`${where}: not a canvas of its own`);
      seen.add(t.image);
      if (t.image.width !== n || t.image.height !== n || t.image.bytes?.length !== n * n * 4) {
        throw new Error(`${where}: not ${n} x ${n} RGBA bytes`);
      }
      if (t.repeat.x !== 1 / tile || t.repeat.y !== 1 / tile) {
        throw new Error(`${where}: its repeat is not 1 / ${tile}`);
      }
    }
    return { set, seed, n, tile_m: tile, maps };
  });
  if (seen.size !== canvases.length) {
    throw new Error(`makeMaterials made ${canvases.length} canvases, SETS holds ${seen.size}`);
  }
  return sets;
}

/** {key: {set, metalness, color}} of the materials mats, each set found by its three maps in sets. */
function materialSets(mats, sets) {
  const owner = new Map();
  for (const { set, maps } of sets) for (const t of Object.values(maps)) owner.set(t, set);
  return Object.fromEntries(Object.entries(mats).map(([key, m]) => {
    const found = new Set(Object.values(MAPS).map((slot) => owner.get(m[slot])));
    if (found.size !== 1 || found.has(undefined)) throw new Error(`material ${key}: its maps are not those of one set`);
    return [key, { set: [...found][0], metalness: m.metalness, color: [m.color.r, m.color.g, m.color.b] }];
  }));
}

async function main(args) {
  if (args.length !== 1) throw new Error('usage: node bake_textures.mjs <out_folder>');
  const [out] = args;
  const { makeMaterials } = await import(MATERIALS.href);
  const mats = makeMaterials(renderer);
  const sets = textureSets(mats);
  const materials = materialSets(mats, sets);
  for (const { set, maps } of sets) {
    for (const [map, t] of Object.entries(maps)) {
      writeFileSync(join(out, `${set}_${map}.rgba`), t.image.bytes, { flag: 'wx' });
    }
  }
  const bake = {
    node: process.version,
    three: JSON.parse(readFileSync(THREE_PACKAGE, 'utf8')).version,
    materials_sha256: createHash('sha256').update(readFileSync(MATERIALS)).digest('hex'),
    sets: sets.map(({ maps, ...set }) => ({
      ...set,
      maps: Object.fromEntries(Object.entries(maps).map(([map, t]) => [map, { colour_space: t.colorSpace }])),
    })),
    materials,
  };
  writeFileSync(join(out, 'bake.json'), JSON.stringify(bake, null, 1) + '\n', { flag: 'wx' });
}

try {
  await main(process.argv.slice(2));
} catch (error) {
  console.error(error);
  console.error(`bake_textures.mjs stopped: ${String(error?.message ?? error).split('\n')[0]}`);
  process.exitCode = 1;
}
