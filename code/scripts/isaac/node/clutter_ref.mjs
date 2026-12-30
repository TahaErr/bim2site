// The clutter.js oracle of the Python port (scripts/isaac/clutter.py), in the form of stages_ref.mjs.
//
// Usage: node scripts/isaac/node/clutter_ref.mjs <request.json> <response.json>
//
// The request is {"cases": [{"fn": name, "args": [...]}, ...]}. fn is "raw" with args [scene, requested, mixed,
// sceneSeed, exists, opts]: the effective of stages_ref.mjs (app.js applyStates, 434-445) over the scene's storeys
// (nameless, n = scene.storeys.length), with exists as an object entry per id (true) when the list is not empty, then
// clutterLayout(scene, eff, opts) as {items, perStorey, seed, sceneSeed}; "page" with args [the path of a scene.json
// that the Python side passed through paths.check_allowed, draw = {requested, mixed, seeds, clutter: {density}}]: the
// page's layout of that draw, as {items, perStorey, seed, sceneSeed, props: [[storey, id, x, y, z0, z1]]}, from
// verbatim copies of app.js's glue (applyStates' effective over the scene's own storeys, 434-445; propLayout with
// pointInRing, distToRing and obbDist, 673-728; the prop elements, 659-665; buildClutter's call, 789-811, with the
// generator's keep-out, no vehicle disc); "drawFor" with args [config, nStoreys, combo, draw]: datagen_run.js drawFor;
// or "constants" without args: clutter.js's public tables {CLUTTER_KINDS, MATERIAL_SUBKINDS, KIND_TR, KIND_CLS,
// WEIGHTS, CLUTTER_PARAMS, MAT_RGB, MAT_COLORS, MATS}. A scene with source.twin is refused, and no effective object is
// ever written. The response is {"node": process.version, and the sha256 of stages.js, clutter.js, datagen_run.js,
// datagen_math.js and app.js as stages_sha256, clutter_sha256, datagen_run_sha256, datagen_math_sha256 and app_sha256,
// "results": [one per case]}, with undefined written as null and -0, NaN and the infinities as the strings "-0",
// "NaN", "Infinity" and "-Infinity" (tests/conftest.py run_node reads them back). stages.js, clutter.js and
// datagen_run.js (with the datagen_math.js it imports) are imported from where they lie (scripts/cmp728/sim3d/web,
// frozen) and only read; app.js is only read for its sha256, as the source of the copies. The response is opened with
// the 'wx' flag, so an existing file is never overwritten; nothing else is written, and a failing case writes nothing
// at all.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

const WEB = new URL('../../cmp728/sim3d/web/', import.meta.url);
const FILES = { stages: 'stages.js', clutter: 'clutter.js', datagen_run: 'datagen_run.js',
  datagen_math: 'datagen_math.js', app: 'app.js' };
const ST = await import(new URL(FILES.stages, WEB).href);
const CL = await import(new URL(FILES.clutter, WEB).href);
const DR = await import(new URL(FILES.datagen_run, WEB).href);

// app.js:43 and :47: the storey states whose columns and walls each have a state, and a new mixed storey's settings
const MIXED = ['stripping', 'erection'];
const mixedDefault = (k) => ({ share: 0.5, frontDir: 0, frontSeed: k + 1, halfShare: 0.15 });

/** app.js applyStates (434-445) with the page's variables as arguments, as stages_ref.mjs's effective. */
function effective(elements, n, requested, given, sceneSeed) {
  if (!Number.isInteger(n) || n < 0 || !Array.isArray(requested)) {
    const seen = JSON.stringify([n, requested]);
    throw new Error(`effective needs a non-negative integer n and a requested array, not ${seen}`);
  }
  const storeys = Array.from({ length: n }, (_, k) => ({ index: k }));
  const mixed = storeys.map((_, k) => (MIXED.includes(requested[k]) ? (given[k] || mixedDefault(k)) : null));
  const eff = { ...ST.resolveStoreys(storeys, requested, { mixed }), element: new Map(), sceneSeed };
  for (let k = 0; k < n; k++) {
    if (!MIXED.includes(eff.state[k])) continue;
    const own = ST.assignMixed(elements, k, eff.state[k], { ...mixed[k], sceneSeed });
    for (const [id, v] of own) eff.element.set(id, v);
  }
  return eff;
}

/** clutterLayout of scene under the effective of (requested, mixed, sceneSeed), exists naming ids that exist. */
function raw(scene, requested, mixed, sceneSeed, exists, opts) {
  if (!scene || typeof scene !== 'object' || !Array.isArray(scene.storeys) || !Array.isArray(scene.elements)) {
    throw new Error('raw needs a scene object with storeys and elements');
  }
  if (scene.source && scene.source.twin) throw new Error('raw refuses a twin scene');
  if (!Array.isArray(mixed) || !Array.isArray(exists)) throw new Error('raw needs mixed and exists arrays');
  let eff = effective(scene.elements, scene.storeys.length, requested, mixed, sceneSeed);
  if (exists.length) eff = { ...eff, exists: Object.fromEntries(exists.map((id) => [id, true])) };
  return CL.clutterLayout(scene, eff, opts);
}

// ------------------------------------------------------------------------------------------- app.js's glue (copies)

// app.js pointInRing, distToRing and obbDist (673-695) and the inSlab arrow (697)
function pointInRing(x, y, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function distToRing(x, y, ring) {
  let d = Infinity;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [ax, ay] = ring[j], [bx, by] = ring[i];
    const ex = bx - ax, ey = by - ay, Lq = ex * ex + ey * ey;
    const t = Lq > 0 ? Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / Lq)) : 0;
    d = Math.min(d, Math.hypot(x - (ax + t * ex), y - (ay + t * ey)));
  }
  return d;
}
function obbDist(x, y, o) {
  const dx = x - o.cx, dy = y - o.cy;
  const u = dx * o.ux + dy * o.uy, v = -dx * o.uy + dy * o.ux;
  return Math.hypot(Math.max(Math.abs(u) - o.a, 0), Math.max(Math.abs(v) - o.b, 0));
}
const inSlab = (x, y, f) => pointInRing(x, y, f.footprint) && !(f.holes || []).some((hl) => pointInRing(x, y, hl));

/** app.js propLayout (702-728) for the page's model; keepOutPts (a replay draw's walk path) is empty here. */
function propLayout(model, k) {
  const keepOutPts = [];
  const s = model.storeys[k];
  const floors = model.elements.filter((e) => e.role === 'slab' && e.storey === k && e.footprint);
  const ceil = model.elements.filter((e) => e.role === 'slab' && e.storey === k + 1 && e.footprint);
  if (!floors.length || !ceil.length) return [];
  const beams = model.elements.filter((e) => e.role === 'beam' && e.storey === k + 1 && e.obb);
  const blockers = model.elements.filter((e) => e.obb && e.storey === k && e.role !== 'beam');
  const path = keepOutPts.filter((p) => p && p.storey === k && Number.isFinite(p.x) && Number.isFinite(p.y) && p.r > 0);
  const b = model.bounds, out = [];
  for (let x = b.min[0] + 0.6; x < b.max[0]; x += 1.2) {
    for (let y = b.min[1] + 0.6; y < b.max[1]; y += 1.2) {
      const fl = floors.find((f) => inSlab(x, y, f));
      if (!fl) continue;
      if (distToRing(x, y, fl.footprint) < 0.3 || (fl.holes || []).some((hl) => distToRing(x, y, hl) < 0.3)) continue;
      if (blockers.some((e) => obbDist(x, y, e.obb) < 0.35)) continue;
      if (path.length && path.some((p) => Math.hypot(x - p.x, y - p.y) <= p.r)) continue;
      const over = ceil.filter((f) => inSlab(x, y, f));
      if (!over.length) continue;                                     // open sky or a hole above: no prop
      const slabUnder = Math.min(...over.map((f) => f.z0));
      const beam = beams.find((e) => obbDist(x, y, e.obb) < 0.05);
      const top = beam ? Math.min(beam.z0, slabUnder) : slabUnder;
      if (top - s.floor_top < 1.2) continue;
      out.push({ x, y, z0: s.floor_top, z1: top });
    }
  }
  return out;
}

/** The page's layout of a scene draw: applyStates' effective, buildParts' props and buildClutter's call. */
function page(scenePath, draw) {
  if (typeof scenePath !== 'string' || !draw || typeof draw !== 'object') throw new Error('page takes [path, draw]');
  const model = JSON.parse(readFileSync(scenePath, 'utf8'));
  if (model.source && model.source.twin) throw new Error('page refuses a twin scene');
  const n = model.storeys.length;
  const requested = draw.requested;
  const given = Array.isArray(draw.mixed) ? draw.mixed : [];
  const drawSeeds = draw.seeds;
  // applyStates (434-445)
  const mixed = model.storeys.map((_, k) => (MIXED.includes(requested[k]) ? (given[k] || mixedDefault(k)) : null));
  const eff = { ...ST.resolveStoreys(model.storeys, requested, { mixed }), element: new Map(),
    sceneSeed: drawSeeds.geometry };
  for (let k = 0; k < n; k++) {
    if (!MIXED.includes(eff.state[k])) continue;
    const own = ST.assignMixed(model.elements, k, eff.state[k], { ...mixed[k], sceneSeed: drawSeeds.geometry });
    for (const [id, v] of own) eff.element.set(id, v);
  }
  // buildParts' props (659-665)
  const extraEls = [];
  const props = [];
  for (let k = 0; k < n; k++) if (ST.SHORING_STATES.includes(eff.state[k])) for (const p of propLayout(model, k)) props.push([p, k]);
  props.forEach(([p, k], i) => {
    extraEls.push({ id: model.elements.length + i, role: 'other', prop: true, storey: k, z0: p.z0, z1: p.z1, geom: [0, 0],
      obb: { cx: p.x, cy: p.y, ux: 1, uy: 0, a: 0.08, b: 0.08 }, footprint: null, holes: null });
  });
  // buildClutter (789-811), while generating: no vehicle disc
  const skip = [];
  for (let k = 0; k < n; k++) if (ST.SHORING_STATES.includes(eff.state[k])) skip.push(k);
  const effC = extraEls.length ? { ...eff, exists: Object.fromEntries(extraEls.map((e) => [e.id, true])) } : eff;
  const keepOut = [{ storey: model.start.storey || 0, x: model.start.x, y: model.start.y, r: 1.2 }];
  const world = extraEls.length ? { ...model, elements: model.elements.concat(extraEls) } : model;
  const out = CL.clutterLayout(world, effC, { seed: drawSeeds.clutter, sceneSeed: drawSeeds.geometry,
    density: draw.clutter.density, firstId: model.elements.length + extraEls.length, keepOut, skipPropStoreys: skip });
  return { ...out, props: extraEls.map((e) => [e.storey, e.id, e.obb.cx, e.obb.cy, e.z0, e.z1]) };
}

function run(fn, args) {
  if (fn === 'page') {
    if (args.length !== 2) throw new Error(`page takes 2 arguments, not ${args.length}`);
    return page(...args);
  }
  if (fn === 'drawFor') {
    if (args.length !== 4) throw new Error(`drawFor takes 4 arguments, not ${args.length}`);
    return DR.drawFor(...args);
  }
  if (fn === 'raw') {
    if (args.length !== 6) throw new Error(`raw takes 6 arguments, not ${args.length}`);
    return raw(...args);
  }
  if (fn === 'constants') {
    if (args.length) throw new Error('constants takes no arguments');
    const { CLUTTER_KINDS, MATERIAL_SUBKINDS, KIND_TR, KIND_CLS, WEIGHTS, CLUTTER_PARAMS, MAT_RGB, MAT_COLORS,
      MATS } = CL;
    return { CLUTTER_KINDS, MATERIAL_SUBKINDS, KIND_TR, KIND_CLS, WEIGHTS, CLUTTER_PARAMS, MAT_RGB, MAT_COLORS, MATS };
  }
  throw new Error(`clutter_ref.mjs has no case ${JSON.stringify(fn)}`);
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node clutter_ref.mjs <request.json> <response.json>');
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const results = request.cases.map(({ fn, args = [] }) => run(fn, args));
const sha = (name) => createHash('sha256').update(readFileSync(new URL(name, WEB))).digest('hex');
const response = { node: process.version };
for (const [key, name] of Object.entries(FILES)) response[`${key}_sha256`] = sha(name);
response.results = results;
// a number that JSON cannot hold as it is: -0, NaN and the infinities, written as strings that run_node reads back
const special = (v) => (Object.is(v, -0) ? '-0' : Number.isNaN(v) ? 'NaN' : v === Infinity ? 'Infinity'
  : v === -Infinity ? '-Infinity' : v);
const text = JSON.stringify(response, (_, v) => (v === undefined ? null : v instanceof Map ? [...v]
  : typeof v === 'number' ? special(v) : v));
writeFileSync(responsePath, text, { flag: 'wx' });
