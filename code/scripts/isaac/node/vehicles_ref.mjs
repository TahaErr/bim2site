// The vehicles.js oracle of the Python ports (scripts/isaac/collision.py, M4 Task 3, and vehicles.py, M4 Task 4).
//
// Usage: node scripts/isaac/node/vehicles_ref.mjs <request.json> <response.json>
//
// The request is one object whose fn is:
// - "world" with package (the path of a base scene.json that the Python side passed through paths.check_allowed) and
//   draws (a list of draws): one summary of the page's collision world per draw;
// - "calls" with package, draw and calls (a list of [method, [arguments]]): the results of the methods on one world,
//   groundStatus as [onFloor, clear];
// - "drive" with package, draw and runs (a list of {vehicle: "ground" | "drone", pose, storey, steps: [[keys, dt]]}):
//   per run the vehicle's state after each step in the world of the draw, a GroundVehicle(pose, storey) as [x, y, psi,
//   v, w, pitch, floorTop, bumped, stuck, camera z] and a Drone(pose) as [x, y, z, yaw, vx, vy, vz, wz, gimbal,
//   bumped, stuck];
// - "constants" without arguments: {GROUND, DRONE, DT_MAX}.
// A draw is {requested, mixed, seeds: {geometry, plywood, clutter}, clutter: {density}}, clutter_ref.mjs's page form.
// The world of a draw is the page's, from verbatim copies of app.js's glue: applyStates' effective (434-445), the
// props of buildParts (propLayout with pointInRing, distToRing and obbDist, 673-728, and the prop elements, 659-665),
// buildClutter's call with the generator's keep-out and no vehicle disc (789-811) and its extra elements (820-823), and
// the world of 459-461. app.js 464, which moves the vehicle when it does not stand free after a rebuild, is left out,
// since the oracle has no vehicle. A summary is {boxes: [[id, role, storey, cx, cy, ux, uy, a, b, z0, z1]], slabs:
// [{id, storey, z0, z1, floorOf, minx, miny, maxx, maxy, h, nb, nRings, edges: [[x0, y0, x1, y1, ring]], bstart,
// bidx}], bounds, groundZ, sceneSeed, cells (the spatial hash's filled cells), big (its items that cover too many
// cells)}. Arguments and results carry the numbers JSON cannot hold as strings: -0 as "-0", NaN as "NaN" and the
// infinities as "Infinity" and "-Infinity"; null stays null (JavaScript's null, which Number reads as 0), and an
// argument left out of a call is JavaScript's undefined. The response is {"node": process.version, the sha256 of
// stages.js, clutter.js, vehicles.js and app.js as stages_sha256, clutter_sha256, vehicles_sha256 and app_sha256,
// "results"}. A scene with source.twin is refused. stages.js, clutter.js and vehicles.js are imported from where they
// lie (scripts/cmp728/sim3d/web, frozen) and only read; app.js is only read for its sha256, as the source of the
// copies. The response is opened with the 'wx' flag, so an existing file is never overwritten; nothing else is
// written, and a failing request writes nothing at all.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

const WEB = new URL('../../cmp728/sim3d/web/', import.meta.url);
const FILES = { stages: 'stages.js', clutter: 'clutter.js', vehicles: 'vehicles.js', app: 'app.js' };
const ST = await import(new URL(FILES.stages, WEB).href);
const CL = await import(new URL(FILES.clutter, WEB).href);
const VH = await import(new URL(FILES.vehicles, WEB).href);

// app.js:43 and :47: the storey states whose columns and walls each have a state, and a new mixed storey's settings
const MIXED = ['stripping', 'erection'];
const mixedDefault = (k) => ({ share: 0.5, frontDir: 0, frontSeed: k + 1, halfShare: 0.15 });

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

/** The page's collision world of a scene draw: applyStates, buildParts' props, buildClutter and the world. */
function pageWorld(scenePath, draw) {
  if (typeof scenePath !== 'string' || !draw || typeof draw !== 'object') {
    throw new Error('a world needs a package and a draw');
  }
  const model = JSON.parse(readFileSync(scenePath, 'utf8'));
  if (model.source && model.source.twin) throw new Error('the oracle refuses a twin scene');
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
  const worldScene = () => (extraEls.length ? { ...model, elements: model.elements.concat(extraEls) } : model);
  const out = CL.clutterLayout(worldScene(), effC, { seed: drawSeeds.clutter, sceneSeed: drawSeeds.geometry,
    density: draw.clutter.density, firstId: model.elements.length + extraEls.length, keepOut, skipPropStoreys: skip });
  // buildClutter's extra elements (820-823)
  const clutterItems = out.items || [];
  for (const it of clutterItems) {
    extraEls.push({ id: it.id, role: 'other', clutter: true, kind: it.kind, subkind: it.subkind, storey: it.storey,
      z0: it.z0, z1: it.z1, geom: [0, 0], obb: it.obb, footprint: null, holes: null });
  }
  // the world (459-461)
  const exists = Object.fromEntries(extraEls.filter((e) => e.prop || e.clutter).map((e) => [e.id, true]));
  for (const it of clutterItems) exists[it.id] = true;
  return new VH.CollisionWorld(worldScene(), { ...eff, exists }, drawSeeds.geometry);
}

// ------------------------------------------------------------------------------------------------ the answers

function summary(w) {
  return {
    boxes: w.boxes.map((b) => [b.id, b.role, b.storey, b.cx, b.cy, b.ux, b.uy, b.a, b.b, b.z0, b.z1]),
    slabs: w.slabs.map((s) => ({
      id: s.id, storey: s.storey, z0: s.z0, z1: s.z1, floorOf: s.floorOf, minx: s.minx, miny: s.miny, maxx: s.maxx,
      maxy: s.maxy, h: s.h, nb: s.nb, nRings: s.nRings,
      edges: Array.from({ length: s.ne }, (_, i) => [s.ex0[i], s.ey0[i], s.ex1[i], s.ey1[i], s.er[i]]),
      bstart: Array.from(s.bstart), bidx: Array.from(s.bidx),
    })),
    bounds: w.bounds, groundZ: w.groundZ, sceneSeed: w.sceneSeed, cells: w.hash.cells.size, big: w.hash.big.length,
  };
}

const METHODS = new Set(['groundStatus', 'groundFree', 'groundMayMove', 'sphereClear', 'sphereInEnvelope',
  'sphereFree', 'sphereMayMove', 'clampToEnvelope', 'floorTop', 'floorExists']);
const DECODED = { '-0': -0, NaN: NaN, Infinity: Infinity, '-Infinity': -Infinity };
const decode = (v) => (typeof v === 'string' && Object.hasOwn(DECODED, v) ? DECODED[v] : v);

function calls(w, list) {
  if (!Array.isArray(list)) throw new Error('calls must be a list of [method, arguments]');
  return list.map(([name, args]) => {
    if (!METHODS.has(name) || !Array.isArray(args)) throw new Error(`no call ${JSON.stringify([name, args])}`);
    const r = w[name](...args.map(decode));
    return name === 'groundStatus' ? [r.onFloor, r.clear] : r;
  });
}

function drive(w, runs) {
  if (!Array.isArray(runs)) throw new Error('drive needs a list of runs');
  return runs.map((r) => {
    if (r.vehicle !== 'ground' && r.vehicle !== 'drone') throw new Error(`no vehicle ${JSON.stringify(r.vehicle)}`);
    const veh = r.vehicle === 'ground' ? new VH.GroundVehicle(r.pose, r.storey) : new VH.Drone(r.pose);
    return r.steps.map(([keys, dt]) => {
      const s = veh.step(keys, decode(dt), w);
      const cam = veh.camera(w);
      return r.vehicle === 'ground'
        ? [veh.x, veh.y, veh.psi, veh.v, veh.w, veh.pitch, veh.floorTop, s.bumped, s.stuck, cam.z]
        : [veh.x, veh.y, veh.z, veh.yaw, veh.vx, veh.vy, veh.vz, veh.wz, veh.gimbal, s.bumped, s.stuck];
    });
  });
}

function run(request) {
  const { fn } = request;
  if (fn === 'world') return request.draws.map((d) => summary(pageWorld(request.package, d)));
  if (fn === 'calls') return calls(pageWorld(request.package, request.draw), request.calls);
  if (fn === 'drive') return drive(pageWorld(request.package, request.draw), request.runs);
  if (fn === 'constants') return { GROUND: VH.GROUND, DRONE: VH.DRONE, DT_MAX: VH.DT_MAX };
  throw new Error(`vehicles_ref.mjs has no fn ${JSON.stringify(fn)}`);
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node vehicles_ref.mjs <request.json> <response.json>');
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const results = run(request);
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
