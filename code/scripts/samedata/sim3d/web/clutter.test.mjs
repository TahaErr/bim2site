// Tests of clutter.js. Run from the project root: node --test "scripts/cmp728/sim3d/web/*.test.mjs" (the quoted
// glob; Node 24 does not expand a folder argument). Synthetic scenes, plus one real scene package
// (work/out/cmp728/sim3d/scenes/68e8e7ff5377dbdf, synthetic BIM data) when it is present.
// The geometry checks here are written independently of clutter.js (segment-segment distances, even-odd tests), and
// a second set goes through vehicles.js's CollisionWorld.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import {
  SHORING_STATES, assignMixed, elementExists, mulberry32, obstacleOf, resolveStates, resolveStoreys, seedFor,
  stateOfElement,
} from './stages.js';
import { CollisionWorld } from './vehicles.js';
import {
  CLUTTER_KINDS, CLUTTER_PARAMS, KIND_CLS, KIND_TR, MATERIAL_SUBKINDS, MAT_COLORS, MAT_RGB, MATS, WEIGHTS,
  clutterLayout,
} from './clutter.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
// The samedata copy (scripts/samedata/sim3d, 12 Dec 2026) reads no scene package from its tests: under the samedata rules
// only Isaac's scene_pkg reads one, and only the base scene. The two tests of the real scene package are skipped here
// and still run in the original (scripts/cmp728/sim3d/web/clutter.test.mjs).
const REAL = null;
const SKIP_REAL = 'the samedata copy reads no scene package; this test runs in the original';
const PAGE_SEED = 20261129;              // app.js SEED
const TOL = 1e-9;

// ------------------------------------------------------------------------------------------------ geometry (own)

const rect = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];

function corners(o) {
  const vx = -o.uy, vy = o.ux;
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => [o.cx + i * o.a * o.ux + j * o.b * vx,
    o.cy + i * o.a * o.uy + j * o.b * vy]);
}

function edgesOf(pts) {
  return pts.map((p, i) => [p, pts[(i + 1) % pts.length]]);
}

function local(o, x, y) {
  const dx = x - o.cx, dy = y - o.cy;
  return [dx * o.ux + dy * o.uy, -dx * o.uy + dy * o.ux];
}

function rectHas(o, x, y, tol = 0) {
  const [u, v] = local(o, x, y);
  return Math.abs(u) <= o.a + tol && Math.abs(v) <= o.b + tol;
}

const orient = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const between = (a, b, p) => Math.min(a[0], b[0]) <= p[0] && p[0] <= Math.max(a[0], b[0])
  && Math.min(a[1], b[1]) <= p[1] && p[1] <= Math.max(a[1], b[1]);

function segsMeet(p1, p2, q1, q2) {
  const d1 = orient(q1, q2, p1), d2 = orient(q1, q2, p2), d3 = orient(p1, p2, q1), d4 = orient(p1, p2, q2);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  return (d1 === 0 && between(q1, q2, p1)) || (d2 === 0 && between(q1, q2, p2))
    || (d3 === 0 && between(p1, p2, q1)) || (d4 === 0 && between(p1, p2, q2));
}

function ptSeg(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
  const t = L2 > 0 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2)) : 0;
  return Math.hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
}

function segSeg(p1, p2, q1, q2) {
  if (segsMeet(p1, p2, q1, q2)) return 0;
  return Math.min(ptSeg(p1, q1, q2), ptSeg(p2, q1, q2), ptSeg(q1, p1, p2), ptSeg(q2, p1, p2));
}

function rectRect(A, B) {
  const ca = corners(A), cb = corners(B);
  if (ca.some(([x, y]) => rectHas(B, x, y)) || cb.some(([x, y]) => rectHas(A, x, y))) return 0;
  let d = Infinity;
  for (const [p, q] of edgesOf(ca)) for (const [r, s] of edgesOf(cb)) d = Math.min(d, segSeg(p, q, r, s));
  return d;
}

function rectSeg(o, p, q) {
  if (rectHas(o, p[0], p[1]) || rectHas(o, q[0], q[1])) return 0;
  let d = Infinity;
  for (const [r, s] of edgesOf(corners(o))) d = Math.min(d, segSeg(r, s, p, q));
  return d;
}

function inPoly(ring, x, y) {
  let c = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}

const inArea = (e, x, y) => inPoly(e.footprint, x, y) && !(e.holes || []).some((h) => inPoly(h, x, y));

function areaRect(e, o) {
  if (inArea(e, o.cx, o.cy)) return 0;
  let d = Infinity;
  for (const ring of [e.footprint, ...(e.holes || [])]) for (const [p, q] of edgesOf(ring)) d = Math.min(d, rectSeg(o, p, q));
  return d;
}

/** Points on the box boundary (every `edge` m) and inside it (every `inner` m). */
function samples(o, edge = 0.025, inner = 0.2) {
  const vx = -o.uy, vy = o.ux;
  const P = (u, v) => [o.cx + u * o.ux + v * vx, o.cy + u * o.uy + v * vy];
  const pts = [];
  const nu = Math.max(1, Math.ceil((2 * o.a) / edge)), nv = Math.max(1, Math.ceil((2 * o.b) / edge));
  for (let i = 0; i <= nu; i++) {
    const u = -o.a + (2 * o.a * i) / nu;
    pts.push(P(u, -o.b), P(u, o.b));
  }
  for (let j = 1; j < nv; j++) {
    const v = -o.b + (2 * o.b * j) / nv;
    pts.push(P(-o.a, v), P(o.a, v));
  }
  const mu = Math.ceil((2 * o.a) / inner), mv = Math.ceil((2 * o.b) / inner);
  for (let i = 1; i < mu; i++) for (let j = 1; j < mv; j++) pts.push(P(-o.a + (2 * o.a * i) / mu, -o.b + (2 * o.b * j) / mv));
  return pts;
}

// ------------------------------------------------------------------------------------------------ scenes

const H = 3.3;
const SHAFT = rect(14, 7, 17, 10);

// Three storeys of 3.3 m on a 32 x 18 m plan with a stair shaft [14, 17] x [7, 10] through every slab. Storey 1's
// floor is two slabs with a 5 mm seam at x = 20. The slab above the top storey (storey 3) has an extra opening
// [24, 28] x [12, 16] (no props under it). Beams 0.55 m deep under every slab above storey 0 (y = 4.5 and x = 8);
// columns 0.4 m on a grid, a wall and a stair per storey; on storey 0 a canopy slab at 1.2-1.4 m and a member hanging
// at 1.8-2.2 m.
function makeScene() {
  const storeys = [0, 1, 2].map((k) => ({ index: k, name: `Kat ${k + 1}`, elevation: k * H, next_elevation: (k + 1) * H,
    floor_top: k * H, soffit: (k + 1) * H - 0.55 }));
  const elements = [];
  const add = (e) => elements.push({ id: elements.length, geom: [0, 0], footprint: null, holes: null, ...e });
  add({ role: 'slab', storey: 0, z0: -0.25, z1: 0, obb: null, footprint: rect(0, 0, 32, 18), holes: [SHAFT] });
  add({ role: 'slab', storey: 1, z0: H - 0.25, z1: H, obb: null, footprint: rect(0, 0, 20, 18), holes: [SHAFT] });
  add({ role: 'slab', storey: 1, z0: H - 0.25, z1: H, obb: null, footprint: rect(20.005, 0, 32, 18), holes: [] });
  add({ role: 'slab', storey: 2, z0: 2 * H - 0.25, z1: 2 * H, obb: null, footprint: rect(0, 0, 32, 18), holes: [SHAFT] });
  add({ role: 'slab', storey: 3, z0: 3 * H - 0.25, z1: 3 * H, obb: null, footprint: rect(0, 0, 32, 18),
    holes: [SHAFT, rect(24, 12, 28, 16)] });
  for (let s = 1; s <= 3; s++) {
    add({ role: 'beam', storey: s, z0: s * H - 0.55, z1: s * H, obb: { cx: 16, cy: 4.5, ux: 1, uy: 0, a: 16, b: 0.15 } });
    add({ role: 'beam', storey: s, z0: s * H - 0.55, z1: s * H, obb: { cx: 8, cy: 9, ux: 0, uy: 1, a: 9, b: 0.15 } });
  }
  for (let k = 0; k < 3; k++) {
    const ft = k * H;
    for (const x of [1, 8, 16, 24, 31]) {
      for (const y of [1, 9, 17]) {
        if (x === 16 && y === 9) continue;
        add({ role: 'column', storey: k, z0: ft, z1: ft + H, obb: { cx: x, cy: y, ux: 1, uy: 0, a: 0.2, b: 0.2 } });
      }
    }
    add({ role: 'wall', storey: k, z0: ft, z1: ft + H, obb: { cx: 4.5, cy: 13, ux: 1, uy: 0, a: 2.5, b: 0.1 } });
    add({ role: 'stair', storey: k, z0: ft, z1: ft + H, obb: { cx: 15.5, cy: 8.5, ux: 1, uy: 0, a: 1.5, b: 0.6 } });
  }
  add({ role: 'slab', storey: 0, z0: 1.2, z1: 1.4, obb: null, footprint: rect(26, 3, 30, 5), holes: [] });
  add({ role: 'other', storey: 0, z0: 1.8, z1: 2.2, obb: { cx: 11, cy: 14.1, ux: 1, uy: 0, a: 1.0, b: 0.1 } });
  return { format: 'cmp728-sim3d-scene/1', units: 'm', storeys, elements,
    bounds: { min: [0, 0, -0.25], max: [32, 18, 3 * H] }, start: { storey: 0, x: 4, y: 5, psi: 0 } };
}

const SEAM_X = [20, 20.005];
const isSeam = (p, q) => SEAM_X.some((x) => Math.abs(p[0] - x) < 1e-9 && Math.abs(q[0] - x) < 1e-9);

/** A one-storey scene: floor slab(s) of storey 0 at 0, an optional slab of storey 1 at 2.75-3.0 m, more elements. */
function oneStorey(floors, { above = null, extra = [] } = {}) {
  const storeys = [{ index: 0, name: 'K', elevation: 0, next_elevation: 3.0, floor_top: 0, soffit: 2.75 }];
  const elements = [];
  const add = (e) => elements.push({ id: elements.length, geom: [0, 0], footprint: null, holes: null, obb: null, ...e });
  for (const [footprint, holes] of floors) add({ role: 'slab', storey: 0, z0: -0.25, z1: 0, footprint, holes });
  if (above) add({ role: 'slab', storey: 1, z0: 2.75, z1: 3.0, footprint: above[0], holes: above[1] });
  for (const e of extra) add(e);
  const xs = floors.flatMap(([f]) => f.map((p) => p[0])), ys = floors.flatMap(([f]) => f.map((p) => p[1]));
  return { format: 'cmp728-sim3d-scene/1', units: 'm', storeys, elements,
    bounds: { min: [Math.min(...xs), Math.min(...ys), -0.25], max: [Math.max(...xs), Math.max(...ys), 3.0] },
    start: { storey: 0, x: Math.min(...xs) + 1, y: Math.min(...ys) + 1, psi: 0 } };
}

const column = (storey, x, y, z0, z1) => ({ role: 'column', storey, z0, z1, obb: { cx: x, cy: y, ux: 1, uy: 0, a: 0.2, b: 0.2 } });

// One storey under a slab: an L-shaped floor (20 x 16 m without its [12, 20] x [8, 16] quarter) with three small
// openings, the same slab above (openings included) and four columns. Prop fields here stand by a re-entrant
// corner, by edges and round openings.
const L_PLAN = [[0, 0], [20, 0], [20, 8], [12, 8], [12, 16], [0, 16]];
const L_HOLES = [rect(5, 5, 6, 6), rect(14, 3, 15.2, 3.8), rect(4, 11, 5.5, 12)];
function makeL() {
  return oneStorey([[L_PLAN, L_HOLES]], { above: [L_PLAN, L_HOLES],
    extra: [[3, 3], [9, 3], [3, 9], [9, 9]].map(([x, y]) => column(0, x, y, 0, 2.75)) });
}

// n identical storeys of 3.0 m on a 26 x 26 m plan with a 2 x 2 m shaft (672 m^2 of floor: T = 10 at the page's
// density 1.5), 20 columns per storey, every slab cast.
function makeTower(n = 3) {
  const plan = rect(0, 0, 26, 26);
  const shaft = rect(12, 12, 14, 14);
  const storeys = [];
  const elements = [];
  const add = (e) => elements.push({ id: elements.length, geom: [0, 0], footprint: null, holes: null, obb: null, ...e });
  for (let k = 0; k < n; k++) {
    storeys.push({ index: k, name: `T${k + 1}`, elevation: 3 * k, next_elevation: 3 * (k + 1), floor_top: 3 * k,
      soffit: 3 * (k + 1) - 0.25 });
  }
  for (let k = 0; k <= n; k++) add({ role: 'slab', storey: k, z0: 3 * k - 0.25, z1: 3 * k, footprint: plan, holes: [shaft] });
  for (let k = 0; k < n; k++) {
    for (const x of [1, 7, 13, 19, 25]) for (const y of [1, 7, 19, 25]) add(column(k, x, y, 3 * k, 3 * (k + 1) - 0.25));
  }
  return { format: 'cmp728-sim3d-scene/1', units: 'm', storeys, elements, bounds: { min: [0, 0, -0.25], max: [26, 26, 3 * n] },
    start: { storey: 0, x: 3, y: 4, psi: 0 } };
}

// One open storey (no slab above) on a 16 x 8 m floor, mostly under two landings at 0.9-1.1 m: a slab over [1, 7] x
// [1, 7] and a box element (role 'other') over [9, 15] x [1, 7].
const LANDING_SLAB = rect(1, 1, 7, 7);
const LANDING_BOX = { cx: 12, cy: 4, ux: 1, uy: 0, a: 3, b: 3 };
function makeLanding() {
  return oneStorey([[rect(0, 0, 16, 8), []]], { extra: [
    { role: 'slab', storey: 0, z0: 0.9, z1: 1.1, footprint: LANDING_SLAB, holes: [] },
    { role: 'other', storey: 0, z0: 0.9, z1: 1.1, obb: LANDING_BOX }] });
}

// One storey under a slab on an open 40 x 40 m floor, nothing else: every item fits, so the placed mix is the drawn one.
const makeOpen = () => oneStorey([[rect(0, 0, 40, 40), []]], { above: [rect(0, 0, 40, 40), []] });

// One open storey whose floor is two abutting slabs: 30 x 20 m and 10 x 20 m (600 and 200 m^2, a 4 mm seam at x = 30).
const makeTwoSlabs = () => oneStorey([[rect(0, 0, 30, 20), []], [rect(30.004, 0, 40, 20), []]]);
const isSeam30 = (p, q) => [30, 30.004].some((x) => Math.abs(p[0] - x) < 1e-9 && Math.abs(q[0] - x) < 1e-9);

/** The count stream of a kind on a storey, by the seed chain of clutter.js's header (j = 'count'). */
const countRng = (sceneSeed, seed, k, kind) => mulberry32(seedFor(seedFor(seedFor(seedFor(seedFor(sceneSeed, 'clutter'), seed), k), kind), 'count'));

/** Plan positions of the items, as keys (kind and centre to 1 mm). */
const spotKey = (it) => `${it.kind}@${it.obb.cx.toFixed(3)},${it.obb.cy.toFixed(3)}`;

/** What an item looks like: its subkind and the set of its materials. */
const lookKey = (it) => `${it.subkind}|${[...new Set(it.parts.map((p) => p.mat))].sort().join(',')}`;

// the full shoring grid of a legacy formwork storey with a slab above (a copy of app.js propLayout and its elements)
function shoringElements(scene, k, firstId) {
  const s = scene.storeys[k];
  const floors = scene.elements.filter((e) => e.role === 'slab' && e.storey === k && e.footprint);
  const ceil = scene.elements.filter((e) => e.role === 'slab' && e.storey === k + 1 && e.footprint);
  if (!floors.length || !ceil.length) return [];
  const beams = scene.elements.filter((e) => e.role === 'beam' && e.storey === k + 1 && e.obb);
  const blockers = scene.elements.filter((e) => e.obb && e.storey === k && e.role !== 'beam');
  const ringDist = (x, y, ring) => Math.min(...edgesOf(ring).map(([p, q]) => ptSeg([x, y], p, q)));
  const obbDist = (x, y, o) => {
    const [u, v] = local(o, x, y);
    return Math.hypot(Math.max(Math.abs(u) - o.a, 0), Math.max(Math.abs(v) - o.b, 0));
  };
  const b = scene.bounds;
  const out = [];
  for (let x = b.min[0] + 0.6; x < b.max[0]; x += 1.2) {
    for (let y = b.min[1] + 0.6; y < b.max[1]; y += 1.2) {
      const fl = floors.find((f) => inArea(f, x, y));
      if (!fl) continue;
      if (ringDist(x, y, fl.footprint) < 0.3 || (fl.holes || []).some((h) => ringDist(x, y, h) < 0.3)) continue;
      if (blockers.some((e) => obbDist(x, y, e.obb) < 0.35)) continue;
      const over = ceil.filter((f) => inArea(f, x, y));
      if (!over.length) continue;
      const slabUnder = Math.min(...over.map((f) => f.z0));
      const beam = beams.find((e) => obbDist(x, y, e.obb) < 0.05);
      const top = beam ? Math.min(beam.z0, slabUnder) : slabUnder;
      if (top - s.floor_top < 1.2) continue;
      out.push({ id: firstId + out.length, role: 'other', prop: true, storey: k, z0: s.floor_top, z1: top, geom: [0, 0],
        obb: { cx: x, cy: y, ux: 1, uy: 0, a: 0.08, b: 0.08 }, footprint: null, holes: null });
    }
  }
  return out;
}

/**
 * Whether the page draws its full shoring grid on storey k (app.js, for its props and its clutter skip list).
 * Model 2 (the page, the data generator): the stages.SHORING_STATES storeys, which since the user's confirmation of
 * 1 Dec 2026 means a formwork_deck storey only (the whole storey in formwork before the pour: the one stage where the
 * slab formwork stands). No storey under a cast slab has props: not a stripping or concrete one, not a formwork_cast
 * one. Legacy (stages.resolveStates; unchanged, built by tests only): formwork with a slab above.
 */
function shoredStorey(eff, k) {
  if (eff.model === 2) return SHORING_STATES.includes(eff.state[k]);
  return eff.state[k] === 'formwork' && Boolean(eff.slabAbove[k]);
}

/**
 * The rule in force since 1 Dec 2026, written here without stages.SHORING_STATES: props stand only where the slab
 * formwork stands. Model 2 (the page, the data generator): a formwork_deck storey, whose slab above is formwork and
 * not yet concrete; nowhere under a cast slab, whatever the columns' state. Legacy (unchanged, tests only): formwork
 * with a slab above.
 */
function slabFormworkStands(eff, k) {
  if (eff.model === 2) return eff.state[k] === 'formwork_deck';
  return eff.state[k] === 'formwork' && Boolean(eff.slabAbove[k]);
}

/**
 * Whether storey k has a ceiling, written here without stages.ceilingAbove: a cast slab above, or (model 2) the slab
 * formwork of a formwork_deck storey. Column forms run up to it and clutter stays under it.
 */
function ceilingOver(eff, k) {
  return Boolean(eff.slabAbove[k]) || (eff.model === 2 && eff.state[k] === 'formwork_deck');
}

/** eff with the page's props standing (app.js hands them over as existing: stages.elementExists does not know them
 * on a formwork_deck storey, where nothing but the columns and walls stands). */
function withProps(eff, scene) {
  const exists = Object.fromEntries(scene.elements.filter((e) => e.prop === true).map((e) => [e.id, true]));
  return Object.keys(exists).length ? { ...eff, exists } : eff;
}

/**
 * The effective for the tests of the prop-field geometry: 'formwork' on every storey (legacy), so every storey with a
 * slab above still has its slab formwork and clutter.js may place prop fields there when the storey is not in
 * skipPropStoreys (the page always skips these storeys; these tests do not). top: the slab above the top storey.
 * On the way it checks the rule of 1 Dec 2026 on the same scene: all concrete, no prop field at all.
 */
function fieldEffective(scene, top = true) {
  const concrete = resolveStates(scene.storeys, scene.storeys.map(() => 'concrete'), true);
  for (const seed of [1, 2, 3]) {
    const out = clutterLayout(scene, concrete, { seed, sceneSeed: PAGE_SEED, density: 1.5, kinds: ['prop_field'] });
    assert.equal(out.items.length, 0, `seed ${seed}: no prop field under a concrete ceiling`);
  }
  return resolveStates(scene.storeys, scene.storeys.map(() => 'formwork'), top);
}

/** A model-2 effective as the page builds it: each stripping storey's columns and walls get their own state. */
function model2(scene, states) {
  const element = new Map();
  states.forEach((s, k) => {
    if (s !== 'stripping') return;
    for (const [id, v] of assignMixed(scene.elements, k, 'stripping', { share: 0.5, frontDir: 0, frontSeed: 5, sceneSeed: PAGE_SEED })) element.set(id, v);
  });
  const eff = { ...resolveStoreys(scene.storeys, states), element, sceneSeed: PAGE_SEED };
  assert.deepEqual(eff.warnings, []);
  return eff;
}

const fieldsOn = (out, k) => out.items.filter((it) => it.kind === 'prop_field' && it.storey === k);

/** The scene with the page's shoring props of every shored storey (app.js worldScene()). */
function withShoring(scene, eff) {
  let extra = [];
  for (let k = 0; k < scene.storeys.length; k++) {
    if (shoredStorey(eff, k)) {
      extra = extra.concat(shoringElements(scene, k, scene.elements.length + extra.length));
    }
  }
  return { scene: { ...scene, elements: scene.elements.concat(extra) }, count: extra.length };
}

function pageOptions(scene, eff, extraCount = 0, more = {}) {
  const skip = [];
  for (let k = 0; k < scene.storeys.length; k++) if (shoredStorey(eff, k)) skip.push(k);
  return { seed: 1, sceneSeed: PAGE_SEED, density: 1.5, firstId: scene.elements.length + extraCount,
    keepOut: [{ storey: scene.start.storey || 0, x: scene.start.x, y: scene.start.y, r: 1.2 }], skipPropStoreys: skip, ...more };
}

function itemElements(items) {
  return items.map((it) => ({ id: it.id, role: 'other', clutter: true, kind: it.kind, storey: it.storey, z0: it.z0,
    z1: it.z1, geom: [0, 0], obb: it.obb, footprint: null, holes: null }));
}

// ------------------------------------------------------------------------------------------------ the checker

/** The existing floor slabs of storey k (top within 0.30 m of floor_top) and the level ones (within 0.02 m). */
function floorSlabs(els, eff, k, ft) {
  const floors = els.filter((e) => e.role === 'slab' && e.storey === k && elementExists(e, eff) && Math.abs(e.z1 - ft) <= 0.30);
  return { floors, level: floors.filter((e) => Math.abs(e.z1 - ft) <= 0.02) };
}

/** The floor rules for the plan box f: on a level floor slab (seams within 6 mm count), >= 0.30 m from every real
 * edge and hole edge, over no lowered floor slab. F: floorSlabs(...); seam(p, q): true for the edges that are seams. */
function assertFloorRules(F, ft, f, tag, seam = () => false) {
  const seamEdges = [];
  for (const fl of F.floors) {
    for (const ring of [fl.footprint, ...(fl.holes || [])]) {
      for (const [p, q] of edgesOf(ring)) {
        if (seam(p, q)) seamEdges.push([p, q]);
        else assert.ok(rectSeg(f, p, q) >= 0.30 - TOL, `${tag}: 0.30 m from the slab edge ${JSON.stringify([p, q])}`);
      }
    }
  }
  for (const [x, y] of samples(f, 0.05, 0.25)) {
    const on = F.level.some((fl) => inArea(fl, x, y)) || seamEdges.some(([p, q]) => ptSeg([x, y], p, q) <= 0.006);
    assert.ok(on, `${tag}: (${x.toFixed(3)}, ${y.toFixed(3)}) on the floor`);
  }
  for (const fl of F.floors) if (fl.z1 < ft - 0.02) assert.ok(areaRect(fl, f) > 0, `${tag}: not over a lowered slab`);
}

/** Plan distance from (x, y) to the area of the floor slabs (0 on it). */
function floorDist(floors, x, y) {
  if (floors.some((fl) => inArea(fl, x, y))) return 0;
  let d = Infinity;
  for (const fl of floors) for (const ring of [fl.footprint, ...(fl.holes || [])]) for (const [p, q] of edgesOf(ring)) d = Math.min(d, ptSeg([x, y], p, q));
  return d;
}

/**
 * The page's collision boxes of the items change nothing off the floor: a drone sphere centred 0.06 m or more off the
 * floor area (past the slab edge, over an opening), at 1.5 m above floor_top and within 0.6 m of an item's obb, is as
 * free with them as without them (vehicles.js CollisionWorld, the items added as role 'other' elements, as app.js
 * adds them). The items keep 0.30 m from the edges and the sphere is 0.35 m: 0.06 m off the floor nothing may block
 * it. Returns the number of positions tested.
 */
function assertNothingOffFloor(scene, eff, out, sceneSeed, margin = 0.6) {
  const W0 = new CollisionWorld(scene, eff, sceneSeed);
  const ids = Object.fromEntries(out.items.map((it) => [it.id, true]));
  const W1 = new CollisionWorld({ ...scene, elements: scene.elements.concat(itemElements(out.items)) }, { ...eff, exists: ids }, sceneSeed);
  const floorsOf = scene.storeys.map((st, k) => floorSlabs(scene.elements.filter((e) => !e.clutter), eff, k, st.floor_top).floors);
  let tested = 0;
  for (const it of out.items) {
    const k = it.storey;
    const z = scene.storeys[k].floor_top + 1.5;
    for (const [x, y] of samples({ ...it.obb, a: it.obb.a + margin, b: it.obb.b + margin }, 0.1, 0.15)) {
      if (floorDist(floorsOf[k], x, y) < 0.06) continue;
      tested++;
      assert.equal(W1.sphereFree(x, y, z), W0.sphereFree(x, y, z),
        `drone sphere at (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}), off the floor beside item ${it.id} (${it.kind})`);
    }
  }
  return tested;
}

/**
 * Every rule of clutter.js's header for one layout, with this file's own geometry and with CollisionWorld.
 * scene: the scene clutterLayout was given; opts: its options. seam(p, q): true for edges that are seams.
 */
function checkLayout(scene, eff, opts, out, { seam = () => false, world = true } = {}) {
  const items = out.items;
  const storeys = scene.storeys;
  const seed = opts.sceneSeed;
  const firstId = Number.isInteger(opts.firstId) ? opts.firstId : scene.elements.length;
  const els = scene.elements.filter((e) => !e.clutter);
  const exists = (e) => (eff.exists && eff.exists[e.id] === true) || elementExists(e, eff);   // eff.exists: withProps
  const keepOut = opts.keepOut || [];
  const skip = new Set(opts.skipPropStoreys || []);
  items.forEach((it, i) => {
    const tag = `item ${it.id} (${it.kind}, storey ${it.storey})`;
    assert.equal(it.id, firstId + i, `${tag}: ids run up by one from firstId`);
    assert.ok(CLUTTER_KINDS.includes(it.kind), tag);
    assert.equal(it.cls, KIND_CLS[it.kind], tag);
    assert.equal(it.subkind, it.kind === 'material_stack' ? it.subkind : null, tag);
    if (it.kind === 'material_stack') assert.ok(MATERIAL_SUBKINDS.includes(it.subkind), tag);
    const k = it.storey;
    assert.ok(Number.isInteger(k) && k >= 0 && k < storeys.length && eff.floor[k], `${tag}: on a storey with a floor`);
    const st = storeys[k];
    const ft = st.floor_top;
    const o = it.obb;
    assert.ok(Math.abs(Math.hypot(o.ux, o.uy) - 1) < 1e-9 && o.a >= o.b && o.b > 0, `${tag}: obb normalised`);
    assert.ok(Math.abs(it.z0 - ft) < 1e-9, `${tag}: stands on floor_top`);
    assert.ok(it.parts.length > 0, tag);
    const hasAbove = ceilingOver(eff, k);
    const ceil = hasAbove ? st.soffit - 0.1 : Infinity;
    // parts: inside the obb (+1 cm) and the z range, above floor_top; under the soffit - 0.1 (props: see below)
    for (const p of it.parts) {
      assert.ok(MATS.includes(p.mat), `${tag}: mat ${p.mat}`);
      assert.ok([p.cx, p.cy, p.cz, p.sx, p.sy, p.sz, p.yaw].every(Number.isFinite) && p.sx > 0 && p.sy > 0 && p.sz > 0, tag);
      if (p.shape === 'box') {
        assert.equal(p.axis, null, tag);
      } else {
        assert.equal(p.shape, 'cyl', tag);
        assert.ok(p.axis === 'z' ? p.sx === p.sy : p.axis === 'u' && p.sy === p.sz, `${tag}: cylinder sizes`);
      }
      if (p.shape === 'cyl' && p.axis === 'z') {
        const [u, v] = local(o, p.cx, p.cy);
        assert.ok(Math.abs(u) + p.sx / 2 <= o.a + 0.01 && Math.abs(v) + p.sx / 2 <= o.b + 0.01, `${tag}: disc in obb`);
      } else {
        const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
        for (const [i, j] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
          const x = p.cx + (i * p.sx * c) / 2 - (j * p.sy * s) / 2;
          const y = p.cy + (i * p.sx * s) / 2 + (j * p.sy * c) / 2;
          assert.ok(rectHas(o, x, y, 0.01), `${tag}: part corner in obb`);
        }
      }
      const z0 = p.cz - p.sz / 2, z1 = p.cz + p.sz / 2;
      assert.ok(z0 >= it.z0 - TOL && z1 <= it.z1 + TOL, `${tag}: part in the z range`);
      assert.ok(z0 >= ft - TOL, `${tag}: above floor_top`);
      if (it.kind !== 'prop_field') assert.ok(z1 <= ceil + TOL, `${tag}: under soffit - 0.1`);
    }
    // prop fields: only under slab formwork (never under a concrete ceiling), never on a skipped storey; each prop
    // from the floor to the underside above it
    if (it.kind === 'prop_field') {
      assert.ok(hasAbove && slabFormworkStands(eff, k) && !skip.has(k), `${tag}: prop field only under slab formwork and not on a skipped storey`);
      assert.equal(it.parts.length % 5, 0, tag);
      const lo = ft + 1.2, hi = st.soffit + 1.0;
      const above = els.filter((e) => e.role === 'slab' && e.storey === k + 1 && exists(e) && e.z0 > lo && e.z0 <= hi);
      const beams = els.filter((e) => e.role === 'beam' && e.storey === k + 1 && exists(e) && e.z0 > lo && e.z0 <= hi);
      for (let q = 0; q < it.parts.length; q += 5) {
        const [plate, , , , head] = it.parts.slice(q, q + 5);
        assert.ok(Math.abs(plate.cz - plate.sz / 2 - ft) < 1e-9, `${tag}: prop on the floor`);
        const cover = above.filter((e) => inArea(e, head.cx, head.cy));
        assert.ok(cover.length > 0, `${tag}: a prop stands under a slab`);
        let top = Math.min(...cover.map((e) => e.z0));
        const hp = { cx: head.cx, cy: head.cy, ux: Math.cos(head.yaw), uy: Math.sin(head.yaw), a: head.sx / 2, b: head.sy / 2 };
        for (const bm of beams) if (rectRect(hp, bm.obb) === 0) top = Math.min(top, bm.z0);
        assert.ok(Math.abs(head.cz + head.sz / 2 - top) < 1e-6, `${tag}: prop stops at the slab or beam above`);
        assert.ok(top - ft >= 1.2 - 1e-9, tag);
        for (const p of it.parts.slice(q, q + 5)) assert.ok(p.cz + p.sz / 2 <= top + TOL, `${tag}: prop part under the underside`);
      }
    }
    // floor: on a level floor slab (seams within 6 mm count), >= 0.30 m from every real edge and hole, over no lowered
    // slab; obstacles that overlap the item in height: >= 0.25 m (boxes from stages.obstacleOf, slabs as polygons).
    // A prop field: its obb keeps the floor rules (the page's collision box), each base plate both.
    const F = floorSlabs(els, eff, k, ft);
    const top = Math.min(it.z1, ceil);
    const solids = [];
    for (const e of els) {
      if (!exists(e)) continue;
      if (e.role === 'slab') {
        if (Math.max(e.z0, e.z1) > it.z0 + 0.005 && Math.min(e.z0, e.z1) < top - 0.005) solids.push({ e, slab: true });
        continue;
      }
      const s = e.storey;   // a column or wall by its own state; the other roles ignore it
      const ob = obstacleOf(e, storeys[s], stateOfElement(e, eff) ?? 'none', ceilingOver(eff, s), seed);
      if (ob && ob.z1 > it.z0 + 0.005 && ob.z0 < top - 0.005) solids.push({ e, ob });
    }
    for (const { box: f, clear, what } of ruleBoxes(it)) {
      assertFloorRules(F, ft, f, `${tag} ${what}`, seam);
      if (!clear) continue;
      for (const s of solids) {
        const d = s.slab ? areaRect(s.e, f) : rectRect(f, s.ob.obb);
        assert.ok(d >= 0.25 - TOL, `${tag} ${what}: 0.25 m from element ${s.e.id} (${s.e.role}): ${d}`);
      }
    }
    for (const d of keepOut) {
      if (Number.isInteger(d.storey) && d.storey !== k) continue;
      const [u, v] = local(o, d.x, d.y);
      assert.ok(Math.hypot(Math.max(Math.abs(u) - o.a, 0), Math.max(Math.abs(v) - o.b, 0)) >= d.r - TOL, `${tag}: keepOut`);
    }
    for (const jt of items) {
      if (jt.id <= it.id || jt.storey !== k) continue;
      assert.ok(rectRect(o, jt.obb) >= 0.05 - TOL, `${tag}: 0.05 m from item ${jt.id}`);
    }
  });
  if (!world) return;
  // the same rules through vehicles.js: per item, a world of the floors and of the obstacles overlapping its height
  for (const it of items) {
    const k = it.storey;
    const st = storeys[k];
    const top = Math.min(it.z1, ceilingOver(eff, k) ? st.soffit - 0.1 : Infinity);
    const sub = scene.elements.filter((e) => {
      if (e.clutter) return false;
      if (e.role === 'slab') {
        const fl = Number.isInteger(e.storey) && e.storey < storeys.length && Math.abs(e.z1 - storeys[e.storey].floor_top) <= 0.3;
        return fl || (Math.max(e.z0, e.z1) > it.z0 + 0.005 && Math.min(e.z0, e.z1) < top - 0.005);
      }
      const ob = obstacleOf(e, storeys[e.storey], stateOfElement(e, eff) ?? 'none', ceilingOver(eff, e.storey), seed);
      return ob && ob.z1 > it.z0 + 0.005 && ob.z0 < top - 0.005;
    });
    const W = new CollisionWorld({ ...scene, elements: sub }, eff, seed);
    for (const { box: f, clear, what } of ruleBoxes(it)) {
      for (const [x, y] of samples(f)) {
        const g = W.groundStatus(x, y, k, 0.25 - 1e-6);
        assert.ok(g.onFloor && (g.clear || !clear), `world: item ${it.id} ${what} at (${x.toFixed(3)}, ${y.toFixed(3)}) ${JSON.stringify(g)}`);
      }
      for (const [x, y] of samples(f, 0.05, 1e9)) {
        for (let q = 0; q < 16; q++) {
          const a = (q * Math.PI) / 8;
          const px = x + (0.30 - 0.031) * Math.cos(a), py = y + (0.30 - 0.031) * Math.sin(a);
          assert.ok(W.groundStatus(px, py, k, 0).onFloor, `world: item ${it.id} ${what} 0.30 m from the floor edge`);
        }
      }
    }
  }
  // the items as role 'other' elements, as the page adds them: each blocks, keepOut discs stay as free as before
  const ids = Object.fromEntries(items.map((it) => [it.id, true]));
  const W0 = new CollisionWorld(scene, eff, seed);
  const W1 = new CollisionWorld({ ...scene, elements: scene.elements.concat(itemElements(items)) }, { ...eff, exists: ids }, seed);
  for (const it of items) assert.equal(W1.groundStatus(it.obb.cx, it.obb.cy, it.storey, 0.01).clear, false, `item ${it.id} blocks`);
  for (const d of keepOut) {
    const ks = Number.isInteger(d.storey) ? [d.storey] : storeys.map((_, k) => k);
    for (const k of ks) {
      assert.equal(W1.groundStatus(d.x, d.y, k, d.r - 1e-6).clear, W0.groundStatus(d.x, d.y, k, d.r - 1e-6).clear,
        'keepOut disc unchanged by the clutter');
    }
  }
  // items against each other: a world of the other items only, 0.05 m discs
  const bare = { ...eff, exists: ids };
  for (const it of items) {
    const others = itemElements(items.filter((jt) => jt.id !== it.id && jt.storey === it.storey));
    const Wi = new CollisionWorld({ storeys, elements: others, bounds: scene.bounds }, bare, seed);
    for (const [x, y] of samples(it.obb)) assert.ok(Wi.groundStatus(x, y, it.storey, 0.05 - 1e-6).clear, `world: item ${it.id} clear of the others`);
  }
}

const layoutKey = (out) => JSON.stringify(out.items);

/**
 * The plan boxes of an item and the rules they keep: {box, clear, what}. Every box keeps the floor rules; clear: it
 * also keeps the obstacle rules. Any item but a prop field: its obb, both. A prop field: its obb keeps the floor rules
 * only (the page builds a collision box from it, and a column may stand inside a field), each base plate both.
 */
function ruleBoxes(it) {
  if (it.kind !== 'prop_field') return [{ box: it.obb, clear: true, what: 'obb' }];
  const out = [{ box: it.obb, clear: false, what: 'field box' }];
  for (let q = 0; q < it.parts.length; q += 5) {
    const p = it.parts[q];
    out.push({ box: { cx: p.cx, cy: p.cy, ux: Math.cos(p.yaw), uy: Math.sin(p.yaw), a: p.sx / 2, b: p.sy / 2 }, clear: true,
      what: `prop ${q / 5}` });
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ tables

test('exports: kinds, Turkish names, label classes, weights and materials', () => {
  assert.deepEqual([...CLUTTER_KINDS], ['prop_field', 'panel_stack', 'material_stack', 'timber_stack', 'worker',
    'wheelbarrow', 'bucket', 'debris', 'cable_reel']);
  assert.ok(Object.isFrozen(CLUTTER_KINDS) && Object.isFrozen(KIND_TR) && Object.isFrozen(MAT_COLORS) && Object.isFrozen(MATS));
  assert.deepEqual({ ...KIND_TR }, {
    prop_field: 'dikme alanı', panel_stack: 'kalıp paneli yığını', material_stack: 'malzeme yığını',
    timber_stack: 'kereste yığını', worker: 'işçi', wheelbarrow: 'el arabası', bucket: 'kova', debris: 'moloz',
    cable_reel: 'kablo makarası', rebar_bundle: 'filiz demeti', block_pallet: 'blok paleti', bags: 'çimento torbaları',
  });
  for (const k of CLUTTER_KINDS) assert.ok(['prop', 'material', 'worker'].includes(KIND_CLS[k]), k);
  assert.equal(KIND_CLS.prop_field, 'prop');
  assert.equal(KIND_CLS.worker, 'worker');
  const w = Object.values(WEIGHTS).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(w - 1) < 1e-12);
  assert.deepEqual(WEIGHTS, { panel_stack: 0.18, material_stack: 0.30, timber_stack: 0.10, worker: 0.14,
    wheelbarrow: 0.07, bucket: 0.07, debris: 0.08, cable_reel: 0.06 });
  // the brief's material names are all there, each with an sRGB hex colour from its 0..1 value
  for (const m of ['timber', 'plywood_film', 'plywood_raw', 'steel_blue', 'steel_red', 'steel_yellow', 'steel_galv',
    'rebar', 'block_grey', 'block_pumice', 'pallet', 'bag_cement', 'bag_kraft', 'bag_white', 'worker_trousers',
    'worker_vest', 'worker_shirt', 'skin', 'helmet_white', 'helmet_yellow', 'helmet_orange', 'debris', 'plastic_black',
    'plastic_orange', 'rubber']) assert.ok(MATS.includes(m), m);
  for (const m of MATS) {
    assert.match(MAT_COLORS[m], /^#[0-9a-f]{6}$/, m);
    const rgb = [1, 3, 5].map((i) => parseInt(MAT_COLORS[m].slice(i, i + 2), 16));
    assert.deepEqual(rgb, MAT_RGB[m].map((v) => Math.round(v * 255)), m);
  }
  // sim_render's prop colours are the page's PROP_COLORS (blue, red, galvanised)
  assert.equal(MAT_COLORS.steel_blue, '#1f4d9e');
  assert.equal(MAT_COLORS.steel_red, '#b3241c');
  assert.equal(MAT_COLORS.steel_galv, '#9ea3a8');
  assert.equal(CLUTTER_PARAMS.density, 1.5);
});

// ------------------------------------------------------------------------------------------------ rules

test('determinism: the same inputs give the same layout; seed and sceneSeed change it; kinds order does not', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const opts = { seed: 3, sceneSeed: PAGE_SEED, density: 2 };
  const a = clutterLayout(scene, eff, opts);
  const b = clutterLayout(JSON.parse(JSON.stringify(scene)), JSON.parse(JSON.stringify(eff)), { ...opts });
  assert.ok(a.items.length > 10);
  assert.deepEqual(a, b);
  assert.notEqual(layoutKey(clutterLayout(scene, eff, { ...opts, seed: 4 })), layoutKey(a));
  assert.notEqual(layoutKey(clutterLayout(scene, eff, { ...opts, sceneSeed: 7 })), layoutKey(a));
  const k1 = clutterLayout(scene, eff, { ...opts, kinds: ['worker', 'bucket', 'debris'] });
  const k2 = clutterLayout(scene, eff, { ...opts, kinds: ['debris', 'bucket', 'worker', 'no_such_kind'] });
  assert.deepEqual(k1, k2);
  assert.equal(a.seed, 3);
  assert.equal(a.sceneSeed, PAGE_SEED);
});

test('a storey does not depend on the others: storey 0 is the same whatever the storeys above are', () => {
  const scene = makeScene();
  const opts = { seed: 5, sceneSeed: PAGE_SEED, density: 2, firstId: 0 };
  const strip = (out) => JSON.stringify(out.items.filter((it) => it.storey === 0).map(({ id, ...rest }) => rest));
  const a = clutterLayout(scene, resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null), opts);
  const b = clutterLayout(scene, resolveStates(scene.storeys, ['concrete', 'formwork', 'starter_bars'], null), opts);
  const c = clutterLayout(scene, resolveStates(scene.storeys, ['concrete', 'none', 'none'], true), opts);
  assert.ok(a.items.some((it) => it.storey === 0));
  assert.equal(strip(b), strip(a));
  assert.equal(strip(c), strip(a));
});

const STATE_CASES = [
  { name: 'all concrete', req: ['concrete', 'concrete', 'concrete'], top: null },
  { name: 'construction order', req: ['concrete', 'formwork', 'starter_bars'], top: null },
  { name: 'formwork without a slab above', req: ['formwork', 'none', 'none'], top: false },
  { name: 'starter bars at the bottom', req: ['starter_bars', 'concrete', 'concrete'], top: null },
  { name: 'empty storey on a cast slab', req: ['concrete', 'none', 'none'], top: true },
  { name: 'formwork top with a slab', req: ['concrete', 'concrete', 'formwork'], top: true },
];

for (const c of STATE_CASES) {
  test(`every rule holds on the synthetic scene: ${c.name}`, () => {
    const scene0 = makeScene();
    const eff = resolveStates(scene0.storeys, c.req, c.top);
    const { scene, count } = withShoring(scene0, eff);
    for (const seed of [1, 2, 3]) {
      const opts = pageOptions(scene0, eff, count, { seed, density: 3, keepOut: [{ storey: 0, x: 4, y: 5, r: 1.2 },
        { storey: 1, x: 26, y: 9, r: 2.0 }] });
      const out = clutterLayout(scene, eff, opts);
      checkLayout(scene, eff, opts, out, { seam: isSeam });
      for (let k = 0; k < scene.storeys.length; k++) {
        const n = out.items.filter((it) => it.storey === k).length;
        assert.equal(out.perStorey[k].placed, n);
        assert.ok(n <= out.perStorey[k].target);
        if (!eff.floor[k]) assert.equal(n, 0, `no clutter without a floor (storey ${k})`);
        // a legacy formwork storey with the full shoring grid (1.2 m) has little room left: no fill rate is asked there
        else if (!opts.skipPropStoreys.includes(k)) assert.ok(n >= 0.6 * out.perStorey[k].target, `storey ${k}: ${n} of ${out.perStorey[k].target}`);
      }
    }
  });
}

test('no clutter on a storey whose floor does not exist', () => {
  const scene = makeScene();
  for (const [req, top, floorless] of [[['starter_bars', 'concrete', 'concrete'], null, [1, 2]],
    [['formwork', 'none', 'none'], false, [1, 2]], [['concrete', 'none', 'none'], true, [2]],
    [['concrete', 'concrete', 'none'], false, [2]]]) {
    const eff = resolveStates(scene.storeys, req, top);
    for (const seed of [1, 2, 3, 4]) {
      const out = clutterLayout(scene, eff, { seed, sceneSeed: 9, density: 4 });
      for (const k of floorless) {
        assert.equal(eff.floor[k], false);
        assert.equal(out.items.filter((it) => it.storey === k).length, 0);
        assert.equal(out.perStorey[k].skipped, 'no_floor');
      }
      assert.ok(out.items.some((it) => it.storey === 0));
    }
  }
  // the 'none' storey on a cast slab gets clutter, but no props (nothing above it)
  const eff = resolveStates(scene.storeys, ['concrete', 'none', 'none'], true);
  const out = clutterLayout(scene, eff, { seed: 1, sceneSeed: 9, density: 4 });
  assert.ok(out.items.some((it) => it.storey === 1));
  assert.ok(!out.items.some((it) => it.storey === 1 && it.kind === 'prop_field'));
});

test('prop fields: only under slab formwork above, never on skipPropStoreys, and they do appear where allowed', () => {
  const scene = makeScene();
  // formwork on every storey, the top slab cast: the slab formwork stands everywhere, and no storey is skipped
  const all = fieldEffective(scene);
  assert.deepEqual([all.state, all.slabAbove], [['formwork', 'formwork', 'formwork'], [true, true, true]]);
  const fieldStoreys = new Set();
  let props = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const out = clutterLayout(scene, all, { seed, sceneSeed: 11, density: 1.5 });
    for (const it of out.items.filter((jt) => jt.kind === 'prop_field')) {
      fieldStoreys.add(it.storey);
      props += it.parts.length / 5;
    }
    // storey 1 named in skipPropStoreys, with the page's shoring props given as elements: no field there, the
    // others keep theirs
    const shore = shoringElements(scene, 1, scene.elements.length);
    assert.ok(shore.length > 100);
    const s2 = { ...scene, elements: scene.elements.concat(shore) };
    const out2 = clutterLayout(s2, all, { seed, sceneSeed: 11, density: 1.5, skipPropStoreys: [1] });
    assert.ok(!out2.items.some((it) => it.kind === 'prop_field' && it.storey === 1));
    assert.equal(out2.perStorey[1].skipped, null);
    const keep = (o) => JSON.stringify(o.items.filter((it) => it.storey !== 1).map(({ id, ...r }) => r));
    assert.equal(keep(out2), keep(out), 'the other storeys do not change');
  }
  assert.deepEqual([...fieldStoreys].sort(), [0, 1, 2]);
  assert.ok(props > 50);
  // fields of the brief's 1.5-5 m: props are checked one by one, so a field may stand round a column
  let big = 0, roundColumn = 0, fields = 0;
  const columns = scene.elements.filter((e) => e.role === 'column');
  for (let seed = 1; seed <= 12; seed++) {
    for (const it of clutterLayout(scene, all, { seed, sceneSeed: 11, density: 1.5 }).items) {
      if (it.kind !== 'prop_field') continue;
      fields++;
      if (2 * it.obb.a >= 3.0) big++;
      if (columns.some((c) => c.storey === it.storey && rectRect(it.obb, c.obb) === 0)) roundColumn++;
      assert.ok(2 * it.obb.a <= 5.0 + 1e-9 && it.parts.length / 5 >= 2);
    }
  }
  assert.ok(big >= fields / 4, `${big} of ${fields} fields are 3 m or more long`);
  assert.ok(roundColumn > 0, 'some field stands round a column');
  // without a slab above the top storey: no field there
  const open = fieldEffective(scene, false);
  assert.deepEqual(open.slabAbove, [true, true, false]);
  for (let seed = 1; seed <= 8; seed++) {
    const out = clutterLayout(scene, open, { seed, sceneSeed: 11, density: 1.5 });
    assert.ok(!out.items.some((it) => it.kind === 'prop_field' && it.storey === 2));
    assert.ok(out.items.some((it) => it.storey === 2));
  }
  // the props under the opening [24, 28] x [12, 16] of the top slab: none stands under it
  for (let seed = 1; seed <= 12; seed++) {
    const out = clutterLayout(scene, all, { seed, sceneSeed: 11, density: 1.5, kinds: ['prop_field'] });
    for (const it of out.items.filter((jt) => jt.storey === 2)) {
      for (let q = 4; q < it.parts.length; q += 5) {
        const h = it.parts[q];
        assert.ok(!(h.cx > 24 && h.cx < 28 && h.cy > 12 && h.cy < 16), 'no prop under the opening');
      }
    }
  }
  // a slab above is not enough: under a concrete ceiling (a concrete storey, a formwork storey being the only one
  // with its slab formwork) no field stands
  const mixed = resolveStates(scene.storeys, ['concrete', 'concrete', 'formwork'], true);
  for (let seed = 1; seed <= 12; seed++) {
    const out = clutterLayout(scene, mixed, { seed, sceneSeed: 11, density: 1.5 });
    assert.ok(out.items.filter((it) => it.kind === 'prop_field').every((it) => it.storey === 2), `seed ${seed}`);
    for (const k of [0, 1]) assert.equal('prop_field' in out.perStorey[k].counts, false);
  }
});

test('props under a beam stop at its underside, elsewhere at the slab', () => {
  const scene = makeScene();
  const eff = fieldEffective(scene);
  let underBeam = 0, underSlab = 0;
  for (let seed = 1; seed <= 30; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: 2, density: 0.1, kinds: ['prop_field'] });
    for (const it of out.items) {
      const ft = scene.storeys[it.storey].floor_top;
      for (let q = 4; q < it.parts.length; q += 5) {
        const t = it.parts[q].cz + it.parts[q].sz / 2;
        if (Math.abs(t - (ft + H - 0.55)) < 1e-9) underBeam++;
        else if (Math.abs(t - (ft + H - 0.25)) < 1e-9) underSlab++;
        else assert.fail(`prop top ${t}`);
      }
    }
  }
  assert.ok(underSlab > 20, `${underSlab} under the slab`);
  assert.ok(underBeam > 0, `${underBeam} under a beam`);
});

test('density: 0 gives no item, more density gives more items; the targets follow the weights', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  for (const seed of [1, 2]) {
    const zero = clutterLayout(scene, eff, { seed, sceneSeed: 1, density: 0 });
    assert.equal(zero.items.length, 0);
    for (const k of [0, 1, 2]) assert.equal(zero.perStorey[k].target, 0);
    let prev = -1;
    let prevTarget = -1;
    for (const d of [0.5, 2, 6]) {
      const out = clutterLayout(scene, eff, { seed, sceneSeed: 1, density: d });
      const nonProp = out.items.filter((it) => it.kind !== 'prop_field').length;
      const target = [0, 1, 2].reduce((t, k) => t + out.perStorey[k].target, 0);
      assert.ok(nonProp > prev, `density ${d}: ${nonProp} items`);
      assert.ok(target > prevTarget);
      prev = nonProp;
      prevTarget = target;
    }
  }
  // the split of one storey's count by the weights (seeded stochastic rounding): 567 m^2 at 10 per 100 m^2 -> T = 57;
  // each kind gets floor(T w) or one more, the target is their sum, and no kind is placed more often than asked
  const out = clutterLayout(scene, eff, { seed: 1, sceneSeed: 1, density: 10, kinds: CLUTTER_KINDS.slice(1) });
  const area = out.perStorey[0].floor_m2;
  assert.ok(Math.abs(area - (32 * 18 - 9)) < 1e-9);
  const T = Math.round((10 * area) / 100);
  assert.equal(T, 57);
  const counts = out.perStorey[0].counts;
  assert.deepEqual(Object.keys(counts).sort(), Object.keys(WEIGHTS).sort());
  assert.equal(out.perStorey[0].target, Object.values(counts).reduce((a, b) => a + b, 0));
  const placedByKind = {};
  for (const it of out.items.filter((jt) => jt.storey === 0)) placedByKind[it.kind] = (placedByKind[it.kind] || 0) + 1;
  for (const [k, w] of Object.entries(WEIGHTS)) {
    const lo = Math.floor(T * w + 1e-9);
    assert.ok(counts[k] === lo || counts[k] === lo + 1, `${k}: ${counts[k]} for T w = ${T * w}`);
    assert.ok((placedByKind[k] || 0) <= counts[k], `${k}: ${placedByKind[k]} <= ${counts[k]}`);
  }
});

test('kinds filter: only the listed kinds, with the counts they have in the full mix', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const full = clutterLayout(scene, eff, { seed: 2, sceneSeed: 5, density: 4 });
  const only = clutterLayout(scene, eff, { seed: 2, sceneSeed: 5, density: 4, kinds: ['worker', 'wheelbarrow'] });
  assert.ok(only.items.length > 0);
  assert.ok(only.items.every((it) => it.kind === 'worker' || it.kind === 'wheelbarrow'));
  const T = Math.round((4 * full.perStorey[0].floor_m2) / 100);
  const share = (w) => T * w;
  assert.ok(Math.abs(only.perStorey[0].target - (share(0.14) + share(0.07))) <= 2);
  assert.ok(only.perStorey[0].target < full.perStorey[0].target);
  for (let k = 0; k < scene.storeys.length; k++) {
    const { worker, wheelbarrow } = full.perStorey[k].counts;
    assert.deepEqual(only.perStorey[k].counts, { worker, wheelbarrow }, `storey ${k}: the counts of the full mix`);
  }
  const none = clutterLayout(scene, eff, { seed: 2, sceneSeed: 5, density: 4, kinds: [] });
  assert.equal(none.items.length, 0);
  // prop fields: where the slab formwork stands (not under the concrete ceilings of eff)
  const props = clutterLayout(scene, fieldEffective(scene), { seed: 2, sceneSeed: 5, density: 4, kinds: ['prop_field'] });
  assert.ok(props.items.length > 0 && props.items.every((it) => it.kind === 'prop_field' && it.cls === 'prop'));
});

test('ids: unique and consecutive from firstId (default: the scene element count)', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const a = clutterLayout(scene, eff, { seed: 1, sceneSeed: 1, density: 3 });
  assert.deepEqual(a.items.map((it) => it.id), a.items.map((_, i) => scene.elements.length + i));
  const b = clutterLayout(scene, eff, { seed: 1, sceneSeed: 1, density: 3, firstId: 5000 });
  assert.deepEqual(b.items.map((it) => it.id), b.items.map((_, i) => 5000 + i));
  assert.equal(new Set(b.items.map((it) => it.id)).size, b.items.length);
  assert.deepEqual(b.items.map(({ id, ...r }) => r), a.items.map(({ id, ...r }) => r));
  // order: by storey, then kind
  const order = b.items.map((it) => it.storey * 100 + CLUTTER_KINDS.indexOf(it.kind));
  assert.deepEqual(order, [...order].sort((p, q) => p - q));
});

test('a legacy formwork storey with the full shoring grid: clutter avoids the given props, and is left out when they are not given', () => {
  const scene0 = makeScene();
  const eff = resolveStates(scene0.storeys, ['concrete', 'formwork', 'starter_bars'], null);
  assert.deepEqual([eff.state[1], eff.slabAbove[1]], ['formwork', true]);
  const bare = clutterLayout(scene0, eff, pageOptions(scene0, eff, 0, { density: 4 }));
  assert.equal(bare.perStorey[1].skipped, 'shoring_not_in_scene');
  assert.equal(bare.items.filter((it) => it.storey === 1).length, 0);
  const { scene, count } = withShoring(scene0, eff);
  assert.ok(count > 100);
  let onShored = 0;
  for (const seed of [1, 2, 3, 4]) {
    const opts = pageOptions(scene0, eff, count, { seed, density: 6 });
    const out = clutterLayout(scene, eff, opts);
    assert.equal(out.perStorey[1].skipped, null);
    checkLayout(scene, eff, opts, out, { seam: isSeam, world: seed === 1 });
    onShored += out.items.filter((it) => it.storey === 1).length;
    assert.ok(!out.items.some((it) => it.storey === 1 && it.kind === 'prop_field'));
  }
  assert.ok(onShored > 0, 'small items still fit where the shoring grid leaves room');
});

test('a stripping storey gets no shoring and no prop fields', () => {
  const scene0 = makeScene();
  // storey 1 strips its formwork under its cast slab: its columns and its wall by a front along +x (assignMixed), about
  // half of them stripped and two half-stripped at the front. Its ceiling is bare concrete, so it has no props of any
  // kind (the user's correction of 1 Dec 2026). Above it: starter bars, or formwork under a cast slab (the user's
  // distribution), which the page no longer shores either (the user's decision of the same day); or the whole storey
  // in formwork (formwork_deck), the one state the page shores: storey 2 then has the page's props, storey 1 none.
  const element = assignMixed(scene0.elements, 1, 'stripping',
    { share: 0.5, frontDir: 0, frontSeed: 5, sceneSeed: PAGE_SEED });
  const verticals = scene0.elements.filter((e) => e.storey === 1 && (e.role === 'column' || e.role === 'wall'));
  assert.equal(element.size, verticals.length);
  const states = [...element.values()].map((x) => x.state);
  for (const s of ['concrete', 'formwork', 'stripping_partial']) assert.ok(states.includes(s), `${s} on storey 1`);
  for (const [top, shored] of [['starter_bars', []], ['formwork_cast', []], ['formwork_deck', [2]]]) {
    const eff0 = { ...resolveStoreys(scene0.storeys, ['concrete', 'stripping', top]), element, sceneSeed: PAGE_SEED };
    const eff = withProps(eff0, withShoring(scene0, eff0).scene);     // the page's props stand (none: eff0 itself)
    assert.equal(eff === eff0, shored.length === 0, top);
    assert.deepEqual(eff.warnings, []);
    // the page's skip list (its SHORING_STATES storeys) does not hold the stripping storey
    const pageSkip = [];
    for (let k = 0; k < scene0.storeys.length; k++) if (SHORING_STATES.includes(eff.state[k])) pageSkip.push(k);
    assert.deepEqual(pageSkip, shored);
    assert.deepEqual(pageOptions(scene0, eff).skipPropStoreys, shored);
    // without the page's props in the scene, a shored storey is left out; the stripping storey is not one of them
    const bare = clutterLayout(scene0, eff, pageOptions(scene0, eff, 0, { density: 4 }));
    for (const k of shored) assert.equal(bare.perStorey[k].skipped, 'shoring_not_in_scene', `${top}: storey ${k}`);
    assert.notEqual(bare.perStorey[1].skipped, 'shoring_not_in_scene');
    assert.equal(bare.perStorey[1].skipped, null);
    const { scene, count } = withShoring(scene0, eff);
    assert.equal(scene.elements.filter((e) => e.prop === true && e.storey === 1).length, 0, `${top}: no prop on the stripping storey`);
    for (const k of shored) {
      const props = scene.elements.filter((e) => e.prop === true && e.storey === k).length;
      assert.ok(props > 100, `${top}: ${props} props on storey ${k}`);
    }
    for (let seed = 1; seed <= 24; seed++) {
      const opts = pageOptions(scene0, eff, count, { seed, density: seed <= 4 ? 6 : 1.5 });
      const out = clutterLayout(scene, eff, opts);
      for (let k = 0; k < scene0.storeys.length; k++) {
        assert.equal(fieldsOn(out, k).length, 0, `${top}, seed ${seed}: no prop field on storey ${k}`);
        assert.equal(out.perStorey[k].props, 0);
      }
      assert.equal('prop_field' in out.perStorey[1].counts, false, 'no field is drawn for the stripping storey');
      for (const k of shored) assert.equal(out.perStorey[k].skipped, null);
      // normal clutter stands on the stripping storey: nothing of the page's is in its way
      const mine = out.items.filter((it) => it.storey === 1);
      assert.equal(out.perStorey[1].skipped, null);
      assert.ok(mine.length > 0 && mine.length >= 0.6 * out.perStorey[1].target, `${top}, seed ${seed}: ${mine.length} of ${out.perStorey[1].target} items on the stripping storey`);
      if (seed > 4) continue;
      // its items keep 0.25 m from each column and the wall as its own state grows it: concrete 0, formwork and the
      // half state 0.12 m (each stands from floor_top to the cast slab, over every item's height)
      for (const it of mine) {
        for (const e of verticals) {
          const g = element.get(e.id).state === 'concrete' ? 0 : 0.12;
          const d = rectRect(it.obb, { ...e.obb, a: e.obb.a + g, b: e.obb.b + g });
          assert.ok(d >= 0.25 - TOL, `${top}, seed ${seed}: item ${it.id} (${it.kind}) ${d} m from element ${e.id}`);
        }
      }
      checkLayout(scene, eff, opts, out, { seam: isSeam, world: seed === 1 });
    }
  }
});

test('a formwork_deck storey: clutter stays under the slab formwork, round the page\'s props, with no prop field', () => {
  const scene0 = makeScene();
  const eff0 = model2(scene0, ['concrete', 'formwork_deck', 'empty']);
  assert.deepEqual([eff0.slabAbove, eff0.floor], [[true, false, false], [true, true, false]]);   // not cast
  assert.ok(shoredStorey(eff0, 1) && slabFormworkStands(eff0, 1) && !shoredStorey(eff0, 0) && !slabFormworkStands(eff0, 0));
  assert.deepEqual(pageOptions(scene0, eff0).skipPropStoreys, [1]);
  // without the page's props in the scene the storey is left out, as every shored storey
  const bare = clutterLayout(scene0, eff0, pageOptions(scene0, eff0, 0, { density: 4 }));
  assert.equal(bare.perStorey[1].skipped, 'shoring_not_in_scene');
  const { scene, count } = withShoring(scene0, eff0);
  assert.ok(count > 100 && scene.elements.filter((e) => e.prop === true).every((e) => e.storey === 1));
  // the props are in the scene but stages.elementExists does not let an 'other' element stand on this storey: the page
  // says that its props exist (eff.exists); without that they would not count and the storey would be left out
  assert.equal(clutterLayout(scene, eff0, pageOptions(scene0, eff0, count)).perStorey[1].skipped, 'shoring_not_in_scene');
  const eff = withProps(eff0, scene);
  const soffit = scene0.storeys[1].soffit;
  let onDeck = 0;
  for (let seed = 1; seed <= 8; seed++) {
    const opts = pageOptions(scene0, eff, count, { seed, density: 6 });
    const out = clutterLayout(scene, eff, opts);
    assert.equal(out.perStorey[1].skipped, null);
    assert.equal(out.items.filter((it) => it.kind === 'prop_field').length, 0, `seed ${seed}: no prop field`);
    for (let k = 0; k < 3; k++) {
      assert.equal('prop_field' in out.perStorey[k].counts, false, `seed ${seed}, storey ${k}`);
      assert.equal(out.perStorey[k].props, 0);
    }
    assert.equal(out.items.filter((it) => it.storey === 2).length, 0, 'nothing above the storey: its slab is not cast');
    const mine = out.items.filter((it) => it.storey === 1);
    onDeck += mine.length;
    for (const it of mine) {
      assert.ok(it.z1 <= soffit - 0.10 + TOL, `seed ${seed}: item ${it.id} (${it.kind}) under soffit - 0.10`);
      for (const p of it.parts) assert.ok(p.cz + p.sz / 2 <= soffit - 0.10 + TOL, `seed ${seed}: a part of item ${it.id}`);
    }
    checkLayout(scene, eff, opts, out, { seam: isSeam, world: seed === 1 });
  }
  assert.ok(onDeck > 0, 'small items still fit where the shoring grid leaves room');
  // the columns and the wall of the storey are obstacles up to their z1 (their forms run to the slab formwork), in
  // the collision world too; on a formwork_open storey the drawn top is lower
  const open = model2(scene0, ['concrete', 'formwork_open', 'empty']);
  const verticals = scene0.elements.filter((e) => e.storey === 1 && (e.role === 'column' || e.role === 'wall'));
  const boxesOf = (e) => new Map(new CollisionWorld(scene0, e, PAGE_SEED).boxes.map((b) => [b.id, b]));
  const [deckBoxes, openBoxes] = [boxesOf(eff0), boxesOf(open)];
  let lower = 0;
  for (const e of verticals) {
    assert.equal(deckBoxes.get(e.id).z1, e.z1, `element ${e.id}: up to z1 under the slab formwork`);
    assert.deepEqual(obstacleOf(e, scene0.storeys[1], 'formwork', ceilingOver(eff0, 1), PAGE_SEED).z1, e.z1);
    assert.ok(openBoxes.get(e.id).z1 <= e.z1);
    if (openBoxes.get(e.id).z1 < e.z1 - 0.01) lower++;
  }
  assert.ok(lower > verticals.length / 2, 'with the top open most forms end below z1');
});

test('a formwork_deck storey has a ceiling: the crawl-space rule holds under slab formwork too', () => {
  const storeys = [{ index: 0, name: 'K', elevation: 0, next_elevation: 2.2, floor_top: 0, soffit: 1.95 },
    { index: 1, name: 'L', elevation: 2.2, next_elevation: 5.2, floor_top: 2.2, soffit: 4.95 }];
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null, footprint: rect(0, 0, 12, 12), holes: [] },
    { id: 1, role: 'slab', storey: 1, z0: 1.95, z1: 2.2, obb: null, footprint: rect(0, 0, 12, 12), holes: [] },
  ];
  const scene = { storeys, elements, bounds: { min: [0, 0, -0.2], max: [12, 12, 5.2] }, start: { storey: 0, x: 1, y: 1, psi: 0 } };
  // 1.95 m under the slab formwork: a crawl space, as under a cast slab; with the top open there is no ceiling
  for (const [state, skipped] of [['formwork_deck', 'low_headroom'], ['concrete', 'low_headroom'], ['formwork_open', null]]) {
    const eff = { ...resolveStoreys(storeys, [state, 'empty']), element: new Map(), sceneSeed: 1 };
    const out = clutterLayout(scene, eff, { seed: 1, sceneSeed: 1, density: 8 });   // no skip list: the rule comes first
    assert.equal(out.perStorey[0].skipped, skipped, state);
    assert.equal(out.items.some((it) => it.storey === 0), skipped === null, state);
  }
});

test('no prop field under a concrete ceiling', () => {
  const scene = makeScene();
  const opts = (seed) => ({ seed, sceneSeed: PAGE_SEED, density: 1.5, kinds: CLUTTER_KINDS.slice() });   // no skip list
  // model 2: concrete and stripping storeys under a cast slab, and since the user's decision of 1 Dec 2026 no storey
  // under a cast slab at all (a formwork_cast one included) gets a field
  for (const states of [['concrete', 'concrete', 'concrete'], ['concrete', 'stripping', 'formwork_cast'],
    ['stripping', 'concrete', 'starter_bars'], ['concrete', 'stripping', 'concrete_open'], ['stripping', 'stripping', 'stripping'],
    ['formwork_cast', 'formwork_cast', 'starter_bars']]) {
    const eff = model2(scene, states);
    const bare = states.map((s, k) => (s === 'concrete' || s === 'stripping' ? k : -1)).filter((k) => k >= 0);
    assert.ok(bare.every((k) => eff.slabAbove[k]), 'each of them is under a cast slab');
    const others = new Set();
    for (let seed = 1; seed <= 20; seed++) {
      const out = clutterLayout(scene, eff, opts(seed));
      assert.equal(out.items.filter((it) => it.kind === 'prop_field').length, 0, `${states}: seed ${seed}, no prop field on any storey`);
      for (let k = 0; k < states.length; k++) assert.equal('prop_field' in out.perStorey[k].counts, false, `${states}: storey ${k}`);
      for (const k of bare) {
        assert.equal(fieldsOn(out, k).length, 0, `${states}: seed ${seed}, storey ${k} (${states[k]})`);
        assert.equal(out.perStorey[k].props, 0);
        assert.equal('prop_field' in out.perStorey[k].counts, false);
        if (out.items.some((it) => it.storey === k)) others.add(k);
      }
    }
    assert.deepEqual([...others].sort(), bare, `${states}: the other clutter still stands there`);
  }
  // legacy: a concrete storey under a slab (all concrete; under a formwork storey; and without an effective at all)
  const legacy = [[resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], true), [0, 1, 2]],
    [resolveStates(scene.storeys, ['concrete', 'formwork', 'starter_bars'], null), [0]],
    [resolveStates(scene.storeys, ['concrete', 'concrete', 'formwork'], true), [0, 1]], [null, [0, 1, 2]]];
  for (const [eff, bare] of legacy) {
    let n = 0;
    for (let seed = 1; seed <= 20; seed++) {
      const out = clutterLayout(scene, eff, opts(seed));
      for (const k of bare) {
        if (eff) assert.deepEqual([eff.state[k], eff.slabAbove[k]], ['concrete', true]);
        assert.equal(fieldsOn(out, k).length, 0, `legacy, seed ${seed}, storey ${k}`);
        assert.equal(out.perStorey[k].props, 0);
        n += out.items.filter((it) => it.storey === k).length;
      }
    }
    assert.ok(n > 0);
  }
});

test('prop fields only under slab formwork', () => {
  const scene = makeScene();
  const shore = shoringElements(scene, 1, scene.elements.length);
  assert.ok(shore.length > 100);
  const shoredScene = { ...scene, elements: scene.elements.concat(shore) };
  // model 2 (the page, the data generator): no storey under a cast slab keeps its slab formwork (the user's decision
  // of 1 Dec 2026), so a formwork_cast storey under its cast slab gets no prop field either, without a skip list
  const m2 = model2(scene, ['concrete', 'formwork_cast', 'starter_bars']);
  assert.ok(m2.slabAbove[0] && m2.slabAbove[1] && !slabFormworkStands(m2, 0) && !slabFormworkStands(m2, 1));
  let onFormwork = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 1.5 };
    const out = clutterLayout(scene, m2, opts);
    assert.equal(out.items.filter((it) => it.kind === 'prop_field').length, 0, `model 2, seed ${seed}`);
    for (let k = 0; k < 3; k++) assert.equal('prop_field' in out.perStorey[k].counts, false, `model 2, seed ${seed}, storey ${k}`);
    onFormwork += out.items.filter((it) => it.storey === 1).length;
    checkLayout(scene, m2, opts, out, { seam: isSeam, world: seed === 1 });
  }
  assert.ok(onFormwork > 0, 'the other clutter still stands on the formwork_cast storey');
  // legacy (built by tests only): formwork with a slab above keeps the old rule, which keeps the field geometry tested
  for (const [name, eff] of [['legacy', resolveStates(scene.storeys, ['concrete', 'formwork', 'starter_bars'], null)]]) {
    assert.ok(slabFormworkStands(eff, 1) && eff.slabAbove[0] && !slabFormworkStands(eff, 0), name);
    const fieldStoreys = new Set();
    let seedsWithFields = 0;
    for (let seed = 1; seed <= 12; seed++) {
      const opts = { seed, sceneSeed: PAGE_SEED, density: 1.5 };
      // storey 1 (slab formwork above) is not in skipPropStoreys: prop fields stand there, and only there
      const out = clutterLayout(scene, eff, opts);
      for (const it of out.items) if (it.kind === 'prop_field') fieldStoreys.add(it.storey);
      if (fieldsOn(out, 1).length) seedsWithFields++;
      checkLayout(scene, eff, opts, out, { seam: isSeam, world: seed === 1 });
      // the same storey in skipPropStoreys (the page): none, with its shoring props in the scene and without them
      const skipped = clutterLayout(shoredScene, eff, { ...opts, firstId: shoredScene.elements.length, skipPropStoreys: [1] });
      assert.equal(skipped.items.filter((it) => it.kind === 'prop_field').length, 0, `${name}, seed ${seed}`);
      assert.equal(skipped.perStorey[1].skipped, null);
      const bare = clutterLayout(scene, eff, { ...opts, skipPropStoreys: [1] });
      assert.equal(bare.items.filter((it) => it.kind === 'prop_field').length, 0, `${name}, seed ${seed}`);
      assert.equal(bare.perStorey[1].skipped, 'shoring_not_in_scene');
    }
    assert.deepEqual([...fieldStoreys], [1], `${name}: fields on the slab-formwork storey only`);
    assert.ok(seedsWithFields >= 6, `${name}: ${seedsWithFields} of 12 seeds have a field`);
  }
});

test('the seam between two floor slabs is not an edge; a lowered floor slab is never stood on', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  let across = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: 3, density: 4 });
    for (const it of out.items.filter((jt) => jt.storey === 1)) {
      const xs = corners(it.obb).map((p) => p[0]);
      if (Math.min(...xs) < 20 && Math.max(...xs) > 20.005) across++;
    }
  }
  assert.ok(across > 0, 'some items stand across the 5 mm seam');
  // a storey with a slab 0.2 m lower beside the main one (within the 0.30 m floor tolerance)
  const storeys = [{ index: 0, name: 'K', elevation: 0, next_elevation: 3, floor_top: 0, soffit: 2.7 }];
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: -0.25, z1: 0, obb: null, footprint: rect(0, 0, 10, 10), holes: [] },
    { id: 1, role: 'slab', storey: 0, z0: -0.45, z1: -0.2, obb: null, footprint: rect(10.004, 0, 16, 10), holes: [] },
  ];
  const s2 = { storeys, elements, bounds: { min: [0, 0, -0.45], max: [16, 10, 3] }, start: { storey: 0, x: 1, y: 1, psi: 0 } };
  const e2 = resolveStates(storeys, ['concrete'], false);
  let near = 0;
  for (let seed = 1; seed <= 8; seed++) {
    const out = clutterLayout(s2, e2, { seed, sceneSeed: 1, density: 12 });
    assert.ok(out.items.length > 3);
    assert.ok(Math.abs(out.perStorey[0].floor_m2 - 100) < 1e-9, 'only the level slab counts as usable floor');
    for (const it of out.items) {
      assert.ok(areaRect(elements[1], it.obb) > 0, 'never over the lower slab');
      if (Math.max(...corners(it.obb).map((p) => p[0])) > 9.7) near++;
    }
    checkLayout(s2, e2, { seed, sceneSeed: 1 }, out, { seam: (p, q) => [10, 10.004].some((x) => p[0] === x && q[0] === x), world: false });
  }
  assert.ok(near > 0, 'the step between the two slabs is a seam, not a 0.30 m edge');
});

test('a crawl space under a slab (less than 2.0 m of headroom) gets no clutter', () => {
  const storeys = [{ index: 0, name: 'K', elevation: 0, next_elevation: 0.6, floor_top: 0, soffit: 0.45 },
    { index: 1, name: 'L', elevation: 0.6, next_elevation: 3.6, floor_top: 0.6, soffit: 3.0 }];
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null, footprint: rect(0, 0, 12, 12), holes: [] },
    { id: 1, role: 'slab', storey: 1, z0: 0.45, z1: 0.6, obb: null, footprint: rect(0, 0, 12, 12), holes: [] },
    { id: 2, role: 'slab', storey: 2, z0: 3.45, z1: 3.6, obb: null, footprint: rect(0, 0, 12, 12), holes: [] },
  ];
  const scene = { storeys, elements, bounds: { min: [0, 0, -0.2], max: [12, 12, 3.6] }, start: { storey: 1, x: 1, y: 1, psi: 0 } };
  const eff = resolveStates(storeys, ['concrete', 'concrete'], null);
  const out = clutterLayout(scene, eff, { seed: 1, sceneSeed: 1, density: 8 });
  assert.equal(out.perStorey[0].skipped, 'low_headroom');
  assert.ok(!out.items.some((it) => it.storey === 0));
  assert.ok(out.items.some((it) => it.storey === 1));
  checkLayout(scene, eff, { seed: 1, sceneSeed: 1 }, out);
});

test('keepOut discs hold on their own storey only; earlier clutter in the scene is ignored', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const base = { seed: 6, sceneSeed: 4, density: 4, firstId: 0 };
  const free = clutterLayout(scene, eff, base);
  const ko = { storey: 0, x: 20, y: 12, r: 4.0 };
  const held = clutterLayout(scene, eff, { ...base, keepOut: [ko] });
  const strip = (out, k) => JSON.stringify(out.items.filter((it) => it.storey === k).map(({ id, ...r }) => r));
  assert.equal(strip(held, 1), strip(free, 1));
  assert.equal(strip(held, 2), strip(free, 2));
  assert.ok(free.items.some((it) => it.storey === 0 && Math.hypot(it.obb.cx - ko.x, it.obb.cy - ko.y) < ko.r));
  checkLayout(scene, eff, { ...base, keepOut: [ko] }, held, { seam: isSeam, world: false });
  // a keepOut without a storey holds everywhere
  const everywhere = clutterLayout(scene, eff, { ...base, keepOut: [{ x: 20, y: 12, r: 4.0 }] });
  checkLayout(scene, eff, { ...base, keepOut: [{ x: 20, y: 12, r: 4.0 }] }, everywhere, { seam: isSeam, world: false });
  // the page may hand the scene back with this clutter in it (role 'other', clutter: true): same layout
  const again = clutterLayout({ ...scene, elements: scene.elements.concat(itemElements(free.items)) }, eff, base);
  assert.equal(layoutKey(again), layoutKey(free));
});

test('missing or odd options fall back to the defaults', () => {
  const scene = makeScene();
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const d = clutterLayout(scene, eff, { sceneSeed: 1 });
  const e = clutterLayout(scene, eff, { sceneSeed: 1, seed: 0, density: 1.5, kinds: CLUTTER_KINDS, firstId: scene.elements.length });
  assert.deepEqual(d, e);
  assert.deepEqual(clutterLayout(scene, eff, { sceneSeed: 1, density: NaN }), e);
  assert.equal(clutterLayout(scene, eff, { sceneSeed: 1, density: -3 }).items.length, 0);
  assert.deepEqual(clutterLayout({}, null, {}).items, []);
  const noEff = clutterLayout(scene, null, { sceneSeed: 1 });
  assert.deepEqual(noEff, clutterLayout(scene, resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], true), { sceneSeed: 1 }));
});

test('item shapes: workers 1.6-1.9 m, wheelbarrows about 1.4 x 0.6 x 0.6 m, debris and reels at their sizes', () => {
  const scene = makeScene();
  const eff = fieldEffective(scene);                 // formwork storeys, so that prop fields appear too
  const seen = {};
  for (let seed = 1; seed <= 10; seed++) {
    for (const it of clutterLayout(scene, eff, { seed, sceneSeed: 8, density: 6 }).items) {
      (seen[it.kind] = seen[it.kind] || []).push(it);
      if (it.kind === 'material_stack') (seen[it.subkind] = seen[it.subkind] || []).push(it);
    }
  }
  for (const k of CLUTTER_KINDS) assert.ok((seen[k] || []).length > 0, `${k} appears`);
  for (const s of MATERIAL_SUBKINDS) assert.ok((seen[s] || []).length > 0, `${s} appears`);
  const h = (it) => it.z1 - it.z0;
  for (const it of seen.worker) {
    assert.ok(h(it) >= 1.6 - TOL && h(it) <= 1.9 + TOL);
    assert.ok(it.obb.a * 2 > 0.5 && it.obb.a * 2 < 0.7 && it.obb.b * 2 < 0.4, 'a worker is about 0.6 x 0.3 m');
    assert.ok(it.parts.some((p) => p.mat.startsWith('helmet_')) && it.parts.some((p) => p.mat.startsWith('worker_vest')));
  }
  for (const it of seen.wheelbarrow) {
    assert.ok(it.obb.a * 2 >= 1.39 && it.obb.a * 2 <= 1.51, `length ${it.obb.a * 2}`);
    assert.ok(it.obb.b * 2 >= 0.5 && it.obb.b * 2 <= 0.66, `width ${it.obb.b * 2}`);
    assert.ok(h(it) >= 0.55 - TOL && h(it) <= 0.62 + TOL);
    assert.ok(it.parts.some((p) => p.mat === 'rubber' && p.shape === 'cyl' && p.axis === 'u'));
  }
  for (const it of seen.bucket) assert.ok(h(it) >= 0.27 - TOL && h(it) <= 0.36 + TOL);
  for (const it of seen.debris) {
    assert.ok(h(it) >= 0.2 - TOL && h(it) <= 0.5 + TOL);
    assert.ok(2 * it.obb.b >= 0.6 - TOL && 2 * it.obb.a <= 1.5 + TOL, `debris pile ${2 * it.obb.a} x ${2 * it.obb.b} m`);
    assert.ok(it.parts.length >= 5);
  }
  for (const it of seen.cable_reel) {
    const flanges = it.parts.filter((p) => p.mat === 'reel_wood' || p.mat === 'steel_galv');
    assert.equal(flanges.length, 2);
    for (const f of flanges) assert.ok(f.sy >= 0.6 - TOL && f.sy <= 0.9 + TOL, 'drum diameter 0.6-0.9 m');
  }
  for (const it of seen.panel_stack) assert.ok(h(it) <= 1.6 + TOL);
  for (const it of seen.rebar_bundle) assert.ok(it.obb.a * 2 >= 3 - 0.2 && it.obb.a * 2 <= 12.1);
  for (const it of seen.block_pallet) assert.ok(it.parts.some((p) => p.mat === 'pallet') && h(it) <= 1.2 + TOL);
  for (const it of seen.timber_stack) assert.ok(it.parts.every((p) => p.mat === 'timber'));
  // no textured page material on a cylinder other than rebar and painted steel (box uv would seam)
  for (const list of Object.values(seen)) {
    for (const it of list) {
      for (const p of it.parts) if (p.shape === 'cyl') assert.ok(!['timber', 'plywood_film', 'plywood_raw'].includes(p.mat), p.mat);
    }
  }
});

test('debris piles: U(0.6, 1.5) x U(0.6, 1.5) m, the base the size of the pile, every chunk on it', () => {
  const scene = makeOpen();
  const eff = resolveStates(scene.storeys, ['concrete'], true);
  let n = 0, lo = Infinity, hi = 0;
  for (let seed = 1; seed <= 20; seed++) {
    for (const it of clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 20, kinds: ['debris'] }).items) {
      n++;
      const [A, B] = [it.obb.a, it.obb.b];
      assert.ok(2 * B >= 0.6 - TOL && 2 * A <= 1.5 + TOL, `pile ${2 * A} x ${2 * B} m`);
      lo = Math.min(lo, 2 * B);
      hi = Math.max(hi, 2 * A);
      const base = it.parts[0];
      assert.ok(base.mat === 'debris' && Math.abs(base.cz - base.sz / 2) < 1e-9 && base.sz <= 0.08 + TOL);
      assert.ok(Math.abs(Math.max(base.sx, base.sy) - 2 * A) < 1e-9 && Math.abs(Math.min(base.sx, base.sy) - 2 * B) < 1e-9,
        'the base is the pile');
      const bo = { cx: base.cx, cy: base.cy, ux: Math.cos(base.yaw), uy: Math.sin(base.yaw), a: base.sx / 2, b: base.sy / 2 };
      for (const p of it.parts.slice(1)) {
        const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
        for (const [i, j] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
          assert.ok(rectHas(bo, p.cx + (i * p.sx * c - j * p.sy * s) / 2, p.cy + (i * p.sx * s + j * p.sy * c) / 2, 1e-9), 'chunk on the base');
        }
      }
    }
  }
  assert.ok(n > 500, `${n} piles`);
  assert.ok(lo < 0.65 && hi > 1.45, `sides from ${lo} to ${hi} m: the whole range`);
});

// ------------------------------------------------------------------------------------------------ prop-field boxes

test('prop fields: the field box keeps the floor rules as a whole (not past a slab edge, not over an opening)', (t) => {
  const scene = makeL();
  const eff = fieldEffective(scene);
  const cols = scene.elements.filter((e) => e.role === 'column');
  let fields = 0, roundColumn = 0, offFloor = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 1.5, kinds: ['prop_field'] };
    const out = clutterLayout(scene, eff, opts);
    // the drone first (the reviewer's case: an invisible box past the facade), then every rule
    offFloor += assertNothingOffFloor(scene, eff, out, PAGE_SEED);
    checkLayout(scene, eff, opts, out, { world: seed <= 10 });
    fields += out.items.length;
    roundColumn += out.items.filter((it) => cols.some((c) => rectRect(it.obb, c.obb) === 0)).length;
  }
  t.diagnostic(`${fields} fields in 40 layouts, ${roundColumn} round a column; ${offFloor} drone positions off the floor`);
  assert.ok(offFloor > 300, `${offFloor} drone positions off the floor tested`);
  assert.ok(fields >= 60, `${fields} fields in 40 layouts`);
  assert.ok(roundColumn > 0, 'a field may still stand round a column');
});

test('prop fields: no field box over a lowered floor slab (a pocket 0.15 m down whose edges are seams)', () => {
  // a 12 x 12 m floor under a slab, with a 1.2 x 1.2 m pocket in the middle: a hole of the floor slab filled by a
  // floor slab 0.15 m lower (its edges are seams: props may stand right by it, but never on it, and no field box
  // covers it)
  const pocket = rect(5.4, 5.4, 6.6, 6.6);
  const scene = oneStorey([[rect(0, 0, 12, 12), [pocket]]], { above: [rect(0, 0, 12, 12), []],
    extra: [{ role: 'slab', storey: 0, z0: -0.4, z1: -0.15, footprint: pocket, holes: [] }] });
  const eff = fieldEffective(scene);
  const onPocket = (p, q) => [p, q].every(([x, y]) => (x === 5.4 || x === 6.6 || y === 5.4 || y === 6.6)
    && x >= 5.4 && x <= 6.6 && y >= 5.4 && y <= 6.6);
  const low = { footprint: pocket, holes: [] };
  let fields = 0, beside = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 1.5, kinds: ['prop_field'] };
    const out = clutterLayout(scene, eff, opts);
    checkLayout(scene, eff, opts, out, { seam: onPocket, world: seed <= 5 });
    for (const it of out.items) {
      fields++;
      assert.ok(areaRect(low, it.obb) > 0, `seed ${seed}: field ${it.id} box over the lowered slab`);
      if (areaRect(low, it.obb) < 0.5) beside++;
    }
  }
  assert.ok(fields >= 60, `${fields} fields`);
  assert.ok(beside > 0, 'some field stands by the pocket');
});

// ------------------------------------------------------------------------------------------------ counts and seeds

test('counts: each kind gets T x its weight on average, drawn per storey, per kind and per seed', () => {
  const scene = makeTower(3);
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  const T = 10;                                     // 672 m^2 at the page's 1.5 per 100 m^2
  const placed = {}, sum = {}, mixes = new Set();
  let layouts = 0, storeysDiffer = 0, wheelVsBucket = 0;
  const outs = [];
  for (let seed = 1; seed <= 60; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 1.5 });
    outs.push(out);
    for (const it of out.items) placed[it.kind] = (placed[it.kind] || 0) + 1;
  }
  // every kind of the mix turns up at the page's density (a fixed split rounded the small weights to 0 on every
  // storey); under these concrete ceilings no prop field does
  for (const kind of Object.keys(WEIGHTS)) assert.ok(placed[kind] > 0, `${kind} appears`);
  assert.equal(placed.prop_field, undefined, 'no prop field under a concrete ceiling');
  for (const out of outs) {
    const vecs = [];
    for (let k = 0; k < 3; k++) {
      const p = out.perStorey[k];
      assert.equal(Math.round((1.5 * p.floor_m2) / 100), T);
      layouts++;
      for (const [kind, w] of Object.entries(WEIGHTS)) {
        const lo = Math.floor(T * w + 1e-9);
        assert.ok(p.counts[kind] === lo || p.counts[kind] === lo + 1, `${kind}: ${p.counts[kind]} for T w = ${T * w}`);
        sum[kind] = (sum[kind] || 0) + p.counts[kind];
      }
      if (p.counts.wheelbarrow !== p.counts.bucket) wheelVsBucket++;
      vecs.push(JSON.stringify(Object.keys(WEIGHTS).map((kind) => p.counts[kind])));
    }
    vecs.forEach((v) => mixes.add(v));
    if (new Set(vecs).size > 1) storeysDiffer++;
  }
  for (const [kind, w] of Object.entries(WEIGHTS)) {
    const mean = sum[kind] / layouts;
    assert.ok(Math.abs(mean - T * w) < 0.15, `${kind}: mean count ${mean.toFixed(3)} for T w = ${T * w}`);
  }
  assert.ok(mixes.size >= 10, `${mixes.size} different mixes: the mix changes with the seed`);
  assert.ok(storeysDiffer >= 40, `${storeysDiffer} of 60 layouts: identical storeys get different mixes`);
  // wheelbarrow and bucket share a weight: with one draw for all kinds their counts would always agree
  assert.ok(wheelVsBucket >= 30, `${wheelVsBucket} of ${layouts}: the kinds draw their counts independently`);
});

test('seeds: each kind count comes from the stream of its storey and kind (the seed chain of the header)', () => {
  for (const [scene, req] of [[makeTower(3), ['concrete', 'concrete', 'concrete']],
    [makeScene(), ['concrete', 'concrete', 'concrete']], [makeScene(), ['concrete', 'formwork', 'starter_bars']]]) {
    const eff = resolveStates(scene.storeys, req, null);
    for (const seed of [1, 2, 3, 7]) {
      const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 2 });
      for (let k = 0; k < scene.storeys.length; k++) {
        const p = out.perStorey[k];
        if (p.skipped) {
          assert.deepEqual(p.counts, {});
          continue;
        }
        const T = Math.round((2 * p.floor_m2) / 100);
        const want = {};
        for (const kind of CLUTTER_KINDS) {
          const r = countRng(PAGE_SEED, seed, k, kind);
          if (kind === 'prop_field') {
            // a field count is drawn only where the slab formwork stands (the formwork storey of the third case)
            if (slabFormworkStands(eff, k)) want[kind] = 1 + Math.min(2, Math.floor(3 * r()));
            continue;
          }
          const x = T * WEIGHTS[kind], n = Math.floor(x + 1e-9);
          want[kind] = n + (r() < x - n ? 1 : 0);
        }
        assert.deepEqual(p.counts, want, `storey ${k}, seed ${seed}`);
        assert.equal(p.target, Object.values(want).reduce((a, b) => a + b, 0));
      }
    }
  }
});

test('seeds: storeys with the same floor get different layouts', () => {
  const scene = makeTower(3);
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  let same = 0, n = 0;
  for (let seed = 1; seed <= 10; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 3 });
    const at = [0, 1, 2].map((k) => new Set(out.items.filter((it) => it.storey === k).map(spotKey)));
    for (const key of at[1]) {
      n++;
      if (at[0].has(key) || at[2].has(key)) same++;
    }
  }
  assert.ok(n > 150, `${n} items on storey 1`);
  assert.ok(same <= 0.02 * n, `${same} of ${n} storey-1 items stand where an item of storey 0 or 2 stands`);
});

test('seeds: the items of a kind are drawn one by one (their subkinds and colours differ)', () => {
  const scene = makeTower(3);
  const eff = resolveStates(scene.storeys, ['concrete', 'concrete', 'concrete'], null);
  let uniform = 0, groups = 0;
  for (let seed = 1; seed <= 10; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 3 });
    for (let k = 0; k < 3; k++) {
      for (const kind of ['panel_stack', 'material_stack', 'worker']) {
        const its = out.items.filter((it) => it.storey === k && it.kind === kind);
        if (its.length < 2) continue;
        groups++;
        if (new Set(its.map(lookKey)).size === 1) uniform++;
      }
    }
  }
  assert.ok(groups >= 60, `${groups} groups`);
  assert.ok(uniform <= 0.1 * groups, `${uniform} of ${groups} storey groups of one kind look all the same`);
  // the prop fields of a storey too: each draws its own tube size (one shared stream would give them all one size)
  let pairs = 0;
  const formwork = fieldEffective(scene);
  for (let seed = 1; seed <= 20; seed++) {
    const out = clutterLayout(scene, formwork, { seed, sceneSeed: PAGE_SEED, density: 3, kinds: ['prop_field'] });
    for (let k = 0; k < 3; k++) {
      const tubes = out.items.filter((it) => it.storey === k).map((it) => it.parts[1].sx);
      pairs += (tubes.length * (tubes.length - 1)) / 2;
      assert.equal(new Set(tubes).size, tubes.length, `seed ${seed}, storey ${k}: two fields with one tube size`);
    }
  }
  assert.ok(pairs >= 20, `${pairs} pairs of fields on a storey`);
});

test('seeds: items of different kinds do not share a stream (their first poses differ)', () => {
  // a 100 x 100 m open floor and 30 items: nearly every item stands at its first pose. Panel stacks and timber stacks
  // draw the same number of choices before their first pose, so with one stream for both kinds (the kind left out of
  // the item seed) the j-th of each would stand at the same spot.
  const scene = oneStorey([[rect(0, 0, 100, 100), []]]);
  const eff = resolveStates(scene.storeys, ['concrete'], false);
  let pairs = 0, close = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 0.3 };
    const panels = clutterLayout(scene, eff, { ...opts, kinds: ['panel_stack'] }).items;
    const timber = clutterLayout(scene, eff, { ...opts, kinds: ['timber_stack'] }).items;
    for (const a of panels) {
      for (const b of timber) {
        pairs++;
        if (Math.hypot(a.obb.cx - b.obb.cx, a.obb.cy - b.obb.cy) < 0.3) close++;
      }
    }
  }
  assert.ok(pairs >= 100, `${pairs} pairs`);
  assert.equal(close, 0, `${close} of ${pairs} panel stack / timber stack pairs stand at the same spot`);
});

// ------------------------------------------------------------------------------------------------ heights

test('obstacles count where they overlap the item in height: nothing tall by a landing, low items under it', () => {
  const scene = makeLanding();
  const eff = resolveStates(scene.storeys, ['concrete'], false);
  const slab = { footprint: LANDING_SLAB, holes: [] };
  let tall = 0, under = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 30, kinds: ['worker', 'panel_stack', 'bucket'] };
    const out = clutterLayout(scene, eff, opts);
    if (seed <= 4) checkLayout(scene, eff, opts, out);
    for (const it of out.items) {
      const d = Math.min(areaRect(slab, it.obb), rectRect(it.obb, LANDING_BOX));
      if (it.z1 > 0.9 + 0.005) {
        tall++;
        assert.ok(d >= 0.25 - TOL, `${it.kind} ${it.z1.toFixed(2)} m high, ${d.toFixed(3)} m from a landing at 0.9 m`);
      } else if (it.kind === 'bucket' && d === 0) {
        under++;
      }
    }
  }
  assert.ok(tall > 30, `${tall} items taller than the landings' underside`);
  assert.ok(under > 10, `${under} buckets under a landing`);
});

// ------------------------------------------------------------------------------------------------ the brief's numbers

test('prop fields: 1-3 per storey, about 80 % axis-aligned, 48-60 mm tubes on 0.12-0.16 m plates', () => {
  const scene = makeOpen();
  const eff = fieldEffective(scene);
  const drawn = { 1: 0, 2: 0, 3: 0 };
  let fields = 0, aligned = 0, props = 0;
  for (let seed = 1; seed <= 150; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 1.5, kinds: ['prop_field'] });
    const c = out.perStorey[0].counts.prop_field;
    assert.ok(Number.isInteger(c) && c >= 1 && c <= 3, `fields drawn: ${c}`);
    drawn[c]++;
    assert.equal(out.items.length, c, 'on an open floor every field drawn is placed');
    for (const it of out.items) {
      fields++;
      if (Math.abs(it.obb.ux) > 1 - 1e-9 || Math.abs(it.obb.uy) > 1 - 1e-9) aligned++;
      for (let q = 0; q < it.parts.length; q += 5) {
        const [plate, tube, collar, inner, head] = it.parts.slice(q, q + 5);
        const H = head.cz + head.sz / 2;
        props++;
        assert.ok(plate.sx === plate.sy && plate.sx >= 0.12 && plate.sx <= 0.16, `base plate ${plate.sx}`);
        assert.ok(plate.sz >= 0.006 && plate.sz <= 0.012, `plate thickness ${plate.sz}`);
        assert.ok(tube.sx === tube.sy && tube.sx >= 0.048 && tube.sx <= 0.060, `outer tube ${tube.sx}`);
        assert.ok(Math.abs(collar.sx - (tube.sx + 0.024)) < 1e-12 && collar.mat === 'steel_dark', 'collar');
        assert.ok(Math.abs(inner.sx - 0.8 * tube.sx) < 1e-12, 'inner tube 0.8 x the outer');
        assert.ok(head.sx === plate.sx && Math.abs(head.sz - plate.sz) < 1e-12, 'head plate as the base plate');
        assert.ok(collar.cz >= Math.min(1.5, H - 0.3) - 1e-9 && collar.cz <= 2.0, `collar at ${collar.cz}`);
      }
    }
  }
  assert.ok(drawn[1] > 25 && drawn[2] > 25 && drawn[3] > 25, `fields per storey ${JSON.stringify(drawn)}`);
  assert.ok(aligned >= 0.7 * fields && aligned <= 0.9 * fields, `${aligned} of ${fields} fields axis-aligned`);
  assert.ok(props > 1000);
});

test('material stacks 0.4 / 0.4 / 0.2; bearers, pallets and bag pallets at their probabilities', () => {
  const scene = makeOpen();
  const eff = resolveStates(scene.storeys, ['concrete'], true);
  const n = {}, yes = {};
  const tally = (key, v) => {
    n[key] = (n[key] || 0) + 1;
    yes[key] = (yes[key] || 0) + (v ? 1 : 0);
  };
  let placed = 0, target = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const out = clutterLayout(scene, eff, { seed, sceneSeed: PAGE_SEED, density: 3, kinds: CLUTTER_KINDS.slice(1) });
    placed += out.perStorey[0].placed;
    target += out.perStorey[0].target;
    for (const it of out.items) {
      const bearers = it.parts.filter((p) => p.mat === 'timber' && p.sx === 0.08).length;
      if (it.kind === 'material_stack') {
        tally('material', true);
        for (const s of MATERIAL_SUBKINDS) tally(s, it.subkind === s);
        if (it.subkind === 'rebar_bundle') tally('rebar bearers', bearers === 3);
        if (it.subkind === 'block_pallet') tally('block pallet', it.parts.some((p) => p.mat === 'pallet'));
        if (it.subkind === 'bags') tally('bags on a pallet', it.parts.some((p) => p.mat === 'pallet'));
      }
      if (it.kind === 'panel_stack') tally('panel bearers', bearers === 2);
      if (it.kind === 'timber_stack') tally('timber bearers', bearers === 2);
    }
  }
  // on the open floor (nearly) every item is placed, so the placed mix is the drawn mix
  assert.ok(placed >= 0.98 * target, `${placed} of ${target} placed`);
  const share = (key) => yes[key] / n[key];
  for (const [key, p, tol, min] of [['rebar_bundle', 0.4, 0.07, 400], ['block_pallet', 0.4, 0.07, 400], ['bags', 0.2, 0.06, 400],
    ['rebar bearers', 0.6, 0.1, 150], ['panel bearers', 0.5, 0.1, 200], ['timber bearers', 0.5, 0.1, 120],
    ['bags on a pallet', 0.5, 0.12, 60], ['block pallet', 1, 0, 100]]) {
    assert.ok(n[key] >= min, `${key}: ${n[key]} items`);
    assert.ok(Math.abs(share(key) - p) <= tol + 1e-12, `${key}: ${share(key).toFixed(3)} (${p})`);
  }
});

test('positions are uniform by area over the floor slabs of a storey', () => {
  const scene = makeTwoSlabs();
  const eff = resolveStates(scene.storeys, ['concrete'], false);
  let onB = 0, n = 0;
  for (let seed = 1; seed <= 30; seed++) {
    const opts = { seed, sceneSeed: PAGE_SEED, density: 6, kinds: ['worker', 'wheelbarrow', 'bucket', 'debris', 'cable_reel'] };
    const out = clutterLayout(scene, eff, opts);
    if (seed <= 2) checkLayout(scene, eff, opts, out, { seam: isSeam30 });
    for (const it of out.items) {
      n++;
      if (it.obb.cx > 30.002) onB++;
    }
  }
  assert.ok(n > 500, `${n} items`);
  // the 200 m^2 slab is a quarter of the floor (a little less of the room left by the 0.30 m edge rule)
  assert.ok(onB / n > 0.19 && onB / n < 0.31, `${onB} of ${n} items on the 200 m^2 slab`);
});

test('items may stand where an element that is not there yet will stand (the scene as it stands)', () => {
  // one storey in formwork without a slab above: its 4 x 3 m stair is not cast yet, its column is (in formwork)
  const stair = { role: 'stair', storey: 0, z0: 0, z1: 3.0, obb: { cx: 15, cy: 10, ux: 1, uy: 0, a: 2, b: 1.5 } };
  const scene = oneStorey([[rect(0, 0, 30, 20), []]], { extra: [stair, column(0, 6, 6, 0, 3.0)] });
  const later = resolveStates(scene.storeys, ['formwork'], false);
  const cast = resolveStates(scene.storeys, ['concrete'], false);
  const st = scene.elements.find((e) => e.role === 'stair');
  assert.equal(elementExists(st, later), false);
  assert.equal(elementExists(st, cast), true);
  let over = 0;
  for (let seed = 1; seed <= 12; seed++) {
    for (const eff of [later, cast]) {
      const opts = { seed, sceneSeed: PAGE_SEED, density: 4 };
      const out = clutterLayout(scene, eff, opts);
      if (seed <= 2) checkLayout(scene, eff, opts, out);
      const near = out.items.filter((it) => rectRect(it.obb, st.obb) < 0.25).length;
      if (eff === later) over += near;
      else assert.equal(near, 0, 'nothing by the cast stair');
    }
  }
  assert.ok(over > 0, 'some item stands where the stair will stand');
});

// ------------------------------------------------------------------------------------------------ the real scene

test('real scene package 68e8e7ff5377dbdf: all concrete and the construction-order states', { skip: SKIP_REAL }, (t) => {
  const model = JSON.parse(readFileSync(REAL, 'utf8'));
  const n = model.storeys.length;
  // Both cases are legacy effectives (stages.resolveStates), which only tests build: they keep the old full-grid path
  // (formwork under a slab above is shored) tested on a real scene. The second is the construction order of the
  // page's button (#b-seq) in the old keys; the page itself is model 2, where that order (concrete, formwork_cast,
  // starter_bars) has no props at all and only a formwork_deck storey is shored (1 Dec 2026).
  const cases = [
    ['all concrete', model.storeys.map(() => 'concrete')],
    ['construction order, legacy keys', model.storeys.map((_, k) => (n >= 3 && k === n - 1 ? 'starter_bars'
      : n >= 2 && k === n - 2 ? 'formwork' : k === n - 1 ? 'formwork' : 'concrete'))],
  ];
  for (const [name, req] of cases) {
    const eff = resolveStates(model.storeys, req, null);
    const { scene, count } = withShoring(model, eff);
    const opts = pageOptions(model, eff, count);
    clutterLayout(scene, eff, opts);                                  // warm-up (JIT), not timed
    const t0 = performance.now();
    const reps = 5;
    let out;
    for (let r = 0; r < reps; r++) out = clutterLayout(scene, eff, opts);
    const ms = (performance.now() - t0) / reps;
    const parts = out.items.reduce((s, it) => s + it.parts.length, 0);
    const kinds = {};
    for (const it of out.items) kinds[it.subkind || it.kind] = (kinds[it.subkind || it.kind] || 0) + 1;
    t.diagnostic(`${name}: ${out.items.length} items, ${parts} parts, ${ms.toFixed(1)} ms per layout; `
      + `per storey ${JSON.stringify(Object.values(out.perStorey).map((p) => [p.placed, p.target, p.tries, p.skipped]))}; ${JSON.stringify(kinds)}`);
    assert.ok(ms < 500, `${ms} ms`);
    for (let k = 0; k < n; k++) {
      const p = out.perStorey[k];
      assert.ok(Math.abs(p.floor_m2 - 696.6) < 0.1, `usable floor ${p.floor_m2}`);
      assert.ok(p.placed <= p.target);
      // under a full shoring grid (the legacy formwork storey here) little fits: no fill rate is asked there
      if (!opts.skipPropStoreys.includes(k)) assert.ok(p.placed >= 0.8 * p.target && p.placed >= 5, `storey ${k}: ${p.placed} of ${p.target}`);
    }
    if (name !== 'all concrete') {
      assert.ok(count > 100, 'the legacy formwork storey has the full shoring grid');
      assert.ok(!out.items.some((it) => it.storey === n - 2 && it.kind === 'prop_field'));
      assert.ok(!out.items.some((it) => it.storey === n - 1 && it.kind === 'prop_field'), 'nothing above the starter bars');
      // a call that names the shored storey but passes the scene without its props: that storey is left out, not filled
      const bare = clutterLayout(model, eff, pageOptions(model, eff, count));
      assert.equal(bare.perStorey[n - 2].skipped, 'shoring_not_in_scene');
    }
    // a caller that skips its shored storeys (as the page does) never gets a prop field: none under a concrete ceiling
    assert.equal(out.items.filter((it) => it.kind === 'prop_field').length, 0, `${name}: no prop field`);
    const c0 = performance.now();
    checkLayout(scene, eff, opts, out);
    t.diagnostic(`${name}: checks in ${(performance.now() - c0).toFixed(0)} ms`);
  }
});

test('real scene package 68e8e7ff5377dbdf: prop-field boxes stay on the floor; at the page density every kind of the mix appears', { skip: SKIP_REAL }, (t) => {
  const model = JSON.parse(readFileSync(REAL, 'utf8'));
  const n = model.storeys.length;
  const eff = resolveStates(model.storeys, model.storeys.map(() => 'concrete'), null);
  const formwork = fieldEffective(model);
  const T = Math.round((1.5 * 696.6) / 100);
  const placed = {}, sum = {};
  let layouts = 0, fields = 0, offFloor = 0;
  const outs = [];
  for (let seed = 1; seed <= 50; seed++) {
    const opts = pageOptions(model, eff, 0, { seed });                // the page's options: density 1.5, start keepOut
    const out = clutterLayout(model, eff, opts);
    outs.push(out);
    for (const it of out.items) placed[it.kind] = (placed[it.kind] || 0) + 1;
    if (seed > 20) continue;
    // prop fields stand only under slab formwork: the same options on formwork storeys, none of them skipped.
    // Each field's box (the page's collision box): on the floor, 0.30 m from the slab edge and from every opening
    const shored = clutterLayout(model, formwork, opts);
    for (const it of shored.items.filter((jt) => jt.kind === 'prop_field')) {
      fields++;
      const ft = model.storeys[it.storey].floor_top;
      assertFloorRules(floorSlabs(model.elements, formwork, it.storey, ft), ft, it.obb, `seed ${seed}: field ${it.id} box`);
    }
    if (seed <= 10) offFloor += assertNothingOffFloor(model, formwork, shored, PAGE_SEED);
  }
  // all concrete, as the page lays it out: every kind of the mix appears, and no prop field (concrete ceilings)
  for (const kind of Object.keys(WEIGHTS)) assert.ok(placed[kind] > 0, `${kind} appears`);
  assert.equal(placed.prop_field, undefined, 'no prop field under a concrete ceiling');
  for (const out of outs) {
    for (let k = 0; k < n; k++) {
      layouts++;
      for (const kind of Object.keys(WEIGHTS)) sum[kind] = (sum[kind] || 0) + out.perStorey[k].counts[kind];
    }
  }
  for (const [kind, w] of Object.entries(WEIGHTS)) {
    const mean = sum[kind] / layouts;
    assert.ok(Math.abs(mean - T * w) < 0.15, `${kind}: mean count ${mean.toFixed(3)} for T w = ${T * w}`);
  }
  t.diagnostic(`T = ${T} per storey; over 50 layouts: ${JSON.stringify(placed)}; ${fields} field boxes checked in 20, `
    + `${offFloor} drone positions off the floor in 10`);
  assert.ok(fields > 40 && offFloor > 300, `${fields} fields, ${offFloor} drone positions off the floor`);
});

// ------------------------------------------------------------------------------------------------ replay options (TWIN_PLAN Task 4)

test('clutterLayout excludeKinds and onlyStoreys', () => {
  const scene = makeScene();
  const eff = fieldEffective(scene);                 // formwork storeys: there are prop fields to leave out
  const opts = { seed: 5, sceneSeed: PAGE_SEED, density: 3, firstId: 500 };
  const strip = (items) => JSON.stringify(items.map(({ id, ...rest }) => rest));
  const full = clutterLayout(scene, eff, opts);
  assert.ok(full.items.some((it) => it.kind === 'prop_field') && [0, 1, 2].every((k) => full.items.some((it) => it.storey === k)));
  // excludeKinds: none of the kind, no count drawn for it, the same layout as naming the other kinds
  const noProps = clutterLayout(scene, eff, { ...opts, excludeKinds: ['prop_field'] });
  assert.ok(noProps.items.length > 0 && noProps.items.every((it) => it.kind !== 'prop_field'));
  for (const k of [0, 1, 2]) {
    assert.equal('prop_field' in noProps.perStorey[k].counts, false);
    assert.equal(noProps.perStorey[k].props, 0);
  }
  const others = CLUTTER_KINDS.filter((k) => k !== 'prop_field');
  assert.equal(layoutKey(noProps), layoutKey(clutterLayout(scene, eff, { ...opts, kinds: others })));
  assert.deepEqual(noProps.items.map((it) => it.id), noProps.items.map((_, i) => 500 + i));
  // with kinds: the exclusion is taken from the kinds named
  const two = clutterLayout(scene, eff, { ...opts, kinds: ['worker', 'bucket', 'prop_field'], excludeKinds: ['prop_field', 'bucket'] });
  assert.ok(two.items.length > 0 && two.items.every((it) => it.kind === 'worker'));
  // an unknown kind, an empty list and a non-array change nothing
  for (const ex of [[], ['nope'], null, 'prop_field', undefined]) {
    assert.equal(layoutKey(clutterLayout(scene, eff, { ...opts, excludeKinds: ex })), layoutKey(full), JSON.stringify(ex));
  }
  assert.deepEqual(clutterLayout(scene, eff, { ...opts, excludeKinds: CLUTTER_KINDS.slice() }).items, []);
  // onlyStoreys: the items of those storeys exactly as in the full layout (a storey does not depend on the others),
  // nothing elsewhere, the ids counted from firstId
  const one = clutterLayout(scene, eff, { ...opts, onlyStoreys: [1] });
  assert.ok(one.items.length > 0 && one.items.every((it) => it.storey === 1));
  assert.equal(strip(one.items), strip(full.items.filter((it) => it.storey === 1)));
  assert.deepEqual(one.items.map((it) => it.id), one.items.map((_, i) => 500 + i));
  assert.deepEqual([one.perStorey[0].skipped, one.perStorey[1].skipped, one.perStorey[2].skipped], ['not_selected', null, 'not_selected']);
  assert.deepEqual([one.perStorey[0].placed, one.perStorey[0].target, one.perStorey[2].placed], [0, 0, 0]);
  assert.deepEqual(one.perStorey[1], full.perStorey[1]);
  const pair = clutterLayout(scene, eff, { ...opts, onlyStoreys: [2, 0, 2] });
  assert.equal(strip(pair.items), strip(full.items.filter((it) => it.storey !== 1)));
  assert.deepEqual(clutterLayout(scene, eff, { ...opts, onlyStoreys: [] }).items, []);
  assert.deepEqual(clutterLayout(scene, eff, { ...opts, onlyStoreys: [7] }).items, []);
  for (const all of [null, undefined, 1]) {
    assert.equal(layoutKey(clutterLayout(scene, eff, { ...opts, onlyStoreys: all })), layoutKey(full), String(all));
  }
  // the replay's use: the camera storey only, never a prop field, and the keep-out discs of the walk path respected
  const keepOut = [4, 8, 12, 16, 20, 24, 28].map((x) => ({ storey: 1, x, y: 6, r: 0.4 }));
  const walk = { ...opts, onlyStoreys: [1], excludeKinds: ['prop_field'], keepOut };
  const out = clutterLayout(scene, eff, walk);
  assert.ok(out.items.length > 0 && out.items.every((it) => it.storey === 1 && it.kind !== 'prop_field'));
  checkLayout(scene, eff, walk, out, { seam: isSeam });
  assert.equal(layoutKey(clutterLayout(scene, eff, walk)), layoutKey(out));
});
