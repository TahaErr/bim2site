// Tests of stages.js. Run from the project root: node --test "scripts/cmp728/sim3d/web/*.test.mjs" (the quoted glob;
// Node 24 does not expand a folder argument). Synthetic storeys and elements only.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  STATES, PARAMS, mulberry32, uniform, integer, seedFor, resolveStates, elementExists, verticalParts, formworkTop,
  obstacleOf, barLayout, wallBarLayout, isWallLike, STOREY_STATES, SLAB_CAST, STAIRS_EXIST, SHORING_STATES,
  STOREY_WORDS, resolveStoreys, isValidCombination, enumerateCombinations, ELEMENT_STATES, ELEMENT_WORDS, FACES,
  assignMixed, stateOfElement, openFacesOf, overrideMap, ceilingAbove, ceilingFormwork,
} from './stages.js';

const EPS = 1e-9;
const within = (x, lo, hi, tol = EPS) => x >= lo - tol && x <= hi + tol;
const near = (a, b, tol = EPS) => Math.abs(a - b) <= tol;

function storeysN(n, h = 3.6, named = true) {
  return Array.from({ length: n }, (_, k) => ({
    index: k, ...(named ? { name: `Kat ${k + 1}` } : {}), elevation: k * h, next_elevation: (k + 1) * h,
    floor_top: k * h, soffit: (k + 1) * h - 0.25,
  }));
}

const ST = { index: 0, name: 'Kat 1', elevation: 0, next_elevation: 3.6, floor_top: 0.0, soffit: 3.35 };
const ST2 = { index: 1, name: 'Kat 2', elevation: 3.6, next_elevation: 7.2, floor_top: 3.6, soffit: 6.95 };
const COLUMN = { id: 7, role: 'column', storey: 0, z0: 0.0, z1: 3.35,
  obb: { cx: 4, cy: 2, ux: Math.cos(0.5), uy: Math.sin(0.5), a: 0.30, b: 0.20 } };
const WALL = { id: 9, role: 'wall', storey: 0, z0: 0.0, z1: 3.35, obb: { cx: 10, cy: 5, ux: 0, uy: 1, a: 1.5, b: 0.125 } };

function frame(el) {
  const o = el.obb;
  const L = Math.hypot(o.ux, o.uy);
  return { cx: o.cx, cy: o.cy, ux: o.ux / L, uy: o.uy / L, a: o.a, b: o.b, yaw: Math.atan2(o.uy, o.ux) };
}

function toLocal(f, x, y) {
  const dx = x - f.cx;
  const dy = y - f.cy;
  return [dx * f.ux + dy * f.uy, -dx * f.uy + dy * f.ux];
}

function boxLocal(f, bx) {
  const [lu, lv] = toLocal(f, bx.cx, bx.cy);
  return { u0: lu - bx.sx / 2, u1: lu + bx.sx / 2, v0: lv - bx.sy / 2, v1: lv + bx.sy / 2,
    z0: bx.cz - bx.sz / 2, z1: bx.cz + bx.sz / 2 };
}

/** Each local box of `got` sits on one rectangle (u0, u1, v0, v1) of `want`, and each rectangle holds one box. */
function sameRects(got, want, what) {
  assert.equal(got.length, want.length, `${what}: ${got.length} members`);
  const used = new Set();
  for (const g of got) {
    const i = want.findIndex((r, j) => !used.has(j) && near(g.u0, r[0], 1e-9) && near(g.u1, r[1], 1e-9)
      && near(g.v0, r[2], 1e-9) && near(g.v1, r[3], 1e-9));
    assert.ok(i >= 0, `${what}: a member off its place (${[g.u0, g.u1, g.v0, g.v1].map((x) => x.toFixed(4))})`);
    used.add(i);
  }
}

// ------------------------------------------------------------------------------------------------ random numbers

test('mulberry32 is deterministic, in [0, 1) and roughly uniform', () => {
  const a = mulberry32(12345);
  const b = mulberry32(12345);
  let sum = 0;
  for (let i = 0; i < 20000; i++) {
    const x = a();
    assert.equal(x, b());
    assert.ok(x >= 0 && x < 1);
    sum += x;
  }
  assert.ok(Math.abs(sum / 20000 - 0.5) < 0.01);
  assert.notEqual(mulberry32(1)(), mulberry32(2)());
});

test('uniform and integer stay in their ranges and integer reaches every value', () => {
  const r = mulberry32(3);
  const seen = new Set();
  for (let i = 0; i < 5000; i++) {
    const u = uniform(r, 2.6, 3.3);
    assert.ok(u >= 2.6 && u < 3.3);
    const k = integer(r, 4, 17);
    assert.ok(Number.isInteger(k) && k >= 4 && k <= 16);
    seen.add(k);
  }
  assert.equal(seen.size, 13);
  assert.equal(integer(r, 5, 5), 5);
});

test('seedFor is a stable unsigned 32-bit mix, distinct per element of a scene', () => {
  const s = seedFor(20261129, 0);
  assert.ok(Number.isInteger(s) && s >= 0 && s < 2 ** 32);
  assert.equal(seedFor(20261129, 0), s);
  const seeds = new Set();
  for (let i = 0; i < 10000; i++) seeds.add(seedFor(42, i));
  assert.equal(seeds.size, 10000);
  assert.notEqual(seedFor(1, 5), seedFor(2, 5));
  assert.equal(seedFor('scene-a', 1), seedFor('scene-a', 1));
  assert.notEqual(seedFor('scene-a', 1), seedFor('scene-b', 1));
  assert.equal(seedFor(undefined, 3), seedFor(0, 3));
});

// ------------------------------------------------------------------------------------------------ state rules

const CODE_WORDS = /concrete|formwork|starter|none|_|\bid\b/i;

function checkWarnings(ws) {
  for (const w of ws) {
    assert.equal(typeof w, 'string');
    assert.ok(!CODE_WORDS.test(w), `warning carries a code: ${w}`);
  }
}

test('rules 1 and 4: all concrete, with and without the slab above the top storey', () => {
  const s = storeysN(3);
  let r = resolveStates(s, ['concrete', 'concrete', 'concrete'], true);
  assert.deepEqual(r.state, ['concrete', 'concrete', 'concrete']);
  assert.deepEqual(r.slabAbove, [true, true, true]);
  assert.deepEqual(r.floor, [true, true, true]);
  assert.deepEqual(r.warnings, []);
  r = resolveStates(s, ['concrete', 'concrete', 'concrete'], false);
  assert.deepEqual(r.slabAbove, [true, true, false]);
  assert.deepEqual(r.warnings, []);
});

test('rule 1: the lowest floor slab exists even when nothing stands', () => {
  const r = resolveStates(storeysN(2), ['none', 'none'], true);
  assert.deepEqual(r.state, ['none', 'none']);
  assert.deepEqual(r.slabAbove, [false, false]);
  assert.deepEqual(r.floor, [true, false]);
  assert.deepEqual(r.warnings, []);
});

test('rule 2: above starter bars there is no slab and every higher storey is none', () => {
  const r = resolveStates(storeysN(4), ['concrete', 'starter_bars', 'concrete', 'formwork'], true);
  assert.deepEqual(r.state, ['concrete', 'starter_bars', 'none', 'none']);
  assert.deepEqual(r.slabAbove, [true, false, false, false]);
  assert.deepEqual(r.floor, [true, true, false, false]);
  assert.equal(r.warnings.length, 1);
  const w = r.warnings[0];
  assert.match(w, /"Kat 3" ve "Kat 4" boş bırakıldı/);
  assert.match(w, /"Kat 2" filiz donatısı aşamasında/);
  checkWarnings(r.warnings);
  // a single forced storey uses the singular form
  const one = resolveStates(storeysN(3), ['starter_bars', 'none', 'concrete'], false);
  assert.deepEqual(one.state, ['starter_bars', 'none', 'none']);
  assert.match(one.warnings[0], /^"Kat 3" boş bırakıldı: altındaki "Kat 1" filiz/);
});

test('rule 2: starter bars on the top storey ignore a requested slab above, with a warning', () => {
  const r = resolveStates(storeysN(2), ['concrete', 'starter_bars'], true);
  assert.deepEqual(r.state, ['concrete', 'starter_bars']);
  assert.deepEqual(r.slabAbove, [true, false]);
  assert.equal(r.warnings.length, 1);
  assert.match(r.warnings[0], /"Kat 2" filiz donatısı aşamasında olduğu için üstüne döşeme konmadı/);
  checkWarnings(r.warnings);
  assert.deepEqual(resolveStates(storeysN(2), ['concrete', 'starter_bars'], false).warnings, []);
});

test('rule 3: a storey above a none storey is none', () => {
  const r = resolveStates(storeysN(4), ['concrete', 'none', 'formwork', 'concrete'], true);
  assert.deepEqual(r.state, ['concrete', 'none', 'none', 'none']);
  assert.deepEqual(r.slabAbove, [true, false, false, false]);
  assert.deepEqual(r.floor, [true, true, false, false]);
  assert.equal(r.warnings.length, 1);
  assert.match(r.warnings[0], /"Kat 3" ve "Kat 4" boş bırakıldı: altlarındaki "Kat 2" boş/);
  checkWarnings(r.warnings);
});

test('rule 4, third case: the slab above the highest standing storey below a none storey', () => {
  const s = storeysN(3);
  assert.deepEqual(resolveStates(s, ['concrete', 'formwork', 'none'], true).slabAbove, [true, true, false]);
  assert.deepEqual(resolveStates(s, ['concrete', 'formwork', 'none'], false).slabAbove, [true, false, false]);
  // the defaults: true for concrete, false for formwork
  assert.deepEqual(resolveStates(s, ['concrete', 'formwork', 'none']).slabAbove, [true, false, false]);
  assert.deepEqual(resolveStates(s, ['concrete', 'concrete', 'none']).slabAbove, [true, true, false]);
  assert.deepEqual(resolveStates(s, ['concrete', 'concrete', 'formwork'], null).slabAbove, [true, true, false]);
  assert.deepEqual(resolveStates(s, ['formwork', 'none', 'none'], true).floor, [true, true, false]);
});

test("the user's example: only the first 3 of 5 storeys are chosen", () => {
  const s = storeysN(5);
  let r = resolveStates(s, ['concrete', 'concrete', 'concrete', 'none', 'none'], true);
  assert.deepEqual(r.state, ['concrete', 'concrete', 'concrete', 'none', 'none']);
  assert.deepEqual(r.slabAbove, [true, true, true, false, false]);
  assert.deepEqual(r.floor, [true, true, true, true, false]);
  assert.deepEqual(r.warnings, []);
  r = resolveStates(s, ['concrete', 'concrete', 'concrete', 'none', 'none'], false);
  assert.deepEqual(r.slabAbove, [true, true, false, false, false]);
  assert.deepEqual(r.floor, [true, true, true, false, false]);
  assert.deepEqual(r.warnings, []);
  // the third storey in formwork: cast but not stripped with the slab, not cast without it
  r = resolveStates(s, ['concrete', 'concrete', 'formwork', 'none', 'none'], true);
  assert.deepEqual(r.slabAbove, [true, true, true, false, false]);
  // the same choice as a scene that holds only those 3 storeys
  r = resolveStates(storeysN(3), ['concrete', 'concrete', 'concrete'], true);
  assert.deepEqual(r.slabAbove, [true, true, true]);
  assert.deepEqual(r.warnings, []);
});

test('unknown and missing requests become none; unnamed storeys are counted', () => {
  let r = resolveStates(storeysN(3), ['concrete', 'glass', 'concrete'], true);
  assert.deepEqual(r.state, ['concrete', 'none', 'none']);
  assert.equal(r.warnings.length, 2);
  assert.match(r.warnings[0], /"Kat 2" için seçilen durum tanınmadı/);
  checkWarnings(r.warnings);
  r = resolveStates(storeysN(3), ['concrete'], true);
  assert.deepEqual(r.state, ['concrete', 'none', 'none']);
  assert.deepEqual(r.slabAbove, [true, false, false]);
  assert.deepEqual(r.warnings, []);
  r = resolveStates(storeysN(3, 3.6, false), ['starter_bars', 'concrete', 'concrete'], false);
  assert.match(r.warnings[0], /^2\. kat ve 3\. kat boş bırakıldı: altlarındaki 1\. kat filiz/);
  assert.deepEqual(resolveStates([], [], true), { state: [], slabAbove: [], floor: [], warnings: [] });
});

test('elementExists follows the effective states', () => {
  const eff = resolveStates(storeysN(3), ['concrete', 'formwork', 'none'], false);    // slabAbove [T, F, F]
  const el = (role, storey) => ({ id: 0, role, storey });
  assert.equal(elementExists(el('slab', 0), eff), true);
  assert.equal(elementExists(el('slab', 1), eff), true);
  assert.equal(elementExists(el('slab', 2), eff), false);
  assert.equal(elementExists(el('slab', 3), eff), false);
  assert.equal(elementExists(el('beam', 1), eff), true);
  assert.equal(elementExists(el('beam', 2), eff), false);
  assert.equal(elementExists(el('column', 1), eff), true);
  assert.equal(elementExists(el('wall', 2), eff), false);
  assert.equal(elementExists(el('stair', 0), eff), true);
  assert.equal(elementExists(el('stair', 1), eff), false);      // formwork without a slab above: not cast
  assert.equal(elementExists(el('other', 2), eff), false);
  const eff2 = resolveStates(storeysN(2), ['concrete', 'formwork'], true);                  // slabAbove [T, T]
  assert.equal(elementExists(el('stair', 1), eff2), true);      // cast, not yet stripped
  assert.equal(elementExists(el('slab', 2), eff2), true);       // the slab above the top storey
  const eff3 = resolveStates(storeysN(2), ['starter_bars', 'concrete'], true);
  assert.equal(elementExists(el('column', 0), eff3), true);
  assert.equal(elementExists(el('stair', 0), eff3), false);
  assert.equal(elementExists(el('slab', 1), eff3), false);
});

// ------------------------------------------------------------------------------------------------ storey states (model 2)

const USER_MIX = ['concrete', 'stripping', 'formwork_cast', 'starter_bars'];      // the user's distribution (§6)

/** §6's rules written out on their own, not with stages.js's code, for a brute-force check of the lists. */
function rulesOracle(seq, list) {
  const cast = (st) => ['concrete', 'stripping', 'formwork_cast'].includes(st);
  if (seq.every((st) => st === 'empty')) return false;
  for (let k = 1; k < seq.length; k++) if (seq[k] !== 'empty' && !cast(seq[k - 1])) return false;      // rule 1
  if (list === 'rules') return true;
  for (let k = 0; k < seq.length; k++) {                                                                // rule 3
    if (['stripping', 'formwork_cast'].includes(seq[k])
      && seq.slice(k + 1).some((st) => ['concrete', 'stripping', 'concrete_open'].includes(st))) return false;
  }
  if (seq[0] === 'empty') return false;                                                                 // rule 4
  for (let k = 0; k + 1 < seq.length; k++) if (cast(seq[k]) && seq[k + 1] === 'empty') return false;
  return true;
}

test('storey states: nine keys, the slab-cast, stairs and shoring sets', () => {
  assert.deepEqual(STOREY_STATES, ['concrete', 'stripping', 'formwork_cast', 'concrete_open', 'formwork_open',
    'formwork_deck', 'erection', 'starter_bars', 'empty']);
  assert.deepEqual(SLAB_CAST, ['concrete', 'stripping', 'formwork_cast']);          // formwork_deck is not cast
  assert.deepEqual(STAIRS_EXIST, ['concrete', 'concrete_open', 'stripping', 'formwork_cast']);
  // props hold the slab formwork, so they stand only on the storey whose slab formwork stands before the pour
  // (formwork_deck, the user's confirmation of 1 Dec 2026): none under a concrete ceiling (stripping, formwork_cast)
  assert.deepEqual(SHORING_STATES, ['formwork_deck']);
  assert.ok(Object.isFrozen(SHORING_STATES));
  // the page's Turkish names (§6's table): one per state, in the same order, with no code words
  assert.deepEqual(STOREY_WORDS, {
    concrete: 'beton', stripping: 'kalıp sökülüyor', formwork_cast: 'kalıp, üstü dökülmüş',
    concrete_open: 'beton, üstü açık', formwork_open: 'kalıp, üstü açık', formwork_deck: 'tüm kat kalıpta',
    erection: 'kalıp kuruluyor', starter_bars: 'filiz', empty: 'boş',
  });
  assert.deepEqual(Object.keys(STOREY_WORDS), [...STOREY_STATES]);
  checkWarnings(Object.values(STOREY_WORDS));
  for (const x of [STOREY_STATES, SLAB_CAST, STAIRS_EXIST, SHORING_STATES, STOREY_WORDS]) assert.ok(Object.isFrozen(x));
  assert.deepEqual(STATES, ['concrete', 'formwork', 'starter_bars', 'none']);       // the page's old states stay
});

test('resolveStoreys keeps every rule-valid combination unchanged', () => {
  const s = storeysN(4);
  const all = enumerateCombinations(4, 'rules');
  assert.equal(all.length, 320);                                                    // not an empty loop
  for (const seq of all) {
    const r = resolveStoreys(s, seq);
    assert.equal(r.model, 2);
    assert.deepEqual(r.state, seq);
    assert.deepEqual(r.warnings, []);
  }
});

test('resolveStoreys empties an unsupported storey with one plain Turkish warning', () => {
  const req = ['starter_bars', 'concrete'];
  let r = resolveStoreys(storeysN(2), req);
  assert.deepEqual(r.state, ['starter_bars', 'empty']);
  assert.deepEqual(req, ['starter_bars', 'concrete']);                              // the request is left as it is
  assert.deepEqual(r.warnings,
    ['"Kat 2" boş bırakıldı: altındaki "Kat 1" filiz aşamasında ve filizlerin üstünde döşeme ya da kat olmaz.']);
  checkWarnings(r.warnings);
  r = resolveStoreys(storeysN(1), ['bogus']);
  assert.deepEqual(r.state, ['empty']);
  assert.deepEqual(r.warnings, ['"Kat 1" için seçilen durum tanınmadı, kat boş bırakıldı.']);
  checkWarnings(r.warnings);
  // each state whose slab above is not cast stops every storey above it; one warning names them all
  const why = {
    concrete_open: 'için seçilen durum "beton, üstü açık" ve üst döşemesi dökülmemiş bir katın üstünde kat duramaz.',
    formwork_open: 'için seçilen durum "kalıp, üstü açık" ve üst döşemesi dökülmemiş bir katın üstünde kat duramaz.',
    formwork_deck: 'için seçilen durum "tüm kat kalıpta" ve üst döşemesi dökülmemiş bir katın üstünde kat duramaz.',
    erection: 'için seçilen durum "kalıp kuruluyor" ve üst döşemesi dökülmemiş bir katın üstünde kat duramaz.',
    starter_bars: 'filiz aşamasında ve filizlerin üstünde döşeme ya da kat olmaz.',
    empty: 'boş ve boş bir katın üstünde kat duramaz.',
  };
  assert.deepEqual(Object.keys(why), STOREY_STATES.filter((st) => !SLAB_CAST.includes(st)));
  for (const [cause, tail] of Object.entries(why)) {
    r = resolveStoreys(storeysN(4), [cause, 'concrete', 'empty', 'formwork_cast']);
    assert.deepEqual(r.state, [cause, 'empty', 'empty', 'empty'], cause);
    assert.deepEqual(r.warnings, [`"Kat 2" ve "Kat 4" boş bırakıldı: altlarındaki "Kat 1" ${tail}`]);
    checkWarnings(r.warnings);
  }
  // the first cause is named, also when it is not right below
  r = resolveStoreys(storeysN(4), ['concrete', 'formwork_open', 'empty', 'stripping']);
  assert.deepEqual(r.state, ['concrete', 'formwork_open', 'empty', 'empty']);
  assert.equal(r.warnings.length, 1);
  assert.match(r.warnings[0], /^"Kat 4" boş bırakıldı: altındaki "Kat 2" için seçilen durum "kalıp, üstü açık" ve/);
});

test('resolveStoreys: unknown and missing requests, the old keys, unnamed storeys and no storeys', () => {
  let r = resolveStoreys(storeysN(3), ['concrete', 'glass', 'concrete']);
  assert.deepEqual(r.state, ['concrete', 'empty', 'empty']);
  assert.equal(r.warnings.length, 2);
  assert.match(r.warnings[0], /^"Kat 2" için seçilen durum tanınmadı/);
  assert.match(r.warnings[1], /^"Kat 3" boş bırakıldı: altındaki "Kat 2" boş ve/);
  checkWarnings(r.warnings);
  r = resolveStoreys(storeysN(3), ['concrete']);                                    // missing: empty, no warning
  assert.deepEqual(r.state, ['concrete', 'empty', 'empty']);
  assert.deepEqual(r.warnings, []);
  r = resolveStoreys(storeysN(2), ['formwork', 'none']);                            // the page maps these on load
  assert.deepEqual(r.state, ['empty', 'empty']);
  assert.equal(r.warnings.length, 2);
  checkWarnings(r.warnings);
  r = resolveStoreys(storeysN(3, 3.6, false), ['erection', 'concrete', 'concrete']);
  assert.match(r.warnings[0],
    /^2\. kat ve 3\. kat boş bırakıldı: altlarındaki 1\. kat için seçilen durum "kalıp kuruluyor"/);
  const nothing = { model: 2, state: [], slabAbove: [], floor: [], warnings: [], mixed: [] };
  assert.deepEqual(resolveStoreys([], []), nothing);
  assert.deepEqual(resolveStoreys(undefined, undefined, null), nothing);
  assert.deepEqual(resolveStoreys(storeysN(2), null).state, ['empty', 'empty']);
});

test('resolveStoreys gives slabAbove and floor from the states', () => {
  let r = resolveStoreys(storeysN(4), USER_MIX);
  assert.deepEqual(r.state, USER_MIX);
  assert.deepEqual(r.slabAbove, [true, true, true, false]);
  assert.deepEqual(r.floor, [true, true, true, true]);
  assert.deepEqual(r.warnings, []);
  r = resolveStoreys(storeysN(3), ['concrete', 'concrete_open', 'empty']);
  assert.deepEqual(r.slabAbove, [true, false, false]);
  assert.deepEqual(r.floor, [true, true, false]);
  r = resolveStoreys(storeysN(2), ['formwork_cast', 'empty']);                      // a cast slab, nothing on it yet
  assert.deepEqual(r.slabAbove, [true, false]);
  assert.deepEqual(r.floor, [true, true]);
  r = resolveStoreys(storeysN(2), ['stripping', 'concrete']);                       // the top storey's slab too
  assert.deepEqual(r.slabAbove, [true, true]);
  r = resolveStoreys(storeysN(2), ['empty', 'empty']);                              // the lowest floor always exists
  assert.deepEqual(r.slabAbove, [false, false]);
  assert.deepEqual(r.floor, [true, false]);
});

test('resolveStoreys passes mixed settings through only for stripping and erection storeys', () => {
  const s = storeysN(4);
  const mixed = [0, 1, 2, 3].map((k) => ({ share: 0.2 * (k + 1), frontDir: k, frontSeed: 10 + k, halfShare: 0.15 }));
  let r = resolveStoreys(s, ['concrete', 'stripping', 'erection', 'empty'], { mixed });
  assert.equal(r.mixed.length, 4);
  assert.equal(r.mixed[0], null);
  assert.equal(r.mixed[1], mixed[1]);                                               // the very object given
  assert.equal(r.mixed[2], mixed[2]);
  assert.equal(r.mixed[3], null);
  r = resolveStoreys(s, ['stripping', 'formwork_cast', 'formwork_open', 'empty'], { mixed });
  assert.equal(r.mixed[0], mixed[0]);
  assert.deepEqual(r.mixed.slice(1), [null, null, null]);
  // a storey that the support rule empties keeps no settings
  r = resolveStoreys(s, ['erection', 'stripping', 'erection', 'stripping'], { mixed });
  assert.deepEqual(r.state, ['erection', 'empty', 'empty', 'empty']);
  assert.equal(r.mixed[0], mixed[0]);
  assert.deepEqual(r.mixed.slice(1), [null, null, null]);
  // no settings for a storey give null; always one entry per storey
  const none = [null, null, null, null];
  assert.deepEqual(resolveStoreys(s, USER_MIX).mixed, none);
  assert.deepEqual(resolveStoreys(s, USER_MIX, { mixed: [] }).mixed, none);
  assert.deepEqual(resolveStoreys(s, USER_MIX, { mixed: [null, null] }).mixed, none);
  assert.deepEqual(resolveStoreys(s, USER_MIX, null).mixed, none);
  r = resolveStoreys(storeysN(2), ['concrete', 'stripping'], { mixed });
  assert.equal(r.mixed.length, 2);
  assert.equal(r.mixed[1], mixed[1]);
});

test('combination counts', () => {
  const want = { rules: [8, 32, 104, 320, 968], realistic: [8, 23, 46, 77, 116] };
  for (const list of ['rules', 'realistic']) {
    assert.deepEqual([1, 2, 3, 4, 5].map((n) => enumerateCombinations(n, list).length), want[list], list);
    for (let n = 1; n <= 5; n++) {
      const all = enumerateCombinations(n, list);
      assert.equal(new Set(all.map((seq) => seq.join(' '))).size, all.length, `${list}, n = ${n}: a duplicate`);
      for (const seq of all) {
        assert.equal(seq.length, n);
        assert.ok(seq.every((st) => STOREY_STATES.includes(st)), `${list}: ${seq}`);
        assert.ok(seq.some((st) => st !== 'empty'), `${list}: all empty`);
        assert.ok(isValidCombination(seq, list), `${list}: ${seq}`);
      }
    }
    assert.ok(enumerateCombinations(4, list).some((seq) => seq.join(' ') === USER_MIX.join(' ')), list);
    assert.deepEqual(enumerateCombinations(0, list), []);
  }
  // every realistic combination is rule-valid; the counts grow as 4 (3^n - 1) and 4n^2 + 3n + 1 (n >= 1; no
  // storeys give no combination in either list)
  for (let n = 0; n <= 6; n++) {
    const rules = enumerateCombinations(n, 'rules');
    const keys = new Set(rules.map((seq) => seq.join(' ')));
    const realistic = enumerateCombinations(n, 'realistic');
    assert.ok(realistic.every((seq) => keys.has(seq.join(' '))), `n = ${n}`);
    assert.equal(rules.length, 4 * (3 ** n - 1), `rules, n = ${n}`);
    assert.equal(realistic.length, n === 0 ? 0 : 4 * n * n + 3 * n + 1, `realistic, n = ${n}`);
  }
  assert.deepEqual([4, 6].map((n) => enumerateCombinations(n, 'rules').length), [320, 2912]);
  assert.deepEqual([1, 2, 3, 4, 5, 6].map((n) => enumerateCombinations(n, 'realistic').length), [8, 23, 46, 77, 116, 163]);
});

test('isValidCombination: rule 1 in both lists, rules 3 and 4 in the realistic one', () => {
  const both = (seq) => [isValidCombination(seq, 'rules'), isValidCombination(seq, 'realistic')];
  assert.deepEqual(both(USER_MIX), [true, true]);
  assert.deepEqual(both(['concrete']), [true, true]);                               // a cast top ends the range
  // rule 1: nothing stands on a storey whose slab above is not cast
  assert.deepEqual(both(['concrete_open', 'concrete']), [false, false]);
  assert.deepEqual(both(['erection', 'starter_bars']), [false, false]);
  assert.deepEqual(both(['starter_bars', 'empty']), [true, true]);
  // rule 3: no stripped columns above standing formwork under a cast slab
  assert.deepEqual(both(['formwork_cast', 'concrete']), [true, false]);
  assert.deepEqual(both(['stripping', 'stripping']), [true, false]);
  assert.deepEqual(both(['stripping', 'concrete_open']), [true, false]);
  assert.deepEqual(both(['stripping', 'formwork_cast', 'concrete']), [true, false]);
  assert.deepEqual(both(['concrete', 'stripping', 'formwork_open']), [true, true]);
  // rule 4: a cast slab carries the next storey, except above the top of the range
  assert.deepEqual(both(['concrete', 'empty']), [true, false]);
  assert.deepEqual(both(['concrete', 'formwork_cast', 'empty']), [true, false]);
  assert.deepEqual(both(['formwork_open', 'empty', 'empty']), [true, true]);
  // not combinations: all empty, nothing, unknown or old keys, not a list
  const bad = [['empty'], ['empty', 'empty'], [], ['concrete', 'bogus'], ['formwork'], ['none'], null, 'concrete'];
  for (const seq of bad) assert.deepEqual(both(seq), [false, false], String(seq));
  // an unknown list name or storey count is a mistake in the caller
  assert.throws(() => isValidCombination(USER_MIX, 'all'), RangeError);
  assert.throws(() => isValidCombination(USER_MIX), RangeError);
  assert.throws(() => enumerateCombinations(4, 'realistc'), RangeError);
  for (const n of [-1, 2.5, '4', NaN]) assert.throws(() => enumerateCombinations(n, 'rules'), RangeError, String(n));
});

test('the lists hold exactly the sequences that meet §6, in lexicographic STOREY_STATES order', () => {
  for (let n = 1; n <= 4; n++) {
    const every = [];                                       // all 9^n sequences, storey 0 the most significant
    assert.equal(STOREY_STATES.length, 9);
    for (let i = 0; i < 9 ** n; i++) {
      const seq = new Array(n);
      for (let k = n - 1, x = i; k >= 0; k--, x = Math.floor(x / 9)) seq[k] = STOREY_STATES[x % 9];
      every.push(seq);
    }
    for (const list of ['rules', 'realistic']) {
      for (const seq of every) assert.equal(isValidCombination(seq, list), rulesOracle(seq, list), `${list}: ${seq}`);
      const want = every.filter((seq) => rulesOracle(seq, list));
      assert.deepEqual(enumerateCombinations(n, list), want, `${list}, n = ${n}`);
    }
  }
});

// ------------------------------------------------------------------------------------------------ the whole storey in formwork

test('a formwork_deck storey: its columns are formwork, nothing stands above it, not mixed', () => {
  const s = storeysN(4);
  const mixed = [0, 1, 2, 3].map((k) => ({ share: 0.5, frontDir: 0, frontSeed: k + 1, halfShare: 0.15 }));
  const r = resolveStoreys(s, ['concrete', 'formwork_deck', 'concrete', 'starter_bars'], { mixed });
  assert.deepEqual(r.state, ['concrete', 'formwork_deck', 'empty', 'empty']);
  assert.deepEqual(r.slabAbove, [true, false, false, false]);                       // not cast
  assert.deepEqual(r.floor, [true, true, false, false]);
  assert.deepEqual(r.mixed, [null, null, null, null]);                              // not a mixed storey
  assert.deepEqual(r.warnings, ['"Kat 3" ve "Kat 4" boş bırakıldı: altlarındaki "Kat 2" için seçilen durum '
    + '"tüm kat kalıpta" ve üst döşemesi dökülmemiş bir katın üstünde kat duramaz.']);
  checkWarnings(r.warnings);
  // every column and wall is in formwork (an element Map entry is not read: the storey is not mixed)
  const eff = { ...r, sceneSeed: 3, element: new Map([[7, { state: 'concrete', openFaces: [] }]]) };
  for (const el of [{ ...COLUMN, storey: 1 }, { ...WALL, storey: 1 }]) {
    assert.equal(stateOfElement(el, eff), 'formwork');
    assert.deepEqual(openFacesOf(el, eff), []);
    assert.equal(elementExists(el, eff), true);
  }
  // the slabs, beams and stairs of the storey above do not exist, nor do this storey's stairs
  for (const role of ['slab', 'beam']) assert.equal(elementExists({ id: 1, role, storey: 2 }, eff), false, role);
  assert.equal(elementExists({ id: 1, role: 'stair', storey: 1 }, eff), false);
  assert.equal(elementExists({ id: 1, role: 'stair', storey: 2 }, eff), false);
  assert.equal(elementExists({ id: 1, role: 'slab', storey: 1 }, eff), true);       // its own floor
  // the lists: valid above cast slabs and as the top of the range; nothing but 'empty' above it
  const both = (seq) => [isValidCombination(seq, 'rules'), isValidCombination(seq, 'realistic')];
  assert.deepEqual(both(['formwork_deck']), [true, true]);
  assert.deepEqual(both(['concrete', 'formwork_deck', 'empty']), [true, true]);
  assert.deepEqual(both(['stripping', 'formwork_cast', 'formwork_deck']), [true, true]);
  assert.deepEqual(both(['formwork_deck', 'starter_bars']), [false, false]);
  assert.deepEqual(both(['formwork_deck', 'formwork_deck']), [false, false]);
  assert.deepEqual(both(['formwork_open', 'formwork_deck']), [false, false]);
});

test('ceilingAbove: a cast slab or the slab formwork of a formwork_deck storey', () => {
  const want = { concrete: true, stripping: true, formwork_cast: true, concrete_open: false, formwork_open: false,
    formwork_deck: true, erection: false, starter_bars: false, empty: false };
  assert.deepEqual(Object.keys(want), [...STOREY_STATES]);
  for (const [st, w] of Object.entries(want)) {
    const eff = resolveStoreys(storeysN(2), [st, 'empty']);
    assert.equal(ceilingAbove(eff, 0), w, st);
    assert.equal(ceilingAbove(eff, 0), eff.slabAbove[0] || st === 'formwork_deck', st);
    assert.equal(ceilingAbove(eff, 1), false, `above ${st}`);
    assert.equal(typeof ceilingAbove(eff, 0), 'boolean');
  }
  // it never stands for the floor: slabAbove and floor stay as they are
  const eff = resolveStoreys(storeysN(2), ['formwork_deck', 'empty']);
  assert.deepEqual([eff.slabAbove, eff.floor], [[false, false], [true, false]]);
  // a legacy effective object has no such storey: its slabAbove alone
  const legacy = resolveStates(storeysN(3), ['concrete', 'formwork', 'none'], false);
  assert.deepEqual([0, 1, 2].map((k) => ceilingAbove(legacy, k)), [true, false, false]);
  assert.equal(ceilingAbove({ state: ['formwork_deck'] }, 0), true);                // no slabAbove list: no throw
  assert.equal(ceilingAbove({ state: [], slabAbove: [] }, 3), false);
});

/** A two-storey scene for ceilingFormwork: the ceiling of storey 0 is two slabs (one with a hole) and three beams. */
function deckScene() {
  const ring = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const storeys = storeysN(2);                                                      // soffit 3.35, next floor 3.6
  const c = Math.cos(0.4), s = Math.sin(0.4);
  const elements = [
    { id: 0, role: 'slab', storey: 0, z0: -0.25, z1: 0, footprint: ring(0, 0, 12, 8), holes: [] },
    { id: 1, role: 'slab', storey: 1, z0: 3.35, z1: 3.6, footprint: ring(0, 0, 8, 8), holes: [ring(1, 1, 2, 2.5)] },
    { id: 2, role: 'slab', storey: 1, z0: 3.20, z1: 3.6, footprint: ring(8, 0, 12, 8), holes: null },
    { id: 3, role: 'beam', storey: 1, z0: 2.95, z1: 3.6, obb: { cx: 4, cy: 4, ux: 1, uy: 0, a: 3.0, b: 0.15 } },
    { id: 4, role: 'beam', storey: 1, z0: 2.9, z1: 3.5, obb: { cx: 14, cy: 4, ux: c, uy: s, a: 1.0, b: 0.125 } },   // no slab over it
    { id: 5, role: 'beam', storey: 1, z0: 2.8, z1: 3.6, obb: { cx: 1.5, cy: 1.5, ux: 0, uy: 1, a: 0.1, b: 0.4 } }, // centre in the hole; a < b
    { id: 6, role: 'column', storey: 0, z0: 0, z1: 3.35, obb: { cx: 4, cy: 2, ux: 1, uy: 0, a: 0.3, b: 0.2 } },
    { id: 7, role: 'slab', storey: 2, z0: 6.95, z1: 7.2, footprint: ring(0, 0, 12, 8), holes: [] },
    { id: 8, role: 'beam', storey: 2, z0: 6.5, z1: 7.2, obb: { cx: 4, cy: 4, ux: 1, uy: 0, a: 3.0, b: 0.15 } },
    { id: 9, role: 'slab', storey: 1, z0: 3.35, z1: 3.6, footprint: null, holes: null },   // no footprint: no plate
    { id: 10, role: 'beam', storey: 1, z0: 3.0, z1: 3.6, obb: null },                      // no obb: no boxes
    { id: 11, role: 'stair', storey: 1, z0: 3.6, z1: 7.2, obb: { cx: 9, cy: 6, ux: 1, uy: 0, a: 1, b: 0.6 } },
  ];
  return { storeys, elements };
}

test('ceilingFormwork: plywood plates under the slabs and three boxes round each beam of the storey above', () => {
  const { storeys, elements } = deckScene();
  const eff = { ...resolveStoreys(storeys, ['formwork_deck', 'empty']), element: new Map(), sceneSeed: 1 };
  const before = JSON.stringify(elements);
  const out = ceilingFormwork(elements, storeys, 0, eff);
  assert.equal(JSON.stringify(elements), before);                                   // pure
  assert.deepEqual(Object.keys(out), ['plates', 'boxes']);
  // none of the storey-1 elements exists in this state: the formwork is drawn where they will be
  for (const id of [1, 2, 3, 4, 5]) assert.equal(elementExists(elements[id], eff), false);
  // one plate per slab of storey 1 with a footprint: its ring and holes, 21 mm of plywood whose top face lies 5 mm
  // above the slab's z0, so a prop's head plate (z0 - 0.024 to z0) ends inside it and shows under it
  assert.deepEqual(out.plates.map((p) => p.id), [1, 2]);
  for (const p of out.plates) {
    const slab = elements[p.id];
    assert.deepEqual(Object.keys(p), ['id', 'role', 'ring', 'holes', 'z0', 'z1']);
    assert.equal(p.role, 'slab');
    assert.deepEqual(p.ring, slab.footprint);
    assert.deepEqual(p.holes, slab.holes || []);
    assert.ok(near(p.z1, slab.z0 + 0.005) && near(p.z0, slab.z0 - 0.016), `plate ${p.id}`);
    assert.ok(near(p.z1 - p.z0, 0.021));
    assert.ok(p.z1 > slab.z0 && p.z0 > slab.z0 - 0.024, `plate ${p.id}: a prop head ends inside it, not on top`);
  }
  assert.equal(out.plates[0].holes.length, 1);
  // three boxes per beam with an obb: the bottom, then the two sides
  assert.deepEqual(out.boxes.map((b) => [b.id, b.part]), [3, 4, 5].flatMap((id) => [[id, 'deck_beam_bottom'],
    [id, 'deck_beam_side'], [id, 'deck_beam_side']]));
  // the side tops: the underside of the plate of the slab over the centre (the plate lies on the side forms, so no
  // two plywood faces share a plane seen from above); no slab there: 3 mm under the beam's own z1 (5: a hole)
  const tops = { 3: 3.35 - 0.016, 4: 3.5 - 0.003, 5: 3.6 - 0.003 };
  for (const id of [3, 4, 5]) {
    const beam = elements[id];
    // the module's element frame: u along the long side (beam 5 is given with a < b, so its frame is turned by 90 deg)
    const f = id === 5 ? { cx: 1.5, cy: 1.5, ux: -1, uy: 0, a: 0.4, b: 0.1 } : frame(beam);
    const [bottom, s1, s2] = out.boxes.filter((b) => b.id === id);
    for (const b of [bottom, s1, s2]) {
      assert.deepEqual(Object.keys(b), ['id', 'role', 'part', 'cx', 'cy', 'cz', 'sx', 'sy', 'sz', 'yaw']);
      assert.equal(b.role, 'beam');
      assert.ok(near(Math.cos(b.yaw), f.ux) && near(Math.sin(b.yaw), f.uy), `yaw of ${id}`);
      assert.ok(b.sx > 0 && b.sy > 0 && b.sz > 0);
    }
    // the bottom: the obb grown by 24 mm on every side, from z0 - 0.016 to z0 + 0.005 (a prop's head ends inside it)
    const lb = boxLocal(f, bottom);
    assert.ok(near(lb.u0, -f.a - 0.024) && near(lb.u1, f.a + 0.024) && near(lb.v0, -f.b - 0.024) && near(lb.v1, f.b + 0.024), `bottom of ${id}`);
    assert.ok(near(bottom.cz - bottom.sz / 2, beam.z0 - 0.016) && near(bottom.cz + bottom.sz / 2, beam.z0 + 0.005));
    assert.ok(near(bottom.sx, 2 * f.a + 0.048) && near(bottom.sy, 2 * f.b + 0.048) && near(bottom.sz, 0.021));
    // the sides: on the long faces (v = +b, then -b), 21 mm thick, 3 mm off the beam, as long as the bottom
    const [lp, lm] = [boxLocal(f, s1), boxLocal(f, s2)];
    assert.ok(near(lp.v0, f.b + 0.003) && near(lp.v1, f.b + 0.024), `+v side of ${id}`);
    assert.ok(near(lm.v1, -f.b - 0.003) && near(lm.v0, -f.b - 0.024), `-v side of ${id}`);
    for (const [b, l] of [[s1, lp], [s2, lm]]) {
      assert.ok(near(l.u0, lb.u0) && near(l.u1, lb.u1) && near(b.sx, bottom.sx) && near(b.sy, 0.021));
      assert.ok(near(b.cz - b.sz / 2, beam.z0 - 0.016), `side bottom of ${id}`);
      assert.ok(near(b.cz + b.sz / 2, tops[id]), `side top of ${id}`);
    }
  }
  // the lowest of the slabs that cover the centre counts
  const two = elements.concat([{ id: 12, role: 'slab', storey: 1, z0: 3.30, z1: 3.6, footprint: [[3, 3], [5, 3], [5, 5], [3, 5]], holes: [] }]);
  const sides = ceilingFormwork(two, storeys, 0, eff).boxes.filter((b) => b.id === 3 && b.part === 'deck_beam_side');
  assert.ok(sides.length === 2 && sides.every((b) => near(b.cz + b.sz / 2, 3.30 - 0.016)));
  // no side form's top lies in the top face of a plate (two ids tying in depth from above): it ends at the underside
  for (const b of out.boxes.filter((x) => x.id === 3 && x.part === 'deck_beam_side')) {
    assert.ok(near(b.cz + b.sz / 2, out.plates[0].z0) && b.cz + b.sz / 2 < out.plates[0].z1 - 0.02);
  }
  // the storey index picks the ceiling: storey 1 in this state gets the storey-2 elements
  const up = { ...resolveStoreys(storeys, ['concrete', 'formwork_deck']), element: new Map(), sceneSeed: 1 };
  const top = ceilingFormwork(elements, storeys, 1, up);
  assert.deepEqual([top.plates.map((p) => p.id), [...new Set(top.boxes.map((b) => b.id))]], [[7], [8]]);
  assert.deepEqual(ceilingFormwork(elements, storeys, 0, up), { plates: [], boxes: [] });
});

test('ceilingFormwork is empty on every other state and on a legacy object', () => {
  const { storeys, elements } = deckScene();
  for (const st of STOREY_STATES) {
    const eff = { ...resolveStoreys(storeys, [st, 'empty']), element: new Map(), sceneSeed: 1 };
    const out = ceilingFormwork(elements, storeys, 0, eff);
    if (st === 'formwork_deck') assert.deepEqual([out.plates.length, out.boxes.length], [2, 9]);
    else assert.deepEqual(out, { plates: [], boxes: [] }, st);
    assert.deepEqual(ceilingFormwork(elements, storeys, 1, eff), { plates: [], boxes: [] }, `above ${st}`);
  }
  const legacy = resolveStates(storeys, ['formwork', 'none'], true);
  assert.deepEqual(ceilingFormwork(elements, storeys, 0, legacy), { plates: [], boxes: [] });
  const eff = resolveStoreys(storeys, ['formwork_deck', 'empty']);
  assert.deepEqual(ceilingFormwork(null, storeys, 0, eff), { plates: [], boxes: [] });
  assert.deepEqual(ceilingFormwork(elements, storeys, 0, null), { plates: [], boxes: [] });
});

test('a formwork_deck storey: column formwork runs to z1 and its collision prism agrees', () => {
  const eff = { ...resolveStoreys(storeysN(2), ['formwork_deck', 'empty']), element: new Map(), sceneSeed: 5 };
  const open = { ...resolveStoreys(storeysN(2), ['formwork_open', 'empty']), element: new Map(), sceneSeed: 5 };
  for (const el of [COLUMN, WALL]) {
    const st = stateOfElement(el, eff);
    const p = verticalParts(el, ST, st, ceilingAbove(eff, 0), 5);
    assert.equal(p.top, el.z1);                                                     // up to the slab formwork
    assert.equal(formworkTop(el, ST, ceilingAbove(eff, 0), 5), el.z1);
    assert.equal(obstacleOf(el, ST, st, ceilingAbove(eff, 0), 5).z1, el.z1);
    // a formwork_open storey keeps its drawn top (below z1 here)
    const q = verticalParts(el, ST, stateOfElement(el, open), ceilingAbove(open, 0), 5);
    assert.ok(q.top < el.z1 && q.top === obstacleOf(el, ST, 'formwork', ceilingAbove(open, 0), 5).z1);
  }
});

// ------------------------------------------------------------------------------------------------ parts

function formworkChecks(el, storey, p, top) {
  const f = frame(el);
  const base = storey.floor_top;
  assert.ok(near(p.top, top));
  assert.equal(p.bars.length, 0);
  for (const b of p.boxes) {
    assert.ok(['panel', 'soldier', 'clamp'].includes(b.part));
    assert.ok(near(b.yaw, f.yaw));
    assert.ok(b.sx > 0 && b.sy > 0 && b.sz > 0);
  }
  const panels = p.boxes.filter((b) => b.part === 'panel').map((b) => boxLocal(f, b));
  assert.equal(panels.length, 4);
  const pv = panels.find((q) => q.v0 >= f.b - EPS);
  const mv = panels.find((q) => q.v1 <= -f.b + EPS);
  const pu = panels.find((q) => q.u0 >= f.a - EPS);
  const mu = panels.find((q) => q.u1 <= -f.a + EPS);
  assert.ok(pv && mv && pu && mu);
  const th = pv.v1 - pv.v0;
  assert.ok(within(th, 0.018, 0.030));
  assert.ok(near(mv.v1 - mv.v0, th) && near(pu.u1 - pu.u0, th) && near(mu.u1 - mu.u0, th));
  assert.ok(near(th, p.info.panelT));
  for (const g of [pv.v0 - f.b, -f.b - mv.v1, pu.u0 - f.a, -f.a - mu.u1]) assert.ok(within(g, 0, 0.010));
  for (const q of panels) assert.ok(near(q.z0, base) && near(q.z1, top));
  if (p.info.wrapPanels) {                    // the +-v panels run past the corners
    assert.ok(near(pv.u0, mu.u0) && near(pv.u1, pu.u1) && near(pu.v0, mv.v1) && near(pu.v1, pv.v0));
  } else {
    assert.ok(near(pu.v0, mv.v0) && near(pu.v1, pv.v1) && near(pv.u0, mu.u1) && near(pv.u1, pu.u0));
  }
  // soldiers bear on the outer panel faces of all four sides
  const sold = p.boxes.filter((b) => b.part === 'soldier').map((b) => boxLocal(f, b));
  const faces = { pv: [], mv: [], pu: [], mu: [] };
  let ws = null;
  let ds = null;
  for (const s of sold) {
    let width;
    let depth;
    if (near(s.v0, pv.v1)) { faces.pv.push(s); width = s.u1 - s.u0; depth = s.v1 - s.v0; }
    else if (near(s.v1, mv.v0)) { faces.mv.push(s); width = s.u1 - s.u0; depth = s.v1 - s.v0; }
    else if (near(s.u0, pu.u1)) { faces.pu.push(s); width = s.v1 - s.v0; depth = s.u1 - s.u0; }
    else if (near(s.u1, mu.u0)) { faces.mu.push(s); width = s.v1 - s.v0; depth = s.u1 - s.u0; }
    else assert.fail('a soldier off the panel faces');
    assert.ok(within(width, 0.05, 0.10) && within(depth, 0.05, 0.10));
    ws = ws ?? width;
    ds = ds ?? depth;
    assert.ok(near(width, ws) && near(depth, ds));
    assert.ok(within(s.z0 - base, 0, 0.12) && within(top - s.z1, 0, 0.10));
  }
  for (const k of Object.keys(faces)) assert.ok(faces[k].length >= 1, `no soldier on face ${k}`);
  assert.equal(sold.length, p.info.soldiers);
  // clamp rings: 4 members each, 40-80 mm high, 15-40 mm thick, every 0.4-0.7 m from 0.15-0.35 m up
  const cl = p.boxes.filter((b) => b.part === 'clamp').map((b) => boxLocal(f, b));
  assert.equal(cl.length % 4, 0);
  const rings = cl.length / 4;
  assert.equal(rings, p.info.rings);
  const zs = [...new Set(cl.map((c) => Math.round(c.z0 * 1e9)))].sort((x, y) => x - y).map((z) => z / 1e9);
  assert.equal(zs.length, rings);
  const hc = p.info.clampH;
  assert.ok(within(hc, 0.04, 0.08) && within(p.info.clampT, 0.015, 0.04) && within(p.info.clampEvery, 0.4, 0.7));
  for (const c of cl) {
    assert.ok(near(c.z1 - c.z0, hc));
    assert.ok(near(Math.min(c.u1 - c.u0, c.v1 - c.v0), p.info.clampT));
    assert.ok(c.z1 <= top - 0.10 + EPS);
  }
  if (rings > 0) {
    assert.ok(within(zs[0] - base, 0.15, 0.35));
    for (let i = 1; i < rings; i++) assert.ok(near(zs[i] - zs[i - 1], p.info.clampEvery, 1e-8));
    assert.ok(zs[rings - 1] + p.info.clampEvery + hc > top - 0.10 - EPS);     // no further ring fits
    const ring0 = cl.filter((c) => near(c.z0, zs[0]));
    assert.equal(ring0.length, 4);
    const outU = Math.max(...ring0.map((c) => c.u1));
    const outV = Math.max(...ring0.map((c) => c.v1));
    assert.ok(outU >= pu.u1 + ds - EPS && outV >= pv.v1 + ds - EPS);        // the ring wraps the soldiers
    // where the members sit (sim_render _stage_formwork): their inner faces on the outer soldier faces, tc thick;
    // the long pair (along u when the ring wraps, else along v) runs past the ring's corners by the overhang
    const tc = p.info.clampT;
    const ov = p.info.clampOverhang;
    assert.ok(within(ov, 0.03, 0.12), `clamp overhang ${ov}`);
    const sup = pu.u1 + ds;
    const sum = -mu.u0 + ds;
    const svp = pv.v1 + ds;
    const svm = -mv.v0 + ds;
    const want = p.info.wrapClamps
      ? [[-(sum + tc + ov), sup + tc + ov, svp, svp + tc], [-(sum + tc + ov), sup + tc + ov, -svm - tc, -svm],
        [sup, sup + tc, -svm, svp], [-sum - tc, -sum, -svm, svp]]
      : [[sup, sup + tc, -(svm + tc + ov), svp + tc + ov], [-sum - tc, -sum, -(svm + tc + ov), svp + tc + ov],
        [-sum, sup, svp, svp + tc], [-sum, sup, -svm - tc, -svm]];
    for (const z of zs) sameRects(cl.filter((c) => near(c.z0, z)), want, 'clamp ring');
  }
  return { faces, ws };
}

test('formwork with a slab above: panels, soldiers and clamps follow sim_render parameters', () => {
  const wraps = new Set();
  const clampWraps = new Set();
  for (let seed = 0; seed < 300; seed++) {
    const p = verticalParts(COLUMN, ST, 'formwork', true, seed);
    formworkChecks(COLUMN, ST, p, COLUMN.z1);
    wraps.add(p.info.wrapPanels);
    clampWraps.add(p.info.wrapClamps);
  }
  assert.equal(wraps.size, 2);
  assert.equal(clampWraps.size, 2);
});

test('formwork without a slab above: top = min(z1, floor_top + U(2.6, 3.3)), the same top as formworkTop', () => {
  const tall = { ...COLUMN, z1: 12.0 };
  const tops = [];
  for (let seed = 0; seed < 300; seed++) {
    const p = verticalParts(tall, ST2, 'formwork', false, seed);
    assert.ok(within(p.top - ST2.floor_top, 2.6, 3.3));
    assert.equal(formworkTop(tall, ST2, false, seed), p.top);
    formworkChecks(tall, ST2, p, p.top);
    tops.push(p.top - ST2.floor_top);
  }
  assert.ok(Math.min(...tops) < 2.7 && Math.max(...tops) > 3.2);
  const short = { ...COLUMN, z1: 2.0 };
  for (let seed = 0; seed < 50; seed++) assert.equal(verticalParts(short, ST, 'formwork', false, seed).top, 2.0);
  assert.equal(formworkTop(tall, ST2, false), verticalParts(tall, ST2, 'formwork', false).top);   // no seed: as drawn
  assert.equal(formworkTop(tall, ST2, true, 5), 12.0);
});

test('without a scene seed the formwork top is the one drawn without a seed (a missing seed counts as 0)', () => {
  const tops = new Set();
  for (let id = 0; id < 60; id++) {
    const col = { ...COLUMN, id };
    const drawn = verticalParts(col, ST, 'formwork', false).top;
    assert.equal(verticalParts(col, ST, 'formwork', false, 0).top, drawn);
    assert.equal(formworkTop(col, ST, false), drawn);
    assert.equal(formworkTop(col, ST, false, null), drawn);
    assert.equal(formworkTop(col, ST, false, 0), drawn);
    assert.equal(obstacleOf(col, ST, 'formwork', false).z1, drawn);
    assert.equal(obstacleOf(col, ST, 'formwork', false, null).z1, drawn);
    tops.add(drawn);
  }
  assert.ok(tops.size > 50 && Math.min(...tops) < 2.8);       // the draws differ, and lie well below 3.3
});

test('formwork on a long wall: soldiers every 0.3-0.6 m (Python rounding of the count)', () => {
  for (let seed = 0; seed < 100; seed++) {
    const p = verticalParts(WALL, ST, 'formwork', true, seed);
    const { faces, ws } = formworkChecks(WALL, ST, p, WALL.z1);
    const sp = p.info.soldierEvery;
    assert.ok(within(sp, 0.3, 0.6));
    for (const face of [faces.pv, faces.mv]) {
      const cs = face.map((s) => 0.5 * (s.u0 + s.u1)).sort((x, y) => x - y);
      const k = cs.length - 1;
      assert.ok(k >= 4);
      for (let i = 1; i < cs.length; i++) {
        const d = cs[i] - cs[i - 1];
        assert.ok(near(d, cs[1] - cs[0], 1e-9));
        assert.ok(within(d, sp * (1 - 0.5 / k), sp * (1 + 0.5 / k)));
        assert.ok(d > ws);
      }
    }
  }
});

function barLocal(f, bars) {
  return bars.map((b) => {
    const [lu, lv] = toLocal(f, b.x, b.y);
    return { lu, lv, z0: b.z0, z1: b.z1, size: b.size };
  });
}

/** Tie rings (sim_render _stage_starter): 8 mm members whose inner faces lie on the outermost bar faces. */
function tieChecks(f, p, base) {
  const bars = barLocal(f, p.bars);
  const size = bars[0].size;
  const A = Math.max(...bars.map((q) => Math.abs(q.lu))) + size / 2;
  const B = Math.max(...bars.map((q) => Math.abs(q.lv))) + size / 2;
  const t = 0.008;
  const ring = [[-(A + t), A + t, B, B + t], [-(A + t), A + t, -B - t, -B], [A, A + t, -B, B], [-A - t, -A, -B, B]];
  const ties = p.boxes.filter((bx) => bx.part === 'tie').map((bx) => boxLocal(f, bx));
  assert.equal(ties.length, 4 * p.info.ties);
  assert.equal(p.info.tieZ.length, p.info.ties);
  for (const z of p.info.tieZ) {
    sameRects(ties.filter((q) => near(0.5 * (q.z0 + q.z1), base + z, 1e-9)), ring, 'tie ring');
  }
}

test('starter bars on a column: 4-16 bars of 14-25 mm at 30-50 mm cover, 0-3 ties, kicker with p 0.3', () => {
  const f = frame(COLUMN);
  const counts = new Set();
  const ties = new Set();
  let kicks = 0;
  const N = 2000;
  for (let seed = 0; seed < N; seed++) {
    const p = verticalParts(COLUMN, ST2, 'starter_bars', false, seed);
    const base = ST2.floor_top;
    const bars = barLocal(f, p.bars);
    const n = bars.length;
    assert.ok(n >= 4 && n <= 16);
    assert.equal(n, p.info.bars);
    counts.add(n);
    const size = bars[0].size;
    assert.ok(within(size, 0.014, 0.025));
    const a = Math.max(...bars.map((q) => Math.abs(q.lu)));
    const b = Math.max(...bars.map((q) => Math.abs(q.lv)));
    assert.ok(within(f.a - a - size / 2, 0.03, 0.05) && within(f.b - b - size / 2, 0.03, 0.05));
    assert.ok(near(f.a - a, f.b - b));                              // one cover per element
    const H0 = p.info.barH;
    assert.ok(within(H0, 0.5, 1.3));
    let hMin = Infinity;
    for (const q of bars) {
      assert.equal(q.size, size);
      assert.ok(near(Math.abs(q.lu), a) || near(Math.abs(q.lv), b));       // on the cage outline
      assert.equal(q.z0, base);
      const H = q.z1 - base;
      assert.ok(within(H, 0.3, 1.4));
      assert.ok(Math.abs(H - H0) <= 0.1 + EPS || near(H, 0.3));
      hMin = Math.min(hMin, H);
    }
    assert.ok(near(p.top, Math.max(...bars.map((q) => q.z1))));
    for (const bx of p.boxes) assert.ok(['tie', 'kicker'].includes(bx.part));
    const tb = p.boxes.filter((bx) => bx.part === 'tie');
    assert.equal(tb.length % 4, 0);
    const nt = tb.length / 4;
    assert.ok(nt >= 0 && nt <= 3);
    assert.equal(nt, p.info.ties);
    ties.add(nt);
    for (const t of tb) {
      assert.ok(near(t.sz, 0.008));
      assert.ok(within(t.cz - base, 0.10, Math.max(hMin - 0.05, 0.11)));
    }
    tieChecks(f, p, base);
    const kb = p.boxes.filter((bx) => bx.part === 'kicker');
    assert.ok(kb.length <= 1);
    if (kb.length) {
      kicks++;
      const k = kb[0];
      assert.ok(within(k.sz, 0.05, 0.15) && near(k.cz - k.sz / 2, base));
      assert.ok(near(k.sx, 2 * f.a) && near(k.sy, 2 * f.b));
      assert.ok(near(k.cx, f.cx) && near(k.cy, f.cy));
    }
  }
  assert.ok(counts.has(4) && counts.has(16));
  assert.deepEqual([...ties].sort(), [0, 1, 2, 3]);
  assert.ok(kicks / N > 0.25 && kicks / N < 0.35, `kicker share ${kicks / N}`);
});

test('starter bars on a wall: every 0.15-0.20 m along the long faces, at least 2 per short face', () => {
  // the contract names the layout by role: a short, thick IfcWall is laid out as a wall too
  const shortWall = { id: 12, role: 'wall', storey: 0, z0: 0, z1: 3.35,
    obb: { cx: 2, cy: 1, ux: 0, uy: 1, a: 0.45, b: 0.15 } };
  assert.equal(isWallLike(WALL), true);
  assert.equal(isWallLike(shortWall), true);
  assert.equal(isWallLike(COLUMN), false);
  for (const el of [WALL, shortWall]) {
    const f = frame(el);
    for (let seed = 0; seed < 300; seed++) {
      const p = verticalParts(el, ST, 'starter_bars', false, seed);
      assert.equal(p.info.wall, true);
      assert.ok(within(p.info.spacing, 0.15, 0.20));
      const bars = barLocal(f, p.bars);
      const size = bars[0].size;
      const a = Math.max(...bars.map((q) => Math.abs(q.lu)));
      const b = Math.max(...bars.map((q) => Math.abs(q.lv)));
      assert.ok(within(f.a - a - size / 2, 0.03, 0.05) && within(f.b - b - size / 2, 0.03, 0.05));
      // ceil(L / s) intervals along a face of length L at the drawn spacing s: gaps in (L s / (L + s), s]
      const s = p.info.spacing;
      for (const sideV of [-b, b]) {
        const us = bars.filter((q) => near(q.lv, sideV)).map((q) => q.lu).sort((x, y) => x - y);
        assert.ok(near(us[0], -a) && near(us[us.length - 1], a));
        for (let i = 1; i < us.length; i++) assert.ok(within(us[i] - us[i - 1], (2 * a * s) / (2 * a + s), s));
      }
      for (const sideU of [-a, a]) {
        const vs = bars.filter((q) => near(q.lu, sideU)).map((q) => q.lv).sort((x, y) => x - y);
        assert.ok(vs.length >= 2);
        for (let i = 1; i < vs.length; i++) assert.ok(vs[i] - vs[i - 1] <= s + EPS);
      }
      if (el === WALL) assert.ok(bars.length > 16);
      tieChecks(f, p, ST.floor_top);                       // the ties wrap the whole cage, also on a wall
    }
  }
});

test('starter bars on an IfcColumn: 4-16 bars whatever its proportions (the contract names the layout by role)', () => {
  for (const [a, b] of [[0.6, 0.15], [1.0, 0.15], [1.0, 0.2], [1.5, 0.125]]) {      // long / short from 4 to 12
    const blade = { id: 11, role: 'column', storey: 0, z0: 0, z1: 3.35, obb: { cx: 0, cy: 0, ux: 1, uy: 0, a, b } };
    assert.equal(isWallLike(blade), false);
    const counts = new Set();
    for (let seed = 0; seed < 400; seed++) {
      const p = verticalParts(blade, ST, 'starter_bars', false, seed);
      assert.equal(p.info.wall, false);
      assert.equal(p.info.spacing, null);
      assert.ok(p.bars.length >= 4 && p.bars.length <= 16, `${2 * a} x ${2 * b} m: ${p.bars.length} bars`);
      counts.add(p.bars.length);
    }
    assert.ok(counts.has(4) && counts.has(16));
  }
});

test('concrete: no parts under a slab, 8-16 continuity bars of 0.6-1.2 m above z1 without one', () => {
  assert.deepEqual(verticalParts(COLUMN, ST, 'concrete', true, 3),
    { boxes: [], bars: [], top: 3.35, info: { state: 'concrete', top: 3.35, bars: 0 } });
  const f = frame(COLUMN);
  const counts = new Set();
  for (let seed = 0; seed < 1000; seed++) {
    const p = verticalParts(COLUMN, ST, 'concrete', false, seed);
    assert.equal(p.boxes.length, 0);
    assert.equal(p.top, 3.35);
    const bars = barLocal(f, p.bars);
    assert.ok(bars.length >= 8 && bars.length <= 16);
    counts.add(bars.length);
    const L0 = p.info.barLen;
    assert.ok(within(L0, 0.6, 1.2));
    const size = bars[0].size;
    assert.ok(within(size, 0.014, 0.025));
    const a = Math.max(...bars.map((q) => Math.abs(q.lu)));
    assert.ok(within(f.a - a - size / 2, 0.03, 0.05));
    for (const q of bars) {
      assert.equal(q.z0, 3.35);
      assert.ok(Math.abs(q.z1 - q.z0 - L0) <= 0.05 + EPS);
      assert.equal(q.size, size);
    }
  }
  assert.ok(counts.has(8) && counts.has(16));
});

test('none and non-vertical elements give nothing', () => {
  assert.deepEqual(verticalParts(COLUMN, ST, 'none', true, 1), { boxes: [], bars: [], top: null });
  assert.deepEqual(verticalParts(COLUMN, ST, 'bogus', true, 1), { boxes: [], bars: [], top: null });
  const beam = { id: 3, role: 'beam', storey: 1, z0: 3.0, z1: 3.5, obb: { cx: 0, cy: 0, ux: 1, uy: 0, a: 2, b: 0.15 } };
  assert.deepEqual(verticalParts(beam, ST, 'formwork', true, 1), { boxes: [], bars: [], top: null });
  assert.deepEqual(verticalParts({ ...COLUMN, obb: null }, ST, 'formwork', true, 1), { boxes: [], bars: [], top: null });
});

test('the parts are deterministic for a seed and change with the seed and the element id', () => {
  for (const state of ['formwork', 'starter_bars', 'concrete']) {
    const a = verticalParts(COLUMN, ST, state, false, 99);
    assert.deepEqual(verticalParts(COLUMN, ST, state, false, 99), a);
    assert.notDeepEqual(verticalParts(COLUMN, ST, state, false, 100), a);
    assert.notDeepEqual(verticalParts({ ...COLUMN, id: 8 }, ST, state, false, 99), a);
    assert.deepEqual(verticalParts(COLUMN, ST, state, false, 'scene-x'), verticalParts(COLUMN, ST, state, false, 'scene-x'));
  }
});

test('an obb given with a < b is turned so that u runs along the long side', () => {
  const el = { id: 4, role: 'column', storey: 0, z0: 0, z1: 3.35, obb: { cx: 1, cy: 1, ux: 1, uy: 0, a: 0.2, b: 0.5 } };
  const ob = obstacleOf(el, ST, 'concrete', true);
  assert.ok(near(ob.obb.a, 0.5) && near(ob.obb.b, 0.2) && near(ob.obb.ux, 0) && near(ob.obb.uy, 1));
  const p = verticalParts(el, ST, 'formwork', true, 1);
  formworkChecks({ ...el, obb: { cx: 1, cy: 1, ux: 0, uy: 1, a: 0.5, b: 0.2 } }, ST, p, 3.35);
});

test('obstacleOf follows the contract for every state', () => {
  const ob = (state, slab, seed) => obstacleOf(COLUMN, ST2, state, slab, seed);
  const c = obstacleOf(COLUMN, ST, 'concrete', false);
  assert.ok(near(c.obb.cx, 4) && near(c.obb.cy, 2) && near(c.obb.ux, Math.cos(0.5)) && near(c.obb.uy, Math.sin(0.5)));
  assert.ok(near(c.obb.a, 0.30) && near(c.obb.b, 0.20));
  assert.equal(c.z0, 0);
  assert.equal(c.z1, 3.35);
  const tall = { ...COLUMN, z0: 3.6, z1: 12.0 };
  const fw = obstacleOf(tall, ST2, 'formwork', true, 4);
  assert.ok(near(fw.obb.a, 0.42) && near(fw.obb.b, 0.32));
  assert.equal(fw.z0, 3.6);
  assert.equal(fw.z1, 12.0);
  for (let seed = 0; seed < 50; seed++) {
    assert.equal(obstacleOf(tall, ST2, 'formwork', false, seed).z1, verticalParts(tall, ST2, 'formwork', false, seed).top);
  }
  // no seed: the top drawn without one
  assert.equal(obstacleOf(tall, ST2, 'formwork', false).z1, verticalParts(tall, ST2, 'formwork', false).top);
  const sb = ob('starter_bars', false, 1);
  assert.ok(near(sb.obb.a, 0.35) && near(sb.obb.b, 0.25));
  assert.equal(sb.z0, 3.6);
  assert.ok(near(sb.z1, 5.0));
  assert.equal(ob('none', true, 1), null);
  const beam = { id: 3, role: 'beam', storey: 1, z0: 3.0, z1: 3.5, obb: { cx: 0, cy: 0, ux: 2, uy: 0, a: 2, b: 0.15 } };
  assert.deepEqual(obstacleOf(beam, ST2, 'none', false), { obb: { cx: 0, cy: 0, ux: 1, uy: 0, a: 2, b: 0.15 }, z0: 3.0, z1: 3.5 });
  assert.equal(obstacleOf({ id: 1, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null }, ST, 'concrete', true), null);
});

test('barLayout mirrors sim_render._bar_layout, including Python rounding on square columns', () => {
  // square: a == b, so r * a / (a + b) = r / 2 exactly; Python rounds 2.5 to 2 (ku = 2, kv = 3)
  const pts = barLayout(0.25, 0.25, 9, 0.04, 0.02);
  assert.equal(pts.length, 9);
  const a = 0.25 - 0.04 - 0.01;
  const onU = pts.filter((p) => !near(Math.abs(p[0]), a)).length;            // interior bars on the +-v sides
  assert.equal(onU, 2);
  assert.deepEqual(barLayout(0.3, 0.2, 4, 0.04, 0.02).length, 4);
  assert.equal(barLayout(0.3, 0.2, 16, 0.04, 0.02).length, 16);
  const w = wallBarLayout(1.5, 0.125, 0.2, 0.04, 0.02);
  assert.equal(new Set(w.map((p) => `${p[0].toFixed(6)},${p[1].toFixed(6)}`)).size, w.length);
  assert.ok(STATES.length === 4 && PARAMS.obstacle.formworkGrow === 0.12);
});

// ------------------------------------------------------------------------------------------------ element states (model 2)

/** Per mixed storey kind: its advanced, not yet advanced and half element states (DATAGEN_DESIGN.md §2 and §7). */
const KINDS = {
  stripping: ['concrete', 'formwork', 'stripping_partial'],
  erection: ['formwork', 'starter_bars', 'erection_partial'],
};
const HALF = ['stripping_partial', 'erection_partial'];

/** 55 columns on an 11 x 5 grid of 4.4 x 5 m, about the site's typical storey (DATAGEN_DESIGN.md §5). */
function siteColumns(storey = 1, firstId = 100) {
  const z0 = 3.6 * storey;
  const out = [];
  for (let i = 0; i < 11; i++) {
    for (let j = 0; j < 5; j++) {
      out.push({ id: firstId + out.length, role: 'column', storey, z0, z1: z0 + 3.35,
        obb: { cx: 4.4 * i, cy: 5 * j, ux: 1, uy: 0, a: 0.3, b: 0.3 } });
    }
  }
  return out;
}

/** Storey 1's columns and walls: the 55 columns and two walls (57 elements). */
function storeyOne() {
  const wall = (id, cx, cy, ux, uy, a, b) => ({ id, role: 'wall', storey: 1, z0: 3.6, z1: 6.95,
    obb: { cx, cy, ux, uy, a, b } });
  return [...siteColumns(1), wall(155, 22.3, 10.7, 0, 1, 1.5, 0.125), wall(156, 9.1, -1.3, 1, 0, 2.0, 0.15)];
}

/** What assignMixed leaves out on storey 1: the other roles there, and columns and walls of other storeys. */
const OTHERS = [
  { id: 1, role: 'column', storey: 0, z0: 0, z1: 3.35, obb: { cx: 3, cy: 3, ux: 1, uy: 0, a: 0.3, b: 0.3 } },
  { id: 2, role: 'wall', storey: 2, z0: 7.2, z1: 10.55, obb: { cx: 9, cy: 4, ux: 0, uy: 1, a: 1.5, b: 0.125 } },
  { id: 3, role: 'beam', storey: 1, z0: 3.1, z1: 3.6, obb: { cx: 2.2, cy: 0, ux: 1, uy: 0, a: 2.2, b: 0.15 } },
  { id: 4, role: 'stair', storey: 1, z0: 3.6, z1: 5.0, obb: { cx: 30, cy: 12, ux: 1, uy: 0, a: 2.5, b: 1.2 } },
  { id: 5, role: 'slab', storey: 1, z0: 3.35, z1: 3.6, obb: null },
  { id: 6, role: 'other', prop: true, storey: 1, z0: 3.6, z1: 6.95,
    obb: { cx: 5, cy: 5, ux: 1, uy: 0, a: 0.05, b: 0.05 } },
];

/** An element's projection on the front direction (cos dir, sin dir). */
const along = (e, dir) => e.obb.cx * Math.cos(dir) + e.obb.cy * Math.sin(dir);

/** The brief's formula: boundary m = round(share x N); h half elements (none without a boundary) at ranks [lo, hi). */
function halfWindow(N, share, halfShare) {
  const m = Math.round(share * N);
  const h = m === 0 || m === N ? 0 : Math.min(Math.round(halfShare * N), N);
  return { m, h, lo: Math.max(0, m - Math.ceil(h / 2)), hi: Math.min(N, m + Math.floor(h / 2)) };
}

function countStates(map) {
  const c = {};
  for (const v of map.values()) c[v.state] = (c[v.state] || 0) + 1;
  return c;
}

/** The open faces as the brief draws them: count integer(1, 4), then a Fisher-Yates shuffle of +u, -u, +v, -v. */
function facesOracle(sceneSeed, id) {
  const rng = mulberry32(seedFor(seedFor(sceneSeed, id), 'faces'));
  const k = integer(rng, 1, 4);
  const a = ['+u', '-u', '+v', '-v'];
  for (let i = a.length - 1; i > 0; i--) {
    const j = integer(rng, 0, i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return new Set(a.slice(0, k));
}

test('element states: five keys, their Turkish names and the four faces', () => {
  assert.deepEqual(ELEMENT_STATES, ['concrete', 'formwork', 'starter_bars', 'stripping_partial', 'erection_partial']);
  assert.deepEqual(ELEMENT_WORDS, {
    concrete: 'beton', formwork: 'kalıp', starter_bars: 'filiz', stripping_partial: 'kalıbı kısmen sökülmüş',
    erection_partial: 'kalıbı kısmen kurulmuş',
  });
  assert.deepEqual(Object.keys(ELEMENT_WORDS), [...ELEMENT_STATES]);
  checkWarnings(Object.values(ELEMENT_WORDS));
  assert.deepEqual(FACES, ['+u', '-u', '+v', '-v']);
  for (const x of [ELEMENT_STATES, ELEMENT_WORDS, FACES]) assert.ok(Object.isFrozen(x));
});

test('assignMixed puts the boundary at round(share x N)', () => {
  const mine = storeyOne();
  const N = mine.length;
  const ids = mine.map((e) => e.id);
  for (const frontDir of [0, 0.3, Math.PI / 2, 2.0, -2.5]) {
    for (const share of [0, 0.1, 0.37, 0.5, 0.9, 1]) {
      const m = Math.round(share * N);
      for (const [kind, [ahead, behind]] of Object.entries(KINDS)) {
        const what = `${kind}, share ${share}, front ${frontDir}`;
        const map = assignMixed([...OTHERS, ...mine], 1, kind,
          { share, frontDir, frontSeed: 3, halfShare: 0, jitter: 0, sceneSeed: 5 });
        assert.deepEqual([...map.keys()].sort((p, q) => p - q), ids, `${what}: storey 1's columns and walls only`);
        const adv = mine.filter((e) => map.get(e.id).state === ahead);
        const rest = mine.filter((e) => map.get(e.id).state === behind);
        assert.equal(adv.length, m, what);
        assert.equal(rest.length, N - m, what);
        for (const e of mine) assert.deepEqual(map.get(e.id).openFaces, [], what);
        if (adv.length && rest.length) {                                    // the m smallest projections
          const far = Math.max(...adv.map((e) => along(e, frontDir)));
          assert.ok(far <= Math.min(...rest.map((e) => along(e, frontDir))), what);
        }
      }
    }
  }
});

test('assignMixed marks the elements nearest the boundary as half states', () => {
  const mine = storeyOne();
  const N = mine.length;
  const dir = 0.3;
  const order = mine.slice().sort((p, q) => along(p, dir) - along(q, dir));
  for (let i = 1; i < N; i++) assert.ok(along(order[i], dir) - along(order[i - 1], dir) > 1e-6, 'a clear order');
  // the formula on 57 elements: boundary 29 and 9 half elements, clipped to 7 and 6 near the ends
  assert.deepEqual(halfWindow(N, 0.5, 0.15), { m: 29, h: 9, lo: 24, hi: 33 });
  assert.deepEqual(halfWindow(N, 0.05, 0.15), { m: 3, h: 9, lo: 0, hi: 7 });
  assert.deepEqual(halfWindow(N, 0.98, 0.15), { m: 56, h: 9, lo: 51, hi: 57 });
  const sizes = new Set();
  const seen = new Set();
  const cases = [[0.5, 0.15], [0.05, 0.15], [0.98, 0.15], [0.3, 0.2], [0.7, 0.1], [0.5, 1], [0.5, 1.5], [0.4, 0.05]];
  for (const [share, halfShare] of cases) {
    const { m, lo, hi } = halfWindow(N, share, halfShare);
    for (const [kind, [ahead, behind, half]] of Object.entries(KINDS)) {
      for (const sceneSeed of [5, 'scene-b']) {
        const what = `${kind}, share ${share}, half share ${halfShare}`;
        const map = assignMixed([...OTHERS, ...mine], 1, kind,
          { share, frontDir: dir, frontSeed: 9, halfShare, jitter: 0, sceneSeed });
        assert.equal(countStates(map)[half] ?? 0, hi - lo, what);
        order.forEach((e, r) => {
          const got = map.get(e.id);
          if (r < lo || r >= hi) {
            assert.deepEqual(got, { state: r < m ? ahead : behind, openFaces: [] }, `${what}: rank ${r}`);
            return;
          }
          assert.equal(got.state, half, `${what}: rank ${r}`);
          assert.ok(got.openFaces.length >= 1 && got.openFaces.length <= 3, `${what}: rank ${r}`);
          assert.deepEqual(got.openFaces, FACES.filter((x) => got.openFaces.includes(x)),
            'distinct, of FACES, in order');
          assert.deepEqual(new Set(got.openFaces), facesOracle(sceneSeed, e.id), `${what}: rank ${r}`);
          sizes.add(got.openFaces.length);
          for (const x of got.openFaces) seen.add(x);
        });
      }
    }
  }
  assert.deepEqual([...sizes].sort(), [1, 2, 3]);
  assert.deepEqual([...seen].sort(), [...FACES].sort());
  // the default half share (0.15) on 57 elements, written out
  const map = assignMixed(mine, 1, 'stripping', { share: 0.5, frontDir: dir, frontSeed: 9, jitter: 0, sceneSeed: 5 });
  assert.deepEqual(countStates(map), { concrete: 24, stripping_partial: 9, formwork: 24 });
});

test('assignMixed handles tiny storeys and shares 0 and 1', () => {
  for (const N of [1, 2, 3]) {
    const els = siteColumns(0).slice(0, N);
    for (const share of [0, 0.2, 1 / 3, 0.5, 2 / 3, 0.8, 1]) {
      for (const halfShare of [0, 0.15, 0.5, 1]) {
        for (const jitter of [0, 0.1]) {
          for (const [kind, [ahead, behind, half]] of Object.entries(KINDS)) {
            const what = `N ${N}, share ${share}, half share ${halfShare}, jitter ${jitter}, ${kind}`;
            const map = assignMixed(els, 0, kind,
              { share, frontDir: 1, frontSeed: 2, halfShare, jitter, sceneSeed: 3 });
            assert.equal(map.size, N, what);
            const c = countStates(map);
            const got = [c[ahead] ?? 0, c[half] ?? 0, c[behind] ?? 0];
            assert.equal(got[0] + got[1] + got[2], N, what);                  // the counts add up to N
            const { lo, hi } = halfWindow(N, share, halfShare);
            assert.deepEqual(got, [lo, hi - lo, N - hi], what);
            if (share === 0) assert.deepEqual(got, [0, 0, N], what);           // no boundary, no half elements
            if (share === 1) assert.deepEqual(got, [N, 0, 0], what);
          }
        }
      }
    }
  }
  const tiny = (N, share, halfShare) => countStates(assignMixed(siteColumns(0).slice(0, N), 0, 'stripping',
    { share, frontDir: 0, frontSeed: 1, halfShare, sceneSeed: 1 }));
  assert.deepEqual(tiny(1, 0.5, 1), { concrete: 1 });                      // round(0.5) = 1: the boundary is at N
  assert.deepEqual(tiny(2, 0.5, 0.5), { stripping_partial: 1, formwork: 1 });
  assert.deepEqual(tiny(3, 0.5, 0.5), { concrete: 1, stripping_partial: 2 });
  assert.deepEqual(tiny(3, 0.5, 1), { stripping_partial: 3 });
  assert.deepEqual(tiny(3, 0.5, 0.15), { concrete: 2, formwork: 1 });     // round(0.45) = 0 half elements
  // nothing to assign; shares out of range or missing (a missing share: nothing has advanced yet)
  assert.equal(assignMixed(OTHERS, 1, 'stripping', { share: 0.5 }).size, 0);
  assert.equal(assignMixed([], 0, 'erection', { share: 0.5 }).size, 0);
  assert.equal(assignMixed(null, 0, 'erection', { share: 0.5 }).size, 0);
  const three = siteColumns(0).slice(0, 3);
  assert.deepEqual(countStates(assignMixed(three, 0, 'erection', { share: 1.7 })), { formwork: 3 });
  assert.deepEqual(countStates(assignMixed(three, 0, 'erection', { share: -0.3 })), { starter_bars: 3 });
  for (const share of [undefined, null, NaN, 'x']) {
    assert.deepEqual(countStates(assignMixed(three, 0, 'erection', { share })), { starter_bars: 3 }, String(share));
  }
  assert.deepEqual(countStates(assignMixed(three, 0, 'erection')), { starter_bars: 3 });
  assert.deepEqual(countStates(assignMixed(three, 0, 'erection', null)), { starter_bars: 3 });
  // the kind is the storey's mixed state
  for (const kind of ['formwork_cast', 'concrete', 'formwork', 'stripping_partial', undefined]) {
    assert.throws(() => assignMixed(three, 0, kind, { share: 0.5 }),
      { name: 'TypeError', message: /must be 'stripping' or 'erection'/ }, String(kind));
  }
});

test('assignMixed is deterministic and depends on its seeds', () => {
  const cols = siteColumns(1);                                             // the 55-column fixture
  const opts = { share: 0.5, frontDir: 0.7, frontSeed: 11, sceneSeed: 21 };  // half share 0.15, jitter 0.1 by default
  const states = (map) => cols.map((e) => map.get(e.id).state);
  const a = assignMixed(cols, 1, 'stripping', opts);
  assert.equal(a.size, 55);
  assert.deepEqual(assignMixed(cols, 1, 'stripping', { ...opts }), a);
  assert.deepEqual(assignMixed(cols.slice().reverse(), 1, 'stripping', opts), a);  // the element order does not count
  assert.deepEqual(assignMixed(cols, 1, 'stripping', { ...opts, halfShare: 0.15, jitter: 0.1 }), a);
  assert.deepEqual(countStates(a), { concrete: 24, stripping_partial: 8, formwork: 23 });
  // another front seed changes the jittered order; without jitter it changes nothing
  assert.notDeepEqual(states(assignMixed(cols, 1, 'stripping', { ...opts, frontSeed: 12 })), states(a));
  const flat = { ...opts, jitter: 0 };
  assert.deepEqual(assignMixed(cols, 1, 'stripping', { ...flat, frontSeed: 12 }),
    assignMixed(cols, 1, 'stripping', flat));
  // a front along +x: the 5 columns of a grid line project alike, and equal keys go by id, not by input order. With
  // m = 28 and h = 8 the half ranks are 24-31, so both ends of the window fall inside a line (rank = id - 100).
  const line = { ...flat, frontDir: 0 };
  const fwd = assignMixed(cols, 1, 'stripping', line);
  assert.deepEqual(assignMixed(cols.slice().reverse(), 1, 'stripping', line), fwd);
  assert.deepEqual([120, 121, 122, 123, 124].map((id) => fwd.get(id).state),
    ['concrete', 'concrete', 'concrete', 'concrete', 'stripping_partial']);
  assert.deepEqual([130, 131, 132, 133, 134].map((id) => fwd.get(id).state),
    ['stripping_partial', 'stripping_partial', 'formwork', 'formwork', 'formwork']);
  // the storey index enters the jitter's stream too
  const up = cols.map((e) => ({ ...e, storey: 2 }));
  assert.notDeepEqual(states(assignMixed(up, 2, 'stripping', opts)), states(a));
  // the scene seed draws the open faces only
  const c = assignMixed(cols, 1, 'stripping', { ...opts, sceneSeed: 22 });
  assert.deepEqual(states(c), states(a));
  assert.ok(cols.some((e) => a.get(e.id).openFaces.join() !== c.get(e.id).openFaces.join()));
  // the front is monotone along its direction up to the jitter (DATAGEN_DESIGN.md §7), and the jitter is real
  let crossed = 0;
  for (const frontSeed of [1, 2, 3, 4, 5]) {
    for (const frontDir of [0, 0.7, 2.4, 4.0]) {
      const map = assignMixed(cols, 1, 'erection', { share: 0.5, frontDir, frontSeed, sceneSeed: 1 });
      const p = cols.map((e) => along(e, frontDir));
      const slack = 2 * 0.1 * (Math.max(...p) - Math.min(...p)) + 1e-9;
      const group = (st) => cols.filter((e) => map.get(e.id).state === st).map((e) => along(e, frontDir));
      const [ahead, behind, half] = KINDS.erection.map(group);
      assert.equal(ahead.length + half.length + behind.length, 55);
      for (const [x, y] of [[ahead, half], [half, behind], [ahead, behind]]) {
        assert.ok(Math.max(...x) <= Math.min(...y) + slack, `front ${frontDir}, seed ${frontSeed}`);
      }
      if (Math.max(...ahead) > Math.min(...behind)) crossed++;
    }
  }
  assert.ok(crossed > 0, 'the jitter never moved an element across the plain order');
});

test('stateOfElement maps storey and legacy states', () => {
  const col = (storey, id = 7) => ({ ...COLUMN, id, storey });
  const want = { concrete: 'concrete', concrete_open: 'concrete', formwork_cast: 'formwork', formwork_open: 'formwork',
    formwork_deck: 'formwork', starter_bars: 'starter_bars', empty: null };
  for (const [st, el] of Object.entries(want)) {
    // an element Map entry on a storey that is not mixed is not read
    const eff = { ...resolveStoreys(storeysN(1), [st]), sceneSeed: 0,
      element: new Map([[7, { state: 'stripping_partial', openFaces: ['+u'] }]]) };
    assert.equal(stateOfElement(col(0), eff), el, st);
    assert.equal(stateOfElement({ ...WALL, storey: 0 }, eff), el, st);
    assert.deepEqual(openFacesOf(col(0), eff), [], st);
  }
  // a mixed storey reads the Map; an element without an entry has not advanced yet
  const eff = { ...resolveStoreys(storeysN(3), ['stripping', 'erection', 'empty']), sceneSeed: 0,
    element: new Map([[1, { state: 'concrete', openFaces: [] }],
      [2, { state: 'stripping_partial', openFaces: ['-v', '+u'] }], [3, { state: 'formwork', openFaces: ['+v'] }],
      [4, { state: 'erection_partial', openFaces: ['+v'] }], [5, { state: 'bogus', openFaces: [] }]]) };
  assert.equal(stateOfElement(col(0, 1), eff), 'concrete');
  assert.equal(stateOfElement(col(0, 2), eff), 'stripping_partial');
  assert.deepEqual(openFacesOf(col(0, 2), eff), ['+u', '-v']);
  assert.equal(stateOfElement(col(0, 99), eff), 'formwork');              // no entry: still in its formwork
  assert.equal(stateOfElement(col(0, 5), eff), 'formwork');               // an unknown entry counts as none
  assert.equal(stateOfElement(col(1, 3), eff), 'formwork');
  assert.deepEqual(openFacesOf(col(1, 3), eff), []);                       // open faces belong to the half states
  assert.equal(stateOfElement(col(1, 4), eff), 'erection_partial');
  assert.deepEqual(openFacesOf(col(1, 4), eff), ['+v']);
  assert.equal(stateOfElement(col(1, 98), eff), 'starter_bars');          // no entry: still starter bars
  assert.equal(stateOfElement(col(2, 1), eff), null);                     // an empty storey
  assert.equal(stateOfElement(col(3, 1), eff), null);                     // no such storey
  const faces = openFacesOf(col(0, 2), eff);
  faces.push('+v');
  assert.deepEqual(eff.element.get(2).openFaces, ['-v', '+u']);           // a copy, not the Map's own list
  // no Map at all: nothing has advanced
  const bare = resolveStoreys(storeysN(2), ['stripping', 'erection']);
  assert.equal(stateOfElement(col(0), bare), 'formwork');
  assert.equal(stateOfElement(col(1), bare), 'starter_bars');
  assert.deepEqual(openFacesOf(col(0), bare), []);
  // the Map of assignMixed, as the page will fill it
  const mine = storeyOne();
  const fill = { ...resolveStoreys(storeysN(3), ['concrete', 'stripping', 'formwork_cast']), sceneSeed: 4,
    element: assignMixed(mine, 1, 'stripping',
      { share: 0.4, frontDir: 2, frontSeed: 2, halfShare: 0.2, sceneSeed: 4 }) };
  for (const e of mine) {
    assert.equal(stateOfElement(e, fill), fill.element.get(e.id).state);
    assert.deepEqual(openFacesOf(e, fill), fill.element.get(e.id).openFaces);
  }
  assert.ok(mine.some((e) => openFacesOf(e, fill).length > 0));
  // legacy effective objects: the storey's own state, none for 'none'
  const legacy = resolveStates(storeysN(4), ['concrete', 'formwork', 'starter_bars', 'none'], true);
  assert.deepEqual([0, 1, 2, 3].map((k) => stateOfElement(col(k), legacy)),
    ['concrete', 'formwork', 'starter_bars', null]);
  assert.deepEqual(openFacesOf(col(1), legacy), []);
  // other roles have no construction state of their own; bad input gives null
  for (const role of ['beam', 'stair', 'slab', 'other']) {
    assert.equal(stateOfElement({ id: 7, role, storey: 0 }, eff), null, role);
    assert.equal(stateOfElement({ id: 7, role, storey: 0 }, legacy), null, role);
  }
  assert.equal(stateOfElement(null, eff), null);
  assert.equal(stateOfElement(col(0), null), null);
  assert.equal(stateOfElement(col(0), {}), null);
  assert.deepEqual(openFacesOf(null, eff), []);
});

test('formwork panels and soldiers carry the face they stand on; clamps carry none', () => {
  for (const el of [COLUMN, WALL]) {
    const f = frame(el);
    for (let seed = 0; seed < 100; seed++) {
      const p = verticalParts(el, ST, 'formwork', seed % 2 === 0, seed);
      const panels = p.boxes.filter((b) => b.part === 'panel');
      assert.deepEqual(panels.map((b) => b.face), ['+v', '-v', '+u', '-u']);         // the loop order
      const q = Object.fromEntries(panels.map((b) => [b.face, boxLocal(f, b)]));
      assert.ok(q['+v'].v0 >= f.b - EPS && q['-v'].v1 <= -f.b + EPS);
      assert.ok(q['+u'].u0 >= f.a - EPS && q['-u'].u1 <= -f.a + EPS);
      const soldiers = p.boxes.filter((b) => b.part === 'soldier');
      for (const b of soldiers) {
        const s = boxLocal(f, b);
        const on = { '+v': near(s.v0, q['+v'].v1), '-v': near(s.v1, q['-v'].v0), '+u': near(s.u0, q['+u'].u1),
          '-u': near(s.u1, q['-u'].u0) };
        assert.equal(on[b.face], true, `a soldier tagged ${b.face} stands elsewhere`);
      }
      const runs = soldiers.map((b) => b.face).filter((x, i, a) => i === 0 || a[i - 1] !== x);
      assert.deepEqual(runs, ['+v', '-v', '+u', '-u']);                              // face by face, in the loop order
      for (const b of p.boxes.filter((x) => x.part === 'clamp')) assert.equal('face' in b, false);
    }
  }
});

test('half stripping keeps the closed faces of the formwork draw', () => {
  for (const el of [COLUMN, WALL]) {
    for (let seed = 0; seed < 100; seed++) {
      const full = verticalParts(el, ST, 'formwork', true, seed);
      for (const open of [['+u'], ['+v', '-v'], ['-u', '+v', '-v'], ['-v', '+u']]) {
        const p = verticalParts(el, ST, 'stripping_partial', true, seed, { openFaces: open });
        const keep = full.boxes.filter((b) => (b.part === 'panel' || b.part === 'soldier') && !open.includes(b.face));
        assert.deepEqual(p.boxes, keep);
        assert.equal(p.boxes.filter((b) => b.part === 'panel').length, 4 - open.length);
        assert.ok(!p.boxes.some((b) => b.part === 'clamp'));
        assert.deepEqual(p.bars, []);
        assert.equal(p.top, full.top);
        assert.equal(p.info.state, 'stripping_partial');
        assert.deepEqual(p.info.openFaces, FACES.filter((x) => open.includes(x)));
        assert.equal(p.info.soldiers, keep.filter((b) => b.part === 'soldier').length);
      }
      // no open face given: all four faces, still without clamps
      assert.deepEqual(verticalParts(el, ST, 'stripping_partial', true, seed).boxes,
        full.boxes.filter((b) => b.part !== 'clamp'));
    }
  }
});

test('half erection runs the bars to the formwork top', () => {
  const open = ['-v', '+u'];
  for (const el of [COLUMN, WALL]) {
    const f = frame(el);
    const wall = el.role === 'wall';
    for (let seed = 0; seed < 200; seed++) {
      const p = verticalParts(el, ST, 'erection_partial', false, seed, { openFaces: open });
      const top = formworkTop(el, ST, false, seed);
      assert.equal(p.top, top);
      // the cage from its own stream: the starter-bar layout, every bar from floor_top up to the formwork top
      const rng = mulberry32(seedFor(seedFor(seed, el.id), 'bars'));
      const first = wall ? uniform(rng, 0.15, 0.20) : integer(rng, 4, 17);
      const size = uniform(rng, 0.014, 0.025);
      const cover = uniform(rng, 0.03, 0.05);
      const every = uniform(rng, 0.4, 0.6);
      const want = wall ? wallBarLayout(f.a, f.b, first, cover, size) : barLayout(f.a, f.b, first, cover, size);
      const bars = barLocal(f, p.bars);
      assert.equal(bars.length, want.length);
      bars.forEach((q, i) => {
        assert.ok(near(q.lu, want[i][0]) && near(q.lv, want[i][1]), `bar ${i} off the layout`);
        assert.equal(q.size, size);
        assert.equal(q.z0, ST.floor_top);
        assert.equal(q.z1, top);
      });
      // ties every U(0.4, 0.6) m from 0.10 m above floor_top to 0.05 m below the top, around the cage; no kicker
      const tz = [];
      for (let i = 0; ST.floor_top + (0.10 + i * every) <= top - 0.05; i++) tz.push(0.10 + i * every);
      assert.ok(tz.length >= 5);
      assert.equal(p.info.ties, tz.length);
      p.info.tieZ.forEach((z, i) => assert.ok(near(z, tz[i]), `tie ${i}`));
      tieChecks(f, p, ST.floor_top);
      // the closed faces keep the formwork draw's panels and soldiers; no clamp
      const full = verticalParts(el, ST, 'formwork', false, seed);
      assert.deepEqual(p.boxes.filter((b) => b.part !== 'tie'),
        full.boxes.filter((b) => (b.part === 'panel' || b.part === 'soldier') && !open.includes(b.face)));
      assert.ok(p.boxes.every((b) => ['panel', 'soldier', 'tie'].includes(b.part)));
      assert.equal(p.info.state, 'erection_partial');
      assert.deepEqual(p.info.openFaces, ['+u', '-v']);
    }
  }
});

test('formwork draws are unchanged', () => {
  const tall = { ...COLUMN, storey: 1, z0: 3.6, z1: 12.0 };
  for (const [el, storey] of [[COLUMN, ST], [WALL, ST], [tall, ST2]]) {
    for (let seed = 0; seed < 100; seed++) {
      // one formwork top for the formwork draw, formworkTop and both half states
      const top = formworkTop(el, storey, false, seed);
      assert.equal(verticalParts(el, storey, 'formwork', false, seed).top, top);
      for (const state of HALF) {
        assert.equal(verticalParts(el, storey, state, false, seed, { openFaces: ['+v'] }).top, top, state);
        assert.equal(verticalParts(el, storey, state, true, seed, { openFaces: ['+v'] }).top, el.z1, state);
      }
      // the open faces leave the full states alone
      for (const state of ['formwork', 'starter_bars', 'concrete']) {
        for (const slab of [true, false]) {
          assert.deepEqual(verticalParts(el, storey, state, slab, seed, { openFaces: ['+u', '-v'] }),
            verticalParts(el, storey, state, slab, seed), state);
        }
      }
    }
  }
  // the half states are deterministic for a seed and change with it
  for (const state of HALF) {
    const a = verticalParts(COLUMN, ST, state, false, 99, { openFaces: ['-u'] });
    assert.deepEqual(verticalParts(COLUMN, ST, state, false, 99, { openFaces: ['-u'] }), a);
    assert.notDeepEqual(verticalParts(COLUMN, ST, state, false, 100, { openFaces: ['-u'] }), a);
  }
  // storey states are not element states: no parts
  for (const st of ['formwork_cast', 'stripping', 'erection', 'empty', 'concrete_open']) {
    assert.deepEqual(verticalParts(COLUMN, ST, st, true, 1), { boxes: [], bars: [], top: null }, st);
  }
});

test('half states collide as formwork', () => {
  const tall = { ...COLUMN, storey: 1, z0: 3.6, z1: 12.0 };
  for (const state of HALF) {
    for (let seed = 0; seed < 50; seed++) {
      const ob = obstacleOf(tall, ST2, state, false, seed);
      assert.ok(near(ob.obb.a, 0.42) && near(ob.obb.b, 0.32), state);                // grown by 0.12 m
      assert.equal(ob.z0, ST2.floor_top);
      assert.equal(ob.z1, formworkTop(tall, ST2, false, seed));
      assert.deepEqual(ob, obstacleOf(tall, ST2, 'formwork', false, seed));
      assert.equal(ob.z1, verticalParts(tall, ST2, state, false, seed, { openFaces: ['-u'] }).top);
    }
    const cast = obstacleOf(tall, ST2, state, true, 4);
    assert.ok(near(cast.obb.a, 0.42) && near(cast.obb.b, 0.32));
    assert.equal(cast.z0, 3.6);
    assert.equal(cast.z1, 12.0);
    assert.deepEqual(obstacleOf(WALL, ST, state, true, 1), obstacleOf(WALL, ST, 'formwork', true, 1));
  }
  assert.equal(obstacleOf(COLUMN, ST, 'formwork_cast', true, 1), null);           // a storey state: no prism
});

test('existence under the new model', () => {
  const el = (role, storey, extra = {}) => ({ id: 40, role, storey, ...extra });
  for (const st of STOREY_STATES) {
    const eff = { ...resolveStoreys(storeysN(2), [st, 'empty']), element: new Map(), sceneSeed: 0 };
    assert.deepEqual(eff.warnings, []);
    for (const role of ['column', 'wall']) {
      assert.equal(elementExists(el(role, 0), eff), st !== 'empty', `${role} on ${st}`);
      assert.equal(elementExists(el(role, 0), eff), stateOfElement(el(role, 0), eff) !== null, `${role} on ${st}`);
      assert.equal(elementExists(el(role, 1), eff), false, `${role} above ${st}`);
    }
    for (const other of [el('stair', 0), el('other', 0), el('other', 0, { prop: true })]) {
      assert.equal(elementExists(other, eff), STAIRS_EXIST.includes(st), `${other.role} on ${st}`);
      assert.equal(elementExists({ ...other, storey: 1 }, eff), false, `${other.role} above ${st}`);
    }
    for (const role of ['slab', 'beam']) {
      assert.equal(elementExists(el(role, 0), eff), true, `${role} under ${st}`);    // the lowest floor (rule 1)
      assert.equal(elementExists(el(role, 1), eff), SLAB_CAST.includes(st), `${role} above ${st}`);
      assert.equal(elementExists(el(role, 2), eff), false, `${role} two storeys above ${st}`);
    }
  }
  // the user's distribution: every column and wall of the stripping storey stands, whatever its own state
  const mine = storeyOne();
  const eff = { ...resolveStoreys(storeysN(4), USER_MIX), sceneSeed: 7,
    element: assignMixed(mine, 1, 'stripping', { share: 0.5, frontDir: 1, frontSeed: 2, sceneSeed: 7 }) };
  assert.equal(new Set([...eff.element.values()].map((v) => v.state)).size, 3);
  for (const e of mine) assert.equal(elementExists(e, eff), true);
  assert.deepEqual([0, 1, 2, 3].map((k) => elementExists(el('stair', k), eff)), [true, true, true, false]);
  assert.deepEqual([1, 2, 3, 4].map((k) => elementExists(el('slab', k), eff)), [true, true, true, false]);
  // a legacy effective object keeps the old rule: formwork stairs stand only under a slab
  const legacy = resolveStates(storeysN(2), ['formwork', 'none'], false);
  assert.equal(elementExists(el('stair', 0), legacy), false);
  assert.equal(elementExists(el('column', 0), legacy), true);
});

// ------------------------------------------------------------------------------------------------ element override (TWIN_PLAN Task 4)

test('stateOfElement honours an override on every storey key', () => {
  assert.equal(STOREY_STATES.length, 9);
  const els = storeyOne();
  const [c0, c1, c2, c3, c4] = els;
  const entries = [{ id: c0.id, state: 'concrete', open_faces: null }, { id: c1.id, state: 'formwork', open_faces: [] },
    { id: c2.id, state: 'starter_bars', open_faces: null }, { id: c3.id, state: 'stripping_partial', open_faces: ['-v', '+u'] },
    { id: c4.id, state: 'erection_partial', open_faces: ['-u'] }];
  const want = [['concrete', []], ['formwork', []], ['starter_bars', []], ['stripping_partial', ['+u', '-v']],
    ['erection_partial', ['-u']]];
  for (const key of STOREY_STATES) {
    const plain = { ...resolveStoreys(storeysN(3), ['concrete', key, 'empty']), sceneSeed: 7, element: new Map() };
    for (const kind of ['stripping', 'erection']) {
      if (plain.state[1] === kind) plain.element = assignMixed(els, 1, kind, { share: 0.5, frontDir: 1, frontSeed: 2, sceneSeed: 7 });
    }
    const before = els.map((e) => [stateOfElement(e, plain), openFacesOf(e, plain)]);
    const eff = { ...plain, override: overrideMap(els, entries, 7) };
    [c0, c1, c2, c3, c4].forEach((e, i) => {
      assert.equal(stateOfElement(e, eff), want[i][0], `${key}: element ${i}`);
      assert.deepEqual(openFacesOf(e, eff), want[i][1], `${key}: faces of element ${i}`);
      assert.equal(elementExists(e, eff), true, `${key}: element ${i} stands`);
    });
    // an element the override does not name, an empty override and no override: exactly as without one
    els.slice(5).forEach((e, i) => {
      assert.equal(stateOfElement(e, eff), before[i + 5][0], key);
      assert.deepEqual(openFacesOf(e, eff), before[i + 5][1], key);
    });
    for (const none of [{ ...plain, override: new Map() }, { ...plain, override: undefined }, { ...plain, override: null }]) {
      assert.deepEqual(els.map((e) => [stateOfElement(e, none), openFacesOf(e, none)]), before, key);
    }
  }
  // other roles and other storeys' elements are untouched by an override that does not name them
  const eff = { ...resolveStoreys(storeysN(3), ['concrete', 'empty', 'empty']), sceneSeed: 7, element: new Map(),
    override: overrideMap(els, entries, 7) };
  assert.equal(stateOfElement({ id: c0.id, role: 'slab', storey: 1 }, eff), null);
  assert.equal(stateOfElement({ id: 9999, role: 'column', storey: 0, obb: c0.obb }, eff), 'concrete');
  assert.equal(stateOfElement(els[10], eff), null);
  // a hand-made override entry in a half state without its faces is an error, never a silent default
  const bad = { ...eff, override: new Map([[c0.id, { state: 'stripping_partial' }]]) };
  assert.equal(stateOfElement(c0, bad), 'stripping_partial');
  assert.throws(() => openFacesOf(c0, bad), /açık yüz/);
  assert.throws(() => stateOfElement(c0, { ...eff, override: new Map([[c0.id, { state: 'beton' }]]) }), /geçersiz durum: beton/);
});

test('overrideMap rejects unknown ids and states', () => {
  const els = storeyOne();
  const id = els[0].id;
  assert.throws(() => overrideMap(els, [{ id: 99999, state: 'concrete', open_faces: null }], 7),
    (e) => e instanceof Error && e.message === 'bilinmeyen eleman: 99999');
  assert.throws(() => overrideMap(els, [{ id, state: 'mixed_unclear', open_faces: null }], 7),
    (e) => e instanceof Error && e.message === 'geçersiz durum: mixed_unclear');
  for (const st of ['none', 'empty', 'stripping', '', null, undefined, 3]) {
    assert.throws(() => overrideMap(els, [{ id, state: st }], 7), /^Error: geçersiz durum: /, String(st));
  }
  assert.throws(() => overrideMap(els, [{ state: 'concrete' }], 7), /bilinmeyen eleman/);
  assert.throws(() => overrideMap(els, [null], 7), /bilinmeyen eleman/);
  assert.throws(() => overrideMap(els, { id, state: 'concrete' }, 7), TypeError);
  // an element that is not a column or a wall, and an id named twice
  assert.throws(() => overrideMap([...els, ...OTHERS], [{ id: OTHERS[2].id, state: 'concrete' }], 7), /bilinmeyen eleman/);
  assert.throws(() => overrideMap(els, [{ id, state: 'concrete' }, { id, state: 'formwork' }], 7), /yinelenen eleman/);
  // open faces that are not faces, repeated, too many, or given to a full state
  for (const faces of [['+w'], ['+u', '+u'], ['+u', '-u', '+v', '-v'], [], '+u', 5]) {
    assert.throws(() => overrideMap(els, [{ id, state: 'stripping_partial', open_faces: faces }], 7), /açık yüz/, JSON.stringify(faces));
  }
  assert.throws(() => overrideMap(els, [{ id, state: 'concrete', open_faces: ['+u'] }], 7), /açık yüz/);
  // nothing to override, and the Map's shape and order
  assert.deepEqual([...overrideMap(els, [], 7)], []);
  assert.deepEqual([...overrideMap(els, null, 7)], []);
  const m = overrideMap(els, [{ id: els[3].id, key: 'S12', state: 'formwork', open_faces: null, source: 'label' },
    { id, state: 'erection_partial', openFaces: ['-v', '+u'] }], 7);
  assert.ok(m instanceof Map);
  assert.deepEqual([...m], [[els[3].id, { state: 'formwork', openFaces: [] }], [id, { state: 'erection_partial', openFaces: ['+u', '-v'] }]]);
});

test('half state without open faces gets the seeded default', () => {
  const els = storeyOne();
  let counts = new Set();
  for (const seed of [7, 3968608947]) {
    const entries = els.map((e, i) => ({ id: e.id, state: HALF[i % 2], open_faces: null }));
    const m = overrideMap(els, entries, seed);
    const eff = { ...resolveStoreys(storeysN(3), ['concrete', 'stripping', 'empty']), sceneSeed: seed, element: new Map(), override: m };
    els.forEach((e, i) => {
      const set = facesOracle(seed, e.id);
      const faces = FACES.filter((x) => set.has(x));
      assert.deepEqual(m.get(e.id), { state: HALF[i % 2], openFaces: faces });
      assert.deepEqual(openFacesOf(e, eff), faces);
      assert.ok(faces.length >= 1 && faces.length <= 3);
      counts.add(faces.length);
    });
    // the same faces assignMixed gives the element under the same scene seed
    const own = assignMixed(els, 1, 'stripping', { share: 0.5, halfShare: 1, frontSeed: 1, sceneSeed: seed });
    for (const [id, v] of own) if (HALF.includes(v.state)) assert.deepEqual(v.openFaces, m.get(id).openFaces);
    assert.notDeepEqual([...overrideMap(els, entries, seed + 1)], [...m]);
    assert.deepEqual([...overrideMap(els, entries, seed)], [...m]);
  }
  assert.deepEqual([...counts].sort(), [1, 2, 3]);
});
