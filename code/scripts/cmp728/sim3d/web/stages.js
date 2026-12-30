/**
 * stages.js -- CMP 728 3D simulator: construction-state rules and procedural formwork and rebar parts.
 *
 * Plain ES module, no dependencies: pure math, the page turns the parts into meshes. Data contract:
 * scripts/cmp728/sim3d/CONTRACT.md (version 1). The part parameters mirror the frozen training simulator
 * scripts/cmp728/sim_render.py (_stage_formwork, _stage_starter, _stage_concrete, _bar_layout, _quads, _bars).
 *
 * Frames and units
 * - The scene's local frame: z up, metres; yaw counter-clockwise from +x, in radians.
 * - An element's own frame is its obb: centre (cx, cy), u = (ux, uy) along the long side, v = (-uy, ux), half-lengths
 *   a along u and b along v. u is normalised, and if a < b the frame is turned by 90 deg so that a >= b holds.
 *
 * Exports
 * - mulberry32(seed) -> () => float in [0, 1); uniform(rng, lo, hi); integer(rng, lo, hiExclusive);
 *   seedFor(sceneSeed, elementId) -> unsigned 32-bit seed (murmur3 finalizer mix; for one scene seed, distinct
 *   element ids always give distinct seeds).
 * - resolveStates(storeys, requested, slabAboveTop) -> {state, slabAbove, floor, warnings}: the contract's rules 1-5.
 *   floor[k] says whether the floor slab of storey k exists (rule 1 for k = 0, else slabAbove[k - 1]).
 * - The storey states of the new model (DATAGEN_DESIGN.md §6; the page keeps STATES and resolveStates until it moves):
 *   STOREY_STATES, SLAB_CAST, STAIRS_EXIST, SHORING_STATES, STOREY_WORDS (the page's Turkish names);
 *   resolveStoreys(storeys, requested, {mixed}) -> {model: 2, state, slabAbove, floor, warnings, mixed} (rule 1);
 *   isValidCombination(seq, 'rules' | 'realistic') and enumerateCombinations(n, list): the two lists of combinations.
 * - The ceiling of a storey whose slab formwork stands before the pour ('formwork_deck', 1 Dec 2026):
 *   ceilingAbove(effective, k) -> whether the slab above storey k stands, cast or as its formwork (for the formwork
 *   geometry of columns and walls and for clutter's ceiling only; never for floors, existence or stairs);
 *   ceilingFormwork(elements, storeys, k, effective) -> {plates, boxes}: the plywood under the slabs and round the
 *   beams of storey k + 1 (see "The ceiling formwork" below).
 * - The element states of the new model (§7; see "Element states" below): ELEMENT_STATES, ELEMENT_WORDS (the page's
 *   Turkish names), FACES (an element's four side faces); assignMixed(elements, storeyIndex, kind, {share, frontDir,
 *   frontSeed, halfShare, jitter, sceneSeed}) -> Map of element id -> {state, openFaces};
 *   stateOfElement(element, effective) and openFacesOf(element, effective).
 *   overrideMap(elements, entries, sceneSeed) -> the Map for effective.override (a replay's element states).
 * - elementExists(element, effective): the default per-element existence (see below).
 * - verticalParts(element, storey, state, hasSlabAbove, sceneSeed, {openFaces}) -> {boxes, bars, top, info}.
 * - formworkTop(element, storey, hasSlabAbove, sceneSeed); obstacleOf(element, storey, state, hasSlabAbove, sceneSeed).
 *   Both give the formwork top exactly as verticalParts draws it for the same sceneSeed, a missing one included.
 * - barLayout, wallBarLayout (bar centres in the element frame), STATES, PARAMS, isVertical, isWallLike.
 *
 * Element states (model 2, DATAGEN_DESIGN.md §7)
 * - A model-2 effective object is resolveStoreys' output with two fields more from the caller: element, a Map of
 *   element id -> {state, openFaces} (the assignMixed results of its mixed storeys, merged), and sceneSeed. An object
 *   without model === 2 is a legacy one (resolveStates' output) and keeps the old rules everywhere.
 * - stateOfElement gives a column's or wall's own state: on a 'stripping' or 'erection' storey its Map entry or,
 *   without one, the state not yet advanced ('formwork' while stripping, 'starter_bars' while erecting); on any other
 *   storey §6's table: concrete and concrete_open -> 'concrete', formwork_cast, formwork_open and formwork_deck ->
 *   'formwork', starter_bars -> 'starter_bars', empty -> null. On a legacy object it is the storey's state, null for 'none'. Other
 *   roles give null: they have no state of their own (elementExists says whether they stand). openFacesOf gives the
 *   open faces of a half state (in FACES order), [] for every other state.
 * - The element override (TWIN_DESIGN.md 8.3): when effective.override (a Map of element id -> {state, openFaces},
 *   built by overrideMap) names a column or wall, stateOfElement and openFacesOf give that entry, on a storey of any
 *   key ('empty' included) and on a legacy object too. Elements it does not name, and every effective object without
 *   an override, are exactly as above.
 * - assignMixed(elements, k, kind, opts) ranks the columns and walls with storey === k (and a usable obb) by the
 *   projection of their obb centre on (cos frontDir, sin frontDir) (frontDir in radians, counter-clockwise from +x)
 *   plus a jitter of jitter x (max - min projection) x U(-1, 1), drawn from mulberry32(seedFor(seedFor(frontSeed, k),
 *   id)); equal keys go by id. The m = round(share x N) lowest ranks have advanced ('concrete' while stripping,
 *   'formwork' while erecting), the rest have not ('formwork', 'starter_bars'): the front sweeps along frontDir. When
 *   0 < m < N, with h = round(halfShare x N), the ranks m - ceil(h / 2) .. m + floor(h / 2) - 1 (clipped to [0, N))
 *   are half states, each with open faces drawn from mulberry32(seedFor(seedFor(sceneSeed, id), 'faces')): the count
 *   integer(1, 4), then a Fisher-Yates shuffle of FACES. Defaults: halfShare 0.15, jitter 0.1. A missing or
 *   non-numeric share counts as 0 (nothing has advanced); share and halfShare are clipped to [0, 1]; a missing
 *   frontDir counts as 0 and missing seeds as 0, as everywhere in this module.
 *
 * The ceiling formwork (ceilingFormwork; a 'formwork_deck' storey, the user's confirmation of 1 Dec 2026)
 * - On a stages.SHORING_STATES storey k the slabs and beams of storey k + 1 are not cast and do not exist
 *   (elementExists is unchanged); their formwork is drawn where they will be: 21 mm plywood whose top face lies 5 mm
 *   above the slab's or beam's z0 (DECK.lift), so the props' head plates, which end at that z0, end inside it. The
 *   slab's rebar is not drawn. Every other state, and a legacy object, give {plates: [], boxes: []}.
 * - plates: one per slab of storey k + 1 with a footprint, {id, role: 'slab', ring, holes, z0, z1}: the slab's own
 *   footprint and holes (the same arrays, not copies), z1 = slab.z0 + 0.005, z0 = z1 - 0.021.
 * - boxes: three per beam of storey k + 1 with an obb, {id, role: 'beam', part, cx, cy, cz, sx, sy, sz, yaw}, centre
 *   and full sizes in the frame of the boxes below (sx along the beam's u, its long side; sy across; sz up):
 *   'deck_beam_bottom', the obb grown by 0.024 m on every side in plan, from beam.z0 - 0.016 to beam.z0 + 0.005; then
 *   'deck_beam_side' twice, on the long faces (v = +b, then v = -b), 0.021 m thick with the inner face 0.003 m outside
 *   the beam, as long as the bottom box, from beam.z0 - 0.016 up to the underside of the slab plate, top - 0.016,
 *   where top is the lowest z0 of the storey-(k + 1) slabs whose footprint (minus holes) holds the obb centre; with
 *   no such slab up to beam.z1 - 0.003. (Until a review of 1 Dec 2026 the sides ran to the plate's top face: two
 *   plywood faces of different ids in one plane, a depth tie seen from above. Until the lead's check of the same day
 *   the plywood ended 3 mm under z0 and the props' head plates showed through its top.) A box with no height is
 *   left out, as everywhere in this module.
 * - Not resolved: the bottom boxes (and side forms) of beams that meet overlap in plan at the junction, their
 *   undersides in one plane, so from below two beam ids can tie in depth on a strip a few centimetres wide.
 * - Plates and boxes come in the elements' order. The shoring props under them are the page's (app.js propLayout):
 *   their head plates run from z0 - 0.024 to z0, so they end 5 mm inside this plywood and show 8 mm under it.
 *
 * Parts (verticalParts)
 * - boxes: {cx, cy, cz, sx, sy, sz, yaw, part}, centre and full sizes; sx runs along the box's yaw direction (the
 *   element's u), sy across it (v), sz is vertical. part is 'panel', 'soldier', 'clamp', 'tie' or 'kicker'. Panels
 *   and soldiers also carry face: the side of the element they stand on ('+u', '-u', '+v' or '-v').
 *   In three.js (local (x, y, z) -> (x, z, -y)): BoxGeometry(sx, sz, sy), position (cx, cz, -cy), rotation.y = yaw.
 * - bars: {x, y, z0, z1, size, yaw}, vertical square-section bars of side `size`, turned by `yaw` like the element.
 * - top: formwork and the half states -> the panel top; starter_bars -> the highest bar top; concrete -> the element
 *   top z1; none -> null.
 * - The half states (opts.openFaces: the faces whose formwork is off; the other states ignore it):
 *   stripping_partial -> the formwork draw's panels and soldiers on the closed faces and no clamp rings (they come
 *   off first); the IFC body is the rest. erection_partial -> the same panels and soldiers, no clamp rings (they go on
 *   last), and the bar cage up to the panel top: the starter-bar layout with every bar from the base to the panel
 *   top, tie rings every U(0.4, 0.6) m from 0.10 m above the base to 0.05 m below the top, and no kicker.
 * - info: the drawn parameters (as sim_render's stage info dicts), for tests and the page's read-outs.
 * - Base height: every part stands on storey.floor_top (the contract); if the storey has no finite floor_top the
 *   element's z0 is used. Parts with no height (z1 <= z0) are left out, as sim_render's _PrismList.add does.
 *
 * Random draws: one mulberry32 stream per call, seeded with seedFor(sceneSeed, element.id) (a missing sceneSeed
 * counts as 0, in verticalParts, formworkTop and obstacleOf alike). Draw order, fixed per state:
 * - formwork: [top U(2.6, 3.3) only without a slab above], panel thickness U(0.018, 0.030), four face gaps
 *   U(0, 0.010) (+u, -u, +v, -v), panel wrap (p 0.5: the +-v panels run past the corners), soldier width
 *   U(0.05, 0.10), depth U(0.05, 0.10), spacing U(0.3, 0.6), end inset U(0, 0.03), soldier bottom U(0, 0.12) above
 *   the floor, soldier top drop U(0, 0.10), clamp height U(0.04, 0.08), thickness U(0.015, 0.04), spacing U(0.4, 0.7),
 *   first ring U(0.15, 0.35) above the floor, overhang U(0.03, 0.12), clamp wrap (p 0.5). Rings while they end
 *   0.10 m below the top.
 * - starter_bars: count integer(4, 17) for a column, or spacing U(0.15, 0.20) for a wall; bar size U(0.014, 0.025),
 *   cover U(0.03, 0.05), height H0 U(0.5, 1.3); one height jitter U(-0.1, 0.1) per bar (height at least 0.3 m); tie
 *   count integer(0, 4); tie heights U(0.10, max(min height - 0.05, 0.11)), sorted; kicker (p 0.3), height
 *   U(0.05, 0.15).
 * - concrete without a slab above: count integer(8, 17), size U(0.014, 0.025), cover U(0.03, 0.05), length
 *   U(0.6, 1.2), one length jitter U(-0.05, 0.05) per bar. With a slab above: no draw, no parts.
 * - stripping_partial and erection_partial: the formwork draw without its clamp draws (they come last, so the panels
 *   and soldiers are those of the formwork draw). erection_partial's cage comes from a second stream,
 *   mulberry32(seedFor(seedFor(sceneSeed, element.id), 'bars')): count integer(4, 17) for a column or spacing
 *   U(0.15, 0.20) for a wall, bar size U(0.014, 0.025), cover U(0.03, 0.05), tie spacing U(0.4, 0.6).
 * The material-variation draws of sim_render (one g.random() per prism) are left out: they shade, they do not shape.
 * Python's round (half to even) is used where sim_render rounds, so square columns get the same bar split.
 *
 * Starter-bar layouts by role, as the contract names them: role 'column' (IfcColumn) gets the column layout, 4-16
 * bars, whatever its proportions; role 'wall' (IfcWall) gets the wall layout. (A blade column of long / short >= 4
 * would count as a wall under the project's WALL_RATIO, E7 rule 5, but the contract does not say so.)
 *
 * Decisions where the contract is silent (each with its reason)
 * - The wall layout: starter bars stand at the cover on all four faces; along each face the interval count is
 *   ceil(face length / drawn spacing), so the bars are never more than 0.20 m apart, and each short face has at
 *   least its 2 corner bars. Continuity bars above concrete stay 8-16 for every element, as the contract states (it
 *   names the wall layout for starter bars only).
 * - Tie rings wrap the outside of the whole bar cage (sim_render), also for walls.
 * - The formwork top with a slab above is the element's z1, as the contract states, even when z1 runs into the slab.
 * - Default existence (elementExists), used when the page gives no per-element existence: slabs and beams exist when
 *   the floor they carry exists (storey index 0, or slabAbove[index - 1]); columns and walls when their storey is not
 *   'none' (they are drawn by state); stairs and others when their storey is cast: 'concrete', or 'formwork' with a
 *   slab above (rule 5: cast but not yet stripped). Under the new model (model === 2): columns and walls when
 *   stateOfElement is not null; stairs and others (shoring props included) when STAIRS_EXIST holds their storey's
 *   state; slabs and beams as before. On a 'formwork_deck' storey that leaves the page's shoring props out, though
 *   they stand there: the page names them in effective.exists (read by vehicles.js CollisionWorld and clutter.js),
 *   and this default stays as it is.
 * - Warnings name storeys by their scene name in quotes, or "N. kat" (counted from the lowest selected storey) when
 *   a storey has no name.
 */

const TWO32 = 4294967296;

function deepFreeze(o) {
  for (const v of Object.values(o)) if (v && typeof v === 'object') deepFreeze(v);
  return Object.freeze(o);
}

export const STATES = Object.freeze(['concrete', 'formwork', 'starter_bars', 'none']);

/** The parameters of the parts and obstacles (sim_render.py and CONTRACT.md), in metres. */
export const PARAMS = deepFreeze({
  formwork: {
    topNoSlab: [2.6, 3.3], panelT: [0.018, 0.030], faceGap: [0.0, 0.010], wrapP: 0.5,
    soldierW: [0.05, 0.10], soldierD: [0.05, 0.10], soldierEvery: [0.3, 0.6], soldierEndInset: [0.0, 0.03],
    soldierBottom: [0.0, 0.12], soldierTopDrop: [0.0, 0.10],
    clampH: [0.04, 0.08], clampT: [0.015, 0.04], clampEvery: [0.4, 0.7], clampStart: [0.15, 0.35],
    clampOverhang: [0.03, 0.12], clampTopClear: 0.10,
  },
  starter: {
    count: [4, 17], wallSpacing: [0.15, 0.20], size: [0.014, 0.025], cover: [0.03, 0.05], height: [0.5, 1.3],
    heightJitter: 0.1, heightMin: 0.3, ties: [0, 4], tieBar: 0.008, tieLow: 0.10, tieTopClear: 0.05,
    kickerP: 0.3, kickerH: [0.05, 0.15],
  },
  continuity: { count: [8, 17], size: [0.014, 0.025], cover: [0.03, 0.05], length: [0.6, 1.2], lengthJitter: 0.05 },
  cage: { tieEvery: [0.4, 0.6] },   // erection_partial: the starter-bar layout run up to the panel top, with these ties
  obstacle: { formworkGrow: 0.12, starterGrow: 0.05, starterHeight: 1.4 },
});

const MAX_RINGS = 4000;            // guards against absurd element heights
const MAX_WALL_INTERVALS = 4000;   // guards against absurd element lengths

// ------------------------------------------------------------------------------------------------ random numbers

function hashString(s) {
  let h = 0x811c9dc5;                                   // FNV-1a over UTF-16 code units
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Any seed value as an unsigned 32-bit integer: 32-bit integers as they are, strings and other numbers hashed. */
function toU32(x) {
  if (typeof x === 'string') return hashString(x);
  if (typeof x === 'bigint') return Number(BigInt.asUintN(32, x));
  const v = Number(x);
  if (!Number.isFinite(v)) return 0;
  if (Number.isInteger(v) && v >= -0x80000000 && v <= 0xffffffff) return v >>> 0;
  return hashString(String(v));
}

function fmix32(h) {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/** mulberry32: a small, fast 32-bit generator. Returns a function giving floats in [0, 1). */
export function mulberry32(seed) {
  let a = toU32(seed) | 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / TWO32;
  };
}

/** A float in [lo, hi) (numpy's uniform). */
export function uniform(rng, lo, hi) {
  return lo + (hi - lo) * rng();
}

/** An integer in [lo, hiExclusive) (numpy's integers); lo when the range is empty. */
export function integer(rng, lo, hiExclusive) {
  const n = Math.floor(hiExclusive) - Math.floor(lo);
  if (!(n > 0)) return Math.floor(lo);
  return Math.floor(lo) + Math.min(n - 1, Math.floor(rng() * n));
}

/** The stream seed of one element: a stable 32-bit mix of (scene seed, element id). */
export function seedFor(sceneSeed, elementId) {
  const s = fmix32(toU32(sceneSeed) ^ 0x9e3779b9);
  return fmix32((s + Math.imul(toU32(elementId) ^ 0x7f4a7c15, 0x2545f491)) >>> 0);
}

/** Python's round() for floats: halves go to the even neighbour. */
function roundHalfEven(x) {
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return Math.round(x);
}

// ------------------------------------------------------------------------------------------------ state rules

const STATE_WORDS = { concrete: 'beton', formwork: 'kalıp', starter_bars: 'filiz donatısı', none: 'boş' };

function storeyLabel(storeys, k) {
  const s = storeys[k];
  const name = s && typeof s.name === 'string' ? s.name.trim() : '';
  return name ? `"${name}"` : `${k + 1}. kat`;
}

function joinTr(items) {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} ve ${items[items.length - 1]}`;
}

/**
 * The effective states (CONTRACT.md, rules 1-5).
 * storeys: scene.storeys (ascending). requested: one of 'concrete' | 'formwork' | 'starter_bars' | 'none' per storey;
 * a missing entry counts as 'none', an unknown value too (with a warning). slabAboveTop: the slab above the highest
 * standing storey when that storey is 'concrete' or 'formwork' (the top storey, or the storey below the first 'none');
 * undefined or null means the contract's default (true for concrete, false for formwork).
 * Returns {state, slabAbove, floor, warnings}: state[k] effective; slabAbove[k] whether the slab and beams above
 * storey k exist; floor[k] whether the floor slab of storey k exists; warnings in plain Turkish, one per change.
 */
export function resolveStates(storeys, requested, slabAboveTop) {
  const list = Array.isArray(storeys) ? storeys : [];
  const req = Array.isArray(requested) ? requested : [];
  const n = list.length;
  const state = new Array(n);
  const warnings = [];
  for (let k = 0; k < n; k++) {
    const r = req[k];
    if (STATES.includes(r)) {
      state[k] = r;
    } else {
      state[k] = 'none';
      if (r !== undefined && r !== null) {
        warnings.push(`${storeyLabel(list, k)} için seçilen durum tanınmadı, kat boş bırakıldı.`);
      }
    }
  }
  // Rules 2 and 3: above a starter-bar storey or an empty storey nothing stands.
  let cause = -1;
  const forced = [];
  for (let k = 0; k < n; k++) {
    if (cause >= 0) {
      if (state[k] !== 'none') {
        forced.push(k);
        state[k] = 'none';
      }
    } else if (state[k] === 'starter_bars' || state[k] === 'none') {
      cause = k;
    }
  }
  if (forced.length) {
    const who = joinTr(forced.map((k) => storeyLabel(list, k)));
    const below = forced.length === 1 ? 'altındaki' : 'altlarındaki';
    const c = storeyLabel(list, cause);
    warnings.push(state[cause] === 'starter_bars'
      ? `${who} boş bırakıldı: ${below} ${c} ${STATE_WORDS.starter_bars} aşamasında ve filizlerin üstünde döşeme ya da kat olmaz.`
      : `${who} boş bırakıldı: ${below} ${c} boş ve boş bir katın üstünde kat duramaz.`);
  }
  // Rule 4: the slab and beams above storey k.
  let top = -1;
  for (let k = 0; k < n; k++) if (state[k] !== 'none') top = k;
  const slabAbove = new Array(n).fill(false);
  for (let k = 0; k < n; k++) {
    if (k + 1 < n && state[k + 1] !== 'none') {
      slabAbove[k] = true;
    } else if (k === top && (state[k] === 'concrete' || state[k] === 'formwork')) {
      slabAbove[k] = slabAboveTop === undefined || slabAboveTop === null
        ? state[k] === 'concrete'
        : Boolean(slabAboveTop);
    }
  }
  // (when storeys above were forced to 'none' because of these bars, that warning already says it)
  if (top >= 0 && state[top] === 'starter_bars' && slabAboveTop === true && forced.length === 0) {
    warnings.push(`${storeyLabel(list, top)} ${STATE_WORDS.starter_bars} aşamasında olduğu için üstüne döşeme konmadı.`);
  }
  // Rule 1: the lowest storey's floor slab always exists; a higher floor is the slab above the storey below.
  const floor = state.map((_, k) => (k === 0 ? true : slabAbove[k - 1]));
  return { state, slabAbove, floor, warnings };
}

// ------------------------------------------------------------------------------------------------ storey states (model 2)

/**
 * The storey states of the new model (DATAGEN_DESIGN.md §6): one per storey, the slab and beams above it included.
 * The page uses STATES and resolveStates until it moves to these. 'formwork_deck' (1 Dec 2026): the whole storey in
 * formwork before the pour, its columns and walls in formwork and the formwork of the slab and beams above standing
 * on props, no concrete above yet.
 */
export const STOREY_STATES = Object.freeze(['concrete', 'stripping', 'formwork_cast', 'concrete_open', 'formwork_open',
  'formwork_deck', 'erection', 'starter_bars', 'empty']);
/** The states with the slab above the storey cast ('formwork_deck' is not one: its slab is formwork only). */
export const SLAB_CAST = Object.freeze(['concrete', 'stripping', 'formwork_cast']);
/** The states in which the stairs and other elements of the storey exist: concrete, or formwork under a cast slab. */
export const STAIRS_EXIST = Object.freeze(['concrete', 'concrete_open', 'stripping', 'formwork_cast']);
/**
 * The states with the full shoring grid under the slab above: 'formwork_deck' only, the one stage where the slab
 * formwork stands (the whole storey in formwork, before the pour). The user, 1 Dec 2026: "on a storey whose slab
 * above is concrete there must be no shoring props; the props exist to hold the slab formwork" (so not on a stripping
 * or concrete storey), and then, for formwork_cast: "if the slab above is cast and columns stand on it, I would not
 * expect slab formwork on the storey below; no props there is the most logical". The same day the user asked for the
 * stage where the props do stand and confirmed its table ("Doğru, başla"): columns and walls in formwork, slab and
 * beam formwork above with no concrete (ceilingFormwork), the full prop grid under it. History of the list:
 * ['stripping', 'formwork_cast'] until 1 Dec 2026, then ['formwork_cast'] for a few hours, then [] (no state drew
 * slab formwork), now ['formwork_deck']. A simplification the user chose: right after a pour, with only starter bars
 * above, sites usually keep the props for a while; that look is left out.
 */
export const SHORING_STATES = Object.freeze(['formwork_deck']);
/** The page's Turkish name of each storey state, in STOREY_STATES order (§6's table). */
export const STOREY_WORDS = Object.freeze({
  concrete: 'beton', stripping: 'kalıp sökülüyor', formwork_cast: 'kalıp, üstü dökülmüş',
  concrete_open: 'beton, üstü açık', formwork_open: 'kalıp, üstü açık', formwork_deck: 'tüm kat kalıpta',
  erection: 'kalıp kuruluyor', starter_bars: 'filiz', empty: 'boş',
});

const MIXED_STATES = ['stripping', 'erection'];                      // storeys whose columns and walls differ (§7)
const FORMS_UNDER_SLAB = ['stripping', 'formwork_cast'];             // rule 3: formwork standing under a cast slab
const STRIPPED_COLUMNS = ['concrete', 'stripping', 'concrete_open']; // rule 3: columns stripped, wholly or partly

/** The warning for the storeys emptied above `cause`, the first storey whose slab above is not cast. */
function unsupportedWarning(list, forced, cause, causeState) {
  const who = joinTr(forced.map((k) => storeyLabel(list, k)));
  const below = forced.length === 1 ? 'altındaki' : 'altlarındaki';
  const c = storeyLabel(list, cause);
  if (causeState === 'empty') {
    return `${who} boş bırakıldı: ${below} ${c} ${STOREY_WORDS.empty} ve boş bir katın üstünde kat duramaz.`;
  }
  if (causeState === 'starter_bars') {
    return `${who} boş bırakıldı: ${below} ${c} ${STOREY_WORDS.starter_bars} aşamasında ve filizlerin üstünde döşeme `
      + 'ya da kat olmaz.';
  }
  return `${who} boş bırakıldı: ${below} ${c} için seçilen durum "${STOREY_WORDS[causeState]}" ve üst döşemesi `
    + 'dökülmemiş bir katın üstünde kat duramaz.';
}

/**
 * The effective storey states of the new model (§6, rule 1).
 * storeys: scene.storeys (ascending). requested: one STOREY_STATES key per storey; a missing entry counts as 'empty',
 * an unknown key too, with a warning (the old keys 'formwork' and 'none' are unknown here: the page maps them on load).
 * opts.mixed: one entry per storey, the settings of a mixed storey ({share, frontDir, frontSeed, halfShare}) or null.
 * Rule 1 (support): a storey other than 'empty' stands only on a storey whose slab above is cast (SLAB_CAST); storey 0
 * always stands. Above the first storey whose slab above is not cast, every storey is emptied, with one warning
 * naming them all and that storey (resolveStates' wording when it is 'starter_bars' or 'empty'; for its other states
 * the warning quotes the state's Turkish name).
 * Returns {model: 2, state, slabAbove, floor, warnings, mixed}: slabAbove[k] = SLAB_CAST.includes(state[k]);
 * floor[k] = k === 0 || slabAbove[k - 1]; mixed[k] = opts.mixed[k] as given on a 'stripping' or 'erection' storey
 * (null when not given), else null; warnings in plain Turkish, one per change. A combination that
 * isValidCombination accepts (either list) comes back unchanged and without a warning.
 */
export function resolveStoreys(storeys, requested, opts = {}) {
  const list = Array.isArray(storeys) ? storeys : [];
  const req = Array.isArray(requested) ? requested : [];
  const given = opts && Array.isArray(opts.mixed) ? opts.mixed : [];
  const n = list.length;
  const state = new Array(n);
  const warnings = [];
  for (let k = 0; k < n; k++) {
    const r = req[k];
    if (STOREY_STATES.includes(r)) {
      state[k] = r;
    } else {
      state[k] = 'empty';
      if (r !== undefined && r !== null) {
        warnings.push(`${storeyLabel(list, k)} için seçilen durum tanınmadı, kat boş bırakıldı.`);
      }
    }
  }
  // Rule 1: nothing stands above the first storey whose slab above is not cast.
  const cause = state.findIndex((s) => !SLAB_CAST.includes(s));
  const forced = [];
  if (cause >= 0) {
    for (let k = cause + 1; k < n; k++) {
      if (state[k] !== 'empty') {
        forced.push(k);
        state[k] = 'empty';
      }
    }
  }
  if (forced.length) warnings.push(unsupportedWarning(list, forced, cause, state[cause]));
  const slabAbove = state.map((s) => SLAB_CAST.includes(s));
  const floor = slabAbove.map((_, k) => k === 0 || slabAbove[k - 1]);
  const mixed = state.map((s, k) => (MIXED_STATES.includes(s) ? (given[k] ?? null) : null));
  return { model: 2, state, slabAbove, floor, warnings, mixed };
}

/** 'rules' -> false, 'realistic' -> true; any other list name is a mistake in the caller. */
function isRealisticList(list) {
  if (list === 'rules' || list === 'realistic') return list === 'realistic';
  throw new RangeError(`unknown combination list ${JSON.stringify(list)}: use 'rules' or 'realistic'`);
}

/**
 * Whether storey k of seq breaks a rule of §6, judged on the storeys below it only: an unknown key; rule 1 (support);
 * in the realistic list also rule 3 (no stripped columns above formwork standing under a cast slab) and rule 4 (the
 * lowest storey and a storey on a cast slab are not 'empty'; the top storey of the range may carry nothing).
 */
function breaksAt(seq, k, realistic) {
  const s = seq[k];
  if (!STOREY_STATES.includes(s)) return true;
  if (k > 0 && s !== 'empty' && !SLAB_CAST.includes(seq[k - 1])) return true;          // rule 1
  if (!realistic) return false;
  if (STRIPPED_COLUMNS.includes(s)) {                                                   // rule 3
    for (let j = 0; j < k; j++) if (FORMS_UNDER_SLAB.includes(seq[j])) return true;
  }
  return s === 'empty' && (k === 0 || SLAB_CAST.includes(seq[k - 1]));                 // rule 4
}

/**
 * Whether a combination (one STOREY_STATES key per chosen storey, bottom to top) is in a list of §6: 'rules' is rule 1
 * and not all 'empty'; 'realistic' adds rules 3 and 4. A non-array, an unknown key and an empty combination are not
 * valid; an unknown list name throws a RangeError.
 */
export function isValidCombination(seq, list) {
  const realistic = isRealisticList(list);
  if (!Array.isArray(seq)) return false;
  for (let k = 0; k < seq.length; k++) if (breaksAt(seq, k, realistic)) return false;
  return seq.some((s) => s !== 'empty');
}

/**
 * Every valid combination of n chosen storeys in a list ('rules' or 'realistic'), in lexicographic STOREY_STATES order
 * (storey 0 first). The walk tries the states in that order storey by storey, leaves a branch at the first storey that
 * breaks a rule (the rules look down only, so no valid combination is lost), and filters the full combinations with
 * isValidCombination. n = 0 gives none; n must be a whole number. 'rules' holds 4 (3^n - 1) combinations
 * (n = 4: 320, n = 6: 2912), 'realistic' 4n^2 + 3n + 1 for n >= 1 (n = 1..6: 8, 23, 46, 77, 116, 163). (With the
 * eight states before 'formwork_deck', 1 Dec 2026: 7 (3^n - 1) / 2 and 3n^2 + 3n + 1.)
 */
export function enumerateCombinations(n, list) {
  const realistic = isRealisticList(list);
  if (!Number.isInteger(n) || n < 0) throw new RangeError(`the storey count must be a whole number >= 0, not ${n}`);
  const out = [];
  const seq = new Array(n);
  const walk = (k) => {
    if (k === n) {
      if (isValidCombination(seq, list)) out.push(seq.slice());
      return;
    }
    for (const s of STOREY_STATES) {
      seq[k] = s;
      if (!breaksAt(seq, k, realistic)) walk(k + 1);
    }
  };
  walk(0);
  return out;
}

// ------------------------------------------------------------------------------------------------ element states (model 2)

/** The states of one column or wall (§7): three full states and the two half states of a mixed storey's front. */
export const ELEMENT_STATES = Object.freeze(['concrete', 'formwork', 'starter_bars', 'stripping_partial',
  'erection_partial']);
/** The page's Turkish name of each element state, in ELEMENT_STATES order. */
export const ELEMENT_WORDS = Object.freeze({
  concrete: 'beton', formwork: 'kalıp', starter_bars: 'filiz', stripping_partial: 'kalıbı kısmen sökülmüş',
  erection_partial: 'kalıbı kısmen kurulmuş',
});
/** The four side faces of a column or wall in its own frame: at u = +a and -a (its ends), at v = +b and -b. */
export const FACES = Object.freeze(['+u', '-u', '+v', '-v']);

/** The element state of a column or wall on a storey that is not mixed (§6's table); 'empty' and unknown: none. */
const ELEMENT_OF_STOREY = new Map([['concrete', 'concrete'], ['concrete_open', 'concrete'],
  ['formwork_cast', 'formwork'], ['formwork_open', 'formwork'], ['formwork_deck', 'formwork'],
  ['starter_bars', 'starter_bars']]);
/** Per mixed storey state: its [advanced, not yet advanced, half] element states. */
const MIXED_ELEMENT = new Map([['stripping', ['concrete', 'formwork', 'stripping_partial']],
  ['erection', ['formwork', 'starter_bars', 'erection_partial']]]);
const HALF_STATES = ['stripping_partial', 'erection_partial'];

/** x as a finite number; the fallback when x is missing (undefined or null) or not a finite number. */
function numberOr(x, fallback) {
  const v = x === undefined || x === null ? NaN : Number(x);
  return Number.isFinite(v) ? v : fallback;
}

const clip01 = (x) => Math.min(1, Math.max(0, x));

/** Element ids in a fixed order: numbers by value, anything else by its string. */
function compareIds(p, q) {
  if (typeof p === 'number' && typeof q === 'number') return p - q;
  const a = String(p);
  const b = String(q);
  return a < b ? -1 : a > b ? 1 : 0;
}

/** The open faces of a half-state element: count integer(1, 4), then a Fisher-Yates shuffle of FACES; FACES order. */
function drawOpenFaces(sceneSeed, id) {
  const rng = mulberry32(seedFor(seedFor(sceneSeed, id), 'faces'));
  const count = integer(rng, 1, 4);
  const order = FACES.slice();
  for (let i = order.length - 1; i > 0; i--) {
    const j = integer(rng, 0, i + 1);
    const t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  const open = order.slice(0, count);
  return FACES.filter((x) => open.includes(x));
}

/**
 * The element states of a mixed storey (§2 and §7; the rule is in the header, "Element states").
 * elements: scene.elements (only the columns and walls with storey === storeyIndex count); kind: the storey's state,
 * 'stripping' or 'erection' (anything else throws a TypeError); opts: {share, frontDir (radians), frontSeed,
 * halfShare = 0.15, jitter = 0.1, sceneSeed}. Returns a Map of element id -> {state, openFaces}, in rank order;
 * openFaces is [] except on the half states.
 */
export function assignMixed(elements, storeyIndex, kind, opts = {}) {
  const roles = MIXED_ELEMENT.get(kind);
  if (!roles) {
    throw new TypeError(`assignMixed: the storey state must be 'stripping' or 'erection', not ${JSON.stringify(kind)}`);
  }
  const [ahead, behind, half] = roles;
  const { share, frontDir, frontSeed, halfShare = 0.15, jitter = 0.1, sceneSeed } = opts || {};
  const dir = numberOr(frontDir, 0);
  const dx = Math.cos(dir);
  const dy = Math.sin(dir);
  const list = [];
  for (const e of Array.isArray(elements) ? elements : []) {
    if (!isVertical(e) || e.storey !== storeyIndex) continue;
    const f = frameOf(e);
    if (f) list.push({ id: e.id, at: f.cx * dx + f.cy * dy, key: 0 });
  }
  const out = new Map();
  const N = list.length;
  if (N === 0) return out;
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of list) {
    lo = Math.min(lo, x.at);
    hi = Math.max(hi, x.at);
  }
  const amp = numberOr(jitter, 0.1) * (hi - lo);
  const stream = seedFor(frontSeed, storeyIndex);
  for (const x of list) x.key = x.at + amp * uniform(mulberry32(seedFor(stream, x.id)), -1, 1);
  list.sort((p, q) => p.key - q.key || compareIds(p.id, q.id));
  const m = Math.round(clip01(numberOr(share, 0)) * N);
  const h = m === 0 || m === N ? 0 : Math.round(clip01(numberOr(halfShare, 0.15)) * N);
  const h0 = Math.max(0, m - Math.ceil(h / 2));
  const h1 = Math.min(N, m + Math.floor(h / 2));
  list.forEach((x, r) => {
    if (r >= h0 && r < h1) out.set(x.id, { state: half, openFaces: drawOpenFaces(sceneSeed, x.id) });
    else out.set(x.id, { state: r < m ? ahead : behind, openFaces: [] });
  });
  return out;
}

/**
 * The element override (TWIN_DESIGN.md 8.3): effective.override, a Map of element id -> {state, openFaces} that
 * overrideMap builds, names a column's or wall's state whatever the key of its storey. Returns the element's entry,
 * or null when there is no override or it does not name the element. An entry whose state is not one of
 * ELEMENT_STATES throws: a wrong entry is never read as "no override".
 */
function overrideOf(element, effective) {
  const map = effective.override;
  if (!(map instanceof Map) || !map.has(element.id)) return null;
  const own = map.get(element.id);
  if (!own || !ELEMENT_STATES.includes(own.state)) throw new Error(`geçersiz durum: ${own ? own.state : own}`);
  return own;
}

/**
 * The override Map of a replay (TWIN_PLAN.md Task 4): entries [{id, state, open_faces}] (a replay table's
 * states.elements; openFaces is read too) -> Map of id -> {state, openFaces}, in the entries' order; openFaces in
 * FACES order, [] except on the two half states. elements: scene.elements. Nothing is defaulted silently:
 * - an id that is no column or wall of elements: Error('bilinmeyen eleman: <id>');
 * - a state that is not one of ELEMENT_STATES: Error('geçersiz durum: <state>');
 * - an id named twice: Error('yinelenen eleman: <id>');
 * - open faces that are not 1 to 3 distinct FACES on a half state, or any on a full state:
 *   Error('geçersiz açık yüzler: <id>').
 * The one rule: a half state whose open faces are null (not given) gets the faces the generator draws for that
 * element, drawOpenFaces(sceneSeed, id), as assignMixed gives them.
 */
export function overrideMap(elements, entries, sceneSeed) {
  if (entries !== undefined && entries !== null && !Array.isArray(entries)) throw new TypeError('overrideMap: entries must be a list');
  const known = new Set();
  for (const e of Array.isArray(elements) ? elements : []) if (isVertical(e)) known.add(e.id);
  const out = new Map();
  for (const entry of entries || []) {
    const id = entry && typeof entry === 'object' ? entry.id : undefined;
    if (!known.has(id)) throw new Error(`bilinmeyen eleman: ${id}`);
    if (!ELEMENT_STATES.includes(entry.state)) throw new Error(`geçersiz durum: ${entry.state}`);
    if (out.has(id)) throw new Error(`yinelenen eleman: ${id}`);
    const given = entry.open_faces !== undefined ? entry.open_faces : entry.openFaces;
    const half = HALF_STATES.includes(entry.state);
    let openFaces = [];
    if (given === undefined || given === null) {
      if (half) openFaces = drawOpenFaces(sceneSeed, id);
    } else {
      const ok = Array.isArray(given) && given.every((x) => FACES.includes(x)) && new Set(given).size === given.length
        && (half ? given.length >= 1 && given.length <= 3 : given.length === 0);
      if (!ok) throw new Error(`geçersiz açık yüzler: ${id}`);
      openFaces = FACES.filter((x) => given.includes(x));
    }
    out.set(id, { state: entry.state, openFaces });
  }
  return out;
}

/**
 * The construction state of a column or wall (one of ELEMENT_STATES), or null when it does not stand: the state
 * effective.override gives it (see overrideOf), else its own on a mixed storey of a model-2 effective object, else
 * its storey's (see "Element states" in the header). Any other role gives null.
 */
export function stateOfElement(element, effective) {
  if (!isVertical(element) || !effective || typeof effective !== 'object') return null;
  const forced = overrideOf(element, effective);
  if (forced) return forced.state;
  const s = Number(element.storey);
  const st = Number.isInteger(s) && Array.isArray(effective.state) ? effective.state[s] : undefined;
  if (effective.model !== 2) return st === 'concrete' || st === 'formwork' || st === 'starter_bars' ? st : null;
  const roles = MIXED_ELEMENT.get(st);
  if (!roles) return ELEMENT_OF_STOREY.get(st) ?? null;
  const own = effective.element instanceof Map ? effective.element.get(element.id) : undefined;
  return own && ELEMENT_STATES.includes(own.state) ? own.state : roles[1];
}

/** The open faces of a column or wall in a half state, in FACES order (a new array); [] in any other state. */
export function openFacesOf(element, effective) {
  if (!HALF_STATES.includes(stateOfElement(element, effective))) return [];
  const forced = overrideOf(element, effective);
  if (forced) {                                      // an overridden half state must say its faces (overrideMap does)
    if (!Array.isArray(forced.openFaces) || !forced.openFaces.some((x) => FACES.includes(x))) {
      throw new Error(`açık yüzleri olmayan yarım durum: ${element.id}`);
    }
    return FACES.filter((x) => forced.openFaces.includes(x));
  }
  const own = effective.element.get(element.id);     // a half state comes only from the element Map
  const faces = Array.isArray(own.openFaces) ? own.openFaces : [];
  return FACES.filter((x) => faces.includes(x));
}

export function isVertical(element) {
  return Boolean(element) && (element.role === 'column' || element.role === 'wall');
}

/**
 * Default existence of an element under the effective states (see the header). effective: resolveStates' output, or
 * a model-2 effective object (resolveStoreys' output with its element Map).
 */
export function elementExists(element, effective) {
  if (!element || !effective) return false;
  const s = Number(element.storey);
  const st = Array.isArray(effective.state) ? effective.state : [];
  const sa = Array.isArray(effective.slabAbove) ? effective.slabAbove : [];
  if (element.role === 'slab' || element.role === 'beam') {
    if (!Number.isInteger(s) || s <= 0) return true;
    return Boolean(sa[s - 1]);
  }
  if (effective.model === 2) {
    if (isVertical(element)) return stateOfElement(element, effective) !== null;
    return STAIRS_EXIST.includes(st[s]);
  }
  const state = st[s];
  if (isVertical(element)) return state === 'concrete' || state === 'formwork' || state === 'starter_bars';
  return state === 'concrete' || (state === 'formwork' && Boolean(sa[s]));
}

// ------------------------------------------------------------------------------------------------ the ceiling formwork

/**
 * The plywood of the ceiling formwork (metres): its thickness; the side forms' gap to the beam; and the lift of its
 * top face above the slab's or beam's z0, so that the page's props, whose head plates end at that z0, end inside the
 * plywood and do not show through its top (seen from above, lead's check of 1 Dec 2026).
 */
const DECK = Object.freeze({ ply: 0.021, gap: 0.003, lift: 0.005 });

/**
 * Whether the slab above storey k stands, cast or as its formwork (a SHORING_STATES storey: 'formwork_deck').
 * For the formwork geometry of the storey's columns and walls (the hasSlabAbove argument of verticalParts,
 * formworkTop and obstacleOf: their forms run to z1 under the slab formwork too) and for clutter's ceiling. Never for
 * floor existence, elementExists or the stairs: nothing stands on formwork (effective.slabAbove and .floor say that).
 */
export function ceilingAbove(effective, k) {
  if (!effective || typeof effective !== 'object') return false;
  const sa = Array.isArray(effective.slabAbove) ? effective.slabAbove : [];
  const st = Array.isArray(effective.state) ? effective.state : [];
  return Boolean(sa[k]) || SHORING_STATES.includes(st[k]);
}

function inRingEvenOdd(x, y, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

const isRing = (r) => Array.isArray(r) && r.length >= 3;

/**
 * The formwork of the slabs and beams above storey k while that storey is a SHORING_STATES one ('formwork_deck'):
 * {plates, boxes}, see "The ceiling formwork" in the header. Pure: nothing is drawn and no input is changed; the
 * storey-(k + 1) elements are read whether they exist or not (in this state none does). storeys is not read today
 * (every height comes from the elements); it is part of the signature for the callers' symmetry with verticalParts.
 */
export function ceilingFormwork(elements, storeys, k, effective) {
  const out = { plates: [], boxes: [] };
  const st = effective && typeof effective === 'object' && Array.isArray(effective.state) ? effective.state[k] : undefined;
  if (!SHORING_STATES.includes(st) || !Array.isArray(elements)) return out;
  const above = elements.filter((e) => e && typeof e === 'object' && Number(e.storey) === k + 1);
  const slabs = above.filter((e) => e.role === 'slab' && isRing(e.footprint) && Number.isFinite(Number(e.z0)));
  const covers = (s, x, y) => inRingEvenOdd(x, y, s.footprint)
    && !(Array.isArray(s.holes) ? s.holes : []).some((h) => isRing(h) && inRingEvenOdd(x, y, h));
  const T = DECK.ply;
  const G = DECK.gap;
  const L = DECK.lift;
  for (const e of above) {
    if (e.role === 'slab') {
      if (!slabs.includes(e)) continue;
      const z1 = Number(e.z0) + L;
      out.plates.push({ id: e.id, role: 'slab', ring: e.footprint, holes: Array.isArray(e.holes) ? e.holes : [],
        z0: z1 - T, z1 });
      continue;
    }
    if (e.role !== 'beam') continue;
    const f = frameOf(e);
    const bz0 = Number(e.z0);
    const bz1 = Number(e.z1);
    if (!f || !Number.isFinite(bz0) || !Number.isFinite(bz1)) continue;
    const over = slabs.filter((s) => covers(s, f.cx, f.cy)).map((s) => Number(s.z0));
    // under a slab the side forms end at its plate's underside (the plate lies on them): were they to end at the
    // plate's top, the two top faces would share a plane and tie in depth seen from above (review, 1 Dec 2026)
    const sideTop = over.length ? Math.min(...over) + L - T : bz1 - G;
    const grow = G + T;                                 // the plywood's outer face in plan
    const zb = bz0 + L - T;                             // the bottom's underside: its top face lies L above z0
    const box = (part, lv, sy, z0, z1) => {
      if (!(z1 > z0)) return;
      const [cx, cy] = toWorld(f, 0, lv);
      out.boxes.push({ id: e.id, role: 'beam', part, cx, cy, cz: 0.5 * (z0 + z1), sx: 2 * (f.a + grow), sy, sz: z1 - z0,
        yaw: f.yaw });
    };
    box('deck_beam_bottom', 0, 2 * (f.b + grow), zb, bz0 + L);
    box('deck_beam_side', f.b + G + 0.5 * T, T, zb, sideTop);
    box('deck_beam_side', -(f.b + G + 0.5 * T), T, zb, sideTop);
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ element frame

function frameOf(element) {
  const o = element && element.obb;
  if (!o || typeof o !== 'object') return null;
  let ux = Number(o.ux);
  let uy = Number(o.uy);
  let a = Math.abs(Number(o.a));
  let b = Math.abs(Number(o.b));
  const cx = Number(o.cx);
  const cy = Number(o.cy);
  if (![ux, uy, a, b, cx, cy].every(Number.isFinite)) return null;
  const L = Math.hypot(ux, uy);
  if (L > 1e-12) {
    ux /= L;
    uy /= L;
  } else {
    ux = 1;
    uy = 0;
  }
  if (b > a) {                                          // keep u along the long side
    const t = ux;
    ux = -uy;
    uy = t;
    const s = a;
    a = b;
    b = s;
  }
  return { cx, cy, ux, uy, a, b, yaw: Math.atan2(uy, ux) };
}

/** Whether an element gets the wall layout of starter bars: role 'wall' (the contract names the layouts by role). */
export function isWallLike(element) {
  return Boolean(element) && element.role === 'wall';
}

function baseOf(storey, element) {
  const ft = Number(storey && storey.floor_top);
  if (Number.isFinite(ft)) return ft;
  const z0 = Number(element && element.z0);
  return Number.isFinite(z0) ? z0 : 0;
}

function toWorld(f, lu, lv) {
  return [f.cx + lu * f.ux - lv * f.uy, f.cy + lu * f.uy + lv * f.ux];
}

/** A rectangle (u0, u1, v0, v1) of the element frame from z0 to z1 as a box (sim_render's _quads); face: its side. */
function pushRect(boxes, f, r, z0, z1, part, face) {
  const [u0, u1, v0, v1] = r;
  if (!(z1 > z0) || !(u1 > u0) || !(v1 > v0)) return false;
  const [cx, cy] = toWorld(f, 0.5 * (u0 + u1), 0.5 * (v0 + v1));
  const box = { cx, cy, cz: 0.5 * (z0 + z1), sx: u1 - u0, sy: v1 - v0, sz: z1 - z0, yaw: f.yaw, part };
  if (face) box.face = face;
  boxes.push(box);
  return true;
}

function pushBar(bars, f, lu, lv, z0, z1, size) {
  if (!(z1 > z0)) return;
  const [x, y] = toWorld(f, lu, lv);
  bars.push({ x, y, z0, z1, size, yaw: f.yaw });
}

// ------------------------------------------------------------------------------------------------ bar layouts

/**
 * sim_render's _bar_layout: n bar centres [u, v] in the element frame; 4 corner bars at the cover, the rest per side
 * in proportion to the side length (opposite sides differ by at most one), evenly spaced between the corners.
 */
export function barLayout(A, B, n, cover, size) {
  const a = Math.max(A - cover - size / 2, 0.5 * size);
  const b = Math.max(B - cover - size / 2, 0.5 * size);
  const pts = [[-a, -b], [a, -b], [a, b], [-a, b]];
  const r = n - 4;
  const ku = roundHalfEven((r * a) / (a + b));
  const kv = r - ku;
  for (const [side, k] of [[-b, ku - Math.floor(ku / 2)], [b, Math.floor(ku / 2)]]) {
    for (let m = 1; m <= k; m++) pts.push([-a + (2 * a * m) / (k + 1), side]);
  }
  for (const [side, k] of [[a, kv - Math.floor(kv / 2)], [-a, Math.floor(kv / 2)]]) {
    for (let m = 1; m <= k; m++) pts.push([side, -b + (2 * b * m) / (k + 1)]);
  }
  return pts.slice(0, Math.max(0, n));
}

function intervals(len, spacing) {
  return Math.min(MAX_WALL_INTERVALS, Math.max(1, Math.ceil(len / spacing - 1e-9)));
}

/**
 * Wall starter bars: bar centres [u, v] at the cover on all four faces, never more than `spacing` apart along a
 * face; the 4 corners are always bars, so each short face has at least 2.
 */
export function wallBarLayout(A, B, spacing, cover, size) {
  const a = Math.max(A - cover - size / 2, 0.5 * size);
  const b = Math.max(B - cover - size / 2, 0.5 * size);
  const nu = intervals(2 * a, spacing);
  const nv = intervals(2 * b, spacing);
  const pts = [];
  for (let i = 0; i <= nu; i++) {
    const u = -a + (2 * a * i) / nu;
    pts.push([u, -b], [u, b]);
  }
  for (let j = 1; j < nv; j++) {
    const v = -b + (2 * b * j) / nv;
    pts.push([a, v], [-a, v]);
  }
  return pts;
}

// ------------------------------------------------------------------------------------------------ stage parts

function concreteParts(f, z1, hasSlabAbove, rng) {
  const top = z1;
  if (hasSlabAbove) return { boxes: [], bars: [], top, info: { state: 'concrete', top, bars: 0 } };
  const C = PARAMS.continuity;
  const n = integer(rng, C.count[0], C.count[1]);
  const size = uniform(rng, C.size[0], C.size[1]);
  const cover = uniform(rng, C.cover[0], C.cover[1]);
  const L0 = uniform(rng, C.length[0], C.length[1]);
  const L = [];
  for (let i = 0; i < n; i++) L.push(L0 + uniform(rng, -C.lengthJitter, C.lengthJitter));
  const pts = barLayout(f.a, f.b, n, cover, size);
  const bars = [];
  pts.forEach((p, i) => pushBar(bars, f, p[0], p[1], top, top + L[i], size));
  return { boxes: [], bars, top, info: { state: 'concrete', top, bars: bars.length, barSize: size, cover, barLen: L0 } };
}

/**
 * The formwork of a column or wall. open: the open faces of a half state (an array of FACES), or null for the full
 * formwork. A half state keeps the panels and soldiers of the closed faces and has no clamp rings; the clamp draws
 * come last, so leaving them out changes nothing before them.
 */
function formworkParts(f, base, z1, hasSlabAbove, rng, open = null) {
  const P = PARAMS.formwork;
  const A = f.a;
  const B = f.b;
  const shut = (face) => !open || !open.includes(face);
  const top = hasSlabAbove ? z1 : Math.min(z1, base + uniform(rng, P.topNoSlab[0], P.topNoSlab[1]));
  const th = uniform(rng, P.panelT[0], P.panelT[1]);
  const gup = uniform(rng, P.faceGap[0], P.faceGap[1]);
  const gum = uniform(rng, P.faceGap[0], P.faceGap[1]);
  const gvp = uniform(rng, P.faceGap[0], P.faceGap[1]);
  const gvm = uniform(rng, P.faceGap[0], P.faceGap[1]);
  const wrapV = rng() < P.wrapP;
  const uip = A + gup, uim = A + gum, vip = B + gvp, vim = B + gvm;       // inner panel faces
  const uop = uip + th, uom = uim + th, vop = vip + th, vom = vim + th;   // outer panel faces
  const vt = wrapV ? [-uom, uop] : [-uim, uip];                           // u range of the +-v panels
  const ut = wrapV ? [-vim, vip] : [-vom, vop];                           // v range of the +-u panels
  const boxes = [];
  for (const [r, face] of [[[vt[0], vt[1], vip, vop], '+v'], [[vt[0], vt[1], -vom, -vim], '-v'],
    [[uip, uop, ut[0], ut[1]], '+u'], [[-uom, -uim, ut[0], ut[1]], '-u']]) {
    if (shut(face)) pushRect(boxes, f, r, base, top, 'panel', face);
  }
  // soldiers on the four outer faces
  const ws = uniform(rng, P.soldierW[0], P.soldierW[1]);
  const ds = uniform(rng, P.soldierD[0], P.soldierD[1]);
  const sp = uniform(rng, P.soldierEvery[0], P.soldierEvery[1]);
  const m = uniform(rng, P.soldierEndInset[0], P.soldierEndInset[1]);
  const zs0 = base + uniform(rng, P.soldierBottom[0], P.soldierBottom[1]);
  const zs1 = top - uniform(rng, P.soldierTopDrop[0], P.soldierTopDrop[1]);
  let soldiers = 0;
  for (const [t, o, sign, alongU, face] of [[vt, vop, 1, true, '+v'], [vt, vom, -1, true, '-v'],
    [ut, uop, 1, false, '+u'], [ut, uom, -1, false, '-u']]) {
    if (!shut(face)) continue;
    const usable = (t[1] - t[0]) - 2 * m - ws;
    const k = usable <= 0 ? 1 : 1 + roundHalfEven(usable / sp);
    const n0 = sign > 0 ? o : -o - ds;
    const n1 = sign > 0 ? o + ds : -o;
    for (let i = 0; i < k; i++) {
      const c = k === 1 ? 0.5 * (t[0] + t[1]) : t[0] + m + ws / 2 + (i * usable) / (k - 1);
      const r = alongU ? [c - ws / 2, c + ws / 2, n0, n1] : [n0, n1, c - ws / 2, c + ws / 2];
      if (pushRect(boxes, f, r, zs0, zs1, 'soldier', face)) soldiers++;
    }
  }
  const info = { state: 'formwork', top, panelT: th, wrapPanels: wrapV, soldierW: ws, soldierD: ds, soldierEvery: sp,
    soldiers };
  if (open) return { boxes, bars: [], top, info };      // a half state: the clamps come off first and go on last
  // clamp rings around the soldiers
  const hc = uniform(rng, P.clampH[0], P.clampH[1]);
  const tc = uniform(rng, P.clampT[0], P.clampT[1]);
  const sc = uniform(rng, P.clampEvery[0], P.clampEvery[1]);
  let zc = base + uniform(rng, P.clampStart[0], P.clampStart[1]);
  const ov = uniform(rng, P.clampOverhang[0], P.clampOverhang[1]);
  const wrapC = rng() < P.wrapP;
  const sup = uop + ds, sum = uom + ds, svp = vop + ds, svm = vom + ds;   // outer soldier faces
  const ring = wrapC
    ? [[-(sum + tc + ov), sup + tc + ov, svp, svp + tc], [-(sum + tc + ov), sup + tc + ov, -svm - tc, -svm],
      [sup, sup + tc, -svm, svp], [-sum - tc, -sum, -svm, svp]]
    : [[sup, sup + tc, -(svm + tc + ov), svp + tc + ov], [-sum - tc, -sum, -(svm + tc + ov), svp + tc + ov],
      [-sum, sup, svp, svp + tc], [-sum, sup, -svm - tc, -svm]];
  let rings = 0;
  while (zc + hc <= top - P.clampTopClear && rings < MAX_RINGS) {
    for (const r of ring) pushRect(boxes, f, r, zc, zc + hc, 'clamp');
    zc += sc;
    rings++;
  }
  return {
    boxes, bars: [], top,
    info: { ...info, clampH: hc, clampT: tc, clampEvery: sc, clampOverhang: ov, wrapClamps: wrapC, rings },
  };
}

/** The 4 members of a tie ring (sim_render _stage_starter): 8 mm bars with their inner faces on the outermost bars. */
function tieRing(pts, size) {
  let a = 0;
  let b = 0;
  for (const p of pts) {
    a = Math.max(a, Math.abs(p[0]));
    b = Math.max(b, Math.abs(p[1]));
  }
  a += size / 2;
  b += size / 2;
  const tb = PARAMS.starter.tieBar;
  return [[-(a + tb), a + tb, b, b + tb], [-(a + tb), a + tb, -b - tb, -b], [a, a + tb, -b, b], [-a - tb, -a, -b, b]];
}

function starterParts(f, base, wall, rng) {
  const S = PARAMS.starter;
  const first = wall ? uniform(rng, S.wallSpacing[0], S.wallSpacing[1]) : integer(rng, S.count[0], S.count[1]);
  const size = uniform(rng, S.size[0], S.size[1]);
  const cover = uniform(rng, S.cover[0], S.cover[1]);
  const H0 = uniform(rng, S.height[0], S.height[1]);
  const pts = wall ? wallBarLayout(f.a, f.b, first, cover, size) : barLayout(f.a, f.b, first, cover, size);
  const Hs = pts.map(() => Math.max(H0 + uniform(rng, -S.heightJitter, S.heightJitter), S.heightMin));
  let hMin = Infinity;
  let hMax = -Infinity;
  for (const h of Hs) {
    hMin = Math.min(hMin, h);
    hMax = Math.max(hMax, h);
  }
  const bars = [];
  pts.forEach((p, i) => pushBar(bars, f, p[0], p[1], base, base + Hs[i], size));
  // ties: 8 mm rings around the outside of the bar cage
  const nt = integer(rng, S.ties[0], S.ties[1]);
  const hi = Math.max(hMin - S.tieTopClear, S.tieLow + 0.01);
  const zt = [];
  for (let i = 0; i < nt; i++) zt.push(uniform(rng, S.tieLow, hi));
  zt.sort((p, q) => p - q);
  const tb = S.tieBar;
  const ring = tieRing(pts, size);
  const boxes = [];
  for (const z of zt) for (const r of ring) pushRect(boxes, f, r, base + z - tb / 2, base + z + tb / 2, 'tie');
  let kick = 0;
  if (rng() < S.kickerP) {
    kick = uniform(rng, S.kickerH[0], S.kickerH[1]);
    pushRect(boxes, f, [-f.a, f.a, -f.b, f.b], base, base + kick, 'kicker');
  }
  const top = pts.length ? base + hMax : base;
  return {
    boxes, bars, top,
    info: { state: 'starter_bars', top, bars: bars.length, barSize: size, cover, barH: H0, ties: nt, tieZ: zt,
      kicker: kick, wall, spacing: wall ? first : null },
  };
}

/**
 * The bar cage of a half-erected element (erection_partial): the starter-bar layout (count or wall spacing, size and
 * cover drawn as starterParts draws them) with every bar from base to top, tie rings every U(0.4, 0.6) m from 0.10 m
 * above the base to 0.05 m below the top, and no kicker. rng: the element's 'bars' stream.
 */
function cageParts(f, base, top, wall, rng) {
  const S = PARAMS.starter;
  const first = wall ? uniform(rng, S.wallSpacing[0], S.wallSpacing[1]) : integer(rng, S.count[0], S.count[1]);
  const size = uniform(rng, S.size[0], S.size[1]);
  const cover = uniform(rng, S.cover[0], S.cover[1]);
  const every = uniform(rng, PARAMS.cage.tieEvery[0], PARAMS.cage.tieEvery[1]);
  const pts = wall ? wallBarLayout(f.a, f.b, first, cover, size) : barLayout(f.a, f.b, first, cover, size);
  const bars = [];
  for (const p of pts) pushBar(bars, f, p[0], p[1], base, top, size);
  const zt = [];
  for (let i = 0; i < MAX_RINGS; i++) {
    const z = S.tieLow + i * every;
    if (base + z > top - S.tieTopClear) break;
    zt.push(z);
  }
  const tb = S.tieBar;
  const ring = tieRing(pts, size);
  const boxes = [];
  for (const z of zt) for (const r of ring) pushRect(boxes, f, r, base + z - tb / 2, base + z + tb / 2, 'tie');
  return {
    boxes, bars,
    info: { bars: bars.length, barSize: size, cover, wall, spacing: wall ? first : null, tieEvery: every,
      ties: zt.length, tieZ: zt },
  };
}

/**
 * The procedural parts of a vertical element (column or wall) in a construction state.
 * element: a scene element; storey: its storey object (floor_top is the base); state: its element state (one of
 * ELEMENT_STATES; 'none' and any other value give nothing); hasSlabAbove: whether the slab above its storey exists;
 * sceneSeed: the scene's seed (any number or string); opts.openFaces: the open faces of a half state (FACES).
 * concrete with a slab above -> no parts (the IFC mesh is the body); concrete without -> 8-16 continuity bars above
 * z1; formwork -> panels, soldiers, clamp rings; starter_bars -> bars, ties, maybe a kicker; stripping_partial -> the
 * formwork's panels and soldiers on the closed faces; erection_partial -> those and the bar cage up to the panel top;
 * none -> nothing.
 */
export function verticalParts(element, storey, state, hasSlabAbove, sceneSeed, opts = { openFaces: [] }) {
  const nothing = { boxes: [], bars: [], top: null };
  if (!isVertical(element) || !ELEMENT_STATES.includes(state)) return nothing;
  const f = frameOf(element);
  const z1 = Number(element.z1);
  if (!f || !Number.isFinite(z1)) return nothing;
  const rng = mulberry32(seedFor(sceneSeed, element.id));
  if (state === 'concrete') return concreteParts(f, z1, Boolean(hasSlabAbove), rng);
  const base = baseOf(storey, element);
  if (state === 'formwork') return formworkParts(f, base, z1, Boolean(hasSlabAbove), rng);
  if (state === 'starter_bars') return starterParts(f, base, isWallLike(element), rng);
  // the half states: the formwork draw on the closed faces, without its clamp rings
  const given = opts && Array.isArray(opts.openFaces) ? opts.openFaces : [];
  const open = FACES.filter((x) => given.includes(x));
  const p = formworkParts(f, base, z1, Boolean(hasSlabAbove), rng, open);
  p.info.state = state;
  p.info.openFaces = open;
  if (state === 'erection_partial') {
    const cage = cageParts(f, base, p.top, isWallLike(element),
      mulberry32(seedFor(seedFor(sceneSeed, element.id), 'bars')));
    for (const b of cage.boxes) p.boxes.push(b);
    p.bars = cage.bars;
    Object.assign(p.info, cage.info);
  }
  return p;
}

/**
 * The formwork top of a vertical element: z1 with a slab above, else min(z1, floor_top + U(2.6, 3.3)) drawn exactly
 * as verticalParts draws it for the same sceneSeed (the first draw of its stream; a missing sceneSeed counts as 0
 * in both).
 */
export function formworkTop(element, storey, hasSlabAbove, sceneSeed) {
  const z1 = Number(element && element.z1);
  if (!Number.isFinite(z1)) return NaN;
  if (hasSlabAbove) return z1;
  const base = baseOf(storey, element);
  const T = PARAMS.formwork.topNoSlab;
  return Math.min(z1, base + uniform(mulberry32(seedFor(sceneSeed, element.id)), T[0], T[1]));
}

function prism(f, grow, z0, z1) {
  if (!(Number.isFinite(z0) && Number.isFinite(z1) && z1 > z0)) return null;
  return { obb: { cx: f.cx, cy: f.cy, ux: f.ux, uy: f.uy, a: f.a + grow, b: f.b + grow }, z0, z1 };
}

/**
 * The collision prism {obb, z0, z1} of an element, or null (CONTRACT.md, Collisions).
 * Columns and walls by element state: concrete -> the obb from z0 to z1; formwork and the half states
 * (stripping_partial, erection_partial) -> the obb grown by 0.12 m from floor_top to the formwork top; starter_bars ->
 * the obb grown by 0.05 m from floor_top to floor_top + 1.4 m; none and any other value -> null.
 * Beams, stairs and others -> their obb prism from z0 to z1 whatever the state (the caller decides whether they
 * exist); slabs -> null (they collide as polygons). The returned obb is normalised (unit u, a >= b).
 * sceneSeed: the seed verticalParts draws with (a missing one counts as 0), for the formwork top without a slab
 * above (see formworkTop).
 */
export function obstacleOf(element, storey, state, hasSlabAbove, sceneSeed) {
  if (!element || element.role === 'slab') return null;
  const f = frameOf(element);
  if (!f) return null;
  const z0 = Number(element.z0);
  const z1 = Number(element.z1);
  if (!isVertical(element)) return prism(f, 0, z0, z1);
  const O = PARAMS.obstacle;
  const base = baseOf(storey, element);
  if (state === 'concrete') return prism(f, 0, z0, z1);
  if (state === 'formwork' || HALF_STATES.includes(state)) {
    return prism(f, O.formworkGrow, base, formworkTop(element, storey, hasSlabAbove, sceneSeed));
  }
  if (state === 'starter_bars') return prism(f, O.starterGrow, base, base + O.starterHeight);
  return null;
}
