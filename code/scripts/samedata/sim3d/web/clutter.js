/**
 * clutter.js -- CMP 728 3D simulator: seeded site clutter on the floors of the scene (shoring props, formwork
 * panel stacks, material stacks, timber, workers, wheelbarrows, buckets, debris and cable reels).
 *
 * Plain ES module (imports only ./stages.js): pure math, no three.js, no DOM; the page turns the parts into meshes.
 * Data contract: scripts/cmp728/sim3d/CONTRACT.md (version 1). The object types, sizes, counts and colours mirror the
 * clutter arm of the frozen training simulator scripts/cmp728/sim_render.py (read only): its decision 9 (placement
 * and counts), _item_panel_stack, _item_material_stack, _item_worker, the prop grid of _draw_clutter, and its
 * colour tables (FORM_PAL, PROP_PAL, TIMBER, BLOCK_PAL, BAG_PAL, CLOTH_PAL, VEST_PAL, SKIN_PAL, HELMET_PAL).
 *
 * Frames and units: the scene's local frame, metres, z up; yaw counter-clockwise from +x, in radians.
 *
 * Exports
 * - CLUTTER_KINDS (frozen, in placement order), MATERIAL_SUBKINDS, KIND_TR (Turkish names of the kinds and of the
 *   material_stack subkinds), KIND_CLS (label class per kind), WEIGHTS (the mix), CLUTTER_PARAMS (the numbers below),
 *   MAT_RGB (sRGB 0..1 per material), MAT_COLORS ('#rrggbb' per material), MATS (the material names).
 * - clutterLayout(scene, effective, opts) -> {items, perStorey, seed, sceneSeed}.
 *   scene: a scene.json object; effective: stages.resolveStates(...) output, or a model-2 effective object
 *   (stages.resolveStoreys(...) output with its element Map and sceneSeed; stages.js, "Element states"); without one,
 *   every storey is concrete with its slab above (the legacy object). Either may carry `exists`, read exactly as
 *   vehicles.js CollisionWorld reads it. opts: {seed, sceneSeed, density, kinds, excludeKinds, onlyStoreys, firstId,
 *   keepOut, skipPropStoreys}:
 *   - seed (integer, default 0) and sceneSeed (the page's SEED; else effective.sceneSeed, effective.seed, scene.seed,
 *     as CollisionWorld picks it; a missing one counts as 0, as in stages.js).
 *   - density: items per 100 m^2 of usable floor (default 1.5; 0 gives no item at all, prop fields included; values
 *     above 50 count as 50, a non-finite value as the default).
 *   - kinds: the CLUTTER_KINDS to place (default all; unknown names are ignored; the order does not matter).
 *   - excludeKinds: kinds left out of those (default none); onlyStoreys: the storey indices laid out (default all).
 *   - firstId: the first item id (default scene.elements.length); ids then run up by one in the items' order.
 *   - keepOut: [{storey, x, y, r}] discs kept free (an entry without an integer storey holds on every storey).
 *   - skipPropStoreys: storey indices where the page draws its own full shoring grid (formwork with a slab above; under
 *     a model-2 effective, the stages.SHORING_STATES storeys: the 'formwork_deck' ones since the user's confirmation
 *     of 1 Dec 2026, no storey under a cast slab): no prop_field there, and the other clutter keeps clear of the
 *     page's props, which must then be in scene.elements (role 'other' with `prop: true`, as app.js's worldScene()
 *     lists them) and exist. On a 'formwork_deck' storey stages.elementExists lets nothing but the columns and walls
 *     stand, so the page says that its props exist (effective.exists, an entry per prop id). If none of them is
 *     there, that storey gets no clutter at all (perStorey[k].skipped = 'shoring_not_in_scene'), so that nothing
 *     stands inside a prop. These are the only storeys where a prop_field may stand (its rule below), so a caller
 *     that skips them all, as the page does, never gets a prop_field.
 * - items: [{id, kind, subkind, storey, cls, obb, z0, z1, parts}], ordered by storey, then CLUTTER_KINDS, then draw.
 *   - kind: one of CLUTTER_KINDS; subkind: 'rebar_bundle' | 'block_pallet' | 'bags' for material_stack, else null.
 *   - cls: 'prop' (prop_field), 'worker' (worker) or 'material' (every other kind).
 *   - obb {cx, cy, ux, uy, a, b}: the plan box of the whole item (unit u, a >= b): the exact bounding box of its parts
 *     in the item's own frame (turned by 90 deg when that makes a >= b). For a prop_field it is the box of the props.
 *   - z0, z1: the item's z range (z0 = the storey's floor_top: everything stands on the floor).
 *   - parts: {shape, cx, cy, cz, sx, sy, sz, yaw, mat, axis}, centre and full sizes.
 *     - shape 'box' (axis null): sx along yaw, sy across, sz up. three.js: BoxGeometry(1, 1, 1) scaled (sx, sz, sy) at
 *       (cx, cz, -cy), rotation.y = yaw (local (x, y, z) -> three (x, z, -y)), as stages.js boxes.
 *     - shape 'cyl', axis 'z': upright, sz high, sx = sy the diameter. axis 'u': lying along yaw, sx long, sy = sz the
 *       diameter. Upright cylinders are symmetric: their yaw only turns the page's 8-sided cylinder.
 *     - mat: one of MATS. Names the page already has textures for: timber, plywood_film, plywood_raw, rebar, steel_*
 *       (painted steel, coloured per part from MAT_COLORS). Every other mat is a flat colour (MAT_COLORS). No textured
 *       mat other than rebar and steel_* is used on a cylinder (box-projected uv would seam on one).
 * - perStorey: {k: {floor_m2, target, counts, placed, tries, props, skipped}} for every storey of the scene: floor_m2 =
 *   the usable floor (the level floor slabs, holes removed), counts = the items asked for per kind (the count draw of
 *   each kind placed there; prop_field: the fields drawn), target = their sum, placed = items placed, tries =
 *   candidate poses tested, props = props in the prop fields, skipped = null or why the storey has no clutter
 *   ('no_floor', 'low_headroom', 'shoring_not_in_scene', 'no_floor_top'; counts is then {}).
 *
 * Placement rules (each one holds for the item's whole obb, which holds all its parts; prop_field: see its rule)
 * - Storeys: only where the floor slab exists (effective.floor[k]) and the scene has an existing floor slab of the
 *   storey: a slab of storey k whose top lies within 0.30 m of floor_top (vehicles.js GROUND.floorLevelTol).
 * - Floor: the item stands on the level floor slabs (top within 0.02 m of floor_top); its obb keeps >= 0.30 m from
 *   every slab edge and hole edge (exact segment-to-box distance), except along a seam: an edge point counts as a
 *   seam when the point 0.05 m beyond it, away from its slab, lies on another floor slab of the storey (abutting
 *   slabs leave seams of a few millimetres, vehicles.js header). It never overlaps a floor slab lower than floor_top
 *   by more than 0.02 m (it would float there).
 * - Obstacles: every existing non-slab element of any storey whose collision prism (stages.obstacleOf with the
 *   arguments CollisionWorld uses, so formwork growth and starter-bar cages count; a column or wall by its own state,
 *   stages.stateOfElement, so on a mixed storey each one as its own state grows it) overlaps the item's z range in
 *   height keeps >= 0.25 m in plan (exact box-to-box distance); so does every existing slab that overlaps it in height
 *   (a canopy, a landing). Scene elements with `clutter: true` (an earlier layout) are ignored.
 * - Items keep >= 0.05 m from each other (box-to-box) and >= r from every keepOut disc centre of their storey.
 * - Heights: every part lies above floor_top; under a ceiling, every part of every kind but prop_field lies below
 *   soffit - 0.10 m. A storey with a ceiling and less than 2.0 m between floor_top and soffit gets no clutter
 *   (a crawl space: no vehicle fits there either). The ceiling is stages.ceilingAbove: a cast slab above, or the slab
 *   formwork of a 'formwork_deck' storey (1 Dec 2026), so the items stay under the plywood too. The beams of the
 *   storey above are obstacles only when they exist: under slab formwork they do not, and their formwork (which
 *   hangs below the soffit) is not one; no item is tall enough to reach it in a storey of usual height.
 * - prop_field: only where the slab formwork above still stands (slabFormworkAbove) and not in skipPropStoreys. Props
 *   exist to hold the slab formwork, so none stands under a concrete ceiling (the user's correction of 1 Dec 2026;
 *   until then a field stood under any existing slab above). Under a model-2 effective that is a stages.SHORING_STATES
 *   storey: 'formwork_deck' only since the user's confirmation of the same day (no slab formwork under a cast slab,
 *   whatever the columns' state). The page draws its own full grid there and names the storey in skipPropStoreys, so
 *   a model-2 layout of the page or the data generator never has a prop field. (A model-2 caller that does not skip
 *   such a storey gets a field count drawn but no field: a prop needs an existing slab above it, and above a
 *   'formwork_deck' storey none exists.) Under a legacy one (stages.resolveStates; only tests build a 'formwork'
 *   one, the page's default effective is all concrete) a 'formwork' storey with its slab above keeps the old rule,
 *   which keeps the field geometry tested. No count is drawn elsewhere (perStorey[k].counts has no prop_field entry). 1-3 rectangles per storey with sides U(1.5, 5.0) m,
 *   axis-aligned with p 0.8 (yaw 0 or 90 deg, else U(0, 180) deg), as sim_render. The rectangle is a
 *   zone: keepOut discs and the other items stay out of it (>= r, >= 0.05 m). Props stand on a grid of U(1.0, 1.4) m
 *   in each direction, centred in the rectangle, and each prop keeps the floor and obstacle rules above on its own,
 *   with its plate square (sim_render checks a prop's plate and tube), so a field may stand round a column, a wall
 *   or a stair. The field's obb (the box of its props) keeps the floor rules as a whole: >= 0.30 m from every slab
 *   edge and hole edge (seams excepted) and over no lowered floor slab, because the page builds one collision box
 *   from it; a field whose box would hang past the floor (a re-entrant corner, a turned grid by an edge, round an
 *   opening) is drawn again. A grid point gets a prop only where an existing slab of storey k + 1 covers it (its
 *   underside between floor_top + 1.2 m and soffit + 1.0 m: the slab just above, not a higher canopy). The prop runs
 *   from floor_top to the lowest underside there: that slab, or a beam of storey k + 1 whose obb overlaps the head
 *   plate (it cannot pass through the beam); under 1.2 m of height, no prop. A rectangle is kept when at least half of
 *   its grid points (and at least 2) get a prop; the item's obb is then the box of its props. Prop: one square tube
 *   U(48, 60) mm (outer tube up to min(U(1.5, 2.0) m, height - 0.3 m), a collar, an inner tube 0.8 x as wide,
 *   galvanised with p 0.6), on a base plate U(0.12, 0.16) m square and U(6, 12) mm thick, with an equal head plate
 *   (sim_render). Parts come in fives per prop: base plate, outer tube, collar, inner tube, head plate.
 * - Counts: T = round(density x floor_m2 / 100) per storey, split over the other kinds by WEIGHTS with seeded
 *   stochastic rounding: kind k gets floor(T w_k) items, plus one when the first draw of its own count stream is
 *   below the fraction T w_k - floor(T w_k). So the expected count of every kind is exactly T w_k on every storey and
 *   at every density, the counts change with the seed and between storeys of the same area, and the kinds filter
 *   drops kinds without changing the others' counts; a storey's total varies round T (by about one item).
 *   material_stack draws its subkind per item: rebar bundle 0.4, block pallet 0.4, bags 0.2 (sim_render).
 * - Rejection sampling: each item gets CLUTTER_PARAMS.tries (40) candidate poses; each pose redraws the sizes, the
 *   position (uniform over the level floor, by slab area) and the yaw, as sim_render redraws an item per try; the
 *   choices that define the item (subkind, colours, bearers, pallet) are drawn once per item, so the mix does not
 *   drift towards the kinds that fit more easily. An item whose tries all fail is not placed. Items are placed in
 *   CLUTTER_KINDS order (big before small) and in draw order within a kind.
 *
 * Random draws: one stages.js mulberry32 stream per item, seeded with the chain seedFor(seedFor(seedFor(seedFor(
 * seedFor(sceneSeed, 'clutter'), seed), storey index), kind), j) for the j-th item of a kind on a storey; the count
 * of a kind on a storey (prop_field: its field count) comes from the stream of the same chain with j = 'count'. So
 * the layout is identical for the same inputs, a storey's clutter does not depend on any other storey (storeys with
 * the same floor get different layouts), the items of a kind are drawn independently, and an item's candidates do
 * not depend on how many draws the items before it used (only whether a candidate fits depends on them).
 *
 * Sizes (metres; U = uniform per try)
 * - panel_stack (sim_render): L U(1.2, 2.7) x W U(0.5, 1.2) x H U(0.1, 1.5); one of the nine formwork colours of
 *   FORM_PAL (film-faced brown, red-brown, black, green; raw plywood; steel framed yellow, orange, red, blue-grey);
 *   panels U(18, 27) mm thick, steel framed U(100, 120) mm; on two timber bearers (0.08 m wide, U(0.06, 0.10) m high,
 *   at +-0.3 L, 0.05 m past both sides) with p 0.5. Drawn as up to 6 sheet packs (each steel panel on its own),
 *   shifted by up to 2.5 cm and turned by up to 0.9 deg against each other.
 * - material_stack (sim_render): rebar bundle L U(3, 12) x W U(0.2, 0.5) x H U(0.1, 0.3), bars U(12, 32) mm, on three
 *   bearers (at -0.4 L, 0, 0.4 L) with p 0.6, drawn as a bar body with up to 16 loose bars on top; block pallet
 *   U(1.0, 1.2) x U(1.0, 1.2) x H U(0.5, 1.2) on a pallet U(0.12, 0.15) m high, blocks of BLOCK_PAL (aerated concrete,
 *   red clay brick, concrete block, pumice block) in courses of their height; bags L U(0.8, 1.6) x W U(0.5, 1.2) x
 *   H U(0.12, 0.9), layers U(0.10, 0.15) m, bags about 0.62 x 0.45 m in BAG_PAL colours (on a pallet with p 0.5).
 * - timber_stack: L U(2.0, 4.0) x W U(0.4, 1.0) x H U(0.15, 0.8) of 10 x 5, 20 x 5 or 10 x 10 cm timber, at most 6
 *   boards per layer and 8 layers, on two bearers with p 0.5.
 * - worker: H U(1.6, 1.9) (sim_render 1.6-1.85, widened to 1.9 m): boots, two legs (trousers), torso (shirt), hi-vis
 *   vest with two retro-reflective bands, two arms (sleeves) and hands, head, helmet shell and brim; colours from
 *   CLOTH_PAL, VEST_PAL, SKIN_PAL, HELMET_PAL; facing any direction. About 0.6 m across (arms) and 0.3 m deep.
 * - wheelbarrow: 1.40-1.50 m long, about 0.6 m wide, rim U(0.55, 0.62) m high: tyre, hub and axle, fork, steel tray
 *   (bottom and four walls, empty or with sand or rubble with p 0.35), two handle tubes with grips, legs and feet.
 * - bucket: one (p 0.65) or two, U(0.28, 0.34) m wide and U(0.27, 0.36) m high, with a lip; black or orange plastic or
 *   galvanised steel.
 * - debris: a pile U(0.6, 1.5) x U(0.6, 1.5) m, U(0.2, 0.5) m high: a rubble base of that size and 4-9 chunks
 *   (rubble, brick, timber scraps) lying on it, highest in the middle.
 * - cable_reel: drum U(0.6, 0.9) m across, U(0.38, 0.62) m wide, flanges U(30, 50) mm, cable U(0.70, 0.88) of the
 *   diameter; standing on its flanges (axis level) with p 0.6, else lying flat.
 *
 * Decisions where the brief is silent (each with its reason)
 * - Clearances apply to the item's obb, not to each part: one box per item is what the page's collision world gets.
 * - Prop fields are the exception: they are checked per prop against the floor and the structure (as sim_render), and
 *   as a whole against the floor (edges, holes, lowered slabs), keepOut discs and the other items, so no stack stands
 *   inside a field and no field box hangs over floor-less space (the page's collision box would block the drone
 *   outside the facade or over a shaft, and the mini-map would paint it there). Their obb may hold a column, a wall
 *   or a stair; a collision box built from it then overlaps that element, which is harmless (both block). As one
 *   box it also keeps the vehicles out of the field; one box per prop would let the 0.6 m ground vehicle thread
 *   between props 1.0-1.4 m apart.
 * - Counts by seeded stochastic rounding, not by a fixed split: a largest-remainder split is a fixed function of the
 *   floor area, so storeys of the same area got the same mix whatever the seed, and at the page's densities the kinds
 *   with small weights were rounded to 0 on every storey (no cable reel at 1.5 items per 100 m^2).
 * - Obstacles count only where they overlap the item in height, so a bucket may stand under a stair landing and no
 *   item is kept off by a beam above the soffit; under a ceiling, the height test ends at soffit - 0.10 m for
 *   every kind (the prop tops stop at the slab and beams by construction).
 * - The low-headroom rule (2.0 m) and the lowered-floor rule are additions: without them items would stand in crawl
 *   spaces or float above a lower floor slab.
 * - Variations that only shape the look (pack shifts, bag jitter, ragged bar and board ends, missing top boards and
 *   bags) are drawn from the same item stream; colour variants are separate MATS (one colour per mat).
 */
import {
  SHORING_STATES, ceilingAbove, elementExists, integer, mulberry32, obstacleOf, resolveStates, seedFor, stateOfElement,
  uniform,
} from './stages.js';

const TAU = 2 * Math.PI;
const CELL = 2.0;              // m: spatial-hash cell
const Z_EPS = 0.005;           // m: an obstacle must overlap the item by more than this in height

function deepFreeze(o) {
  for (const v of Object.values(o)) if (v && typeof v === 'object') deepFreeze(v);
  return Object.freeze(o);
}

// ------------------------------------------------------------------------------------------------ public tables

export const CLUTTER_KINDS = Object.freeze(['prop_field', 'panel_stack', 'material_stack', 'timber_stack', 'worker',
  'wheelbarrow', 'bucket', 'debris', 'cable_reel']);

export const MATERIAL_SUBKINDS = Object.freeze(['rebar_bundle', 'block_pallet', 'bags']);

export const KIND_TR = Object.freeze({
  prop_field: 'dikme alanı', panel_stack: 'kalıp paneli yığını', material_stack: 'malzeme yığını',
  timber_stack: 'kereste yığını', worker: 'işçi', wheelbarrow: 'el arabası', bucket: 'kova', debris: 'moloz',
  cable_reel: 'kablo makarası',
  rebar_bundle: 'filiz demeti', block_pallet: 'blok paleti', bags: 'çimento torbaları',
});

export const KIND_CLS = Object.freeze({
  prop_field: 'prop', panel_stack: 'material', material_stack: 'material', timber_stack: 'material',
  worker: 'worker', wheelbarrow: 'material', bucket: 'material', debris: 'material', cable_reel: 'material',
});

/** The mix of the density count (prop_field is counted per storey instead: 1-3 fields). Sums to 1. */
export const WEIGHTS = Object.freeze({
  panel_stack: 0.18, material_stack: 0.30, timber_stack: 0.10, worker: 0.14, wheelbarrow: 0.07, bucket: 0.07,
  debris: 0.08, cable_reel: 0.06,
});

export const CLUTTER_PARAMS = deepFreeze({
  density: 1.5, densityMax: 50, tries: 40,
  clearEdge: 0.30, clearObstacle: 0.25, clearItem: 0.05, ceilingGap: 0.10, minHeadroom: 2.0,
  floorLevelTol: 0.30, floorStepTol: 0.02, seamProbe: 0.05, seamStep: 0.05, pointTries: 64,
  materialSub: { rebar_bundle: 0.4, block_pallet: 0.4, bags: 0.2 },
  prop: {
    fields: [1, 4], side: [1.5, 5.0], alignedP: 0.8, grid: [1.0, 1.4], tube: [0.048, 0.060], plate: [0.12, 0.16],
    plateH: [0.006, 0.012], split: [1.5, 2.0], splitTopClear: 0.3, galvP: 0.6, innerScale: 0.8, collarH: 0.06,
    minHeight: 1.2, coverMin: 0.5, minProps: 2, maxPerField: 64, ceilWindow: 1.0,
  },
});

/** sRGB albedo 0..1 per material: sim_render's palettes where it has them (named in the comments). */
export const MAT_RGB = deepFreeze({
  timber: [0.66, 0.52, 0.34],                 // TIMBER (bearers)
  pallet: [0.60, 0.48, 0.32],                 // the block pallet
  reel_wood: [0.58, 0.45, 0.28],              // cable-drum flanges (flat: the timber texture would seam on a cylinder)
  plywood_film: [0.40, 0.25, 0.15],           // FORM_PAL film-faced brown
  plywood_film_red: [0.48, 0.22, 0.14],       // FORM_PAL red-brown
  plywood_film_black: [0.11, 0.10, 0.10],     // FORM_PAL black
  plywood_film_green: [0.17, 0.27, 0.19],     // FORM_PAL dark green
  plywood_raw: [0.78, 0.63, 0.43],            // FORM_PAL raw plywood
  steel_yellow: [0.86, 0.70, 0.12],           // PROP_PAL yellow (FORM_PAL steel yellow 0.88, 0.70, 0.12)
  steel_orange: [0.90, 0.45, 0.10],           // FORM_PAL steel orange
  steel_red: [0.70, 0.14, 0.11],              // PROP_PAL red (FORM_PAL steel red 0.72, 0.13, 0.11)
  steel_blue: [0.12, 0.30, 0.62],             // PROP_PAL blue
  steel_grey: [0.40, 0.47, 0.54],             // FORM_PAL steel blue-grey
  steel_galv: [0.62, 0.64, 0.66],             // PROP_PAL galvanised
  steel_dark: [0.22, 0.22, 0.24],             // CLAMP_PAL dark steel (prop collars, frames, hubs)
  steel_green: [0.20, 0.42, 0.24],            // wheelbarrow trays
  rebar: [0.45, 0.26, 0.15],                  // REBAR_RUST
  block_aerated: [0.86, 0.86, 0.83],          // BLOCK_PAL aerated concrete
  block_brick: [0.62, 0.30, 0.20],            // BLOCK_PAL red clay brick
  block_grey: [0.58, 0.58, 0.56],             // BLOCK_PAL concrete block
  block_pumice: [0.70, 0.68, 0.62],           // BLOCK_PAL pumice block
  bag_cement: [0.72, 0.70, 0.66],             // BAG_PAL cement paper
  bag_kraft: [0.66, 0.53, 0.36],              // BAG_PAL kraft
  bag_white: [0.88, 0.88, 0.85],              // BAG_PAL white
  bag_red: [0.70, 0.25, 0.20],                // BAG_PAL red print
  worker_trousers: [0.12, 0.15, 0.25],        // CLOTH_PAL navy
  worker_trousers_grey: [0.22, 0.22, 0.23],   // CLOTH_PAL dark grey
  worker_trousers_black: [0.08, 0.08, 0.09],  // CLOTH_PAL black
  worker_trousers_denim: [0.20, 0.28, 0.45],  // CLOTH_PAL denim
  worker_shirt: [0.22, 0.22, 0.23],           // CLOTH_PAL dark grey
  worker_shirt_brown: [0.33, 0.25, 0.18],     // CLOTH_PAL brown
  worker_shirt_olive: [0.30, 0.32, 0.20],     // CLOTH_PAL olive
  worker_shirt_navy: [0.12, 0.15, 0.25],      // CLOTH_PAL navy
  worker_shirt_denim: [0.20, 0.28, 0.45],     // CLOTH_PAL denim
  worker_vest: [0.98, 0.45, 0.08],            // VEST_PAL orange
  worker_vest_yellow: [0.85, 0.95, 0.15],     // VEST_PAL yellow
  worker_vest_band: [0.80, 0.82, 0.82],       // the vest's retro-reflective bands
  skin: [0.72, 0.52, 0.38],                   // SKIN_PAL
  skin_light: [0.85, 0.64, 0.50],
  skin_tan: [0.55, 0.38, 0.26],
  skin_dark: [0.40, 0.27, 0.18],
  helmet_white: [0.92, 0.92, 0.90],           // HELMET_PAL
  helmet_yellow: [0.95, 0.80, 0.10],
  helmet_orange: [0.95, 0.50, 0.10],
  helmet_blue: [0.15, 0.35, 0.75],
  helmet_red: [0.80, 0.15, 0.12],
  helmet_green: [0.20, 0.60, 0.25],
  debris: [0.52, 0.50, 0.47],                 // concrete rubble
  debris_dark: [0.36, 0.34, 0.31],
  sand: [0.74, 0.64, 0.47],
  plastic_black: [0.07, 0.07, 0.08],
  plastic_orange: [0.92, 0.42, 0.08],
  rubber: [0.06, 0.06, 0.06],
});

function hexOf(rgb) {
  return `#${rgb.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0')).join('')}`;
}

export const MAT_COLORS = Object.freeze(Object.fromEntries(Object.entries(MAT_RGB).map(([k, v]) => [k, hexOf(v)])));
export const MATS = Object.freeze(Object.keys(MAT_RGB));

// palettes of the draws (sim_render's orders)
const PANEL_MATS = ['plywood_film', 'plywood_film_red', 'plywood_film_black', 'plywood_film_green', 'plywood_raw',
  'steel_yellow', 'steel_orange', 'steel_red', 'steel_grey'];          // FORM_PAL; 5.. are steel framed
const PROP_MATS = ['steel_blue', 'steel_red', 'steel_galv', 'steel_yellow'];   // PROP_PAL
const BLOCKS = [{ mat: 'block_aerated', course: 0.25 }, { mat: 'block_brick', course: 0.135 },
  { mat: 'block_grey', course: 0.19 }, { mat: 'block_pumice', course: 0.19 }];   // BLOCK_PAL, BLOCK_SIZE
const BAG_MATS = ['bag_cement', 'bag_kraft', 'bag_white', 'bag_red'];
const TROUSER_MATS = ['worker_trousers', 'worker_trousers_grey', 'worker_trousers_black', 'worker_trousers_denim'];
const SHIRT_MATS = ['worker_shirt', 'worker_shirt_brown', 'worker_shirt_olive', 'worker_shirt_navy',
  'worker_shirt_denim'];
const VEST_MATS = ['worker_vest', 'worker_vest_yellow'];
const SKIN_MATS = ['skin_light', 'skin', 'skin_tan', 'skin_dark'];
const HELMET_MATS = ['helmet_white', 'helmet_yellow', 'helmet_orange', 'helmet_blue', 'helmet_red', 'helmet_green'];
const TRAY_MATS = ['steel_red', 'steel_orange', 'steel_green', 'steel_galv', 'steel_blue'];
const TIMBER_SECTIONS = [[0.10, 0.05], [0.20, 0.05], [0.10, 0.10]];   // board width x height (lying flat)

// ------------------------------------------------------------------------------------------------ small helpers

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const clampInt = (x, lo, hi) => clamp(Math.round(x), lo, hi);
const finite = (x) => Number.isFinite(Number(x));

function pick(...xs) {
  for (const x of xs) if (x !== undefined && x !== null) return x;
  return undefined;
}

function wrapAngle(a) {
  const t = (a + Math.PI) % TAU;
  return (t < 0 ? t + TAU : t) - Math.PI;
}

function segDist2(x0, y0, x1, y1, px, py) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const L2 = dx * dx + dy * dy;
  let t = L2 > 0 ? ((px - x0) * dx + (py - y0) * dy) / L2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const qx = x0 + t * dx - px;
  const qy = y0 + t * dy - py;
  return qx * qx + qy * qy;
}

function ringOf(raw) {                                  // as vehicles.js: >= 3 distinct points, no closing repeat
  if (!Array.isArray(raw)) return null;
  const pts = [];
  for (const p of raw) {
    if (!Array.isArray(p) || p.length < 2) return null;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const q = pts[pts.length - 1];
    if (q && q[0] === x && q[1] === y) continue;
    pts.push([x, y]);
  }
  if (pts.length > 1) {
    const f = pts[0];
    const l = pts[pts.length - 1];
    if (f[0] === l[0] && f[1] === l[1]) pts.pop();
  }
  return pts.length >= 3 ? pts : null;
}

function signedArea(r) {
  let a = 0;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) a += r[j][0] * r[i][1] - r[i][0] * r[j][1];
  return 0.5 * a;
}

function inRing(r, x, y) {                              // even-odd
  let c = false;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const xi = r[i][0], yi = r[i][1], xj = r[j][0], yj = r[j][1];
    if ((yi > y) !== (yj > y) && x < xj + ((y - yj) * (xi - xj)) / (yi - yj)) c = !c;
  }
  return c;
}

// ------------------------------------------------------------------------------------------------ boxes (obb)

function toLocal(o, x, y) {
  const dx = x - o.cx;
  const dy = y - o.cy;
  return [dx * o.ux + dy * o.uy, -dx * o.uy + dy * o.ux];
}

function boxPointDist2(a, b, u, v) {
  const qu = Math.max(Math.abs(u) - a, 0);
  const qv = Math.max(Math.abs(v) - b, 0);
  return qu * qu + qv * qv;
}

/** Plan distance from (x, y) to the filled box o (0 inside). */
function pointObbDist(o, x, y) {
  const [u, v] = toLocal(o, x, y);
  return Math.sqrt(boxPointDist2(o.a, o.b, u, v));
}

function obbCorners(o) {
  const ax = o.a * o.ux, ay = o.a * o.uy, bx = -o.b * o.uy, by = o.b * o.ux;
  return [[o.cx - ax - bx, o.cy - ay - by], [o.cx + ax - bx, o.cy + ay - by], [o.cx + ax + bx, o.cy + ay + by],
    [o.cx - ax + bx, o.cy - ay + by]];
}

function obbHalf(o) {                                   // half sizes of the axis-aligned bounding box
  return [Math.abs(o.ux) * o.a + Math.abs(o.uy) * o.b, Math.abs(o.uy) * o.a + Math.abs(o.ux) * o.b];
}

/** Separating-axis test of two boxes (touching counts as overlapping). */
function obbOverlap(A, B) {
  const dx = B.cx - A.cx;
  const dy = B.cy - A.cy;
  const axes = [[A.ux, A.uy], [-A.uy, A.ux], [B.ux, B.uy], [-B.uy, B.ux]];
  for (const [nx, ny] of axes) {
    const ra = A.a * Math.abs(A.ux * nx + A.uy * ny) + A.b * Math.abs(-A.uy * nx + A.ux * ny);
    const rb = B.a * Math.abs(B.ux * nx + B.uy * ny) + B.b * Math.abs(-B.uy * nx + B.ux * ny);
    if (Math.abs(dx * nx + dy * ny) > ra + rb) return false;
  }
  return true;
}

/** Exact plan distance between two filled boxes: 0 if they meet, else the nearest corner-to-box distance. */
function obbObbDist(A, B) {
  if (obbOverlap(A, B)) return 0;
  let d2 = Infinity;
  for (const [x, y] of obbCorners(A)) {
    const [u, v] = toLocal(B, x, y);
    d2 = Math.min(d2, boxPointDist2(B.a, B.b, u, v));
  }
  for (const [x, y] of obbCorners(B)) {
    const [u, v] = toLocal(A, x, y);
    d2 = Math.min(d2, boxPointDist2(A.a, A.b, u, v));
  }
  return Math.sqrt(d2);
}

/** Exact plan distance from a segment to the filled box o (0 if the segment meets it). */
function segObbDist(o, x0, y0, x1, y1) {
  const [pu, pv] = toLocal(o, x0, y0);
  const [qu, qv] = toLocal(o, x1, y1);
  const a = o.a;
  const b = o.b;
  const du = qu - pu;
  const dv = qv - pv;
  let t0 = 0;
  let t1 = 1;
  const clip = (p, q) => {                              // Liang-Barsky: p t <= q
    if (p === 0) return q >= 0;
    const r = q / p;
    if (p < 0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (clip(-du, pu + a) && clip(du, a - pu) && clip(-dv, pv + b) && clip(dv, b - pv)) return 0;
  let d2 = Math.min(boxPointDist2(a, b, pu, pv), boxPointDist2(a, b, qu, qv));
  for (const [cu, cv] of [[-a, -b], [a, -b], [a, b], [-a, b]]) d2 = Math.min(d2, segDist2(pu, pv, qu, qv, cu, cv));
  return Math.sqrt(d2);
}

// ------------------------------------------------------------------------------------------------ spatial hash

class Grid {
  constructor(cell = CELL) {
    this.cell = cell;
    this.cells = new Map();
    this.big = [];
    this.stamp = 0;
  }

  static key(ix, iy) {
    return (ix + 1048576) * 2097152 + (iy + 1048576);
  }

  insert(item, x0, y0, x1, y1) {
    const w = { item, s: 0 };
    const c = this.cell;
    const ix0 = Math.floor(x0 / c), ix1 = Math.floor(x1 / c), iy0 = Math.floor(y0 / c), iy1 = Math.floor(y1 / c);
    if (![ix0, ix1, iy0, iy1].every(Number.isFinite)
      || Math.max(Math.abs(ix0), Math.abs(ix1), Math.abs(iy0), Math.abs(iy1)) >= 1048575
      || (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 4096) {
      this.big.push(w);
      return;
    }
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        const k = Grid.key(ix, iy);
        let arr = this.cells.get(k);
        if (!arr) {
          arr = [];
          this.cells.set(k, arr);
        }
        arr.push(w);
      }
    }
  }

  /** Calls fn(item) once per item whose cells meet the box; true (and stops) as soon as fn returns true. */
  query(x0, y0, x1, y1, fn) {
    const s = ++this.stamp;
    for (const w of this.big) {
      if (w.s !== s) {
        w.s = s;
        if (fn(w.item)) return true;
      }
    }
    const c = this.cell;
    const ix0 = Math.floor(x0 / c), ix1 = Math.floor(x1 / c), iy0 = Math.floor(y0 / c), iy1 = Math.floor(y1 / c);
    if (![ix0, ix1, iy0, iy1].every(Number.isFinite)) return false;
    if ((ix1 - ix0 + 1) * (iy1 - iy0 + 1) > Math.max(64, this.cells.size)) {   // huge query: walk the filled cells
      for (const arr of this.cells.values()) {
        for (const w of arr) {
          if (w.s !== s) {
            w.s = s;
            if (fn(w.item)) return true;
          }
        }
      }
      return false;
    }
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        const arr = this.cells.get(Grid.key(ix, iy));
        if (!arr) continue;
        for (const w of arr) {
          if (w.s !== s) {
            w.s = s;
            if (fn(w.item)) return true;
          }
        }
      }
    }
    return false;
  }
}

// ------------------------------------------------------------------------------------------------ slabs

function slabOf(e) {
  const outer = ringOf(e.footprint);
  let z0 = Number(e.z0);
  let z1 = Number(e.z1);
  if (!outer || !Number.isFinite(z0) || !Number.isFinite(z1)) return null;
  if (z1 < z0) [z0, z1] = [z1, z0];
  const holes = (Array.isArray(e.holes) ? e.holes : []).map(ringOf).filter(Boolean);
  const rings = [outer, ...holes];
  let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
  for (const [x, y] of outer) {
    minx = Math.min(minx, x); maxx = Math.max(maxx, x);
    miny = Math.min(miny, y); maxy = Math.max(maxy, y);
  }
  const area = Math.max(0, Math.abs(signedArea(outer)) - holes.reduce((t, h) => t + Math.abs(signedArea(h)), 0));
  return { id: e.id, storey: e.storey, z0, z1, rings, minx, miny, maxx, maxy, area };
}

/** True if (x, y) lies inside the slab's outer ring and in none of its holes. */
function inSlab(s, x, y) {
  if (!(x >= s.minx && x <= s.maxx && y >= s.miny && y <= s.maxy)) return false;
  if (!inRing(s.rings[0], x, y)) return false;
  for (let i = 1; i < s.rings.length; i++) if (inRing(s.rings[i], x, y)) return false;
  return true;
}

/** Plan distance from the slab's area (outer ring minus holes) to the filled box o: 0 if they meet. */
function slabObbDist(s, o) {
  if (inSlab(s, o.cx, o.cy)) return 0;
  let d = Infinity;
  for (const r of s.rings) {
    for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
      d = Math.min(d, segObbDist(o, r[j][0], r[j][1], r[i][0], r[i][1]));
      if (d === 0) return 0;
    }
  }
  return d;
}

function bboxGap(s, x0, y0, x1, y1) {                   // plan gap between the slab's box and a box (0 if they meet)
  const gx = Math.max(s.minx - x1, x0 - s.maxx, 0);
  const gy = Math.max(s.miny - y1, y0 - s.maxy, 0);
  return Math.hypot(gx, gy);
}

// ------------------------------------------------------------------------------------------------ the scene

function existsFn(eff) {                                // CollisionWorld._exists
  const ex = eff.exists;
  return (e, i) => {
    const id = Number.isInteger(e.id) ? e.id : i;
    if (typeof ex === 'function') return Boolean(ex(e, i));
    if (ex instanceof Set) return ex.has(id);
    if (ex && typeof ex === 'object') {
      const v = ex[id];
      if (v !== undefined && v !== null) return Boolean(v);
    }
    return elementExists(e, eff);
  };
}

/** The existing obstacle boxes and slabs of the whole scene, as the collision world sees them. */
function sceneSolids(scene, eff, sceneSeed) {
  const storeys = Array.isArray(scene.storeys) ? scene.storeys : [];
  const exists = existsFn(eff);
  const boxes = [];
  const slabs = [];
  (Array.isArray(scene.elements) ? scene.elements : []).forEach((e, i) => {
    if (!e || typeof e !== 'object' || e.clutter === true || !exists(e, i)) return;
    if (e.role === 'slab') {
      const s = slabOf(e);
      if (s) slabs.push(s);
      return;
    }
    // CollisionWorld's call: a column or wall by its own state (ignored for the other roles), its forms up to z1
    // under a ceiling, cast or slab formwork (stages.ceilingAbove)
    const s = e.storey;
    const ob = obstacleOf(e, storeys[s], stateOfElement(e, eff) ?? 'none', ceilingAbove(eff, s), sceneSeed);
    if (!ob) return;
    const o = ob.obb;
    boxes.push({ cx: o.cx, cy: o.cy, ux: o.ux, uy: o.uy, a: o.a, b: o.b, z0: ob.z0, z1: ob.z1, id: e.id,
      role: e.role, storey: e.storey, prop: e.prop === true });
  });
  return { boxes, slabs };
}

// ------------------------------------------------------------------------------------------------ one storey

class StoreyContext {
  constructor(k, zb, ceil, F, solids, hasAbove, soffit, keepOut) {
    const P = CLUTTER_PARAMS;
    this.k = k;
    this.zb = zb;
    this.ceil = ceil;                         // the top of the height band of every kind but prop_field
    this.F = F;
    this.keepOut = keepOut;
    this.items = new Grid();
    this.tries = 0;
    const bandTop = Number.isFinite(ceil) ? ceil : zb + 3.0;
    this.obs = new Grid();
    for (const b of solids.boxes) {
      if (!(b.z1 > zb + Z_EPS && b.z0 < bandTop)) continue;
      const [hx, hy] = obbHalf(b);
      this.obs.insert(b, b.cx - hx, b.cy - hy, b.cx + hx, b.cy + hy);
    }
    // slabs that stand in the storey's height (canopies, a floor slab above floor_top); the floor slabs end at it
    this.obsSlabs = solids.slabs.filter((s) => s.z1 > zb + Z_EPS && s.z0 < bandTop);
    // under a slab: the slabs and beams the props of this storey stop at
    this.above = [];
    this.beams = new Grid();
    if (hasAbove) {
      const lo = zb + P.prop.minHeight;
      const hi = Number.isFinite(soffit) ? soffit + P.prop.ceilWindow : Infinity;
      this.above = solids.slabs.filter((s) => s.storey === k + 1 && s.z0 > lo && s.z0 <= hi);
      for (const b of solids.boxes) {
        if (b.role !== 'beam' || b.storey !== k + 1 || !(b.z0 > lo && b.z0 <= hi)) continue;
        const [hx, hy] = obbHalf(b);
        this.beams.insert(b, b.cx - hx, b.cy - hy, b.cx + hx, b.cy + hy);
      }
    }
  }

  /** A position on the level floor, uniform by slab area (null if 64 draws all miss). */
  samplePoint(rng) {
    const L = this.F.level;
    if (!L.length) return null;
    let s = L[0];
    if (L.length > 1) {
      let u = rng() * this.F.levelArea;
      for (const q of L) {
        s = q;
        if ((u -= q.area) < 0) break;
      }
    }
    for (let i = 0; i < CLUTTER_PARAMS.pointTries; i++) {
      const x = uniform(rng, s.minx, s.maxx);
      const y = uniform(rng, s.miny, s.maxy);
      if (inSlab(s, x, y)) return [x, y];
    }
    return null;
  }

  onFloor(x, y) {
    for (const s of this.F.all) if (inSlab(s, x, y)) return true;
    return false;
  }

  /** The 0.30 m floor-edge rule for the box o (seams excepted; see the header). */
  floorOk(o) {
    const c = CLUTTER_PARAMS.clearEdge;
    const [hx, hy] = obbHalf(o);
    return !this.F.edges.query(o.cx - hx - c, o.cy - hy - c, o.cx + hx + c, o.cy + hy + c, (e) => {
      if (segObbDist(o, e.x0, e.y0, e.x1, e.y1) >= c) return false;
      if (this.F.all.length === 1) return true;                   // one slab: every edge is a real edge
      return !this.seamNear(e, o, c);
    });
  }

  /** True if every point of edge e within c of the box o is a seam (floor 0.05 m beyond it, off its slab). */
  seamNear(e, o, c) {
    const P = CLUTTER_PARAMS;
    const dx = e.x1 - e.x0;
    const dy = e.y1 - e.y0;
    const L2 = dx * dx + dy * dy;
    const L = Math.sqrt(L2);
    if (!(L > 0)) return true;
    const tc = ((o.cx - e.x0) * dx + (o.cy - e.y0) * dy) / L2;
    const half = (Math.hypot(o.a, o.b) + c) / L;
    const t0 = clamp(tc - half, 0, 1);
    const t1 = clamp(tc + half, 0, 1);
    const ts = [];
    const n = Math.max(1, Math.ceil(((t1 - t0) * L) / P.seamStep));
    for (let i = 0; i <= n; i++) ts.push(t0 + ((t1 - t0) * i) / n);
    for (const [x, y] of obbCorners(o)) ts.push(clamp(((x - e.x0) * dx + (y - e.y0) * dy) / L2, 0, 1));
    for (const t of ts) {
      const x = e.x0 + t * dx;
      const y = e.y0 + t * dy;
      if (pointObbDist(o, x, y) >= c) continue;
      if (!this.onFloor(x + e.nx * P.seamProbe, y + e.ny * P.seamProbe)) return false;
    }
    return true;
  }

  /** All placement rules for the box o standing from z0, with its height test up to zTop (see the header). */
  fits(o, z0, zTop) {
    return this.clearOfItems(o) && this.clearOfStructure(o, z0, zTop);
  }

  /** keepOut discs (>= r) and the items placed so far (>= 0.05 m). */
  clearOfItems(o) {
    for (const d of this.keepOut) if (pointObbDist(o, d.x, d.y) < d.r) return false;
    const [hx, hy] = obbHalf(o);
    const ci = CLUTTER_PARAMS.clearItem;
    return !this.items.query(o.cx - hx - ci, o.cy - hy - ci, o.cx + hx + ci, o.cy + hy + ci,
      (it) => obbObbDist(o, it) < ci);
  }

  /** The floor (edges, seams, lowered slabs) and the obstacles overlapping [z0, min(zTop, ceiling)] (>= 0.25 m). */
  clearOfStructure(o, z0, zTop) {
    const P = CLUTTER_PARAMS;
    const top = Math.min(zTop, this.ceil);
    const [hx, hy] = obbHalf(o);
    const x0 = o.cx - hx, y0 = o.cy - hy, x1 = o.cx + hx, y1 = o.cy + hy;
    const co = P.clearObstacle;
    if (this.obs.query(x0 - co, y0 - co, x1 + co, y1 + co,
      (b) => b.z0 < top - Z_EPS && b.z1 > z0 + Z_EPS && obbObbDist(o, b) < co)) return false;
    for (const s of this.obsSlabs) {
      if (!(s.z0 < top - Z_EPS && s.z1 > z0 + Z_EPS) || bboxGap(s, x0, y0, x1, y1) >= co) continue;
      if (slabObbDist(s, o) < co) return false;
    }
    return this.clearOfLowFloor(o) && this.floorOk(o);
  }

  /** False if the box o overlaps a floor slab lower than floor_top by more than 0.02 m (it would float there). */
  clearOfLowFloor(o) {
    const [hx, hy] = obbHalf(o);
    const x0 = o.cx - hx, y0 = o.cy - hy, x1 = o.cx + hx, y1 = o.cy + hy;
    for (const s of this.F.low) if (bboxGap(s, x0, y0, x1, y1) === 0 && slabObbDist(s, o) === 0) return false;
    return true;
  }

  add(o) {
    const [hx, hy] = obbHalf(o);
    this.items.insert(o, o.cx - hx, o.cy - hy, o.cx + hx, o.cy + hy);
  }

  /** The top of a prop at (x, y): the lowest underside of the slab above there or of a beam over the head plate. */
  propTop(x, y, yaw, plate) {
    let top = Infinity;
    for (const s of this.above) if (inSlab(s, x, y)) top = Math.min(top, s.z0);
    if (!Number.isFinite(top)) return -Infinity;                  // open sky or a hole above: no prop
    const head = { cx: x, cy: y, ux: Math.cos(yaw), uy: Math.sin(yaw), a: plate / 2, b: plate / 2 };
    this.beams.query(x - plate, y - plate, x + plate, y + plate, (b) => {
      if (obbOverlap(head, b)) top = Math.min(top, b.z0);
      return false;
    });
    return top;
  }
}

function floorModel(slabs, k, ft) {
  const P = CLUTTER_PARAMS;
  const all = slabs.filter((s) => s.storey === k && Math.abs(s.z1 - ft) <= P.floorLevelTol);
  const level = all.filter((s) => Math.abs(s.z1 - ft) <= P.floorStepTol && s.area > 0);
  const low = all.filter((s) => s.z1 < ft - P.floorStepTol);
  const edges = new Grid();
  for (const s of all) {
    s.rings.forEach((r, ri) => {
      const ccw = signedArea(r) > 0;
      for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
        const x0 = r[j][0], y0 = r[j][1], x1 = r[i][0], y1 = r[i][1];
        const L = Math.hypot(x1 - x0, y1 - y0);
        if (!(L > 1e-9)) continue;
        // the unit normal pointing away from the slab's material: out of the outer ring, into a hole
        let nx = (ccw ? y1 - y0 : y0 - y1) / L;
        let ny = (ccw ? x0 - x1 : x1 - x0) / L;
        if (ri > 0) {
          nx = -nx;
          ny = -ny;
        }
        edges.insert({ x0, y0, x1, y1, nx, ny }, Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1));
      }
    });
  }
  return { all, level, low, edges, levelArea: level.reduce((t, s) => t + s.area, 0) };
}

// ------------------------------------------------------------------------------------------------ parts

function box(P, lu, lv, z0, z1, sx, sy, mat, dyaw = 0) {
  if (!(z1 > z0) || !(sx > 0) || !(sy > 0)) return;
  P.push({ shape: 'box', lu, lv, lz: 0.5 * (z0 + z1), sx, sy, sz: z1 - z0, dyaw, mat, axis: null });
}

function cylZ(P, lu, lv, z0, z1, dia, mat) {
  if (!(z1 > z0) || !(dia > 0)) return;
  P.push({ shape: 'cyl', lu, lv, lz: 0.5 * (z0 + z1), sx: dia, sy: dia, sz: z1 - z0, dyaw: 0, mat, axis: 'z' });
}

function cylU(P, lu, lv, zc, len, dia, mat, dyaw = 0) {
  if (!(len > 0) || !(dia > 0)) return;
  P.push({ shape: 'cyl', lu, lv, lz: zc, sx: len, sy: dia, sz: dia, dyaw, mat, axis: 'u' });
}

/** Local parts placed at (x, y, yaw) on the floor zb: {obb, z0, z1, parts} (the obb: the parts' bounding box). */
function frameParts(local, x, y, yaw, zb) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  let umin = Infinity, umax = -Infinity, vmin = Infinity, vmax = -Infinity, zmin = Infinity, zmax = -Infinity;
  const parts = local.map((p) => {
    let eu;
    let ev;
    if (p.shape === 'cyl' && p.axis === 'z') {
      eu = p.sx / 2;
      ev = p.sx / 2;
    } else {
      const cd = Math.abs(Math.cos(p.dyaw));
      const sd = Math.abs(Math.sin(p.dyaw));
      eu = (cd * p.sx + sd * p.sy) / 2;
      ev = (sd * p.sx + cd * p.sy) / 2;
    }
    umin = Math.min(umin, p.lu - eu); umax = Math.max(umax, p.lu + eu);
    vmin = Math.min(vmin, p.lv - ev); vmax = Math.max(vmax, p.lv + ev);
    zmin = Math.min(zmin, p.lz - p.sz / 2); zmax = Math.max(zmax, p.lz + p.sz / 2);
    return { shape: p.shape, cx: x + p.lu * c - p.lv * s, cy: y + p.lu * s + p.lv * c, cz: zb + p.lz,
      sx: p.sx, sy: p.sy, sz: p.sz, yaw: wrapAngle(yaw + p.dyaw), mat: p.mat, axis: p.axis };
  });
  const mu = 0.5 * (umin + umax);
  const mv = 0.5 * (vmin + vmax);
  const hu = Math.max(0.5 * (umax - umin), 0.001);
  const hv = Math.max(0.5 * (vmax - vmin), 0.001);
  const cx = x + mu * c - mv * s;
  const cy = y + mu * s + mv * c;
  const obb = hu >= hv ? { cx, cy, ux: c, uy: s, a: hu, b: hv } : { cx, cy, ux: -s, uy: c, a: hv, b: hu };
  return { obb, z0: zb + zmin, z1: zb + zmax, parts };
}

function pallet(P, L, W, hp) {
  box(P, 0, 0, hp - 0.022, hp, L, W, 'pallet');                                      // deck boards
  for (const lv of [-(W / 2 - 0.05), 0, W / 2 - 0.05]) box(P, 0, lv, 0, hp - 0.022, L, 0.10, 'pallet');  // runners
}

function panelStack(r, sp) {
  const P = [];
  const L = uniform(r, 1.2, 2.7), W = uniform(r, 0.5, 1.2), H = uniform(r, 0.1, 1.5);
  const steel = sp.pal >= 5;
  const tp = steel ? uniform(r, 0.10, 0.12) : uniform(r, 0.018, 0.027);
  const hb = sp.bearers ? uniform(r, 0.06, 0.10) : 0;
  const mat = PANEL_MATS[sp.pal];
  if (hb > 0) for (const f of [-0.3, 0.3]) box(P, f * L, 0, 0, hb, 0.08, W + 0.1, 'timber');
  const n = Math.max(1, Math.round(H / tp));
  const m = steel ? n : clampInt((n * tp) / 0.25, 1, 6);          // sheet packs (each steel panel on its own)
  let z = hb;
  for (let i = 0; i < m; i++) {
    const cnt = Math.floor(n / m) + (i < n % m ? 1 : 0);
    const h = cnt * tp;
    const du = i ? uniform(r, -0.025, 0.025) : 0;
    const dv = i ? uniform(r, -0.02, 0.02) : 0;
    const dy = i ? uniform(r, -0.015, 0.015) : 0;
    box(P, du, dv, z, z + h - (steel ? 0.003 : 0), L, W, mat, dy);
    z += h;
  }
  return P;
}

function rebarBundle(r, sp) {
  const P = [];
  const L = uniform(r, 3, 12), W = uniform(r, 0.2, 0.5), H = uniform(r, 0.1, 0.3), dia = uniform(r, 0.012, 0.032);
  const hb = sp.bearers ? uniform(r, 0.06, 0.10) : 0;
  if (hb > 0) for (const f of [-0.4, 0, 0.4]) box(P, f * L, 0, 0, hb, 0.08, W + 0.1, 'timber');
  box(P, 0, 0, hb, hb + H - dia, L, W, 'rebar');
  const nt = clampInt(Math.floor(W / (1.25 * dia)), 2, 16);
  for (let i = 0; i < nt; i++) {
    const lv = -W / 2 + dia / 2 + (i * (W - dia)) / (nt - 1);
    const len = L - uniform(r, 0, 0.15);
    cylU(P, uniform(r, -0.04, 0.04), lv, hb + H - dia / 2, len, dia, 'rebar');
  }
  return P;
}

function blockPallet(r, sp) {
  const P = [];
  const L = uniform(r, 1.0, 1.2), W = uniform(r, 1.0, 1.2), H = uniform(r, 0.5, 1.2), hp = uniform(r, 0.12, 0.15);
  const B = BLOCKS[sp.block];
  pallet(P, L, W, hp);
  const inset = uniform(r, 0.0, 0.05);
  const nc = Math.max(1, Math.floor((H - hp) / B.course));
  for (let i = 0; i < nc; i++) {
    const z = hp + i * B.course;
    box(P, 0, 0, z, z + B.course - 0.004, L - 2 * inset, W - 2 * inset, B.mat);
  }
  return P;
}

function bagPile(r, sp) {
  const P = [];
  const L = uniform(r, 0.8, 1.6), W = uniform(r, 0.5, 1.2), H = uniform(r, 0.12, 0.9), t = uniform(r, 0.10, 0.15);
  let base = 0;
  if (sp.pallet) {
    base = uniform(r, 0.12, 0.15);
    pallet(P, L + 0.04, W + 0.04, base);
  }
  const nu = Math.max(1, Math.round(L / 0.62));
  const nv = Math.max(1, Math.round(W / 0.45));
  const bl = L / nu;
  const bw = W / nv;
  const nl = clampInt((H - base) / t, 1, 7);
  const mat = BAG_MATS[sp.bag];
  for (let l = 0; l < nl; l++) {
    const z = base + l * t;
    for (let i = 0; i < nu; i++) {
      for (let j = 0; j < nv; j++) {
        const gone = l === nl - 1 && nl > 1 && r() < 0.3;        // some bags of the top layer already used
        const du = uniform(r, -0.02, 0.02), dv = uniform(r, -0.02, 0.02), dy = uniform(r, -0.06, 0.06);
        if (gone) continue;
        box(P, -L / 2 + (i + 0.5) * bl + du, -W / 2 + (j + 0.5) * bw + dv, z, z + t - 0.006, bl - 0.03, bw - 0.03,
          mat, dy);
      }
    }
  }
  return P;
}

function materialStack(r, sp) {
  if (sp.sub === 'rebar_bundle') return rebarBundle(r, sp);
  if (sp.sub === 'block_pallet') return blockPallet(r, sp);
  return bagPile(r, sp);
}

function timberStack(r, sp) {
  const P = [];
  const [bw, bh] = TIMBER_SECTIONS[sp.section];
  const L = uniform(r, 2.0, 4.0), W = uniform(r, 0.4, 1.0), H = uniform(r, 0.15, 0.8), gap = uniform(r, 0, 0.02);
  const hb = sp.bearers ? uniform(r, 0.06, 0.10) : 0;
  const nb = clampInt(Math.floor((W + gap) / (bw + gap)), 2, 6);
  const Wr = nb * bw + (nb - 1) * gap;
  const nl = clampInt((H - hb) / bh, 1, 8);
  if (hb > 0) for (const f of [-0.35, 0.35]) box(P, f * L, 0, 0, hb, 0.08, Wr + 0.1, 'timber');
  for (let l = 0; l < nl; l++) {
    const z = hb + l * bh;
    for (let i = 0; i < nb; i++) {
      const gone = l === nl - 1 && nl > 1 && r() < 0.25;
      const len = L - uniform(r, 0, 0.25), du = uniform(r, -0.06, 0.06), dy = uniform(r, -0.012, 0.012);
      if (gone) continue;
      box(P, du, -Wr / 2 + bw / 2 + i * (bw + gap), z, z + bh - 0.002, len, bw, 'timber', dy);
    }
  }
  return P;
}

function worker(r, sp) {
  const P = [];
  const H = uniform(r, 1.6, 1.9);
  const legW = uniform(r, 0.13, 0.16), legD = uniform(r, 0.14, 0.17), legGap = uniform(r, 0.02, 0.05);
  const tW = uniform(r, 0.36, 0.42), tD = uniform(r, 0.20, 0.25);
  const aW = uniform(r, 0.075, 0.09), aD = uniform(r, 0.09, 0.11);
  const rh = uniform(r, 0.095, 0.11), hh = uniform(r, 0.10, 0.13), rim = uniform(r, 0.025, 0.04);
  const zHip = 0.47 * H;
  const zSh = 0.81 * H;
  for (const s of [-1, 1]) {
    const lv = s * (legGap / 2 + legW / 2);
    box(P, 0.03, lv, 0, 0.065, 0.26, legW + 0.01, 'rubber');                 // boots
    box(P, 0, lv, 0.065, zHip + 0.02, legD, legW, sp.trousers);              // legs
    const la = s * (tW / 2 + aW / 2 + 0.012);
    box(P, 0, la, 0.47 * H, zSh, aD, aW, sp.shirt);                           // arms (sleeves)
    box(P, 0, la, 0.41 * H, 0.47 * H, aD - 0.01, aW - 0.005, sp.skin);        // hands
  }
  box(P, 0, 0, zHip, zSh, tD, tW, sp.shirt);                                  // torso
  box(P, 0, 0, 0.52 * H, zSh - 0.015, tD + 0.02, tW + 0.02, sp.vest);         // hi-vis vest
  for (const f of [0.60, 0.69]) box(P, 0, 0, f * H, f * H + 0.045, tD + 0.026, tW + 0.026, 'worker_vest_band');
  cylZ(P, 0, 0, zSh, H - hh + 0.015, 2 * rh, sp.skin);                       // head
  cylZ(P, 0, 0, H - hh, H, 2 * (rh + rim), sp.helmet);                       // helmet shell
  cylZ(P, 0.015, 0, H - hh, H - hh + 0.014, 2 * (rh + rim) + 0.05, sp.helmet);   // brim, wider at the front
  return P;
}

function wheelbarrow(r, sp) {
  const P = [];
  const Dw = uniform(r, 0.34, 0.40), ww = uniform(r, 0.08, 0.10);
  const Lt = uniform(r, 0.72, 0.85), Wt = uniform(r, 0.55, 0.64), Dt = uniform(r, 0.20, 0.26);
  const zr = uniform(r, 0.55, 0.62), total = uniform(r, 1.40, 1.50), hs = uniform(r, 0.24, 0.28);
  const tw = 0.012;
  const frame = sp.frame || sp.tray;
  const luW = Lt / 2 + Dw / 2 - 0.03;            // the wheel, tucked under the tray's nose
  const front = luW + Dw / 2;
  const rear = front - total;
  const zt = zr - Dt;                            // tray bottom
  const zh = zt - 0.025;                         // handle tubes, just under the tray
  box(P, 0, 0, zt, zt + tw, Lt, Wt, sp.tray);                                       // tray bottom
  box(P, Lt / 2 - tw / 2, 0, zt, zr, tw, Wt, sp.tray);                              // front and back walls
  box(P, -Lt / 2 + tw / 2, 0, zt, zr, tw, Wt, sp.tray);
  for (const s of [-1, 1]) box(P, 0, s * (Wt / 2 - tw / 2), zt, zr, Lt - 2 * tw, tw, sp.tray);   // side walls
  if (sp.fill) box(P, 0, 0, zt + tw, zr - uniform(r, 0.03, 0.08), Lt - 2 * tw - 0.004, Wt - 2 * tw - 0.004, sp.fill);
  const hf = luW - 0.06;                         // front ends of the handle tubes (cross bar)
  const gripL = 0.13;
  for (const s of [-1, 1]) {
    cylU(P, 0.5 * (hf + rear + gripL / 2), s * hs, zh, hf - (rear + gripL / 2), 0.035, frame);   // handle tube
    cylU(P, rear + gripL / 2, s * hs, zh, gripL, 0.042, 'plastic_black');                         // grip
    box(P, -Lt / 2 + 0.10, s * (hs - 0.02), 0, zh, 0.03, 0.03, frame);                            // leg
    box(P, -Lt / 2 + 0.10, s * (hs - 0.02), 0, 0.012, 0.08, 0.05, frame);                         // foot
    box(P, luW - 0.03, s * (ww / 2 + 0.02), Dw / 2 - 0.02, zh, 0.08, 0.012, frame);                // fork
  }
  box(P, hf, 0, zh - 0.0175, zh + 0.0175, 0.03, 2 * hs, frame);                     // cross bar
  cylU(P, luW, 0, Dw / 2, ww + 0.06, 0.02, 'steel_galv', Math.PI / 2);              // axle
  cylU(P, luW, 0, Dw / 2, ww, Dw, 'rubber', Math.PI / 2);                           // tyre
  cylU(P, luW, 0, Dw / 2, ww + 0.012, 0.45 * Dw, 'steel_galv', Math.PI / 2);        // hub
  return P;
}

function bucket(r, sp) {
  const P = [];
  let lu = 0;
  let lv = 0;
  let prevLip = 0;
  for (let i = 0; i < sp.n; i++) {
    const dia = uniform(r, 0.28, 0.34), h = uniform(r, 0.27, 0.36);
    const lip = dia + 0.02;
    if (i > 0) {
      lu += prevLip / 2 + lip / 2 + uniform(r, 0.01, 0.06);
      lv = uniform(r, -0.08, 0.08);
    }
    cylZ(P, lu, lv, 0, h - 0.025, dia, sp.mat);
    cylZ(P, lu, lv, h - 0.025, h, lip, sp.mat);
    prevLip = lip;
  }
  return P;
}

function debrisPile(r) {
  const P = [];
  const A = uniform(r, 0.6, 1.5) / 2, B = uniform(r, 0.6, 1.5) / 2, H = uniform(r, 0.2, 0.5);
  box(P, 0, 0, 0, uniform(r, 0.04, 0.08), 2 * A, 2 * B, 'debris');                   // the spread-out base: the pile
  const n = integer(r, 4, 10);
  for (let i = 0; i < n; i++) {
    const rr = i === 0 ? 0 : Math.sqrt(r()) * 0.7;
    const th = uniform(r, 0, TAU);
    const sx = uniform(r, 0.10, 0.40), sy = uniform(r, 0.08, 0.35);
    const h = i === 0 ? H : Math.max(0.05, H * (1 - (0.65 * rr) / 0.7) * uniform(r, 0.55, 1.0));
    const u = r();
    const mat = u < 0.6 ? 'debris' : u < 0.75 ? 'debris_dark' : u < 0.9 ? 'block_brick' : 'timber';
    const dyaw = uniform(r, 0, Math.PI);
    // every chunk lies on the base, so the pile is the drawn size: its centre is held in by its half extent (at most
    // hypot(0.40, 0.35) / 2 = 0.27 m, under the smallest half side, 0.30 m)
    const cd = Math.abs(Math.cos(dyaw)), sd = Math.abs(Math.sin(dyaw));
    const eu = (cd * sx + sd * sy) / 2, ev = (sd * sx + cd * sy) / 2;
    box(P, clamp(rr * A * Math.cos(th), eu - A, A - eu), clamp(rr * B * Math.sin(th), ev - B, B - ev), 0, h, sx, sy,
      mat, dyaw);
  }
  return P;
}

function cableReel(r, sp) {
  const P = [];
  const D = uniform(r, 0.6, 0.9), Wd = uniform(r, 0.38, 0.62), tf = uniform(r, 0.03, 0.05);
  const Dc = D * uniform(r, 0.70, 0.88);
  if (sp.upright) {                                // standing on its flanges, the axis level along u
    for (const s of [-1, 1]) cylU(P, s * (Wd / 2 - tf / 2), 0, D / 2, tf, D, sp.flange);
    cylU(P, 0, 0, D / 2, Wd - 2 * tf, Dc, sp.cable);
    cylU(P, 0, 0, D / 2, Wd + 0.02, 0.08, 'steel_dark');
  } else {                                         // lying flat
    cylZ(P, 0, 0, 0, tf, D, sp.flange);
    cylZ(P, 0, 0, Wd - tf, Wd, D, sp.flange);
    cylZ(P, 0, 0, tf, Wd - tf, Dc, sp.cable);
    cylZ(P, 0, 0, 0, Wd + 0.01, 0.08, 'steel_dark');
  }
  return P;
}

const at = (list, r) => list[integer(r, 0, list.length)];
const gridYaw = (r) => (r() < 0.5 ? integer(r, 0, 2) * (Math.PI / 2) : uniform(r, 0, Math.PI));
const anyYaw = (r) => uniform(r, 0, TAU);

/** Per kind: spec(rng) = the choices drawn once per item (a fixed number of draws), make(rng, spec), yaw(rng). */
const BUILDERS = {
  panel_stack: {
    spec: (r) => ({ pal: integer(r, 0, PANEL_MATS.length), bearers: r() < 0.5 }),
    make: panelStack, yaw: gridYaw,
  },
  material_stack: {
    spec: (r) => {
      const u = r();
      const W = CLUTTER_PARAMS.materialSub;
      const sub = u < W.rebar_bundle ? 'rebar_bundle' : u < W.rebar_bundle + W.block_pallet ? 'block_pallet' : 'bags';
      const bearers = r() < 0.6;
      const block = integer(r, 0, BLOCKS.length);
      const bag = integer(r, 0, BAG_MATS.length);
      const onPallet = r() < 0.5;
      return { sub, bearers, block, bag, pallet: onPallet };
    },
    make: materialStack, yaw: gridYaw,
  },
  timber_stack: {
    spec: (r) => ({ section: integer(r, 0, TIMBER_SECTIONS.length), bearers: r() < 0.5 }),
    make: timberStack, yaw: gridYaw,
  },
  worker: {
    spec: (r) => ({ trousers: at(TROUSER_MATS, r), shirt: at(SHIRT_MATS, r), vest: at(VEST_MATS, r),
      skin: at(SKIN_MATS, r), helmet: at(HELMET_MATS, r) }),
    make: worker, yaw: anyYaw,
  },
  wheelbarrow: {
    spec: (r) => {
      const tray = at(TRAY_MATS, r);
      const dark = r() < 0.5;
      const f1 = r();
      const f2 = r();
      return { tray, frame: dark ? 'steel_dark' : null, fill: f1 < 0.35 ? (f2 < 0.5 ? 'sand' : 'debris') : null };
    },
    make: wheelbarrow, yaw: anyYaw,
  },
  bucket: {
    spec: (r) => {
      const u = r();
      return { mat: u < 0.55 ? 'plastic_black' : u < 0.8 ? 'plastic_orange' : 'steel_galv', n: r() < 0.65 ? 1 : 2 };
    },
    make: bucket, yaw: anyYaw,
  },
  debris: { spec: () => ({}), make: debrisPile, yaw: anyYaw },
  cable_reel: {
    spec: (r) => ({ upright: r() < 0.6, flange: r() < 0.7 ? 'reel_wood' : 'steel_galv',
      cable: r() < 0.7 ? 'plastic_black' : 'plastic_orange' }),
    make: cableReel, yaw: (r) => (r() < 0.3 ? integer(r, 0, 2) * (Math.PI / 2) : uniform(r, 0, TAU)),
  },
};

function placeItem(ctx, kind, rng) {
  const B = BUILDERS[kind];
  const spec = B.spec(rng);
  for (let t = 0; t < CLUTTER_PARAMS.tries; t++) {
    ctx.tries++;
    const p = ctx.samplePoint(rng);
    if (!p) continue;
    const yaw = B.yaw(rng);
    const g = frameParts(B.make(rng, spec), p[0], p[1], yaw, ctx.zb);
    if (g.z1 > ctx.ceil + 1e-9) continue;
    if (!ctx.fits(g.obb, g.z0, g.z1)) continue;
    ctx.add(g.obb);
    return { ...g, subkind: kind === 'material_stack' ? spec.sub : null };
  }
  return null;
}

function propParts(P, lu, lv, H, sp) {
  const Q = CLUTTER_PARAMS.prop;
  const split = Math.min(sp.split, H - Q.splitTopClear);
  const hc = Q.collarH / 2;
  box(P, lu, lv, 0, sp.ph, sp.plate, sp.plate, sp.mat);                                    // base plate
  box(P, lu, lv, sp.ph, split - hc, sp.ts, sp.ts, sp.mat);                                // outer tube
  box(P, lu, lv, split - hc, split + hc, sp.ts + 0.024, sp.ts + 0.024, 'steel_dark');     // collar
  const inner = Q.innerScale * sp.ts;
  box(P, lu, lv, split + hc, H - sp.ph, inner, inner, sp.galv ? 'steel_galv' : sp.mat);  // inner tube
  box(P, lu, lv, H - sp.ph, H, sp.plate, sp.plate, sp.mat);                               // head plate
}

function placeField(ctx, rng) {
  const Q = CLUTTER_PARAMS.prop;
  const sp = { mat: at(PROP_MATS, rng), galv: rng() < Q.galvP, ts: uniform(rng, Q.tube[0], Q.tube[1]),
    plate: uniform(rng, Q.plate[0], Q.plate[1]), ph: uniform(rng, Q.plateH[0], Q.plateH[1]),
    split: uniform(rng, Q.split[0], Q.split[1]) };
  for (let t = 0; t < CLUTTER_PARAMS.tries; t++) {
    ctx.tries++;
    const p = ctx.samplePoint(rng);
    if (!p) continue;
    const yaw = rng() < Q.alignedP ? integer(rng, 0, 2) * (Math.PI / 2) : uniform(rng, 0, Math.PI);
    const Lr = uniform(rng, Q.side[0], Q.side[1]), Wr = uniform(rng, Q.side[0], Q.side[1]);
    const gx = uniform(rng, Q.grid[0], Q.grid[1]), gy = uniform(rng, Q.grid[0], Q.grid[1]);
    const nu = Math.max(1, Math.floor((Lr - sp.plate) / gx) + 1);
    const nv = Math.max(1, Math.floor((Wr - sp.plate) / gy) + 1);
    const hu = ((nu - 1) * gx + sp.plate) / 2;
    const hv = ((nv - 1) * gy + sp.plate) / 2;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const cand = hu >= hv ? { cx: p[0], cy: p[1], ux: c, uy: s, a: hu, b: hv }
      : { cx: p[0], cy: p[1], ux: -s, uy: c, a: hv, b: hu };
    if (!ctx.clearOfItems(cand)) continue;                 // the field is a zone: no item, no keepOut disc in it
    const local = [];
    let props = 0;
    for (let i = 0; i < nu && props < Q.maxPerField; i++) {
      for (let j = 0; j < nv && props < Q.maxPerField; j++) {
        const lu = -((nu - 1) * gx) / 2 + i * gx;
        const lv = -((nv - 1) * gy) / 2 + j * gy;
        const x = p[0] + lu * c - lv * s;
        const y = p[1] + lu * s + lv * c;
        // each prop keeps the floor and obstacle rules on its own (sim_render: a prop's plate and tube)
        const plate = { cx: x, cy: y, ux: c, uy: s, a: sp.plate / 2, b: sp.plate / 2 };
        if (!ctx.clearOfStructure(plate, ctx.zb, ctx.ceil)) continue;
        const top = ctx.propTop(x, y, yaw, sp.plate);
        if (!(top - ctx.zb >= Q.minHeight)) continue;
        propParts(local, lu, lv, top - ctx.zb, sp);
        props++;
      }
    }
    if (props < Math.max(Q.minProps, Math.ceil(Q.coverMin * Math.min(nu * nv, Q.maxPerField)))) continue;
    const g = frameParts(local, p[0], p[1], yaw, ctx.zb);
    // the page builds one collision box from the field's obb: it keeps the floor rules as a whole (no box past a
    // slab edge, over an opening or over a lowered slab); columns, walls and stairs may stand inside it
    if (!ctx.clearOfLowFloor(g.obb) || !ctx.floorOk(g.obb)) continue;
    ctx.add(g.obb);
    return { ...g, subkind: null, props };
  }
  return null;
}

/**
 * The count of a kind of weight w on a storey of T items, by seeded stochastic rounding: floor(T w), plus one when the
 * draw of the kind's own count stream rng is below the fraction (so the expected count is exactly T w).
 */
function kindCount(T, w, rng) {
  const x = T * (Number.isFinite(w) ? w : 0);
  const n = Math.floor(x + 1e-9);
  return n + (rng() < x - n ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------ the layout

/**
 * Whether the formwork of the slab above storey k stands: the only place for standing props, which exist to hold it
 * (the user's correction of 1 Dec 2026: no props under a concrete ceiling). Model 2: a stages.SHORING_STATES storey,
 * i.e. 'formwork_deck', the whole storey in formwork before the pour (the user's confirmation of 1 Dec 2026). Legacy
 * (stages.resolveStates, tests only): a 'formwork' storey whose slab above exists.
 */
function slabFormworkAbove(eff, k) {
  const state = Array.isArray(eff.state) ? eff.state[k] : undefined;
  if (eff.model === 2) return SHORING_STATES.includes(state);
  return state === 'formwork' && Boolean(Array.isArray(eff.slabAbove) && eff.slabAbove[k]);
}

/**
 * The site clutter of a scene in its current states (see the header for the rules, sizes and seeds).
 * Returns {items, perStorey, seed, sceneSeed}.
 * Two options narrow a layout (a replay lays its clutter on the camera storey only, never as a prop field):
 * excludeKinds (string[]) drops kinds from those laid out (from opts.kinds when that is given; no count is drawn for
 * them), and onlyStoreys (number[]) lays out those storeys only (the others: perStorey[k].skipped 'not_selected').
 * Each storey and each kind has its own seed stream, so a storey's items do not depend on onlyStoreys; the ids
 * still count from firstId over the items laid out.
 */
export function clutterLayout(scene, effective, opts = {}) {
  const sc = scene && typeof scene === 'object' ? scene : {};
  const storeys = Array.isArray(sc.storeys) ? sc.storeys : [];
  const elements = Array.isArray(sc.elements) ? sc.elements : [];
  const eff = effective && typeof effective === 'object'
    ? effective
    : resolveStates(storeys, storeys.map(() => 'concrete'), true);
  const o = opts && typeof opts === 'object' ? opts : {};
  const P = CLUTTER_PARAMS;
  const seed = Number.isFinite(Number(o.seed)) ? Number(o.seed) : 0;
  const sceneSeed = pick(o.sceneSeed, eff.sceneSeed, eff.seed, sc.seed);
  let density = o.density === undefined || o.density === null ? P.density : Number(o.density);
  if (!Number.isFinite(density)) density = P.density;
  density = clamp(density, 0, P.densityMax);
  const kinds = new Set(Array.isArray(o.kinds) ? o.kinds.filter((k) => CLUTTER_KINDS.includes(k)) : CLUTTER_KINDS);
  if (Array.isArray(o.excludeKinds)) for (const k of o.excludeKinds) kinds.delete(k);
  const onlyStoreys = Array.isArray(o.onlyStoreys) ? new Set(o.onlyStoreys.map(Number)) : null;
  const firstId = Number.isInteger(o.firstId) ? o.firstId : elements.length;
  const keepOut = (Array.isArray(o.keepOut) ? o.keepOut : [])
    .filter((d) => d && finite(d.x) && finite(d.y) && finite(d.r) && Number(d.r) > 0)
    .map((d) => ({ storey: Number.isInteger(d.storey) ? d.storey : null, x: Number(d.x), y: Number(d.y), r: Number(d.r) }));
  const skipProps = new Set((Array.isArray(o.skipPropStoreys) ? o.skipPropStoreys : []).map(Number));
  const slabAbove = Array.isArray(eff.slabAbove) ? eff.slabAbove : [];
  const floorOk = Array.isArray(eff.floor) ? eff.floor : storeys.map((_, k) => k === 0 || Boolean(slabAbove[k - 1]));

  const solids = sceneSolids(sc, eff, sceneSeed);
  const base = seedFor(seedFor(sceneSeed, 'clutter'), seed);
  const out = [];
  const perStorey = {};
  for (let k = 0; k < storeys.length; k++) {
    const st = storeys[k] || {};
    const rec = { floor_m2: 0, target: 0, counts: {}, placed: 0, tries: 0, props: 0, skipped: null };
    perStorey[k] = rec;
    if (onlyStoreys && !onlyStoreys.has(k)) {
      rec.skipped = 'not_selected';
      continue;
    }
    const ft = Number(st.floor_top);
    if (!Number.isFinite(ft)) {
      rec.skipped = 'no_floor_top';
      continue;
    }
    const F = floorModel(solids.slabs, k, ft);
    rec.floor_m2 = F.levelArea;
    if (!floorOk[k] || !F.level.length) {
      rec.skipped = 'no_floor';
      continue;
    }
    // the storey's ceiling: a cast slab above or, on a formwork_deck storey, its slab formwork (stages.ceilingAbove);
    // the floor (floorOk above) and the existing slabs and beams still follow slabAbove
    const hasAbove = ceilingAbove(eff, k);
    const soffit = finite(st.soffit) ? Number(st.soffit) : finite(st.next_elevation) ? Number(st.next_elevation) : Infinity;
    if (hasAbove && soffit - ft < P.minHeadroom) {
      rec.skipped = 'low_headroom';
      continue;
    }
    if (skipProps.has(k) && !solids.boxes.some((b) => b.prop && b.storey === k)) {
      rec.skipped = 'shoring_not_in_scene';
      continue;
    }
    if (!(density > 0)) continue;
    const ceil = hasAbove ? soffit - P.ceilingGap : Infinity;
    const ko = keepOut.filter((d) => d.storey === null || d.storey === k);
    const ctx = new StoreyContext(k, ft, ceil, F, solids, hasAbove, soffit, ko);
    const T = Math.round((density * F.levelArea) / 100);
    const storeySeed = seedFor(base, k);
    for (const kind of CLUTTER_KINDS) {
      if (!kinds.has(kind)) continue;
      const kindSeed = seedFor(storeySeed, kind);
      const countRng = mulberry32(seedFor(kindSeed, 'count'));
      if (kind === 'prop_field') {
        if (!hasAbove || !slabFormworkAbove(eff, k) || skipProps.has(k)) continue;
        const nf = integer(countRng, P.prop.fields[0], P.prop.fields[1]);
        rec.counts[kind] = nf;
        rec.target += nf;
        for (let j = 0; j < nf; j++) {
          const g = placeField(ctx, mulberry32(seedFor(kindSeed, j)));
          if (!g) continue;
          rec.props += g.props;
          out.push({ kind, subkind: null, storey: k, g });
        }
        continue;
      }
      const n = kindCount(T, WEIGHTS[kind], countRng);
      rec.counts[kind] = n;
      rec.target += n;
      for (let j = 0; j < n; j++) {
        const g = placeItem(ctx, kind, mulberry32(seedFor(kindSeed, j)));
        if (g) out.push({ kind, subkind: g.subkind, storey: k, g });
      }
    }
    rec.tries = ctx.tries;
  }
  const items = out.map((it, i) => ({
    id: firstId + i, kind: it.kind, subkind: it.subkind, storey: it.storey, cls: KIND_CLS[it.kind],
    obb: it.g.obb, z0: it.g.z0, z1: it.g.z1, parts: it.g.parts,
  }));
  for (const it of items) perStorey[it.storey].placed++;
  return { items, perStorey, seed, sceneSeed: sceneSeed === undefined ? null : sceneSeed };
}
