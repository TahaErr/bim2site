// Tests of the replay kind 'plan' in datagen_run.js (the samedata copy; plan Task 6): a shared plan (format
// samedata-plan/1, scripts/samedata/plan.py) read as a replay table. Since 13 Dec 2026 (M5 Task 29, design 5.12) also
// the plan's run without site content: its dataset <plan>_nosite, its config, its draws and meta.replay, and the resume
// of configs stored before the variant. Run from the project root: node --test "scripts/samedata/sim3d/web/*.test.mjs".
// Synthetic plans and scenes, apart from the id and four camera poses of the base scene.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BYTES_PER_FRAME, REPLAY_KINDS, PLAN_FORMAT, isPlanTable, planRow, heightProblem, cropShares, planStoreysProblem, replayPlan,
  drawForReplay, replayInfo, buildReplayConfig, replayConfigProblems, frameMeta, describeInstances, frameKey, planRemaining,
  listDigest, nameProblem,
} from './datagen_run.js';
import * as RUN from './datagen_run.js';
import { DEFAULT_CAMERA } from './datagen_math.js';
import { resolveStoreys } from './stages.js';

const SHA_P = 'c3'.repeat(32), SHA_Q = 'd4'.repeat(32);
const STOREYS6 = Array.from({ length: 6 }, (_, k) => ({ index: k, name: `K${k}`, elevation: 3 * k, floor_top: 3 * k, soffit: 3 * k + 2.7 }));
// a draw's storey records as plan.py keeps them (frame_ref.STOREY_FIELDS of the frame records): the page's effective states
const effOf = (storeys, sd) => resolveStoreys(storeys, sd.requested, { mixed: sd.mixed });
const recordsOf = (eff) => eff.state.map((state, k) => ({ index: k, state, slab_above: eff.slabAbove[k], floor: eff.floor[k],
  mixed: eff.mixed[k] ?? null }));
const DRAW_A = { seeds: { geometry: 1300802063, plywood: 1889382428, clutter: 3760390672 }, sun_elevation: 74.59518847055733,
  sun_azimuth: 261.1022325139493, clutter_density: 1.6375134006142615,
  requested: ['concrete', 'concrete', 'concrete', 'stripping', 'formwork_deck', 'empty'],
  mixed: [null, null, null, { share: 0.5463446246460081, frontDir: 0.12102478279084246, halfShare: 0.11734958742745222, frontSeed: 1945019518 },
    null, null] };
const DRAW_B = { seeds: { geometry: 11, plywood: 22, clutter: 33 }, sun_elevation: 30.5, sun_azimuth: 12.25, clutter_density: 2.5,
  requested: ['concrete', 'concrete', 'concrete', 'concrete', 'concrete', 'concrete'], mixed: [null, null, null, null, null, null] };

// a shared plan in plan.py's shape (spec 5.1; draws {key, scene_draw, storeys}): two draws, a walk and a tour row of
// draw 0, a target and a drone row of draw 1
function samePlan() {
  return { format: 'samedata-plan/1', name: 'night-a', scene_id: 'e5127354c1703815', dataset: 'gercekci-v2', config_sha256: 'ab'.repeat(32),
    draws: [{ key: 'c029_d03', scene_draw: structuredClone(DRAW_A), storeys: recordsOf(effOf(STOREYS6, DRAW_A)) },
      { key: 'c000_d00', scene_draw: structuredClone(DRAW_B), storeys: recordsOf(effOf(STOREYS6, DRAW_B)) }],
    frames: [
      { key: 'c029_f0015', draw: 0, source: 'dataset', kind: 'walk', camera_storey: 3,
        pose: { x: 50.1, y: 20.2, z: 11.456, h: 1.456, yaw_deg: 12.5, pitch_deg: 2.1, roll_deg: -0.4 }, exposure: 0.8123 },
      { key: 'c000_f0000', draw: 1, source: 'dataset', kind: 'target', camera_storey: 1,
        pose: { x: 56.150889347955165, y: 27.328343582957334, z: 5.076926965708845, h: 1.4769269657088444, yaw_deg: 83.99942834459296,
          pitch_deg: 1.7777486223479742, roll_deg: -1.3638894196491986 }, exposure: 1.0040354249639343 },
      { key: 'c000_f0021', draw: 1, source: 'dataset', kind: 'drone', camera_storey: null,
        pose: { x: 54.82268187808851, y: 26.898857044887915, z: 22.978817016258837, h: null, yaw_deg: 160.42775058371646,
          pitch_deg: 26.139617208391428, roll_deg: 0 }, exposure: 0.95 },
      { key: 'jackal-a-0003', draw: 0, source: 'tour', kind: 'jackal', camera_storey: 0,
        pose: { x: 40, y: 10, z: 0.62, h: 0.62, yaw_deg: -90, pitch_deg: 0, roll_deg: 0 }, exposure: 0.9 },
    ] };
}
const withFrame = (plan, i, change) => ({ ...plan, frames: plan.frames.map((f, k) => (k === i ? change(structuredClone(f)) : f)) });

// two storeys: columns 0 and 1 and wall 2 on storey 1 (6 a wall with no plan box), a slab, a stair and column 5 on storey 0
function tinyScene() {
  const obb = (cx, cy, a = 0.3, b = 0.3) => ({ cx, cy, ux: 1, uy: 0, a, b });
  const model = {
    storeys: [{ index: 0, name: 'Zemin', elevation: 0, floor_top: 0, soffit: 2.7 }, { index: 1, name: 'Kat 1', elevation: 3, floor_top: 3, soffit: 5.7 }],
    elements: [
      { id: 0, role: 'column', storey: 1, z0: 3, z1: 5.7, obb: obb(2, 1) },
      { id: 1, role: 'column', storey: 1, z0: 3, z1: 5.7, obb: obb(6, 1) },
      { id: 2, role: 'wall', storey: 1, z0: 3, z1: 5.7, obb: obb(9, 2, 1.0, 0.1) },
      { id: 3, role: 'slab', storey: 1, z0: 2.8, z1: 3, obb: null, footprint: [[0, 0], [10, 0], [10, 5], [0, 5]], holes: [] },
      { id: 4, role: 'stair', storey: 0, z0: 0, z1: 3, obb: obb(8, 4, 1, 0.6) },
      { id: 5, role: 'column', storey: 0, z0: 0, z1: 2.7, obb: obb(2, 1) },
      { id: 6, role: 'wall', storey: 1, z0: 3, z1: 5.7, obb: null },
    ],
    bounds: { min: [-1, -1, -0.2], max: [12, 7, 6] },
  };
  const eff = { ...resolveStoreys(model.storeys, ['concrete', 'concrete'], { mixed: [] }), element: new Map(), sceneSeed: 11 };
  return { model, eff, info: describeInstances({ model, eff }), byId: new Map(model.elements.map((e) => [e.id, e])) };
}
function tinyPlan() {
  const sd = { seeds: { geometry: 7, plywood: 8, clutter: 9 }, sun_elevation: 40, sun_azimuth: 120, clutter_density: 1.2,
    requested: ['concrete', 'concrete'], mixed: [null, null] };
  const storeys = [{ index: 0, state: 'concrete', slab_above: true, floor: true, mixed: null },
    { index: 1, state: 'concrete', slab_above: true, floor: true, mixed: null }];
  return { format: 'samedata-plan/1', name: 'tiny', scene_id: '0123456789abcdef', dataset: 'gercekci-v2', config_sha256: 'ab'.repeat(32),
    draws: [{ key: 'c000_d00', scene_draw: sd, storeys }],
    frames: [
      { key: 'c000_f0000', draw: 0, source: 'dataset', kind: 'target', camera_storey: 1,
        pose: { x: 3, y: 4, z: 4.4, h: 1.4, yaw_deg: 15, pitch_deg: 1.5, roll_deg: -0.5 }, exposure: 0.85 },
      { key: 'c000_f0001', draw: 0, source: 'dataset', kind: 'drone', camera_storey: null,
        pose: { x: 5, y: -8, z: 14, h: null, yaw_deg: 90, pitch_deg: 30, roll_deg: 0 }, exposure: 1.1 },
    ] };
}

test('replayPlan: a plan is a replay of kind plan whose rows are sorted by draw, then row', () => {
  const plan = samePlan();
  assert.equal(PLAN_FORMAT, 'samedata-plan/1');
  assert.ok(REPLAY_KINDS.includes('plan') && REPLAY_KINDS.includes('twin') && REPLAY_KINDS.includes('mixed'));
  assert.equal(isPlanTable(plan), true);
  assert.equal(isPlanTable({ ...plan, format: 'cmp728-replay/1' }), false);
  assert.equal(isPlanTable(null), false);
  assert.deepEqual(replayPlan(plan), [[0, 0], [0, 3], [1, 1], [1, 2]].map(([draw, r]) => (
    { combo: 0, frame: r, draw, mode: 'plan', cameraStorey: plan.frames[r].camera_storey, row: r })));
  // every row once, stored as c000/f<row:04d>, and a resume skips the saved ones
  assert.deepEqual(replayPlan(plan).map(frameKey), ['c000/f0000', 'c000/f0003', 'c000/f0001', 'c000/f0002']);
  assert.deepEqual(planRemaining(replayPlan(plan), { c000: [3, 1] }).map((e) => e.row), [0, 2]);
  // 1500 rows over the two draws: sorted by (draw, row), each row once
  const big = { ...samePlan(), frames: Array.from({ length: 1500 }, (_, i) => ({ ...samePlan().frames[1], key: `k${i}`, draw: (i * 7) % 2 })) };
  const jobs = replayPlan(big);
  assert.deepEqual(jobs.map((e) => e.row).sort((a, b) => a - b), big.frames.map((_, i) => i));
  for (let i = 1; i < jobs.length; i++) assert.ok(jobs[i - 1].draw < jobs[i].draw || (jobs[i - 1].draw === jobs[i].draw && jobs[i - 1].row < jobs[i].row));
  assert.ok(jobs.every((e) => e.draw === big.frames[e.row].draw));
  // broken plans: no frame list, a draw index outside the list, a key twice, a broken scene draw
  assert.throws(() => replayPlan({ ...plan, frames: null }), /Plan/);
  assert.throws(() => replayPlan(withFrame(plan, 1, (f) => ({ ...f, draw: 2 }))), /çizim/);
  assert.throws(() => replayPlan(withFrame(plan, 1, (f) => ({ ...f, key: 'c029_f0015' }))), /anahtar/);
  assert.throws(() => replayPlan({ ...plan, draws: [plan.draws[0], { ...plan.draws[1], scene_draw: { ...DRAW_B, mixed: [null] } }] }), /çizim/);
  assert.throws(() => replayPlan({ ...plan, draws: [] }), /çizim/);
  assert.throws(() => replayPlan({ ...plan, scene_id: 'E5127354C1703815' }), /sahne/);
  // a draw needs its key and its storey records, one per storey of its scene_draw
  const { key, ...noKey } = plan.draws[1];
  assert.throws(() => replayPlan({ ...plan, draws: [plan.draws[0], noKey] }), /çizim 1/);
  const { storeys, ...noStoreys } = plan.draws[1];
  assert.throws(() => replayPlan({ ...plan, draws: [plan.draws[0], noStoreys] }), /çizim 1/);
  assert.throws(() => replayPlan({ ...plan, draws: [plan.draws[0], { ...plan.draws[1], storeys: plan.draws[1].storeys.slice(1) }] }), /çizim 1/);
});

test('planRow: a drone row (camera storey null, h null) is accepted and takes no camera storey', () => {
  const plan = samePlan();
  assert.equal(replayPlan(plan).find((e) => e.row === 2).cameraStorey, null);
  assert.deepEqual(planRow(plan, 2), { row: 2, key: 'c000_f0021', draw: 1, source: 'dataset', kind: 'drone', cameraStorey: null, drone: true,
    pose: plan.frames[2].pose, exposure: 0.95 });
  assert.deepEqual(Object.keys(planRow(plan, 2).pose), ['x', 'y', 'z', 'h', 'yaw_deg', 'pitch_deg', 'roll_deg']);
  // a ground row: its camera storey and h
  assert.deepEqual(planRow(plan, 3), { row: 3, key: 'jackal-a-0003', draw: 0, source: 'tour', kind: 'jackal', cameraStorey: 0, drone: false,
    pose: plan.frames[3].pose, exposure: 0.9 });
  // a job stands for its row, and the pose is a copy
  assert.deepEqual(planRow(plan, replayPlan(plan)[3]), planRow(plan, 2));
  planRow(plan, 0).pose.x = 0;
  assert.deepEqual(plan, samePlan());
  // a plan of drone rows only
  const drones = { ...plan, frames: [plan.frames[2]] };
  assert.deepEqual(replayPlan(drones), [{ combo: 0, frame: 0, draw: 1, mode: 'plan', cameraStorey: null, row: 0 }]);
  for (const bad of [-1, 4, 1.5, '1', null]) assert.throws(() => planRow(plan, bad), RangeError, String(bad));
  assert.throws(() => planRow({ ...plan, format: 'cmp728-replay/1' }, 0), /Plan/);
});

test('a row with h set and camera_storey null is refused, and one with a camera storey and no h', () => {
  const plan = samePlan();
  const flying = withFrame(plan, 2, (f) => { f.pose.h = 1.4; return f; });
  assert.throws(() => replayPlan(flying), /kare 2, c000_f0021.*drone/);
  assert.throws(() => planRow(flying, 2), /h null olmalı/);
  const cfg = buildReplayConfig({ name: 'night-a', table: flying, sha256: SHA_P });
  assert.equal(replayConfigProblems('gece01', cfg, flying, SHA_P).length, 1);
  assert.match(replayConfigProblems('gece01', cfg, flying, SHA_P)[0], /h null olmalı/);
  for (const h of [null, undefined, NaN, '1.4']) {
    const grounded = withFrame(plan, 0, (f) => { f.pose.h = h; return f; });
    assert.throws(() => replayPlan(grounded), /kare 0, c029_f0015.*h yok/, String(h));
  }
  const noH = withFrame(plan, 2, (f) => { delete f.pose.h; return f; });     // a drone row's h must be there, as null
  assert.throws(() => replayPlan(noH), /h null olmalı/);
  for (const cs of [-1, 1.5, '1']) assert.throws(() => replayPlan(withFrame(plan, 0, (f) => ({ ...f, camera_storey: cs }))), /kamera katı/, String(cs));
  for (const k of ['x', 'y', 'z', 'yaw_deg', 'pitch_deg', 'roll_deg']) {
    assert.throws(() => replayPlan(withFrame(plan, 1, (f) => { f.pose[k] = null; return f; })), /konum/, k);
  }
});

test('drawForReplay converts a plan row\'s scene_draw into the page\'s draw', () => {
  const plan = samePlan();
  const d = drawForReplay(plan, 0);
  assert.deepEqual(Object.keys(d), ['requested', 'mixed', 'seeds', 'clutter', 'sun', 'elementStates', 'keepOut', 'cameraStorey']);
  assert.deepEqual(d, { requested: DRAW_A.requested, mixed: DRAW_A.mixed, seeds: DRAW_A.seeds,
    clutter: { on: true, density: 1.6375134006142615, fixed: false }, sun: { elevation: 74.59518847055733, azimuth: 261.1022325139493 },
    elementStates: [], keepOut: [], cameraStorey: 3 });
  // the rows of one draw give one draw (but for their camera storey); a drone row's is null
  const strip = (x) => ({ ...x, cameraStorey: undefined });
  assert.deepEqual(strip(drawForReplay(plan, 3)), strip(d));
  assert.deepEqual(drawForReplay(plan, 1), { requested: DRAW_B.requested, mixed: DRAW_B.mixed, seeds: DRAW_B.seeds,
    clutter: { on: true, density: 2.5, fixed: false }, sun: { elevation: 30.5, azimuth: 12.25 }, elementStates: [], keepOut: [], cameraStorey: 1 });
  assert.equal(drawForReplay(plan, 2).cameraStorey, null);
  // a job stands for its row
  assert.deepEqual(drawForReplay(plan, replayPlan(plan)[1]), drawForReplay(plan, 3));
  // padded with empty storeys to the scene's storeys; fewer storeys than the draw names: an error
  assert.deepEqual(drawForReplay(plan, 0, 8).requested, [...DRAW_A.requested, 'empty', 'empty']);
  assert.deepEqual(drawForReplay(plan, 0, 8).mixed, [...DRAW_A.mixed, null, null]);
  assert.throws(() => drawForReplay(plan, 0, 5), RangeError);
  // the draw is the caller's own: changing it leaves the plan as it was
  const c = drawForReplay(plan, 0);
  c.mixed[3].share = 9; c.requested[0] = 'empty'; c.seeds.geometry = 1; c.sun.elevation = 1; c.elementStates.push({ id: 1 }); c.keepOut.push({});
  assert.deepEqual(plan, samePlan());
  assert.deepEqual(drawForReplay(plan, 0).elementStates, []);
  for (const bad of [-1, 4, 1.5, '1', null]) assert.throws(() => drawForReplay(plan, bad), RangeError, String(bad));
  // the page resolves the draw without a forced change, as it did for the base dataset's frame
  const storeys = Array.from({ length: 6 }, (_, k) => ({ index: k, name: `K${k}`, elevation: 3 * k, floor_top: 3 * k, soffit: 3 * k + 2.7 }));
  for (const r of [0, 1]) {
    const x = drawForReplay(plan, r);
    assert.deepEqual(resolveStoreys(storeys, x.requested, { mixed: x.mixed }).state, x.requested);
  }
});

test('each row\'s exposure is used as given', () => {
  const plan = samePlan();
  plan.frames.forEach((f, i) => assert.equal(planRow(plan, i).exposure, f.exposure));
  assert.equal(planRow(plan, 1).exposure, 1.0040354249639343);
  for (const e of [0, -0.5, NaN, Infinity, null, '0.9', undefined]) {
    assert.throws(() => replayPlan(withFrame(plan, 1, (f) => ({ ...f, exposure: e }))), /pozlama/, String(e));
  }
});

test('heightProblem: a row\'s z must be its camera storey\'s floor_top + h within 1 mm', () => {
  const storey = { floor_top: 3.6 };
  assert.equal(heightProblem({ z: 3.6 + 1.4, h: 1.4 }, storey), '');
  assert.equal(heightProblem({ z: 3.6 + 1.4 + 0.0009, h: 1.4 }, storey), '');
  assert.equal(heightProblem({ z: 3.6 + 1.4 - 0.0009, h: 1.4 }, storey), '');
  assert.match(heightProblem({ z: 3.6 + 1.4 + 0.0011, h: 1.4 }, storey), /z değeri/);
  assert.match(heightProblem({ z: 5, h: null }, storey), /h/);
  assert.match(heightProblem({ z: 5, h: 1.4 }, { floor_top: null }), /z değeri/);
  assert.match(heightProblem({ z: 5, h: 1.4 }, undefined), /z değeri/);
  assert.equal(heightProblem({ z: 5.0, h: 1.4 }, { floor_top: '3.6' }), '');           // floor_top as scene.json may give it
});

test('cropShares: windows, visible shares and parts shares of the camera storey\'s columns and walls, as renderFrame takes them', async () => {
  const { info, byId } = tinyScene();
  const stats = new Map([[0, { pixels: 50, box: [0, 0, 5, 10] }], [1, { pixels: 40, box: [5, 0, 9, 10] }], [2, { pixels: 30, box: [9, 0, 12, 10] }],
    [3, { pixels: 99, box: [0, 10, 20, 12] }], [4, { pixels: 9, box: [0, 0, 1, 1] }], [5, { pixels: 20, box: [1, 1, 3, 3] }],
    [6, { pixels: 15, box: [3, 3, 4, 4] }]]);
  const win = (el) => [10 * el.id, 20, 10 * el.id + 8, 40];
  const calls = [];
  const args = { stats, info, byId, cameraStorey: 1, windowFor: (el) => (el.id === 1 ? null : win(el)),
    shareOf: async (el, w) => { assert.deepEqual(w, win(el)); return el.id === 0 ? 0.7 : 0.3; },
    partsOf: async (id, w) => { calls.push([id, w]); return 0.9; } };
  const out = await cropShares(args);
  // column 1 has no window (behind the camera), wall 6 no plan box, the slab and storey 0's elements are no candidates
  assert.deepEqual([...out.shares], [[0, { window: win({ id: 0 }), visible_share: 0.7 }], [2, { window: win({ id: 2 }), visible_share: 0.3 }]]);
  assert.deepEqual([...out.parts], [[0, 0.9]]);
  assert.deepEqual(calls, [[0, win({ id: 0 })]]);
  // a target below 0.5 still gets its parts share
  assert.deepEqual([...(await cropShares({ ...args, targetId: 2 })).parts], [[0, 0.9], [2, 0.9]]);
  // storey 0: its column (the stair is no candidate); an id without pixels is no candidate
  assert.deepEqual([...(await cropShares({ ...args, cameraStorey: 0 })).shares].map(([id]) => id), [5]);
  assert.deepEqual([...(await cropShares({ ...args, stats: new Map([[2, stats.get(2)]]) })).shares].map(([id]) => id), [2]);
  // exactly 0.5 takes a parts share
  assert.deepEqual([...(await cropShares({ ...args, shareOf: async () => 0.5 })).parts].map(([id]) => id), [0, 2]);
});

test('planStoreysProblem: the page\'s effective storeys must be the draw\'s storey records', () => {
  const plan = samePlan();
  for (const d of plan.draws) {
    const eff = effOf(STOREYS6, d.scene_draw);
    assert.equal(planStoreysProblem(eff, d.storeys), '');
    // the key order of a mixed setting does not count
    const reordered = d.storeys.map((s) => ({ ...s, mixed: s.mixed && Object.fromEntries(Object.entries(s.mixed).reverse()) }));
    assert.equal(planStoreysProblem(eff, reordered), '');
  }
  const d = plan.draws[0], eff = effOf(STOREYS6, d.scene_draw);
  const changed = (k, change) => d.storeys.map((s, i) => (i === k ? change(structuredClone(s)) : s));
  assert.match(planStoreysProblem(eff, changed(4, (s) => ({ ...s, state: 'formwork_cast' }))), /4\. katı/);
  assert.match(planStoreysProblem(eff, changed(2, (s) => ({ ...s, slab_above: !s.slab_above }))), /2\. katı/);
  assert.match(planStoreysProblem(eff, changed(5, (s) => ({ ...s, floor: !s.floor }))), /5\. katı/);
  assert.match(planStoreysProblem(eff, changed(3, (s) => { s.mixed.share += 1e-9; return s; })), /3\. katı/);
  assert.match(planStoreysProblem(eff, changed(0, (s) => ({ ...s, mixed: { share: 0.5, frontDir: 0, halfShare: 0.1, frontSeed: 1 } }))), /0\. katı/);
  // records out of order, more storeys than the page has, none at all
  assert.match(planStoreysProblem(eff, changed(1, (s) => ({ ...s, index: 7 }))), /sıralı/);
  assert.match(planStoreysProblem(eff, [...d.storeys, { index: 6, state: 'empty', slab_above: false, floor: false, mixed: null }]), /6\. katı/);
  assert.match(planStoreysProblem(eff, []), /kat kayıtları/);
  assert.match(planStoreysProblem(eff, undefined), /kat kayıtları/);
  // a page with more storeys than the records name: those above are not compared
  const eff7 = effOf([...STOREYS6, { index: 6, name: 'K6', elevation: 18, floor_top: 18, soffit: 20.7 }],
    { requested: [...d.scene_draw.requested, 'empty'], mixed: [...d.scene_draw.mixed, null] });
  assert.equal(planStoreysProblem(eff7, d.storeys), '');
});

test('replayInfo and frameMeta of a plan frame: mode plan, meta.replay and the plan key', () => {
  const { model, eff, info } = tinyScene();
  const plan = tinyPlan();
  const stats = new Map([[0, { pixels: 500, box: [10, 20, 30, 80] }], [2, { pixels: 900, box: [800, 400, 860, 600] }]]);
  const cfg = buildReplayConfig({ name: 'tiny', table: plan, sha256: SHA_P });
  const metaOf = (r) => {
    const row = planRow(plan, r);
    return frameMeta({ name: 'gece01', config: cfg, job: replayPlan(plan).find((e) => e.row === r), verify: false, sceneId: plan.scene_id,
      model, eff, draw: drawForReplay(plan, r, 2), pose: row.pose, exposure: row.exposure, mode: 'plan', fallback: null, target: null,
      replay: replayInfo(plan, SHA_P, r), planKey: row.key, stats, info, shares: new Map(), parts: new Map(),
      code: { hashes: {}, changed: false }, time: '2026-12-12T23:00:00+03:00' });
  };
  const m = metaOf(0), d = metaOf(1);
  assert.equal(m.plan_key, 'c000_f0000');
  assert.equal(d.plan_key, 'c000_f0001');
  assert.deepEqual([m.mode, m.planned_mode, m.fallback, m.target, m.combo, m.frame, m.draw, m.seed], ['plan', 'plan', null, null, 0, 0, 0, 0]);
  assert.deepEqual(m.combination, ['plan']);
  assert.deepEqual(m.replay, { table: 'tiny', table_sha256: SHA_P, kind: 'plan', row: 0, plan_key: 'c000_f0000', source: 'dataset',
    frame_kind: 'target', draw: 'c000_d00', dataset: 'gercekci-v2' });
  assert.deepEqual(m.camera, { pose: plan.frames[0].pose, intrinsics: { ...DEFAULT_CAMERA }, storey: 1, storey_name: 'Kat 1', exposure: 0.85 });
  assert.deepEqual(d.camera, { pose: plan.frames[1].pose, intrinsics: { ...DEFAULT_CAMERA }, storey: null, storey_name: null, exposure: 1.1 });
  // scene_draw: the plan's own scene_draw, plus the two empty lists of a replay draw
  const sd = plan.draws[0].scene_draw;
  assert.deepEqual(m.scene_draw, { seeds: sd.seeds, sun_elevation: sd.sun_elevation, sun_azimuth: sd.sun_azimuth,
    clutter_density: sd.clutter_density, requested: sd.requested, mixed: sd.mixed, elementStates: listDigest([]), keepOut: listDigest([]) });
  assert.deepEqual(JSON.parse(JSON.stringify(m)), m);
  // no planKey, no plan_key
  const plain = frameMeta({ name: 'gece01', config: cfg, job: replayPlan(plan)[0], verify: false, sceneId: plan.scene_id, model, eff,
    draw: drawForReplay(plan, 0, 2), pose: planRow(plan, 0).pose, exposure: 0.85, mode: 'plan', stats, info, shares: new Map(),
    parts: new Map(), code: { hashes: {}, changed: false }, time: 't' });
  assert.equal('plan_key' in plain, false);
  // replayInfo: a row that is not in the plan
  assert.throws(() => replayInfo(plan, SHA_P, 2), RangeError);
});

test('buildReplayConfig and replayConfigProblems take a plan', () => {
  const plan = samePlan();
  const cfg = buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P });
  assert.deepEqual(cfg, { version: 1, replay: { table: 'night-a', sha256: SHA_P, kind: 'plan' }, scene: 'e5127354c1703815', seed: 0,
    framesPerCombination: 4, combinations: [['plan']], estimateBytes: 4 * BYTES_PER_FRAME });
  assert.deepEqual(replayConfigProblems('gece01', cfg, plan, SHA_P), []);
  // the plan changed since the config was made, or is not the one the config names
  assert.deepEqual(replayConfigProblems('gece01', cfg, plan, SHA_Q), ['Yeniden oynatma tablosu değişmiş.']);
  assert.equal(replayConfigProblems('gece01', cfg, { ...plan, name: 'night-b' }, SHA_P).length, 1);
  assert.equal(replayConfigProblems('gece01', { ...cfg, replay: { ...cfg.replay, kind: 'twin' } }, plan, SHA_P).length, 1);
  assert.equal(replayConfigProblems('gece01', { ...cfg, replay: undefined }, plan, SHA_P).length, 1);
  // the other things a start would trip over: the dataset name, the frame count, the combinations, the scene, the seed
  assert.deepEqual(replayConfigProblems('Gece', cfg, plan, SHA_P), [nameProblem('Gece')]);
  assert.equal(replayConfigProblems('gece01', { ...cfg, framesPerCombination: 3 }, plan, SHA_P).length, 1);
  assert.equal(replayConfigProblems('gece01', { ...cfg, combinations: [['plan'], ['plan']] }, plan, SHA_P).length, 1);
  assert.equal(replayConfigProblems('gece01', { ...cfg, scene: 'fedcba9876543210' }, plan, SHA_P).length, 1);
  assert.equal(replayConfigProblems('gece01', { ...cfg, seed: -1 }, plan, SHA_P).length, 1);
  // an empty plan, a broken row, a plan name the server would refuse
  const empty = { ...plan, frames: [] };
  assert.deepEqual(replayConfigProblems('gece01', buildReplayConfig({ name: 'night-a', table: empty, sha256: SHA_P }), empty, SHA_P),
    ['Planda hiç kare yok.']);
  assert.equal(replayConfigProblems('gece01', cfg, withFrame(plan, 1, (f) => ({ ...f, exposure: 0 })), SHA_P).length, 1);
  for (const bad of ['', 'x'.repeat(41), '../x', 'night.a', 'gece a', 'gece/a']) {
    const named = { ...plan, name: bad };
    assert.equal(replayConfigProblems('gece01', buildReplayConfig({ name: bad, table: named, sha256: SHA_P }), named, SHA_P).length, 1, bad);
  }
  // a plan's name is a plain name (plan.py: letters, digits, '_' and '-'), of at most 40 characters (server.py REPLAY_NAME)
  for (const good of ['Night_12-a', 'night_a', 'N', 'x'.repeat(40)]) {
    const named = { ...plan, name: good };
    assert.deepEqual(replayConfigProblems('gece01', buildReplayConfig({ name: good, table: named, sha256: SHA_P }), named, SHA_P), [], good);
  }
  // a replay table that only calls itself 'plan' is no plan: its own checks refuse it
  assert.ok(replayConfigProblems('gece01', cfg, { format: 'cmp728-replay/1', name: 'night-a', kind: 'plan', rows: [] }, SHA_P).length >= 1);
  // what the server takes: a small body whatever the plan's size
  assert.ok(new TextEncoder().encode(JSON.stringify({ name: 'gece01', config: cfg })).length < 1024);
});

// ------------------------------------------------------------------------------------------------ the site variant

// The plan's run without site content (13 Dec 2026, M5 Task 29, design 5.12): its dataset is <plan>_nosite, its config
// says site: false, its draws have the clutter off and meta.replay of its frames says site: false. The run with site
// content keeps the config, draws and meta.replay it had before. The variant's helpers are read from the module object.
const TWIN = Object.freeze({ format: 'cmp728-replay/1', name: 'kat1-twin', kind: 'twin', rows: [] });
// a plan's config as made before the variant, keys in their order
const before = (plan, sha) => ({ version: 1, replay: { table: plan.name, sha256: sha, kind: 'plan' },
  scene: plan.scene_id, seed: 0, framesPerCombination: plan.frames.length, combinations: [['plan']],
  estimateBytes: plan.frames.length * BYTES_PER_FRAME });

test('the variant\'s names: the run of plan P without site content goes to P_nosite, and only a config that says site '
  + 'false holds no site content', () => {
  const plan = samePlan();
  assert.equal(RUN.NOSITE_SUFFIX, '_nosite');
  assert.equal(RUN.nositeDataset('proto1213'), 'proto1213_nosite');
  assert.equal(RUN.nositeDataset(plan.name), 'night-a_nosite');
  // every config without site holds the site content, those stored before the variant included
  for (const c of [undefined, null, {}, [], before(plan, SHA_P), { ...before(plan, SHA_P), site: true }]) {
    assert.equal(RUN.configSite(c), true, JSON.stringify(c));
  }
  assert.equal(RUN.configSite({ ...before(plan, SHA_P), site: false }), false);
  // runSite: a plan run into the plan's no-site dataset, and nothing else
  assert.equal(RUN.runSite('night-a_nosite', plan), false);
  for (const name of ['night-a', 'gece01', 'night-b_nosite', 'night-a_nosite2', 'nosite', '', null]) {
    assert.equal(RUN.runSite(name, plan), true, String(name));
  }
  // a replay table (twin or mixed) has no run without site content
  assert.equal(RUN.runSite('kat1-twin_nosite', TWIN), true);
  assert.equal(RUN.runSite('undefined_nosite', { ...plan, name: undefined }), true);
});

test('buildReplayConfig writes site false only for the run without site content; with it, the config is the one made '
  + 'before the variant', () => {
  const plan = samePlan();
  const old = before(plan, SHA_P);
  for (const cfg of [buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P }),
    buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P, site: true })]) {
    assert.deepEqual(cfg, old);
    assert.deepEqual(Object.keys(cfg), Object.keys(old));             // server.py stores the keys as they are sent
  }
  const nosite = buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P, site: false });
  assert.deepEqual(nosite, { ...old, site: false });
  assert.equal(RUN.configSite(nosite), false);
  assert.deepEqual(replayConfigProblems('night-a_nosite', nosite, plan, SHA_P), []);
  // site is true or false, and false is for a plan only
  for (const bad of [0, 1, 'false', null]) {
    assert.throws(() => buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P, site: bad }), TypeError,
      String(bad));
  }
  assert.throws(() => buildReplayConfig({ name: 'kat1-twin', table: TWIN, sha256: SHA_P, site: false }),
    /yalnız bir plan/);
});

test('replayConfigProblems: site false goes only to the plan\'s dataset <plan>_nosite, a dataset named <...>_nosite '
  + 'takes no config without it, and site takes no other value', () => {
  const plan = samePlan();
  const withSite = buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P });
  const nosite = buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P, site: false });
  assert.deepEqual(replayConfigProblems('night-a_nosite', nosite, plan, SHA_P), []);
  for (const name of ['night-a', 'gece01', 'night-b_nosite', 'night-a_nosite2']) {
    assert.deepEqual(replayConfigProblems(name, nosite, plan, SHA_P),
      ['Şantiye nesneleri olmadan bir koşunun veri seti night-a_nosite olmalı.'], name);
  }
  for (const name of ['night-a_nosite', 'gece_nosite']) {
    const p = replayConfigProblems(name, withSite, plan, SHA_P);
    assert.equal(p.length, 1, name);
    assert.match(p[0], /_nosite.*site false/, name);
  }
  for (const site of [true, 0, 1, 'false', null, {}]) {
    assert.deepEqual(replayConfigProblems('night-a_nosite', { ...nosite, site }, plan, SHA_P),
      ['Ayardaki site değeri yalnız false (şantiye nesneleri olmadan) olabilir.'], JSON.stringify(site));
  }
  // the other checks stay: the no-site config of a plan that changed since
  assert.deepEqual(replayConfigProblems('night-a_nosite', nosite, plan, SHA_Q),
    ['Yeniden oynatma tablosu değişmiş.']);
});

test('a config stored before the variant still resumes: it passes the checks, is the config made now as server.py '
  + 'compares a resume, and gives the run with site content', () => {
  const plan = samePlan();
  // night-a's config as the copy stored it before 13 Dec 2026 (in the form of proto1213's config.json, no codeHashes)
  const stored = { version: 1, replay: { table: 'night-a', sha256: SHA_P, kind: 'plan' }, scene: 'e5127354c1703815',
    seed: 0, framesPerCombination: 4, combinations: [['plan']], estimateBytes: 18000000 };
  assert.deepEqual(replayConfigProblems('night-a', stored, plan, SHA_P), []);
  assert.deepEqual(replayConfigProblems('gece01', stored, plan, SHA_P), []);
  assert.equal(RUN.configSite(stored), true);
  // server.py _canonical: JSON with sorted keys, without codeHashes; a resume needs the posted config's to be the
  // stored config's
  const canon = (c) => JSON.stringify(c, (_, v) => (v && typeof v === 'object' && !Array.isArray(v)
    ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, v[k]])) : v));
  assert.equal(canon(buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P })), canon(stored));
  assert.notEqual(canon(buildReplayConfig({ name: 'night-a', table: plan, sha256: SHA_P, site: false })),
    canon(stored));
  // its frames: drawn with the clutter on, meta.replay without site
  for (let r = 0; r < plan.frames.length; r++) {
    assert.equal(drawForReplay(plan, r, undefined, RUN.configSite(stored)).clutter.on, true, `row ${r}`);
    assert.equal('site' in replayInfo(plan, SHA_P, r, RUN.configSite(stored)), false, `row ${r}`);
  }
});

test('drawForReplay of the run without site content: the clutter off, everything else as with it', () => {
  const plan = samePlan();
  for (let r = 0; r < plan.frames.length; r++) {
    const on = drawForReplay(plan, r), off = drawForReplay(plan, r, undefined, false);
    assert.equal(on.clutter.on, true, `row ${r}`);
    assert.deepEqual(off, { ...on, clutter: { ...on.clutter, on: false } }, `row ${r}`);
    assert.deepEqual(drawForReplay(plan, r, 8, true), drawForReplay(plan, r, 8), `row ${r}`);
    const noClutter = (d) => ({ ...d, clutter: null });
    assert.deepEqual(noClutter(drawForReplay(plan, r, 8, false)), noClutter(drawForReplay(plan, r, 8)), `row ${r}`);
  }
  assert.deepEqual(drawForReplay(plan, 0, 6, false).clutter, { on: false, density: 1.6375134006142615, fixed: false });
  for (const bad of [0, 1, 'false', null]) assert.throws(() => drawForReplay(plan, 0, 6, bad), TypeError, String(bad));
  assert.throws(() => drawForReplay(TWIN, 0, 6, false), /yalnız bir plan/);
});

test('replayInfo writes site false only for a frame of the run without site content, and frameMeta carries it', () => {
  const plan = samePlan();
  for (let r = 0; r < plan.frames.length; r++) {
    const on = replayInfo(plan, SHA_P, r);
    assert.equal('site' in on, false, `row ${r}`);
    assert.deepEqual(replayInfo(plan, SHA_P, r, true), on, `row ${r}`);
    const off = replayInfo(plan, SHA_P, r, false);
    assert.deepEqual(off, { ...on, site: false }, `row ${r}`);
    assert.deepEqual(Object.keys(off), [...Object.keys(on), 'site'], `row ${r}`);
  }
  for (const bad of [0, 'false', null]) assert.throws(() => replayInfo(plan, SHA_P, 0, bad), TypeError, String(bad));
  assert.throws(() => replayInfo(TWIN, SHA_P, 0, false), /yalnız bir plan/);
  // meta.json of a frame of tiny_nosite: meta.replay with site false
  const { model, eff, info } = tinyScene();
  const tiny = tinyPlan(), row = planRow(tiny, 0);
  const cfg = buildReplayConfig({ name: 'tiny', table: tiny, sha256: SHA_P, site: false });
  const stats = new Map([[0, { pixels: 500, box: [10, 20, 30, 80] }]]);
  const m = frameMeta({ name: 'tiny_nosite', config: cfg, job: replayPlan(tiny)[0], verify: false,
    sceneId: tiny.scene_id, model, eff, draw: drawForReplay(tiny, 0, 2, false), pose: row.pose, exposure: row.exposure,
    mode: 'plan',
    replay: replayInfo(tiny, SHA_P, 0, false), planKey: row.key, stats, info, shares: new Map(), parts: new Map(),
    code: { hashes: {}, changed: false }, time: 't' });
  assert.deepEqual([m.dataset, m.replay.site, m.plan_key], ['tiny_nosite', false, 'c000_f0000']);
  assert.deepEqual(m.replay, { ...replayInfo(tiny, SHA_P, 0), site: false });
});
