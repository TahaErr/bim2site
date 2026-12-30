// Tests of datagen_run.js (DATAGEN_PLAN.md Task 8). Run from the project root: node --test
// "scripts/cmp728/sim3d/web/*.test.mjs". Synthetic scenes, buffers and fake servers only.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BYTES_PER_FRAME, SECONDS_PER_FRAME, MAX_CHOSEN, MAX_START_BYTES, POSE_CLEARANCE, RETRIES, RETRY_MS, VERIFY_COUNT,
  RANGES, DEFAULTS,
  encodeFrameBody, nextAction, replyMessage, sendWithRetry, estimate, planRemaining, frameKey, createRunner, frameMeta,
  instanceStats, describeInstances, cropCandidates, targetList, storeyStates, drawFor, frameExposure, verifySample,
  verifyJobs, buildConfig, configProblems, nameProblem, chosenBox, floorBox, topFloorZ, drawIdentity, identityChanged,
  replayPlan, drawForReplay, buildReplayConfig, replayConfigProblems, replayInfo, listDigest,
} from './datagen_run.js';
import { framePlan, drawSettings, rngOf, cameraOf, FRAME_W, FRAME_H } from './datagen_math.js';
import { resolveStoreys, assignMixed, enumerateCombinations, mulberry32, stateOfElement, openFacesOf } from './stages.js';

const key = (e) => `${e.combo}/${e.frame}`;
const close = (a, b, eps = 1e-12) => Math.abs(a - b) <= eps;

// a small scene in the contract's shape: storey 1 is stripping (mixed), storey 0 concrete; the top storey's ceiling
// (storey 2) is drawn; the page's shoring prop, a worker and a clutter prop field with two props (the prop and the
// prop field only pin the record shape: since 1 Dec 2026 no page frame has a prop on a stripping storey or a prop field)
function tinyScene() {
  const obb = (cx, cy, a = 0.3, b = 0.3) => ({ cx, cy, ux: 1, uy: 0, a, b });
  const ring = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const model = {
    storeys: [{ index: 0, name: 'Zemin', elevation: 0, floor_top: 0, soffit: 2.7 },
      { index: 1, name: 'Kat 1', elevation: 3, floor_top: 3, soffit: 5.7 }],
    elements: [
      { id: 0, role: 'column', storey: 1, z0: 3, z1: 5.7, obb: obb(2, 1) },
      { id: 1, role: 'column', storey: 1, z0: 3, z1: 5.7, obb: obb(6, 1) },
      { id: 2, role: 'wall', storey: 1, z0: 3, z1: 5.7, obb: obb(9, 2, 1.0, 0.1) },
      { id: 3, role: 'slab', storey: 1, z0: 2.8, z1: 3, obb: null, footprint: ring(0, 0, 10, 5), holes: [] },
      { id: 4, role: 'beam', storey: 2, z0: 5.5, z1: 5.8, obb: obb(5, 2.5, 5, 0.15) },
      { id: 5, role: 'slab', storey: 2, z0: 5.8, z1: 6, obb: null, footprint: ring(0, 0, 10, 5), holes: [] },
      { id: 6, role: 'stair', storey: 0, z0: 0, z1: 3, obb: obb(8, 4, 1, 0.6) },
      { id: 7, role: 'column', storey: 0, z0: 0, z1: 2.7, obb: obb(2, 1) },
      { id: 8, role: 'slab', storey: 0, z0: -0.2, z1: 0, obb: null, footprint: ring(-1, -1, 12, 7), holes: [] },
    ],
    bounds: { min: [-1, -1, -0.2], max: [12, 7, 6] },
  };
  const mixed = [null, { share: 0.5, frontDir: 0, frontSeed: 2, halfShare: 0.5 }];
  const eff = { ...resolveStoreys(model.storeys, ['concrete', 'stripping'], { mixed }), element: new Map(), sceneSeed: 11 };
  for (const [id, v] of assignMixed(model.elements, 1, 'stripping', { ...mixed[1], sceneSeed: 11 })) eff.element.set(id, v);
  const part = (cx, cy, i) => ({ shape: 'box', cx, cy, cz: 0.1 * i, sx: 0.1, sy: 0.1, sz: 0.1, yaw: 0, mat: 'steel_blue', axis: null });
  const fieldParts = [0, 1, 2, 3, 4].map((i) => part(6.5, 3, i)).concat([0, 1, 2, 3, 4].map((i) => part(7.5, 3, i)));
  const clutterItems = [
    { id: 10, kind: 'worker', subkind: null, storey: 1, cls: 'worker', obb: obb(4, 3, 0.3, 0.15), z0: 3, z1: 4.8, parts: [] },
    { id: 11, kind: 'prop_field', subkind: null, storey: 0, cls: 'prop', obb: obb(7, 3, 0.6, 0.1), z0: 0, z1: 2.7,
      parts: fieldParts, propIds: [12, 13] },
  ];
  const extraEls = [{ id: 9, role: 'other', prop: true, storey: 1, z0: 3, z1: 5.7, geom: [0, 0],
    obb: { cx: 4, cy: 2, ux: 1, uy: 0, a: 0.08, b: 0.08 } }]
    .concat(clutterItems.map((it) => ({ id: it.id, role: 'other', clutter: true, kind: it.kind, storey: it.storey,
      obb: it.obb, z0: it.z0, z1: it.z1 })));
  return { model, eff, extraEls, clutterItems };
}

const CONFIG = { chosen: [0, 1], combinations: [['concrete', 'concrete'], ['concrete', 'starter_bars']],
  framesPerCombination: 5, modeShares: { target: 0.6, walk: 0.3, drone: 0.1 }, seed: 7 };

// the done frames of a fake server (a Set of 'combo/frame'), as server.py's status lists them
function doneOf(server) {
  const d = {};
  for (const k of server) {
    const [c, f] = k.split('/').map(Number);
    (d[`c${String(c).padStart(3, '0')}`] ||= []).push(f);
  }
  for (const v of Object.values(d)) v.sort((a, b) => a - b);
  return d;
}
// a fake server's frame POST: 200 the first time, 409 after (server.py never overwrites)
const saveTo = (server) => async (k) => {
  if (server.has(k)) return { status: 409, body: { ok: false, error: 'Bu kare zaten kaydedilmiş.' } };
  server.add(k);
  return { status: 200, body: { ok: true } };
};

test('encodeFrameBody frames head and buffers exactly', async () => {
  const W = 3, H = 2, n = W * H;
  const rgba = Uint8Array.from({ length: 4 * n }, (_, i) => (i * 7) & 255);
  const sem = Uint8Array.from([0, 1, 3, 4, 255, 9]);
  const inst = Uint16Array.from([0, 1, 258, 65535, 7, 0]);
  const depth = Float32Array.from([0, 1.5, 2.25, 70, 0.001, 3]);
  const head = { name: 'deneme01', combo: 2, frame: 17, verify: false, meta: { mode: 'walk', note: 'kalıp ğüşiöç', x: 0.1 } };
  const view = encodeFrameBody(head, { rgba, sem, inst, depth }, { width: W, height: H });
  assert.ok(view instanceof Uint8Array);
  const body = Uint8Array.from(view);                             // a copy: the next call overwrites the shared buffer
  const dv = new DataView(body.buffer);
  const h = dv.getUint32(0, true);                                // uint32 little-endian head length
  assert.equal(body.length, 4 + h + n * (4 + 1 + 2 + 4));
  assert.deepEqual(JSON.parse(new TextDecoder().decode(body.subarray(4, 4 + h))), head);
  let o = 4 + h;
  assert.deepEqual([...body.subarray(o, o + 4 * n)], [...rgba]);
  o += 4 * n;
  assert.deepEqual([...body.subarray(o, o + n)], [...sem]);
  o += n;
  for (let i = 0; i < n; i++) assert.equal(dv.getUint16(o + 2 * i, true), inst[i]);
  o += 2 * n;
  for (let i = 0; i < n; i++) assert.equal(dv.getFloat32(o + 4 * i, true), depth[i]);
  o += 4 * n;
  assert.equal(o, body.length);                                   // no padding anywhere
  // the full frame: exactly 4 + H + 22,809,600 bytes (server.py frame_bytes at 1920 x 1080)
  const N = FRAME_W * FRAME_H;
  const big = encodeFrameBody(head, { rgba: new Uint8Array(4 * N), sem: new Uint8Array(N), inst: new Uint16Array(N),
    depth: new Float32Array(N) });
  assert.ok(big instanceof Uint8Array);
  assert.equal(big.length, 4 + h + 22809600);
  // a buffer of the wrong length or type is refused, so a bad frame is never posted
  const small = { width: W, height: H };
  assert.throws(() => encodeFrameBody(head, { rgba, sem, inst: new Uint16Array(n - 1), depth }, small), RangeError);
  assert.throws(() => encodeFrameBody(head, { rgba, sem, inst: new Int16Array(n), depth }, small), RangeError);
  assert.throws(() => encodeFrameBody(head, { rgba, sem, inst, depth: new Float64Array(n) }, small), RangeError);
  assert.throws(() => encodeFrameBody(head, { rgba: rgba.subarray(1), sem, inst, depth }, small), RangeError);
});

test('encodeFrameBody reuses one ArrayBuffer and returns a view of exactly the body', () => {
  const W = 3, H = 2, n = W * H;
  const mk = (w, h) => ({ rgba: new Uint8Array(4 * w * h), sem: new Uint8Array(w * h), inst: new Uint16Array(w * h), depth: new Float32Array(w * h) });
  const a = encodeFrameBody({ a: 1 }, mk(W, H), { width: W, height: H });
  const b = encodeFrameBody({ a: 2 }, mk(W, H), { width: W, height: H });
  assert.equal(a.buffer, b.buffer);                               // same bytes of memory, no new allocation
  const small = encodeFrameBody({}, mk(1, 1), { width: 1, height: 1 });
  assert.equal(small.buffer, a.buffer);                           // never shrunk
  assert.equal(small.length, 4 + 2 + 11);
  assert.equal(small.byteOffset, 0);
  const bigger = encodeFrameBody({ a: 3 }, mk(2000, 1200), { width: 2000, height: 1200 });
  assert.notEqual(bigger.buffer, a.buffer);                       // grown only when a body is larger
  const again = encodeFrameBody({ a: 4 }, mk(W, H), { width: W, height: H });
  assert.equal(again.buffer, bigger.buffer);
  assert.equal(again.length, 4 + 7 + n * 11);
});

test('nextAction maps every server reply', () => {
  assert.equal(nextAction(200, { ok: true, frame: 'c000/f0000', verify: false }), 'next');
  assert.equal(nextAction(409, { ok: false, error: 'Bu kare zaten kaydedilmiş.' }), 'next');   // already saved: done
  assert.equal(nextAction(503, { ok: false, error: 'Şu anda başka bir kare kaydediliyor; bitmesini bekle.' }), 'retry');
  for (const s of [507, 413, 400, 404, 500]) assert.equal(nextAction(s, { ok: false, error: 'x' }), 'stop', String(s));
  assert.equal(nextAction(0, null), 'retry');                     // no reply: the connection was lost
  assert.equal(nextAction(undefined, null), 'retry');
  assert.equal(nextAction(403, { ok: false, error: 'İstek reddedildi.' }), 'stop');
  assert.equal(nextAction(504, null), 'stop');
  assert.equal(nextAction(200, { ok: false, error: 'x' }), 'stop');   // a 200 that says it failed is not done
  // the message shown when the run stops: the server's Turkish text, else a Turkish fallback
  assert.equal(replyMessage(507, { ok: false, error: 'Diskte yeterli boş yer yok.' }), 'Diskte yeterli boş yer yok.');
  assert.equal(replyMessage(0, null), 'Sunucuya ulaşılamıyor.');
  assert.match(replyMessage(500, null), /500/);
});

test('sendWithRetry: a busy server or a lost connection is retried 5 times in a row, 2 s apart, then the run stops', async () => {
  assert.deepEqual([RETRIES, RETRY_MS], [5, 2000]);
  const waits = [];
  const sleep = async (ms) => { waits.push(ms); };
  let calls = 0;
  let r = await sendWithRetry(async () => (++calls <= 2 ? { status: 0, body: null } : { status: 200, body: { ok: true } }), { sleep });
  assert.deepEqual([r.action, r.status, calls, waits], ['next', 200, 3, [2000, 2000]]);
  // a fetch that throws counts as a lost connection
  calls = 0;
  r = await sendWithRetry(async () => { if (++calls === 1) throw new TypeError('Failed to fetch'); return { status: 409, body: {} }; }, { sleep });
  assert.deepEqual([r.action, calls], ['next', 2]);
  // the first try and 5 retries, then stop with the server's message
  waits.length = 0;
  calls = 0;
  r = await sendWithRetry(async () => { calls++; return { status: 503, body: { ok: false, error: 'meşgul' } }; }, { sleep });
  assert.deepEqual([r.action, r.status, r.message, calls, waits.length], ['stop', 503, 'meşgul', 6, 5]);
  calls = 0;
  r = await sendWithRetry(async () => { calls++; return { status: 0, body: null }; }, { sleep });
  assert.deepEqual([r.action, r.message, calls], ['stop', 'Sunucuya ulaşılamıyor.', 6]);
  // a refusal stops at once, without a retry
  waits.length = 0;
  r = await sendWithRetry(async () => ({ status: 507, body: { ok: false, error: 'Diskte yer yok.' } }), { sleep });
  assert.deepEqual([r.action, r.message, waits.length], ['stop', 'Diskte yer yok.', 0]);
  // a pause asked for during the wait ends the tries: the frame is not counted as done
  const retries = [];
  r = await sendWithRetry(async () => ({ status: 0, body: null }), { sleep, paused: () => retries.length >= 2,
    onRetry: (x) => retries.push(x) });
  assert.equal(r.action, 'paused');
  assert.deepEqual(retries.map((x) => [x.attempt, x.retries]), [[1, 5], [2, 5]]);
});

test('runner pauses on hidden and resumes from status', async () => {
  const plan = framePlan(CONFIG);
  assert.equal(plan.length, 10);
  // planRemaining: the frames the server does not list as done, in plan order (a combination without a done frame is
  // left out of the status)
  assert.deepEqual(planRemaining(plan, {}).map(key), plan.map(key));
  assert.deepEqual(planRemaining(plan, { c000: [0, 2], c001: [4] }).map(key), ['0/1', '0/3', '0/4', '1/0', '1/1', '1/2', '1/3']);
  assert.deepEqual(planRemaining(plan, { c000: [0, 1, 2, 3, 4], c001: [0, 1, 2, 3, 4] }), []);
  assert.deepEqual(planRemaining(plan, { c000: [0, 1, 2, 3, 4] }).map(key), ['1/0', '1/1', '1/2', '1/3', '1/4']);
  assert.deepEqual(planRemaining(plan, { c001: [3, 1], c999: [0], x: [1] }).map(key),
    ['0/0', '0/1', '0/2', '0/3', '0/4', '1/0', '1/2', '1/4']);
  assert.ok(planRemaining(plan, { c000: [1] }).every((e) => plan.includes(e)));   // the plan's own entries

  // the page is hidden while frame 0/2 is drawn: that frame is finished and sent, then the loop stops
  const server = new Set(), rendered = [], log = [], events = [];
  let runner = null;
  runner = createRunner({
    begin: () => log.push('begin'), end: (outcome) => log.push(`end ${outcome}`),
    prepare: async () => planRemaining(plan, doneOf(server)),
    render: async (job) => {
      rendered.push(key(job));
      if (rendered.length === 3) runner.pause('hidden');
      return key(job);
    },
    send: saveTo(server), sleep: async () => {}, onEvent: (e) => events.push(e.type),
  });
  assert.equal(runner.state, 'idle');
  assert.equal(await runner.run(), 'paused');
  assert.deepEqual([runner.state, runner.pausedFor, runner.active], ['paused', 'hidden', false]);
  assert.deepEqual(rendered, ['0/0', '0/1', '0/2']);
  assert.deepEqual([...server].sort(), ['0/0', '0/1', '0/2']);
  // shown again: the resume asks the status, so a frame saved meanwhile (another tab) is skipped, none is drawn twice
  server.add('0/3');
  assert.equal(await runner.resume(), 'done');
  assert.deepEqual(rendered, ['0/0', '0/1', '0/2', '0/4', '1/0', '1/1', '1/2', '1/3', '1/4']);
  assert.equal(server.size, 10);
  assert.deepEqual(log, ['begin', 'end paused', 'begin', 'end done']);
  assert.deepEqual(events.filter((t) => t !== 'frame'), ['begin', 'pausing', 'paused', 'begin', 'done']);

  // hidden and shown again before the loop acts on it: the same loop goes on (one loop at a time, nothing twice)
  const server2 = new Set(), rendered2 = [], log2 = [];
  let r2 = null, loop = null, same = null;
  r2 = createRunner({
    begin: () => log2.push('begin'), end: (outcome) => log2.push(`end ${outcome}`),
    prepare: async () => planRemaining(plan, doneOf(server2)),
    render: async (job) => {
      rendered2.push(key(job));
      if (rendered2.length === 2) {
        assert.equal(r2.pause('hidden'), true);
        assert.equal(r2.pausing, 'hidden');
        same = r2.resume() === loop && r2.run() === loop;
        assert.equal(r2.pausing, null);
      }
      return key(job);
    },
    send: saveTo(server2), sleep: async () => {},
  });
  loop = r2.run();
  assert.equal(await loop, 'done');
  assert.equal(same, true);
  assert.equal(new Set(rendered2).size, 10);
  assert.equal(rendered2.length, 10);
  assert.deepEqual(log2, ['begin', 'end done']);
  assert.equal(r2.pause('user'), false);                         // nothing to pause once the loop is over

  // a pause during prepare (the start and status requests) stops before the first frame
  let r3 = null;
  const rendered3 = [];
  r3 = createRunner({ prepare: async () => { r3.pause('user'); return plan; }, render: async (job) => rendered3.push(key(job)),
    send: async () => ({ status: 200, body: { ok: true } }), sleep: async () => {} });
  assert.equal(await r3.run(), 'paused');
  assert.deepEqual([rendered3.length, r3.pausedFor], [0, 'user']);
});

test('runner: a refusal stops the run with its Turkish message and keeps the progress; a resume goes on', async () => {
  const plan = framePlan(CONFIG);
  const server = new Set(), rendered = [], log = [];
  let full = true;
  const runner = createRunner({
    begin: () => log.push('begin'), end: (outcome) => log.push(`end ${outcome}`),
    prepare: async () => planRemaining(plan, doneOf(server)),
    render: async (job) => { rendered.push(key(job)); return key(job); },
    send: async (k) => (full && server.size >= 3
      ? { status: 507, body: { ok: false, error: 'Diskte yeterli boş yer yok; kare kaydedilmedi (diskte en az 20 GB boş kalmalı).' } }
      : saveTo(server)(k)),
    sleep: async () => {},
  });
  assert.equal(await runner.run(), 'stopped');
  assert.equal(runner.state, 'stopped');
  assert.match(runner.message, /^Diskte yeterli boş yer yok/);
  assert.equal(server.size, 3);
  full = false;
  assert.equal(await runner.resume(), 'done');
  assert.equal(server.size, 10);
  assert.deepEqual(rendered.slice(3), ['0/3', '0/3', '0/4', '1/0', '1/1', '1/2', '1/3', '1/4']);   // 0/3 again: not saved
  assert.deepEqual(log, ['begin', 'end stopped', 'begin', 'end done']);

  // a lost connection: retried 5 times, then the run stops; the frame is drawn again on resume
  const server2 = new Set(), waits = [], rendered2 = [];
  let outage = 'pending';
  const r2 = createRunner({
    prepare: async () => planRemaining(plan, doneOf(server2)),
    render: async (job) => { rendered2.push(key(job)); return key(job); },
    send: async (k) => {
      if (outage === 'pending' && server2.size === 4) outage = 'on';
      return outage === 'on' ? { status: 0, body: null } : saveTo(server2)(k);
    },
    sleep: async (ms) => { waits.push(ms); },
  });
  assert.equal(await r2.run(), 'stopped');
  assert.equal(r2.message, 'Sunucuya ulaşılamıyor.');
  assert.deepEqual(waits, [2000, 2000, 2000, 2000, 2000]);
  assert.equal(server2.size, 4);
  outage = 'over';                                               // the server is back
  assert.equal(await r2.resume(), 'done');
  assert.equal(server2.size, 10);
  assert.deepEqual(rendered2.slice(4, 6), ['0/4', '0/4']);       // the frame in hand when the connection went

  // a frame that cannot be made stops the run and names the frame; a render that gives null is not sent
  const sent = [];
  const r3 = createRunner({
    prepare: async () => plan,
    render: async (job) => { if (key(job) === '0/1') return null; if (key(job) === '0/3') throw new Error('no free spot'); return key(job); },
    send: async (k) => { sent.push(k); return { status: 200, body: { ok: true } }; },
    sleep: async () => {},
  });
  assert.equal(await r3.run(), 'stopped');
  assert.match(r3.message, /c000\/f0003/);
  assert.match(r3.message, /no free spot/);
  assert.deepEqual(sent, ['0/0', '0/2']);
  assert.equal(frameKey({ combo: 12, frame: 345 }), 'c012/f0345');
  // a prepare that fails (the start refused) stops the run with its message
  const r4 = createRunner({ prepare: async () => { throw new Error('Bu adla ayarları farklı bir veri seti var; başka bir ad seç.'); },
    render: async () => 'x', send: async () => ({ status: 200 }), sleep: async () => {} });
  assert.equal(await r4.run(), 'stopped');
  assert.match(r4.message, /başka bir ad seç/);
});

test('frameMeta records a target fallback', () => {
  const { model, eff, extraEls, clutterItems } = tinyScene();
  const config = buildConfig({ scene: '0123456789abcdef', chosen: [1, 1], list: 'realistic',
    combinations: [['concrete'], ['stripping']], framesPerCombination: 10, modeShares: DEFAULTS.modeShares, seed: 5 });
  const draw = drawFor(config, 2, 1, 1);
  const job = { combo: 1, frame: 7, draw: 1, mode: 'target', cameraStorey: 1 };
  const pose = { x: 1, y: 4, z: 4.4, h: 1.4, yaw_deg: -30, pitch_deg: 3, roll_deg: 0.5, extra: 'dropped' };
  const stats = new Map([[0, { pixels: 500, box: [10, 20, 30, 80] }], [3, { pixels: 9000, box: [0, 600, 1920, 1080] }],
    [5, { pixels: 300, box: [0, 0, 1920, 40] }], [9, { pixels: 40, box: [700, 300, 705, 500] }],
    [10, { pixels: 900, box: [800, 400, 860, 600] }], [13, { pixels: 12, box: [1000, 450, 1003, 470] }]]);
  const info = describeInstances({ model, eff, extraEls, clutterItems });
  const shares = new Map([[0, { window: [-20, 0, 340, 480], visible_share: 0.8 }]]);
  const parts = new Map([[0, 0.9]]);
  const base = { name: 'deneme01', config, job, verify: false, sceneId: '0123456789abcdef', model, eff, draw, pose,
    exposure: 0.95, stats, info, shares, parts, code: { hashes: { 'web/app.js': '0123456789abcdef' }, changed: false },
    time: '2026-11-30T20:00:00+03:00' };
  // the target never reached a visible share of 0.5: the frame is a walk frame and says so
  const fell = frameMeta({ ...base, mode: 'walk', fallback: 'target', target: null });
  assert.deepEqual([fell.mode, fell.fallback, fell.planned_mode, fell.target], ['walk', 'target', 'target', null]);
  assert.equal(fell.camera.storey, 1);                           // the walk pose stands on the planned camera storey
  // a target frame that found its pose
  const hit = frameMeta({ ...base, mode: 'target', fallback: null, target: { id: 0, state: 'concrete', visible_share: 0.8 } });
  assert.deepEqual([hit.mode, hit.fallback, hit.planned_mode], ['target', null, 'target']);
  assert.deepEqual(hit.target, { id: 0, state: 'concrete', visible_share: 0.8 });
  // the frame's own fields (§8)
  assert.equal(hit.dataset, 'deneme01');
  assert.equal(hit.scene, '0123456789abcdef');
  assert.deepEqual([hit.seed, hit.combo, hit.frame, hit.draw, hit.verify], [5, 1, 7, 1, false]);
  assert.deepEqual(hit.combination, ['stripping']);
  assert.deepEqual(hit.camera.pose, { x: 1, y: 4, z: 4.4, h: 1.4, yaw_deg: -30, pitch_deg: 3, roll_deg: 0.5 });
  assert.deepEqual(hit.camera.intrinsics, { width: 1920, height: 1080, fx: 976.9, fy: 976.9, cx: 960, cy: 540 });
  const k1 = { width: 1920, height: 1080, fx: 976.0772588472522, fy: 986.3235067609775, cx: 960, cy: 540 };
  assert.deepEqual(frameMeta({ ...base, mode: 'target', fallback: null, target: null, camera: k1 }).camera.intrinsics, k1);
  assert.deepEqual([hit.camera.storey_name, hit.camera.exposure], ['Kat 1', 0.95]);
  assert.deepEqual(hit.storeys.map((s) => [s.index, s.name, s.state, s.slab_above, s.floor]),
    [[0, 'Zemin', 'concrete', true, true], [1, 'Kat 1', 'stripping', true, true]]);
  assert.deepEqual(hit.storeys[1].mixed, { share: 0.5, frontDir: 0, frontSeed: 2, halfShare: 0.5 });
  assert.equal(hit.storeys[0].mixed, null);
  assert.deepEqual(hit.scene_draw.seeds, draw.seeds);
  assert.deepEqual([hit.scene_draw.sun_elevation, hit.scene_draw.clutter_density], [draw.sun.elevation, draw.clutter.density]);
  assert.deepEqual(hit.code, base.code);
  assert.equal(hit.time, base.time);
  // one record per instance in the frame, by id, with the fields of §8
  assert.deepEqual(hit.instances.map((r) => r.id), [0, 3, 5, 9, 10, 13]);
  const by = new Map(hit.instances.map((r) => [r.id, r]));
  assert.deepEqual(Object.keys(by.get(0)), ['id', 'group', 'kind', 'role', 'clutter_kind', 'subkind', 'storey', 'state',
    'storey_state', 'open_faces', 'box', 'pixels', 'visible_share', 'parts_share', 'window', 'distance', 'plan']);
  const c0 = by.get(0);
  assert.deepEqual([c0.kind, c0.role, c0.group, c0.storey], ['element', 'column', 0, 1]);
  assert.equal(c0.state, stateOfElement(model.elements[0], eff));
  assert.deepEqual(c0.open_faces, openFacesOf(model.elements[0], eff));
  assert.deepEqual([c0.box, c0.pixels, c0.visible_share, c0.parts_share], [[10, 20, 30, 80], 500, 0.8, 0.9]);
  assert.deepEqual(c0.window, [-20, 0, 340, 480]);
  assert.ok(close(c0.distance, Math.hypot(2 - 1, 1 - 4)));
  assert.deepEqual(c0.plan, [2, 1]);
  assert.equal(c0.storey_state, 'stripping');
  // a slab is concrete whatever its storey's stage (kept as storey_state); no plan position, so no distance; no
  // shares where none were computed
  assert.deepEqual([by.get(3).state, by.get(3).storey_state, by.get(3).plan, by.get(3).distance, by.get(3).visible_share,
    by.get(3).parts_share, by.get(3).window, by.get(3).open_faces], ['concrete', 'stripping', null, null, null, null, null, null]);
  assert.deepEqual([by.get(5).state, by.get(5).storey_state], ['concrete', null]);   // the ceiling (storey 2): no storey of the scene
  assert.deepEqual([by.get(9).kind, by.get(9).role, by.get(9).state, by.get(9).group], ['prop', 'prop', 'prop', 9]);
  assert.deepEqual([by.get(10).kind, by.get(10).role, by.get(10).clutter_kind, by.get(10).state],
    ['clutter', null, 'worker', null]);
  assert.deepEqual([by.get(13).clutter_kind, by.get(13).group, by.get(13).storey, by.get(13).plan], ['prop_field', 11, 0, [7.5, 3]]);
  // drone frames: no camera storey
  const drone = frameMeta({ ...base, job: { ...job, mode: 'drone', cameraStorey: null }, mode: 'drone',
    pose: { ...pose, h: null }, shares: new Map(), parts: new Map() });
  assert.deepEqual([drone.camera.storey, drone.camera.storey_name, drone.camera.pose.h, drone.fallback], [null, null, null, null]);
  // an id that the scene does not know is a labelling bug: no record is made for it
  assert.throws(() => frameMeta({ ...base, mode: 'target', stats: new Map([[99, { pixels: 1, box: [0, 0, 1, 1] }]]) }), /99/);
  assert.deepEqual(JSON.parse(JSON.stringify(hit)), hit);        // plain JSON
});

test('describeInstances: states, groups and plan positions of elements, props and clutter', () => {
  const { model, eff, extraEls, clutterItems } = tinyScene();
  const info = describeInstances({ model, eff, extraEls, clutterItems });
  assert.deepEqual([...info.keys()].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
  for (const id of [0, 1, 2]) {                                  // the mixed storey: each its own state
    const el = model.elements[id];
    assert.equal(info.get(id).state, stateOfElement(el, eff));
    assert.deepEqual(info.get(id).open_faces, openFacesOf(el, eff));
  }
  assert.ok([0, 1, 2].some((id) => info.get(id).state === 'stripping_partial'));
  assert.equal(info.get(7).state, 'concrete');                   // a column of a concrete storey
  assert.deepEqual(info.get(7).open_faces, []);
  assert.deepEqual([info.get(0).storey_state, info.get(7).storey_state], ['stripping', 'concrete']);
  // slabs, beams and stairs are concrete whenever they exist, whatever the stage of their storey; that stage is
  // kept as storey_state (null for the ceiling over the top storey, which is no storey of the scene)
  assert.deepEqual([info.get(6).role, info.get(6).state, info.get(6).storey_state, info.get(6).open_faces], ['stair', 'concrete', 'concrete', null]);
  assert.deepEqual([info.get(4).role, info.get(4).state, info.get(4).storey_state, info.get(4).plan], ['beam', 'concrete', null, [5, 2.5]]);
  assert.deepEqual([info.get(3).state, info.get(3).storey_state], ['concrete', 'stripping']);
  assert.deepEqual([info.get(8).state, info.get(8).plan], ['concrete', null]);
  assert.deepEqual(info.get(9), { id: 9, group: 9, kind: 'prop', role: 'prop', clutter_kind: null, subkind: null,
    storey: 1, state: 'prop', storey_state: 'stripping', open_faces: null, plan: [4, 2] });
  assert.deepEqual(info.get(11), { id: 11, group: 11, kind: 'clutter', role: null, clutter_kind: 'prop_field', subkind: null,
    storey: 0, state: null, storey_state: 'concrete', open_faces: null, plan: [7, 3],
    obb: { cx: 7, cy: 3, ux: 1, uy: 0, a: 0.6, b: 0.1 } });   // clutter records carry their plan box (TWIN_PLAN Task 4)
  // a starter-bar storey: its floor slab is concrete (never 'starter_bars'); the slab and beam above it do not exist
  const eff2 = { ...resolveStoreys(model.storeys, ['concrete', 'starter_bars'], {}), element: new Map(), sceneSeed: 11 };
  const info2 = describeInstances({ model, eff: eff2, extraEls: [], clutterItems: [] });
  assert.deepEqual([info2.get(3).state, info2.get(3).storey_state], ['concrete', 'starter_bars']);
  assert.deepEqual([info2.get(0).state, info2.get(0).storey_state], ['starter_bars', 'starter_bars']);
  assert.deepEqual([info2.get(4).state, info2.get(5).state], [null, null]);
  // the whole storey in formwork (formwork_deck): the beam and the slab above it are not cast and do not exist, but
  // the page draws their formwork under their ids, so their label is 'formwork'; the floor slab stays concrete
  const eff3 = { ...resolveStoreys(model.storeys, ['concrete', 'formwork_deck'], {}), element: new Map(), sceneSeed: 11 };
  assert.deepEqual([eff3.state, eff3.slabAbove, eff3.warnings], [['concrete', 'formwork_deck'], [true, false], []]);
  const info3 = describeInstances({ model, eff: eff3, extraEls: [], clutterItems: [] });
  assert.deepEqual([info3.get(4).role, info3.get(4).state, info3.get(4).storey_state, info3.get(4).open_faces], ['beam', 'formwork', null, null]);
  assert.deepEqual([info3.get(5).role, info3.get(5).state, info3.get(5).storey_state, info3.get(5).open_faces], ['slab', 'formwork', null, null]);
  assert.deepEqual([info3.get(3).state, info3.get(3).storey_state], ['concrete', 'formwork_deck']);
  assert.deepEqual([info3.get(0).state, info3.get(0).storey_state, info3.get(0).open_faces], ['formwork', 'formwork_deck', []]);
  assert.deepEqual([info3.get(6).state, info3.get(8).state], ['concrete', 'concrete']);   // the storey below is cast
  // on the lowest storey: the slab and beam of storey 1 are its ceiling, and the stair of the storey does not exist
  const eff4 = { ...resolveStoreys(model.storeys, ['formwork_deck', 'empty'], {}), element: new Map(), sceneSeed: 11 };
  const info4 = describeInstances({ model, eff: eff4, extraEls: [], clutterItems: [] });
  assert.deepEqual([info4.get(3).state, info4.get(3).storey_state], ['formwork', 'empty']);
  assert.deepEqual([info4.get(4).state, info4.get(5).state, info4.get(6).state, info4.get(8).state], [null, null, null, 'concrete']);
  // the same elements above a storey in formwork with its top open: nothing is drawn there, no label
  const eff5 = { ...resolveStoreys(model.storeys, ['concrete', 'formwork_open'], {}), element: new Map(), sceneSeed: 11 };
  const info5 = describeInstances({ model, eff: eff5, extraEls: [], clutterItems: [] });
  assert.deepEqual([info5.get(4).state, info5.get(5).state], [null, null]);
  assert.deepEqual([info5.get(0).state, info5.get(3).state], ['formwork', 'concrete']);
  assert.deepEqual([info.get(12).group, info.get(12).plan], [11, [6.5, 3]]);
  // crop candidates: the columns and walls of the camera storey that are in the frame
  const stats = new Map([[0, {}], [2, {}], [3, {}], [7, {}], [9, {}]]);
  assert.deepEqual(cropCandidates(stats, info, 1), [0, 2]);
  assert.deepEqual(cropCandidates(stats, info, 0), [7]);
});

test('instanceStats counts each instance and boxes it, top-down, from bottom-up buffers', () => {
  const W = 4, H = 3;
  const inst = Uint16Array.from([
    0, 1, 1, 0,                     // the bottom row (image y = 2)
    0, 0, 3, 3,                     // y = 1
    2, 0, 0, 3,                     // the top row (y = 0)
  ]);
  const s = instanceStats(inst, W, H);
  assert.deepEqual([...s.keys()], [0, 1, 2]);                     // ids (inst - 1), ascending
  assert.deepEqual(s.get(0), { pixels: 2, box: [1, 2, 3, 3] });  // [x0, y0, x1, y1), x1 and y1 exclusive
  assert.deepEqual(s.get(1), { pixels: 1, box: [0, 0, 1, 1] });
  assert.deepEqual(s.get(2), { pixels: 3, box: [2, 0, 4, 2] });
  assert.deepEqual(instanceStats(inst, W, H, false).get(0).box, [1, 0, 3, 1]);
  assert.equal(instanceStats(new Uint16Array(12), W, H).size, 0);
  const top = new Uint16Array(12);
  top[11] = 65535;                                                // the highest id the 16-bit map holds
  assert.deepEqual(instanceStats(top, W, H).get(65534), { pixels: 1, box: [3, 0, 4, 1] });
  assert.throws(() => instanceStats(new Uint16Array(11), W, H), RangeError);
});

test('drawFor: fixed storeys round the range, one seeded draw per combination and draw, each mixed storey its own', () => {
  const config = { chosen: [1, 3], combinations: [['concrete', 'stripping', 'erection'], ['concrete', 'concrete', 'concrete']],
    framesPerCombination: 10, modeShares: DEFAULTS.modeShares, seed: 9 };
  assert.deepEqual(storeyStates(6, [1, 3], ['concrete', 'stripping', 'erection']),
    ['concrete', 'concrete', 'stripping', 'erection', 'empty', 'empty']);
  assert.throws(() => storeyStates(3, [1, 3], ['concrete', 'stripping', 'erection']), RangeError);
  assert.throws(() => storeyStates(6, [1, 3], ['concrete']), RangeError);
  const d = drawFor(config, 6, 0, 2);
  assert.deepEqual(d.requested, ['concrete', 'concrete', 'stripping', 'erection', 'empty', 'empty']);
  assert.deepEqual(d.mixed.map(Boolean), [false, false, true, true, false, false]);
  assert.notDeepEqual(d.mixed[2], d.mixed[3]);                     // two mixed storeys progress independently
  for (const m of [d.mixed[2], d.mixed[3]]) {
    assert.deepEqual(Object.keys(m).sort(), ['frontDir', 'frontSeed', 'halfShare', 'share']);
    assert.ok(m.share >= 0.1 && m.share < 0.9 && m.frontDir >= 0 && m.frontDir < 2 * Math.PI);
    assert.ok(m.halfShare >= 0.1 && m.halfShare < 0.2 && Number.isInteger(m.frontSeed) && m.frontSeed >= 0);
  }
  const s = drawSettings(rngOf(9, 'draw', 0, 2));                 // the draw's own stream
  assert.deepEqual(d.seeds, { geometry: s.geometrySeed, plywood: s.plywoodSeed, clutter: s.clutterSeed });
  assert.deepEqual(d.clutter, { on: true, density: s.clutterDensity });
  assert.deepEqual(d.sun, { elevation: s.sunElevation, azimuth: s.sunAzimuth });
  assert.deepEqual(drawFor(config, 6, 0, 2), d);                  // deterministic
  assert.notDeepEqual(drawFor(config, 6, 0, 3).sun, d.sun);       // the next draw
  assert.notDeepEqual(drawFor(config, 6, 1, 2).sun, d.sun);       // another combination
  assert.notDeepEqual(drawFor({ ...config, seed: 10 }, 6, 0, 2).sun, d.sun);
  assert.deepEqual(drawFor(config, 6, 1, 0).mixed, [null, null, null, null, null, null]);
  assert.throws(() => drawFor(config, 3, 0, 0), RangeError);       // the range does not fit the scene
  // the exposure is jittered per frame (§8): 0.9 x 2^U(-0.3, 0.3) from its own stream
  const ex = Array.from({ length: 2000 }, (_, f) => frameExposure(9, 0, f));
  assert.ok(ex.every((e) => e >= 0.9 * 2 ** -0.3 && e < 0.9 * 2 ** 0.3));
  assert.equal(new Set(ex.slice(0, 5)).size, 5);                  // the 5 frames of a draw differ
  assert.equal(frameExposure(9, 0, 3), drawSettings(rngOf(9, 'exposure', 0, 3)).exposure);
  const ev = ex.map((e) => Math.log2(e / 0.9));
  assert.ok(Math.abs(ev.reduce((a, b) => a + b, 0) / ev.length) < 0.02);
});

test('RANGES records the scene-draw ranges of datagen_math.drawSettings', () => {
  const inside = (x, [lo, hi]) => x >= lo && x <= hi;
  for (let i = 0; i < 3000; i++) {
    const d = drawSettings(mulberry32(i));
    assert.ok(inside(d.sunElevation, RANGES.sunElevationDeg) && inside(d.sunAzimuth, RANGES.sunAzimuthDeg));
    assert.ok(inside(d.clutterDensity, RANGES.clutterDensity) && inside(d.mixed.share, RANGES.mixedShare));
    assert.ok(inside(d.mixed.frontDir, RANGES.frontDirRad) && inside(d.mixed.halfShare, RANGES.halfShare));
    assert.ok(inside(Math.log2(d.exposure / RANGES.exposureBase), RANGES.exposureEv));
  }
  assert.equal(RANGES.drawEvery, 5);
  assert.deepEqual(JSON.parse(JSON.stringify(RANGES)), RANGES);
});

test('targetList draws one state among those on the camera storey, then its columns and walls in a seeded order', () => {
  const obb = { cx: 0, cy: 0, ux: 1, uy: 0, a: 0.3, b: 0.3 };
  const els = [
    ...['concrete', 'concrete', 'concrete', 'formwork', 'formwork', 'starter_bars'].map((st, i) => ({ id: i, role: i === 2 ? 'wall' : 'column', storey: 1, obb, st })),
    { id: 6, role: 'column', storey: 0, obb, st: 'concrete' },
    { id: 7, role: 'beam', storey: 1, obb, st: 'erection_partial' },
    { id: 8, role: 'column', storey: 1, obb: null, st: 'erection_partial' },
    { id: 9, role: 'column', storey: 1, obb, st: null },          // not standing
  ];
  const stateOf = (el) => el.st;
  const counts = {}, firsts = new Set();
  for (let i = 0; i < 3000; i++) {
    const t = targetList(els, stateOf, 1, mulberry32(i));
    counts[t.state] = (counts[t.state] || 0) + 1;
    assert.equal(t.elements.length, els.filter((e) => e.id < 6 && e.st === t.state).length);
    assert.ok(t.elements.every((e) => e.storey === 1 && e.st === t.state && e.obb && (e.role === 'column' || e.role === 'wall')));
    if (t.state === 'concrete') firsts.add(t.elements[0].id);
  }
  assert.deepEqual(Object.keys(counts).sort(), ['concrete', 'formwork', 'starter_bars']);
  for (const s of Object.keys(counts)) assert.ok(Math.abs(counts[s] / 3000 - 1 / 3) < 0.04, `${s}: ${counts[s]}`);   // by state
  assert.deepEqual([...firsts].sort(), [0, 1, 2]);                // the order is shuffled
  assert.deepEqual(targetList(els, stateOf, 1, mulberry32(5)), targetList(els, stateOf, 1, mulberry32(5)));
  assert.deepEqual(targetList(els, stateOf, 4, mulberry32(1)), { state: null, elements: [] });
});

test('verifySample and verifyJobs: a seeded sample of min(40, done) done frames, the verified ones skipped', () => {
  assert.equal(VERIFY_COUNT, 40);
  const few = { c000: [0, 1, 2, 3, 4], c002: [1, 3] };
  assert.deepEqual(verifySample(few, 3).map(key), ['0/0', '0/1', '0/2', '0/3', '0/4', '2/1', '2/3']);
  const all = (n) => Array.from({ length: n }, (_, i) => i);
  const big = { c000: all(50), c001: all(50) };
  const v = verifySample(big, 3);
  assert.equal(v.length, 40);
  assert.equal(new Set(v.map(key)).size, 40);
  assert.deepEqual(v.map(key), [...v].sort((a, b) => a.combo - b.combo || a.frame - b.frame).map(key));   // drawn in order
  assert.deepEqual(verifySample(big, 3), v);                      // seeded
  assert.notDeepEqual(verifySample(big, 4), v);
  assert.ok(v.some((e) => e.combo === 0) && v.some((e) => e.combo === 1));
  assert.deepEqual(verifySample({}, 3), []);
  const config = { ...CONFIG, framesPerCombination: 50 };
  const plan = framePlan(config);
  const jobs = verifyJobs(plan, big, ['c000_f0003', 'c001_f0049'], 3);
  const skipped = v.filter((e) => ['0/3', '1/49'].includes(key(e))).length;
  assert.equal(jobs.length, 40 - skipped);
  assert.ok(jobs.every((j) => j.verify === true && plan.some((e) => key(e) === key(j) && e.mode === j.mode && e.draw === j.draw
    && e.cameraStorey === j.cameraStorey)));
  assert.ok(!jobs.some((j) => ['0/3', '1/49'].includes(key(j))));
});

test('buildConfig and configProblems check what the server would refuse, before a start', () => {
  assert.deepEqual(DEFAULTS, { list: 'realistic', framesPerCombination: 50, modeShares: { target: 0.6, walk: 0.3, drone: 0.1 }, seed: 1 });
  assert.equal(MAX_CHOSEN, 5);
  const combos = enumerateCombinations(5, 'rules');
  assert.equal(combos.length, 968);                                 // 4 (3^5 - 1), with formwork_deck
  const cfg = buildConfig({ scene: 'e5127354c1703815', chosen: [1, 5], list: 'rules', combinations: combos,
    framesPerCombination: 50, modeShares: DEFAULTS.modeShares, seed: 1 });
  assert.deepEqual(Object.keys(cfg).sort(), ['chosen', 'combinations', 'estimateBytes', 'framesPerCombination', 'list',
    'modeShares', 'ranges', 'scene', 'seed', 'version']);
  assert.deepEqual([cfg.version, cfg.scene, cfg.chosen, cfg.list, cfg.seed], [1, 'e5127354c1703815', [1, 5], 'rules', 1]);
  assert.equal(cfg.estimateBytes, 968 * 50 * BYTES_PER_FRAME);
  assert.deepEqual(cfg.ranges, RANGES);
  assert.deepEqual(configProblems('deneme01', cfg, 6), []);
  const bytes = new TextEncoder().encode(JSON.stringify({ name: 'deneme01', config: cfg })).length;
  assert.ok(bytes <= MAX_START_BYTES, `${bytes} bytes`);           // 5 storeys, every rule-valid combination: under 64 KB
  assert.doesNotThrow(() => framePlan(cfg));
  const with4 = (o) => configProblems('deneme01', buildConfig({ scene: 'e5127354c1703815', chosen: [2, 5], list: 'realistic',
    combinations: enumerateCombinations(4, 'realistic'), framesPerCombination: 50, modeShares: DEFAULTS.modeShares, seed: 1, ...o }), 6);
  assert.deepEqual(with4({}), []);
  assert.equal(with4({ chosen: [0, 5], combinations: enumerateCombinations(6, 'realistic') }).length, 1);   // 6 storeys
  assert.equal(with4({ chosen: [3, 6] }).length, 1);              // past the scene's storeys
  assert.equal(with4({ combinations: [] }).length, 1);
  assert.equal(with4({ combinations: [['concrete', 'empty', 'empty', 'empty']] }).length, 1);   // not realistic (rule 4)
  assert.equal(with4({ combinations: [['concrete', 'concrete']] }).length, 1);                   // wrong length
  assert.equal(with4({ framesPerCombination: 0 }).length, 1);
  assert.equal(with4({ framesPerCombination: 10001 }).length, 1);
  assert.equal(with4({ framesPerCombination: 2.5 }).length, 1);
  assert.equal(with4({ modeShares: { target: 0.6, walk: 0.3, drone: 0.2 } }).length, 1);
  assert.equal(with4({ modeShares: { target: 1.2, walk: -0.3, drone: 0.1 } }).length, 1);
  assert.equal(with4({ seed: -1 }).length, 1);
  assert.equal(with4({ seed: 2 ** 32 }).length, 1);
  assert.equal(with4({ seed: 1.5 }).length, 1);
  assert.equal(with4({ list: 'all' }).length, 1);
  assert.deepEqual(with4({ modeShares: { target: 0, walk: 0, drone: 1 }, seed: 4294967295 }), []);
  // dataset names as server.py's DATASET_NAME, and no device name Windows keeps
  for (const bad of ['', 'A', 'a b', '../x', '-x', '_x', 'x'.repeat(49), 'nul', 'com1', 'LPT1', 'ğ', 'a.b', 'x\n']) {
    assert.ok(nameProblem(bad), JSON.stringify(bad));
  }
  for (const ok of ['deneme01', 'a', '0_x-y', 'x'.repeat(48), 'console', 'com10']) assert.equal(nameProblem(ok), '', ok);
  assert.equal(configProblems('nul', cfg, 6).length, 1);
});

test('estimate counts the frames, their bytes and their time', () => {
  const cfg = { combinations: [['concrete'], ['starter_bars'], ['formwork_open']], framesPerCombination: 50 };
  assert.deepEqual(estimate(cfg), { frames: 150, bytes: 150 * 4.5e6, seconds: 150 * SECONDS_PER_FRAME });
  assert.deepEqual(estimate(cfg, 2e6, 1), { frames: 150, bytes: 3e8, seconds: 150 });
  assert.deepEqual(estimate({ combinations: [], framesPerCombination: 50 }), { frames: 0, bytes: 0, seconds: 0 });
  assert.deepEqual(estimate({}), { frames: 0, bytes: 0, seconds: 0 });
  assert.equal(estimate({ combinations: enumerateCombinations(4, 'realistic'), framesPerCombination: 50 }).frames, 3850);   // 77 x 50
});

test('the samplers\' plan boxes and the drone\'s top floor', () => {
  const { model, eff } = tinyScene();
  const box = chosenBox(model, [1, 1]);                           // the chosen storeys' columns and walls
  assert.ok(close(box.min[0], 1.7) && close(box.min[1], 0.7) && close(box.max[0], 10) && close(box.max[1], 2.1));
  assert.deepEqual(chosenBox({ ...model, elements: [] }, [1, 1]), { min: [-1, -1], max: [12, 7] });   // else the scene's
  assert.deepEqual(floorBox(model, 1), { min: [0, 0], max: [10, 5] });   // the camera storey's floor slabs
  assert.deepEqual(floorBox(model, 0), { min: [-1, -1], max: [12, 7] });
  assert.deepEqual(floorBox(model, 5), { min: [-1, -1], max: [12, 7] });
  assert.equal(topFloorZ(model, eff), 6);                         // the top storey's slab above is cast: its top
  const open = { ...resolveStoreys(model.storeys, ['concrete', 'starter_bars']), element: new Map() };
  assert.equal(topFloorZ(model, open), 3);                        // else the highest floor
  // a formwork_deck storey: the drone clears its ceiling formwork (the top of the slab that will be cast on it)
  const deckTop = { ...resolveStoreys(model.storeys, ['concrete', 'formwork_deck']), element: new Map() };
  assert.deepEqual([deckTop.slabAbove[1], topFloorZ(model, deckTop)], [false, 6]);
  const deckLow = { ...resolveStoreys(model.storeys, ['formwork_deck', 'empty']), element: new Map() };
  assert.deepEqual([deckLow.floor[1], topFloorZ(model, deckLow)], [false, 3]);
  assert.equal(topFloorZ({ ...model, elements: [] }, deckTop), 3);   // no slab element above: the storey's floor
  assert.equal(POSE_CLEARANCE, 0.5);
});

test('a begin() that throws stops the run cleanly and the runner can run again', async () => {
  const calls = [];
  let fail = true;
  const rr = createRunner({
    begin: () => { calls.push('begin'); if (fail) throw new Error('shader yok'); },
    end: (o) => calls.push(`end:${o}`),
    prepare: async () => { calls.push('prepare'); return [{ combo: 0, frame: 0 }]; },
    render: async () => 'x', send: async () => ({ status: 200 }), sleep: async () => {},
    onEvent: (e) => calls.push(`ev:${e.type}`),
  });
  assert.equal(await rr.run(), 'stopped');
  assert.equal(rr.active, false);
  assert.equal(rr.state, 'stopped');
  assert.match(rr.message, /shader yok/);
  assert.equal(rr.prepared, false);
  assert.ok(!calls.includes('prepare'));
  assert.ok(calls.includes('end:stopped'));
  fail = false;
  assert.equal(await rr.run(), 'done');              // the promise was cleared: a new loop starts
  assert.equal(rr.prepared, true);
});

test('prepared tells a refused start from a stop after the start', async () => {
  const bad = createRunner({ prepare: async () => { throw new Error('refused'); }, render: async () => 'x',
    send: async () => ({ status: 200 }), sleep: async () => {} });
  assert.equal(await bad.run(), 'stopped');
  assert.equal(bad.prepared, false);
  const mid = createRunner({ prepare: async () => [{ combo: 0, frame: 0 }], render: async () => { throw new Error('boom'); },
    send: async () => ({ status: 200 }), sleep: async () => {} });
  assert.equal(await mid.run(), 'stopped');
  assert.equal(mid.prepared, true);
});

test('runner: a frame left out (render gives null) is counted and reported, and the run still ends as done', async () => {
  const plan = framePlan(CONFIG);
  const sent = [], events = [];
  let runner = null;
  runner = createRunner({
    prepare: async () => plan,
    render: async (job) => {
      if (key(job) === '1/4') runner.pause('user');              // asked during the last frame, which is left out
      return key(job) === '0/1' || key(job) === '1/4' ? null : key(job);
    },
    send: async (k) => { sent.push(k); return { status: 200, body: { ok: true } }; },
    sleep: async () => {},
    onEvent: (e) => events.push(e),
  });
  assert.equal(runner.skipped, 0);
  assert.equal(await runner.run(), 'done');
  assert.deepEqual([runner.done, runner.skipped, runner.total], [8, 2, 10]);
  assert.equal(sent.length, 8);
  assert.deepEqual(events.filter((e) => e.type === 'skip').map((e) => [key(e.job), e.skipped]), [['0/1', 1], ['1/4', 2]]);
  // a new loop counts again
  assert.equal(await runner.run(), 'done');
  assert.equal(runner.skipped, 2);
});

test('drawIdentity: the page state a scene draw was applied to, and whether it changed since', () => {
  const state = { requested: ['concrete', 'stripping'], mixed: [null, { share: 0.5 }], seeds: { geometry: 1, plywood: 2, clutter: 3 },
    clutter: { on: true, density: 1.5 }, sun: { elevation: 40, azimuth: 120 } };
  const page = { model: { storeys: [] }, eff: { state: ['concrete', 'stripping'] }, drawState: () => JSON.parse(JSON.stringify(state)) };
  const id = drawIdentity(page);
  assert.equal(identityChanged(id, page), false);
  assert.equal(identityChanged(id, { ...page, eff: { state: ['concrete', 'stripping'] } }), true);   // applyStates ran: a new eff
  assert.equal(identityChanged(id, { ...page, model: { storeys: [] } }), true);                     // another scene
  for (const change of [(s) => { s.sun.azimuth = 121; }, (s) => { s.sun.elevation = 41; }, (s) => { s.seeds.clutter = 4; },
    (s) => { s.seeds.geometry = 9; }, (s) => { s.clutter.density = 2; }, (s) => { s.clutter.on = false; },
    (s) => { s.requested[1] = 'concrete'; }, (s) => { s.mixed[1].share = 0.6; }]) {
    const other = JSON.parse(JSON.stringify(state));
    change(other);
    assert.equal(identityChanged(id, { ...page, drawState: () => other }), true);
  }
  assert.equal(identityChanged(null, page), true);                // no draw applied yet
});

// ------------------------------------------------------------------------------------------------ replay (TWIN_PLAN Task 4)

const K1_CAMERA = { width: 1920, height: 1080, fx: 976.0772588472522, fy: 986.3235067609775, cx: 960, cy: 540 };
const SHA_A = 'a1'.repeat(32), SHA_B = 'b2'.repeat(32);

// a synthetic replay table in replay_table.py's shape (cmp728-replay/1): 4 rows of one walk on storey 1. n storeys:
// 6 as the site's scene (range 1-5), or 2 to fit tinyScene (range 1-1).
function replayTable(kind, n = 6) {
  const rows = [0, 1, 2, 3].map((i) => ({ row: i, frame: `Kat_1d_000${i + 7}_t000${i}.50s.jpg`, t_s: i + 0.5, x: 1 + i, y: 4,
    z: 4.4, h: 1.4, yaw_deg: 10 * i - 5, pitch_deg: 1.5, roll_deg: -0.5, exposure: 0.8 + 0.05 * i, plan_x: i, plan_y: 2,
    flags: { rolled: false, has_views: i % 2 === 0, outside_slab: i === 3, over_hole: false, near_element: false },
    crop_keys: i ? ['S1'] : [] }));
  const t = { format: 'cmp728-replay/1', name: `kat1-${kind}`, kind, floor: 'Kat_1', floor_code: '1d', tour: 'Kat_1d',
    scene: '0123456789abcdef', shift: [11.9219, 19.7858], camera_storey: 1, floor_top: 3, seed: 1, camera: { ...K1_CAMERA },
    draw: { sun: { elevation: 56, azimuth: 22, compass_azimuth: 158, assumed: true }, clutter_density: 2.632438656409405,
      seeds: { geometry: 3968608947, plywood: 782946472, clutter: 2995715860 } },
    keep_out: [{ storey: 1, x: 1, y: 4, r: 0.4 }, { storey: 1, x: 1.25, y: 4, r: 0.4 }, { storey: 1, x: 4, y: 4, r: 0.4 }],
    states: null, rows, excluded: [{ frame: 'Kat_1d_0001_t0000.00s.jpg', reason: 'offlevel' }], inputs: {} };
  const above = Array.from({ length: n - 2 }, () => 'empty');
  if (kind === 'twin') {
    t.states = { storey_keys: ['concrete', 'stripping', ...above], elements: [
      { id: 0, key: 'S1', state: 'formwork', open_faces: null, source: 'label' },
      { id: 1, key: 'S2', state: 'stripping_partial', open_faces: null, source: 'mapped' },
      { id: 2, key: null, state: 'concrete', open_faces: null, source: 'default' }] };
  } else if (kind === 'mixed') {
    const setting = (i) => ({ share: 0.2 + 0.1 * i, frontDir: 1 + i, halfShare: 0.15, frontSeed: 100 + i });
    const combos = n === 2 ? [['stripping'], ['concrete'], ['formwork_cast']]
      : [['concrete', 'stripping', 'erection', 'empty', 'empty'], ['concrete', 'concrete', 'concrete', 'concrete', 'concrete'],
        ['stripping', 'formwork_open', 'empty', 'empty', 'empty']];
    t.states = { range: [1, n - 1], list: 'realistic', combinations: combos, row_combo: [2, 0, 2, 1],
      mixed_settings: combos.map((c, ci) => c.map((s, k) => (s === 'stripping' || s === 'erection' ? setting(ci * 5 + k) : null))) };
  }
  return t;
}

test('replayPlan orders twin by row and mixed by combination', () => {
  const twin = replayTable('twin'), mixed = replayTable('mixed');
  assert.deepEqual(replayPlan(twin), [0, 1, 2, 3].map((r) => ({ combo: 0, frame: r, draw: 0, mode: 'replay', cameraStorey: 1, row: r })));
  assert.deepEqual(replayPlan(mixed), [[0, 1], [1, 3], [2, 0], [2, 2]].map(([draw, r]) => (
    { combo: 0, frame: r, draw, mode: 'replay', cameraStorey: 1, row: r })));
  // every row once, stored as c000/f<row:04d>, and a resume skips the saved ones
  assert.deepEqual(replayPlan(mixed).map(frameKey), ['c000/f0001', 'c000/f0003', 'c000/f0000', 'c000/f0002']);
  assert.deepEqual(planRemaining(replayPlan(mixed), { c000: [3, 0] }).map((e) => e.row), [1, 2]);
  // a table of another floor: its own camera storey
  assert.deepEqual(new Set(replayPlan({ ...twin, camera_storey: 2 }).map((e) => e.cameraStorey)), new Set([2]));
  // 1936 rows on 3 combinations: sorted by (draw, row), each row once
  const big = replayTable('mixed');
  big.rows = Array.from({ length: 1936 }, (_, i) => ({ ...big.rows[0], row: i }));
  big.states.row_combo = big.rows.map((_, i) => (i * 37) % 3);
  const plan = replayPlan(big);
  assert.deepEqual(plan.map((e) => e.row).sort((a, b) => a - b), big.rows.map((r) => r.row));
  for (let i = 1; i < plan.length; i++) {
    assert.ok(plan[i - 1].draw < plan[i].draw || (plan[i - 1].draw === plan[i].draw && plan[i - 1].row < plan[i].row));
  }
  assert.ok(plan.every((e) => e.draw === big.states.row_combo[e.row]));
  // a table without states (kat2-twin-rows), a broken row index and a combination index outside the list: errors
  assert.throws(() => replayPlan(replayTable('rows')), /durum/);
  assert.throws(() => replayPlan({ ...twin, rows: [twin.rows[1]] }), /satır/);
  assert.throws(() => replayPlan({ ...mixed, states: { ...mixed.states, row_combo: [2, 0, 3, 1] } }), /kombinasyon/);
  assert.throws(() => replayPlan({ ...mixed, states: { ...mixed.states, row_combo: [2, 0] } }), /kombinasyon/);
  assert.throws(() => replayPlan(null), /tablo/i);
});

test('drawForReplay gives twin and mixed the same seeds, sun, density and keepOut', () => {
  const twin = replayTable('twin'), mixed = replayTable('mixed');
  const fixed = (d) => ({ seeds: d.seeds, clutter: d.clutter, sun: d.sun, keepOut: d.keepOut, cameraStorey: d.cameraStorey });
  const want = { seeds: { geometry: 3968608947, plywood: 782946472, clutter: 2995715860 },
    clutter: { on: true, density: 2.632438656409405, fixed: true }, sun: { elevation: 56, azimuth: 22 },
    keepOut: twin.keep_out, cameraStorey: 1 };
  for (const r of [0, 1, 2, 3]) {
    const a = drawForReplay(twin, r), b = drawForReplay(mixed, r);
    assert.deepEqual(Object.keys(a), ['requested', 'mixed', 'seeds', 'clutter', 'sun', 'elementStates', 'keepOut', 'cameraStorey']);
    assert.deepEqual(Object.keys(b), Object.keys(a));
    assert.deepEqual(fixed(a), want);
    assert.deepEqual(fixed(b), fixed(a));
    assert.equal(JSON.stringify(fixed(b)), JSON.stringify(fixed(a)));
    // twin: the table's storey keys and element states, the same on every row
    assert.deepEqual(a.requested, ['concrete', 'stripping', 'empty', 'empty', 'empty', 'empty']);
    assert.deepEqual(a.mixed, [null, null, null, null, null, null]);
    assert.deepEqual(a.elementStates, twin.states.elements);
    // mixed: concrete below the range, then the row's combination; its mixed settings behind a null for storey 0
    const ci = mixed.states.row_combo[r];
    assert.deepEqual(b.requested, ['concrete', ...mixed.states.combinations[ci]]);
    assert.deepEqual(b.mixed, [null, ...mixed.states.mixed_settings[ci]]);
    assert.deepEqual(b.elementStates, []);
    b.mixed.forEach((m, k) => assert.equal(m !== null, ['stripping', 'erection'].includes(b.requested[k]), `row ${r} storey ${k}`));
  }
  assert.deepEqual(drawForReplay(mixed, 1).mixed[2], { share: 0.30000000000000004, frontDir: 2, halfShare: 0.15, frontSeed: 101 });
  // a plan entry stands for its row
  assert.deepEqual(drawForReplay(mixed, replayPlan(mixed)[3]), drawForReplay(mixed, 2));
  // a scene with more storeys than the table names: 'empty' above; fewer: an error
  assert.deepEqual(drawForReplay(mixed, 0, 8).requested, ['concrete', 'stripping', 'formwork_open', 'empty', 'empty', 'empty', 'empty', 'empty']);
  assert.deepEqual(drawForReplay(mixed, 0, 8).mixed.length, 8);
  assert.deepEqual(drawForReplay(twin, 0, 8).requested.slice(5), ['empty', 'empty', 'empty']);
  assert.throws(() => drawForReplay(mixed, 0, 5), RangeError);
  assert.throws(() => drawForReplay(twin, 0, 5), RangeError);
  // the draw is the caller's own: changing it leaves the table as it was
  const d = drawForReplay(twin, 0);
  d.seeds.geometry = 1; d.requested[0] = 'empty'; d.keepOut.pop(); d.elementStates.pop(); d.sun.elevation = 1;
  assert.deepEqual(twin, replayTable('twin'));
  const e = drawForReplay(mixed, 1);
  e.mixed[2].share = 9; e.requested[1] = 'empty';
  assert.deepEqual(mixed, replayTable('mixed'));
  // no such row, no states
  for (const bad of [-1, 4, 1.5, '1', null]) assert.throws(() => drawForReplay(twin, bad), RangeError, String(bad));
  assert.throws(() => drawForReplay(replayTable('rows'), 0), /durum/);
  // the draw applies as the generator's own does: the storey states resolve without a forced change
  const req = drawForReplay(mixed, 1);
  const eff = resolveStoreys(Array.from({ length: 6 }, (_, k) => ({ index: k, name: `K${k}`, elevation: 3 * k, floor_top: 3 * k, soffit: 3 * k + 2.7 })),
    req.requested, { mixed: req.mixed });
  assert.deepEqual(eff.state, req.requested);
});

test('replayConfigProblems flags a wrong sha256 and an empty table', () => {
  for (const kind of ['twin', 'mixed']) {
    const table = replayTable(kind);
    const cfg = buildReplayConfig({ name: table.name, table, sha256: SHA_A });
    assert.deepEqual(cfg, { version: 1, replay: { table: `kat1-${kind}`, sha256: SHA_A, kind }, scene: '0123456789abcdef', seed: 1,
      framesPerCombination: 4, combinations: [['replay']], estimateBytes: 4 * BYTES_PER_FRAME });
    assert.deepEqual(Object.keys(cfg), ['version', 'replay', 'scene', 'seed', 'framesPerCombination', 'combinations', 'estimateBytes']);
    assert.deepEqual(estimate(cfg), { frames: 4, bytes: 4 * BYTES_PER_FRAME, seconds: 4 * SECONDS_PER_FRAME });
    assert.deepEqual(replayConfigProblems('ikiz01', cfg, table, SHA_A), []);
    // the table changed since the config was made, or is not the one the config names
    assert.deepEqual(replayConfigProblems('ikiz01', cfg, table, SHA_B), ['Yeniden oynatma tablosu değişmiş.']);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, replay: { ...cfg.replay, sha256: SHA_A.toUpperCase() } }, table, SHA_A.toUpperCase()).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, table, undefined).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, { ...table, name: 'baska' }, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, replay: { ...cfg.replay, kind: kind === 'twin' ? 'mixed' : 'twin' } }, table, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, replay: undefined }, table, SHA_A).length, 1);
    // an empty table
    const empty = { ...table, rows: [] };
    if (kind === 'mixed') empty.states = { ...table.states, row_combo: [] };
    assert.deepEqual(replayConfigProblems('ikiz01', buildReplayConfig({ name: table.name, table: empty, sha256: SHA_A }), empty, SHA_A),
      ['Yeniden oynatma tablosunda hiç kare yok.']);
    // the other things a start would trip over: the dataset name, the row count, the scene, the seed, the rows
    assert.deepEqual(replayConfigProblems('İkiz', cfg, table, SHA_A), [nameProblem('İkiz')]);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, framesPerCombination: 3 }, table, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, combinations: [['replay'], ['replay']] }, table, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, scene: 'fedcba9876543210' }, table, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', { ...cfg, seed: -1 }, table, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, { ...table, rows: table.rows.slice().reverse() }, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, { ...table, format: 'cmp728-replay/2' }, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, { ...table, camera: { ...K1_CAMERA, fx: 0 } }, SHA_A).length, 1);
    assert.equal(replayConfigProblems('ikiz01', cfg, { ...table, states: null }, SHA_A).length, 1);
    const many = { ...table, rows: Array.from({ length: 10001 }, (_, i) => ({ ...table.rows[0], row: i })) };
    if (kind === 'mixed') many.states = { ...table.states, row_combo: many.rows.map(() => 0) };
    assert.equal(replayConfigProblems('ikiz01', buildReplayConfig({ name: table.name, table: many, sha256: SHA_A }), many, SHA_A).length, 1);
    // what the server takes: a small body whatever the table's size
    assert.ok(new TextEncoder().encode(JSON.stringify({ name: 'ikiz01', config: cfg })).length < 1024);
    for (const p of replayConfigProblems('x y', { ...cfg, seed: 1.5 }, { ...table, rows: [] }, SHA_B)) assert.equal(typeof p, 'string');
  }
  // a table without states (kind 'rows') cannot be replayed; a table name the server would refuse; no table at all
  const rowsOnly = replayTable('rows');
  assert.ok(replayConfigProblems('ikiz01', buildReplayConfig({ name: 'kat1-rows', table: rowsOnly, sha256: SHA_A }), rowsOnly, SHA_A).length >= 1);
  const t = replayTable('twin');
  for (const bad of ['Kat1', 'kat1_twin', '', 'x'.repeat(41), '../x']) {
    const named = { ...t, name: bad };
    assert.equal(replayConfigProblems('ikiz01', buildReplayConfig({ name: bad, table: named, sha256: SHA_A }), named, SHA_A).length, 1, bad);
  }
  assert.deepEqual(replayConfigProblems('ikiz01', buildReplayConfig({ name: 'kat1-twin', table: t, sha256: SHA_A }), null, SHA_A),
    ['Yeniden oynatma tablosu okunamadı.']);
  // twin states that name no element list, mixed states whose rows have no combination
  assert.equal(replayConfigProblems('ikiz01', buildReplayConfig({ name: t.name, table: t, sha256: SHA_A }),
    { ...t, states: { storey_keys: t.states.storey_keys } }, SHA_A).length, 1);
  const m = replayTable('mixed');
  assert.equal(replayConfigProblems('ikiz01', buildReplayConfig({ name: m.name, table: m, sha256: SHA_A }),
    { ...m, states: { ...m.states, row_combo: [0, 1, 5, 0] } }, SHA_A).length, 1);
});

test('listDigest: the count and the FNV-1a 32 of the canonical JSON', () => {
  const fnv = (s) => {
    let h = 0x811c9dc5;
    for (const b of new TextEncoder().encode(s)) { h ^= b; h = Math.imul(h, 0x01000193) >>> 0; }
    return h.toString(16).padStart(8, '0');
  };
  assert.equal(fnv(''), '811c9dc5');
  assert.equal(fnv('a'), 'e40c292c');
  assert.equal(listDigest([]), `0:${fnv('[]')}`);
  assert.equal(listDigest(undefined), listDigest([]));
  const els = replayTable('twin').states.elements;
  assert.match(listDigest(els), /^3:[0-9a-f]{8}$/);
  assert.equal(listDigest([{ b: 1, a: 'ç' }, { id: 2 }]), `2:${fnv('[{"a":"ç","b":1},{"id":2}]')}`);
  // the key order does not count; a value, the order of the entries and their number do
  assert.equal(listDigest(els.map((e) => Object.fromEntries(Object.entries(e).reverse()))), listDigest(els));
  assert.notEqual(listDigest(els.map((e, i) => (i ? e : { ...e, state: 'concrete' }))), listDigest(els));
  assert.notEqual(listDigest(els.slice().reverse()), listDigest(els));
  assert.notEqual(listDigest(els.slice(0, 2)), listDigest(els));
  assert.notEqual(listDigest(els.map((e, i) => (i === 1 ? { ...e, open_faces: ['+u'] } : e))), listDigest(els));
});

test('frameMeta of a replay frame: mode, meta.replay, the states only under requested, mixed and elementStates', () => {
  const { model, eff, extraEls, clutterItems } = tinyScene();
  const stats = new Map([[0, { pixels: 500, box: [10, 20, 30, 80] }], [10, { pixels: 900, box: [800, 400, 860, 600] }],
    [13, { pixels: 12, box: [1000, 450, 1003, 470] }]]);
  const info = describeInstances({ model, eff, extraEls, clutterItems });
  const metaOf = (kind, r) => {
    const table = replayTable(kind, 2);
    const config = buildReplayConfig({ name: table.name, table, sha256: kind === 'twin' ? SHA_A : SHA_B });
    const job = replayPlan(table).find((e) => e.row === r);
    const row = table.rows[r];
    const pose = Object.fromEntries(['x', 'y', 'z', 'h', 'yaw_deg', 'pitch_deg', 'roll_deg'].map((k) => [k, row[k]]));
    return frameMeta({ name: `${kind}01`, config, job, verify: false, sceneId: table.scene, model, eff, draw: drawForReplay(table, r, 2),
      pose, exposure: row.exposure, mode: 'replay', replay: replayInfo(table, config.replay.sha256, r), camera: cameraOf(table.camera),
      target: null, fallback: null, stats, info, shares: new Map(), parts: new Map(),
      code: { hashes: {}, changed: false }, time: '2026-11-30T23:00:00+03:00' });
  };
  const twin = metaOf('twin', 2), mixed = metaOf('mixed', 2);
  assert.deepEqual([twin.mode, twin.planned_mode, twin.fallback, twin.target], ['replay', 'replay', null, null]);
  assert.deepEqual([twin.combo, twin.frame, twin.draw, mixed.combo, mixed.frame, mixed.draw], [0, 2, 0, 0, 2, 2]);
  assert.deepEqual(twin.combination, ['replay']);
  assert.deepEqual(twin.replay, { table: 'kat1-twin', table_sha256: SHA_A, kind: 'twin', floor: 'Kat_1', row: 2,
    frame: 'Kat_1d_0009_t0002.50s.jpg', t_s: 2.5,
    flags: { rolled: false, has_views: true, outside_slab: false, over_hole: false, near_element: false }, combination: null });
  assert.deepEqual(mixed.replay, { ...twin.replay, table: 'kat1-mixed', table_sha256: SHA_B, kind: 'mixed', combination: ['formwork_cast'] });
  assert.deepEqual(Object.keys(twin.replay), ['table', 'table_sha256', 'kind', 'floor', 'row', 'frame', 't_s', 'flags', 'combination']);
  assert.deepEqual(twin.camera.intrinsics, K1_CAMERA);
  assert.deepEqual(twin.camera.pose, { x: 3, y: 4, z: 4.4, h: 1.4, yaw_deg: 15, pitch_deg: 1.5, roll_deg: -0.5 });
  assert.deepEqual([twin.camera.storey, twin.camera.storey_name, twin.camera.exposure], [1, 'Kat 1', 0.8 + 0.05 * 2]);
  // scene_draw: the twin and the mixed frame of a row differ only in the three state fields
  assert.deepEqual(Object.keys(twin.scene_draw), ['seeds', 'sun_elevation', 'sun_azimuth', 'clutter_density', 'requested', 'mixed',
    'elementStates', 'keepOut']);
  const STATE_KEYS = ['requested', 'mixed', 'elementStates'];
  const rest = (m) => Object.fromEntries(Object.entries(m.scene_draw).filter(([k]) => !STATE_KEYS.includes(k)));
  assert.deepEqual(rest(twin), rest(mixed));
  assert.deepEqual(rest(twin), { seeds: { geometry: 3968608947, plywood: 782946472, clutter: 2995715860 }, sun_elevation: 56,
    sun_azimuth: 22, clutter_density: 2.632438656409405, keepOut: listDigest(replayTable('twin').keep_out) });
  assert.deepEqual(twin.scene_draw.requested, ['concrete', 'stripping']);
  assert.deepEqual(mixed.scene_draw.requested, ['concrete', 'formwork_cast']);
  assert.equal(twin.scene_draw.elementStates, listDigest(replayTable('twin').states.elements));
  assert.equal(mixed.scene_draw.elementStates, listDigest([]));
  assert.notEqual(twin.scene_draw.elementStates, mixed.scene_draw.elementStates);
  // replayInfo: a row that is not in the table
  assert.throws(() => replayInfo(replayTable('twin'), SHA_A, 4), RangeError);
  assert.deepEqual(replayInfo(replayTable('mixed'), SHA_B, 1).combination, ['concrete', 'stripping', 'erection', 'empty', 'empty']);
  // clutter instances carry their plan box, so that the twin and the mixed frame can be compared box by box
  const by = new Map(twin.instances.map((r) => [r.id, r]));
  assert.deepEqual(by.get(10).obb, { cx: 4, cy: 3, ux: 1, uy: 0, a: 0.3, b: 0.15 });
  assert.deepEqual(Object.keys(by.get(10)).slice(-1), ['obb']);
  assert.equal(by.get(13).obb, null);                              // a prop of a prop field has no box of its own
  assert.equal('obb' in by.get(0), false);                         // building elements: as before
  assert.deepEqual(info.get(10).obb, { cx: 4, cy: 3, ux: 1, uy: 0, a: 0.3, b: 0.15 });
  assert.deepEqual(JSON.parse(JSON.stringify(twin)), twin);
  // a drawn-state frame is as it was: no replay field, no element states in scene_draw
  const config = buildConfig({ scene: '0123456789abcdef', chosen: [1, 1], list: 'realistic', combinations: [['concrete'], ['stripping']],
    framesPerCombination: 10, modeShares: DEFAULTS.modeShares, seed: 5 });
  const drawn = frameMeta({ name: 'deneme01', config, job: { combo: 1, frame: 7, draw: 1, mode: 'walk', cameraStorey: 1 }, verify: false,
    sceneId: '0123456789abcdef', model, eff, draw: drawFor(config, 2, 1, 1), pose: { x: 1, y: 4, z: 4.4, h: 1.4, yaw_deg: 0, pitch_deg: 0, roll_deg: 0 },
    exposure: 0.9, mode: 'walk', stats, info, shares: new Map(), parts: new Map(), code: { hashes: {}, changed: false }, time: 't' });
  assert.equal('replay' in drawn, false);
  assert.deepEqual(Object.keys(drawn.scene_draw), ['seeds', 'sun_elevation', 'sun_azimuth', 'clutter_density', 'requested', 'mixed']);
  assert.deepEqual(Object.keys(drawn), ['dataset', 'scene', 'seed', 'combo', 'frame', 'draw', 'verify', 'combination', 'mode', 'planned_mode',
    'fallback', 'target', 'camera', 'storeys', 'scene_draw', 'code', 'time', 'instances']);
});
