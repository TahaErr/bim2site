// The pure part of the data generation loop (DATAGEN_DESIGN.md §8, §10; DATAGEN_PLAN.md Task 8): the frame body the
// server takes, what to do with each reply, the run loop (pause, resume, retry), the frame record (meta.json), the
// dataset config and its checks. No DOM, no three.js, no network: datagen.js (browser) wires these to the page.
// Replay runs (TWIN_DESIGN.md §8): the plan, the scene draw, the config and meta.replay of a replay table, in the
// "replay" section below.
import { FRAME_W, FRAME_H, DEFAULT_CAMERA, DRAW_EVERY, cameraOf, drawSettings, framePlan, rngOf, obbCorners } from './datagen_math.js';
import { enumerateCombinations, isValidCombination, resolveStoreys, stateOfElement, openFacesOf, elementExists, SLAB_CAST, SHORING_STATES } from './stages.js';

// ------------------------------------------------------------------------------------------------ constants

export const BYTES_PER_FRAME = 4.5e6;      // the estimate's size of one frame on disk (JPEG + three PNGs + meta)
export const SECONDS_PER_FRAME = 2;        // the estimate's time per frame (renders, pose tries and the POST)
export const MAX_CHOSEN = 5;               // storeys in the chosen range: the start body must stay under the server's 64 KB
export const MAX_START_BYTES = 64 * 1024;  // server.py MAX_JSON
export const POSE_CLEARANCE = 0.5;         // m from every element footprint (§4)
export const RETRIES = 5;                  // retries in a row of a busy server or a lost connection
export const RETRY_MS = 2000;
export const VERIFY_COUNT = 40;            // 'Doğrula': frames re-rendered into verify/
const MAX_FRAMES = 10000, MAX_COMBOS = 1000;

export const DEFAULTS = Object.freeze({ list: 'realistic', framesPerCombination: 50,
  modeShares: Object.freeze({ target: 0.6, walk: 0.3, drone: 0.1 }), seed: 1 });

/** The ranges drawSettings draws from (§8), recorded in the config so a later reader knows what was sampled. */
export const RANGES = Object.freeze({
  sunElevationDeg: [15, 75], sunAzimuthDeg: [0, 360], exposureBase: 0.9, exposureEv: [-0.3, 0.3],
  clutterDensity: [0.6, 3.0], mixedShare: [0.1, 0.9], frontDirRad: [0, 2 * Math.PI], halfShare: [0.10, 0.20],
  drawEvery: DRAW_EVERY,
});

const PROP_PARTS = 5;                       // parts of one prop of a prop field (app.js PROP_PARTS, clutter.js propParts)
const OBB_KEYS = ['cx', 'cy', 'ux', 'uy', 'a', 'b'];   // a plan box (CONTRACT.md: an element's obb)

// ------------------------------------------------------------------------------------------------ transport

const isTyped = (a, Type, n) => a instanceof Type && a.length === n;

let bodyBuf = null;   // the one reusable body buffer (a Blob per frame filled Chrome's blob store: ERR_BLOB_OUT_OF_MEMORY)
/**
 * The frame body of POST /api/datagen/frame (server.py): uint32 little-endian head length, the UTF-8 JSON head, then
 * rgba (RGBA8), sem (uint8), inst (uint16 LE) and depth (float32 LE metres) with no padding, each width x height with
 * its rows bottom-up as WebGL reads them. A buffer of the wrong type or length throws a RangeError, so a bad frame is
 * never posted. Returns a Uint8Array view of exactly the body over ONE module-held ArrayBuffer that the next call
 * overwrites: send it (await the fetch) before encoding the next frame.
 */
export function encodeFrameBody(head, buffers, size = {}) {
  const W = size.width ?? FRAME_W, H = size.height ?? FRAME_H, n = W * H;
  const { rgba, sem, inst, depth } = buffers;
  if (!(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) || rgba.length !== 4 * n) throw new RangeError(`rgba must be ${4 * n} bytes`);
  if (!isTyped(sem, Uint8Array, n)) throw new RangeError(`sem must be a Uint8Array of ${n}`);
  if (!isTyped(inst, Uint16Array, n)) throw new RangeError(`inst must be a Uint16Array of ${n}`);
  if (!isTyped(depth, Float32Array, n)) throw new RangeError(`depth must be a Float32Array of ${n}`);
  const json = new TextEncoder().encode(JSON.stringify(head));
  const total = 4 + json.length + n * 11;
  if (!bodyBuf || bodyBuf.byteLength < total) bodyBuf = new ArrayBuffer(total + 4096);   // slack: a longer head must not regrow 23 MB   // grown only, never shrunk
  const out = new Uint8Array(bodyBuf, 0, total);
  new DataView(bodyBuf).setUint32(0, json.length, true);
  out.set(json, 4);
  const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);   // little-endian hosts: the typed arrays as they are
  let o = 4 + json.length;
  for (const part of [bytes(rgba), sem, bytes(inst), bytes(depth)]) { out.set(part, o); o += part.length; }
  return out;
}

/**
 * What to do after a frame POST: 'next' (200, or 409 = already saved), 'retry' (503 busy, no reply), 'stop' (anything
 * else: 507, 413, 400, 404, 500, ...; also a 200 that says it failed).
 */
export function nextAction(status, body) {
  if (status === 200) return body && body.ok === false ? 'stop' : 'next';
  if (status === 409) return 'next';
  if (status === 503 || !status) return 'retry';
  return 'stop';
}

/** The message shown when a run stops: the server's own Turkish text, else a Turkish fallback. */
export function replyMessage(status, body) {
  if (body && typeof body.error === 'string' && body.error) return body.error;
  if (!status) return 'Sunucuya ulaşılamıyor.';
  return `Sunucu hata verdi (${status}).`;
}

/**
 * One POST with its retries: attempt() resolves to {status, body} (a throw counts as no reply). A 'retry' reply is
 * tried again after sleep(RETRY_MS), at most RETRIES times in a row. Resolves to {action: 'next' | 'stop' | 'paused',
 * status, body, message}; 'paused' when paused() turns true during the tries (the frame is then not counted as done).
 * onRetry({attempt, retries, status}) is called before each wait.
 */
export async function sendWithRetry(attempt, { sleep, paused, onRetry } = {}) {
  const wait = sleep || ((ms) => new Promise((r) => setTimeout(r, ms)));
  for (let n = 1; ; n++) {
    let r;
    try { r = await attempt(); } catch (e) { r = { status: 0, body: null }; }
    const status = r && r.status, body = r ? r.body : null;
    const action = nextAction(status, body);
    if (action === 'next') return { action, status, body, message: '' };
    if (action === 'stop' || n > RETRIES) return { action: 'stop', status, body, message: replyMessage(status, body) };
    if (onRetry) onRetry({ attempt: n, retries: RETRIES, status });
    if (paused && paused()) return { action: 'paused', status, body, message: '' };
    await wait(RETRY_MS);
  }
}

/** 'c012/f0345': the frame's folder under frames/ (server.py's c%03d / f%04d). */
export const frameKey = (e) => `c${String(e.combo).padStart(3, '0')}/f${String(e.frame).padStart(4, '0')}`;

/** The plan entries the server does not list as done (status.done: {c000: [frame, ...]}), in plan order. */
export function planRemaining(plan, done) {
  const have = new Set();
  for (const [k, list] of Object.entries(done || {})) {
    const m = /^c(\d+)$/.exec(k);
    if (m && Array.isArray(list)) for (const f of list) have.add(`${Number(m[1])}/${f}`);
  }
  return plan.filter((e) => !have.has(`${e.combo}/${e.frame}`));
}

/** The estimate of a config: its frames, their bytes and their time. */
export function estimate(config, bytesPerFrame = BYTES_PER_FRAME, secondsPerFrame = SECONDS_PER_FRAME) {
  const frames = (Array.isArray(config && config.combinations) ? config.combinations.length : 0)
    * (Number.isFinite(config && config.framesPerCombination) ? config.framesPerCombination : 0);
  return { frames, bytes: frames * bytesPerFrame, seconds: frames * secondsPerFrame };
}

// ------------------------------------------------------------------------------------------------ the run loop

/**
 * The generator loop, with everything outside it passed in: prepare() -> the jobs still to do (start the dataset, ask
 * the status, planRemaining); render(job) -> what send takes, or null to leave the frame out (a throw stops the run,
 * naming the frame); send(result, job) -> {status, body}; sleep(ms); begin() and end(outcome) around a loop;
 * onEvent({type, ...}) for 'begin', 'frame', 'skip', 'retry', 'pausing', 'paused', 'stopped', 'done'.
 * done counts the frames sent in this loop and skipped those left out (a 'skip' event each: {job, skipped, total}).
 * run() / resume() resolve to 'done', 'paused' or 'stopped'; one loop runs at a time (they return its promise).
 * pause(reason) asks the loop to stop after the frame in hand; resume() before it stops cancels the request.
 * A resumed loop asks prepare() again, so frames saved meanwhile are skipped and none is drawn twice.
 */
export function createRunner({ begin, end, prepare, render, send, sleep, onEvent } = {}) {
  const emit = (e) => { if (onEvent) onEvent(e); };
  let promise = null;
  const r = { state: 'idle', pausing: null, pausedFor: null, message: '', done: 0, skipped: 0, total: 0, active: false, prepared: false };

  async function loop() {
    await null;                       // run() has stored the promise before anything can finish
    r.state = 'running'; r.message = ''; r.pausedFor = null; r.prepared = false;
    let outcome = 'done';
    try {
      try { if (begin) begin(); } catch (e) { r.message = String(e && e.message ? e.message : e); outcome = 'stopped'; }
      if (outcome === 'done') emit({ type: 'begin' });
      let jobs;
      if (outcome === 'done') try { jobs = await prepare(); r.prepared = true; } catch (e) { r.message = String(e && e.message ? e.message : e); outcome = 'stopped'; }
      if (outcome === 'done') {
        r.total = jobs.length; r.done = 0; r.skipped = 0;
        for (const job of jobs) {
          if (r.pausing) { outcome = 'paused'; break; }
          let result;
          try { result = await render(job); } catch (e) {
            r.message = `Kare ${frameKey(job)}: ${e && e.message ? e.message : e}`; outcome = 'stopped'; break;
          }
          if (result == null) { r.skipped++; emit({ type: 'skip', job, skipped: r.skipped, total: r.total }); continue; }
          const s = await sendWithRetry(() => send(result, job), { sleep, paused: () => Boolean(r.pausing),
            onRetry: (x) => emit({ type: 'retry', job, ...x }) });
          if (s.action === 'stop') { r.message = s.message; outcome = 'stopped'; break; }
          if (s.action === 'paused') { outcome = 'paused'; break; }
          r.done++;
          emit({ type: 'frame', job, done: r.done, total: r.total, status: s.status });
        }
        if (outcome === 'done' && r.pausing) outcome = 'paused';   // asked during the last frame: nothing left, but say so
        if (outcome === 'paused' && r.done + r.skipped === r.total) outcome = 'done';
      }
    } finally {
      r.active = false; promise = null;
      r.state = outcome;
      r.pausedFor = outcome === 'paused' ? r.pausing : null;
      r.pausing = null;
    }
    emit({ type: outcome });
    if (end) end(outcome);
    return outcome;
  }

  r.run = () => {
    if (promise) return promise;
    r.active = true;
    promise = loop();
    return promise;
  };
  r.pause = (reason = 'user') => {
    if (!r.active) return false;
    if (r.pausing && !(reason === 'user' && r.pausing !== 'user')) return true;   // a user's pause outranks 'hidden'
    if (r.pausing === reason) return true;
    r.pausing = reason;
    emit({ type: 'pausing', reason });
    return true;
  };
  r.resume = () => {
    if (promise) { r.pausing = null; return promise; }
    return r.run();
  };
  return r;
}

// ------------------------------------------------------------------------------------------------ states and draws

/**
 * The storey states of a combination over all n storeys of the scene: the storeys below the chosen range are
 * 'concrete', those above 'empty'. chosen [lo, hi] must lie in the scene and match the combination's length.
 */
export function storeyStates(n, chosen, combination) {
  const [lo, hi] = chosen;
  if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 0 || hi < lo || hi >= n) throw new RangeError(`chosen ${JSON.stringify(chosen)} does not fit ${n} storeys`);
  if (!Array.isArray(combination) || combination.length !== hi - lo + 1) throw new RangeError('the combination does not match the chosen storeys');
  return Array.from({ length: n }, (_, k) => (k < lo ? 'concrete' : k > hi ? 'empty' : combination[k - lo]));
}

const MIXED = ['stripping', 'erection'];

/**
 * One scene draw of a combination (every DRAW_EVERY frames): {requested (the states of all storeys), mixed (per
 * storey: its own {share, frontDir, halfShare, frontSeed} on a stripping or erection storey, else null), seeds
 * {geometry, plywood, clutter}, clutter {on, density}, sun {elevation, azimuth}}. Seeded by (dataset seed, combo,
 * draw); each mixed storey draws from its own stream, seeded by (that draw, storey index).
 */
export function drawFor(config, nStoreys, combo, draw) {
  const requested = storeyStates(nStoreys, config.chosen, config.combinations[combo]);
  const s = drawSettings(rngOf(config.seed, 'draw', combo, draw));
  const mixed = requested.map((st, k) => (MIXED.includes(st) ? drawSettings(rngOf(config.seed, 'draw', combo, draw, 'mixed', k)).mixed : null));
  return { requested, mixed, seeds: { geometry: s.geometrySeed, plywood: s.plywoodSeed, clutter: s.clutterSeed },
    clutter: { on: true, density: s.clutterDensity }, sun: { elevation: s.sunElevation, azimuth: s.sunAzimuth } };
}

/**
 * What a scene draw was applied to, taken right after the page applied it (page: app.js's ctx, or anything with
 * model, eff and drawState()): the model and the effective states by reference (the page replaces eff on every
 * rebuild and the model on every scene load) and the page's draw state (storey states, mixed settings, the three
 * seeds, the sun and the clutter settings) as JSON.
 */
export function drawIdentity(page) {
  return { model: page.model, eff: page.eff, state: JSON.stringify(page.drawState()) };
}

/**
 * Whether the page is no longer what a draw was applied to (id: drawIdentity's value, null when none was taken): a
 * control or a scene load rebuilt the scene meanwhile, so a frame's labels would not describe its image.
 */
export function identityChanged(id, page) {
  return !id || page.model !== id.model || page.eff !== id.eff || JSON.stringify(page.drawState()) !== id.state;
}

/** The exposure of one frame: 0.9 x 2^U(-0.3, 0.3), from its own stream (the other settings change per draw). */
export const frameExposure = (seed, combo, frame) => drawSettings(rngOf(seed, 'exposure', combo, frame)).exposure;

/**
 * The target list of a target frame (§8): one element state drawn uniformly among those present on the camera storey,
 * then that state's columns and walls (with a footprint) in seeded random order. stateOf(el) gives an element's state
 * or null. {state: null, elements: []} when the storey has none.
 */
export function targetList(elements, stateOf, storey, rng) {
  const byState = new Map();
  for (const el of elements) {
    if (el.storey !== storey || !(el.role === 'column' || el.role === 'wall') || !el.obb) continue;
    const st = stateOf(el);
    if (!st) continue;
    if (!byState.has(st)) byState.set(st, []);
    byState.get(st).push(el);
  }
  if (!byState.size) return { state: null, elements: [] };
  const states = [...byState.keys()].sort();
  const state = states[Math.min(states.length - 1, Math.floor(rng() * states.length))];
  const list = byState.get(state).slice();
  for (let i = list.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [list[i], list[j]] = [list[j], list[i]];
  }
  return { state, elements: list };
}

// ------------------------------------------------------------------------------------------------ verify

/**
 * A seeded sample of the done frames (status.done): all of them up to VERIFY_COUNT, else VERIFY_COUNT drawn without
 * replacement; {combo, frame} by combination then frame.
 */
export function verifySample(done, seed) {
  const all = [];
  for (const [k, list] of Object.entries(done || {})) {
    const m = /^c(\d+)$/.exec(k);
    if (m && Array.isArray(list)) for (const f of list) all.push({ combo: Number(m[1]), frame: f });
  }
  all.sort((a, b) => a.combo - b.combo || a.frame - b.frame);
  if (all.length <= VERIFY_COUNT) return all;
  const rng = rngOf(seed, 'verify');
  for (let i = 0; i < VERIFY_COUNT; i++) {                      // a partial Fisher-Yates
    const j = i + Math.floor(rng() * (all.length - i));
    [all[i], all[j]] = [all[j], all[i]];
  }
  return all.slice(0, VERIFY_COUNT).sort((a, b) => a.combo - b.combo || a.frame - b.frame);
}

/** The jobs of 'Doğrula': the sample's plan entries, marked verify, without those already in verify/ (['c000_f0003']). */
export function verifyJobs(plan, done, verified, seed) {
  const have = new Set(verified || []);
  const byKey = new Map(plan.map((e) => [`${e.combo}/${e.frame}`, e]));
  const jobs = [];
  for (const s of verifySample(done, seed)) {
    const e = byKey.get(`${s.combo}/${s.frame}`);
    if (e && !have.has(frameKey(e).replace('/', '_'))) jobs.push({ ...e, verify: true });
  }
  return jobs;
}

// ------------------------------------------------------------------------------------------------ config

const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,47}$/;
const DEVICE_RE = /^(con|prn|aux|nul|com[0-9]|lpt[0-9])$/;

/** '' when name is a dataset name server.py takes, else the Turkish reason. */
export function nameProblem(name) {
  if (typeof name !== 'string' || !NAME_RE.test(name)) {
    return 'Veri seti adı küçük harf, rakam, - ve _ içermeli, harf ya da rakamla başlamalı ve en çok 48 karakter olmalı.';
  }
  if (DEVICE_RE.test(name)) return 'Bu ad Windows\'ta ayrılmış bir aygıt adı; başka bir ad seç.';
  return '';
}

/** The config the server stores (CONTRACT.md: POST /api/datagen/start). */
export function buildConfig({ scene, chosen, list, combinations, framesPerCombination, modeShares, seed }) {
  const cfg = { version: 1, scene, chosen, list, combinations, framesPerCombination, modeShares, ranges: RANGES, seed };
  cfg.estimateBytes = estimate(cfg).bytes;
  return cfg;
}

/** The reasons a start would be refused (Turkish), checked before the request; [] when it would go through. */
export function configProblems(name, config, nStoreys) {
  const out = [];
  const bad = nameProblem(name);
  if (bad) out.push(bad);
  const c = config || {};
  if (typeof c.scene !== 'string' || !c.scene) out.push('Sahne seçili değil.');
  const ch = c.chosen;
  const chosenOk = Array.isArray(ch) && Number.isInteger(ch[0]) && Number.isInteger(ch[1]) && ch[0] >= 0 && ch[1] >= ch[0]
    && ch[1] < nStoreys && ch[1] - ch[0] + 1 <= MAX_CHOSEN;
  if (!chosenOk) out.push(`Seçilen kat aralığı sahneye sığmıyor ya da ${MAX_CHOSEN} kattan fazla.`);
  const listOk = c.list === 'rules' || c.list === 'realistic';
  if (!listOk) out.push('Kombinasyon listesi "kural" ya da "gerçekçi" olmalı.');
  const combos = c.combinations;
  if (!Array.isArray(combos) || !combos.length) out.push('Hiç kombinasyon seçilmedi.');
  else if (combos.length > MAX_COMBOS) out.push(`En çok ${MAX_COMBOS} kombinasyon seçilebilir.`);
  else if (chosenOk) {
    const n = ch[1] - ch[0] + 1;
    const wrongLength = combos.filter((s) => !Array.isArray(s) || s.length !== n || !s.every((x) => typeof x === 'string'));
    if (wrongLength.length) out.push('Bir kombinasyonun uzunluğu seçilen kat sayısına uymuyor.');
    else if (listOk && combos.some((s) => !isValidCombination(s, c.list))) out.push('Listeye uymayan bir kombinasyon var.');
  }
  const F = c.framesPerCombination;
  if (!Number.isInteger(F) || F < 1 || F > MAX_FRAMES) out.push(`Kombinasyon başına kare sayısı 1 ile ${MAX_FRAMES} arasında tam sayı olmalı.`);
  const ms = c.modeShares || {};
  const sh = [ms.target, ms.walk, ms.drone];
  if (!sh.every((x) => Number.isFinite(x) && x >= 0 && x <= 1) || Math.abs(sh[0] + sh[1] + sh[2] - 1) > 1e-6) {
    out.push('Mod payları 0 ile 1 arasında olmalı ve toplamı 1 etmeli.');
  }
  if (!Number.isInteger(c.seed) || c.seed < 0 || c.seed > 4294967295) out.push('Tohum 0 ile 4294967295 arasında tam sayı olmalı.');
  if (!out.length) {
    const bytes = new TextEncoder().encode(JSON.stringify({ name, config: c })).length;
    if (bytes > MAX_START_BYTES) out.push('Ayar çok büyük (64 KB sınırı); daha az kombinasyon seç.');
  }
  if (!out.length) {
    try { framePlan(c); } catch (e) { out.push(`Kare planı yapılamadı: ${e.message}`); }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ replay

// A replay run (TWIN_DESIGN.md §7.4, §8; TWIN_PLAN.md Task 4) renders the rows of a replay table (replay_table.py,
// format cmp728-replay/1): one frame per row at the row's own pose, stored as c000/f<row:04d>. The table gives one
// scene draw for the whole floor (seeds, clutter density, sun, the walk path's keep-out points), shared by the
// floor's twin and mixed tables; only the states differ: a twin table names the storey keys and every element's
// state, a mixed table a combination per row.
//
// The samedata copy (12 Dec 2026; docs/superpowers/plans/2026-12-12-same-data-three-sims.md, Task 6) adds the replay
// kind 'plan': a shared plan (format samedata-plan/1, scripts/samedata/plan.py, spec 5.1) is read where a table is.
// It has no kind, states, camera or seed of its own. Its draws carry each a base dataset frame's scene_draw, and each
// of its frames names its draw, its own camera storey (null for a drone pose, whose h is null too), its pose and its
// exposure. A plan is told by its format (isPlanTable); every replay function below takes one in place of a table. Its
// frames are stored as c000/f<index in frames:04d>, rendered with the default camera, sorted by draw.
//
// The site variant (13 Dec 2026; M5 Task 29, docs/superpowers/specs/2026-12-12-isaac-m5-design.md 5.12): every view of
// a plan is also rendered without site content, the browser's site items (clutter.js's layout: material stacks, prop
// stacks and workers); the building and its construction elements stay. That run of plan P goes to the dataset
// P_nosite (nositeDataset), its config says site: false (buildReplayConfig), its draws have the clutter off
// (drawForReplay) and meta.replay of its frames says site: false (replayInfo). The run with site content writes no site
// anywhere, so its config, draws and meta.replay are those made before the variant and its datasets still resume.

export const REPLAY_FORMAT = 'cmp728-replay/1';
export const PLAN_FORMAT = 'samedata-plan/1';
export const REPLAY_KINDS = Object.freeze(['twin', 'mixed', 'plan']);    // a config's replay.kind (server.py REPLAY_KINDS)
const TABLE_KINDS = ['twin', 'mixed'];                                   // a cmp728-replay/1 table's kind
export const PLAN_SEED = 0;            // a plan run's config seed: a plan has none of its own (its draws carry their seeds)
export const NOSITE_SUFFIX = '_nosite';   // the dataset of a plan's run without site content: <plan>_nosite
export const Z_TOL = 1e-3;             // m: a row's z against its camera storey's floor_top + h (datagen.js REPLAY_Z_TOL)
const TABLE_NAME_RE = /^[a-z0-9-]{1,40}$/;   // a replay table's name (the original server.py's REPLAY_NAME)
const PLAN_NAME_RE = /^[A-Za-z0-9_-]{1,40}$/; // a plan's name: plan.py's plain name, at most 40 (the copy's REPLAY_NAME)
const SHA_RE = /^[0-9a-f]{64}$/;
const SCENE_RE = /^[0-9a-f]{16}$/;
const MSG_NO_TABLE = 'Yeniden oynatma tablosu okunamadı.';
const MSG_TABLE_CHANGED = 'Yeniden oynatma tablosu değişmiş.';
const MSG_NO_ROWS = 'Yeniden oynatma tablosunda hiç kare yok.';
const MSG_NO_PLAN = 'Plan dosyası okunamadı.';
const MSG_NO_FRAMES = 'Planda hiç kare yok.';
const ROW_NUMBERS = ['x', 'y', 'z', 'yaw_deg', 'pitch_deg', 'roll_deg', 'exposure'];

const isObject = (v) => Boolean(v) && typeof v === 'object' && !Array.isArray(v);
const isIndex = (v, n) => Number.isInteger(v) && v >= 0 && v < n;
const stringList = (v, n) => Array.isArray(v) && (n === undefined || v.length === n) && v.every((x) => typeof x === 'string' && x);

/** Whether a replay table read from the server is a shared plan (format samedata-plan/1) rather than a replay table. */
export const isPlanTable = (t) => isObject(t) && t.format === PLAN_FORMAT;

/** The dataset of the run of plan `plan` (its name) without site content: <plan>_nosite. */
export const nositeDataset = (plan) => `${plan}${NOSITE_SUFFIX}`;

/** Whether the frames of a dataset config hold the site content: false only when the config says site: false. */
export const configSite = (config) => !(isObject(config) && config.site === false);

/**
 * Whether a replay run of table (as read) into the dataset `name` holds the site content: false only when the table is
 * a plan and name is its no-site dataset (nositeDataset of the plan's name), true otherwise.
 */
export const runSite = (name, table) => !(isPlanTable(table) && typeof table.name === 'string'
  && name === nositeDataset(table.name));

const MSG_NOSITE_PLAN = 'Şantiye nesneleri olmadan bir koşu yalnız bir plan için yapılabilir.';

// site as drawForReplay, replayInfo and buildReplayConfig take it: true (with site content) or false (without), and
// false for a plan only; anything else throws
function checkSite(site, table) {
  if (typeof site !== 'boolean') throw new TypeError(`site true ya da false olmalı (${String(site)}).`);
  if (!site && !isPlanTable(table)) throw new Error(MSG_NOSITE_PLAN);
}

/** '' when a plan has the parts a run reads apart from its frames (frame list, scene, draws), else the Turkish reason. */
function planShapeProblem(plan) {
  if (!isPlanTable(plan) || !Array.isArray(plan.frames) || !Array.isArray(plan.draws)) return MSG_NO_PLAN;
  if (typeof plan.scene_id !== 'string' || !SCENE_RE.test(plan.scene_id)) return 'Planın sahnesi geçersiz.';
  if (!plan.draws.length) return 'Planda hiç çizim yok.';
  for (let i = 0; i < plan.draws.length; i++) {
    const d = plan.draws[i], sd = isObject(d) ? d.scene_draw : null;
    const ok = isObject(sd) && isObject(sd.seeds) && ['geometry', 'plywood', 'clutter'].every((k) => isIndex(sd.seeds[k], 2 ** 32))
      && Number.isFinite(sd.sun_elevation) && Number.isFinite(sd.sun_azimuth) && Number.isFinite(sd.clutter_density) && sd.clutter_density >= 0
      && stringList(sd.requested) && sd.requested.length > 0 && Array.isArray(sd.mixed) && sd.mixed.length === sd.requested.length
      && sd.mixed.every((m) => m === null || isObject(m))
      && typeof d.key === 'string' && d.key.length > 0                 // plan.py: {key, scene_draw, storeys}
      && Array.isArray(d.storeys) && d.storeys.length === sd.requested.length && d.storeys.every(isObject);
    if (!ok) return `Planın bir çizimi bozuk (çizim ${i}).`;
  }
  return '';
}

/**
 * '' when frame i of a plan (with a sound shape) can be rendered, else the Turkish reason: a key; a draw index into
 * draws; camera_storey an integer >= 0, or null for a drone pose; a pose whose x, y, z and three angles are finite and
 * whose h is finite with a camera storey and null without one; a finite exposure above 0.
 */
function planFrameProblem(plan, i) {
  const f = plan.frames[i];
  const key = isObject(f) && typeof f.key === 'string' ? f.key : '';
  const at = `Planın bir karesi bozuk (kare ${i}${key ? `, ${key}` : ''})`;
  if (!key) return `${at}: anahtarı yok.`;
  if (!isIndex(f.draw, plan.draws.length)) return `${at}: çizimi listede yok.`;
  const cs = f.camera_storey;
  if (!(cs === null || (Number.isInteger(cs) && cs >= 0))) return `${at}: kamera katı bir tam sayı ya da boş (drone) olmalı.`;
  const p = f.pose;
  if (!isObject(p) || !['x', 'y', 'z', 'yaw_deg', 'pitch_deg', 'roll_deg'].every((k) => Number.isFinite(p[k]))) return `${at}: konumu eksik.`;
  if (cs === null && p.h !== null) return `${at}: kamera katı yok (drone), öyleyse h null olmalı.`;
  if (cs !== null && !Number.isFinite(p.h)) return `${at}: kamera katı var ama h yok.`;
  if (!(Number.isFinite(f.exposure) && f.exposure > 0)) return `${at}: pozlaması eksik.`;
  return '';
}

/** The first thing wrong with a plan's frames ('' when none): planFrameProblem, then a key given twice. */
function planRowsProblem(plan) {
  const seen = new Set();
  for (let i = 0; i < plan.frames.length; i++) {
    const bad = planFrameProblem(plan, i);
    if (bad) return bad;
    if (seen.has(plan.frames[i].key)) return `Planda aynı anahtar iki kez var (${plan.frames[i].key}).`;
    seen.add(plan.frames[i].key);
  }
  return '';
}

/**
 * One frame of a plan, checked: {row, key, draw, source, kind, cameraStorey, drone, pose, exposure}. row: the frame's
 * index or a plan entry (replayPlan's job). pose is a copy {x, y, z, h, yaw_deg, pitch_deg, roll_deg} (h null on a
 * drone row, which has cameraStorey null and drone true); exposure is the row's own. A frame the plan does not have is
 * a RangeError; a plan or frame that cannot be rendered an Error with the Turkish reason.
 */
export function planRow(plan, row) {
  const bad = planShapeProblem(plan);
  if (bad) throw new Error(bad);
  const r = isObject(row) ? row.row : row;
  if (!isIndex(r, plan.frames.length)) throw new RangeError(`kare ${String(r)} planda yok`);
  const problem = planFrameProblem(plan, r);
  if (problem) throw new Error(problem);
  const f = plan.frames[r];
  const pose = {};
  for (const k of POSE_KEYS) pose[k] = f.pose[k];
  return { row: r, key: f.key, draw: f.draw, source: f.source ?? null, kind: f.kind ?? null, cameraStorey: f.camera_storey,
    drone: f.camera_storey === null, pose, exposure: f.exposure };
}

/**
 * '' when the page's effective states (eff: state, slabAbove, floor and mixed per storey) are a plan draw's storey
 * records (plan.py: the base dataset frame's {index, state, slab_above, floor, mixed} of every storey, in storey order),
 * else the Turkish reason: the page would show other content than the frame the plan names, so the run must stop. A
 * mixed setting is compared by value (canonical JSON); storeys of the page above the records are not compared.
 */
export function planStoreysProblem(eff, storeys) {
  if (!Array.isArray(storeys) || !storeys.length) return 'Planın çiziminde kat kayıtları yok.';
  for (let k = 0; k < storeys.length; k++) {
    const s = storeys[k];
    if (!isObject(s) || s.index !== k) return `Planın çiziminin kat kayıtları sıralı değil (kayıt ${k}).`;
    const page = { state: eff.state[k] ?? null, slab_above: eff.slabAbove[k] ?? null, floor: eff.floor[k] ?? null, mixed: eff.mixed[k] ?? null };
    const want = { state: s.state ?? null, slab_above: s.slab_above ?? null, floor: s.floor ?? null, mixed: s.mixed ?? null };
    if (canonicalJson(page) !== canonicalJson(want)) {
      return `sahnenin ${k}. katı planın kaydından farklı (sahnede ${canonicalJson(page)}, planda ${canonicalJson(want)}).`;
    }
  }
  return '';
}

/**
 * '' when a pose stands where its camera storey says (storey: the scene's storey record), else the Turkish reason: the
 * image is rendered from z and the crop windows are computed from h above the storey's floor_top, so z must be
 * floor_top + h within tol (1 mm).
 */
export function heightProblem(pose, storey, tol = Z_TOL) {
  if (!Number.isFinite(pose.h)) return 'karenin h değeri yok (kamera katı olan bir karede h gerekir).';
  const floor = Number(storey ? storey.floor_top : NaN);
  if (!(Math.abs(pose.z - (floor + pose.h)) <= tol)) {
    return `karenin z değeri (${pose.z}) kamera katının döşemesi + h (${floor + pose.h}) ile uyuşmuyor.`;
  }
  return '';
}

/** JSON with every object's keys sorted: the same text whatever order the keys were written in. */
const canonicalJson = (v) => JSON.stringify(v, (_, x) => (isObject(x) ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, x[k]])) : x));

/**
 * A short digest of a list, '<count>:<FNV-1a 32 of its canonical JSON, 8 hex digits>' (UTF-8 bytes; anything that
 * is not an array counts as []). The page's drawState and a frame's scene_draw carry the element override and the
 * keep-out points as this digest, so that the identity check and the twin/mixed pair check see them without a copy
 * of the list in every frame. It is compared only with digests made here (JavaScript's number text).
 */
export function listDigest(list) {
  const a = Array.isArray(list) ? list : [];
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(canonicalJson(a))) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return `${a.length}:${h.toString(16).padStart(8, '0')}`;
}

/**
 * '' when the table has the parts a replay reads apart from its rows (kind, states, draw), else the Turkish reason. A
 * plan (isPlanTable): planShapeProblem.
 */
function tableShapeProblem(table) {
  if (isPlanTable(table)) return planShapeProblem(table);
  if (!isObject(table) || !Array.isArray(table.rows)) return MSG_NO_TABLE;
  const st = table.states;
  if (!TABLE_KINDS.includes(table.kind) || !isObject(st)) return `Yeniden oynatma tablosunda durum yok (tür: ${String(table.kind)}).`;
  if (table.kind === 'twin') {
    if (!stringList(st.storey_keys) || !st.storey_keys.length || !Array.isArray(st.elements) || !st.elements.every(isObject)) {
      return 'Yeniden oynatma tablosunun ikiz durumları eksik.';
    }
  } else {
    const rg = st.range;
    const n = Array.isArray(rg) && Number.isInteger(rg[0]) && Number.isInteger(rg[1]) && rg[0] >= 0 && rg[1] >= rg[0] ? rg[1] - rg[0] + 1 : 0;
    const ok = n > 0 && Array.isArray(st.combinations) && st.combinations.length > 0 && st.combinations.every((c) => stringList(c, n))
      && Array.isArray(st.mixed_settings) && st.mixed_settings.length === st.combinations.length
      && st.mixed_settings.every((m) => Array.isArray(m) && m.length === n && m.every((x) => x === null || isObject(x)))
      && Array.isArray(st.row_combo);
    if (!ok) return 'Yeniden oynatma tablosunun kombinasyon listesi bozuk.';
  }
  const d = table.draw;
  const drawOk = isObject(d) && isObject(d.seeds) && ['geometry', 'plywood', 'clutter'].every((k) => isIndex(d.seeds[k], 2 ** 32))
    && isObject(d.sun) && Number.isFinite(d.sun.elevation) && Number.isFinite(d.sun.azimuth)
    && Number.isFinite(d.clutter_density) && d.clutter_density >= 0
    && Array.isArray(table.keep_out) && Number.isInteger(table.camera_storey) && table.camera_storey >= 0;
  return drawOk ? '' : 'Yeniden oynatma tablosunun çizim ayarları eksik.';
}

/**
 * The first thing wrong with a table's rows ('' when none): the row numbers, the pose and exposure, the combination. A
 * plan's frames: planRowsProblem.
 */
function tableRowsProblem(table) {
  if (isPlanTable(table)) return planRowsProblem(table);
  const mixed = table.kind === 'mixed';
  if (mixed && table.states.row_combo.length !== table.rows.length) return 'Yeniden oynatma tablosunda her satırın bir kombinasyonu yok.';
  for (let i = 0; i < table.rows.length; i++) {
    const r = table.rows[i];
    if (!isObject(r) || r.row !== i) return `Yeniden oynatma tablosunun satır numaraları sıralı değil (satır ${i}).`;
    if (!ROW_NUMBERS.every((k) => Number.isFinite(r[k])) || !(r.exposure > 0)) return `Yeniden oynatma tablosunun bir satırı bozuk (satır ${i}).`;
    if (mixed && !isIndex(table.states.row_combo[i], table.states.combinations.length)) {
      return `Yeniden oynatma tablosunda bir satırın kombinasyonu liste dışında (satır ${i}).`;
    }
  }
  return '';
}

/**
 * The plan of a replay run: one job per table row, [{combo: 0, frame: row, draw, mode: 'replay', cameraStorey, row}]
 * (frame is the row index, so the frame is stored as c000/f<row:04d>).
 * - twin: draw 0, in row order (one scene for the whole walk);
 * - mixed: draw is the row's combination index (states.row_combo[row]), sorted by (draw, row), so that the scene is
 *   rebuilt once per combination.
 * - plan: one job per frame, [{combo: 0, frame: index, draw: the frame's draw, mode: 'plan', cameraStorey: its
 *   camera_storey (null for a drone row), row: index}], sorted by (draw, row), so that each draw is applied once.
 * A table without states (kind 'rows') or with broken rows throws an Error with the Turkish reason.
 */
export function replayPlan(table) {
  const bad = tableShapeProblem(table) || tableRowsProblem(table);
  if (bad) throw new Error(bad);
  if (isPlanTable(table)) {
    return table.frames.map((f, i) => ({ combo: 0, frame: i, draw: f.draw, mode: 'plan', cameraStorey: f.camera_storey, row: i }))
      .sort((a, b) => a.draw - b.draw || a.row - b.row);
  }
  const cameraStorey = table.camera_storey;
  const plan = table.rows.map((r) => ({ combo: 0, frame: r.row, draw: table.kind === 'mixed' ? table.states.row_combo[r.row] : 0,
    mode: 'replay', cameraStorey, row: r.row }));
  return plan.sort((a, b) => a.draw - b.draw || a.row - b.row);
}

/**
 * The scene draw of one row of a replay (drawFor's shape, for ctx.applyDraw): {requested, mixed, seeds {geometry,
 * plywood, clutter}, clutter {on: true, density, fixed: true}, sun {elevation, azimuth}, elementStates, keepOut,
 * cameraStorey}. row: the row index or a plan entry. Everything but requested, mixed and elementStates comes from
 * the table's one draw, so a floor's twin and mixed tables give the same values on every row.
 * - twin: requested = states.storey_keys, elementStates = states.elements (for stages.overrideMap), mixed all null
 *   (the override names every column and wall of the camera storey, so a mixed storey's own settings do not count);
 * - mixed: requested = 'concrete' below states.range, then the row's combination; mixed = null below the range, then
 *   that combination's mixed_settings; elementStates = [].
 * - plan: the scene_draw of the frame's draw (a base dataset frame's, as meta.json holds it), as the page's draw of
 *   a drawn-state run: requested and mixed as they are, clutter {on: true, density: clutter_density, fixed: false},
 *   sun {elevation: sun_elevation, azimuth: sun_azimuth}, elementStates [] and keepOut [] (a base dataset frame had
 *   none), cameraStorey the frame's camera_storey (null for a drone row; unused while clutter is not fixed).
 * nStoreys (the scene's storey count, default: as many as the table names) adds 'empty' storeys above; fewer than
 * the table names is a RangeError, and so is a row the table does not have. The result is a copy.
 * site (default true): false for a plan's run without site content (design 5.12), whose draw has clutter.on false and
 * is otherwise the same; a TypeError when not a boolean, an Error for a replay table, which has no such run.
 */
export function drawForReplay(table, row, nStoreys, site = true) {
  checkSite(site, table);
  const bad = tableShapeProblem(table);
  if (bad) throw new Error(bad);
  if (isPlanTable(table)) return drawForPlan(table, row, nStoreys, site);
  const r = isObject(row) ? row.row : row;
  if (!isIndex(r, table.rows.length)) throw new RangeError(`satır ${String(r)} tabloda yok`);
  const st = table.states;
  let requested, mixed, elementStates;
  if (table.kind === 'twin') {
    requested = st.storey_keys.slice();
    mixed = requested.map(() => null);
    elementStates = st.elements.map((e) => ({ ...e, ...(Array.isArray(e.open_faces) ? { open_faces: e.open_faces.slice() } : {}) }));
  } else {
    const ci = st.row_combo[r];
    if (!isIndex(ci, st.combinations.length)) throw new RangeError(`satır ${r}: kombinasyon liste dışında`);
    const below = Array.from({ length: st.range[0] });
    requested = [...below.map(() => 'concrete'), ...st.combinations[ci]];
    mixed = [...below.map(() => null), ...st.mixed_settings[ci].map((m) => (m ? { ...m } : null))];
    elementStates = [];
  }
  const n = nStoreys === undefined ? requested.length : nStoreys;
  if (!Number.isInteger(n) || n < requested.length) throw new RangeError(`tablo ${requested.length} kat adlandırıyor, sahnede ${String(n)} var`);
  while (requested.length < n) { requested.push('empty'); mixed.push(null); }
  const d = table.draw;
  return { requested, mixed, seeds: { geometry: d.seeds.geometry, plywood: d.seeds.plywood, clutter: d.seeds.clutter },
    clutter: { on: true, density: d.clutter_density, fixed: true }, sun: { elevation: d.sun.elevation, azimuth: d.sun.azimuth },
    elementStates, keepOut: table.keep_out.map((p) => ({ ...p })), cameraStorey: table.camera_storey };
}

// drawForReplay of a plan (a checked shape): the frame's draw, see above; site false switches its clutter off
function drawForPlan(plan, row, nStoreys, site) {
  const r = isObject(row) ? row.row : row;
  if (!isIndex(r, plan.frames.length)) throw new RangeError(`kare ${String(r)} planda yok`);
  const f = plan.frames[r];
  if (!isObject(f) || !isIndex(f.draw, plan.draws.length)) throw new RangeError(`kare ${r}: çizimi listede yok`);
  const sd = plan.draws[f.draw].scene_draw;
  const requested = sd.requested.slice(), mixed = sd.mixed.map((m) => (m ? { ...m } : null));
  const n = nStoreys === undefined ? requested.length : nStoreys;
  if (!Number.isInteger(n) || n < requested.length) throw new RangeError(`plan ${requested.length} kat adlandırıyor, sahnede ${String(n)} var`);
  while (requested.length < n) { requested.push('empty'); mixed.push(null); }
  return { requested, mixed, seeds: { geometry: sd.seeds.geometry, plywood: sd.seeds.plywood, clutter: sd.seeds.clutter },
    clutter: { on: site, density: sd.clutter_density, fixed: false },
    sun: { elevation: sd.sun_elevation, azimuth: sd.sun_azimuth },
    elementStates: [], keepOut: [], cameraStorey: f.camera_storey ?? null };
}

/**
 * meta.replay of one row (CONTRACT.md, TWIN_DESIGN.md §8.3): {table, table_sha256, kind, floor, row, frame, t_s,
 * flags, combination}; combination is the row's list of storey state keys in a mixed table, null in a twin. Of a plan
 * frame: {table (the plan's name), table_sha256, kind: 'plan', row, plan_key, source, frame_kind (the frame's kind:
 * target, walk, drone or a tour's vehicle), draw (the draw's key), dataset (the plan's base dataset)}, and last
 * site: false for a frame of the plan's run without site content (site false, design 5.12); site is checked as
 * drawForReplay checks it.
 */
export function replayInfo(table, sha256, row, site = true) {
  checkSite(site, table);
  const bad = tableShapeProblem(table);
  if (bad) throw new Error(bad);
  if (isPlanTable(table)) {
    const r = isObject(row) ? row.row : row;
    if (!isIndex(r, table.frames.length)) throw new RangeError(`kare ${String(r)} planda yok`);
    const f = table.frames[r];
    if (!isObject(f) || !isIndex(f.draw, table.draws.length)) throw new RangeError(`kare ${r}: çizimi listede yok`);
    return { table: table.name, table_sha256: sha256, kind: 'plan', row: r, plan_key: f.key, source: f.source ?? null,
      frame_kind: f.kind ?? null, draw: table.draws[f.draw].key ?? null, dataset: table.dataset ?? null,
      ...(site ? {} : { site: false }) };
  }
  const r = isObject(row) ? row.row : row;
  if (!isIndex(r, table.rows.length)) throw new RangeError(`satır ${String(r)} tabloda yok`);
  const rec = table.rows[r];
  let combination = null;
  if (table.kind === 'mixed') {
    const ci = table.states.row_combo[r];
    if (!isIndex(ci, table.states.combinations.length)) throw new RangeError(`satır ${r}: kombinasyon liste dışında`);
    combination = table.states.combinations[ci].slice();
  }
  return { table: table.name, table_sha256: sha256, kind: table.kind, floor: table.floor, row: r, frame: rec.frame, t_s: rec.t_s,
    flags: { ...(rec.flags || {}) }, combination };
}

/**
 * The config of a replay dataset (POST /api/datagen/start): name is the table's name (the file <name>.json of the
 * replay folder) and sha256 the hex digest of that file's bytes. One "combination" (the folder c000) with one frame
 * per row; the scene and the seed are the table's. A plan: kind 'plan', one frame per plan frame, the combination
 * ['plan'], the scene its scene_id and the seed PLAN_SEED. site (default true, checked as drawForReplay checks it):
 * false for the plan's run without site content, whose config also says site: false (after replay); with site content
 * the config has no site, as every config made before the variant (design 5.12), so those datasets still resume.
 */
export function buildReplayConfig({ name, table, sha256, site = true }) {
  const t = isObject(table) ? table : {};
  checkSite(site, t);
  if (isPlanTable(t)) {
    const cfg = { version: 1, replay: { table: name, sha256, kind: 'plan' }, ...(site ? {} : { site: false }),
      scene: t.scene_id, seed: PLAN_SEED, framesPerCombination: Array.isArray(t.frames) ? t.frames.length : 0,
      combinations: [['plan']] };
    cfg.estimateBytes = estimate(cfg).bytes;
    return cfg;
  }
  const cfg = { version: 1, replay: { table: name, sha256, kind: t.kind }, scene: t.scene, seed: t.seed,
    framesPerCombination: Array.isArray(t.rows) ? t.rows.length : 0, combinations: [['replay']] };
  cfg.estimateBytes = estimate(cfg).bytes;
  return cfg;
}

/**
 * The reasons a replay start would be refused or would go wrong (Turkish), checked before the request; [] when it
 * would go through. name: the dataset name; config: buildReplayConfig's; table: the fetched table; sha256: the hex
 * digest of the fetched table's bytes. A plan: planConfigProblems.
 */
export function replayConfigProblems(name, config, table, sha256) {
  if (isPlanTable(table)) return planConfigProblems(name, config, table, sha256);
  const out = [];
  const bad = nameProblem(name);
  if (bad) out.push(bad);
  const shape = tableShapeProblem(table);
  if (shape) { out.push(shape); return out; }
  if (table.format !== REPLAY_FORMAT) out.push(`Yeniden oynatma tablosunun biçimi tanınmıyor (${String(table.format)}).`);
  const c = isObject(config) ? config : {};
  const rp = c.replay;
  if (!isObject(rp)) out.push('Ayar bir yeniden oynatma tablosu göstermiyor.');
  else {
    if (typeof rp.table !== 'string' || !TABLE_NAME_RE.test(rp.table)) out.push('Tablo adı küçük harf, rakam ve - içermeli, en çok 40 karakter olmalı.');
    else if (rp.table !== table.name) out.push('Ayardaki tablo adı tablonun kendi adı değil.');
    if (typeof rp.sha256 !== 'string' || !SHA_RE.test(rp.sha256) || rp.sha256 !== sha256) out.push(MSG_TABLE_CHANGED);
    if (rp.kind !== table.kind) out.push('Ayardaki tür (ikiz ya da karışık) tablonunkine uymuyor.');
  }
  const n = table.rows.length;
  if (!n) out.push(MSG_NO_ROWS);
  else if (n > MAX_FRAMES) out.push(`Yeniden oynatma tablosunda en çok ${MAX_FRAMES} kare olabilir.`);
  else {
    const rows = tableRowsProblem(table);
    if (rows) out.push(rows);
    if (c.framesPerCombination !== n) out.push('Ayardaki kare sayısı tablonun satır sayısına uymuyor.');
  }
  if (!Array.isArray(c.combinations) || c.combinations.length !== 1 || !stringList(c.combinations[0]) || !c.combinations[0].length) {
    out.push('Yeniden oynatma ayarında tek bir kombinasyon (c000) olmalı.');
  }
  if (typeof table.scene !== 'string' || !table.scene || c.scene !== table.scene) out.push('Ayardaki sahne tablonun sahnesi değil.');
  if (!isIndex(c.seed, 2 ** 32) || c.seed !== table.seed) out.push('Tohum 0 ile 4294967295 arasında tam sayı ve tablonunkiyle aynı olmalı.');
  try {
    if (!isObject(table.camera)) throw new RangeError('camera');
    cameraOf(table.camera);
  } catch (e) { out.push('Yeniden oynatma tablosunun kamerası geçersiz.'); }
  if (!out.length && new TextEncoder().encode(JSON.stringify({ name, config: c })).length > MAX_START_BYTES) out.push('Ayar çok büyük (64 KB sınırı).');
  return out;
}

// replayConfigProblems of a plan: the same checks as a table's, with the plan's own parts (scene_id, frames, kind
// 'plan', any seed) and no camera (a plan is rendered with the default camera); then planSiteProblem's
function planConfigProblems(name, config, plan, sha256) {
  const out = [];
  const bad = nameProblem(name);
  if (bad) out.push(bad);
  const shape = planShapeProblem(plan);
  if (shape) { out.push(shape); return out; }
  const c = isObject(config) ? config : {};
  const rp = c.replay;
  if (!isObject(rp)) out.push('Ayar bir yeniden oynatma tablosu göstermiyor.');
  else {
    if (typeof rp.table !== 'string' || !PLAN_NAME_RE.test(rp.table)) out.push('Plan adı harf, rakam, _ ve - içermeli, en çok 40 karakter olmalı.');
    else if (rp.table !== plan.name) out.push('Ayardaki tablo adı planın kendi adı değil.');
    if (typeof rp.sha256 !== 'string' || !SHA_RE.test(rp.sha256) || rp.sha256 !== sha256) out.push(MSG_TABLE_CHANGED);
    if (rp.kind !== 'plan') out.push('Ayardaki tür planınki (plan) değil.');
  }
  const site = planSiteProblem(name, c, plan);
  if (site) out.push(site);
  const n = plan.frames.length;
  if (!n) out.push(MSG_NO_FRAMES);
  else if (n > MAX_FRAMES) out.push(`Planda en çok ${MAX_FRAMES} kare olabilir.`);
  else {
    const rows = planRowsProblem(plan);
    if (rows) out.push(rows);
    if (c.framesPerCombination !== n) out.push('Ayardaki kare sayısı planın kare sayısına uymuyor.');
  }
  if (!Array.isArray(c.combinations) || c.combinations.length !== 1 || !stringList(c.combinations[0]) || !c.combinations[0].length) {
    out.push('Yeniden oynatma ayarında tek bir kombinasyon (c000) olmalı.');
  }
  if (c.scene !== plan.scene_id) out.push('Ayardaki sahne planın sahnesi değil.');
  if (!isIndex(c.seed, 2 ** 32)) out.push('Tohum 0 ile 4294967295 arasında tam sayı olmalı.');
  if (!out.length && new TextEncoder().encode(JSON.stringify({ name, config: c })).length > MAX_START_BYTES) out.push('Ayar çok büyük (64 KB sınırı).');
  return out;
}

// '' or the Turkish reason (design 5.12): a plan config without site holds the site content, as every config stored
// before the variant, and goes to no dataset named <...>_nosite; site false goes to the plan's no-site dataset only
// (nositeDataset); site takes no other value
function planSiteProblem(name, c, plan) {
  if (!('site' in c)) {
    return typeof name === 'string' && name.endsWith(NOSITE_SUFFIX)
      ? `${NOSITE_SUFFIX} ile biten bir veri seti yalnız şantiye nesneleri olmadan bir koşunundur `
        + '(ayarda site false yok).'
      : '';
  }
  if (c.site !== false) return 'Ayardaki site değeri yalnız false (şantiye nesneleri olmadan) olabilir.';
  const want = nositeDataset(plan.name);
  return name === want ? '' : `Şantiye nesneleri olmadan bir koşunun veri seti ${want} olmalı.`;
}

/**
 * The plan run that a page address asks for (the samedata copy, plan Task 7). search: location.search, as in
 * '?plan=night-a&dataset=night-a-browser&autostart=1' (the '?' may be left out). null when the address names no plan
 * (no 'plan' parameter). Else {plan, dataset, autostart, site}: plan a plan's name (PLAN_NAME_RE, server.py
 * REPLAY_NAME), dataset a dataset name (nameProblem; the plan's own name when left out, the spec's form
 * ?plan=<name>&autostart=1), autostart true for '1', false when left out, and site (13 Dec 2026, design 5.12) false for
 * '0', the plan's run without site content, whose dataset is nositeDataset(plan) (left out, the dataset is that; given,
 * it must be that), true for '1' or when left out (a dataset named <...>_nosite is then refused). Or {error} with the
 * Turkish reason, also for another site value and for plan, dataset, autostart or site given twice.
 */
export function planRequest(search) {
  const q = new URLSearchParams(typeof search === 'string' ? search : '');
  if (!q.has('plan')) return null;
  for (const k of ['plan', 'dataset', 'autostart', 'site']) {
    if (q.getAll(k).length > 1) return { error: `Adreste ${k} iki kez verilmiş.` };
  }
  const plan = q.get('plan');
  if (!PLAN_NAME_RE.test(plan)) return { error: 'Adresteki plan adı geçersiz: harf, rakam, _ ve - içermeli, en çok 40 karakter olmalı.' };
  const s = q.get('site');
  if (s !== null && s !== '0' && s !== '1') {
    return { error: 'Adresteki site değeri yalnız 0 (şantiye nesneleri olmadan) ya da 1 olabilir.' };
  }
  const site = s !== '0';
  const own = site ? plan : nositeDataset(plan);
  const dataset = q.has('dataset') ? q.get('dataset') : own;
  const bad = nameProblem(dataset);
  if (bad) return { error: `Adresteki veri seti adı geçersiz: ${bad}` };
  if (!site && dataset !== own) {
    return { error: `Şantiye nesneleri olmadan bir koşunun veri seti ${own} olmalı (adreste ${dataset}).` };
  }
  if (site && dataset.endsWith(NOSITE_SUFFIX)) {
    return { error: `Adresteki veri seti ${dataset} şantiye nesneleri olmadan bir koşunun adı (${NOSITE_SUFFIX}); `
      + 'onu site=0 ile iste.' };
  }
  const auto = q.get('autostart');
  if (auto !== null && auto !== '1') return { error: 'Adresteki autostart değeri yalnız 1 olabilir.' };
  return { plan, dataset, autostart: auto === '1', site };
}

// ------------------------------------------------------------------------------------------------ the scene's boxes

const bbox = (pts, fallback) => {
  if (!pts.length) return fallback;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return { min: [x0, y0], max: [x1, y1] };
};
const sceneBox = (model) => ({ min: [model.bounds.min[0], model.bounds.min[1]], max: [model.bounds.max[0], model.bounds.max[1]] });

/** The plan box of the chosen storeys' columns and walls (the scene's box when there are none): the drone's bounds. */
export function chosenBox(model, chosen) {
  const pts = [];
  for (const e of model.elements) {
    if ((e.role === 'column' || e.role === 'wall') && e.obb && e.storey >= chosen[0] && e.storey <= chosen[1]) pts.push(...obbCorners(e.obb));
  }
  return bbox(pts, sceneBox(model));
}

/** The plan box of a storey's floor slabs (the scene's box when it has none): where a walk pose may stand. */
export function floorBox(model, storey) {
  const pts = [];
  for (const e of model.elements) if (e.role === 'slab' && e.storey === storey && Array.isArray(e.footprint)) pts.push(...e.footprint);
  return bbox(pts, sceneBox(model));
}

/**
 * The z a drone must clear: the top of the cast slab above the top storey, else the highest floor that exists. On a
 * stages.SHORING_STATES storey ('formwork_deck') that floor carries the ceiling formwork, which has no collision
 * shape: there the top of the slab that will be cast on it, as in the cast case (review, 1 Dec 2026).
 */
export function topFloorZ(model, eff) {
  const n = model.storeys.length;
  const slabTop = (s) => {
    const tops = model.elements.filter((e) => e.role === 'slab' && e.storey === s).map((e) => Number(e.z1)).filter(Number.isFinite);
    return tops.length ? Math.max(...tops) : null;
  };
  if (eff.slabAbove[n - 1]) {
    const top = slabTop(n);
    if (top !== null) return top;
  }
  let k = n - 1;
  while (k > 0 && !eff.floor[k]) k--;
  if (Array.isArray(eff.state) && SHORING_STATES.includes(eff.state[k])) {
    const top = slabTop(k + 1);
    if (top !== null) return Math.max(top, Number(model.storeys[k].floor_top));
  }
  return Number(model.storeys[k].floor_top);
}

// ------------------------------------------------------------------------------------------------ instances and meta

/**
 * Per instance id the labels that do not depend on the frame (§8): {id, group, kind ('element' | 'prop' | 'clutter'),
 * role, clutter_kind, subkind, storey, state, storey_state, open_faces, plan}. state: columns and walls their own
 * element state; slabs, beams, stairs and other building elements 'concrete' when they exist (they are drawn as
 * concrete whatever the stage of their storey), else null; the page's props 'prop'; clutter null (with clutter_kind).
 * One exception (1 Dec 2026): a slab or beam of storey s above a stages.SHORING_STATES storey (eff.state[s - 1] is
 * 'formwork_deck') does not exist yet but is drawn as its formwork (stages.ceilingFormwork, under its own id), so its
 * state is 'formwork'.
 * storey_state: the state key of the instance's storey (null above the scene's storeys, as for the ceiling of the top
 * storey). A prop field's props carry the field's id as group. Clutter records also carry obb, the item's plan box
 * {cx, cy, ux, uy, a, b} (null for a prop of a prop field, which has no box of its own): a clutter item has no state,
 * so its box is what tells whether two frames show the same item (datagen_post.py pair_check).
 */
export function describeInstances({ model, eff, extraEls = [], clutterItems = [] }) {
  const out = new Map();
  const planOf = (o) => (o && Number.isFinite(o.cx) && Number.isFinite(o.cy) ? [o.cx, o.cy] : null);
  const boxOf = (o) => (o && OBB_KEYS.every((k) => Number.isFinite(o[k])) ? Object.fromEntries(OBB_KEYS.map((k) => [k, o[k]])) : null);
  const storeyState = (k) => eff.state[k] ?? null;
  // a slab or beam whose storey below is all in formwork: drawn as its formwork (the ceiling of that storey)
  const asFormwork = (el) => (el.role === 'slab' || el.role === 'beam') && SHORING_STATES.includes(eff.state[el.storey - 1]);
  for (const el of model.elements) {
    const vertical = el.role === 'column' || el.role === 'wall';
    out.set(el.id, { id: el.id, group: el.id, kind: 'element', role: el.role, clutter_kind: null, subkind: null, storey: el.storey,
      state: vertical ? stateOfElement(el, eff) : asFormwork(el) ? 'formwork' : (elementExists(el, eff) ? 'concrete' : null),
      storey_state: storeyState(el.storey),
      open_faces: vertical ? openFacesOf(el, eff) : null, plan: planOf(el.obb) });
  }
  for (const el of extraEls) {
    const clutter = Boolean(el.clutter);
    out.set(el.id, { id: el.id, group: el.id, kind: clutter ? 'clutter' : 'prop', role: clutter ? null : 'prop',
      clutter_kind: clutter ? el.kind : null, subkind: clutter ? (el.subkind ?? null) : null, storey: el.storey,
      state: clutter ? null : 'prop', storey_state: storeyState(el.storey), open_faces: null, plan: planOf(el.obb),
      ...(clutter ? { obb: boxOf(el.obb) } : {}) });
  }
  for (const it of clutterItems) {
    (it.propIds || []).forEach((id, j) => {
      const parts = (it.parts || []).slice(j * PROP_PARTS, (j + 1) * PROP_PARTS);
      const plan = parts.length ? [parts.reduce((s, p) => s + p.cx, 0) / parts.length, parts.reduce((s, p) => s + p.cy, 0) / parts.length] : null;
      out.set(id, { id, group: it.id, kind: 'clutter', role: null, clutter_kind: it.kind, subkind: it.subkind ?? null,
        storey: it.storey, state: null, storey_state: storeyState(it.storey), open_faces: null, plan, obb: null });
    });
  }
  return out;
}

/** The ids in the frame that can be crop targets: the columns and walls of the camera storey (stats' key order). */
export function cropCandidates(stats, info, cameraStorey) {
  const out = [];
  for (const id of stats.keys()) {
    const d = info.get(id);
    if (d && (d.role === 'column' || d.role === 'wall') && d.storey === cameraStorey) out.push(id);
  }
  return out;
}

/**
 * The crop candidates of a frame with their windows, visible shares and parts shares, by datagen.js renderFrame's rule
 * (the samedata copy: plan rows with a camera storey take their windows this way): every cropCandidates id (stats' key
 * order) whose element (byId) has a plan box and a window, windowFor(el) giving null when its silhouette is behind the
 * camera; then a parts share for each with a visible share of at least 0.5 and for targetId. The page passes its
 * renders: windowFor(el) -> window | null, shareOf(el, win) -> visible share, partsOf(id, win) -> parts share or null
 * (both may be async). Resolves to {shares: Map id -> {window, visible_share}, parts: Map id -> parts share}.
 */
export async function cropShares({ stats, info, byId, cameraStorey, targetId = null, windowFor, shareOf, partsOf }) {
  const shares = new Map(), parts = new Map();
  for (const id of cropCandidates(stats, info, cameraStorey)) {
    const el = byId.get(id);
    if (!el || !el.obb) continue;
    const win = windowFor(el);
    if (!win) continue;
    shares.set(id, { window: win, visible_share: await shareOf(el, win) });
  }
  for (const [id, s] of shares) {
    if (s.visible_share >= 0.5 || id === targetId) parts.set(id, await partsOf(id, s.window));
  }
  return { shares, parts };
}

/**
 * Pixels and 2D box of every instance in an id buffer (inst = id + 1, 0 none): Map of id -> {pixels, box: [x0, y0, x1,
 * y1)} (x1 and y1 exclusive, image rows top-down), ids ascending. bottomUp (default true): the buffer's first row is
 * the bottom of the image, as WebGL reads it.
 */
export function instanceStats(inst, width, height, bottomUp = true) {
  if (inst.length !== width * height) throw new RangeError('inst does not match the frame size');
  const n = 65536;
  const count = new Int32Array(n), x0 = new Int32Array(n).fill(width), y0 = new Int32Array(n).fill(height), x1 = new Int32Array(n), y1 = new Int32Array(n);
  for (let r = 0; r < height; r++) {
    const y = bottomUp ? height - 1 - r : r, row = r * width;
    for (let x = 0; x < width; x++) {
      const q = inst[row + x];
      if (!q) continue;
      count[q]++;
      if (x < x0[q]) x0[q] = x;
      if (x + 1 > x1[q]) x1[q] = x + 1;
      if (y < y0[q]) y0[q] = y;
      if (y + 1 > y1[q]) y1[q] = y + 1;
    }
  }
  const out = new Map();
  for (let q = 1; q < n; q++) if (count[q]) out.set(q - 1, { pixels: count[q], box: [x0[q], y0[q], x1[q], y1[q]] });
  return out;
}

const POSE_KEYS = ['x', 'y', 'z', 'h', 'yaw_deg', 'pitch_deg', 'roll_deg'];

/**
 * The frame record (meta.json, §8). Inputs: name, config, job {combo, frame, draw, mode (planned), cameraStorey}, verify,
 * sceneId, model, eff, draw (drawFor), pose, exposure, mode and fallback ('target' when a target frame fell back to a
 * walk pose, else null), target ({id, state, visible_share} or null), stats (instanceStats), info (describeInstances),
 * shares (Map id -> {window, visible_share}), parts (Map id -> parts share), code ({hashes, changed}), time.
 * A replay frame (TWIN_DESIGN.md §8.3) passes mode 'replay', replay (replayInfo's object, written as meta.replay),
 * camera (the table's) and drawForReplay's draw: scene_draw then also carries elementStates and keepOut as
 * listDigest values. The states are in scene_draw only as requested, mixed and elementStates, so the twin and the
 * mixed frame of a row differ in scene_draw in exactly those three. Clutter instances also carry obb.
 * A plan frame (the samedata copy) passes mode 'plan', replay (replayInfo of the plan) and planKey, the frame's key in
 * the plan, written as plan_key after meta.replay (only when given); no camera (the default one).
 */
export function frameMeta(a) {
  const { name, config, job, model, eff, draw, pose } = a;
  const cam = job.cameraStorey;
  const storey = cam == null ? null : model.storeys[cam] ?? null;
  const here = [pose.x, pose.y];
  const instances = [];
  for (const [id, st] of a.stats) {
    const d = a.info.get(id);
    if (!d) throw new Error(`instance id ${id} is not in the scene`);
    const sh = a.shares.get(id);
    instances.push({ id: d.id, group: d.group, kind: d.kind, role: d.role, clutter_kind: d.clutter_kind, subkind: d.subkind,
      storey: d.storey, state: d.state, storey_state: d.storey_state ?? null, open_faces: d.open_faces, box: st.box, pixels: st.pixels,
      visible_share: sh ? sh.visible_share : null, parts_share: a.parts.has(id) ? a.parts.get(id) : null,
      window: sh ? sh.window : null, distance: d.plan ? Math.hypot(d.plan[0] - here[0], d.plan[1] - here[1]) : null, plan: d.plan,
      ...(d.kind === 'clutter' ? { obb: d.obb ?? null } : {}) });
  }
  const poseOut = {};
  for (const k of POSE_KEYS) poseOut[k] = pose[k] ?? null;
  return {
    dataset: name, scene: a.sceneId, seed: config.seed, combo: job.combo, frame: job.frame, draw: job.draw, verify: Boolean(a.verify),
    combination: config.combinations[job.combo], mode: a.mode, planned_mode: job.mode, fallback: a.fallback ?? null, target: a.target ?? null,
    ...(a.replay ? { replay: a.replay } : {}),
    ...(a.planKey != null ? { plan_key: a.planKey } : {}),
    camera: { pose: poseOut, intrinsics: { ...(a.camera ?? DEFAULT_CAMERA) },
      storey: cam ?? null, storey_name: storey ? storey.name : null, exposure: a.exposure },
    storeys: model.storeys.map((s, k) => ({ index: k, name: s.name, state: eff.state[k], slab_above: eff.slabAbove[k],
      floor: eff.floor[k], mixed: eff.mixed[k] ?? null })),
    scene_draw: { seeds: draw.seeds, sun_elevation: draw.sun.elevation, sun_azimuth: draw.sun.azimuth,
      clutter_density: draw.clutter.density, requested: draw.requested, mixed: draw.mixed,
      ...(draw.elementStates !== undefined ? { elementStates: listDigest(draw.elementStates) } : {}),
      ...(draw.keepOut !== undefined ? { keepOut: listDigest(draw.keepOut) } : {}) },
    code: a.code, time: a.time, instances,
  };
}
