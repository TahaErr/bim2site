// Tests of datagen.js's plan wiring in the page (the samedata copy; review of track 'browser', 12 Dec 2026, finding 1).
// datagen.js is imported as it is, in node: module.registerHooks swaps its one browser-only import, datagen_render.js
// (three.js and WebGL), for a recording renderer, and the page around it is faked: the dialog's elements (#dlg-gen in
// index.html), app.js's ctx and the server (fetch and ctx.api). Checked: a drone row takes no height check and no crop
// windows, a row with a camera storey takes both; every render gets its row's exposure; the renderer is made with the
// default camera; the storey guard stops a run before the first frame of a draw whose storey records the page does not
// show; openPlanTable refuses a broken plan before its scene loads and a camera storey the scene lacks before the start;
// autostartPlan waits for clutter.js, starts, resumes and verifies; before an autostarted Başlat it ticks the box
// 'Panel gizliyken de sür', so a hidden page does not pause the run, and without autostart=1 the box stays as it was;
// app.js start() hands an address with a 'plan' parameter to autostartPlan (its source text run with fakes, as app.js
// cannot load in node). The last test runs these checks on in-memory mutants of datagen.js and app.js, one per piece
// of wiring the review listed, one for the status line fix that this test brought (a failed autostart's reason) and
// three for the final review's hidden-page fix, and each mutant must fail an assertion. Since 13 Dec 2026 (M5 Task 29,
// design 5.12) also the plan's run without site content, ?plan=<name>&site=0: it goes to the dataset <name>_nosite,
// its stored config says site false, its draws are applied with the clutter off, meta.replay of its frames says site
// false, a page that still holds a site item stops it, Doğrula and Başlat by hand keep the variant, and configs
// stored before the variant still resume; app.js buildClutter() (its source text run with fakes) clears an earlier
// layout's failure when the clutter is off. Run from the project root: node --test
// "scripts/samedata/sim3d/web/*.test.mjs". Synthetic plan and scene only; nothing is written.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as nodeModule from 'node:module';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { DEFAULT_CAMERA, FRAME_W, FRAME_H } from './datagen_math.js';
import { resolveStoreys } from './stages.js';
import { buildReplayConfig, frameKey } from './datagen_run.js';

const DATAGEN = new URL('./datagen.js', import.meta.url).href;
const APP = new URL('./app.js', import.meta.url);
const N = FRAME_W * FRAME_H;
const SCENE = '0123456789abcdef';
const SEARCH = '?plan=tiny&dataset=gece01&autostart=1';
const ORDER = [2, 0, 1];                 // the plan's rows in run order, (draw, row)
const pad = (r) => String(r).padStart(4, '0');

// ------------------------------------------------------------------------------------------------ mutants

// The regressions the last test plants, in memory only: each replaces one text, which must be in its file exactly once.
const MUTANTS = Object.freeze({
  // renderPlanFrame: a drone row given the 1 mm height check
  'drone-height': { file: 'datagen.js',
    from: '    const bad = RUN.heightProblem(pose, storey);\n    if (bad) throw new Error(bad);\n  }\n',
    to: '  }\n  {\n    const bad = RUN.heightProblem(pose, storey);\n    if (bad) throw new Error(bad);\n  }\n' },
  // renderPlanFrame: a drone row given crop windows (those of storey 0)
  'drone-windows': { file: 'datagen.js',
    from: 'k === null ? { shares: new Map(), parts: new Map() } : await RUN.cropShares({ stats, info: run.info,\n    byId: run.byId, cameraStorey: k,',
    to: 'await RUN.cropShares({ stats, info: run.info,\n    byId: run.byId, cameraStorey: k ?? 0,' },
  // renderPlanFrame: the frame's seeded exposure in place of the row's
  'seeded-exposure': { file: 'datagen.js',
    from: '  const img = await rend.render(pose, { exposure });\n  const stats = instanceStats(img.inst, W, H);\n  const { shares, parts } = k === null',
    to: '  const img = await rend.render(pose, { exposure: frameExposure(cfg.seed, job.combo, job.frame) });\n'
      + '  const stats = instanceStats(img.inst, W, H);\n  const { shares, parts } = k === null' },
  // applyDraw: the storey guard dropped
  'no-storey-guard': { file: 'datagen.js',
    from: '    const bad = RUN.planStoreysProblem(run.metaEff, run.table.draws[job.draw].storeys);\n    if (bad) throw new Error(bad);\n',
    to: '' },
  // makeRun: a plan run's renderer made with another camera than the default one
  'plan-camera': { file: 'datagen.js', from: '    r.camera = null;', to: '    r.camera = cameraOf({ fx: 1000, fy: 1000 });' },
  // openPlanTable: a camera storey the scene lacks no longer refused
  'no-plan-storey-check': { file: 'datagen.js',
    from: '  if (out >= 0) throw new Error(`Planın bir karesinin kamera katı sahnede yok (kare ${out}, ${plan.frames[out].key}).`);\n',
    to: '' },
  // autostartPlan: Başlat never pressed
  'no-autostart': { file: 'datagen.js', from: '  await startReplay(req.dataset, req.plan);\n', to: '' },
  // autostartPlan: a failed start's reason left out of the status line (the review fix of 12 Dec 2026 undone)
  'autostart-hides-reason': { file: 'datagen.js', from: '  return fail(note);\n}\n',
    to: '  console.warn(`autostartPlan: ${note}`);\n  return false;\n}\n' },
  // autostartPlan: 'Panel gizliyken de sür' left off, so a hidden page pauses the autostarted run (the final review's
  // fix of 12 Dec 2026 undone)
  'autostart-pauses-when-hidden': { file: 'datagen.js', from: "  $('gen-hidden-ok').checked = true;\n", to: '' },
  // autostartPlan: the box ticked by an address without autostart=1 as well
  'hidden-ok-without-autostart': { file: 'datagen.js', from: '  if (!req.autostart) return false;\n',
    to: "  $('gen-hidden-ok').checked = true;\n  if (!req.autostart) return false;\n" },
  // startReplay: the box ticked by every plan start, Başlat pressed by hand included
  'hidden-ok-on-every-start': { file: 'datagen.js', from: "    run = makeRun(name, config, 'gen', replay);\n",
    to: "    $('gen-hidden-ok').checked = true;\n    run = makeRun(name, config, 'gen', replay);\n" },
  // app.js start(): the hook dropped
  'no-app-hook': { file: 'app.js',
    from: "  if (new URLSearchParams(location.search).has('plan')) {\n"
      + "    try { await (await import('./datagen.js')).autostartPlan(ctx, location.search); } catch (e) { setStatus('Veri üretimi açılamadı: ' + ((e && e.message) || e), 0); }\n"
      + '    return;\n  }\n',
    to: '' },
  // app.js start(): after the hook the page goes on to the stored scene and the import dialog
  'app-hook-goes-on': { file: 'app.js', from: '    return;\n  }\n  let last = null;\n', to: '  }\n  let last = null;\n' },
});

function mutate(src, name, file) {
  const m = MUTANTS[name];
  if (!m || m.file !== file) throw new Error(`no mutant ${name} of ${file}`);
  const at = src.indexOf(m.from);
  if (at < 0 || src.indexOf(m.from, at + 1) >= 0) throw new Error(`mutant ${name}: its text is not in ${file} exactly once`);
  return src.slice(0, at) + m.to + src.slice(at + m.from.length);
}

// ------------------------------------------------------------------------------------------------ loading datagen.js

// datagen.js imports datagen_render.js, which needs three.js and WebGL: from datagen.js that import resolves to this
// stub, which hands createRenderer to the scenario's recording renderer. Each scenario imports a fresh instance of
// datagen.js (its own module state) by a query string; '&mutant=<name>' loads it with that mutant applied.
const STUB_KEY = Symbol.for('samedata.datagen_page.createRenderer');
const STUB_URL = `data:text/javascript,${encodeURIComponent(
  "export function createRenderer(...args) { return globalThis[Symbol.for('samedata.datagen_page.createRenderer')](...args); }")}`;
assert.equal(typeof nodeModule.registerHooks, 'function', 'node 22.15 or later is needed (module.registerHooks)');
nodeModule.registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === './datagen_render.js' && String(context.parentURL).split('?')[0] === DATAGEN) return { url: STUB_URL, shortCircuit: true };
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    const out = nextLoad(url, context);
    const mutant = url.startsWith(`${DATAGEN}?`) ? new URL(url).searchParams.get('mutant') : null;
    if (!mutant) return out;
    const text = typeof out.source === 'string' ? out.source : new TextDecoder().decode(out.source);
    return { format: 'module', source: mutate(text, mutant, 'datagen.js'), shortCircuit: true };
  },
});

// ------------------------------------------------------------------------------------------------ the scene and plan

// two storeys: column 0 on storey 1, column 1 on storey 0, each 6 m ahead of the plan's ground cameras (which look
// along +x), and the slab of storey 1
function sceneModel() {
  const obb = (cx, cy) => ({ cx, cy, ux: 1, uy: 0, a: 0.3, b: 0.3 });
  return {
    storeys: [{ index: 0, name: 'Zemin', elevation: 0, floor_top: 0, soffit: 2.7 },
      { index: 1, name: 'Kat 1', elevation: 3, floor_top: 3, soffit: 5.7 }],
    elements: [
      { id: 0, role: 'column', storey: 1, z0: 3, z1: 5.7, obb: obb(8, 0) },
      { id: 1, role: 'column', storey: 0, z0: 0, z1: 2.7, obb: obb(8, 1) },
      { id: 2, role: 'slab', storey: 1, z0: 2.8, z1: 3, obb: null, footprint: [[0, -5], [12, -5], [12, 5], [0, 5]], holes: [] },
    ],
    bounds: { min: [-1, -6, -0.2], max: [13, 6, 6] },
  };
}

// a draw's storey records as plan.py keeps them: the effective states the page resolves for its scene_draw
function recordsOf(sd) {
  const eff = resolveStoreys(sceneModel().storeys, sd.requested, { mixed: sd.mixed });
  return eff.state.map((state, k) => ({ index: k, state, slab_above: eff.slabAbove[k], floor: eff.floor[k], mixed: eff.mixed[k] ?? null }));
}

// a shared plan in plan.py's shape: draw 0 holds a walk row on storey 0, draw 1 a target row on storey 1 and a drone row;
// every row has its own exposure
function tinyPlan() {
  const sd0 = { seeds: { geometry: 11, plywood: 22, clutter: 33 }, sun_elevation: 40, sun_azimuth: 120, clutter_density: 1.2,
    requested: ['concrete', 'concrete'], mixed: [null, null] };
  const sd1 = { seeds: { geometry: 44, plywood: 55, clutter: 66 }, sun_elevation: 62.5, sun_azimuth: 300.25, clutter_density: 2.1,
    requested: ['concrete', 'formwork_cast'], mixed: [null, null] };
  return { format: 'samedata-plan/1', name: 'tiny', scene_id: SCENE, dataset: 'gercekci-v2', config_sha256: 'ab'.repeat(32),
    draws: [{ key: 'c029_d03', scene_draw: sd0, storeys: recordsOf(sd0) }, { key: 'c000_d00', scene_draw: sd1, storeys: recordsOf(sd1) }],
    frames: [
      { key: 'c000_f0000', draw: 1, source: 'dataset', kind: 'target', camera_storey: 1,
        pose: { x: 2, y: 0, z: 4.45, h: 1.45, yaw_deg: 0, pitch_deg: 2, roll_deg: 0 }, exposure: 0.83 },
      { key: 'c000_f0021', draw: 1, source: 'dataset', kind: 'drone', camera_storey: null,
        pose: { x: 0, y: 0.5, z: 12.5, h: null, yaw_deg: 0, pitch_deg: 30, roll_deg: 0 }, exposure: 1.07 },
      { key: 'c029_f0015', draw: 0, source: 'dataset', kind: 'walk', camera_storey: 0,
        pose: { x: 2, y: 1, z: 1.4, h: 1.4, yaw_deg: 0, pitch_deg: 1, roll_deg: 0 }, exposure: 0.95 },
    ] };
}
const bytesOf = (plan) => new TextEncoder().encode(`${JSON.stringify(plan, null, 1)}\n`);
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

// ------------------------------------------------------------------------------------------------ the fake renderer

// the frame of every fake render (rows bottom-up, as WebGL reads them): column 0, column 1 and the slab in sight; a
// prism is drawn everywhere, behind the scene's depth, so another column in a window hides that part of it
const IMAGE = (() => {
  const img = { rgba: new Uint8Array(4 * N), sem: new Uint8Array(N), inst: new Uint16Array(N), depth: new Float32Array(N).fill(5) };
  const block = (id, u0, u1, v0, v1) => {
    for (let v = v0; v < v1; v++) img.inst.fill(id + 1, (FRAME_H - 1 - v) * FRAME_W + u0, (FRAME_H - 1 - v) * FRAME_W + u1);
  };
  block(0, 900, 1000, 300, 700);
  block(1, 100, 200, 300, 700);
  block(2, 0, FRAME_W, 900, 1000);
  return img;
})();
const PRISM = new Float32Array(N).fill(6);

// datagen_render.js's interface; every call is logged with the camera position of its pose
function fakeRenderer(log) {
  const at = (pose) => ({ x: pose.x, y: pose.y, z: pose.z });
  return {
    render: async (pose, opts) => { log.push({ call: 'render', at: at(pose), exposure: opts ? opts.exposure : undefined }); return IMAGE; },
    renderLabels: async (pose) => { log.push({ call: 'labels', at: at(pose) }); return { inst: IMAGE.inst, depth: IMAGE.depth }; },
    renderPrism: async (el, storey, pose) => { log.push({ call: 'prism', at: at(pose), id: el.id, storey: storey ? storey.index : null }); return PRISM; },
    renderSolo: async (id, pose, rect) => { log.push({ call: 'solo', at: at(pose), id, rect }); return 4000; },
    dispose: async () => { log.push({ call: 'dispose' }); },
  };
}

// ------------------------------------------------------------------------------------------------ the fake page

class FakeElement {
  constructor(tag, id = '', props = {}) {
    Object.assign(this, { tagName: tag.toUpperCase(), id, value: '', textContent: '', disabled: false, checked: false, hidden: false,
      src: '', open: false, dataset: {}, children: [], listeners: {} }, props);
  }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  dispatch(type) {
    const ev = { type, target: this, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    for (const fn of this.listeners[type] || []) fn(ev);
    return ev;
  }
  click() { if (!this.disabled) this.dispatch('click'); }
  replaceChildren(...kids) { this.children = kids.flatMap((k) => (k.tagName === '#FRAGMENT' ? k.children : [k])); }
  append(...kids) { this.children.push(...kids); }
  querySelectorAll(sel) {
    const out = [], want = sel.toUpperCase();
    const walk = (el) => { for (const c of el.children) { if (c.tagName === want) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  showModal() { this.open = true; }
  close() { if (this.open) { this.open = false; this.dispatch('close'); } }
}

// the dialog's elements as index.html has them (#dlg-gen), with their starting values
const DIALOG = [['dlg-gen', 'dialog'], ['gen-form', 'form'], ['gen-title', 'h2'], ['gen-lo', 'select'], ['gen-hi', 'select'],
  ['gen-list', 'select', { value: 'realistic' }], ['gen-frames', 'input', { value: '50' }], ['gen-share-t', 'input', { value: '60' }],
  ['gen-share-w', 'input', { value: '30' }], ['gen-share-d', 'input', { value: '10' }], ['gen-seed', 'input', { value: '1' }],
  ['gen-name', 'input'], ['gen-replay', 'input'], ['gen-hidden-ok', 'input'], ['gen-count', 'strong'], ['gen-all', 'button'],
  ['gen-none', 'button'], ['gen-combos', 'div'], ['gen-estimate', 'p'], ['gen-prog', 'progress', { value: 0 }], ['gen-status', 'div'],
  ['gen-last', 'img', { hidden: true }], ['gen-close', 'button'], ['gen-verify', 'button', { disabled: true }],
  ['gen-pause', 'button', { disabled: true }], ['gen-resume', 'button', { disabled: true }], ['gen-start', 'button']];

function fakeDocument() {
  const byId = new Map(DIALOG.map(([id, tag, props]) => [id, new FakeElement(tag, id, props)]));
  const canvas = () => ({ width: 0, height: 0, toBlob: (cb) => cb(null),
    getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) }), putImageData() {} }) });
  return {
    hidden: false, listeners: {},
    getElementById: (id) => byId.get(id) ?? null,
    createElement: (tag) => (tag === 'canvas' ? canvas() : new FakeElement(tag)),
    createDocumentFragment: () => new FakeElement('#fragment'),
    querySelectorAll: () => [],
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  };
}

const later = () => new Promise((r) => setImmediate(r));     // a reply comes in a later turn, as over the network
const INITIAL_DRAW = { requested: ['concrete', 'concrete'], mixed: [null, null], seeds: { geometry: 1, plywood: 2, clutter: 3 },
  clutter: { on: true, density: 1, fixed: false }, sun: { elevation: 45, azimuth: 180 }, elementStates: [], keepOut: [], cameraStorey: null };

// a material stack of storey 0 as app.js lists a clutter item in extraEls (not in the fake renderer's frame)
const STUCK_ITEM = Object.freeze({ id: 3, role: 'other', clutter: true, kind: 'material_stack', subkind: 'bags',
  storey: 0, z0: 0, z1: 1.2, geom: [0, 0], obb: { cx: 5, cy: 2, ux: 1, uy: 0, a: 0.6, b: 0.4 }, footprint: null,
  holes: null });

// app.js's ctx as datagen.js uses it. loaded: the plan's scene is on show already (else no scene, as at an autostart).
// It logs the scenes it loads, the draws it applies and the status lines; begins and ends count the loops.
// stuckClutter: the page keeps STUCK_ITEM whatever a draw says (a page that does not switch its clutter off).
function fakePage({ loaded = false, clutterReady = true, clutterFailed = '', stuckClutter = false } = {}) {
  const page = {
    model: null, eff: null, sceneId: null, quality: 'high', generating: false, clutterReady, clutterFailed,
    extraEls: stuckClutter ? [structuredClone(STUCK_ITEM)] : [], clutterItems: [],
    world: { groundFree: () => true, sphereFree: () => true }, api: null,
    loads: [], applied: [], statuses: [], begins: 0, ends: 0, drawn: null,
    drawState() { return structuredClone(this.drawn); },
    applyDraw(d) {
      if (!this.model) return;
      this.drawn = { requested: d.requested.slice(), mixed: (Array.isArray(d.mixed) ? d.mixed : []).map((m) => (m ? { ...m } : null)),
        seeds: { ...d.seeds }, clutter: { on: d.clutter.on, density: d.clutter.density, fixed: Boolean(d.clutter.fixed) },
        sun: { ...d.sun }, elementStates: structuredClone(d.elementStates ?? []), keepOut: structuredClone(d.keepOut ?? []),
        cameraStorey: d.cameraStorey ?? null };
      // the page replaces eff on every rebuild (drawIdentity compares it by reference)
      this.eff = { ...resolveStoreys(this.model.storeys, this.drawn.requested, { mixed: this.drawn.mixed }), element: new Map() };
      this.applied.push(structuredClone(this.drawn));
    },
    setQuality(q) { this.quality = q; },
    setStatus(text) {
      this.statuses.push(text);
      if (text === 'Veri üretimi sürüyor…') this.begins++;
      if (text.startsWith('Veri üretimi: ')) this.ends++;
    },
    async loadScene(id) {
      this.loads.push(id);
      await later();
      if (id !== SCENE) throw new Error('Sahne bulunamadı.');
      this.model = sceneModel();
      this.sceneId = id;
      this.applyDraw(INITIAL_DRAW);
    },
  };
  if (loaded) {
    page.model = sceneModel();
    page.sceneId = SCENE;
    page.applyDraw(INITIAL_DRAW);
  }
  return page;
}

// ------------------------------------------------------------------------------------------------ the fake server

const CODE_HASHES = Object.freeze({ 'web/datagen.js': '0123456789abcdef' });

// server.py's replies to the page: GET /api/datagen/replay/<name> (files: plan name -> bytes), POST /api/datagen/frame,
// and through ctx.api POST /api/datagen/start and GET /api/datagen/status/<name>. stored, name, done: a dataset there
// already (its config with codeHashes, its name, its done frames {c000: [...]})
function fakeServer(files, { stored = null, name = null, done = {} } = {}) {
  const s = { fetches: [], apis: [], frames: [], verify: [], stored: structuredClone(stored), name, done: structuredClone(done) };
  const reply = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
  s.fetch = async (url, init = {}) => {
    await later();
    const u = String(url);
    s.fetches.push(u);
    if (u.startsWith('/api/datagen/replay/')) {
      const bytes = files.get(decodeURIComponent(u.slice('/api/datagen/replay/'.length)));
      if (!bytes) return reply(404, { ok: false, error: 'Yeniden oynatma tablosu bulunamadı.' });
      return { ok: true, status: 200, arrayBuffer: async () => bytes.slice().buffer };
    }
    if (u === '/api/datagen/frame' && init.method === 'POST') {
      const body = init.body;
      const n = new DataView(body.buffer, body.byteOffset, 4).getUint32(0, true);
      if (body.length !== 4 + n + 11 * N) return reply(400, { ok: false, error: `kare gövdesi ${body.length} bayt` });
      const head = JSON.parse(new TextDecoder().decode(body.subarray(4, 4 + n)));
      s.frames.push(head);
      if (head.verify) s.verify.push(frameKey(head).replace('/', '_'));
      else (s.done[`c${String(head.combo).padStart(3, '0')}`] ||= []).push(head.frame);
      return reply(200, { ok: true });
    }
    return reply(404, { ok: false, error: 'Bulunamadı.' });
  };
  s.api = async (path, body) => {
    await later();
    s.apis.push(path);
    if (path === '/api/datagen/start') {
      const config = { ...body.config, codeHashes: CODE_HASHES };
      if (s.stored && JSON.stringify(s.stored) !== JSON.stringify(config)) throw new Error('Bu adla başka ayarlı bir veri seti var.');
      const resumed = Boolean(s.stored);
      s.stored = config;
      s.name = body.name;
      return { ok: true, name: body.name, resumed, codeChanged: false };
    }
    if (path.startsWith('/api/datagen/status/')) {
      const name = decodeURIComponent(path.slice('/api/datagen/status/'.length));
      if (!s.stored || name !== s.name) throw new Error('Veri seti bulunamadı.');
      return { ok: true, name, config: structuredClone(s.stored), done: structuredClone(s.done), verify: s.verify.slice() };
    }
    throw new Error(`beklenmeyen istek: ${path}`);
  };
  return s;
}

// ------------------------------------------------------------------------------------------------ scenarios

async function waitFor(ok, what, ms = 20000) {
  for (const t0 = Date.now(); !ok();) {
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 5));
  }
}
const settle = (page) => waitFor(() => page.ends >= page.begins, 'the run to end');

const NATIVE_FETCH = globalThis.fetch;
let instances = 0;

// One scenario: the fakes installed (document, fetch, the renderer stub's factory, console.info and console.warn), a
// fresh datagen.js instance (with a mutant when asked), fn(s), and then, whatever fn did, the scenario's run (if any)
// waited for and the fakes taken away. s: {mod, plan, doc, page, server, calls (the renderer's log), rendererArgs (the
// arguments of each createRenderer call), logs (the console lines), $ (the dialog's elements), rowOf (a logged camera
// position's row in the plan)}.
async function withScenario({ plan = tinyPlan(), files = null, page = {}, server = {}, mutant = null } = {}, fn) {
  const s = { plan, doc: fakeDocument(), page: fakePage(page), calls: [], rendererArgs: [], logs: [] };
  s.server = fakeServer(files ?? new Map([[plan.name, bytesOf(plan)]]), server);
  s.page.api = s.server.api;
  s.$ = (id) => s.doc.getElementById(id);
  s.rowOf = (at) => plan.frames.findIndex((f) => f.pose.x === at.x && f.pose.y === at.y && f.pose.z === at.z);
  const con = { info: console.info, warn: console.warn };
  globalThis.document = s.doc;
  globalThis.fetch = s.server.fetch;
  globalThis[STUB_KEY] = (...args) => { s.rendererArgs.push(args); return fakeRenderer(s.calls); };
  console.info = (...a) => { s.logs.push(['info', a.join(' ')]); };
  console.warn = (...a) => { s.logs.push(['warn', a.join(' ')]); };
  let failed = true;
  try {
    s.mod = await import(`${DATAGEN}?n=${++instances}${mutant ? `&mutant=${mutant}` : ''}`);
    const out = await fn(s);
    failed = false;
    return out;
  } finally {
    try {
      await settle(s.page);
    } catch (e) {
      if (!failed) throw e;                // the first failure is the one reported
    } finally {
      console.info = con.info;
      console.warn = con.warn;
      globalThis.fetch = NATIVE_FETCH;
      delete globalThis.document;
      delete globalThis[STUB_KEY];
    }
  }
}

// ------------------------------------------------------------------------------------------------ the checks

// a plan run started by the page address, row by row (review focus 4: drone rows; the row's exposure; the camera)
async function checkPlanRun({ mutant = null } = {}) {
  await withScenario({ mutant }, async (s) => {
    const { plan, page, server, calls } = s;
    assert.equal(await s.mod.autostartPlan(page, SEARCH), true, `autostartPlan: ${s.$('gen-status').textContent}`);
    await settle(page);
    assert.equal(page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    // the dialog holds the plan and the dataset; the plan was read, then its scene loaded (openPlanTable)
    assert.deepEqual([s.$('gen-replay').value, s.$('gen-name').value], ['tiny', 'gece01']);
    assert.equal(server.fetches[0], '/api/datagen/replay/tiny');
    assert.deepEqual(page.loads, [SCENE]);
    // every row once, in run order, stored as c000/f<row>; each draw applied once before its rows and the page's own
    // draw put back after the loop
    assert.deepEqual(server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
    assert.deepEqual(page.applied.map((d) => d.seeds.geometry), [1, 11, 44, 1]);
    // one renderer for the loop, made with the default camera (a plan carries none), disposed at the end; no pose sampled
    assert.equal(s.rendererArgs.length, 1);
    const [ctxArg, camArg] = s.rendererArgs[0];
    assert.equal(ctxArg, page);
    assert.ok(camArg === undefined || isDeepStrictEqual({ ...camArg }, { ...DEFAULT_CAMERA }), `renderer camera ${JSON.stringify(camArg)}`);
    assert.equal(calls.filter((c) => c.call === 'dispose').length, 1);
    assert.equal(calls.filter((c) => c.call === 'labels').length, 0);
    const sha = sha256(bytesOf(plan));
    for (const { frame: r, meta } of server.frames) {
      const f = plan.frames[r], mine = calls.filter((c) => c.at && s.rowOf(c.at) === r);
      // one render, first, with the row's own exposure; the record names the row
      assert.equal(mine[0].call, 'render', `row ${r}`);
      assert.equal(mine.filter((c) => c.call === 'render').length, 1, `row ${r}`);
      assert.equal(mine[0].exposure, f.exposure, `row ${r}: the row's exposure`);
      assert.deepEqual([meta.dataset, meta.scene, meta.seed, meta.frame, meta.draw, meta.mode, meta.planned_mode, meta.plan_key],
        ['gece01', SCENE, 0, r, f.draw, 'plan', 'plan', f.key]);
      assert.deepEqual(meta.camera, { pose: f.pose, intrinsics: { ...DEFAULT_CAMERA }, storey: f.camera_storey,
        storey_name: f.camera_storey === null ? null : page.model.storeys[f.camera_storey].name, exposure: f.exposure });
      assert.deepEqual(meta.replay, { table: 'tiny', table_sha256: sha, kind: 'plan', row: r, plan_key: f.key, source: 'dataset',
        frame_kind: f.kind, draw: plan.draws[f.draw].key, dataset: 'gercekci-v2' });
      // the page showed the row's draw: its storey records and its scene_draw
      assert.deepEqual(meta.storeys.map(({ name, ...rec }) => rec), plan.draws[f.draw].storeys);
      assert.deepEqual(meta.scene_draw.requested, plan.draws[f.draw].scene_draw.requested);
      const windows = meta.instances.filter((i) => i.window !== null).map((i) => i.id);
      if (f.camera_storey === null) {
        // a drone row: no height check (its h is null), no crop candidates and no windows
        assert.deepEqual(mine.map((c) => c.call), ['render'], `drone row ${r}: one render and nothing else`);
        assert.deepEqual(windows, [], `drone row ${r}: no crop windows`);
        assert.ok(meta.instances.every((i) => i.visible_share === null && i.parts_share === null), `drone row ${r}: no shares`);
      } else {
        // a row with a camera storey: that storey's column takes its window, visible share and parts share
        const col = f.camera_storey === 1 ? 0 : 1, inst = meta.instances.find((i) => i.id === col);
        assert.deepEqual(windows, [col], `row ${r}: the window of column ${col} only`);
        assert.ok(inst.window.length === 4 && inst.window.every(Number.isInteger), `row ${r}: window ${inst.window}`);
        assert.ok(inst.visible_share >= 0.5 && inst.visible_share <= 1, `row ${r}: visible share ${inst.visible_share}`);
        assert.equal(typeof inst.parts_share, 'number', `row ${r}: parts share`);
        assert.ok(mine.some((c) => c.call === 'prism' && c.id === col && c.storey === f.camera_storey), `row ${r}: the prism of column ${col}`);
        assert.ok(mine.some((c) => c.call === 'solo' && c.id === col), `row ${r}: column ${col} drawn alone`);
      }
    }
  });
}

// the 1 mm check of a row with a camera storey
async function checkHeight({ mutant = null } = {}) {
  // z 2 mm above floor_top + h on the storey-1 row: draw 0's row is saved, then the run stops before that row renders
  const high = tinyPlan();
  high.frames[0].pose.z += 0.002;
  await withScenario({ plan: high, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.match(s.page.statuses.at(-1),
      /^Veri üretimi: Durdu: Kare c000\/f0000: karenin z değeri \(4\.452\) kamera katının döşemesi \+ h \(4\.45\) ile uyuşmuyor\. /);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ['c000/f0002']);
    assert.deepEqual(s.calls.filter((c) => c.call === 'render').map((c) => s.rowOf(c.at)), [2]);
  });
  // 0.9 mm: within the 1 mm, every row is rendered
  const near = tinyPlan();
  near.frames[0].pose.z += 0.0009;
  await withScenario({ plan: near, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
  });
}

// the storey guard of applyDraw: the page's effective storeys must be the draw's storey records
async function checkStoreyGuard({ mutant = null } = {}) {
  // draw 0's record of storey 0 not what the page shows (floor flipped): the run stops before its first frame
  const first = tinyPlan();
  first.draws[0].storeys[0].floor = !first.draws[0].storeys[0].floor;
  await withScenario({ plan: first, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.match(s.page.statuses.at(-1), /^Veri üretimi: Durdu: Kare c000\/f0002: sahnenin 0\. katı planın kaydından farklı /);
    assert.deepEqual([s.server.frames.length, s.calls.filter((c) => c.call === 'render').length], [0, 0]);
  });
  // draw 1's record of storey 0 with another state: draw 0's row is saved, the run stops before the first row of draw 1
  const second = tinyPlan();
  second.draws[1].storeys[0].state = 'formwork_cast';
  await withScenario({ plan: second, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.match(s.page.statuses.at(-1), /^Veri üretimi: Durdu: Kare c000\/f0000: sahnenin 0\. katı planın kaydından farklı /);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ['c000/f0002']);
    assert.deepEqual(s.calls.filter((c) => c.call === 'render').map((c) => s.rowOf(c.at)), [2]);
  });
}

// openPlanTable: what is refused, and when the plan's scene is loaded
async function checkOpenPlan({ mutant = null } = {}) {
  // a camera storey the 2-storey scene lacks: refused once the plan's scene is loaded, before the dataset is started
  const tall = tinyPlan();
  tall.frames[0].camera_storey = 2;
  await withScenario({ plan: tall, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), false);
    assert.equal(s.$('gen-status').textContent, 'Başlatılamadı: Planın bir karesinin kamera katı sahnede yok (kare 0, c000_f0000).');
    assert.deepEqual([s.page.loads, s.server.apis, s.rendererArgs.length], [[SCENE], [], 0]);
  });
  // a broken plan (a row's exposure 0): refused before its scene is loaded
  const broken = tinyPlan();
  broken.frames[1].exposure = 0;
  await withScenario({ plan: broken, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), false);
    assert.equal(s.$('gen-status').textContent, 'Başlatılamadı: Planın bir karesi bozuk (kare 1, c000_f0021): pozlaması eksik.');
    assert.deepEqual([s.page.loads, s.server.apis, s.rendererArgs.length], [[], [], 0]);
  });
  // a plan the server does not have
  await withScenario({ files: new Map(), mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), false);
    assert.equal(s.$('gen-status').textContent, 'Başlatılamadı: Yeniden oynatma tablosu bulunamadı.');
    assert.deepEqual([s.page.loads, s.server.apis], [[], []]);
  });
  // a plan of the scene on show: nothing is loaded and the run goes through
  await withScenario({ page: { loaded: true }, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.deepEqual(s.page.loads, []);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
  });
}

// autostartPlan's other forms of address and its wait for clutter.js
async function checkAutostartForms({ mutant = null } = {}) {
  // no autostart=1: the dialog opens with the plan and the dataset, and nothing is read or started
  await withScenario({ mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, '?plan=tiny&dataset=gece01'), false);
    assert.equal(s.$('dlg-gen').open, true);
    assert.deepEqual([s.$('gen-replay').value, s.$('gen-name').value], ['tiny', 'gece01']);
    assert.deepEqual([s.server.fetches, s.server.apis, s.page.loads], [[], [], []]);
  });
  // clutter.js not there yet: nothing is read until it is, then the plan starts
  await withScenario({ page: { clutterReady: false }, mutant }, async (s) => {
    let before = null;
    setTimeout(() => {
      before = [s.server.fetches.length, s.$('gen-status').textContent];
      s.page.clutterReady = true;
    }, 250);
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    assert.deepEqual(before, [0, 'Şantiye nesneleri bekleniyor…']);
    await settle(s.page);
    assert.equal(s.server.frames.length, 3);
  });
  // clutter.js failed: no start, the reason in the status line
  await withScenario({ page: { clutterReady: false, clutterFailed: 'clutter.js yüklenemedi' }, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), false);
    assert.equal(s.$('gen-status').textContent, 'Başlatılamadı: şantiye nesneleri yüklenemedi (clutter.js yüklenemedi).');
    assert.deepEqual([s.server.fetches, s.server.apis], [[], []]);
  });
  // a plan name the server would refuse: the reason, nothing read
  await withScenario({ mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, '?plan=tiny.json&autostart=1'), false);
    assert.match(s.$('gen-status').textContent, /^Adresteki plan adı geçersiz/);
    assert.deepEqual([s.server.fetches, s.server.apis], [[], []]);
  });
}

// 'Panel gizliyken de sür' (#gen-hidden-ok, off in index.html): onVisibility pauses a run when the page turns hidden
// with the box off. hide(s) turns the fake page hidden, as a browser does when the page's tab goes to the background.
function hide(s) {
  s.doc.hidden = true;
  for (const fn of s.doc.listeners.visibilitychange || []) fn({ type: 'visibilitychange' });
}

// from now on the page turns hidden when a run asks the server to start its dataset (the first step of every run,
// before any frame); returns the box's state at each of those moments
function hideAtStart(s) {
  const api = s.page.api, seen = [];
  s.page.api = (path, body) => {
    if (path === '/api/datagen/start') { seen.push(s.$('gen-hidden-ok').checked); hide(s); }
    return api(path, body);
  };
  return seen;
}

// an autostarted plan run ticks the box before Başlat, so a page hidden for the whole run does not pause it; without
// autostart=1 the box stays as it was, and a run started with Başlat by hand still pauses when the page turns hidden
async function checkHiddenPage({ mutant = null } = {}) {
  await withScenario({ mutant }, async (s) => {
    const seen = hideAtStart(s);
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true, `autostartPlan: ${s.$('gen-status').textContent}`);
    await settle(s.page);
    const last = s.page.statuses.at(-1);
    assert.equal(last, 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.', `the autostarted run on a hidden page: ${last}`);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
    assert.deepEqual(seen, [true], 'the box when the page turned hidden');
    assert.equal(s.$('gen-hidden-ok').checked, true, 'the box after the run');
  });
  await withScenario({ page: { loaded: true }, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, '?plan=tiny&dataset=gece01'), false);
    assert.equal(s.$('gen-hidden-ok').checked, false, 'the box after an address without autostart=1');
    assert.equal(s.$('gen-start').disabled, false, `Başlat: ${s.$('gen-status').textContent}`);
    const seen = hideAtStart(s);
    s.$('gen-start').click();
    await waitFor(() => s.page.ends === 1, 'the run started by hand to end');
    const last = s.page.statuses.at(-1);
    assert.equal(last, 'Veri üretimi: Duraklatıldı; Sürdür ile devam edersin.', `the run started by hand: ${last}`);
    assert.deepEqual([seen, s.server.frames.length, s.$('gen-hidden-ok').checked], [[false], 0, false]);
  });
}

// a resumed plan run and Doğrula
async function checkResumeVerify({ mutant = null } = {}) {
  const plan = tinyPlan(), sha = sha256(bytesOf(plan));
  const stored = { ...buildReplayConfig({ name: 'tiny', table: plan, sha256: sha }), codeHashes: CODE_HASHES };
  // row 2 saved by an earlier run of the same config: the resume renders rows 0 and 1 and counts row 2 as done
  await withScenario({ plan, server: { stored, name: 'gece01', done: { c000: [2] } }, mutant }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true);
    await settle(s.page);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ['c000/f0000', 'c000/f0001']);
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    // Doğrula: the plan read again (its SHA-256 the stored config's) and every saved row rendered again into verify/,
    // in run order, each with its row's exposure
    s.server.frames.length = 0;
    s.calls.length = 0;
    s.$('gen-verify').click();
    await waitFor(() => s.page.ends === 2, 'Doğrula to end');
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    assert.deepEqual(s.server.frames.map((h) => [frameKey(h), h.verify]), ORDER.map((r) => [`c000/f${pad(r)}`, true]));
    assert.deepEqual(s.server.verify, ORDER.map((r) => `c000_f${pad(r)}`));
    assert.deepEqual(s.calls.filter((c) => c.call === 'render').map((c) => c.exposure), ORDER.map((r) => plan.frames[r].exposure));
    assert.equal(s.server.fetches.filter((u) => u === '/api/datagen/replay/tiny').length, 2);
  });
  // Doğrula of a dataset whose plan changed since: refused before anything is rendered
  const changed = tinyPlan();
  changed.frames[2].exposure = 0.96;
  await withScenario({ plan: changed, page: { loaded: true }, server: { stored, name: 'gece01', done: { c000: [0, 1, 2] } }, mutant },
    async (s) => {
      s.mod.openGenerator(s.page);
      s.$('gen-name').value = 'gece01';
      s.$('gen-verify').click();
      await waitFor(() => s.$('gen-status').textContent.startsWith('Doğrulanamadı'), 'Doğrula to be refused');
      assert.equal(s.$('gen-status').textContent, 'Doğrulanamadı: Yeniden oynatma tablosu değişmiş.');
      assert.deepEqual([s.rendererArgs.length, s.calls.length, s.server.frames.length, s.page.begins], [0, 0, 0, 0]);
    });
}

// app.js start() (lines 1983-2007), its source text run with the page's other parts faked; importDatagen stands for
// import('./datagen.js'), whose autostartPlan is autostart
async function appStart(src, search, autostart) {
  const at = src.indexOf('\nasync function start() {\n'), end = src.indexOf('\n}\n', at + 1);
  assert.ok(at >= 0 && end > at, 'app.js has no start()');
  const code = src.slice(at + 1, end + 2).replace("import('./datagen.js')", 'importDatagen()');
  const seen = { imports: 0, autostart: [], storage: [], loads: [], openImport: 0, statuses: [] };
  const fakes = {
    setStatus: (t) => { seen.statuses.push(t); }, makeMaterials: () => ({}), instancedMaterials: () => ({}), renderer: {},
    applyQuality() {}, updateSun() {}, renderLegend() {}, renderVehiclePanel() {}, frame() {}, mats: null, imats: null,
    ctx: { page: 'ctx' }, location: { search },
    importDatagen: async () => { seen.imports++; return { autostartPlan: async (...a) => { seen.autostart.push(a); return autostart(...a); } }; },
    localStorage: { getItem: (k) => { seen.storage.push(k); return null; } },
    loadScene: async (id) => { seen.loads.push(id); },
    openImport: async () => { seen.openImport++; },
  };
  const start = new Function(...Object.keys(fakes), `${code}\nreturn start;`)(...Object.values(fakes));
  await start();
  return { seen, ctx: fakes.ctx };
}

async function checkAppHook(src) {
  // an address with a 'plan' parameter: autostartPlan gets the page's ctx and the address; no stored scene is loaded and
  // no import dialog opens
  const a = await appStart(src, SEARCH, async () => true);
  assert.equal(a.seen.imports, 1);
  assert.deepEqual(a.seen.autostart, [[a.ctx, SEARCH]]);
  assert.deepEqual([a.seen.storage, a.seen.loads, a.seen.openImport], [[], [], 0]);
  // autostartPlan throwing: the status line says so, and still nothing else is opened
  const b = await appStart(src, SEARCH, async () => { throw new Error('kırık'); });
  assert.equal(b.seen.statuses.at(-1), 'Veri üretimi açılamadı: kırık');
  assert.deepEqual([b.seen.storage, b.seen.openImport], [[], 0]);
  // no 'plan' parameter: the page goes on as before (the stored scene, else the import dialog)
  const c = await appStart(src, '?dataset=gece01&autostart=1', async () => true);
  assert.deepEqual([c.seen.imports, c.seen.storage, c.seen.openImport], [0, ['sim3d.scene'], 1]);
}

// ------------------------------------------------------------------------------------------------ the site variant

// The plan's run without site content (13 Dec 2026, M5 Task 29, design 5.12), from the address ?plan=tiny&site=0
const NOSITE_SEARCH = '?plan=tiny&site=0&autostart=1';
const status = (s) => `autostartPlan: ${s.$('gen-status').textContent}`;

// an autostarted run without site content: the dataset tiny_nosite, its config, its draws and its frames
async function checkNositeRun() {
  await withScenario({}, async (s) => {
    const { plan, page, server } = s;
    assert.equal(await s.mod.autostartPlan(page, NOSITE_SEARCH), true, status(s));
    await settle(page);
    assert.equal(page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    // the dataset is tiny_nosite, and its stored config is the plan's config with site false
    assert.deepEqual([s.$('gen-replay').value, s.$('gen-name').value, server.name],
      ['tiny', 'tiny_nosite', 'tiny_nosite']);
    const sha = sha256(bytesOf(plan));
    assert.deepEqual(server.stored,
      { ...buildReplayConfig({ name: 'tiny', table: plan, sha256: sha, site: false }), codeHashes: CODE_HASHES });
    assert.equal(server.stored.site, false);
    // every draw of the run applied with the clutter off; the page's own draw (clutter on) put back after the loop
    assert.deepEqual(page.applied.map((d) => [d.seeds.geometry, d.clutter.on]),
      [[1, true], [11, false], [44, false], [1, true]]);
    // every row once; meta.replay says site false, and no instance is site content
    assert.deepEqual(server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
    for (const { frame: r, meta } of server.frames) {
      const f = plan.frames[r];
      assert.equal(meta.dataset, 'tiny_nosite', `row ${r}`);
      assert.deepEqual(meta.replay, { table: 'tiny', table_sha256: sha, kind: 'plan', row: r, plan_key: f.key,
        source: 'dataset', frame_kind: f.kind, draw: plan.draws[f.draw].key, dataset: 'gercekci-v2', site: false },
      `row ${r}`);
      assert.ok(meta.instances.every((i) => i.kind !== 'clutter'), `row ${r}`);
    }
  });
}

// a page that still holds a site item stops the run without site content before its first frame, and only that run
async function checkNositeGuard() {
  await withScenario({ page: { stuckClutter: true } }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, NOSITE_SEARCH), true, status(s));
    await settle(s.page);
    assert.match(s.page.statuses.at(-1), new RegExp('^Veri üretimi: Durdu: Kare c000/f0002: '
      + 'şantiye nesneleri olmadan bir koşuda sahnede şantiye nesnesi var \\(kimlik 3\\)\\. '));
    assert.deepEqual([s.server.frames.length, s.calls.filter((c) => c.call === 'render').length], [0, 0]);
  });
  // the same page in the run with site content: every row is rendered, every draw with the clutter on, no site in meta
  await withScenario({ page: { stuckClutter: true } }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true, status(s));
    await settle(s.page);
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ORDER.map((r) => `c000/f${pad(r)}`));
    assert.ok(s.page.applied.every((d) => d.clutter.on), 'the clutter on in every draw');
    assert.ok(s.server.frames.every((h) => !('site' in h.meta.replay)), 'no site in meta.replay');
  });
}

// configs stored before the variant resume as runs with site content, and a dataset without site content as one
async function checkResumeExisting() {
  const plan = tinyPlan(), sha = sha256(bytesOf(plan));
  // tiny's config as the copy stored it before 13 Dec 2026, keys in their order (proto1213's config.json in form)
  const stored = { version: 1, replay: { table: 'tiny', sha256: sha, kind: 'plan' }, scene: SCENE, seed: 0,
    framesPerCombination: 3, combinations: [['plan']], estimateBytes: 13500000, codeHashes: CODE_HASHES };
  await withScenario({ plan, server: { stored, name: 'gece01', done: { c000: [2] } } }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, SEARCH), true, status(s));
    await settle(s.page);
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    assert.deepEqual(s.server.stored, stored, 'the stored config as it was');
    assert.deepEqual(s.server.frames.map((h) => frameKey(h)), ['c000/f0000', 'c000/f0001']);
    assert.ok(s.page.applied.every((d) => d.clutter.on), 'the clutter on in every draw');
    assert.ok(s.server.frames.every((h) => !('site' in h.meta.replay)), 'no site in meta.replay');
  });
  // tiny_nosite with row 2 saved: the address with site=0 resumes it, rows 0 and 1 without site content
  const nosite = { ...buildReplayConfig({ name: 'tiny', table: plan, sha256: sha, site: false }),
    codeHashes: CODE_HASHES };
  await withScenario({ plan, server: { stored: nosite, name: 'tiny_nosite', done: { c000: [2] } } }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, NOSITE_SEARCH), true, status(s));
    await settle(s.page);
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    assert.deepEqual(s.server.stored, nosite, 'the stored config as it was');
    assert.deepEqual(s.server.frames.map((h) => [frameKey(h), h.meta.replay.site]),
      [['c000/f0000', false], ['c000/f0001', false]]);
  });
}

// Doğrula of a dataset without site content: its stored config says site false, so its frames are rendered again so
async function checkNositeVerify() {
  const plan = tinyPlan(), sha = sha256(bytesOf(plan));
  const stored = { ...buildReplayConfig({ name: 'tiny', table: plan, sha256: sha, site: false }),
    codeHashes: CODE_HASHES };
  const server = { stored, name: 'tiny_nosite', done: { c000: [0, 1, 2] } };
  await withScenario({ plan, page: { loaded: true }, server }, async (s) => {
    s.mod.openGenerator(s.page);
    s.$('gen-name').value = 'tiny_nosite';
    s.$('gen-verify').click();
    await waitFor(() => s.page.ends === 1, 'Doğrula to end');
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    assert.deepEqual(s.server.frames.map((h) => [frameKey(h), h.verify, h.meta.replay.site]),
      ORDER.map((r) => [`c000/f${pad(r)}`, true, false]));
    assert.deepEqual(s.page.applied.map((d) => d.clutter.on), [true, false, false, true]);
  });
}

// Başlat by hand: the dialog's names say the variant (the plan and its dataset <plan>_nosite)
async function checkNositeByHand() {
  // ?plan=tiny&site=0 without autostart: the dialog holds tiny and tiny_nosite, and Başlat runs without site content
  await withScenario({ page: { loaded: true } }, async (s) => {
    assert.equal(await s.mod.autostartPlan(s.page, '?plan=tiny&site=0'), false);
    assert.deepEqual([s.$('gen-replay').value, s.$('gen-name').value], ['tiny', 'tiny_nosite']);
    s.$('gen-start').click();
    await waitFor(() => s.page.ends === 1, 'the run started by hand to end');
    assert.equal(s.page.statuses.at(-1), 'Veri üretimi: Bitti: 3 / 3 kare kayıtlı.');
    assert.deepEqual([s.server.name, s.server.stored.site], ['tiny_nosite', false]);
    assert.deepEqual(s.server.frames.map((h) => h.meta.replay.site), [false, false, false]);
    assert.deepEqual(s.page.applied.map((d) => d.clutter.on), [true, false, false, true]);
  });
  // another dataset name ending in _nosite: refused once the plan is read, before the dataset is started
  await withScenario({ page: { loaded: true } }, async (s) => {
    s.mod.openGenerator(s.page);
    s.$('gen-name').value = 'gece_nosite';
    s.$('gen-replay').value = 'tiny';
    s.$('gen-name').dispatch('input');
    s.$('gen-start').click();
    await waitFor(() => s.$('gen-status').textContent.startsWith('Başlatılamadı'), 'Başlat to be refused');
    assert.match(s.$('gen-status').textContent, /^Başlatılamadı: _nosite ile biten/);
    assert.deepEqual([s.server.apis, s.rendererArgs.length, s.page.begins], [[], 0, 0]);
  });
}

// One function of app.js by its source text: from '\nfunction <name>() {\n' to the first line '}' after it
function appFunction(src, name) {
  const at = src.indexOf(`\nfunction ${name}() {\n`), end = src.indexOf('\n}\n', at + 1);
  assert.ok(at >= 0 && end > at, `app.js has no ${name}()`);
  return src.slice(at + 1, end + 2);
}

// app.js buildClutter() and renderClutterNote() (the site clutter), their source text run with the page's other parts
// faked, as appStart runs start(): CL, model and eff are set from outside; three.js is a stand-in, as no clutter item
// is drawn here
function appClutter(src) {
  const note = { textContent: '' };
  class Thing { setFromAxisAngle() { return this; } multiply() { return this; } }
  const fakes = {
    $: (id) => (id === 'clutternote' ? note : null), scene3: { add() {}, remove() {} }, disposeTree() {}, pickables: [],
    ST: { SHORING_STATES: ['formwork_deck'] }, extraEls: [], vehicle: null, generating: false,
    currentStoreyIndex: () => 0, fixedStorey: null, FIXED_CLUTTER_ID0: 1000000, fixedClutterItems: () => [],
    worldScene: () => ({}), drawSeeds: { clutter: 3, geometry: 1 }, CLUTTER_CLS: () => ({}), PROP_PARTS: 5,
    THREE: { Group: Thing, Matrix4: Thing, Quaternion: Thing, Vector3: Thing, Color: Thing },
  };
  const body = [
    'let CL = null, model = null, eff = null, clutterGroup = null, clutterItems = [];',
    "const clutterState = { on: true, density: 1.5, failed: '' };",
    appFunction(src, 'buildClutter'), appFunction(src, 'renderClutterNote'),
    'return { buildClutter, clutterState, set CL(v) { CL = v; }, set model(v) { model = v; },',
    '  set eff(v) { eff = v; } };',
  ].join('\n');
  const page = new Function(...Object.keys(fakes), body)(...Object.values(fakes));
  page.model = { storeys: [{ index: 0, name: 'Zemin', floor_top: 0 }], elements: [], start: { storey: 0, x: 0, y: 0 } };
  page.eff = { state: ['concrete'] };
  return { page, note };
}

// a layout that fails sets clutterState.failed; the clutter switched off (a draw of a run without site content, which
// datagen.js would stop on a failure) lays nothing out and clears that failure; clutter.js's own failure to load stays
async function checkAppClutter(src) {
  const { page, note } = appClutter(src);
  const shown = (p, n) => [p.clutterState.failed, n.textContent];
  let layout = () => { throw new Error('boş döşeme yok'); };
  page.CL = { clutterLayout: (...a) => layout(...a), KIND_TR: {} };
  page.buildClutter();
  assert.deepEqual(shown(page, note), ['boş döşeme yok', 'Şantiye nesneleri yüklenemedi: boş döşeme yok']);
  page.clutterState.on = false;
  page.buildClutter();
  assert.deepEqual(shown(page, note), ['', 'Kapalı.'], 'the clutter off');
  // on again with a layout that works: no failure, as before the variant
  page.clutterState.on = true;
  layout = () => ({ items: [] });
  page.buildClutter();
  assert.deepEqual(shown(page, note), ['', 'Bu durumda yerleştirilecek boş döşeme yok.']);
  // clutter.js that could not load (CL null): its failure stays with the clutter off, for the runs that need clutter.js
  const other = appClutter(src);
  Object.assign(other.page.clutterState, { on: false, failed: 'clutter.js yüklenemedi' });
  other.page.buildClutter();
  assert.deepEqual(shown(other.page, other.note),
    ['clutter.js yüklenemedi', 'Şantiye nesneleri yüklenemedi: clutter.js yüklenemedi']);
}

// ------------------------------------------------------------------------------------------------ tests

const T = { timeout: 60000 };

test('a plan run from the page address: rows in draw order, each render with its row\'s exposure, the default camera; '
  + 'a drone row takes no height check and no crop windows, a row with a camera storey both', T, () => checkPlanRun());

test('the 1 mm height check: a row 2 mm off its camera storey\'s floor_top + h stops the run before it renders; 0.9 mm passes',
  T, () => checkHeight());

test('the storey guard: a draw whose storey records the page does not show stops the run before its first frame', T,
  () => checkStoreyGuard());

test('openPlanTable: a broken or missing plan is refused before its scene loads, a camera storey the scene lacks before the '
  + 'start; a plan of the scene on show loads nothing', T, () => checkOpenPlan());

test('autostartPlan: without autostart=1 the dialog only opens; it waits for clutter.js; a clutter failure or a bad plan name '
  + 'starts nothing', T, () => checkAutostartForms());

test('autostartPlan ticks \'Panel gizliyken de sür\' before Başlat, so a hidden page does not pause the run; without '
  + 'autostart=1 the box stays as it was and a run started by hand still pauses on a hidden page', T,
  () => checkHiddenPage());

test('a resumed plan run renders only the rows not saved; Doğrula renders the saved rows again and refuses a plan that changed',
  T, () => checkResumeVerify());

test('app.js start(): an address with a plan parameter goes to autostartPlan and nowhere else', T,
  () => checkAppHook(readFileSync(APP, 'utf8')));

test('a plan run without site content from the page address (site=0): the dataset <plan>_nosite, whose stored config '
  + 'says site false; every draw with the clutter off and meta.replay site false', T, () => checkNositeRun());

test('a run without site content stops before its first frame when the page still holds a site item; the run with site '
  + 'content on the same page goes through', T, () => checkNositeGuard());

test('configs stored before the variant still resume as runs with site content; a dataset without it resumes as one', T,
  () => checkResumeExisting());

test('Doğrula of a dataset without site content renders its frames again with the clutter off, from its stored '
  + 'config', T, () => checkNositeVerify());

test('Başlat by hand: the plan and its dataset <plan>_nosite give the run without site content; another name ending '
  + 'in _nosite is refused before the start', T, () => checkNositeByHand());

test('app.js buildClutter(): the clutter off clears an earlier layout\'s failure; clutter.js\'s own failure to load '
  + 'stays', T, () => checkAppClutter(readFileSync(APP, 'utf8')));

test('each check above fails on the regression it guards (in-memory mutants of datagen.js and app.js)', { timeout: 180000 }, async (t) => {
  const app = readFileSync(APP, 'utf8');
  const cases = {
    'drone-height': () => checkPlanRun({ mutant: 'drone-height' }),
    'drone-windows': () => checkPlanRun({ mutant: 'drone-windows' }),
    'seeded-exposure': () => checkPlanRun({ mutant: 'seeded-exposure' }),
    'no-storey-guard': () => checkStoreyGuard({ mutant: 'no-storey-guard' }),
    'plan-camera': () => checkPlanRun({ mutant: 'plan-camera' }),
    'no-plan-storey-check': () => checkOpenPlan({ mutant: 'no-plan-storey-check' }),
    'no-autostart': () => checkPlanRun({ mutant: 'no-autostart' }),
    'autostart-hides-reason': () => checkOpenPlan({ mutant: 'autostart-hides-reason' }),
    'autostart-pauses-when-hidden': () => checkHiddenPage({ mutant: 'autostart-pauses-when-hidden' }),
    'hidden-ok-without-autostart': () => checkHiddenPage({ mutant: 'hidden-ok-without-autostart' }),
    'hidden-ok-on-every-start': () => checkHiddenPage({ mutant: 'hidden-ok-on-every-start' }),
    'no-app-hook': () => checkAppHook(mutate(app, 'no-app-hook', 'app.js')),
    'app-hook-goes-on': () => checkAppHook(mutate(app, 'app-hook-goes-on', 'app.js')),
  };
  assert.deepEqual(Object.keys(cases), Object.keys(MUTANTS));
  for (const [name, check] of Object.entries(cases)) {
    const err = await check().then(() => null, (e) => e);
    assert.ok(err instanceof assert.AssertionError, `mutant ${name} passed the checks${err ? ` or broke them otherwise: ${err.message}` : ''}`);
    t.diagnostic(`${name}: ${err.message.split('\n')[0]}`);
  }
});
