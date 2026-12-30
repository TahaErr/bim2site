// datagen.js -- CMP 728 3D simulator, data generation: the 'Veri üretimi' dialog and the generator loop
// (DATAGEN_DESIGN.md §8, §10; DATAGEN_PLAN.md Task 8). Browser only, loaded by dynamic import from the panel's button.
// The pure parts (frame body, replies, the runner, meta, config checks) are in datagen_run.js and tested in node; this
// file wires them to the page (ctx: app.js's data-generation state) and the dialog (#dlg-gen in index.html).
//
// A run: Başlat posts /api/datagen/start (a resumed name goes on), asks /api/datagen/status for the done frames, then
// for each remaining frame (plan order): applies the frame's scene draw to the page when it changed (every 5 frames),
// picks a pose, renders image and labels offscreen at 1920 x 1080 (datagen_render.js), builds the record, and posts the
// binary body. The pane's own drawing is off meanwhile (ctx.generating); the page's draw state and quality preset are
// put back when the loop ends or pauses. Everything random is seeded by (dataset seed, combination, draw or frame).
//
// While a loop is active the dialog cannot be closed (Kapat is off, Esc is refused, a close is undone): the page's
// controls stay behind the modal dialog, and app.js refuses them as well while ctx.generating. As a last guard every
// frame checks that the page is still what its scene draw was applied to (drawIdentity) and stops the run if not.
// A frame whose pose sampler runs out of tries (PoseError) is left out and counted; validation lists it as missing.
//
// A replay run (TWIN_DESIGN.md §8.3; TWIN_PLAN.md Task 5) renders the rows of a replay table, one frame per row, at
// the row's own pose and exposure with the table's camera: 'Yeniden oynat' (#gen-replay) holds the table's name.
// Başlat (and Doğrula, for a dataset whose config names a table) first reads the table from
// /api/datagen/replay/<name>, takes the SHA-256 of its bytes and loads its scene; the run then holds the table. Its
// scene draw is the table's (drawForReplay: storey keys, element states, fixed clutter, keep-out discs), applied once
// per combination, and its frames go to c000/f<row>.
//
// The samedata copy (12 Dec 2026; docs/superpowers/plans/2026-12-12-same-data-three-sims.md, Tasks 6 and 7): the same
// field takes the name of a shared plan (samedata-plan/1, work/out/samedata/plans/<name>.json), read and checked as a
// table is (replay kind 'plan', datagen_run.js). Each plan frame is rendered at its own pose and exposure with the
// default camera, under the scene draw of its own draw (a base dataset frame's: its states, mixed settings, seeds,
// clutter and sun), applied once per draw; frames go to c000/f<index in the plan>. A drone row (camera storey null)
// takes no height check and no crop windows; any other row must stand at its camera storey's floor_top + h (1 mm) and
// its crop candidates take their windows as an ordinary frame's (cropShares). meta.json records the plan key
// (plan_key). The page address ?plan=<name>&dataset=<name>&autostart=1 opens this dialog with the plan and starts the
// run once its scene and the site clutter are loaded (autostartPlan, called by app.js).
//
// The site variant (13 Dec 2026; M5 Task 29, design 5.12): a plan's run without site content renders every frame of
// the plan with the clutter off. Its dataset is <plan>_nosite (the address ?plan=<name>&site=0 names it; typed by hand,
// the plan and that dataset name ask for it as well), and its config says site: false. The stored config decides each
// run of the dataset, a resume and Doğrula included: its draws are applied with the clutter off, a page that still
// holds a site item stops it, and meta.replay of its frames says site: false. Any other run is as before.
import { enumerateCombinations, stateOfElement, STOREY_WORDS } from './stages.js';
import * as VH from './vehicles.js';
import { createRenderer } from './datagen_render.js';
import {
  FRAME_W as W, FRAME_H as H, framePlan, rngOf, obbCorners, poseMatrix, silhouettePoints, windowOf, visibleShare,
  pickTargetPose, sampleWalkPose, sampleDronePose, PoseError, cameraOf,
} from './datagen_math.js';
import {
  DEFAULTS, MAX_CHOSEN, POSE_CLEARANCE, encodeFrameBody, estimate, planRemaining, createRunner, frameMeta, instanceStats,
  describeInstances, cropCandidates, targetList, drawFor, frameExposure, verifyJobs, buildConfig, configProblems,
  nameProblem, chosenBox, floorBox, topFloorZ, frameKey, drawIdentity, identityChanged,
} from './datagen_run.js';
// the replay functions (replayPlan, drawForReplay, replayInfo, buildReplayConfig, replayConfigProblems) are read from
// the module object when a replay run needs them, so the dialog still opens for the other runs if one of them is missing
import * as RUN from './datagen_run.js';

const $ = (id) => document.getElementById(id);
let ctx = null, bound = false;
let combos = [], picked = [];            // the combinations of the chosen range and list, and which are ticked
let run = null;                          // the run in hand: {name, config, kind, runner, ...}; null when none
let note = '';                           // the status line's text about the last run
let opening = false;                     // a replay table (and its scene) is being read before a run: no second start

// ------------------------------------------------------------------------------------------------ dialog

const gb = (b) => (b / 1e9).toLocaleString('tr-TR', { maximumFractionDigits: 1 });
function duration(s) {
  if (s < 90) return `${Math.round(s)} sn`;
  if (s < 5400) return `${Math.round(s / 60)} dk`;
  return `${(s / 3600).toLocaleString('tr-TR', { maximumFractionDigits: 1 })} sa`;
}
const busy = () => Boolean(run && run.runner.state !== 'done' && !(run.runner.state === 'stopped' && !run.runner.prepared));   // running, paused or stopped: its settings are fixed
const looping = () => Boolean(run && run.runner.active);      // a loop is drawing frames (until it has paused or stopped)
const MSG_NO_CLOSE = 'Üretim sürerken pencere kapatılamaz; önce Duraklat.';
const MSG_SCENE_CHANGED = 'sahne ya da ayarları üretim sırasında değişti, kare kaydedilmedi.';
const skippedText = (n) => (n ? ` ${n} kare atlandı (uygun kamera konumu bulunamadı).` : '');
const REPLAY_NAME = /^[A-Za-z0-9_-]{1,40}$/;                   // server.py's table or plan name (the copy: plain names)
const MSG_REPLAY_NAME = 'Tablo ya da plan adı harf, rakam, _ ve - içermeli, en çok 40 karakter olmalı.';
const replayName = () => $('gen-replay').value.trim();        // '' : an ordinary (drawn-state) run

function chosen() {
  const lo = +$('gen-lo').value, hi = +$('gen-hi').value;
  return [lo, hi];
}
function currentConfig() {
  const shares = { target: +$('gen-share-t').value / 100, walk: +$('gen-share-w').value / 100, drone: +$('gen-share-d').value / 100 };
  return buildConfig({ scene: ctx.sceneId, chosen: chosen(), list: $('gen-list').value,
    combinations: combos.filter((_, i) => picked[i]), framesPerCombination: +$('gen-frames').value, modeShares: shares,
    seed: +$('gen-seed').value });
}

function fillStoreys() {
  const st = ctx.model.storeys;
  for (const id of ['gen-lo', 'gen-hi']) {
    $(id).replaceChildren(...st.map((s, k) => Object.assign(document.createElement('option'), { value: String(k), textContent: `${k + 1}. ${s.name}` })));
  }
  const find = (re) => st.findIndex((s) => re.test(s.name));
  let lo = find(/Level 2$/), hi = find(/Level 5$/);          // the preset scene's default range
  if (lo < 0 || hi < lo || hi - lo + 1 > MAX_CHOSEN) { lo = 0; hi = Math.min(st.length - 1, 3); }
  $('gen-lo').value = String(lo);
  $('gen-hi').value = String(hi);
}
function clampRange(changed) {
  let [lo, hi] = chosen();
  if (changed === 'lo') { if (hi < lo) hi = lo; if (hi - lo + 1 > MAX_CHOSEN) hi = lo + MAX_CHOSEN - 1; }
  else { if (hi < lo) lo = hi; if (hi - lo + 1 > MAX_CHOSEN) lo = hi - MAX_CHOSEN + 1; }
  $('gen-lo').value = String(lo);
  $('gen-hi').value = String(hi);
}
function comboText(seq) { return seq.map((s) => STOREY_WORDS[s] || s).join('  |  '); }
function fillCombos() {
  const [lo, hi] = chosen();
  combos = enumerateCombinations(hi - lo + 1, $('gen-list').value);
  picked = combos.map(() => true);
  const box = $('gen-combos');
  const frag = document.createDocumentFragment();
  combos.forEach((seq, i) => {
    const label = document.createElement('label');
    const cb = Object.assign(document.createElement('input'), { type: 'checkbox', checked: true });
    cb.dataset.i = String(i);
    label.append(cb, Object.assign(document.createElement('span'), { textContent: comboText(seq) }), document.createElement('small'));
    frag.append(label);
  });
  box.replaceChildren(frag);
}

function refresh() {
  if (!ctx || !ctx.model) { $('gen-status').textContent = 'Önce bir sahne yükle.'; $('gen-start').disabled = true; return; }
  const n = picked.filter(Boolean).length;
  $('gen-count').textContent = `Kombinasyonlar: ${n} / ${combos.length} seçili`;
  const name = $('gen-name').value.trim();
  const replay = replayName(), fixed = busy() || opening;
  let problems;
  if (replay) {
    // a replay run: the table says what is rendered, so the form's other settings are not used (and are switched off)
    const e = run && run.table ? estimate(run.config || {}) : null;
    $('gen-estimate').textContent = e && e.frames
      ? `Yeniden oynatma: ${e.frames.toLocaleString('tr-TR')} kare (tablonun satırları), yaklaşık ${gb(e.bytes)} GB, yaklaşık ${duration(e.seconds)}.`
      : 'Yeniden oynatma: tablo Başlat ile okunur; her satırı bir kare olur.';
    problems = [name ? nameProblem(name) : '', REPLAY_NAME.test(replay) ? '' : MSG_REPLAY_NAME].filter(Boolean);
  } else {
    const cfg = currentConfig();
    const e = estimate(cfg);
    $('gen-estimate').textContent = `${e.frames.toLocaleString('tr-TR')} kare, yaklaşık ${gb(e.bytes)} GB, yaklaşık ${duration(e.seconds)}.`;
    problems = configProblems(name, cfg, ctx.model.storeys.length).filter((p) => name || p !== nameProblem(name));
  }
  for (const el of document.querySelectorAll('#gen-form .gen-grid input, #gen-form .gen-grid select, #gen-combos input, #gen-all, #gen-none')) {
    el.disabled = fixed || Boolean(replay && el.id !== 'gen-name' && el.id !== 'gen-replay');
  }
  const r = run && run.runner;
  $('gen-start').disabled = fixed || problems.length > 0;
  $('gen-close').disabled = looping() || opening;
  $('gen-pause').disabled = !(r && r.active && !r.pausing);
  $('gen-resume').disabled = !(r && (r.pausing || (!r.active && (r.state === 'paused' || r.state === 'stopped'))));
  $('gen-verify').disabled = fixed || Boolean(nameProblem(name));
  $('gen-status').textContent = fixed ? note : (problems.length ? problems[0] : note);
}

function bind() {
  if (bound) return;
  bound = true;
  $('gen-lo').addEventListener('change', () => { clampRange('lo'); fillCombos(); refresh(); });
  $('gen-hi').addEventListener('change', () => { clampRange('hi'); fillCombos(); refresh(); });
  $('gen-list').addEventListener('change', () => { fillCombos(); refresh(); });
  $('gen-combos').addEventListener('change', (ev) => { picked[+ev.target.dataset.i] = ev.target.checked; refresh(); });
  $('gen-all').addEventListener('click', () => { picked = combos.map(() => true); for (const c of $('gen-combos').querySelectorAll('input')) c.checked = true; refresh(); });
  $('gen-none').addEventListener('click', () => { picked = combos.map(() => false); for (const c of $('gen-combos').querySelectorAll('input')) c.checked = false; refresh(); });
  for (const id of ['gen-frames', 'gen-share-t', 'gen-share-w', 'gen-share-d', 'gen-seed', 'gen-name', 'gen-replay']) $(id).addEventListener('input', () => { if (run && !busy()) run = null; note = ''; refresh(); });
  $('gen-close').addEventListener('click', () => { if (looping()) $('gen-status').textContent = MSG_NO_CLOSE; else if (!opening) $('dlg-gen').close(); });
  // Esc: refused while a loop is active. Chrome closes a dialog on a second Esc without asking (no 'cancel' event),
  // and a form submit closes it too: 'close' then opens it again, so the page's controls stay behind the modal dialog.
  // The same while a replay table and its scene are being read (opening): the run would start behind a closed dialog.
  $('dlg-gen').addEventListener('cancel', (ev) => { if (looping()) { ev.preventDefault(); $('gen-status').textContent = MSG_NO_CLOSE; } else if (opening) ev.preventDefault(); });
  $('dlg-gen').addEventListener('close', () => { if (looping()) { $('dlg-gen').showModal(); $('gen-status').textContent = MSG_NO_CLOSE; } else if (opening) $('dlg-gen').showModal(); });
  $('gen-start').addEventListener('click', () => start());
  $('gen-verify').addEventListener('click', () => verify());
  $('gen-pause').addEventListener('click', () => { if (run) run.runner.pause('user'); refresh(); });
  $('gen-resume').addEventListener('click', () => { if (run) run.runner.resume(); refresh(); });
  document.addEventListener('visibilitychange', onVisibility);
}

/** Opens the dialog (ctx: app.js's ctx). A run in progress keeps its own state; the form then shows it. */
export function openGenerator(c) {
  ctx = c;
  bind();
  const dlg = $('dlg-gen');
  if (!busy() && ctx.model) {
    fillStoreys();
    fillCombos();
    if (!$('gen-name').value) $('gen-name').value = 'deneme01';
  }
  refresh();
  if (!dlg.open) dlg.showModal();
}

// ------------------------------------------------------------------------------------------------ pause on hidden

// 'Panel gizliyken de sür' (#gen-hidden-ok, off by default; autostartPlan ticks it before an autostarted plan run): a
// hidden page does not pause the run. The box is read when the page becomes hidden; a run that a hidden page did
// pause goes on when the page is shown, as before.
function onVisibility() {
  const r = run && run.runner;
  if (!r) return;
  if (document.hidden) { if (!$('gen-hidden-ok').checked) r.pause('hidden'); }
  else if (r.pausing === 'hidden' || (r.state === 'paused' && r.pausedFor === 'hidden')) r.resume();
}

// ------------------------------------------------------------------------------------------------ the last frame

let lastUrl = '';
const thumb = Object.assign(document.createElement('canvas'), { width: 480, height: 270 });
// the frame's colours, every 4th pixel, rows flipped (WebGL's bottom-up), as an image of the panel
function showLast(rgba) {
  const g = thumb.getContext('2d'), img = g.createImageData(480, 270);
  for (let y = 0; y < 270; y++) {
    const src = (H - 1 - 4 * y) * W;
    for (let x = 0; x < 480; x++) {
      const s = 4 * (src + 4 * x), d = 4 * (y * 480 + x);
      img.data[d] = rgba[s]; img.data[d + 1] = rgba[s + 1]; img.data[d + 2] = rgba[s + 2]; img.data[d + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  thumb.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    $('gen-last').src = url;
    $('gen-last').hidden = false;
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = url;
  }, 'image/jpeg', 0.8);
}

// ------------------------------------------------------------------------------------------------ a frame

// is a plan point free for a camera: on the camera storey's floor, 0.5 m from every obstacle (the page's collision world)
const groundFree = (k) => (x, y) => ctx.world.groundFree(x, y, k, POSE_CLEARANCE);

// the scene draw of a combination and draw index, applied to the page (once per 5 frames); a replay run's draw is its
// table's (job.draw: the row's combination in a mixed table, 0 in a twin), applied once per combination; in a plan's
// run without site content (its stored config says site: false) with the clutter off
function applyDraw(job) {
  const key = run.table ? `replay/${job.draw}` : `${job.combo}/${job.draw}`;
  if (run.drawKey === key) return;
  if (run.table) {
    // storeys the table does not name are empty
    run.draw = RUN.drawForReplay(run.table, job.frame, ctx.model.storeys.length, RUN.configSite(run.config));
    ctx.applyDraw(run.draw);
    // a replay's clutter is part of what its twin and its mixed set share: a frame without it must not be saved
    if (run.draw.clutter && run.draw.clutter.on && !ctx.clutterReady) throw new Error('şantiye nesneleri henüz yüklenmedi; biraz sonra Sürdür.');
    if (ctx.clutterFailed) throw new Error(`şantiye nesneleri yerleştirilemedi: ${ctx.clutterFailed}`);
  } else {
    run.draw = drawFor(run.config, ctx.model.storeys.length, job.combo, job.draw);
    ctx.applyDraw(run.draw);
  }
  run.info = describeInstances(ctx);
  run.byId = new Map(ctx.model.elements.map((e) => [e.id, e]));
  run.slabIds = new Set(ctx.model.elements.filter((e) => e.role === 'slab').map((e) => e.id));
  if (run.table && RUN.isPlanTable(run.table)) {
    // a plan draw serves rows of several camera storeys (and drone rows): a row's windows come from the crop candidates
    // of its own storey (cropShares), so there are no target keys; the draw's states must be what the page shows, and
    // the page's effective storeys the base frame's (the draw's storey records), or the frame would show other content
    run.targets = null;
    run.metaEff = replayEff(run.draw, null);
    const bad = RUN.planStoreysProblem(run.metaEff, run.table.draws[job.draw].storeys);
    if (bad) throw new Error(bad);
    // with the clutter off (a run without site content) the page lays out no site item: one it still holds would be
    // in the frames of a dataset that says it has none
    const item = run.draw.clutter.on ? undefined : [...run.info.values()].find((d) => d.kind === 'clutter');
    if (item) {
      throw new Error(`şantiye nesneleri olmadan bir koşuda sahnede şantiye nesnesi var (kimlik ${item.id}).`);
    }
  } else if (run.table) {
    // target_key -> the column or wall of the camera storey that carries it (a twin scene has each key once per twin storey)
    const k = run.table.camera_storey;
    run.targets = new Map();
    for (const e of ctx.model.elements) {
      if (!(e.target_key && e.storey === k && e.obb && (e.role === 'column' || e.role === 'wall'))) continue;
      if (run.targets.has(e.target_key)) throw new Error(`sahnenin kamera katında ${e.target_key} anahtarı iki elemanda var.`);
      run.targets.set(e.target_key, e);
    }
    run.metaEff = replayEff(run.draw, k);
  } else run.metaEff = null;
  run.identity = drawIdentity(ctx);   // the model, the effective states, the seeds, the sun and the clutter settings as applied
  run.drawKey = key;
}

// What a replay draw gave must be what the page shows, and what the frame record says of the storeys must be true
// of the frame. Returns the effective states for frameMeta; throws (the run stops, no frame is saved) when:
// - a storey's resolved state is not the table's (the page empties a storey that breaks a rule, with no message);
// - the table gives element states (a twin) and they do not name every column and wall of the camera storey: an
//   element left out would take its storey's own state, which the table does not describe.
// A storey that is stripping or erection with no settings from the table gets the page's default settings
// (app.js mixedDefault). Where the element states name every column and wall of such a storey those settings draw
// nothing, so the record carries mixed: null for it (datagen_post.py would otherwise caption the default share as a
// fact of the frame). Where they do not (a storey other than the camera's), the default is what was drawn and stays.
function replayEff(draw, cameraStorey) {
  const eff = ctx.eff, n = ctx.model.storeys.length;
  for (let k = 0; k < n; k++) {
    if (eff.state[k] !== draw.requested[k]) {
      throw new Error(`tablonun ${k}. kat durumu (${draw.requested[k]}) sahnede uygulanamadı (sahnede: ${eff.state[k]}).`);
    }
  }
  const named = eff.override instanceof Map ? eff.override : null;
  const covered = (k) => Boolean(named) && ctx.model.elements.every((e) => !((e.role === 'column' || e.role === 'wall') && e.storey === k) || named.has(e.id));
  if (Array.isArray(draw.elementStates) && draw.elementStates.length && !covered(cameraStorey)) {
    throw new Error('tablonun eleman durumları kamera katının her kolon ve perdesini kapsamıyor.');
  }
  const mixed = eff.mixed.map((m, k) => (m && !(draw.mixed && draw.mixed[k]) && covered(k) ? null : m));
  return { ...eff, mixed };
}

// the page must still be what the frame's scene draw was applied to: a control or a scene load that rebuilt the scene
// meanwhile would give an image that its labels and its recorded draw do not describe. Stops the run (the frame is
// not saved); Sürdür applies the draw again.
function checkScene() {
  if (identityChanged(run.identity, ctx)) throw new Error(MSG_SCENE_CHANGED);
}

// a target's window in the frame, the crop rule's: null when its silhouette is behind the camera. cam: a replay
// table's camera (left out: the frozen default camera of datagen_math.js)
function windowFor(el, pose, cam) {
  const o = el.obb;
  const sil = silhouettePoints(obbCorners(o), [o.cx, o.cy], [pose.x, pose.y, pose.h], poseMatrix(pose), cam);
  return sil ? windowOf(sil.L, sil.R, cam) : null;
}

// the visible share of an element in its window, from the label buffers {inst, depth} (bottom-up) and its prism
async function shareOf(rend, el, storey, pose, win, buf) {
  const prism = await rend.renderPrism(el, storey, pose);
  return visibleShare({ inst: buf.inst, depth: buf.depth, prism, width: W, height: H }, el.id, win, run.slabIds).share;
}

// the pose of a frame: {pose, mode, fallback, target}
async function choosePose(rend, job) {
  const cfg = run.config, model = ctx.model, k = job.cameraStorey;
  const rng = rngOf(cfg.seed, 'pose', job.combo, job.frame);
  if (job.mode === 'drone') {
    const pose = sampleDronePose(rng, chosenBox(model, cfg.chosen), topFloorZ(model, ctx.eff),
      (x, y, z) => ctx.world.sphereFree(x, y, z, VH.DRONE.radius));
    return { pose, mode: 'drone', fallback: null, target: null };
  }
  const storey = model.storeys[k];
  if (job.mode === 'target') {
    const list = targetList(model.elements, (el) => stateOfElement(el, ctx.eff), k, rng);
    const targets = list.elements.map((el) => ({ center: [el.obb.cx, el.obb.cy], corners: obbCorners(el.obb), element: el }));
    const hit = await pickTargetPose(rng, targets, async (pose, t) => {
      const win = windowFor(t.element, pose);
      if (!win) return 0;
      return shareOf(rend, t.element, storey, pose, win, await rend.renderLabels(pose));
    }, { cameraStorey: storey, isFree: groundFree(k) });
    if (hit) {
      const el = hit.target.element;
      return { pose: hit.pose, mode: 'target', fallback: null, target: { id: el.id, state: stateOfElement(el, ctx.eff), visible_share: hit.share } };
    }
    const pose = sampleWalkPose(rngOf(cfg.seed, 'walk', job.combo, job.frame), storey, floorBox(model, k), groundFree(k));
    return { pose, mode: 'walk', fallback: 'target', target: null };
  }
  const pose = sampleWalkPose(rng, storey, floorBox(model, k), groundFree(k));
  return { pose, mode: 'walk', fallback: null, target: null };
}

// the frame of a job as the body to post (a Uint8Array view of encodeFrameBody's one reusable buffer: no Blob, no copy);
// null when no pose could be sampled (the frame is left out: the same seeded draws would fail on every resume, and
// the runner counts it); throws when the frame cannot be made or the page changed under it
async function renderFrame(job) {
  applyDraw(job);
  checkScene();
  if (run.table) return RUN.isPlanTable(run.table) ? renderPlanFrame(job) : renderReplayFrame(job);
  const rend = run.rend, cfg = run.config, model = ctx.model;
  let chosenPose;
  try { chosenPose = await choosePose(rend, job); } catch (e) {
    if (!(e instanceof PoseError)) throw e;
    return null;
  }
  const { pose, mode, fallback, target } = chosenPose;
  checkScene();
  const exposure = frameExposure(cfg.seed, job.combo, job.frame);
  const img = await rend.render(pose, { exposure });
  const stats = instanceStats(img.inst, W, H);
  // the crop candidates of the camera storey: their windows and visible shares; parts shares for the target and those >= 0.5
  const shares = new Map(), parts = new Map(), k = job.cameraStorey;
  if (k != null && mode !== 'drone') {
    const storey = model.storeys[k];
    for (const id of cropCandidates(stats, run.info, k)) {
      const el = run.byId.get(id);
      if (!el || !el.obb) continue;
      const win = windowFor(el, pose);
      if (!win) continue;
      shares.set(id, { window: win, visible_share: await shareOf(rend, el, storey, pose, win, img) });
    }
    const want = [...shares].filter(([id, s]) => s.visible_share >= 0.5 || (target && id === target.id)).map(([id]) => id);
    for (const id of want) {
      const win = shares.get(id).window;
      const u0 = Math.max(0, win[0]), v0 = Math.max(0, win[1]), u1 = Math.min(W, win[2]), v1 = Math.min(H, win[3]);
      const solo = await rend.renderSolo(id, pose, [u0, v0, u1, v1]);
      let n = 0;
      for (let v = v0; v < v1; v++) {
        const row = (H - 1 - v) * W;
        for (let u = u0; u < u1; u++) if (img.inst[row + u] === id + 1) n++;
      }
      parts.set(id, solo > 0 ? Math.min(1, n / solo) : null);
    }
  }
  if (target && shares.has(target.id)) target.visible_share = shares.get(target.id).visible_share;
  checkScene();                        // after the last render: the image and the labels are of the recorded draw
  const meta = frameMeta({ name: run.name, config: cfg, job, verify: Boolean(job.verify), sceneId: ctx.sceneId, model, eff: ctx.eff,
    draw: run.draw, pose, exposure, mode, fallback, target, stats, info: run.info, shares, parts, code: run.code,
    time: new Date().toISOString() });
  showLast(img.rgba);
  return encodeFrameBody({ name: run.name, combo: job.combo, frame: job.frame, verify: Boolean(job.verify), meta }, img);
}

const REPLAY_POSE = ['x', 'y', 'z', 'h', 'yaw_deg', 'pitch_deg', 'roll_deg'];
const REPLAY_Z_TOL = 1e-3;               // m: a row's z against the camera storey's floor_top + h

// The frame of a replay row (TWIN_DESIGN.md §8.3): no sampler and no skipped frame. The pose and the exposure are the
// row's; z places the camera and h (its height above the camera storey's floor) gives the windows, both with the
// table's camera, which the renderer was made with. Crop candidates are the columns and walls of the camera storey
// whose target_key is among the row's crop_keys, in sight or not: each gets its window and visible share, and those
// with a pixel in the frame their parts share too (meta lists only instances with a pixel). A row that cannot be
// rendered as the table says stops the run.
async function renderReplayFrame(job) {
  const rend = run.rend, cfg = run.config, model = ctx.model, table = run.table, cam = run.camera;
  const row = run.rows.get(job.frame);                    // replayPlan: a job's frame is its row's index
  if (!row) throw new Error(`tabloda ${job.frame} numaralı satır yok.`);
  const pose = {};
  for (const key of REPLAY_POSE) {
    if (typeof row[key] !== 'number' || !Number.isFinite(row[key])) throw new Error(`satırın konumu eksik (${key}).`);
    pose[key] = row[key];
  }
  const exposure = row.exposure;
  if (typeof exposure !== 'number' || !(exposure > 0) || !Number.isFinite(exposure)) throw new Error('satırın pozlaması eksik.');
  const k = job.cameraStorey, storey = model.storeys[k];
  if (!storey) throw new Error('tablonun kamera katı sahnede yok.');
  // the image is rendered from z and the windows are computed from h (above the camera storey's floor): they must be one point
  if (!(Math.abs(pose.z - (Number(storey.floor_top) + pose.h)) <= REPLAY_Z_TOL)) {
    throw new Error(`satırın z değeri (${pose.z}) kamera katının döşemesi + h (${Number(storey.floor_top) + pose.h}) ile uyuşmuyor.`);
  }
  const img = await rend.render(pose, { exposure });
  const stats = instanceStats(img.inst, W, H);
  const shares = new Map(), parts = new Map();
  for (const key of Array.isArray(row.crop_keys) ? row.crop_keys : []) {
    const el = run.targets.get(key);
    if (!el) throw new Error(`satırın kırpma anahtarı ${key} sahnenin kamera katında yok.`);
    const win = windowFor(el, pose, cam);
    if (!win) continue;
    shares.set(el.id, { window: win, visible_share: await shareOf(rend, el, storey, pose, win, img) });
  }
  for (const [id, s] of shares) {
    if (!stats.has(id)) continue;
    const win = s.window;
    const u0 = Math.max(0, win[0]), v0 = Math.max(0, win[1]), u1 = Math.min(W, win[2]), v1 = Math.min(H, win[3]);
    const solo = await rend.renderSolo(id, pose, [u0, v0, u1, v1]);
    let n = 0;
    for (let v = v0; v < v1; v++) {
      const line = (H - 1 - v) * W;
      for (let u = u0; u < u1; u++) if (img.inst[line + u] === id + 1) n++;
    }
    parts.set(id, solo > 0 ? Math.min(1, n / solo) : null);
  }
  checkScene();                        // after the last render: the image and the labels are of the recorded draw
  // meta.replay: {table, table_sha256, kind, floor, row, frame, t_s, flags, combination}; the digest is the stored config's
  const replay = RUN.replayInfo(table, cfg.replay.sha256, row.row);
  const meta = frameMeta({ name: run.name, config: cfg, job, verify: Boolean(job.verify), sceneId: ctx.sceneId, model, eff: run.metaEff,
    draw: run.draw, pose, exposure, mode: 'replay', fallback: null, target: null, stats, info: run.info, shares, parts,
    code: run.code, time: new Date().toISOString(), camera: cam, replay });
  showLast(img.rgba);
  return encodeFrameBody({ name: run.name, combo: job.combo, frame: job.frame, verify: Boolean(job.verify), meta }, img);
}

// The frame of a plan row (the samedata copy): no sampler and no skipped frame. The pose, the camera storey and the
// exposure are the row's own (planRow), the camera the default one (the renderer's, the windows' and meta's). A drone
// row (camera storey null, h null) is rendered from its z with no height check and no crop windows. Any other row must
// stand at its camera storey's floor_top + h (heightProblem, 1 mm), and its crop candidates take their windows, visible
// shares and parts shares as an ordinary frame's do (cropShares, renderFrame's rule, with no target). A row that cannot
// be rendered as the plan says stops the run.
async function renderPlanFrame(job) {
  const rend = run.rend, cfg = run.config, model = ctx.model;
  const row = RUN.planRow(run.table, job.frame);                // replayPlan: a job's frame is its row's index
  const { pose, exposure } = row, k = row.cameraStorey;
  if (k !== job.cameraStorey) throw new Error(`planın ${job.frame} numaralı karesinin kamera katı işinkiyle aynı değil.`);
  let storey = null;
  if (k !== null) {
    storey = model.storeys[k];
    if (!storey) throw new Error(`planın kamera katı (${k}) sahnede yok.`);
    const bad = RUN.heightProblem(pose, storey);
    if (bad) throw new Error(bad);
  }
  const img = await rend.render(pose, { exposure });
  const stats = instanceStats(img.inst, W, H);
  const { shares, parts } = k === null ? { shares: new Map(), parts: new Map() } : await RUN.cropShares({ stats, info: run.info,
    byId: run.byId, cameraStorey: k, targetId: null, windowFor: (el) => windowFor(el, pose),
    shareOf: (el, win) => shareOf(rend, el, storey, pose, win, img), partsOf: (id, win) => partsShareOf(rend, id, pose, win, img) });
  checkScene();                        // after the last render: the image and the labels are of the recorded draw
  // meta.replay: {table, table_sha256, kind: 'plan', row, plan_key, source, frame_kind, draw, dataset}, and site: false
  // when the stored config says so (a run without site content); the digest is the stored config's; plan_key: the row's
  // key in the plan
  const replay = RUN.replayInfo(run.table, cfg.replay.sha256, row.row, RUN.configSite(cfg));
  const meta = frameMeta({ name: run.name, config: cfg, job, verify: Boolean(job.verify), sceneId: ctx.sceneId, model, eff: run.metaEff,
    draw: run.draw, pose, exposure, mode: 'plan', fallback: null, target: null, stats, info: run.info, shares, parts,
    code: run.code, time: new Date().toISOString(), replay, planKey: row.key });
  showLast(img.rgba);
  return encodeFrameBody({ name: run.name, combo: job.combo, frame: job.frame, verify: Boolean(job.verify), meta }, img);
}

// the parts share of an element in a frame, as renderFrame takes it: its pixels in inst inside the window (clipped to
// the frame) over its drawn-parts pixels rendered alone there (renderSolo), at most 1; null when it draws none there
async function partsShareOf(rend, id, pose, win, img) {
  const u0 = Math.max(0, win[0]), v0 = Math.max(0, win[1]), u1 = Math.min(W, win[2]), v1 = Math.min(H, win[3]);
  const solo = await rend.renderSolo(id, pose, [u0, v0, u1, v1]);
  let n = 0;
  for (let v = v0; v < v1; v++) {
    const line = (H - 1 - v) * W;
    for (let u = u0; u < u1; u++) if (img.inst[line + u] === id + 1) n++;
  }
  return solo > 0 ? Math.min(1, n / solo) : null;
}

// the runner awaits this (fetch and reply) before it renders the next frame, so the shared buffer is not overwritten mid-send
async function postFrame(body) {
  const r = await fetch('/api/datagen/frame', { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body });
  let reply = null;
  try { reply = await r.json(); } catch (e) { /* not JSON: the status says enough */ }
  return { status: r.status, body: reply };
}

// ------------------------------------------------------------------------------------------------ runs

function setNote(text) {
  note = text;
  $('gen-status').textContent = text;
}

// kind 'gen': start the dataset (or resume it) and make what is missing; 'verify': re-render a sample of the done frames.
// replay: {table, sha256} of a replay run (openReplay), else null
function makeRun(name, config, kind, replay = null) {
  const r = { name, config, kind, plan: null, base: 0, rend: null, drawKey: null, identity: null, saved: null, code: { hashes: {}, changed: false } };
  if (replay && RUN.isPlanTable(replay.table)) {
    r.table = replay.table;                                   // a plan: its rows are its frames (renderPlanFrame, planRow)
    r.sha256 = replay.sha256;
    r.camera = null;                                          // the default camera (createRenderer's, windowFor's, meta's)
    r.rows = null;
  } else if (replay) {
    r.table = replay.table;
    r.sha256 = replay.sha256;
    r.camera = cameraOf(replay.table.camera);                 // the renderer's, the windows' and meta's camera
    r.rows = new Map(replay.table.rows.map((row) => [row.row, row]));
  }
  r.runner = createRunner({
    prepare: async () => {
      setNote(kind === 'gen' ? 'Veri seti hazırlanıyor…' : 'Kayıtlı kareler okunuyor…');
      let started = null;
      if (kind === 'gen') started = await ctx.api('/api/datagen/start', { name, config });
      const status = await ctx.api(`/api/datagen/status/${encodeURIComponent(name)}`);
      r.config = status.config;
      if (r.config.replay) {
        // the stored config must name the table in hand, byte for byte (its SHA-256), and the page must show its scene
        if (!r.table) throw new Error('Bu veri seti bir yeniden oynatma; "Yeniden oynat" alanına tablosunun adını yaz.');
        const bad = RUN.replayConfigProblems(name, r.config, r.table, r.sha256);
        if (bad.length) throw new Error(bad[0]);
        if (r.config.scene !== ctx.sceneId) throw new Error('Bu veri seti başka bir sahne için; o sahneyi yükle.');
        r.plan = RUN.replayPlan(r.table);
      } else {
        if (r.table) throw new Error('Bu adla yeniden oynatma olmayan bir veri seti var; başka bir ad seç.');
        if (r.config.scene !== ctx.sceneId) throw new Error('Bu veri seti başka bir sahne için; o sahneyi yükle.');
        if (r.config.chosen[1] >= ctx.model.storeys.length) throw new Error('Veri setinin kat aralığı yüklü sahneye sığmıyor.');
        r.plan = framePlan(r.config);
      }
      r.code = { hashes: status.config.codeHashes || {}, changed: Boolean(started && started.codeChanged) };
      const jobs = kind === 'gen' ? planRemaining(r.plan, status.done) : verifyJobs(r.plan, status.done, status.verify, r.config.seed);
      if (r.table && kind === 'verify') jobs.sort((a, b) => a.draw - b.draw || a.frame - b.frame);   // one scene build per combination
      if (kind === 'verify' && !Object.keys(status.done || {}).length) throw new Error('Doğrulanacak kayıtlı kare yok.');
      r.base = kind === 'gen' ? r.plan.length - jobs.length : 0;
      r.total = kind === 'gen' ? r.plan.length : jobs.length;
      return jobs;
    },
    render: async (job) => renderFrame(job),
    send: async (body) => postFrame(body),
    begin: () => begin(r),
    end: (outcome) => finish(r, outcome),
    onEvent: (e) => onEvent(r, e),
  });
  return r;
}

function begin(r) {
  ctx.setStatus('Veri üretimi sürüyor…', 0);
  r.saved = { draw: ctx.drawState(), quality: ctx.quality };
  r.rend = r.camera ? createRenderer(ctx, r.camera) : createRenderer(ctx);       // may throw: generating is set only after it exists
  ctx.generating = true;
  r.drawKey = null;
  r.identity = null;
  refresh();
}

// the page as it was before the loop: the draw state and the quality preset; the offscreen targets freed
function finish(r, outcome) {
  const rend = r.rend;
  r.rend = null;
  ctx.generating = false;
  try { ctx.applyDraw(r.saved.draw); ctx.setQuality(r.saved.quality); } catch (e) { /* the scene is gone */ }
  if (rend) rend.dispose().catch(() => {});
  const text = outcome === 'done' ? `Bitti: ${r.base + r.runner.done} / ${r.total} kare kayıtlı.${skippedText(r.runner.skipped)}`
    : outcome === 'paused' ? 'Duraklatıldı; Sürdür ile devam edersin.'
      : `Durdu: ${r.runner.message} Sürdür ile kaldığı yerden devam eder.`;
  setNote(text);
  ctx.setStatus(`Veri üretimi: ${text}`, 12000);
  if (outcome === 'done' || (outcome === 'stopped' && !r.runner.prepared)) run = null;   // nothing started: the form unlocks
  refresh();
}

function onEvent(r, e) {
  if (e.type === 'frame') {
    $('gen-prog').value = r.total ? Math.min(1, (r.base + e.done + r.runner.skipped) / r.total) : 1;
    setNote(`${r.kind === 'gen' ? 'Kare' : 'Doğrulanan kare'} ${r.base + e.done} / ${r.total} (${frameKey(e.job)}).${skippedText(r.runner.skipped)}`);
  } else if (e.type === 'skip') {
    setNote(`Kare ${frameKey(e.job)} atlandı: uygun kamera konumu bulunamadı.${skippedText(e.skipped)}`);
  } else if (e.type === 'retry') {
    setNote(`Sunucu yanıt vermedi (${e.status || 'bağlantı yok'}); yeniden deneniyor ${e.attempt} / ${e.retries}…`);
  } else if (e.type === 'begin') {
    $('gen-prog').value = 0;
  } else if (e.type === 'pausing') {
    setNote('Duraklatılıyor: eldeki kare bitince durur…');
  }
  refresh();
}

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');

// Reads a replay table: {table, sha256}, the parsed table and the SHA-256 (hex) of the bytes the server sent, which
// are the table file's. wantSha: the digest a stored config names (a table that changed since is refused). Loads the
// table's scene when the page shows another one. Throws with a Turkish message.
async function openReplay(tableName, wantSha = null) {
  if (!REPLAY_NAME.test(tableName)) throw new Error(MSG_REPLAY_NAME);
  if (!(globalThis.crypto && crypto.subtle)) throw new Error('Tarayıcı SHA-256 hesaplayamıyor (sayfayı 127.0.0.1 ya da https üzerinden aç).');
  setNote('Yeniden oynatma tablosu okunuyor…');
  let r;
  try { r = await fetch(`/api/datagen/replay/${encodeURIComponent(tableName)}`); } catch (e) { throw new Error('Sunucuya ulaşılamıyor.'); }
  if (!r.ok) {
    let j = null;
    try { j = await r.json(); } catch (e) { /* not JSON: the status says enough */ }
    throw new Error((j && j.error) || (r.status === 404 ? 'Yeniden oynatma tablosu bulunamadı.' : `Sunucu hata verdi (${r.status}).`));
  }
  const bytes = await r.arrayBuffer();
  const sha256 = hex(await crypto.subtle.digest('SHA-256', bytes));
  let table = null;
  try { table = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)); } catch (e) { /* refused below */ }
  if (RUN.isPlanTable(table)) return openPlanTable(table, sha256, wantSha);     // the samedata copy: a shared plan
  if (!table || typeof table !== 'object' || table.format !== 'cmp728-replay/1' || !Array.isArray(table.rows)
    || typeof table.scene !== 'string' || !/^[0-9a-f]{16}$/.test(table.scene)) throw new Error('Yeniden oynatma tablosu okunamadı.');
  if (wantSha && sha256 !== wantSha) throw new Error('Yeniden oynatma tablosu değişmiş.');
  if (!(table.kind === 'twin' || table.kind === 'mixed') || !table.states || typeof table.states !== 'object') {
    throw new Error('Bu tabloda durumlar yok (yalnızca satırlar); ondan kare üretilemez.');
  }
  if (!table.rows.length) throw new Error('Yeniden oynatma tablosunda satır yok.');
  let cam = null;
  try { cam = cameraOf(table.camera); } catch (e) { /* refused below */ }
  if (!cam || cam.width !== W || cam.height !== H) throw new Error(`Tablonun kamerası geçersiz ya da ${W} x ${H} değil.`);
  if (table.scene !== ctx.sceneId) {
    setNote('Tablonun sahnesi yükleniyor…');
    await ctx.loadScene(table.scene);
    if (ctx.sceneId !== table.scene) throw new Error('Tablonun sahnesi yüklenemedi.');
    fillStoreys();                                          // the form's storey lists are the new scene's
    fillCombos();
  }
  if (!Number.isInteger(table.camera_storey) || !ctx.model.storeys[table.camera_storey]) throw new Error('Tablonun kamera katı sahnede yok.');
  return { table, sha256 };
}

// openReplay of a shared plan (samedata-plan/1): no kind, states, camera or camera storey of its own. The whole plan is
// checked (replayPlan throws the first fault, in Turkish) before its scene is loaded; then every row's camera storey
// must be in the scene (a drone row has none).
async function openPlanTable(plan, sha256, wantSha) {
  if (wantSha && sha256 !== wantSha) throw new Error('Yeniden oynatma tablosu değişmiş.');
  RUN.replayPlan(plan);
  if (plan.scene_id !== ctx.sceneId) {
    setNote('Planın sahnesi yükleniyor…');
    await ctx.loadScene(plan.scene_id);
    if (ctx.sceneId !== plan.scene_id) throw new Error('Planın sahnesi yüklenemedi.');
    fillStoreys();                                          // the form's storey lists are the new scene's
    fillCombos();
  }
  const n = ctx.model.storeys.length;
  const out = plan.frames.findIndex((f) => f.camera_storey !== null && f.camera_storey >= n);
  if (out >= 0) throw new Error(`Planın bir karesinin kamera katı sahnede yok (kare ${out}, ${plan.frames[out].key}).`);
  return { table: plan, sha256 };
}

// Başlat with a table name: read the table, load its scene, build the config from it and start (or resume) the dataset
// (a plan into its dataset <plan>_nosite: the plan's run without site content, RUN.runSite, whose config says so)
async function startReplay(name, tableName) {
  opening = true;
  refresh();
  try {
    const replay = await openReplay(tableName);
    const site = RUN.runSite(name, replay.table);
    const config = RUN.buildReplayConfig({ name: tableName, table: replay.table, sha256: replay.sha256, site });
    const problems = RUN.replayConfigProblems(name, config, replay.table, replay.sha256);
    if (problems.length) throw new Error(problems[0]);
    note = '';
    run = makeRun(name, config, 'gen', replay);
    run.runner.run();
  } catch (e) {
    setNote(`Başlatılamadı: ${(e && e.message) || e}`);
  } finally {
    opening = false;
    refresh();
  }
}

function start() {
  if (busy() || opening) return;
  const name = $('gen-name').value.trim();
  if (replayName()) {
    const bad = nameProblem(name);
    if (bad) { $('gen-status').textContent = bad; return; }
    startReplay(name, replayName());
    return;
  }
  const config = currentConfig();
  const problems = configProblems(name, config, ctx.model.storeys.length);
  if (problems.length) { $('gen-status').textContent = problems[0]; return; }
  run = makeRun(name, config, 'gen');
  run.runner.run();
  refresh();
}

// Doğrula: a replay dataset (its stored config names a table) needs that table, and its scene, before the run begins;
// the status is asked here only to learn that, and any other dataset goes on exactly as before
async function verify() {
  if (busy() || opening) return;
  const name = $('gen-name').value.trim();
  if (nameProblem(name) || !ctx.model) return;
  let replay = null;
  opening = true;
  refresh();
  try {
    let stored = null;
    try { stored = (await ctx.api(`/api/datagen/status/${encodeURIComponent(name)}`)).config; } catch (e) { /* the run's own prepare reports it */ }
    if (stored && stored.replay) replay = await openReplay(String(stored.replay.table), stored.replay.sha256);
  } catch (e) {
    setNote(`Doğrulanamadı: ${(e && e.message) || e}`);
    opening = false;
    refresh();
    return;
  }
  opening = false;
  run = makeRun(name, null, 'verify', replay);
  run.runner.run();
  refresh();
}

// ------------------------------------------------------------------------------------------------ autostart

const CLUTTER_WAIT_MS = 120000;          // an autostart waits this long at most for clutter.js (plan frames need their clutter)

/**
 * The plan run of the page address (the samedata copy, plan Task 7; app.js calls this when the address has a 'plan'
 * parameter). RUN.planRequest(search) gives {plan, dataset, autostart, site} or the reason it cannot. The dialog opens
 * with the plan's name in 'Yeniden oynat' and the dataset's in 'Veri seti adı' (with site=0 the plan's dataset
 * <plan>_nosite, so that Başlat starts the run without site content, see startReplay). With autostart=1 Başlat is
 * pressed once clutter.js has loaded: Başlat (startReplay) reads the plan, loads its scene and only then starts the
 * run. Just before Başlat the box 'Panel gizliyken de sür' is ticked, so a hidden page does not pause the unattended
 * run (final review of 12 Dec 2026); without autostart=1 the box stays as it was. Resolves to true when a run was
 * started, else false; the status line (and the console) say why.
 */
export async function autostartPlan(c, search) {
  const req = RUN.planRequest(search);
  openGenerator(c);
  const fail = (text) => { setNote(text); console.warn(`autostartPlan: ${text}`); return false; };
  if (!req) return false;
  if (req.error) return fail(req.error);
  if (busy() || opening) return fail('Bir üretim zaten sürüyor.');
  $('gen-name').value = req.dataset;
  $('gen-replay').value = req.plan;
  note = '';
  refresh();
  if (!req.autostart) return false;
  setNote('Şantiye nesneleri bekleniyor…');
  for (const t0 = Date.now(); !ctx.clutterReady && !ctx.clutterFailed && Date.now() - t0 < CLUTTER_WAIT_MS;) {
    await new Promise((r) => setTimeout(r, 200));
  }
  if (!ctx.clutterReady) return fail(`Başlatılamadı: şantiye nesneleri yüklenemedi${ctx.clutterFailed ? ` (${ctx.clutterFailed})` : ''}.`);
  // the run is unattended: 'Panel gizliyken de sür' is ticked before Başlat, so a page that turns hidden does not pause
  // it (onVisibility reads the box when the page turns hidden; nothing listens to the box's change event)
  $('gen-hidden-ok').checked = true;
  await startReplay(req.dataset, req.plan);
  if (run && run.table) {
    console.info(`autostartPlan: ${req.plan} -> ${req.dataset} başladı`);
    return true;
  }
  // startReplay's reason, shown again: with no scene loaded yet (a plan refused before its scene loads) its refresh()
  // put 'Önce bir sahne yükle.' in the status line
  return fail(note);
}
