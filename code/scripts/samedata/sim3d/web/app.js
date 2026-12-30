// app.js -- CMP 728 3D simulator page: three.js scene, BIM import dialog, storey states, vehicles, cameras, sensors,
// HUD and minimap.
//
// Data: scene packages of CONTRACT.md (built by bim_scene.py). Local frame: x, y plan, z up (metres). three.js is
// y-up, so a local point (x, y, z) is drawn at (x, z, -y). Pure logic lives in stages.js (state rules, formwork and
// rebar parts), vehicles.js (kinematics, collisions) and lidar.js (ray casting, beam patterns, IMU); models.js draws
// the vehicles, sensors.js holds the page side of the sensors and sensor_worker.js runs the LiDAR scans.

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { makeMaterials, instancedMaterials } from './materials.js';
import * as ST from './stages.js';
import * as VH from './vehicles.js';
import * as L from './lidar.js';
import * as SN from './sensors.js';
import { makeRobotModel, makeDroneModel, animateRobot, animateDrone } from './models.js';

// site clutter (clutter.js) is loaded on its own: the page works without it
let CL = null, topLevelDone = false;              // false if this module's top level threw (no WebGL 2, say)
const clutterState = { on: true, density: 1.5, failed: '' };      // its seed is drawSeeds.clutter
import('./clutter.js').then((m) => { CL = m; if (!topLevelDone) return; if (model) applyStates(); else renderClutterNote(); })
  .catch((e) => { clutterState.failed = String((e && e.message) || e); renderClutterNote(); });

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
const SEED = 20261129;
const HFOV_DEG = 89.0;                                  // the robot camera's horizontal field of view
const THIRD_VFOV_DEG = 55.0;                            // the 3rd-person view's vertical field of view
const ROLE_TR = { column: 'kolon', wall: 'perde', beam: 'kiriş', slab: 'döşeme', stair: 'merdiven', other: 'yapı elemanı' };
// state colours: a storey's state (the swatch in the storey panel) and a column's or wall's own state (the minimap).
// One state has one colour in both; a storey with its top open gets a lighter tint, a mixed storey a blend of its two;
// the whole storey in formwork (formwork_deck: slab formwork on props, 1 Dec 2026) has a blue of its own.
const STATE_COLOR = {
  storey: { concrete: '#a8a7a0', stripping: '#857bbb', formwork_cast: '#6250d6', concrete_open: '#d1cfc6',
    formwork_open: '#a99ff0', formwork_deck: '#3b82c4', erection: '#c1569b', starter_bars: '#e34948', empty: '#55544f' },
  element: { concrete: '#a8a7a0', formwork: '#6250d6', starter_bars: '#e34948', stripping_partial: '#857bbb',
    erection_partial: '#c1569b' },
};
const MIXED = ['stripping', 'erection'];                // storey states whose columns and walls each have their own
const DIRS = [0, 45, 90, 135, 180, 225, 270, 315];      // a mixed storey's front directions, degrees from +x
const DIR_ARROWS = ['→', '↗', '↑', '↖', '←', '↙', '↓', '↘'];   // as the minimap shows them (+x right, +y up)
// a storey set to stripping or erection starts half advanced, the front sweeping along +x (stages.assignMixed)
const mixedDefault = (k) => ({ share: 0.5, frontDir: 0, frontSeed: k + 1, halfShare: 0.15 });
const cap = (t) => t[0].toLocaleUpperCase('tr-TR') + t.slice(1);
const num = (x, d) => (Number(Number(x).toFixed(d)) + 0).toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d });
const deg = (r) => THREE.MathUtils.radToDeg(r);
let statusTimer = 0;
function setStatus(t, ms = 7000) {
  $('status').textContent = t || '';
  clearTimeout(statusTimer);
  if (t && ms > 0) statusTimer = setTimeout(() => { $('status').textContent = ''; }, ms);
}
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k in e) e[k] = v;
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c !== null && c !== undefined) e.append(c);
  return e;
}

// ------------------------------------------------------------------------------------------------ renderer
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: false });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;                  // drawn once per frame (composeFrame), not again for AO or insets
stage.prepend(renderer.domElement);

const scene3 = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 16 / 9, 0.05, 4000);
camera.rotation.order = 'YXZ';

const sky = new Sky();
sky.scale.setScalar(4000);
scene3.add(sky);
const skyU = sky.material.uniforms;
skyU.turbidity.value = 5.5; skyU.rayleigh.value = 1.4; skyU.mieCoefficient.value = 0.004; skyU.mieDirectionalG.value = 0.82;
const sun = new THREE.DirectionalLight(0xffffff, 3.0);
sun.castShadow = true;
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.03;
scene3.add(sun, sun.target);
const hemi = new THREE.HemisphereLight(0xf1efe9, 0x9a8b76, 0.6);        // sky / warm bounce from floors and soil
scene3.add(hemi);
scene3.fog = new THREE.FogExp2(0xd3dbe3, 0.0035);                       // a light haze over distance
const pmrem = new THREE.PMREMGenerator(renderer);
const envScene = new THREE.Scene(), envSky = new Sky();                 // one sky for the environment bakes
envSky.scale.setScalar(1000);
envScene.add(envSky);
let envRT = null;

let mats = null, imats = null;                          // created after the first paint (texture generation)
const sceneCenter = new THREE.Vector3(), sunDir = new THREE.Vector3();
let sceneRadius = 60;

// el and az in degrees; the sliders are the defaults (the data generator passes its draw's sun)
const sunApplied = { el: +$('sun-el').value, az: +$('sun-az').value };   // the sun as last applied (a refused change goes back to it)
function updateSun(el = +$('sun-el').value, az = +$('sun-az').value) {
  sunApplied.el = el; sunApplied.az = az;
  sunDir.setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - el), THREE.MathUtils.degToRad(az));
  skyU.sunPosition.value.copy(sunDir);
  const warm = THREE.MathUtils.clamp((20 - el) / 15, 0, 1);
  sun.color.setRGB(1, 1 - 0.18 * warm, 1 - 0.38 * warm);
  sun.intensity = 1.2 + 2.2 * THREE.MathUtils.clamp(Math.sin(THREE.MathUtils.degToRad(el)) * 1.4, 0, 1);
  sun.position.copy(sceneCenter).addScaledVector(sunDir, sceneRadius * 2 + 50);
  sun.target.position.copy(sceneCenter);
  const r = sceneRadius + 10;
  Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 1, far: sceneRadius * 4 + 120 });
  sun.shadow.camera.updateProjectionMatrix();
  if (envRT) envRT.dispose();
  for (const k of Object.keys(skyU)) {
    const v = skyU[k].value;
    envSky.material.uniforms[k].value = v && v.isVector3 ? v.clone() : v;
  }
  envRT = pmrem.fromScene(envScene, 0.04);
  scene3.environment = envRT.texture;
  scene3.environmentIntensity = 0.22;                   // indoors most light is bounced, not blue sky
  scene3.fog.color.copy(new THREE.Color().setHSL(0.58, 0.18, 0.55 + 0.25 * Math.sin(THREE.MathUtils.degToRad(el))));
}

// ground: soil around the building at the drone's collision ground, min(IFC 0 level, lowest floor_top) as in
// vehicles.js, drawn 5 cm lower so that it never fights with a floor slab's top in depth
let ground = null;
function makeGround(z) {
  if (ground) { scene3.remove(ground); ground.geometry.dispose(); }
  const size = 700;
  const g = new THREE.PlaneGeometry(size, size, 1, 1);
  const uv = g.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * size, uv.getY(i) * size);
  ground = new THREE.Mesh(g, mats.soil);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(sceneCenter.x, z - 0.05, sceneCenter.z);
  ground.receiveShadow = true;
  ground.userData.cls = SN.CLS.ground;
  scene3.add(ground);
}

// ------------------------------------------------------------------------------------------------ post-processing
// The scene renders into one 4x multisampled target; the AO blend and the output pass need no multisampling or depth.
const rtScene = new THREE.WebGLRenderTarget(16, 16, { samples: 4, type: THREE.HalfFloatType, resolveDepthBuffer: false });
const rtPost = new THREE.WebGLRenderTarget(16, 16, { type: THREE.HalfFloatType, depthBuffer: false });
const composer = new EffectComposer(renderer, rtPost);
composer.renderTarget2.dispose();
composer.renderTarget2 = rtScene;
composer.addPass(new RenderPass(scene3, camera));
// the ambient occlusion's parameters, shared with the data generator's own 1920 x 1080 pipeline (datagen_render.js)
const GTAO_PARAMS = Object.freeze({ blendIntensity: 1.0,
  ao: Object.freeze({ radius: 0.6, distanceExponent: 1.5, thickness: 1.0, scale: 1.0, samples: 16 }),
  pd: Object.freeze({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 4, rings: 2, samples: 16 }) });
const gtao = new GTAOPass(scene3, camera, 16, 16);
gtao.blendIntensity = GTAO_PARAMS.blendIntensity;
gtao.updateGtaoMaterial(GTAO_PARAMS.ao);
gtao.updatePdMaterial(GTAO_PARAMS.pd);
composer.addPass(gtao);
composer.addPass(new OutputPass());
function composeFrame() {
  composer.readBuffer = rtScene;                       // the passes swap buffers; start every frame the same way
  composer.writeBuffer = rtPost;
  renderer.shadowMap.needsUpdate = true;
  composer.render();
}

const QUALITY = {
  high: { ratio: Math.min(window.devicePixelRatio || 1, 2), shadow: 4096, ao: true },
  mid: { ratio: 1, shadow: 2048, ao: true },
  low: { ratio: 0.75, shadow: 1024, ao: false },
};
let quality = 'high';
function applyQuality() {
  const q = QUALITY[quality];
  renderer.setPixelRatio(q.ratio);
  composer.setPixelRatio(q.ratio);
  gtao.enabled = q.ao;
  if (sun.shadow.mapSize.x !== q.shadow) {
    sun.shadow.mapSize.set(q.shadow, q.shadow);
    if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; }
  }
  resize();
  syncSeg('seg-q', quality);
}

function applyFov() {
  if (camMode === 'third') camera.fov = THIRD_VFOV_DEG;
  else {
    const hf = THREE.MathUtils.degToRad(HFOV_DEG) / 2;
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(hf) / camera.aspect));
  }
  camera.updateProjectionMatrix();
}

function resize() {
  const w = Math.max(16, stage.clientWidth), hh = Math.max(16, stage.clientHeight);
  renderer.setSize(w, hh, false);
  composer.setSize(w, hh);
  camera.aspect = w / hh;
  applyFov();
}
new ResizeObserver(resize).observe(stage);

// ------------------------------------------------------------------------------------------------ scene state
let model = null;          // scene.json
let sceneId = null;
let buildingGroup = null;  // everything drawn from the model
let partsGroup = null;     // formwork and rebar of the current states
const groups = new Map();  // key -> {mesh}
const pickables = [];      // meshes the crosshair can hit: {mesh, pick(hit) -> element id}
let occluders = [];        // meshes that keep the 3rd-person camera out (building, panels, ground)
// requested: one stages.STOREY_STATES key per storey; mixed: per storey {share (0..1), frontDir (radians),
// frontSeed, halfShare} on a stripping or erection storey, else null; eff: applyStates' effective states
let requested = [], mixed = [], eff = null, world = null;
// the seeds of a scene draw: the formwork and bar details (stages.js sceneSeed), film or raw plywood, the clutter
const drawSeeds = { geometry: SEED, plywood: SEED, clutter: 1 };
// The extras of a replay draw (TWIN_DESIGN.md §7.4, §8.3; datagen_run.js drawForReplay). Every other draw leaves them
// empty, and the page then behaves as it did without them.
// - elementStates: [{id, state, open_faces, ...}], the states of single columns and walls, which go before their
//   storey's key (stages.overrideMap; applyStates puts the Map in eff.override).
// - keepOutPts: [{storey, x, y, r}], discs round a walk path: no shoring prop (propLayout) and no clutter item there.
// - fixedStorey: the camera storey of a fixed clutter layout (clutterState.fixed), else null.
// drawState() carries the two lists as digests ('<count>:<FNV-1a 32 of the canonical JSON, 8 hex digits>'), so the
// generator's identity check sees them without the lists being copied on every frame; applyDraw takes a list, or the
// digest of a list it was given before (appliedLists), which is how a saved draw state is put back.
let elementStates, keepOutPts, fixedStorey = null;   // the two lists are set to NO_LIST below
const FIXED_CLUTTER_ID0 = 20000;    // a fixed layout's first clutter id is model.elements.length + this, whatever the number of shoring props
const digestOfList = new WeakMap(), appliedLists = new Map();
function canonicalJson(v) {
  if (Array.isArray(v)) return '[' + v.map(canonicalJson).join(',') + ']';
  if (v && typeof v === 'object') return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + canonicalJson(v[k])).join(',') + '}';
  return JSON.stringify(v) ?? 'null';
}
function listDigest(list) {
  if (digestOfList.has(list)) return digestOfList.get(list);
  let hash = 0x811c9dc5;                                  // FNV-1a over the UTF-8 bytes
  for (const b of new TextEncoder().encode(canonicalJson(list))) { hash ^= b; hash = Math.imul(hash, 0x01000193); }
  const d = `${list.length}:${(hash >>> 0).toString(16).padStart(8, '0')}`;
  digestOfList.set(list, d);
  return d;
}
const NO_LIST = Object.freeze([]), NO_LIST_DIGEST = listDigest(NO_LIST);
elementStates = NO_LIST; keepOutPts = NO_LIST;
// a list of a scene draw: the array itself, the digest of one applied before, or nothing (the empty list)
function drawList(v, what) {
  if (v === undefined || v === null || v === NO_LIST_DIGEST) return NO_LIST;
  if (Array.isArray(v)) {
    if (!v.length) return NO_LIST;
    const d = listDigest(v);
    appliedLists.delete(d);
    appliedLists.set(d, v);
    while (appliedLists.size > 8) appliedLists.delete(appliedLists.keys().next().value);   // the oldest goes
    return v;
  }
  if (typeof v === 'string' && appliedLists.has(v)) return appliedLists.get(v);
  throw new Error(`Sahne çizimi uygulanamadı: ${what} listesi tanınmıyor.`);
}
let generating = false;     // the data generator is drawing: frame() leaves the pane's own composing and insets alone
// While the generator draws, the scene belongs to it: a control that rebuilds the scene (storey states, shares, fronts,
// sun, clutter, the preset, a scene load) would make a frame's image disagree with its labels and its recorded draw.
// Those handlers ask genLocked() first and do nothing when it says so. The generator's dialog is modal and stays open
// during a run (datagen.js), so this is the second guard; the generator's own ctx.applyDraw is not a handler.
const MSG_GEN_LOCK = 'Veri üretimi sürüyor: sahne ve ayarları değiştirilemez. Önce Veri üretimi penceresinde Duraklat.';
function genLocked() {
  if (!generating) return false;
  setStatus(MSG_GEN_LOCK);
  return true;
}
let vehicle = null, vehicleKind = 'ground', camMode = 'vehicle', groundStorey = 0;
const robotModel = makeRobotModel(), droneModel = makeDroneModel();

function groupKey(el) {
  if (el.role === 'column' || el.role === 'wall') return 'v:' + el.storey;
  if (el.role === 'beam') return 'b:' + el.storey;
  if (el.role === 'slab') return 's:' + el.storey;
  return 'o:' + el.storey;
}

function materialFor(key) {
  return { v: mats.concrete, b: mats.beam, s: mats.slab, o: mats.stair }[key[0]];
}

const bodyClass = (el) => (el.role === 'wall' ? SN.CLS.wall : SN.CLS.column);   // the label class of a 'v' body

// One merged mesh per storey and group (groupKey). userData.ranges: [first vertex, vertex count, element id] of each
// element, in buffer order; userData.tri2el: the element of each triangle (the crosshair's pick); the vertex
// attribute eid: the element id. Columns and walls also carry their label class per vertex (cls, the label camera)
// and per triangle (userData.triCls, the LiDAR soup). setVisibleElements draws a subset of a mesh's elements.
function buildGroups(f32) {
  const byKey = new Map();
  for (const el of model.elements) {
    if (!el.geom || el.geom[1] === 0) continue;
    const k = groupKey(el);
    if (!byKey.has(k)) byKey.set(k, []);
    byKey.get(k).push(el);
  }
  for (const [k, els] of byKey) {
    let n = 0;
    for (const el of els) n += el.geom[1];
    const data = new Float32Array(n * 8), eid = new Float32Array(n);
    const tri2el = new Int32Array(n / 3), ranges = [];
    const isV = k[0] === 'v';
    const triCls = isV ? new Uint8Array(n / 3) : null, clsAttr = isV ? new Float32Array(n) : null;
    let o = 0;
    for (const el of els) {
      const [v0, cnt] = el.geom;
      for (let i = 0; i < cnt; i++) {
        const s = (v0 + i) * 8, d = (o + i) * 8;
        data[d] = f32[s]; data[d + 1] = f32[s + 2]; data[d + 2] = -f32[s + 1];
        data[d + 3] = f32[s + 3]; data[d + 4] = f32[s + 5]; data[d + 5] = -f32[s + 4];
        data[d + 6] = f32[s + 6]; data[d + 7] = f32[s + 7];
      }
      ranges.push([o, cnt, el.id]);
      eid.fill(el.id, o, o + cnt);
      tri2el.fill(el.id, o / 3, (o + cnt) / 3);
      if (isV) {
        const c = bodyClass(el);
        triCls.fill(c, o / 3, (o + cnt) / 3);
        clsAttr.fill(c, o, o + cnt);
      }
      o += cnt;
    }
    const g = new THREE.BufferGeometry();
    const ib = new THREE.InterleavedBuffer(data, 8);
    g.setAttribute('position', new THREE.InterleavedBufferAttribute(ib, 3, 0));
    g.setAttribute('normal', new THREE.InterleavedBufferAttribute(ib, 3, 3));
    g.setAttribute('uv', new THREE.InterleavedBufferAttribute(ib, 2, 6));
    g.setAttribute('eid', new THREE.BufferAttribute(eid, 1));
    if (isV) g.setAttribute('cls', new THREE.BufferAttribute(clsAttr, 1));
    g.computeBoundingBox(); g.computeBoundingSphere();
    const mesh = new THREE.Mesh(g, materialFor(k));
    mesh.castShadow = true; mesh.receiveShadow = true;
    mesh.userData = { key: k, cls: { b: SN.CLS.beam, s: SN.CLS.slab, o: SN.CLS.stair }[k[0]], triCls, clsAttr: isV,
      ranges, tri2el };
    buildingGroup.add(mesh);
    groups.set(k, { mesh });
    pickables.push({ mesh, pick: (hit) => mesh.userData.tri2el[hit.faceIndex] });
  }
}

// Draws only the elements of a merged IFC mesh that keep(element) accepts, through an index over their triangles.
// The raycaster's faceIndex and sensors.buildSoup both count the triangles of the whole index (buildSoup ignores the
// draw range), so the index holds the kept triangles only and tri2el and triCls are rebuilt in its order: the
// crosshair, the LiDAR soup and the label and depth insets see the drawn bodies only. A mesh with none is hidden.
// The same elements as last time keep their index (no new buffer for the GPU when only the clutter changed, say).
function setVisibleElements(mesh, keep) {
  const ud = mesh.userData;
  const on = ud.ranges.map(([, , id]) => Boolean(keep(model.elements[id])));
  const shown = on.map(Number).join('');
  if (shown === ud.shown) return;
  ud.shown = shown;
  const tris =ud.ranges.reduce((t, [, cnt], i) => t + (on[i] ? cnt / 3 : 0), 0);
  const index = new Uint32Array(3 * tris), tri2el = new Int32Array(tris);
  const triCls = ud.triCls ? new Uint8Array(tris) : null;
  let t = 0;
  ud.ranges.forEach(([o, cnt, id], i) => {
    if (!on[i]) return;
    for (let j = 0; j < cnt; j++) index[3 * t + j] = o + j;
    tri2el.fill(id, t, t + cnt / 3);
    if (triCls) triCls.fill(bodyClass(model.elements[id]), t, t + cnt / 3);
    t += cnt / 3;
  });
  mesh.geometry.setIndex(new THREE.BufferAttribute(index, 1));
  ud.tri2el = tri2el;
  if (triCls) ud.triCls = triCls;
  mesh.visible = tris > 0;
}

async function loadScene(id) {
  if (genLocked()) throw new Error(MSG_GEN_LOCK);
  setStatus('Sahne yükleniyor…', 0);
  try {
    const sj = await fetch(`/scenes/${id}/scene.json`);
    if (!sj.ok) throw new Error('Sahne bulunamadı.');
    const sc = await sj.json();
    const gb = await fetch(`/scenes/${id}/geometry.bin`);
    if (!gb.ok) throw new Error('Sahnenin geometrisi okunamadı.');
    const buf = await gb.arrayBuffer();
    if (buf.byteLength % 32 !== 0) throw new Error('Sahnenin geometrisi eksik.');
    if (generating) throw new Error(MSG_GEN_LOCK);      // a generation began while the files were coming: keep its scene
    model = sc; sceneId = id;
    if (buildingGroup) { scene3.remove(buildingGroup); disposeTree(buildingGroup); }
    groups.clear(); pickables.length = 0;
    buildingGroup = new THREE.Group();
    scene3.add(buildingGroup);
    buildGroups(new Float32Array(buf));
    const b = sc.bounds;
    sceneCenter.set((b.min[0] + b.max[0]) / 2, (b.min[2] + b.max[2]) / 2, -(b.min[1] + b.max[1]) / 2);
    sceneRadius = Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]) / 2;
    makeGround(Math.min(0, Number(sc.storeys[0] && sc.storeys[0].floor_top) || 0));
    updateSun();
    requested = sc.storeys.map(() => 'concrete');
    mixed = [];
    elementStates = NO_LIST; keepOutPts = NO_LIST; fixedStorey = null; clutterState.fixed = false;   // a replay draw's extras belong to its scene
    groundStorey = sc.start.storey || 0;
    vehicle = null;
    applyStates();
    setStatus('');
    if (!placeVehicle(true) && vehicleKind === 'ground') {
      vehicleKind = 'drone';
      placeVehicle(true);
      setStatus('Bu sahnede kara aracının durabileceği döşeme yok; drone seçildi.', 0);
    }
    showModelInfo();
    try { localStorage.setItem('sim3d.scene', id); } catch (e) { /* storage may be blocked */ }
  } catch (e) {
    setStatus('Hata: ' + e.message, 0);
    throw e;
  }
}

function disposeTree(o) {
  o.traverse((c) => {
    if (c.isInstancedMesh) c.dispose();                 // frees the instance buffers
    if (c.geometry && c.geometry !== unitBox && c.geometry !== unitBar) c.geometry.dispose();
  });
}

// ------------------------------------------------------------------------------------------------ states
// Existence follows stages.elementExists, the same rule the collision world uses.
const elementExists = (el) => ST.elementExists(el, eff);
// the IFC body of a column or wall stands while it is concrete, and through a partial stripping (stages.js)
const BODY_STATES = ['concrete', 'stripping_partial'];
const bodyStands = (el) => BODY_STATES.includes(ST.stateOfElement(el, eff));

// The states of the new model (stages.js, DATAGEN_DESIGN.md §6-7): eff is resolveStoreys' output with the element
// states of the mixed storeys (eff.element, a Map of element id -> {state, openFaces}) and the draw's sceneSeed.
function applyStates() {
  if (!model) return;
  const n = model.storeys.length;
  // a mixed storey keeps its settings while it stays stripping or erection and gets the defaults when it becomes one;
  // a new array, so that an array handed in (a scene draw) is never changed
  mixed = model.storeys.map((_, k) => (MIXED.includes(requested[k]) ? (mixed[k] || mixedDefault(k)) : null));
  eff = { ...ST.resolveStoreys(model.storeys, requested, { mixed }), element: new Map(), sceneSeed: drawSeeds.geometry };
  for (let k = 0; k < n; k++) {
    if (!MIXED.includes(eff.state[k])) continue;
    const own = ST.assignMixed(model.elements, k, eff.state[k], { ...mixed[k], sceneSeed: drawSeeds.geometry });
    for (const [id, v] of own) eff.element.set(id, v);
  }
  // a replay draw's element states: they go before the storey keys on every storey (stages.stateOfElement, openFacesOf)
  if (elementStates.length) eff.override = ST.overrideMap(model.elements, elementStates, drawSeeds.geometry);
  for (const [k, g] of groups) {
    const s = +k.slice(2);
    if (k[0] === 'v') setVisibleElements(g.mesh, bodyStands);
    else if (k[0] === 'b') g.mesh.visible = ST.elementExists({ role: 'beam', storey: s }, eff);
    else if (k[0] === 's') g.mesh.visible = ST.elementExists({ role: 'slab', storey: s }, eff);
    else g.mesh.visible = s < n && ST.elementExists({ role: 'stair', storey: s }, eff);
  }
  buildParts();
  buildClutter();
  // clutter stands where it was placed, and so do the page's shoring props (on a formwork_deck storey
  // stages.elementExists lets nothing but the columns and walls stand, so the props are named here)
  const exists = Object.fromEntries(extraEls.filter((e) => e.prop || e.clutter).map((e) => [e.id, true]));
  for (const it of clutterItems) exists[it.id] = true;
  world = new VH.CollisionWorld(worldScene(), { ...eff, exists }, drawSeeds.geometry);
  occluders = [...groups.values()].map((g) => g.mesh).filter((m) => m.visible)
    .concat(partsGroup.children.filter((c) => !c.isInstancedMesh), ground ? [ground] : []);
  if (!vehicle || !vehicleFree()) placeVehicle(false);
  sensorsSceneChanged();
  renderStoreyPanel();
  drawMini();
}

const unitBox = new THREE.BoxGeometry(1, 1, 1);
const unitBar = new THREE.CylinderGeometry(0.5, 0.5, 1, 8, 1);
// The element id of every instance of an InstancedMesh, as the per-instance attribute 'ieid' (read by the instance
// pass of datagen_render.js; merged meshes carry the per-vertex 'eid'). An attribute belongs to the geometry, so every
// InstancedMesh is made on its own copy of unitBox or unitBar (disposeTree frees it with the mesh).
function setInstanceIds(im, ids) {
  im.geometry.setAttribute('ieid', new THREE.InstancedBufferAttribute(Float32Array.from(ids), 1));
}
function boxData(b, out) {
  // a box part with uv in metres (box projected), drawn in three coordinates
  const c = Math.cos(b.yaw), s = Math.sin(b.yaw);
  const hx = b.sx / 2, hy = b.sy / 2, hz = b.sz / 2;
  const P = (lx, ly, lz) => [b.cx + lx * c - ly * s, b.cy + lx * s + ly * c, b.cz + lz];
  const faces = [
    [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz], [c, s, 0]],
    [[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-c, -s, 0]],
    [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [-s, c, 0]],
    [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz], [s, -c, 0]],
    [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz], [0, 0, 1]],
    [[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz], [0, 0, -1]],
  ];
  for (const f of faces) {
    const q = f.slice(0, 4).map((p) => P(...p)), nrm = f[4];
    const ax = Math.abs(nrm[0]) > Math.abs(nrm[1]) ? (Math.abs(nrm[0]) > Math.abs(nrm[2]) ? 0 : 2) : (Math.abs(nrm[1]) > Math.abs(nrm[2]) ? 1 : 2);
    const uvOf = (p) => ax === 0 ? [p[1], p[2]] : ax === 1 ? [p[0], p[2]] : [p[0], p[1]];
    for (const idx of [0, 1, 2, 0, 2, 3]) {
      const p = q[idx], uv = uvOf(p);
      out.push(p[0], p[2], -p[1], nrm[0], nrm[2], -nrm[1], uv[0], uv[1]);
    }
  }
}

// A plate of the ceiling formwork (stages.ceilingFormwork: {ring, holes, z0, z1}) as triangles in boxData's layout:
// the ring with its holes as a top and a bottom cap, and a strip along every edge of the ring and of the holes.
// Normals face out; uv in metres (caps: the plan x, y; strips: the length along the ring, z), as the panels.
function plateData(p, out) {
  const clean = (ring) => {
    const pts = [];
    for (const q of Array.isArray(ring) ? ring : []) {
      const x = Number(q && q[0]), y = Number(q && q[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const last = pts[pts.length - 1];
      if (last && Math.hypot(last.x - x, last.y - y) < 1e-9) continue;
      pts.push(new THREE.Vector2(x, y));
    }
    if (pts.length > 1 && pts[0].distanceTo(pts[pts.length - 1]) < 1e-9) pts.pop();    // a closed ring: drop the repeat
    return pts;
  };
  const outer = clean(p.ring);
  if (outer.length < 3 || !(p.z1 > p.z0)) return;
  if (THREE.ShapeUtils.isClockWise(outer)) outer.reverse();                             // the ring counter-clockwise,
  const holes = (Array.isArray(p.holes) ? p.holes : []).map(clean).filter((hl) => hl.length >= 3);
  for (const hl of holes) if (!THREE.ShapeUtils.isClockWise(hl)) hl.reverse();          // the holes clockwise
  const all = outer.concat(...holes);
  const V = (x, y, z, nx, ny, nz, u, v) => out.push(x, z, -y, nx, nz, -ny, u, v);
  for (const tri of THREE.ShapeUtils.triangulateShape(outer, holes)) {
    const a = all[tri[0]];
    let b = all[tri[1]], c = all[tri[2]];
    const area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (Math.abs(area2) < 1e-12) continue;
    if (area2 < 0) [b, c] = [c, b];                                                     // counter-clockwise from above
    for (const q of [a, b, c]) V(q.x, q.y, p.z1, 0, 0, 1, q.x, q.y);
    for (const q of [a, c, b]) V(q.x, q.y, p.z0, 0, 0, -1, q.x, q.y);
  }
  for (const ring of [outer, ...holes]) {
    let s = 0;
    for (let i = 0; i < ring.length; i++) {
      const a = ring[i], b = ring[(i + 1) % ring.length], len = a.distanceTo(b);
      const nx = (b.y - a.y) / len, ny = -(b.x - a.x) / len;                            // away from the plywood
      const quad = [[a, p.z0, s], [b, p.z0, s + len], [b, p.z1, s + len], [a, p.z1, s]];
      for (const j of [0, 1, 2, 0, 2, 3]) V(quad[j][0].x, quad[j][0].y, quad[j][1], nx, ny, 0, quad[j][2], quad[j][1]);
      s += len;
    }
  }
}

function meshFromData(arr, material) {
  const data = new Float32Array(arr);
  const g = new THREE.BufferGeometry();
  const ib = new THREE.InterleavedBuffer(data, 8);
  g.setAttribute('position', new THREE.InterleavedBufferAttribute(ib, 3, 0));
  g.setAttribute('normal', new THREE.InterleavedBufferAttribute(ib, 3, 3));
  g.setAttribute('uv', new THREE.InterleavedBufferAttribute(ib, 2, 6));
  g.computeBoundingBox(); g.computeBoundingSphere();
  const m = new THREE.Mesh(g, material);
  m.castShadow = true; m.receiveShadow = true;
  return m;
}

const CLAMP_COLORS = [0x37383c, 0x7a3324, 0x9c9fa3, 0xd1a91f, 0x2b4f99];
const PROP_COLORS = [0x1f4d9e, 0xb3241c, 0x9ea3a8, 0xdbb21f];
let extraEls = [];
function buildParts() {
  if (partsGroup) { scene3.remove(partsGroup); disposeTree(partsGroup); }
  partsGroup = new THREE.Group();
  scene3.add(partsGroup);
  for (let i = pickables.length - 1; i >= 0; i--) if (pickables[i].part) pickables.splice(i, 1);
  const film = [], raw = [], kick = [], filmEl = [], rawEl = [], kickEl = [];
  const inst = { soldier: [], clamp: [], tie: [] }, bars = [];
  const n = model.storeys.length;
  for (const el of model.elements) {
    if (el.role !== 'column' && el.role !== 'wall') continue;
    const k = el.storey;
    if (k >= n) continue;
    const st = ST.stateOfElement(el, eff);              // its own state on a mixed storey, else its storey's
    if (st === null) continue;
    // the slab above stands, cast or as its formwork (a formwork_deck storey): the forms then run up to z1
    const hasAbove = ST.ceilingAbove(eff, k);
    if (st === 'concrete' && hasAbove) continue;
    const p = ST.verticalParts(el, model.storeys[k], st, hasAbove, drawSeeds.geometry, { openFaces: ST.openFacesOf(el, eff) });
    if (!p) continue;
    const useFilm = ST.mulberry32(ST.seedFor(drawSeeds.plywood, el.id))() < 0.6;   // film-faced 60 %, else raw
    for (const b of p.boxes || []) {
      if (b.part === 'panel') { const before = (useFilm ? film : raw).length / 8; boxData(b, useFilm ? film : raw); (useFilm ? filmEl : rawEl).push([before / 3, 12, el.id]); }
      else if (b.part === 'kicker') { const before = kick.length / 8; boxData(b, kick); kickEl.push([before / 3, 12, el.id]); }
      else if (inst[b.part]) inst[b.part].push([b, el.id]);
    }
    for (const r of p.bars || []) bars.push([r, el.id]);
  }
  // The ceiling of a storey that is all in formwork (stages.SHORING_STATES: formwork_deck, the user's confirmation of
  // 1 Dec 2026): plywood where the slabs and beams of the storey above will be, no concrete and no slab rebar
  // (stages.ceilingFormwork). Each part carries the id of its slab or beam (the pick, the instance pass) and the
  // label class panel; film-faced or raw plywood by the same per-element draw as the column panels.
  // Its own meshes and materials (mats.deckFilm, mats.deckRaw), with no depth offset in any pass (userData.flat):
  // pushed back like the column panels it let the props' head plates show through its top seen from above.
  const deckFilm = [], deckRaw = [], deckFilmEl = [], deckRawEl = [];
  for (let k = 0; k < n; k++) {
    if (!ST.SHORING_STATES.includes(eff.state[k])) continue;
    const deck = ST.ceilingFormwork(model.elements, model.storeys, k, eff);
    const put = (id, write) => {
      const useFilm = ST.mulberry32(ST.seedFor(drawSeeds.plywood, id))() < 0.6;
      const arr = useFilm ? deckFilm : deckRaw, before = arr.length / 8;
      write(arr);
      const tris = (arr.length / 8 - before) / 3;
      if (tris > 0) (useFilm ? deckFilmEl : deckRawEl).push([before / 3, tris, id]);
    };
    for (const b of deck.boxes) put(b.id, (arr) => boxData(b, arr));
    for (const pl of deck.plates) put(pl.id, (arr) => plateData(pl, arr));
  }
  const addMerged = (arr, ranges, material, cls, flat = false) => {
    if (!arr.length) return;
    const m = meshFromData(arr, material);
    m.userData.cls = cls;
    if (flat) m.userData.flat = true;     // no depth offset in the label and id passes either (datagen_render, the inset)
    // the element of each triangle (the pick) and of each vertex ('eid', as buildGroups' meshes: the instance pass)
    const tri2el = new Int32Array(arr.length / 24), eid = new Float32Array(arr.length / 8);
    for (const [t0, cnt, id] of ranges) { tri2el.fill(id, t0, t0 + cnt); eid.fill(id, 3 * t0, 3 * (t0 + cnt)); }
    m.geometry.setAttribute('eid', new THREE.BufferAttribute(eid, 1));
    partsGroup.add(m);
    pickables.push({ mesh: m, part: true, pick: (hit) => tri2el[hit.faceIndex] });
  };
  addMerged(film, filmEl, mats.plywoodFilm, SN.CLS.panel);
  addMerged(raw, rawEl, mats.plywoodRaw, SN.CLS.panel);
  addMerged(deckFilm, deckFilmEl, mats.deckFilm, SN.CLS.panel, true);
  addMerged(deckRaw, deckRawEl, mats.deckRaw, SN.CLS.panel, true);
  addMerged(kick, kickEl, mats.kicker, SN.CLS.kicker);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), scl = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  const addInst = (list, geo, material, setM, colors, cls) => {
    if (!list.length) return;
    const im = new THREE.InstancedMesh(geo.clone(), material, list.length);
    const ids = new Int32Array(list.length);
    list.forEach(([item, id], i) => {
      setM(item);
      im.setMatrixAt(i, m4.compose(pos, q, scl));
      ids[i] = id;
      if (colors) {
        const hsh = (Math.imul(id + 1, 2654435761) ^ Math.imul(i + 1, 40503)) >>> 0;   // stable, well mixed
        im.setColorAt(i, new THREE.Color(colors[hsh % colors.length]));
      }
    });
    setInstanceIds(im, ids);
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    im.computeBoundingSphere();
    im.castShadow = true; im.receiveShadow = true;
    im.userData.cls = cls;
    partsGroup.add(im);
    pickables.push({ mesh: im, part: true, pick: (hit) => ids[hit.instanceId] });
  };
  const boxM = (b) => { pos.set(b.cx, b.cz, -b.cy); q.setFromAxisAngle(up, b.yaw); scl.set(b.sx, b.sz, b.sy); };
  addInst(inst.soldier, unitBox, imats.timber, boxM, null, SN.CLS.formwork);
  addInst(inst.clamp, unitBox, imats.steel, boxM, CLAMP_COLORS, SN.CLS.formwork);
  addInst(inst.tie, unitBox, imats.rebar, boxM, null, SN.CLS.rebar);
  addInst(bars, unitBar, imats.rebarBar, (r) => { pos.set(r.x, (r.z0 + r.z1) / 2, -r.y); q.identity(); scl.set(r.size, r.z1 - r.z0, r.size); }, null, SN.CLS.rebar);
  // shoring props on the stages.SHORING_STATES storeys: the formwork_deck ones (the whole storey in formwork), the
  // one stage where the props stand, since the user's confirmation of 1 Dec 2026. The props hold the slab formwork
  // drawn above, so no storey under a cast slab has them, whatever its columns' state (until that day stripping and
  // formwork_cast storeys had them). Their tops stay at the slab's or beam's z0: the head plates end 5 mm inside the
  // plywood, whose top face lies 5 mm above z0 (stages.js DECK.lift), and show 8 mm under it.
  extraEls = [];
  const props = [];
  for (let k = 0; k < n; k++) if (ST.SHORING_STATES.includes(eff.state[k])) for (const p of propLayout(k)) props.push([p, k]);
  props.forEach(([p, k], i) => {
    extraEls.push({ id: model.elements.length + i, role: 'other', prop: true, storey: k, z0: p.z0, z1: p.z1, geom: [0, 0],
      obb: { cx: p.x, cy: p.y, ux: 1, uy: 0, a: 0.08, b: 0.08 }, footprint: null, holes: null });
  });
  const outer = props.map(([p], i) => [{ ...p, h: Math.min(1.75, p.z1 - p.z0 - 0.35) }, model.elements.length + i]);
  addInst(outer, unitBar, imats.steelBar, (p) => { pos.set(p.x, p.z0 + p.h / 2, -p.y); q.identity(); scl.set(0.06, p.h, 0.06); }, PROP_COLORS, SN.CLS.prop);
  addInst(outer, unitBar, imats.steelBar, (p) => { const hh = p.z1 - p.z0 - p.h - 0.02; pos.set(p.x, p.z0 + p.h + hh / 2, -p.y); q.identity(); scl.set(0.048, hh, 0.048); }, [0xc4c8cc], SN.CLS.prop);
  addInst(outer, unitBox, imats.steel, (p) => { pos.set(p.x, p.z0 + 0.006, -p.y); q.identity(); scl.set(0.15, 0.012, 0.15); }, [0x8a8f94], SN.CLS.prop);
  addInst(outer, unitBox, imats.steel, (p) => { pos.set(p.x, p.z1 - 0.012, -p.y); q.identity(); scl.set(0.16, 0.024, 0.16); }, [0x8a8f94], SN.CLS.prop);
}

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

// props on a 1.2 m grid over the storey's floor: inside the slab, 0.3 m from its edges and holes, 0.35 m clear of
// columns, walls and stairs, and only where a slab of the storey above covers the point; a prop under a beam stops
// at the beam's underside, elsewhere at the underside of the slab right above it. A replay draw's keep-out discs of
// the storey (keepOutPts: the walk path) get no prop: a cell within a disc's radius of its centre is left out.
function propLayout(k) {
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

function worldScene() {
  return extraEls.length ? { ...model, elements: model.elements.concat(extraEls) } : model;
}

// ------------------------------------------------------------------------------------------------ site clutter
let clutterGroup = null, clutterItems = [];
const CLUTTER_CLS = () => ({ prop: SN.CLS.prop, material: SN.CLS.material, worker: SN.CLS.worker });
const PROP_PARTS = 5;          // the parts of one prop of a prop field (clutter.js propParts: plate, tube, collar, tube, plate)
const clutterMats = new Map();
function clutterMaterial(mat, cylinder) {
  if (mat === 'timber') return imats.timber;
  if (mat === 'plywood_film') return imats.plywoodFilm;
  if (mat === 'plywood_raw') return imats.plywoodRaw;
  if (mat.startsWith('steel_')) return cylinder ? imats.steelBar : imats.steel;      // coloured per instance
  if (mat === 'rebar') return cylinder ? imats.rebarBar : imats.rebar;
  if (!clutterMats.has(mat)) {
    const hex = (CL && CL.MAT_COLORS && CL.MAT_COLORS[mat]) || '#8a8a86';
    const shiny = /helmet|plastic|vest/.test(mat);
    clutterMats.set(mat, new THREE.MeshStandardMaterial({ color: new THREE.Color(hex), roughness: shiny ? 0.55 : 0.88, metalness: 0 }));
  }
  return clutterMats.get(mat);
}

// The fixed clutter layout of a replay draw (TWIN_DESIGN.md §7.4): one layout per floor, the same in every frame of
// the floor's twin and of its mixed set, so nothing in it may depend on the states.
// - Only on the camera storey (cs), never a prop field.
// - The effective states it is laid out under are 'every storey concrete': the floor exists, every slab, beam and stair
//   is an obstacle, and the item heights are capped under the slab above, whether that slab is cast in the frame or not.
// - Each column and wall counts as its largest envelope, stages.obstacleOf(el, storey, 'formwork', true, seed): the
//   formwork-grown prism up to its z1 (handed over as a plain 'other' element, which keeps its prism as it is).
// - Every cell of the storey's shoring grid (propLayout) counts as a prop, standing in the frame or not.
// - Ids start at model.elements.length + FIXED_CLUTTER_ID0, so the number of shoring props does not shift them.
// - Kept free: the scene's start point and the draw's keep-out discs; never the pane's vehicle.
// The result is kept for the same scene, storey, seeds, density and discs (one entry).
let fixedClutter = { key: '', items: null };
function fixedClutterItems(cs) {
  const key = [sceneId, cs, drawSeeds.clutter, drawSeeds.geometry, clutterState.density, listDigest(keepOutPts)].join('|');
  if (fixedClutter.key === key) return fixedClutter.items;
  const n = model.storeys.length, els = [];
  for (const el of model.elements) {
    if (!ST.isVertical(el) || el.storey >= n) { els.push(el); continue; }
    const ob = ST.obstacleOf(el, model.storeys[el.storey], 'formwork', true, drawSeeds.geometry);
    if (ob) els.push({ id: el.id, role: 'other', storey: el.storey, z0: ob.z0, z1: ob.z1, geom: [0, 0], obb: ob.obb, footprint: null, holes: null });
  }
  propLayout(cs).forEach((p, i) => {
    els.push({ id: model.elements.length + i, role: 'other', prop: true, storey: cs, z0: p.z0, z1: p.z1, geom: [0, 0],
      obb: { cx: p.x, cy: p.y, ux: 1, uy: 0, a: 0.08, b: 0.08 }, footprint: null, holes: null });
  });
  const all = { ...ST.resolveStoreys(model.storeys, model.storeys.map(() => 'concrete'), { mixed: [] }), element: new Map(), sceneSeed: drawSeeds.geometry };
  const keepOut = [{ storey: model.start.storey || 0, x: model.start.x, y: model.start.y, r: 1.2 }, ...keepOutPts];
  const out = CL.clutterLayout({ ...model, elements: els }, all, { seed: drawSeeds.clutter, sceneSeed: drawSeeds.geometry,
    density: clutterState.density, firstId: model.elements.length + FIXED_CLUTTER_ID0, keepOut,
    kinds: CL.CLUTTER_KINDS.filter((kind) => kind !== 'prop_field'), excludeKinds: ['prop_field'], onlyStoreys: [cs] });
  const items = out.items || [];
  if (items.some((it) => it.storey !== cs || it.kind === 'prop_field')) throw new Error('sabit yerleşim kamera katının dışına taştı (clutter.js onlyStoreys / excludeKinds yok)');
  fixedClutter = { key, items };
  return items;
}

function buildClutter() {
  if (clutterGroup) { scene3.remove(clutterGroup); disposeTree(clutterGroup); clutterGroup = null; }
  for (let i = pickables.length - 1; i >= 0; i--) if (pickables[i].clutter) pickables.splice(i, 1);
  clutterItems = [];
  // the clutter off (the box, or a draw of a run without site content, 13 Dec 2026): nothing is laid out, so an
  // earlier layout's failure is gone (datagen.js stops a run on it); clutter.js's failure to load (CL null) stays
  if (CL && !clutterState.on) clutterState.failed = '';
  if (!CL || !clutterState.on || !model || !eff) { renderClutterNote(); return; }
  const n = model.storeys.length, skip = [];
  for (let k = 0; k < n; k++) if (ST.SHORING_STATES.includes(eff.state[k])) skip.push(k);   // the page's own props
  // the page's props stand (extraEls holds only those here); stages.elementExists would not let them on a
  // formwork_deck storey, and clutter.js then would leave the storey out ('shoring_not_in_scene')
  const effC = extraEls.length ? { ...eff, exists: Object.fromEntries(extraEls.map((e) => [e.id, true])) } : eff;
  const keepOut = [{ storey: model.start.storey || 0, x: model.start.x, y: model.start.y, r: 1.2 }];
  // not while generating data: the layout must not depend on where the pane's vehicle stands (determinism)
  if (vehicle && !generating) keepOut.push({ storey: currentStoreyIndex(), x: vehicle.x, y: vehicle.y, r: 0.9 });
  const fixed = clutterState.fixed && Number.isInteger(fixedStorey) && fixedStorey >= 0 && fixedStorey < n;
  let out;
  try {
    if (fixed) {
      if (extraEls.length >= FIXED_CLUTTER_ID0) throw new Error('çok fazla dikme: sabit yerleşimin kimlikleri çakışır');
      out = { items: fixedClutterItems(fixedStorey) };       // a replay draw: state-independent (see above)
    } else {
      // worldScene(): the scene with the page's shoring props (extraEls holds only those here), so clutter fits round them
      out = CL.clutterLayout(worldScene(), effC, { seed: drawSeeds.clutter, sceneSeed: drawSeeds.geometry, density: clutterState.density,
        firstId: model.elements.length + extraEls.length, keepOut, skipPropStoreys: skip });
    }
  } catch (e) {
    clutterState.failed = String((e && e.message) || e);
    renderClutterNote();
    return;
  }
  clutterState.failed = '';
  clutterItems = out.items || [];
  for (const it of clutterItems) {
    extraEls.push({ id: it.id, role: 'other', clutter: true, kind: it.kind, subkind: it.subkind, storey: it.storey,
      z0: it.z0, z1: it.z1, geom: [0, 0], obb: it.obb, footprint: null, holes: null });
  }
  clutterGroup = new THREE.Group();
  scene3.add(clutterGroup);
  // instance ids ('ieid'): an item's parts carry its id, except a prop field's: each of its props (PROP_PARTS parts in
  // order, clutter.js propParts) gets its own id, after every clutter item's, in item order (it.propIds; the field's
  // id is their group). The collision world (extraEls) and the pick read-out keep the item ids.
  let nextId = model.elements.length + extraEls.length;                   // the first id after the clutter items'
  for (const it of clutterItems) {
    if (it.kind === 'prop_field') it.propIds = Array.from({ length: Math.ceil((it.parts || []).length / PROP_PARTS) }, () => nextId++);
  }
  const byKey = new Map(), clsOf = CLUTTER_CLS();
  for (const it of clutterItems) {
    (it.parts || []).forEach((p, pi) => {
      const geo = p.shape === 'box' ? 'box' : (p.axis === 'u' ? 'cylu' : 'cylz');
      const key = geo + '|' + p.mat + '|' + it.cls;
      if (!byKey.has(key)) byKey.set(key, []);
      byKey.get(key).push([p, it.id, it.propIds ? it.propIds[Math.floor(pi / PROP_PARTS)] : it.id]);
    });
  }
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), scl = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0), qz = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2);
  const col = new THREE.Color();
  for (const [key, list] of byKey) {
    const [geo, mat, cls] = key.split('|');
    const im = new THREE.InstancedMesh((geo === 'box' ? unitBox : unitBar).clone(), clutterMaterial(mat, geo !== 'box'), list.length);
    const ids = new Int32Array(list.length);
    list.forEach(([p, id], i) => {
      pos.set(p.cx, p.cz, -p.cy);
      if (geo === 'cylu') { q.setFromAxisAngle(up, p.yaw || 0).multiply(qz); scl.set(p.sz, p.sx, p.sy); }   // lying along yaw
      else { q.setFromAxisAngle(up, p.yaw || 0); scl.set(p.sx, p.sz, p.sy); }
      im.setMatrixAt(i, m4.compose(pos, q, scl));
      ids[i] = id;
      if (mat.startsWith('steel_')) im.setColorAt(i, col.set((CL.MAT_COLORS && CL.MAT_COLORS[mat]) || '#9ea3a8'));
    });
    setInstanceIds(im, list.map(([, , iid]) => iid));
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    im.computeBoundingSphere();
    im.castShadow = true; im.receiveShadow = true;
    im.userData.cls = clsOf[cls] ?? SN.CLS.material;
    clutterGroup.add(im);
    pickables.push({ mesh: im, clutter: true, part: true, pick: (hit) => ids[hit.instanceId] });
  }
  renderClutterNote();
}

function renderClutterNote() {
  const el = $('clutternote');
  if (!el) return;
  if (clutterState.failed) { el.textContent = 'Şantiye nesneleri yüklenemedi: ' + clutterState.failed; return; }
  if (!CL) { el.textContent = 'Şantiye nesneleri yükleniyor…'; return; }
  if (!clutterState.on) { el.textContent = 'Kapalı.'; return; }
  if (!model) { el.textContent = ''; return; }
  const counts = new Map();
  for (const it of clutterItems) counts.set(it.kind, (counts.get(it.kind) || 0) + 1);
  const parts = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([k, c]) => `${c} ${(CL.KIND_TR && CL.KIND_TR[k]) || k}`);
  el.textContent = clutterItems.length ? `Bu sahnede ${clutterItems.length} nesne: ${parts.join(', ')}. Araçlar bunlara çarpar; LiDAR ve etiket kamerası da onları görür.` : 'Bu durumda yerleştirilecek boş döşeme yok.';
}

// ------------------------------------------------------------------------------------------------ vehicles
function vehicleFree() {
  if (!vehicle || !world) return true;
  if (vehicle instanceof VH.GroundVehicle) return world.groundFree(vehicle.x, vehicle.y, vehicle.storey, VH.GROUND.radius);
  return world.sphereFree(vehicle.x, vehicle.y, vehicle.z, VH.DRONE.radius);
}

function findFree(x0, y0, test) {
  if (test(x0, y0)) return [x0, y0];
  for (let r = 0.25; r <= 30; r += 0.25) {
    for (let k = 0; k < 32; k++) {
      const a = (k / 32) * Math.PI * 2, x = x0 + r * Math.cos(a), y = y0 + r * Math.sin(a);
      if (test(x, y)) return [x, y];
    }
  }
  return null;
}

// a drone near (x, y, z): the free point nearest in 3D, within 30 m across and 1.2 m up or down, never on the
// other side of an existing slab (rings of 32 points every 0.25 m, heights every 0.2 m)
const DRONE_CANDS = (() => {
  const c = [];
  for (const dz of [0, -0.2, 0.2, -0.4, 0.4, -0.6, 0.6, -0.8, 0.8, -1.0, 1.0, -1.2, 1.2]) {
    c.push([0, dz]);
    for (let r = 0.25; r <= 30 + 1e-9; r += 0.25) c.push([r, dz]);
  }
  return c.sort((p, q) => Math.hypot(p[0], p[1]) - Math.hypot(q[0], q[1]));   // stable: same height first, then down
})();
function droneSpot(x, y, z) {
  const R = VH.DRONE.radius;
  if (world.sphereFree(x, y, z, R)) return [x, y, z];
  const slabs = model.elements.filter((e) => e.role === 'slab' && e.footprint && elementExists(e));
  const crosses = (px, py, pz) => slabs.some((f) => {
    const zm = (f.z0 + f.z1) / 2;
    return (z - zm) * (pz - zm) < 0 && inSlab(px, py, f);
  });
  for (const [r, dz] of DRONE_CANDS) {
    for (let k = 0; k < (r ? 32 : 1); k++) {
      const a = (k / 32) * Math.PI * 2, px = x + r * Math.cos(a), py = y + r * Math.sin(a), pz = z + dz;
      if (world.sphereFree(px, py, pz, R) && !crosses(px, py, pz)) return [px, py, pz];
    }
  }
  return null;
}

function setVehicle(next) {
  scene3.remove(robotModel, droneModel);
  vehicle = next;
  scene3.add(vehicleKind === 'ground' ? robotModel : droneModel);
  odo.reset(vehicle.x, vehicle.y, vehicleKind === 'ground' ? vehicle.psi : vehicle.yaw);
  imuState.prev = null;
  thirdInit = false;
  lastV.set(0, 0, 0);
  clearLive();
}

// Places the vehicle of vehicleKind: at the scene's start (reset), else where the previous vehicle was (a ground
// vehicle taken from a flying drone goes to the storey the drone is in). On failure the previous vehicle stays.
function placeVehicle(reset) {
  if (!model || !world) return false;
  const s = model.start, prev = vehicle, n = model.storeys.length;
  const x0 = reset || !prev ? s.x : prev.x, y0 = reset || !prev ? s.y : prev.y;
  const psi = reset || !prev ? s.psi : (prev.psi ?? prev.yaw ?? s.psi);
  let next = null;
  if (vehicleKind === 'ground') {
    if (prev && !reset && prev instanceof VH.Drone) groundStorey = currentStoreyIndex();
    const order = [];                                   // down from the storey; on a reset also up from it
    for (let k = Math.min(groundStorey, n - 1); k >= 0; k--) order.push(k);
    if (reset) for (let k = Math.min(groundStorey, n - 1) + 1; k < n; k++) order.push(k);
    for (const k of order) {
      if (next) break;
      if (!world.floorExists(k)) continue;
      const spot = findFree(x0, y0, (x, y) => world.groundFree(x, y, k, VH.GROUND.radius));
      if (spot) { groundStorey = k; next = new VH.GroundVehicle({ x: spot[0], y: spot[1], psi }, k); }
    }
    if (!next) setStatus('Kara aracının durabileceği bir döşeme yok.');
  } else {
    let z0 = world.floorTop(Math.min(groundStorey, n - 1)) + 1.4;
    if (prev && !reset) z0 = prev instanceof VH.Drone ? prev.z : world.floorTop(prev.storey) + 1.4;
    const spot = droneSpot(x0, y0, z0) || [x0, y0, z0];
    next = new VH.Drone({ x: spot[0], y: spot[1], z: spot[2], yaw: psi });
  }
  if (!next) {
    if (prev) vehicleKind = prev instanceof VH.Drone ? 'drone' : 'ground';
    renderVehiclePanel();
    return false;
  }
  setVehicle(next);
  renderVehiclePanel();
  return true;
}

// a new vehicle of vehicleKind on groundStorey near (x, y); false (and the current vehicle unchanged) if none fits
function placeVehicleAt(x, y, psi) {
  if (vehicleKind === 'ground') {
    const spot = findFree(x, y, (a, b) => world.groundFree(a, b, groundStorey, VH.GROUND.radius));
    if (!spot) { setStatus('Bu katta kara aracının durabileceği yer yok.'); return false; }
    setVehicle(new VH.GroundVehicle({ x: spot[0], y: spot[1], psi }, groundStorey));
  } else {
    const z0 = world.floorTop(groundStorey) + 1.4;
    const spot = droneSpot(x, y, z0) || [x, y, z0];
    setVehicle(new VH.Drone({ x: spot[0], y: spot[1], z: spot[2], yaw: psi }));
  }
  renderVehiclePanel();
  return true;
}

// ------------------------------------------------------------------------------------------------ input
const keyState = new Set();
const KEYS_GROUND = { KeyW: 'fwd', ArrowUp: 'fwd', KeyS: 'back', ArrowDown: 'back', KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right', KeyR: 'up', KeyF: 'down' };
const KEYS_DRONE = { KeyW: 'fwd', ArrowUp: 'fwd', KeyS: 'back', ArrowDown: 'back', KeyA: 'left', KeyD: 'right', KeyQ: 'yawLeft', ArrowLeft: 'yawLeft', KeyE: 'yawRight', ArrowRight: 'yawRight', Space: 'up', ShiftLeft: 'down', ShiftRight: 'down', KeyC: 'down', KeyR: 'gimbalUp', KeyF: 'gimbalDown' };
const NATIVE_KEYS = /^(Arrow|Space$|Enter$|Tab$|Home$|End$|Page)/;
function keyIgnored(ev) {
  const t = ev.target;
  if (!t || !t.tagName) return false;
  if (t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable) return true;
  if (t.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button'].includes(t.type)) return true;
  // a focused slider, checkbox or button keeps its own keys (arrows, space); letters still drive
  if ((t.tagName === 'INPUT' || t.tagName === 'BUTTON') && NATIVE_KEYS.test(ev.code)) return true;
  return false;
}
window.addEventListener('keydown', (ev) => {
  if ($('dlg').open || $('dlg-gen').open || ev.ctrlKey || ev.metaKey || ev.altKey || keyIgnored(ev)) return;
  const a = (vehicleKind === 'ground' ? KEYS_GROUND : KEYS_DRONE)[ev.code];
  if (!a) return;
  ev.preventDefault();
  keyState.add(a);
});
window.addEventListener('keyup', (ev) => {
  const a = (vehicleKind === 'ground' ? KEYS_GROUND : KEYS_DRONE)[ev.code];
  if (a) { if (!keyIgnored(ev)) ev.preventDefault(); keyState.delete(a); }
});
window.addEventListener('blur', () => keyState.clear());
stage.addEventListener('click', () => stage.focus({ preventScroll: true }));

function keysObj() { const k = {}; for (const a of keyState) k[a] = true; return k; }

// 3rd-person orbit: drag turns the view around the vehicle, the wheel zooms, a double click goes back behind it
const ORBIT0 = { yaw: 0, pitch: 0.36, dist: 4.2 };
const orbit = { ...ORBIT0 };
let dragging = null, thirdInit = false;
stage.addEventListener('pointerdown', (ev) => {
  if (camMode !== 'third' || ev.button !== 0 || ev.target === $('mini')) return;
  dragging = { id: ev.pointerId, x: ev.clientX, y: ev.clientY };
  stage.setPointerCapture(ev.pointerId);
});
stage.addEventListener('pointermove', (ev) => {
  if (!dragging || ev.pointerId !== dragging.id) return;
  orbit.yaw -= (ev.clientX - dragging.x) * 0.006;
  orbit.pitch = THREE.MathUtils.clamp(orbit.pitch + (ev.clientY - dragging.y) * 0.005, -0.3, 1.45);
  dragging.x = ev.clientX; dragging.y = ev.clientY;
});
const endDrag = (ev) => { if (dragging && ev.pointerId === dragging.id) dragging = null; };
stage.addEventListener('pointerup', endDrag);
stage.addEventListener('pointercancel', endDrag);
stage.addEventListener('wheel', (ev) => {
  if (camMode !== 'third') return;
  ev.preventDefault();
  orbit.dist = THREE.MathUtils.clamp(orbit.dist * Math.exp(ev.deltaY * 0.0012), 1.2, 18);
}, { passive: false });
stage.addEventListener('dblclick', () => { if (camMode === 'third') Object.assign(orbit, ORBIT0); });

// ------------------------------------------------------------------------------------------------ camera and HUD
function vehicleCamera() {
  // vehicles.js: radians; the ground vehicle's pitch and the drone's gimbal are positive up
  const c = vehicle.camera(world);
  return { x: c.x, y: c.y, z: c.z, yaw: c.yaw, pitchUp: c.pitch || 0 };
}

const lastV = new THREE.Vector3(), tilt = { p: 0, r: 0 };
function updateModels(dt) {
  if (vehicleKind === 'ground') {
    robotModel.position.set(vehicle.x, world.floorTop(vehicle.storey), -vehicle.y);
    robotModel.rotation.set(0, vehicle.psi, 0);
    animateRobot(robotModel, vehicle.v || 0, vehicle.pitch || 0, dt);
  } else {
    droneModel.position.set(vehicle.x, vehicle.z, -vehicle.y);
    droneModel.rotation.set(0, vehicle.yaw, 0);
    // a quadrotor tilts to accelerate: nose down to speed up forward, a side down to go sideways (drawing only)
    if (dt > 0) {
      const ax = (vehicle.vx - lastV.x) / dt, ay = (vehicle.vy - lastV.y) / dt;
      const c = Math.cos(vehicle.yaw), s = Math.sin(vehicle.yaw);
      const aF = ax * c + ay * s, aL = -ax * s + ay * c, k = 1 - Math.exp(-dt * 6);
      tilt.p += (THREE.MathUtils.clamp(-Math.atan(aF / 9.81) * 1.5, -0.35, 0.35) - tilt.p) * k;
      tilt.r += (THREE.MathUtils.clamp(-Math.atan(aL / 9.81) * 1.5, -0.35, 0.35) - tilt.r) * k;
    }
    lastV.set(vehicle.vx || 0, vehicle.vy || 0, vehicle.vz || 0);
    animateDrone(droneModel, vehicle.gimbal || 0, tilt.p, tilt.r, dt);
  }
}

const occl = new THREE.Raycaster();
const camTarget = new THREE.Vector3(), camWant = new THREE.Vector3(), tmpDir = new THREE.Vector3();
function updateCamera(dt) {
  if (!vehicle) return;
  const c = vehicleCamera();
  updateModels(dt);
  const mdl = vehicleKind === 'ground' ? robotModel : droneModel;
  if (camMode === 'vehicle') {
    mdl.visible = false;
    camera.position.set(c.x, c.z, -c.y);
    camera.rotation.set(c.pitchUp, c.yaw - Math.PI / 2, 0, 'YXZ');
    return;
  }
  mdl.visible = true;
  const tz = vehicleKind === 'ground' ? world.floorTop(vehicle.storey) + 0.7 : vehicle.z;
  const heading = vehicleKind === 'ground' ? vehicle.psi : vehicle.yaw;
  camTarget.set(vehicle.x, tz, -vehicle.y);
  const a = heading + Math.PI + orbit.yaw;
  const hz = orbit.dist * Math.cos(orbit.pitch), up = orbit.dist * Math.sin(orbit.pitch);
  camWant.set(vehicle.x + hz * Math.cos(a), tz + up, -(vehicle.y + hz * Math.sin(a)));
  // keep the camera in front of any wall, slab or the ground between it and the vehicle
  tmpDir.copy(camWant).sub(camTarget);
  const dist = tmpDir.length();
  tmpDir.normalize();
  occl.set(camTarget, tmpDir);
  occl.far = dist + 0.3;
  const hits = occl.intersectObjects(occluders, false);
  const d = hits.length ? Math.max(0.35, Math.min(dist, hits[0].distance - 0.25)) : dist;
  camWant.copy(camTarget).addScaledVector(tmpDir, d);
  if (!thirdInit) camera.position.copy(camWant);
  else camera.position.lerp(camWant, 1 - Math.exp(-dt * (dragging ? 30 : 9)));
  thirdInit = true;
  // the easing lag can swing the camera off the ray tested above: test its real line of sight and pull it in
  tmpDir.copy(camera.position).sub(camTarget);
  const cur = tmpDir.length();
  if (cur > 1e-6) {
    tmpDir.divideScalar(cur);
    occl.set(camTarget, tmpDir);
    occl.far = cur + 0.3;
    const h2 = occl.intersectObjects(occluders, false);
    if (h2.length) {
      const d2 = Math.max(0.35, Math.min(cur, h2[0].distance - 0.25));
      if (d2 < cur) camera.position.copy(camTarget).addScaledVector(tmpDir, d2);
    }
  }
  camera.lookAt(camTarget);
}

// what the vehicle's own camera looks at (the crosshair), in both camera modes
const raycaster = new THREE.Raycaster();
raycaster.far = 80;
const pickO = new THREE.Vector3(), pickD = new THREE.Vector3();
let lastPick = 0, pickInfo = null;
function pickCenter() {
  const c = vehicleCamera(), cp = Math.cos(c.pitchUp);
  pickO.set(c.x, c.z, -c.y);
  pickD.set(cp * Math.cos(c.yaw), Math.sin(c.pitchUp), -cp * Math.sin(c.yaw));
  raycaster.set(pickO, pickD);
  const meshes = pickables.filter((p) => p.mesh.visible).map((p) => p.mesh);
  const hits = raycaster.intersectObjects(meshes, false);
  pickInfo = null;
  for (const hh of hits) {
    const p = pickables.find((x) => x.mesh === hh.object);
    if (!p) continue;
    const id = p.pick(hh);
    if (id >= model.elements.length) {
      const x = extraEls.find((e) => e.id === id);
      if (x && x.clutter) {
        const tr = (CL && CL.KIND_TR) || {};
        pickInfo = { role: tr[x.subkind] || tr[x.kind] || 'şantiye nesnesi', state: '', dist: hh.distance };
      } else {
        pickInfo = { role: 'dikme (döşeme kalıbının altında)', state: '', dist: hh.distance };
      }
      break;
    }
    const el = model.elements[id];
    if (!el) continue;
    // a part under a slab's or beam's id is its formwork: the ceiling of a storey that is all in formwork (the cast
    // slab or beam itself is a body mesh, not a part)
    if (p.part && (el.role === 'slab' || el.role === 'beam')) {
      pickInfo = { role: el.role === 'slab' ? 'döşeme kalıbı' : 'kiriş kalıbı', state: '', dist: hh.distance };
      break;
    }
    // a column's or wall's own state (its body or one of its parts was hit); beams, slabs, stairs and others: concrete
    const st = ST.stateOfElement(el, eff) ?? 'concrete';
    pickInfo = { role: ROLE_TR[el.role] || 'eleman', state: ST.ELEMENT_WORDS[st], dist: hh.distance };
    break;
  }
}

function currentStoreyIndex() {
  if (!vehicle || !model) return 0;
  if (vehicle instanceof VH.GroundVehicle) return vehicle.storey;   // by the object: vehicleKind changes first
  let k = 0;
  model.storeys.forEach((s, i) => { if (vehicle.z >= s.floor_top - 0.05) k = i; });
  return k;
}

let fpsT = performance.now(), fpsN = 0, fpsVal = 0;
function updateHud() {
  if (!model) { $('hud').textContent = 'Model aktarılmadı: "BIM modeli aktar" ile başla.'; return; }
  if (!vehicle) { $('hud').textContent = 'Araç yok: durabileceği bir yer bulunamadı.'; return; }
  const c = vehicle.camera(world);
  const k = currentStoreyIndex(), st = model.storeys[k];
  const lines = [];
  lines.push(`<b>${vehicleKind === 'ground' ? 'Kara aracı' : 'Drone'}</b> · ${camMode === 'vehicle' ? 'araç kamerası' : '3. şahıs'} · ${esc(st?.name ?? '')}`);
  const yawDeg = ((Math.round(deg(c.yaw)) % 360) + 360) % 360;
  if (vehicleKind === 'ground') {
    lines.push(`Konum ${num(vehicle.x, 1)} ; ${num(vehicle.y, 1)} m · yön ${yawDeg}° · hız ${num(vehicle.v ?? 0, 2)} m/s`);
  } else {
    const hz = Math.hypot(vehicle.vx ?? 0, vehicle.vy ?? 0);
    lines.push(`Konum ${num(vehicle.x, 1)} ; ${num(vehicle.y, 1)} m · kot ${num(vehicle.z, 1)} m (kat döşemesinden ${num(vehicle.z - (st?.floor_top ?? 0), 1)} m) · yön ${yawDeg}°`);
    lines.push(`Yatay hız ${num(hz, 2)} m/s · dikey ${num(vehicle.vz ?? 0, 2)} m/s · kamera ${num(vehicle.gimbalDeg ?? 0, 0)}°`);
  }
  lines.push(pickInfo ? `Kameranın baktığı: ${[pickInfo.role, pickInfo.state, `${num(pickInfo.dist, 1)} m`].filter(Boolean).join(', ')}` : 'Kameranın baktığı yerde eleman yok');
  lines.push(`${fpsVal} kare/s`);
  $('hud').innerHTML = lines.join('<br>');
  const sel = $('veh-storey');                          // follows the drone between storeys
  if (document.activeElement !== sel && sel.value !== String(k)) sel.value = String(k);
}

// ------------------------------------------------------------------------------------------------ sensors
const sens = { lidar: false, map: false, l2d: false, depth: false, sem: false, imu: true, color: 'height' };
const odo = new SN.Odometry(L.mulberry32(SEED + 7));
const imuRng = L.mulberry32(SEED + 11);
const imuState = { prev: null, prevT: 0, last: null };
let simT = 0;                                           // simulated seconds: the IMU's clock, as the vehicles' (frame())
const EXPOSURE = renderer.toneMappingExposure;
const cloud3d = new SN.CloudView(scene3, 40000, 0.05, null, EXPOSURE);
const cloud2d = new SN.CloudView(scene3, 2000, 0.07, '#ff3b30', EXPOSURE);
const mapView = new SN.CloudView(scene3, 800000, 0.04, null, EXPOSURE);
const lidarInfo = { '3d': null, '2d': null, near: null, last2d: null, mapSize: 0, triangles: 0, buildMs: 0 };
let worker = null, workerFailed = false, soupDirty = true, bvhGen = 0, bvhReady = false, mapDirty = false, lastMapReq = 0;
const busy = { '3d': false, '2d': false }, lastScan = { '3d': 0, '2d': 0 };
let liveEpoch = 0, mapEpoch = 0;                        // replies requested before a clear or a move are dropped

function startWorker() {
  try {
    worker = new Worker(new URL('./sensor_worker.js', import.meta.url), { type: 'module' });
  } catch (e) { workerFailed = true; return; }
  worker.onmessage = (ev) => onWorker(ev.data);
  worker.onerror = (e) => { workerFailed = true; e.preventDefault(); sensorsUiChanged(); };
}

function onWorker(m) {
  if (!m) return;
  if (m.type === 'built') {
    if (m.gen !== bvhGen) return;
    bvhReady = true;
    lidarInfo.triangles = m.triangles; lidarInfo.buildMs = m.ms;
    sensorsUiChanged();
  } else if (m.type === 'scan') {
    busy[m.key] = false;
    if (m.stale || m.gen !== bvhGen || m.epoch !== liveEpoch || !model) return;
    const zr = [model.bounds.min[2], model.bounds.max[2]];
    if (m.key === '3d') {
      lidarInfo['3d'] = { count: m.count, beams: m.beams, ms: m.ms };
      if (m.mapEpoch === mapEpoch) lidarInfo.mapSize = m.mapSize || 0;
      if (sens.lidar) cloud3d.set(m.points, m.ids, m.count, sens.color, zr);
      if (sens.map) mapDirty = true;
    } else {
      lidarInfo['2d'] = { count: m.count, beams: m.beams, ms: m.ms };
      if (sens.l2d && vehicleKind === 'ground' && vehicle) {
        cloud2d.set(m.points, m.ids, m.count, 'fixed', zr);
        lidarInfo.last2d = { points: m.points, count: m.count };
        lidarInfo.near = SN.sectorDistances(m.points, m.count, m.pose, 8, [m.pose.z + 0.05, m.pose.z + 1.6]);
      }
    }
  } else if (m.type === 'map') {
    if (model && sens.map && m.epoch === mapEpoch) mapView.set(m.points, m.ids, m.size, sens.color, [model.bounds.min[2], model.bounds.max[2]]);
  } else if (m.type === 'error') {
    if (m.key) busy[m.key] = false;
    $('sensnote').textContent = 'LiDAR hesabında hata: ' + m.message;
  }
}

function lidarWanted() { return sens.lidar || sens.map || (sens.l2d && vehicleKind === 'ground'); }

function vehiclePose() {
  if (vehicleKind === 'ground') return { x: vehicle.x, y: vehicle.y, z: world.floorTop(vehicle.storey), yaw: vehicle.psi, pitch: 0, roll: 0 };
  return { x: vehicle.x, y: vehicle.y, z: vehicle.z, yaw: vehicle.yaw, pitch: 0, roll: 0 };
}

function clearLive() {
  liveEpoch += 1;
  cloud3d.clear(); cloud2d.clear();
  lidarInfo.near = null; lidarInfo.last2d = null;
}

function clearMap() {
  mapEpoch += 1;
  mapView.clear();
  lidarInfo.mapSize = 0;
  if (worker) worker.postMessage({ type: 'clearMap' });
}

// the drawn geometry changed (states or scene): the LiDAR sees the new scene, the old map is dropped
function sensorsSceneChanged() {
  soupDirty = true; bvhReady = false;
  clearLive(); clearMap();
}

function rebuildSoup() {
  soupDirty = false; bvhReady = false; bvhGen += 1;
  const entries = [];
  // columns, walls, beams and panels end in a slab's top face: 2 mm lower in the soup, so the floor is the hit
  for (const g of groups.values()) {
    if (!g.mesh.visible) continue;
    const dz = 'vb'.includes(g.mesh.userData.key[0]) ? -0.002 : 0;
    entries.push(g.mesh.userData.triCls ? { mesh: g.mesh, triCls: g.mesh.userData.triCls, dz } : { mesh: g.mesh, cls: g.mesh.userData.cls, dz });
  }
  // (not the ceiling formwork, userData.flat: it ends in no slab, and lowered it would meet the props' head plates)
  for (const c of partsGroup.children) if (c.visible) entries.push({ mesh: c, cls: c.userData.cls, dz: c.userData.cls === SN.CLS.panel && !c.userData.flat ? -0.002 : 0 });
  if (clutterGroup) for (const c of clutterGroup.children) entries.push({ mesh: c, cls: c.userData.cls });
  if (ground) entries.push({ mesh: ground, cls: SN.CLS.ground });
  const soup = SN.buildSoup(entries);
  worker.postMessage({ type: 'build', gen: bvhGen, positions: soup.positions, ids: soup.ids }, [soup.positions.buffer, soup.ids.buffer]);
  busy['3d'] = busy['2d'] = false;
  sensorsUiChanged();
}

function sensorsTick(now) {
  if (!model || !vehicle || !lidarWanted() || workerFailed) return;
  if (!worker) startWorker();
  if (!worker) return;
  if (soupDirty) { rebuildSoup(); return; }
  if (!bvhReady) return;
  const pose = vehiclePose();
  if (sens.lidar || sens.map) {
    const p = L.LIDAR_PRESETS[vehicleKind === 'ground' ? 'ugv_3d' : 'drone_3d'];
    if (!busy['3d'] && now - lastScan['3d'] >= 1000 / p.rateHz) {
      busy['3d'] = true; lastScan['3d'] = now;
      worker.postMessage({ type: 'scan', key: '3d', gen: bvhGen, epoch: liveEpoch, mapEpoch, preset: p.key, pose, toMap: sens.map });
    }
  }
  if (sens.l2d && vehicleKind === 'ground') {
    const p = L.LIDAR_PRESETS.ugv_2d;
    if (!busy['2d'] && now - lastScan['2d'] >= 1000 / p.rateHz) {
      busy['2d'] = true; lastScan['2d'] = now;
      worker.postMessage({ type: 'scan', key: '2d', gen: bvhGen, epoch: liveEpoch, mapEpoch, preset: p.key, pose, toMap: false });
    }
  }
  if (sens.map && mapDirty && now - lastMapReq > 1500) {
    lastMapReq = now; mapDirty = false;
    worker.postMessage({ type: 'map', epoch: mapEpoch });
  }
}

function imuTick(now) {
  const v = vehicle;
  const pose = vehicleKind === 'ground'
    ? { x: v.x, y: v.y, z: world.floorTop(v.storey), yaw: v.psi, pitch: 0, roll: 0, vx: (v.v || 0) * Math.cos(v.psi), vy: (v.v || 0) * Math.sin(v.psi), vz: 0 }
    : { x: v.x, y: v.y, z: v.z, yaw: v.yaw, pitch: 0, roll: 0, vx: v.vx || 0, vy: v.vy || 0, vz: v.vz || 0 };
  if (!imuState.prev) { imuState.prev = pose; imuState.prevT = now; return; }
  if (now - imuState.prevT < 100) return;
  imuState.last = L.imuFrom(imuState.prev, pose, (now - imuState.prevT) / 1000, imuRng);
  imuState.prev = pose; imuState.prevT = now;
}

function updateImuPanel() {
  const box = $('imu');
  if (!vehicle || !model || !(sens.imu || lidarWanted())) { box.textContent = ''; return; }
  const lines = [];
  if (sens.imu) {
    const m = imuState.last;
    if (m) {
      lines.push(`IMU ivme ${m.accel.map((x) => num(x, 2)).join(' ; ')} m/s²`);
      lines.push(`IMU dönüş ${m.gyro.map((x) => num(deg(x), 1)).join(' ; ')} °/s`);
    }
    if (vehicleKind === 'ground') {
      const err = Math.hypot(odo.x - vehicle.x, odo.y - vehicle.y);
      lines.push(`Odometri: ${num(odo.dist, 1)} m yol · konum hatası ${num(err, 2)} m`);
    } else {
      lines.push(`Uçuş yolu ${num(odo.dist, 1)} m`);
    }
  }
  if (sens.l2d && vehicleKind === 'ground' && lidarInfo.near) {
    let kk = -1, dd = Infinity;
    lidarInfo.near.forEach((d, i) => { if (d < dd) { dd = d; kk = i; } });
    lines.push(kk >= 0 ? `2B LiDAR: en yakın engel ${num(Math.max(0, dd - VH.GROUND.radius), 2)} m, ${SN.SECTORS_TR[kk]}` : '2B LiDAR: 25 m içinde engel yok');
  }
  if ((sens.lidar || sens.map) && lidarInfo['3d']) {
    const s = lidarInfo['3d'];
    lines.push(`3B LiDAR: ${s.count.toLocaleString('tr-TR')} / ${s.beams.toLocaleString('tr-TR')} ışın döndü${sens.map ? ` · harita ${lidarInfo.mapSize.toLocaleString('tr-TR')} nokta` : ''}`);
  }
  box.innerHTML = lines.map(esc).join('<br>');
}

function sensorsUiChanged() {
  cloud3d.points.visible = sens.lidar;
  mapView.points.visible = sens.map;
  cloud2d.points.visible = sens.l2d && vehicleKind === 'ground';
  $('s-lidar2d').disabled = vehicleKind !== 'ground';
  $('semlegend').hidden = !(sens.sem || ((sens.lidar || sens.map) && sens.color === 'class'));
  let note = 'LiDAR ışınları sahnedeki gerçek geometriye çarptırılır; uzaklığa gürültü eklenir, çok yatık yüzeylerden dönüş kaybolur. Nokta bulutu en iyi 3. şahıs görünümünde görünür.';
  if (workerFailed) note = 'LiDAR başlatılamadı (tarayıcı bu sayfada arka plan işçisi çalıştıramadı).';
  else if (lidarWanted() && !bvhReady) note = 'Sahne geometrisi LiDAR için hazırlanıyor…';
  else if (lidarWanted() && lidarInfo.triangles) note += ` Sahne: ${lidarInfo.triangles.toLocaleString('tr-TR')} üçgen.`;
  $('sensnote').textContent = note;
}

function renderLegend() {
  $('semlegend').replaceChildren(...SN.CLASSES.map((c) => h('span', {}, h('i', { style: `background:${c.color}` }), c.name)));
}

// depth and label camera insets: the vehicle camera's view, drawn after the main frame above the minimap
const sensorCam = new THREE.PerspectiveCamera(60, 16 / 9, 0.05, 200);
sensorCam.rotation.order = 'YXZ';
let depthMat = null, labelMats = null;
function renderInsets() {
  const want = [];
  if (sens.depth) want.push('depth');
  if (sens.sem) want.push('sem');
  $('lab-depth').hidden = !sens.depth || !vehicle;
  $('lab-sem').hidden = !sens.sem || !vehicle;
  if (!want.length || !vehicle || !model) return;
  if (!depthMat) { depthMat = SN.makeDepthMaterial(30); labelMats = SN.makeLabelMaterials(); }
  const W = stage.clientWidth, H = stage.clientHeight;
  const iw = Math.round(Math.min(300, W * 0.34)), ih = Math.round((iw * 9) / 16);
  const miniH = $('mini').getBoundingClientRect().height;
  const c = vehicleCamera();
  sensorCam.position.set(c.x, c.z, -c.y);
  sensorCam.rotation.set(c.pitchUp, c.yaw - Math.PI / 2, 0, 'YXZ');
  sensorCam.aspect = iw / ih;
  sensorCam.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(HFOV_DEG) / 2) / sensorCam.aspect));
  sensorCam.updateProjectionMatrix();
  sensorCam.updateMatrixWorld();
  const hide = [sky, robotModel, droneModel, cloud3d.points, cloud2d.points, mapView.points].filter((o) => o.visible);
  hide.forEach((o) => { o.visible = false; });
  const meshes = [];
  if (buildingGroup) meshes.push(...buildingGroup.children);
  if (partsGroup) meshes.push(...partsGroup.children);
  if (clutterGroup) meshes.push(...clutterGroup.children);
  if (ground) meshes.push(ground);
  const clear = new THREE.Color(), clearA = renderer.getClearAlpha();
  renderer.getClearColor(clear);
  renderer.setRenderTarget(null);
  renderer.autoClear = false;
  renderer.setScissorTest(true);
  let bottom = 12 + miniH + 8;
  for (const kind of want) {
    const x = W - 12 - iw;
    renderer.setViewport(x, bottom, iw, ih);
    renderer.setScissor(x, bottom, iw, ih);
    renderer.setClearColor(kind === 'depth' ? 0x000000 : 0x14171c, 1);
    renderer.clear(true, true, false);
    if (kind === 'depth') {
      scene3.overrideMaterial = depthMat;
      renderer.render(scene3, sensorCam);
      scene3.overrideMaterial = null;
    } else {
      const saved = meshes.map((m) => m.material);
      meshes.forEach((m) => { m.material = m.userData.clsAttr ? labelMats.attr : (m.userData.flat ? labelMats.flat : labelMats.byClass)[m.userData.cls ?? SN.CLS.stair]; });
      renderer.render(scene3, sensorCam);
      meshes.forEach((m, i) => { m.material = saved[i]; });
    }
    const lab = $(kind === 'depth' ? 'lab-depth' : 'lab-sem');
    lab.style.left = `${x + 6}px`;
    lab.style.top = `${H - bottom - ih + 6}px`;
    bottom += ih + 8;
  }
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, W, H);
  renderer.autoClear = true;
  renderer.setClearColor(clear, clearA);
  hide.forEach((o) => { o.visible = true; });
}

// ------------------------------------------------------------------------------------------------ minimap
let miniView = null;
function drawMini() {
  const cv = $('mini');
  const g = cv.getContext('2d');
  g.clearRect(0, 0, cv.width, cv.height);
  if (!model) return;
  const b = model.bounds, pad = 1.5;
  const sx = (cv.width - 2 * pad * 10) / (b.max[0] - b.min[0] + 2 * pad), sy = (cv.height - 20) / (b.max[1] - b.min[1] + 2 * pad);
  const s = Math.min(sx, sy);
  const ox = (cv.width - s * (b.max[0] - b.min[0])) / 2, oy = (cv.height - s * (b.max[1] - b.min[1])) / 2;
  const P = (x, y) => [ox + (x - b.min[0]) * s, cv.height - (oy + (y - b.min[1]) * s)];
  miniView = { inv: (px, py) => [(px - ox) / s + b.min[0], (cv.height - py - oy) / s + b.min[1]] };
  const k = currentStoreyIndex();
  const path = (pts) => { g.beginPath(); pts.forEach((p, i) => { const [X, Y] = P(p[0], p[1]); if (i) g.lineTo(X, Y); else g.moveTo(X, Y); }); g.closePath(); };
  for (const el of model.elements) {
    if (el.role !== 'slab' || el.storey !== k || !el.footprint) continue;
    if (!elementExists(el)) continue;
    path(el.footprint); g.fillStyle = 'rgba(210,208,200,.55)'; g.fill();
    for (const hl of el.holes || []) { path(hl); g.fillStyle = 'rgba(0,0,0,.75)'; g.fill(); }
  }
  for (const el of model.elements) {                                       // columns and walls by their own state
    if (!el.obb || el.storey !== k || (el.role !== 'column' && el.role !== 'wall')) continue;
    const o = el.obb, st = eff ? ST.stateOfElement(el, eff) : 'concrete';  // null: not standing (an empty storey)
    const pts = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, bb]) => [o.cx + a * o.a * o.ux - bb * o.b * o.uy, o.cy + a * o.a * o.uy + bb * o.b * o.ux]);
    path(pts); g.fillStyle = STATE_COLOR.element[st] || STATE_COLOR.storey.empty; g.fill();
  }
  for (const it of clutterItems) {                                          // site clutter of this storey
    if (it.storey !== k || !it.obb) continue;
    const o = it.obb;
    const pts = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, bb]) => [o.cx + a * o.a * o.ux - bb * o.b * o.uy, o.cy + a * o.a * o.uy + bb * o.b * o.ux]);
    path(pts); g.fillStyle = it.cls === 'worker' ? 'rgba(255,255,255,.9)' : 'rgba(240,138,181,.75)'; g.fill();
  }
  if (sens.l2d && vehicleKind === 'ground' && lidarInfo.last2d) {             // the 2D safety LiDAR's returns
    const { points, count } = lidarInfo.last2d;
    g.fillStyle = '#ff3b30';
    for (let i = 0; i < count; i += 2) { const [X, Y] = P(points[3 * i], points[3 * i + 1]); g.fillRect(X - 1, Y - 1, 2, 2); }
  }
  if (vehicle) {
    const c = vehicle.camera(world);
    const [X, Y] = P(vehicle.x, vehicle.y);
    const half = THREE.MathUtils.degToRad(HFOV_DEG) / 2;
    g.beginPath(); g.moveTo(X, Y); g.arc(X, Y, 6 * s, -c.yaw - half, -c.yaw + half); g.closePath();
    g.fillStyle = 'rgba(42,120,214,.25)'; g.fill();
    g.beginPath(); g.arc(X, Y, 4, 0, Math.PI * 2); g.fillStyle = '#2a78d6'; g.fill();
  }
}

// ------------------------------------------------------------------------------------------------ panels
function syncSeg(id, v) {
  for (const b of $(id).querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.v === v));
}

function showModelInfo() {
  if (!model) return;
  const s = model.source;
  $('modelinfo').textContent = `${s.building || 'Bina'} · ${s.cluster_kind === 'structural' ? 'statik model' : s.cluster_kind === 'architectural' ? 'mimari model' : 'model'} · ${model.storeys.length} kat: ${model.storeys.map((x) => x.name).join(', ')}`;
  const bor = (model.notes && model.notes.borrowed_floor_slabs) || [];
  $('modelnote').replaceChildren(...(bor.length
    ? [h('div', { class: 'info' }, 'Statik modelde kat döşemesi yok. Döşemeler aynı binanın mimari kopyasından, iki kopyanın kolonları eşleştirilerek bulunan kaydırmayla alındı.')]
    : []));
}

// The storey panel, top storey first: a select of the 9 storey states (stages.STOREY_STATES) with a swatch of the
// applied one; a stripping or erection storey gets a second row (mixedRow). A share range that had the focus keeps it
// across the redraw, so the arrow keys go on moving it (letters still drive, as on the sun sliders); a select loses
// it, as before, so the driving keys work again at once.
function renderStoreyPanel() {
  const t = $('storeys'), f = document.activeElement;
  const active = f && f.type === 'range' && t.contains(f) ? f.dataset.key : null;
  t.replaceChildren();
  if (!model) return;
  const n = model.storeys.length;
  for (let k = n - 1; k >= 0; k--) {
    const s = model.storeys[k], st = eff ? eff.state[k] : requested[k];
    const sw = h('i', { class: 'sw', style: `background:${STATE_COLOR.storey[st] || STATE_COLOR.storey.empty}` });
    const td1 = h('td', { class: 'name' }, sw, s.name, h('small', {}, `${num(s.elevation, 2)} m`));
    const sel = h('select', { 'aria-label': `${s.name} durumu`, 'data-key': `${k}:state` },
      ...ST.STOREY_STATES.map((x) => new Option(cap(ST.STOREY_WORDS[x]), x)));
    sel.value = requested[k];
    sel.addEventListener('change', () => {
      if (genLocked()) { sel.value = requested[k]; return; }
      requested[k] = sel.value; applyStates();
    });
    const td2 = h('td', {}, sel);
    if (eff && eff.state[k] !== requested[k]) td2.appendChild(h('div', { class: 'eff' }, `Uygulanan: ${ST.STOREY_WORDS[eff.state[k]]}`));
    t.appendChild(h('tr', {}, td1, td2));
    if (MIXED.includes(st) && mixed[k]) t.appendChild(mixedRow(k, st));
  }
  const again = active && t.querySelector(`[data-key="${active}"]`);
  if (again) again.focus({ preventScroll: true });
  $('warnings').replaceChildren(...((eff && eff.warnings) || []).map((w) => h('div', { class: 'warn' }, w)));
}

// A mixed storey's second row: the share of its columns and walls that has advanced (stripped while stripping, formed
// while erecting), a range of 0-100 % (mixed[k].share is a fraction), and the direction its front sweeps, 8 ways
// (mixed[k].frontDir is in radians from +x). Both apply on 'change'.
function mixedRow(k, kind) {
  const s = model.storeys[k], m = mixed[k];
  const what = kind === 'stripping' ? 'Kalıbı sökülen' : 'Kalıbı kurulan';
  const pct = Math.round(m.share * 100);
  const out = h('output', {}, `%${pct}`);
  const range = h('input', { type: 'range', min: 0, max: 100, step: 1, value: pct, 'data-key': `${k}:share`,
    'aria-label': `${s.name}: ${what.toLocaleLowerCase('tr-TR')} kolon ve perdelerin payı` });
  range.addEventListener('input', () => { out.textContent = `%${range.value}`; });
  range.addEventListener('change', () => {
    if (genLocked()) { range.value = pct; out.textContent = `%${pct}`; return; }
    mixed[k] = { ...mixed[k], share: +range.value / 100 }; applyStates();
  });
  const d = ((Math.round(deg(Number(m.frontDir) || 0)) % 360) + 360) % 360;
  const dir = h('select', { 'aria-label': `${s.name}: işin ilerlediği yön`, 'data-key': `${k}:dir` },
    ...DIRS.map((x, i) => new Option(`${x}° ${DIR_ARROWS[i]}`, String(x))));
  if (!DIRS.includes(d)) dir.add(new Option(`${d}°`, String(d)));      // a direction set elsewhere (a scene draw)
  dir.value = String(d);
  dir.addEventListener('change', () => {
    if (genLocked()) { dir.value = String(d); return; }
    mixed[k] = { ...mixed[k], frontDir: THREE.MathUtils.degToRad(+dir.value) }; applyStates();
  });
  return h('tr', { class: 'mix' }, h('td', { colSpan: 2 },
    h('label', { class: 'row' }, what, range, out),
    h('label', { class: 'row' }, 'İlerleme yönü', dir)));
}

function renderVehiclePanel() {
  syncSeg('seg-veh', vehicleKind);
  syncSeg('seg-cam', camMode);
  document.querySelector('.cross').hidden = camMode !== 'vehicle';
  const sel = $('veh-storey');
  if (model) {
    sel.replaceChildren(...model.storeys.map((s, i) => new Option(`${s.name} (${num(s.elevation, 2)} m)`, String(i))));
    sel.value = String(vehicle ? currentStoreyIndex() : groundStorey);
  }
  const K = vehicleKind === 'ground'
    ? [['W ↑', 'ileri'], ['S ↓', 'fren'], ['A ←', 'sola dön'], ['D →', 'sağa dön'], ['R F', 'kamerayı eğ']]
    : [['W S', 'ileri / geri'], ['A D', 'sola / sağa kay'], ['Q E ← →', 'sola / sağa dön'], ['Boşluk', 'yüksel'], ['Shift C', 'alçal'], ['R F', 'kamerayı eğ']];
  if (camMode === 'third') K.push(['Fare', 'sürükle: aracın çevresinde dön; tekerlek: yaklaş, uzaklaş; çift tık: arkasına dön']);
  $('keys').replaceChildren(...K.flatMap(([k, t]) => [h('span', {}, ...k.split(' ').flatMap((x, i) => (i ? [' ', h('kbd', {}, x)] : [h('kbd', {}, x)]))), h('span', {}, t)]));
  $('vehnote').textContent = vehicleKind === 'ground'
    ? 'Kara aracı bulunduğu katın döşemesinde kalır. Katlar arasında geçmek için drone kullan.'
    : 'Drone binanın içinde ve dışında uçabilir; döşemelerden geçemez, boşluklardan geçebilir.';
  $('camnote').textContent = camMode === 'third'
    ? 'Araç dışarıdan görünür. Üst bilgideki "kameranın baktığı" satırı yine aracın kendi kamerasına göredir.'
    : 'Görüntü aracın kendi kamerasından: yatay görüş açısı 89°.';
  sensorsUiChanged();
}

$('veh-storey').addEventListener('change', () => {
  if (!model || !world) return;
  const k = +$('veh-storey').value;
  if (vehicleKind === 'ground' && !world.floorExists(k)) { setStatus('Bu katın döşemesi yok; kara aracı oraya çıkamaz.'); renderVehiclePanel(); return; }
  const before = groundStorey;
  groundStorey = k;
  const x = vehicle ? vehicle.x : model.start.x, y = vehicle ? vehicle.y : model.start.y;
  const psi = vehicle ? (vehicle.psi ?? vehicle.yaw) : model.start.psi;
  if (placeVehicleAt(x, y, psi)) setStatus('');
  else { groundStorey = before; renderVehiclePanel(); }
  stage.focus({ preventScroll: true });
});

$('mini').addEventListener('click', (ev) => {
  if (!model || !vehicle || !miniView) return;
  const cv = $('mini'), r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width), py = (ev.clientY - r.top) * (cv.height / r.height);
  const [x, y] = miniView.inv(px, py);
  const ok = vehicleKind === 'ground'
    ? world.groundFree(x, y, vehicle.storey, VH.GROUND.radius)
    : world.sphereFree(x, y, vehicle.z, VH.DRONE.radius);
  if (!ok) { setStatus('Oraya geçilemez: eleman, boşluk ya da döşeme dışı.'); return; }
  vehicle.x = x; vehicle.y = y;
  if ('v' in vehicle) vehicle.v = 0;
  if ('vx' in vehicle) { vehicle.vx = 0; vehicle.vy = 0; vehicle.vz = 0; }
  odo.reset(x, y, vehicle.psi ?? vehicle.yaw);
  imuState.prev = null; thirdInit = false; clearLive();
  setStatus('');
});

$('b-allc').addEventListener('click', () => { if (!model || genLocked()) return; requested = model.storeys.map(() => 'concrete'); applyStates(); });
// in construction order: from 3 storeys concrete, then formwork under the cast slab, then starter bars on it;
// 2 storeys: formwork under a cast slab, then formwork with its top open; 1 storey: formwork with its top open
$('b-seq').addEventListener('click', () => {
  if (!model || genLocked()) return;
  const n = model.storeys.length;
  requested = model.storeys.map((_, k) => (n >= 3
    ? (k === n - 1 ? 'starter_bars' : k === n - 2 ? 'formwork_cast' : 'concrete')
    : (k === n - 1 ? 'formwork_open' : 'formwork_cast')));
  applyStates();
});
for (const b of $('seg-veh').querySelectorAll('button')) {
  b.addEventListener('click', () => {
    if (!model) return;
    if (b.dataset.v !== vehicleKind) { vehicleKind = b.dataset.v; keyState.clear(); placeVehicle(false); }
    stage.focus({ preventScroll: true });
  });
}
for (const b of $('seg-cam').querySelectorAll('button')) {
  b.addEventListener('click', () => { camMode = b.dataset.v; thirdInit = false; applyFov(); renderVehiclePanel(); stage.focus({ preventScroll: true }); });
}
for (const b of $('seg-q').querySelectorAll('button')) b.addEventListener('click', () => { quality = b.dataset.v; applyQuality(); });
const onSun = () => {
  if (genLocked()) { $('sun-el').value = sunApplied.el; $('sun-az').value = sunApplied.az; return; }
  updateSun();
};
$('sun-el').addEventListener('change', onSun);
$('sun-az').addEventListener('change', onSun);
for (const [id, key] of [['s-lidar', 'lidar'], ['s-map', 'map'], ['s-lidar2d', 'l2d'], ['s-depth', 'depth'], ['s-sem', 'sem'], ['s-imu', 'imu']]) {
  $(id).checked = sens[key];
  $(id).addEventListener('change', () => {
    sens[key] = $(id).checked;
    if (key === 'lidar' && !sens.lidar) cloud3d.clear();
    if (key === 'l2d' && !sens.l2d) { cloud2d.clear(); lidarInfo.near = null; lidarInfo.last2d = null; }
    if (key === 'map') { if (sens.map) { mapDirty = true; lastMapReq = 0; } else mapView.clear(); }
    sensorsUiChanged();
  });
}
$('s-color').addEventListener('change', () => { sens.color = $('s-color').value; mapDirty = true; lastMapReq = 0; sensorsUiChanged(); });
$('b-mapclear').addEventListener('click', () => clearMap());
let densityShown = $('c-density').value;
$('c-on').addEventListener('change', () => {
  if (genLocked()) { $('c-on').checked = !$('c-on').checked; return; }   // the box as it was
  clutterState.on = $('c-on').checked; if (model) applyStates(); else renderClutterNote();
});
$('c-density').addEventListener('change', () => {
  if (genLocked()) { $('c-density').value = densityShown; return; }   // the option it showed (a draw's density is none of them)
  densityShown = $('c-density').value;
  clutterState.density = +$('c-density').value; if (model) applyStates();
});
$('c-reseed').addEventListener('click', () => { if (genLocked()) return; drawSeeds.clutter += 1; if (model) applyStates(); });

// ------------------------------------------------------------------------------------------------ import dialog
let dlgModel = null, dlgAnalysis = null, dlgAnalysedModel = null, dlgChoice = null;
let building = false, buildCancelled = false, uploading = false;
async function api(path, body) {
  const init = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  let r;
  try { r = await fetch(path, init); } catch (e) { throw new Error('Sunucuya ulaşılamıyor.'); }
  let j = null;
  try { j = await r.json(); } catch (e) { throw new Error('Yanıt okunamadı.'); }
  if (!r.ok || !j || j.ok === false) throw new Error((j && j.error) || 'Sunucu hatası.');
  return j;
}

function resetStep2() {
  $('step2').hidden = true;
  dlgAnalysis = null; dlgAnalysedModel = null; dlgChoice = null;
  updateBuildButton();
}

async function openImport() {
  resetStep2();
  $('dlg-status').textContent = '';
  if (!$('dlg').open) $('dlg').showModal();
  await refreshModels();
}

async function refreshModels(selectId) {
  const j = await api('/api/models');
  const pick = selectId || dlgModel || (j.models.find((m) => /structural/.test(m.id)) || j.models[0] || {}).id;
  $('models').replaceChildren(...j.models.map((m) => {
    const inp = h('input', { type: 'radio', name: 'model', value: m.id, checked: m.id === pick });
    inp.addEventListener('change', () => {
      dlgModel = m.id; resetStep2();
      if ($('dlg-status').textContent.startsWith('Hata:')) $('dlg-status').textContent = '';
    });
    return h('label', {}, inp, h('span', {}, m.name, h('br'), h('small', {}, m.kind)), h('small', {}, `${num(m.size_mb, 1)} MB`));
  }));
  dlgModel = pick;
}

const MAX_UPLOAD = 800 * 1024 * 1024;
function uploadFile(file) {
  if (!file || !/\.ifc$/i.test(file.name)) { $('dlg-status').textContent = 'Yalnızca .ifc dosyası yüklenebilir.'; return; }
  if (file.size === 0 || file.size > MAX_UPLOAD) { $('dlg-status').textContent = 'Dosya boş ya da çok büyük (en çok 800 MB).'; return; }
  if (uploading) { $('dlg-status').textContent = 'Bir yükleme sürüyor; bitmesini bekle.'; return; }
  uploading = true;
  const prog = $('up-prog');
  prog.hidden = false; prog.value = 0;
  $('dlg-status').textContent = `${file.name} yükleniyor…`;
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload');
  xhr.setRequestHeader('X-File-Name', encodeURIComponent(file.name));
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) prog.value = e.loaded / e.total; };
  xhr.onload = async () => {
    prog.hidden = true;
    let j = null; try { j = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
    if (xhr.status !== 200 || !j || !j.ok) { $('dlg-status').textContent = (j && j.error) || 'Yükleme başarısız.'; return; }
    $('dlg-status').textContent = j.duplicate
      ? `Bu dosya zaten yüklüydü (${j.name}); o model seçildi. Şimdi "Modeli incele"ye bas.`
      : `${j.name} yüklendi. Şimdi "Modeli incele"ye bas.`;
    try { await refreshModels(j.model); } catch (e) { $('dlg-status').textContent = 'Hata: ' + e.message; }
    resetStep2();
  };
  xhr.onerror = () => { prog.hidden = true; $('dlg-status').textContent = 'Yükleme başarısız: sunucuya ulaşılamıyor.'; };
  xhr.onloadend = () => { uploading = false; };
  xhr.send(file);
}

// a file dropped anywhere on the page goes to the import dialog (the browser would otherwise open it)
const drop = $('drop');
window.addEventListener('dragover', (e) => { e.preventDefault(); if ($('dlg').open) drop.classList.add('over'); });
window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) drop.classList.remove('over'); });
window.addEventListener('drop', async (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (!f || $('dlg-gen').open) return;
  if (!$('dlg').open) { try { await openImport(); } catch (er) { $('dlg-status').textContent = 'Hata: ' + er.message; } }
  uploadFile(f);
});
$('b-pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => { uploadFile($('file').files[0]); $('file').value = ''; });

$('b-analyse').addEventListener('click', async () => {
  const mid = dlgModel;
  if (!mid) return;
  $('dlg-status').textContent = 'Model inceleniyor… (büyük modellerde birkaç dakika sürebilir)';
  $('b-analyse').disabled = true;
  try {
    const j = await api('/api/analyse', { model: mid });
    if (mid === dlgModel) {                            // the user did not pick another model meanwhile
      dlgAnalysis = j.analysis; dlgAnalysedModel = mid;
      renderBuildings();
      $('step2').hidden = false;
      $('dlg-status').textContent = '';
    }
  } catch (e) { if (mid === dlgModel) $('dlg-status').textContent = 'Hata: ' + e.message; }
  if (mid !== dlgModel && $('dlg-status').textContent.startsWith('Model inceleniyor')) $('dlg-status').textContent = '';
  $('b-analyse').disabled = false;
});

function clusterLabel(b, c, many) {
  const kind = c.kind === 'structural' ? 'statik model' : c.kind === 'architectural' ? 'mimari model' : 'küçük eleman grubu';
  return `${b.name || 'Bina ' + (b.index + 1)}${many ? ' · parça ' + (c.index + 1) : ''} · ${kind} · ${c.n.toLocaleString('tr-TR')} eleman`;
}

function renderBuildings() {
  const list = $('buildings');
  list.replaceChildren();
  let first = null;
  for (const b of dlgAnalysis.buildings) {
    for (const c of b.clusters) {
      const inp = h('input', { type: 'radio', name: 'bld' });
      inp.addEventListener('change', () => { dlgChoice = { b, c }; renderLevels(); });
      list.appendChild(h('label', {}, inp, h('span', {}, clusterLabel(b, c, b.clusters.length > 1)), h('small')));
      const rank = (x) => (x.kind === 'structural' ? 2 : x.kind === 'architectural' ? 1 : 0);
      if (!first || rank(c) > rank(first.c)) first = { b, c, inp };
    }
    const kindOf = (i) => (b.clusters.find((c) => c.index === i) || {}).kind;
    if ((b.copies || []).some((cp) => kindOf(cp.a) !== kindOf(cp.b))) {      // a structural and an architectural copy
      list.appendChild(h('div', { class: 'note' }, 'Bu modelde aynı bina iki kez var (statik ve mimari). Statik kopyada kat döşemesi yoksa döşemeler mimari kopyadan alınır.'));
    }
  }
  if (first) { first.inp.checked = true; dlgChoice = { b: first.b, c: first.c }; renderLevels(); }
}

function renderLevels() {
  const { b, c } = dlgChoice;
  $('levels').replaceChildren(...b.storeys.map((s) => {
    const cnt = (c.storey_counts || {})[s.name] || {};
    const inp = h('input', { type: 'checkbox', value: s.name });
    inp.addEventListener('change', updateBuildButton);
    return h('label', {}, inp, h('span', {}, s.name, h('br'),
      h('small', {}, `${num(s.elevation, 2)} m · ${cnt.column || 0} kolon, ${cnt.wall || 0} perde, ${cnt.beam || 0} kiriş`)), h('small'));
  }));
  updateBuildButton();
}

function levelBoxes() { return [...$('levels').querySelectorAll('input[type=checkbox]')]; }
function updateBuildButton() {
  const on = levelBoxes().map((x, i) => (x.checked ? i : -1)).filter((i) => i >= 0);
  const consecutive = on.length > 0 && on[on.length - 1] - on[0] + 1 === on.length;
  $('b-build').disabled = building || !dlgAnalysedModel || !dlgChoice || !consecutive;
  $('levels-note').textContent = on.length && !consecutive ? 'Katlar ardışık olmalı: aradaki katları da seç.' : '';
}
$('b-first3').addEventListener('click', () => { levelBoxes().forEach((x, i) => { x.checked = i < 3; }); updateBuildButton(); });
$('b-all').addEventListener('click', () => { levelBoxes().forEach((x) => { x.checked = true; }); updateBuildButton(); });
$('b-none').addEventListener('click', () => { levelBoxes().forEach((x) => { x.checked = false; }); updateBuildButton(); });
$('b-cancel').addEventListener('click', () => $('dlg').close());
$('dlg').addEventListener('close', () => { if (building) buildCancelled = true; });   // Esc, 'Vazgeç', any close
$('b-import').addEventListener('click', () => genLocked() || openImport().catch((e) => { $('dlg-status').textContent = 'Hata: ' + e.message; }));

$('b-build').addEventListener('click', async () => {
  const storeys = levelBoxes().filter((x) => x.checked).map((x) => x.value);
  if (!storeys.length || !dlgChoice || !dlgAnalysedModel) return;
  building = true; buildCancelled = false;
  let loading = false;
  updateBuildButton();
  $('dlg-status').textContent = 'Sahne kuruluyor… (katları IFC geometrisinden üretiyorum)';
  try {
    const j = await api('/api/build', { model: dlgAnalysedModel, building: dlgChoice.b.index, cluster: dlgChoice.c.index, storeys });
    if (buildCancelled) { setStatus('Vazgeçtiğin sahne kuruldu ama yüklenmedi.'); return; }
    $('dlg-status').textContent = 'Sahne yükleniyor…';
    loading = true;
    await loadScene(j.scene);
    $('dlg').close();
  } catch (e) {
    if (buildCancelled) { if (!loading) setStatus('Vazgeçtiğin sahne kurulamadı.'); }   // a load error stays shown
    else if ($('dlg').open) $('dlg-status').textContent = 'Hata: ' + e.message;
    else setStatus('Hata: ' + e.message, 0);
  } finally {
    building = false;
    updateBuildButton();
  }
});

// The '4 kat, inşaat sırası' preset (DATAGEN_DESIGN.md §5), the data generation's default scene: Level 1 to Level 5
// of the single-building structural model, built or reused by the server, in the user's distribution. Level 1 and
// GİRİŞ KATI + 60 stand in concrete under the four chosen storeys: concrete, stripping (half done, the front
// sweeping along +x), formwork under its cast slab, starter bars. Resolves true when the scene stands in those states.
const PRESET = {
  storeys: ['Level 1', 'GİRİŞ KATI + 60', 'Level 2', 'Level 3', 'Level 4', 'Level 5'],
  states: ['concrete', 'concrete', 'concrete', 'stripping', 'formwork_cast', 'starter_bars'],
  mixed: { 3: { share: 0.5, frontDir: 0, frontSeed: 4, halfShare: 0.15 } },
};
async function presetConstruction() {
  const btn = $('b-preset');
  if (btn.disabled) return false;                      // already running
  btn.disabled = true;
  setStatus('Sahne hazırlanıyor…', 0);
  try {
    const { models } = await api('/api/models');
    const mdl = models.find((m) => m.id.includes('site_structural'));
    if (!mdl) throw new Error('Tek binalı statik model (site_structural) sunucuda bulunamadı.');
    const { analysis } = await api('/api/analyse', { model: mdl.id });
    const bld = analysis.buildings.find((b) => b.index === 0);
    const cl = bld && bld.clusters.find((c) => c.kind === 'structural');
    if (!cl) throw new Error('Modelde statik bina parçası bulunamadı.');
    const { scene } = await api('/api/build',
      { model: mdl.id, building: 0, cluster: cl.index, storeys: PRESET.storeys });
    await loadScene(scene);
    if (sceneId !== scene) return false;               // another scene was loaded meanwhile (the import dialog)
    const names = model.storeys.map((s) => s.name);
    if (names.join('\n') !== PRESET.storeys.join('\n')) {
      throw new Error(`Sahnenin katları beklenenden farklı: ${names.join(', ')}.`);
    }
    requested = [...PRESET.states];
    mixed = requested.map((_, k) => (PRESET.mixed[k] ? { ...PRESET.mixed[k] } : null));
    applyStates();
    return true;
  } catch (e) {
    setStatus('Hata: ' + e.message, 0);                // loadScene has shown its own error the same way
    return false;
  } finally {
    btn.disabled = false;
  }
}
$('b-preset').addEventListener('click', () => { if (!genLocked()) presetConstruction(); });

// ------------------------------------------------------------------------------------------------ data generation
// The page state the data generator works on (DATAGEN_PLAN.md Tasks 7-8): datagen_render.js renders through it, and
// datagen.js (Task 8) gets it as the argument of openGenerator; both are loaded by dynamic import only. Not a global.
// Getters, because the model, its effective states and the drawn groups are replaced on every load and state change.
// Unused until Task 8's 'Veri üretimi' button hands it to datagen.js.
const ctx = {
  renderer, scene3, sky, groups, robotModel, droneModel, cloudViews: [cloud3d, cloud2d, mapView], gtaoParams: GTAO_PARAMS,
  get mats() { return mats; },
  get imats() { return imats; },
  get model() { return model; },
  get eff() { return eff; },
  get buildingGroup() { return buildingGroup; },
  get partsGroup() { return partsGroup; },
  get clutterGroup() { return clutterGroup; },
  get ground() { return ground; },
  get extraEls() { return extraEls; },              // the page's shoring props, then the clutter items (ids in order)
  get clutterItems() { return clutterItems; },      // a prop field's propIds: its props' own instance ids
  get quality() { return quality; },
  setQuality(q) { if (QUALITY[q] && q !== quality) { quality = q; applyQuality(); } },
  get world() { return world; },
  get sceneId() { return sceneId; },
  get generating() { return generating; },
  set generating(v) { generating = Boolean(v); },
  setStatus, api,
  loadScene: (id) => loadScene(id),                 // a replay run loads its table's scene before it starts (refused while generating)
  get clutterReady() { return Boolean(CL); },            // clutter.js has loaded (it is imported on its own)
  get clutterFailed() { return clutterState.failed; },   // why clutter.js or the last layout failed, '' when neither did
  // the page's scene draw (datagen_run.js drawFor's shape): the states and mixed settings of every storey, the three
  // seeds, the clutter and the sun. Assigns into drawSeeds and clutterState (consts), then rebuilds, as the controls do.
  // A replay draw (drawForReplay) adds elementStates, keepOut, clutter.fixed and cameraStorey; drawState() gives the two
  // lists as digests (see elementStates above), and applyDraw takes back what drawState() gave.
  drawState() {
    return { requested: requested.slice(), mixed: mixed.map((m) => (m ? { ...m } : null)),
      seeds: { geometry: drawSeeds.geometry, plywood: drawSeeds.plywood, clutter: drawSeeds.clutter },
      clutter: { on: clutterState.on, density: clutterState.density, fixed: Boolean(clutterState.fixed) },
      sun: { elevation: +$('sun-el').value, azimuth: +$('sun-az').value },
      elementStates: listDigest(elementStates), keepOut: listDigest(keepOutPts), cameraStorey: fixedStorey };
  },
  applyDraw(d) {
    if (!model) return;
    // a replay draw's extras are checked before anything changes: a list that cannot be applied leaves the page as it is
    const states = drawList(d.elementStates, 'eleman durumu'), discs = drawList(d.keepOut, 'yürüyüş yolu');
    if (states.length) ST.overrideMap(model.elements, states, d.seeds.geometry);     // throws on an unknown id or state
    const fixed = Boolean(d.clutter && d.clutter.fixed);
    if (fixed && !(Number.isInteger(d.cameraStorey) && d.cameraStorey >= 0 && d.cameraStorey < model.storeys.length)) {
      throw new Error('Sahne çizimi uygulanamadı: sabit şantiye nesnelerinin kamera katı sahnede yok.');
    }
    Object.assign(drawSeeds, d.seeds);
    Object.assign(clutterState, d.clutter, { fixed });
    elementStates = states; keepOutPts = discs; fixedStorey = fixed ? d.cameraStorey : null;
    requested = d.requested.slice();
    mixed = (Array.isArray(d.mixed) ? d.mixed : []).map((m) => (m ? { ...m } : null));
    $('sun-el').value = d.sun.elevation; $('sun-az').value = d.sun.azimuth;
    updateSun(d.sun.elevation, d.sun.azimuth);
    applyStates();
  },
};
$('b-gen').addEventListener('click', () => {
  import('./datagen.js').then((m) => m.openGenerator(ctx)).catch((e) => setStatus('Veri üretimi açılamadı: ' + ((e && e.message) || e), 0));
});

// ------------------------------------------------------------------------------------------------ loop
const clock = new THREE.Clock();
let hudT = 0, miniT = 0;
function frame() {
  requestAnimationFrame(frame);
  // sub-steps of at most 50 ms keep the vehicles at their real speed when frames are slow (up to 0.25 s a frame)
  const dt = Math.min(clock.getDelta(), 0.25);
  const now = performance.now();
  if (model && vehicle && world) {
    const keys = keysObj();
    const x0 = vehicle.x, y0 = vehicle.y, z0 = vehicle.z || 0;
    let left = dt;
    while (left > 1e-6) {
      const hh = Math.min(left, 0.05);
      vehicle.step(keys, hh, world);
      if (vehicleKind === 'ground') odo.stepGround(vehicle.v || 0, vehicle.w || 0, hh);
      left -= hh;
    }
    if (vehicleKind === 'drone') odo.stepPath(Math.hypot(vehicle.x - x0, vehicle.y - y0, (vehicle.z || 0) - z0));
    simT += dt;
    updateCamera(dt);
    if (now - lastPick > 120) { lastPick = now; pickCenter(); }
    imuTick(simT * 1000);
    sensorsTick(now);
  }
  if (now - hudT > 100) { hudT = now; updateHud(); updateImuPanel(); }
  if (model && now - miniT > 150) { miniT = now; drawMini(); }
  if (mats && !generating) { composeFrame(); renderInsets(); }     // the generator draws its own frames meanwhile
  fpsN++;
  const t = performance.now();
  if (t - fpsT > 1000) { fpsVal = Math.round((fpsN * 1000) / (t - fpsT)); fpsN = 0; fpsT = t; }
}

// ------------------------------------------------------------------------------------------------ start
async function start() {
  setStatus('Malzemeler hazırlanıyor…', 0);
  await new Promise((r) => setTimeout(r, 30));
  mats = makeMaterials(renderer);
  imats = instancedMaterials(mats);
  applyQuality();
  updateSun();
  renderLegend();
  renderVehiclePanel();
  frame();
  setStatus('');
  // the samedata copy (12 Dec 2026): an address with ?plan=<name> (and dataset=<name>, autostart=1) runs a shared plan;
  // the page then loads no stored scene and opens no import dialog (datagen.js autostartPlan loads the plan's scene)
  if (new URLSearchParams(location.search).has('plan')) {
    try { await (await import('./datagen.js')).autostartPlan(ctx, location.search); } catch (e) { setStatus('Veri üretimi açılamadı: ' + ((e && e.message) || e), 0); }
    return;
  }
  let last = null;
  try { last = localStorage.getItem('sim3d.scene'); } catch (e) { /* storage may be blocked */ }
  if (last && /^[0-9a-f]{16}$/.test(last)) {
    try { await loadScene(last); return; } catch (e) { /* the stored scene is gone: import again */ }
  }
  setStatus('');
  await openImport();
}
topLevelDone = true;
start().catch((e) => { setStatus('Hata: ' + e.message, 0); throw e; });   // rethrown: boot.js puts it in the HUD
