// datagen_render.js -- CMP 728 3D simulator, data generation: the offscreen renders (DATAGEN_DESIGN.md §4, §8;
// DATAGEN_PLAN.md Task 7). Browser only (three.js, WebGL 2), loaded by dynamic import, so the page works without it.
//
// createRenderer(ctx) draws the page's scene (ctx: app.js's data-generation state) from a crop-rule pose
// (datagen_math.js) at exactly 1920 x 1080 with the frozen pinhole camera, whatever the pane's size:
// - render(pose, settings): the image as the page draws it, through a composer of its own (RenderPass, GTAOPass with
//   the page's parameters and a seeded noise, OutputPass into an 8-bit target), at settings.exposure; then the label
//   passes. renderLabels(pose) runs the label passes alone (pose tries).
// - The label passes use the label camera's vertex shader and depth-offset tiers (sensors.js makeLabelMaterials) and no
//   anti-aliasing: the class (index / 255) and the instance id + 1 (two bytes) go into one RGBA8 target, read back
//   asynchronously, and vDepth (m along the optical axis) into a float target. The sky, the vehicle models and the
//   point clouds are hidden there: a sky pixel has class 255, id 0 and depth 0. Ids come from the meshes' 'eid'
//   (per vertex) and 'ieid' (per instance) attributes; the ground has none (id 0).
// - renderPrism(element, storey, pose): (the returned buffer is reused: it holds until the next call) the depth of the element's BIM prism (its obb from storey.floor_top to
//   storey.soffit, the same for every state) drawn alone, 0 elsewhere: visibleShare's reference.
// - renderSolo(elementId, pose, rect): the instance pass with every other id discarded; resolves to the element's drawn-parts
//   pixel count inside rect ([u0, v0, u1, v1) image pixels, default the whole frame; only that part is read back; parts share = its pixels in inst inside the same rect / this). A plan call: Task 8 computes it for the target and the
//   crop candidates only, and records null for the other instances.
// Buffers are FRAME_W x FRAME_H, row-major, bottom row first (WebGL's order, as server.py's frame body takes them): rgba
// Uint8Array (4 per pixel, the displayed sRGB), sem Uint8Array (sensors.CLASSES index, 255 sky), inst Uint16Array
// (element id + 1, 0 none), depth and prism Float32Array (m, 0 none). Calls run one at a time, in call order.

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { SimplexNoise } from 'three/addons/math/SimplexNoise.js';
import * as SN from './sensors.js';
import { mulberry32 } from './stages.js';
import { FRAME_W as W, FRAME_H as H, FOV_DEG, DEFAULT_CAMERA, projectionElements, toThreeCamera, poseMatrix, projectPoint, obbCorners } from './datagen_math.js';

/** The seed of the ambient occlusion's denoise noise (GTAOPass draws its own with Math.random on every page load). */
export const AO_SEED = 20261130;
const MAX_ID = 65534;                                    // inst holds id + 1 in 16 bits
const SKY = new THREE.Color().setRGB(1, 0, 0, THREE.LinearSRGBColorSpace);   // class 255, id 0
const NONE = new THREE.Color(0, 0, 0);
const UP = new THREE.Vector3(0, 1, 0);

// GTAOPass.generateNoise, from a seeded SimplexNoise
function seededNoise(seed, size = 64) {
  const simplex = new SimplexNoise({ random: mulberry32(seed) });
  const data = new Uint8Array(size * size * 4);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      const o = (i * size + j) * 4;
      data[o] = (simplex.noise(i, j) * 0.5 + 0.5) * 255;
      data[o + 1] = (simplex.noise(i + size, j) * 0.5 + 0.5) * 255;
      data[o + 2] = (simplex.noise(i, j + size) * 0.5 + 0.5) * 255;
      data[o + 3] = (simplex.noise(i + size, j + size) * 0.5 + 0.5) * 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

// OutputPass into a target of its own (the 8-bit image), with no swap of the composer's buffers
class OutputInto extends OutputPass {
  constructor(target) { super(); this.target = target; this.needsSwap = false; }
  render(renderer, writeBuffer, readBuffer) { super.render(renderer, this.target, readBuffer); }
}

// the label camera's vertex shader plus the element id: 'eid' per vertex, 'ieid' per instance, else uId (-1: none)
const ID_HEAD = `
#if defined(EID_ATTR)
attribute float eid;
#elif defined(IEID_ATTR)
attribute float ieid;
#endif
uniform float uId;
varying float vId;
`;
const ID_MAIN = `void main() {
#if defined(EID_ATTR)
  vId = eid;
#elif defined(IEID_ATTR)
  vId = ieid;
#else
  vId = uId;
#endif`;
const ID_FS = `
uniform float uCls;
uniform float uSolo;
uniform float uDepthOut;
varying float vId;
varying float vDepth;
#ifdef CLS_ATTR
varying float vCls;
#endif
void main() {
  float id = floor(vId + 0.5);
  if (uSolo >= 0.0 && id != uSolo) discard;
  if (uDepthOut > 0.5) {
    gl_FragColor = vec4(vDepth, 0.0, 0.0, 1.0);
    return;
  }
#ifdef CLS_ATTR
  float c = floor(vCls + 0.5);
#else
  float c = uCls;
#endif
  float v = id + 1.0;
  float hi = floor(v / 256.0);
  gl_FragColor = vec4(c / 255.0, (v - 256.0 * hi) / 255.0, hi / 255.0, 1.0);
}`;

/** The offscreen renderer of the data generator (see the header). ctx: app.js's ctx. */
export function createRenderer(ctx, camera = DEFAULT_CAMERA) {
  const renderer = ctx.renderer, scene = ctx.scene3;
  const cam = new THREE.PerspectiveCamera(FOV_DEG, W / H, 0.05, 4000);
  // the camera's own intrinsics (fx != fy, off-centre c): set once; the aspect and fov are never touched again
  cam.projectionMatrix.set(...projectionElements(camera, 0.05, 4000));
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();

  // the image: the page's pipeline at 1920 x 1080, pixel ratio 1 (app.js composeFrame)
  const rtScene = new THREE.WebGLRenderTarget(W, H, { samples: 4, type: THREE.HalfFloatType, resolveDepthBuffer: false });
  const rtPost = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false });
  const rtImage = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, depthBuffer: false });
  const composer = new EffectComposer(renderer, rtPost);
  composer.renderTarget2.dispose();
  composer.renderTarget2 = rtScene;
  composer.setPixelRatio(1);
  composer.renderToScreen = false;
  composer.addPass(new RenderPass(scene, cam));
  const gtao = new GTAOPass(scene, cam, W, H);
  gtao.blendIntensity = ctx.gtaoParams.blendIntensity;
  gtao.updateGtaoMaterial(ctx.gtaoParams.ao);
  gtao.updatePdMaterial(ctx.gtaoParams.pd);
  gtao.pdNoiseTexture.dispose();
  gtao.pdNoiseTexture = seededNoise(AO_SEED);
  gtao.pdMaterial.uniforms.tNoise.value = gtao.pdNoiseTexture;
  // GTAOPass clears its normal and depth target with renderer.clear(), which keeps the write masks the scene's last
  // draw left: a material without depth writes (the sky's) would leave the previous pose's depth in it
  const gtaoRender = gtao.render.bind(gtao);
  gtao.render = (r, ...rest) => {
    r.state.buffers.color.setMask(true);
    r.state.buffers.depth.setMask(true);
    gtaoRender(r, ...rest);
  };
  composer.addPass(gtao);
  composer.addPass(new OutputInto(rtImage));

  // the label passes: no multisampling; a depth buffer each
  const exact = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
  const rtLabel = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, ...exact });
  const rtDepth = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, ...exact });
  const LM = SN.makeLabelMaterials();
  if (!LM.attr.vertexShader.includes('void main() {')) throw new Error('sensors.js: the label shader has no main()');
  const idVS = ID_HEAD + LM.attr.vertexShader.replace('void main() {', ID_MAIN);
  const shared = { uSolo: { value: -1 }, uDepthOut: { value: 0 } };
  const mats = new Map();
  // one material per id source, class and depth tier, the tier as the label inset takes it (app.js renderInsets)
  // flat: a mesh drawn with no depth offset (app.js userData.flat: the ceiling formwork) gets none here either
  function idMaterial(source, cls, clsAttr, flat = false) {
    const key = `${source}|${clsAttr ? 'attr' : cls}${flat ? '|flat' : ''}`;
    if (!mats.has(key)) {
      const tierOf = flat ? { polygonOffset: false, polygonOffsetFactor: 0, polygonOffsetUnits: 0 }
        : clsAttr ? LM.attr : LM.byClass[cls] || LM.byClass[SN.CLS.stair];
      const defines = clsAttr ? { CLS_ATTR: 1 } : {};
      if (source === 'eid') defines.EID_ATTR = 1;
      if (source === 'ieid') defines.IEID_ATTR = 1;
      mats.set(key, new THREE.ShaderMaterial({
        defines, vertexShader: idVS, fragmentShader: ID_FS, side: THREE.DoubleSide,
        uniforms: { uCls: { value: cls }, uId: { value: -1 }, uSolo: shared.uSolo, uDepthOut: shared.uDepthOut },
        polygonOffset: tierOf.polygonOffset, polygonOffsetFactor: tierOf.polygonOffsetFactor,
        polygonOffsetUnits: tierOf.polygonOffsetUnits,
      }));
    }
    return mats.get(key);
  }
  function materialFor(mesh, isGround) {
    const a = mesh.geometry.attributes;
    const source = mesh.isInstancedMesh ? (a.ieid ? 'ieid' : null) : (a.eid ? 'eid' : null);
    if (!source && !isGround) throw new Error(`a drawn mesh has no element ids (class ${mesh.userData.cls})`);
    const clsAttr = Boolean(mesh.userData.clsAttr);
    return idMaterial(source || 'none', clsAttr ? 0 : (mesh.userData.cls ?? SN.CLS.stair), clsAttr, Boolean(mesh.userData.flat));
  }

  const prismScene = new THREE.Scene();
  const prismBox = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), idMaterial('none', 0, false));
  prismScene.add(prismBox);

  let depthScratch = null;            // 4 floats per pixel: the depth read, and the prism's rectangle
  let prismOut = null;                // the prism's depth, W x H: one buffer for every renderPrism call
  let labScratch = null;              // 4 bytes per pixel: renderSolo's read
  const setCamera = (pose) => {
    if (![pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg, pose.roll_deg].every(Number.isFinite)) {
      throw new Error(`not a pose: ${JSON.stringify(pose)}`);
    }
    const t = toThreeCamera(pose);
    cam.position.fromArray(t.position);
    cam.quaternion.fromArray(t.quaternion);
    cam.updateMatrixWorld(true);
  };
  // hides the visible objects matching hide(o); returns the function that shows them again
  const hideWhere = (objects, hide) => {
    const hidden = objects.filter((o) => o && o.visible && hide(o));
    hidden.forEach((o) => { o.visible = false; });
    return () => hidden.forEach((o) => { o.visible = true; });
  };
  // a target cleared to color (alpha), whatever write masks the last draw left (renderer.clear does not reset them)
  const clearTarget = (target, color, alpha) => {
    renderer.setRenderTarget(target);
    renderer.setClearColor(color, alpha);
    renderer.state.buffers.color.setMask(true);
    renderer.state.buffers.depth.setMask(true);
    renderer.clear(true, true, true);
  };
  // runs draw() with the renderer's clear colour and autoClear restored after, and back on the canvas
  function withRendererState(draw) {
    const clear = new THREE.Color(), alpha = renderer.getClearAlpha(), autoClear = renderer.autoClear;
    const exposure = renderer.toneMappingExposure, override = scene.overrideMaterial;
    renderer.getClearColor(clear);
    try {
      renderer.autoClear = false;
      scene.overrideMaterial = null;
      return draw();
    } finally {
      shared.uSolo.value = -1;
      shared.uDepthOut.value = 0;
      scene.overrideMaterial = override;
      renderer.toneMappingExposure = exposure;
      renderer.autoClear = autoClear;
      renderer.setRenderTarget(null);
      renderer.setClearColor(clear, alpha);
    }
  }
  function checkScene() {
    if (!ctx.model) throw new Error('no scene is loaded');
    let max = ctx.model.elements.length - 1;
    for (const e of ctx.extraEls || []) max = Math.max(max, e.id);
    for (const it of ctx.clutterItems || []) for (const id of it.propIds || []) max = Math.max(max, id);
    if (max > MAX_ID) throw new RangeError(`instance id ${max} does not fit the 16-bit instance map`);
  }
  // one label pass into target: solo >= 0 keeps that id only; depthOut writes vDepth instead of class and id
  function drawLabels(target, solo, depthOut) {
    const roots = new Set([ctx.buildingGroup, ctx.partsGroup, ctx.clutterGroup, ctx.ground].filter(Boolean));
    const meshes = [];
    for (const g of [ctx.buildingGroup, ctx.partsGroup, ctx.clutterGroup]) if (g) g.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const show = hideWhere(scene.children, (o) => !roots.has(o) && !o.isLight);      // sky, vehicles, clouds, others
    const saved = meshes.map((m) => [m, m.material]);
    if (ctx.ground) saved.push([ctx.ground, ctx.ground.material]);
    try {
      for (const m of meshes) m.material = materialFor(m, false);
      if (ctx.ground) ctx.ground.material = materialFor(ctx.ground, true);
      withRendererState(() => {
        shared.uSolo.value = solo;
        shared.uDepthOut.value = depthOut ? 1 : 0;
        clearTarget(target, depthOut ? NONE : SKY, depthOut ? 0 : 1);
        renderer.render(scene, cam);
      });
    } finally {
      for (const [m, mat] of saved) m.material = mat;
      show();
    }
  }
  // the label passes from the current camera; the synchronous float read comes first, because three.js keeps the
  // pixel-pack buffer bound while an asynchronous read waits
  // Every read back is synchronous. three's readRenderTargetPixelsAsync polls a fence with setTimeout, and a hidden
  // page (the app's Browser pane not on screen) throttles timers to one a second or less: a run then took about 12 s
  // a frame instead of about 1 s (lead's check, 1 Dec 2026). gl.readPixels gives the same pixels and needs no timer.
  const readNow = (rt, x, y, w, h, buf) => { renderer.readRenderTargetPixels(rt, x, y, w, h, buf); return buf; };

  async function labelsNow() {
    const n = W * H;
    drawLabels(rtDepth, -1, true);
    depthScratch = depthScratch || new Float32Array(4 * n);
    renderer.readRenderTargetPixels(rtDepth, 0, 0, W, H, depthScratch);
    const depth = new Float32Array(n);
    for (let i = 0; i < n; i++) depth[i] = depthScratch[4 * i];
    drawLabels(rtLabel, -1, false);
    const lab = new Uint8Array(4 * n);
    readNow(rtLabel, 0, 0, W, H, lab);
    const sem = new Uint8Array(n), inst = new Uint16Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      sem[i] = lab[j];
      inst[i] = lab[j + 1] | (lab[j + 2] << 8);
    }
    return { sem, inst, depth };
  }

  async function render(pose, settings) {
    checkScene();
    if (ctx.quality !== 'high') ctx.setQuality('high');     // the 'high' preset's shadows (DATAGEN_DESIGN.md §8)
    setCamera(pose);
    const exposure = settings ? settings.exposure : undefined;
    const show = hideWhere([ctx.robotModel, ctx.droneModel, ...ctx.cloudViews.map((c) => c.points)], () => true);
    try {
      withRendererState(() => {
        if (Number.isFinite(exposure)) renderer.toneMappingExposure = exposure;
        renderer.shadowMap.needsUpdate = true;
        renderer.state.buffers.color.setMask(true);
        renderer.state.buffers.depth.setMask(true);
        composer.readBuffer = rtScene;                        // as app.js composeFrame
        composer.writeBuffer = rtPost;
        composer.render(0);
      });
    } finally {
      show();
    }
    const rgba = new Uint8Array(4 * W * H);
    readNow(rtImage, 0, 0, W, H, rgba);
    return { rgba, ...(await labelsNow()) };
  }

  async function renderLabels(pose) {
    checkScene();
    setCamera(pose);
    return labelsNow();
  }

  async function renderPrism(element, storey, pose) {
    const o = element.obb, z0 = Number(storey.floor_top), z1 = Number(storey.soffit);
    if (!o || !(z1 > z0)) throw new Error(`element ${element.id}: no obb or no height for its prism`);
    prismOut = prismOut || new Float32Array(W * H);
    const out = prismOut.fill(0);
    // the pixels the prism can cover: its 8 corners projected, 2 px round; the whole frame if one is not in front
    const R = poseMatrix(pose), C = [pose.x, pose.y, pose.z];
    const uv = obbCorners(o).flatMap(([x, y]) => [projectPoint(R, C, [x, y, z0], camera), projectPoint(R, C, [x, y, z1], camera)]);
    let u0 = 0, v0 = 0, u1 = W, v1 = H;
    if (uv.every(Boolean)) {
      u0 = Math.max(0, Math.floor(Math.min(...uv.map((p) => p[0]))) - 2);
      u1 = Math.min(W, Math.ceil(Math.max(...uv.map((p) => p[0]))) + 2);
      v0 = Math.max(0, Math.floor(Math.min(...uv.map((p) => p[1]))) - 2);
      v1 = Math.min(H, Math.ceil(Math.max(...uv.map((p) => p[1]))) + 2);
      if (u1 <= u0 || v1 <= v0) return out;                 // out of the frame
    }
    setCamera(pose);
    prismBox.position.set(o.cx, (z0 + z1) / 2, -o.cy);
    prismBox.quaternion.setFromAxisAngle(UP, Math.atan2(o.uy, o.ux));
    prismBox.scale.set(2 * o.a, z1 - z0, 2 * o.b);
    prismBox.updateMatrixWorld(true);
    withRendererState(() => {
      shared.uDepthOut.value = 1;
      clearTarget(rtDepth, NONE, 0);
      renderer.render(prismScene, cam);
    });
    depthScratch = depthScratch || new Float32Array(4 * W * H);
    const w = u1 - u0, h = v1 - v0, y0 = H - v1, buf = depthScratch;   // GL rows count from the bottom
    renderer.readRenderTargetPixels(rtDepth, u0, y0, w, h, buf);
    for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) out[(y0 + r) * W + u0 + c] = buf[4 * (r * w + c)];
    return out;
  }

  // rect: [u0, v0, u1, v1) in image pixels, top-down (default the whole frame): only that rectangle is read back
  async function renderSolo(elementId, pose, rect = null) {
    checkScene();
    setCamera(pose);
    drawLabels(rtLabel, elementId, false);
    const u0 = rect ? Math.max(0, Math.floor(rect[0])) : 0, v0 = rect ? Math.max(0, Math.floor(rect[1])) : 0;
    const u1 = rect ? Math.min(W, Math.ceil(rect[2])) : W, v1 = rect ? Math.min(H, Math.ceil(rect[3])) : H;
    if (u1 <= u0 || v1 <= v0) return 0;
    labScratch = labScratch || new Uint8Array(4 * W * H);
    const w = u1 - u0, h = v1 - v0;
    const lab = labScratch.subarray(0, 4 * w * h);
    readNow(rtLabel, u0, H - v1, w, h, lab);
    const want = elementId + 1;
    let n = 0;
    for (let j = 0; j < 4 * w * h; j += 4) if ((lab[j + 1] | (lab[j + 2] << 8)) === want) n++;
    return n;
  }

  function dispose() {
    for (const p of composer.passes) p.dispose();           // GTAO: its targets and noise, the seeded one included
    gtao.gtaoMaterial.dispose();                            // left out by GTAOPass.dispose
    gtao.blendMaterial.dispose();
    composer.dispose();                                     // rtPost and rtScene
    for (const t of [rtImage, rtLabel, rtDepth]) t.dispose();
    for (const m of mats.values()) m.dispose();
    prismBox.geometry.dispose();
    LM.attr.dispose();
    LM.byClass.forEach((m) => m.dispose());
    LM.flat.forEach((m) => m.dispose());
  }

  // one call at a time: the passes share their targets and the renderer's state
  let queue = Promise.resolve();
  const serial = (fn) => (...args) => {
    const run = queue.then(() => fn(...args));
    queue = run.then(() => undefined, () => undefined);
    return run;
  };
  return { render: serial(render), renderLabels: serial(renderLabels), renderPrism: serial(renderPrism),
    renderSolo: serial(renderSolo), dispose: serial(dispose) };
}
