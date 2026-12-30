// sensors.js -- CMP 728 3D simulator: the page side of the sensors (three.js).
//
// - CLASSES: the label classes of the label camera and of the LiDAR returns (one code per triangle).
// - buildSoup(): the drawn scene as a triangle soup in the LOCAL frame (x, y plan, z up; three.js (x, y, z) is local
//   (x, -z, y)) with a class code per triangle. sensor_worker.js builds lidar.js's BVH from it and casts the beams.
// - CloudView: a THREE.Points cloud of LiDAR returns, coloured by height or by class.
// - makeDepthMaterial() and makeLabelMaterials(): the materials of the depth and label camera insets. They write
//   display colours directly (no lighting, tone mapping or fog).
// - Odometry: wheel odometry of the ground vehicle with a scale error, a gyro bias and noise, so it drifts.

import * as THREE from 'three';

export const CLASSES = [
  { key: 'ground', name: 'Zemin', color: '#8b6b4a' },
  { key: 'slab', name: 'Döşeme', color: '#9aa4b1' },
  { key: 'beam', name: 'Kiriş', color: '#55657c' },
  { key: 'column', name: 'Kolon', color: '#e0a33b' },
  { key: 'wall', name: 'Perde', color: '#b4532a' },
  { key: 'stair', name: 'Merdiven ve diğer', color: '#7c5cbf' },
  { key: 'panel', name: 'Kalıp paneli', color: '#2a78d6' },
  { key: 'formwork', name: 'Kadron ve kelepçe', color: '#12a1a1' },
  { key: 'rebar', name: 'Filiz ve etriye', color: '#e34948' },
  { key: 'prop', name: 'Dikme', color: '#1baf7a' },
  { key: 'kicker', name: 'Filiz kaidesi', color: '#d4c334' },          // a yellow ACES can show exactly
  { key: 'material', name: 'Malzeme ve yığın', color: '#f08ab5' },      // site clutter (clutter.js)
  { key: 'worker', name: 'İşçi', color: '#ffffff' },
];
export const CLS = Object.fromEntries(CLASSES.map((c, i) => [c.key, i]));
export const SECTORS_TR = ['önde', 'sol önde', 'solda', 'sol arkada', 'arkada', 'sağ arkada', 'sağda', 'sağ önde'];

const srgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

// The scene is drawn into a render target and OutputPass shows it through three r170's ACES filmic tone mapping (at
// the renderer's exposure) and the sRGB transfer, points included. displayToScene inverts that chain, so a point
// coloured with its result shows the given display colour exactly (the legend's and the label camera's colours).
const ACES_IN = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]];     // rows
const ACES_OUT = [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]];
function inv3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
  return [[A / det, (c * h - b * i) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [C / det, (b * g - a * h) / det, (a * e - b * d) / det]];
}
const IN_INV = inv3(ACES_IN), OUT_INV = inv3(ACES_OUT);
const mul3v = (m, v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const eotf = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
function rrtInv(y) {
  // the positive root of (1 - 0.983729 y) v^2 + (0.0245786 - 0.432951 y) v - (0.000090537 + 0.238081 y) = 0
  const yy = Math.min(Math.max(y, -0.00038), 1 / 0.983729 - 1e-4);
  const A = 1 - 0.983729 * yy, B = 0.0245786 - 0.432951 * yy, C = -(0.000090537 + 0.238081 * yy);
  return Math.max(0, (-B + Math.sqrt(Math.max(0, B * B - 4 * A * C))) / (2 * A));
}
/** [r, g, b] (scene linear) that OutputPass shows as the sRGB display colour rgb (0..1 each). */
export function displayToSceneRGB(rgb, exposure = 0.9) {
  const v = mul3v(OUT_INV, rgb.map(eotf)).map(rrtInv);
  return mul3v(IN_INV, v).map((c) => (c * 0.6) / exposure);
}
export const displayToScene = (hex, exposure = 0.9) => displayToSceneRGB(srgb(hex), exposure);

/**
 * entries: [{mesh, cls} | {mesh, triCls}] (triCls: one class per triangle of a non-indexed mesh), each with an optional
 * dz (m) added to every z: -0.002 for the meshes whose tops lie in a slab's top face, so the slab is the nearer face
 * from above (a beam's top would otherwise tie with the floor). Instanced meshes are expanded instance by instance. Returns {positions: Float32Array (9 per triangle, local frame), ids: Int32Array
 * (class per triangle), count}.
 */
export function buildSoup(entries) {
  const plans = [];
  let n = 0;
  for (const e of entries) {
    const g = e.mesh && e.mesh.geometry;
    if (!g || !g.attributes.position) continue;
    const idx = g.index ? g.index.array : null;
    const tris = Math.floor((idx ? idx.length : g.attributes.position.count) / 3);
    const copies = e.mesh.isInstancedMesh ? e.mesh.count : 1;
    plans.push({ e, idx, tris, copies });
    n += tris * copies;
  }
  const positions = new Float32Array(n * 9), ids = new Int32Array(n);
  const M = new THREE.Matrix4(), I = new THREE.Matrix4();
  let t = 0;
  for (const { e, idx, tris, copies } of plans) {
    const mesh = e.mesh, pos = mesh.geometry.attributes.position;
    mesh.updateWorldMatrix(true, false);
    const nv = pos.count, base = new Float32Array(nv * 3), dz = e.dz || 0;
    for (let i = 0; i < nv; i++) { base[3 * i] = pos.getX(i); base[3 * i + 1] = pos.getY(i); base[3 * i + 2] = pos.getZ(i); }
    for (let c = 0; c < copies; c++) {
      if (mesh.isInstancedMesh) { mesh.getMatrixAt(c, I); M.multiplyMatrices(mesh.matrixWorld, I); } else M.copy(mesh.matrixWorld);
      const m = M.elements;
      for (let k = 0; k < tris; k++, t++) {
        for (let j = 0; j < 3; j++) {
          const vi = idx ? idx[3 * k + j] : 3 * k + j;
          const x = base[3 * vi], y = base[3 * vi + 1], z = base[3 * vi + 2];
          const o = t * 9 + j * 3;
          positions[o] = m[0] * x + m[4] * y + m[8] * z + m[12];             // local x = three x
          positions[o + 1] = -(m[2] * x + m[6] * y + m[10] * z + m[14]);     // local y = -three z
          positions[o + 2] = m[1] * x + m[5] * y + m[9] * z + m[13] + dz;    // local z = three y
        }
        ids[t] = e.triCls ? e.triCls[k] : e.cls;
      }
    }
  }
  return { positions, ids, count: t };
}

// the height ramp: one hue (blue), dark low to light high
const RAMP = [srgb('#1d3b78'), srgb('#2a63b8'), srgb('#5b9be0'), srgb('#a9d0f5')];
function rampAt(t, out) {
  const s = Math.min(1, Math.max(0, t)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(s)), f = s - i;
  for (let k = 0; k < 3; k++) out[k] = RAMP[i][k] + (RAMP[i + 1][k] - RAMP[i][k]) * f;
  return out;
}
// the ramp as scene colours, 256 steps
const RAMP_N = 256;
function rampLut(exposure) {
  const lut = new Float32Array(RAMP_N * 3), tmp = [0, 0, 0];
  for (let i = 0; i < RAMP_N; i++) lut.set(displayToSceneRGB(rampAt(i / (RAMP_N - 1), tmp), exposure), 3 * i);
  return lut;
}

export class CloudView {
  /** exposure: the renderer's toneMappingExposure, so the points show their display colours (displayToScene). */
  constructor(scene, capacity, size, fixedColor = null, exposure = 0.9) {
    this.capacity = capacity;
    this.fixed = fixedColor ? displayToScene(fixedColor, exposure) : null;
    this.lut = rampLut(exposure);
    const g = new THREE.BufferGeometry();
    this.pos = new Float32Array(capacity * 3);
    this.col = new Float32Array(capacity * 3);
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(this.col, 3).setUsage(THREE.DynamicDrawUsage));
    g.setDrawRange(0, 0);
    // the colours are compensated for OutputPass's tone mapping (above); AO still darkens points in creases
    this.points = new THREE.Points(g, new THREE.PointsMaterial({ size, vertexColors: true, sizeAttenuation: true, fog: false }));
    this.points.frustumCulled = false;
    this.points.visible = false;
    this.count = 0;
    this.linear = CLASSES.map((c) => displayToScene(c.color, exposure));
    scene.add(this.points);
  }

  /** points: local frame, 3 per return; ids: class codes; zRange: [low, high] of the height ramp. */
  set(points, ids, count, mode, zRange) {
    const n = Math.min(count, this.capacity), p = this.pos, c = this.col, lut = this.lut, L1 = RAMP_N - 1;
    const z0 = zRange[0], dz = Math.max(0.5, zRange[1] - zRange[0]);
    const fx = this.fixed, byClass = mode === 'class', lin = this.linear, other = lin[CLS.stair];
    for (let i = 0; i < n; i++) {
      const x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
      p[3 * i] = x; p[3 * i + 1] = z; p[3 * i + 2] = -y;
      if (fx) { c[3 * i] = fx[0]; c[3 * i + 1] = fx[1]; c[3 * i + 2] = fx[2]; continue; }
      if (byClass) {
        const k = lin[ids[i]] || other;
        c[3 * i] = k[0]; c[3 * i + 1] = k[1]; c[3 * i + 2] = k[2];
      } else {
        const j = 3 * Math.max(0, Math.min(L1, Math.round(((z - z0) / dz) * L1)));
        c[3 * i] = lut[j]; c[3 * i + 1] = lut[j + 1]; c[3 * i + 2] = lut[j + 2];
      }
    }
    const g = this.points.geometry;
    for (const a of [g.attributes.position, g.attributes.color]) {   // upload only the points drawn
      a.clearUpdateRanges();
      a.addUpdateRange(0, 3 * n);
      a.needsUpdate = n > 0;
    }
    g.setDrawRange(0, n);
    this.count = n;
  }

  clear() { this.points.geometry.setDrawRange(0, 0); this.count = 0; }
}

const VS = /* glsl */`
#include <common>
varying float vDepth;
#ifdef CLS_ATTR
attribute float cls;
varying float vCls;
#endif
void main() {
  #ifdef CLS_ATTR
  vCls = cls;
  #endif
  #include <begin_vertex>
  #include <project_vertex>
  vDepth = - mvPosition.z;
}`;

/** Depth image: light near, dark far, black beyond maxRange (m). */
export function makeDepthMaterial(maxRange = 30) {
  return new THREE.ShaderMaterial({
    uniforms: { uMax: { value: maxRange } },
    vertexShader: VS,
    fragmentShader: /* glsl */`
uniform float uMax;
varying float vDepth;
void main() {
  float t = clamp(vDepth / uMax, 0.0, 1.0);
  float v = vDepth > uMax ? 0.0 : mix(0.95, 0.07, sqrt(t));
  gl_FragColor = vec4(v * 0.98, v, v * 1.03, 1.0);
}`,
    side: THREE.DoubleSide,
  });
}

/**
 * {attr: material reading the per-vertex `cls` attribute, byClass: one unlit material per class with the depth tiers,
 * flat: the same per class without any depth offset, for a mesh drawn without one (app.js userData.flat)}.
 */
export function makeLabelMaterials() {
  const pal = CLASSES.map((c) => new THREE.Vector3(...srgb(c.color)));
  // depth offsets as in the beauty materials (materials.js): beams, panels and stairs in the same tiers; columns and
  // walls, which share this one material, get a slope-free offset so that their flush faces never flicker
  const tier = (factor, units) => ({ polygonOffset: true, polygonOffsetFactor: factor, polygonOffsetUnits: units });
  const OFFSET = { [CLS.beam]: tier(2, 6), [CLS.panel]: tier(1, 4), [CLS.stair]: tier(1, 2) };
  const attr = new THREE.ShaderMaterial({
    defines: { CLS_ATTR: 1 },
    uniforms: { uPalette: { value: pal } },
    vertexShader: VS,
    fragmentShader: /* glsl */`
uniform vec3 uPalette[${CLASSES.length}];
varying float vCls;
void main() { gl_FragColor = vec4(uPalette[int(vCls + 0.5)], 1.0); }`,
    side: THREE.DoubleSide,
    ...tier(0, 16),
  });
  const flatOf = (v, offset) => new THREE.ShaderMaterial({
    uniforms: { uColor: { value: v } },
    vertexShader: VS,
    fragmentShader: /* glsl */`
uniform vec3 uColor;
void main() { gl_FragColor = vec4(uColor, 1.0); }`,
    side: THREE.DoubleSide,
    ...(offset || {}),
  });
  const byClass = pal.map((v, i) => flatOf(v, OFFSET[i]));
  // the same with no depth offset, for a mesh drawn without one (app.js userData.flat: the ceiling formwork)
  const flat = pal.map((v) => flatOf(v, null));
  return { attr, byClass, flat };
}

function gauss(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/** Wheel odometry with a 1 % scale error, a small gyro bias and white noise (it drifts, as real odometry does). */
export class Odometry {
  constructor(rng) { this.rng = rng; this.reset(0, 0, 0); }
  reset(x, y, yaw) {
    this.x = x; this.y = y; this.yaw = yaw; this.dist = 0;
    this.scale = 1 + 0.01 * gauss(this.rng);
    this.bias = 0.004 * gauss(this.rng);                               // rad/s
  }
  stepGround(v, w, dt) {
    if (!(dt > 0)) return;
    const vm = v * this.scale * (1 + 0.02 * gauss(this.rng)), wm = w + this.bias + 0.01 * gauss(this.rng);
    this.yaw += wm * dt;
    this.x += vm * Math.cos(this.yaw) * dt;
    this.y += vm * Math.sin(this.yaw) * dt;
    this.dist += Math.abs(v) * dt;
  }
  stepPath(d) { if (d > 0 && Number.isFinite(d)) this.dist += d; }
}

/**
 * Distances from the vehicle centre (pose: the pose the scan was taken from) to the nearest 2D LiDAR return per
 * 45-degree sector of the body frame; zBand [low, high] (local z) keeps only returns at those heights.
 */
export function sectorDistances(points, count, pose, n = 8, zBand = null) {
  const out = new Array(n).fill(Infinity);
  const c = Math.cos(-pose.yaw), s = Math.sin(-pose.yaw), w = (2 * Math.PI) / n;
  for (let i = 0; i < count; i++) {
    if (zBand && (points[3 * i + 2] < zBand[0] || points[3 * i + 2] > zBand[1])) continue;
    const dx = points[3 * i] - pose.x, dy = points[3 * i + 1] - pose.y;
    const bx = dx * c - dy * s, by = dx * s + dy * c;
    const k = ((Math.round(Math.atan2(by, bx) / w) % n) + n) % n;
    const d = Math.hypot(bx, by);
    if (d < out[k]) out[k] = d;
  }
  return out;
}
