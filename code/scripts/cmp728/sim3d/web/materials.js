// materials.js -- CMP 728 3D simulator: procedural PBR materials (no image files are downloaded or read).
//
// Every texture is drawn here on a canvas from seeded noise: concrete with formwork-panel joints and tie holes, a
// trowelled floor slab, film-faced and raw plywood, timber, painted steel, ribbed rebar and site soil. Each
// material gets a colour map, a roughness map and a normal map derived from a height field. The scene's uv are in
// metres (box projection), so `repeat` sets the size of one texture tile in metres.

import * as THREE from 'three';

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// tileable value noise: a lattice of size `cells`, smoothly interpolated, wrapped at the edges
function valueNoise(n, cells, rand) {
  const lat = new Float32Array(cells * cells);
  for (let i = 0; i < lat.length; i++) lat[i] = rand();
  const out = new Float32Array(n * n);
  const s = cells / n;
  for (let y = 0; y < n; y++) {
    const fy = y * s, y0 = Math.floor(fy), ty = fy - y0, y1 = (y0 + 1) % cells;
    const sy = ty * ty * (3 - 2 * ty);
    for (let x = 0; x < n; x++) {
      const fx = x * s, x0 = Math.floor(fx), tx = fx - x0, x1 = (x0 + 1) % cells;
      const sx = tx * tx * (3 - 2 * tx);
      const a = lat[y0 * cells + x0], b = lat[y0 * cells + x1], c = lat[y1 * cells + x0], d = lat[y1 * cells + x1];
      out[y * n + x] = (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy;
    }
  }
  return out;
}

function fbm(n, base, octaves, rand) {
  const out = new Float32Array(n * n);
  let amp = 1, total = 0, cells = base;
  for (let o = 0; o < octaves; o++) {
    const v = valueNoise(n, cells, rand);
    for (let i = 0; i < out.length; i++) out[i] += amp * v[i];
    total += amp; amp *= 0.5; cells *= 2;
    if (cells > n) break;
  }
  for (let i = 0; i < out.length; i++) out[i] /= total;
  return out;
}

function canvasTexture(n, fill, srgb, renderer, repeatMetres) {
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const g = c.getContext('2d');
  const img = g.createImageData(n, n);
  fill(img.data);
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  t.repeat.set(1 / repeatMetres, 1 / repeatMetres);
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  return t;
}

// normal map (OpenGL convention, green = +v, as three.js expects) from a tileable height field (Sobel), strength in
// "pixels of height"
function normalFromHeight(h, n, strength) {
  const out = new Uint8ClampedArray(n * n * 4);
  const at = (x, y) => h[((y + n) % n) * n + ((x + n) % n)];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const dx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const dy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      // n = (-dh/du, -dh/dv, 1); canvas rows run down and flipY puts row 0 at v = 1, so -dh/dv = +dy
      let nx = -dx * strength, ny = dy * strength, nz = 1;
      const l = Math.hypot(nx, ny, nz);
      nx /= l; ny /= l; nz /= l;
      const i = (y * n + x) * 4;
      out[i] = (nx * 0.5 + 0.5) * 255; out[i + 1] = (ny * 0.5 + 0.5) * 255; out[i + 2] = (nz * 0.5 + 0.5) * 255;
      out[i + 3] = 255;
    }
  }
  return out;
}

function makeSet(renderer, n, repeat, seed, build) {
  // build(rand) -> {albedo: (i) => [r, g, b] in 0..1, height: Float32Array, rough: (i) => 0..1, normalStrength}
  const rand = mulberry32(seed);
  const m = build(rand);
  const map = canvasTexture(n, (d) => {
    for (let i = 0; i < n * n; i++) {
      const [r, g, b] = m.albedo(i);
      d[i * 4] = r * 255; d[i * 4 + 1] = g * 255; d[i * 4 + 2] = b * 255; d[i * 4 + 3] = 255;
    }
  }, true, renderer, repeat);
  const rough = canvasTexture(n, (d) => {
    for (let i = 0; i < n * n; i++) {
      const v = m.rough(i) * 255;
      d[i * 4] = v; d[i * 4 + 1] = v; d[i * 4 + 2] = v; d[i * 4 + 3] = 255;
    }
  }, false, renderer, repeat);
  const nm = normalFromHeight(m.height, n, m.normalStrength);
  const normal = canvasTexture(n, (d) => d.set(nm), false, renderer, repeat);
  return { map, roughnessMap: rough, normalMap: normal };
}

const mix = (a, b, t) => a + (b - a) * t;
const clamp01 = (v) => Math.min(1, Math.max(0, v));

// --- concrete walls and columns: 2.4 m tile with panel joints (1.2 m), tie holes and pours ----------------
function concreteSet(renderer, seed, tone) {
  const n = 1024, tile = 2.4;
  return makeSet(renderer, n, tile, seed, (rand) => {
    const low = fbm(n, 4, 4, rand), mid = fbm(n, 24, 4, rand), fine = fbm(n, 192, 2, rand);
    const streak = fbm(n, 6, 3, rand);
    const height = new Float32Array(n * n);
    const pores = new Float32Array(n * n);
    for (let k = 0; k < n * 3; k++) {                               // pores and small blow holes (2-5 mm)
      const x = Math.floor(rand() * n), y = Math.floor(rand() * n), r = 0.8 + rand() * 1.4;
      for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
        const d = Math.hypot(dx, dy);
        if (d <= r) pores[((y + dy + n) % n) * n + ((x + dx + n) % n)] = Math.max(pores[((y + dy + n) % n) * n + ((x + dx + n) % n)], 1 - d / (r + 0.01));
      }
    }
    const px = n / tile;                                             // pixels per metre
    const joint = (v, period) => { const d = Math.abs(((v % period) + period) % period); return Math.min(d, period - d); };
    const tieR = 0.017 * px;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const jx = joint(x, 1.2 * px), jy = joint(y, 0.6 * px * 2);
        const seam = Math.max(0, 1 - Math.min(jx, jy) / 2.0);       // 2 px joint lines
        const tx = joint(x - 0.3 * px, 0.6 * px), ty = joint(y - 0.3 * px, 0.6 * px);
        const tie = Math.max(0, 1 - Math.hypot(tx, ty) / tieR);
        height[i] = 0.4 * mid[i] + 0.3 * fine[i] - 0.7 * pores[i] + 0.6 * seam - 1.8 * (tie > 0 ? 1 : 0);
      }
    }
    return {
      height, normalStrength: 0.55,
      albedo: (i) => {
        const v = 0.86 + 0.16 * (low[i] - 0.5) + 0.08 * (mid[i] - 0.5) + 0.05 * (fine[i] - 0.5) - 0.18 * pores[i];
        const s = 1 - 0.10 * clamp01((streak[i] - 0.55) * 4) * clamp01(1 - (i / (n * n)) * 0.4);
        const t = v * s;
        return [clamp01(tone[0] * t), clamp01(tone[1] * t), clamp01(tone[2] * t)];
      },
      rough: (i) => clamp01(0.82 + 0.12 * (mid[i] - 0.5) + 0.1 * pores[i]),
    };
  });
}

// --- trowelled floor slab: 4 m tile, dust, swirls, a few dark patches --------------------------------------
function slabSet(renderer, seed) {
  const n = 1024;
  return makeSet(renderer, n, 4.0, seed, (rand) => {
    const low = fbm(n, 5, 4, rand), mid = fbm(n, 40, 3, rand), fine = fbm(n, 256, 1, rand), dust = fbm(n, 12, 3, rand);
    const height = new Float32Array(n * n);
    for (let i = 0; i < n * n; i++) height[i] = 0.06 * mid[i] + 0.35 * fine[i];
    return {
      height, normalStrength: 0.22,
      albedo: (i) => {
        const v = 0.82 + 0.12 * (low[i] - 0.5) + 0.05 * (mid[i] - 0.5) + 0.05 * (fine[i] - 0.5);
        const d = clamp01((dust[i] - 0.45) * 2.5) * 0.09;
        return [clamp01(0.62 * v + d), clamp01(0.60 * v + d * 0.93), clamp01(0.56 * v + d * 0.80)];
      },
      rough: (i) => clamp01(0.88 + 0.08 * (low[i] - 0.5) + 0.06 * (dust[i] - 0.5)),
    };
  });
}

// --- plywood: film-faced (dark brown-red) or raw (light, with grain) ----------------------------------------
function plywoodSet(renderer, seed, film) {
  const n = 1024, tile = 2.5;
  return makeSet(renderer, n, tile, seed, (rand) => {
    const low = fbm(n, 4, 4, rand), grainA = fbm(n, 64, 3, rand), mid = fbm(n, 30, 3, rand);
    const height = new Float32Array(n * n);
    const px = n / tile;
    const joint = (v, period) => { const d = Math.abs(((v % period) + period) % period); return Math.min(d, period - d); };
    const grain = new Float32Array(n * n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const g = Math.sin((x / n) * Math.PI * 2 * 40 + 6.0 * grainA[i] + 3.0 * low[i]);
        grain[i] = g;
        const seam = Math.max(0, 1 - Math.min(joint(x, 1.25 * px), joint(y, 2.5 * px)) / 1.5);
        height[i] = (film ? 0.15 : 0.5) * g * 0.5 + 0.2 * mid[i] - 1.2 * seam;
      }
    }
    return {
      height, normalStrength: film ? 0.5 : 0.8,
      albedo: (i) => {
        if (film) {
          const v = 0.92 + 0.14 * (low[i] - 0.5) + 0.05 * (mid[i] - 0.5);
          const wear = clamp01((mid[i] - 0.62) * 4) * 0.25;
          return [clamp01(0.36 * v + wear * 0.35), clamp01(0.19 * v + wear * 0.27), clamp01(0.13 * v + wear * 0.18)];
        }
        const v = 0.9 + 0.1 * (low[i] - 0.5) + 0.06 * grain[i];
        return [clamp01(0.80 * v), clamp01(0.64 * v), clamp01(0.42 * v)];
      },
      rough: (i) => clamp01((film ? 0.42 : 0.72) + 0.12 * (mid[i] - 0.5)),
    };
  });
}

function timberSet(renderer, seed) {
  const n = 512;
  return makeSet(renderer, n, 1.0, seed, (rand) => {
    const low = fbm(n, 4, 3, rand), gr = fbm(n, 48, 3, rand);
    const height = new Float32Array(n * n), grain = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x;
      grain[i] = Math.sin((x / n) * Math.PI * 2 * 26 + 5 * gr[i]);   // lines along v: along a vertical member
      height[i] = 0.5 * grain[i];
    }
    return {
      height, normalStrength: 0.7,
      albedo: (i) => { const v = 0.9 + 0.12 * (low[i] - 0.5) + 0.07 * grain[i]; return [clamp01(0.74 * v), clamp01(0.56 * v), clamp01(0.34 * v)]; },
      rough: (i) => clamp01(0.7 + 0.1 * (low[i] - 0.5)),
    };
  });
}

function steelSet(renderer, seed) {
  const n = 256;
  return makeSet(renderer, n, 0.5, seed, (rand) => {
    const low = fbm(n, 4, 4, rand), rust = fbm(n, 16, 3, rand);
    const height = new Float32Array(n * n);
    for (let i = 0; i < n * n; i++) height[i] = 0.2 * rust[i];
    return {
      height, normalStrength: 0.4,
      albedo: (i) => { const r = clamp01((rust[i] - 0.6) * 3) * 0.6; const v = 1 + 0.1 * (low[i] - 0.5);
        return [clamp01(mix(1, 0.62, r) * v), clamp01(mix(1, 0.40, r) * v), clamp01(mix(1, 0.26, r) * v)]; },
      rough: (i) => clamp01(0.45 + 0.3 * clamp01((rust[i] - 0.55) * 3)),
    };
  });
}

// ribbed rebar: rust over dark mill scale; ribs as stripes along the bar (v runs along the bar)
function rebarSet(renderer, seed) {
  const n = 256;
  return makeSet(renderer, n, 0.2, seed, (rand) => {
    const rust = fbm(n, 8, 4, rand), fine = fbm(n, 64, 2, rand);
    const height = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const rib = Math.max(0, Math.sin(((y + x * 0.35) / n) * Math.PI * 2 * 9));
      height[i] = 2.5 * rib * rib + 0.3 * fine[i];
    }
    return {
      height, normalStrength: 1.4,
      albedo: (i) => { const r = clamp01((rust[i] - 0.35) * 1.6); const v = 0.9 + 0.2 * (fine[i] - 0.5);
        return [clamp01(mix(0.22, 0.50, r) * v), clamp01(mix(0.21, 0.29, r) * v), clamp01(mix(0.20, 0.17, r) * v)]; },
      rough: (i) => clamp01(0.62 + 0.25 * (rust[i] - 0.5)),
    };
  });
}

function soilSet(renderer, seed) {
  const n = 1024;
  return makeSet(renderer, n, 6.0, seed, (rand) => {
    const low = fbm(n, 6, 5, rand), mid = fbm(n, 64, 3, rand);
    const pebbles = new Float32Array(n * n);
    for (let k = 0; k < 9000; k++) {
      const x = Math.floor(rand() * n), y = Math.floor(rand() * n), r = 1 + rand() * 3;
      for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
        const d = Math.hypot(dx, dy); if (d > r) continue;
        const j = ((y + dy + n) % n) * n + ((x + dx + n) % n);
        pebbles[j] = Math.max(pebbles[j], 1 - d / (r + 0.01));
      }
    }
    const height = new Float32Array(n * n);
    for (let i = 0; i < n * n; i++) height[i] = 0.6 * mid[i] + 1.5 * pebbles[i];
    return {
      height, normalStrength: 0.9,
      albedo: (i) => { const v = 0.85 + 0.25 * (low[i] - 0.5) + 0.1 * (mid[i] - 0.5) + 0.25 * pebbles[i];
        return [clamp01(0.47 * v), clamp01(0.42 * v), clamp01(0.35 * v)]; },
      rough: (i) => clamp01(0.92 - 0.1 * pebbles[i]),
    };
  });
}

// Instanced parts are copies of a unit box or cylinder whose own uv run 0..1 per face, so an instance's scale would
// stretch the texture. This variant computes box-projected uv in metres from the world position instead, the same
// projection bim_scene.py and app.js use for merged meshes: the dominant normal axis picks (y, z), (x, z) or (x, y)
// of the local frame (three.js (x, y, z) = local (x, z, -y)).
// A cylinder (unitBar, smooth radial normals) would pick a different plane at neighbouring vertices, so its sides use
// (arc length, height) in metres instead: cylinder = true.
export function boxUvInstanced(material, cylinder = false) {
  const m = material.clone();
  if (cylinder) m.defines = { ...m.defines, BOXUV_CYL: '' };
  m.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace('#include <fog_vertex>', `#include <fog_vertex>
#ifdef USE_INSTANCING
  vec4 bxW = modelMatrix * instanceMatrix * vec4( position, 1.0 );
  vec3 bxN = abs( mat3( modelMatrix ) * mat3( instanceMatrix ) * normal );
  vec2 bxUv = ( bxN.x >= bxN.y && bxN.x >= bxN.z ) ? vec2( -bxW.z, bxW.y )
            : ( ( bxN.y >= bxN.z ) ? vec2( bxW.x, -bxW.z ) : vec2( bxW.x, bxW.y ) );
  #ifdef BOXUV_CYL
    if ( abs( normal.y ) < 0.5 ) bxUv = vec2( uv.x * 3.14159265 * length( instanceMatrix[ 0 ].xyz ), bxW.y );
  #endif
  #ifdef USE_MAP
    vMapUv = ( mapTransform * vec3( bxUv, 1.0 ) ).xy;
  #endif
  #ifdef USE_NORMALMAP
    vNormalMapUv = ( normalMapTransform * vec3( bxUv, 1.0 ) ).xy;
  #endif
  #ifdef USE_ROUGHNESSMAP
    vRoughnessMapUv = ( roughnessMapTransform * vec3( bxUv, 1.0 ) ).xy;
  #endif
#endif`);
  };
  m.customProgramCacheKey = () => (cylinder ? 'box-uv-instanced-cyl-1' : 'box-uv-instanced-1');
  return m;
}

export function makeMaterials(renderer) {
  const std = (set, extra) => new THREE.MeshStandardMaterial({ ...set, ...extra });
  // Beams end at the top of the slab they carry, and columns, walls and formwork panels at the top of the slab above:
  // their top faces lie in the slab's top face. Pushed back in depth, in tiers, the slab wins every such pixel, also
  // seen straight down (units 4), and coplanar faces of different materials never tie: beams sit one tier behind
  // columns, walls and panels, and stairs half a tier behind the slab edges they share.
  const tier = (factor, units) => ({ polygonOffset: true, polygonOffsetFactor: factor, polygonOffsetUnits: units });
  const behind = tier(1, 4), behindBeam = tier(2, 6), behindStair = tier(1, 2);
  const concreteTex = concreteSet(renderer, 11, [0.64, 0.63, 0.60]);
  const beamTex = concreteSet(renderer, 23, [0.62, 0.61, 0.58]);
  const slabTex = slabSet(renderer, 31);
  const filmTex = plywoodSet(renderer, 41, true);
  const rawTex = plywoodSet(renderer, 43, false);
  const timberTex = timberSet(renderer, 51);
  const steelTex = steelSet(renderer, 61);
  const rebarTex = rebarSet(renderer, 71);
  const soilTex = soilSet(renderer, 81);
  return {
    concrete: std(concreteTex, { roughness: 1, metalness: 0, ...behind }),
    beam: std(beamTex, { roughness: 1, metalness: 0, ...behindBeam }),
    slab: std(slabTex, { roughness: 1, metalness: 0 }),
    stair: std(beamTex, { roughness: 1, metalness: 0, ...behindStair }),
    plywoodFilm: std(filmTex, { roughness: 1, metalness: 0, ...behind }),
    plywoodRaw: std(rawTex, { roughness: 1, metalness: 0, ...behind }),
    // the ceiling formwork of a formwork_deck storey (app.js buildParts): the same plywood with no depth offset.
    // Nothing concrete is coplanar with it, and pushed back it let the props' head plates, 5 mm under its top face,
    // show through it seen from above (lead's check, 1 Dec 2026).
    deckFilm: std(filmTex, { roughness: 1, metalness: 0 }),
    deckRaw: std(rawTex, { roughness: 1, metalness: 0 }),
    timber: std(timberTex, { roughness: 1, metalness: 0 }),
    steel: std(steelTex, { roughness: 1, metalness: 0.08, color: 0xffffff }),   // painted steel: the paint is not metal
    rebar: std(rebarTex, { roughness: 1, metalness: 0.12 }),                    // mill scale and rust
    kicker: std(concreteTex, { roughness: 1, metalness: 0 }),
    soil: std(soilTex, { roughness: 1, metalness: 0 }),
  };
}

/** The instanced-part variants of makeMaterials' timber, steel and rebar (see boxUvInstanced); *Bar for cylinders. */
export function instancedMaterials(mats) {
  return {
    timber: boxUvInstanced(mats.timber), steel: boxUvInstanced(mats.steel), rebar: boxUvInstanced(mats.rebar),
    steelBar: boxUvInstanced(mats.steel, true), rebarBar: boxUvInstanced(mats.rebar, true),
    plywoodFilm: boxUvInstanced(mats.plywoodFilm), plywoodRaw: boxUvInstanced(mats.plywoodRaw),
  };
}
