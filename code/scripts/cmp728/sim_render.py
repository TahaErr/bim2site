"""CMP 728: the exact-label simulator of protocol D7 (stage-aware BIM renderer, three randomization arms).

A scene is a list of convex vertical prisms (footprint = convex polygon in plan metres, z0..z1 above the walking
surface, instance id, part id, material parameters) plus two horizontal planes (the floor slab at z = 0 and, under a
slab, the ceiling at the slab soffit). Every output pixel gets exactly one ray; the nearest positive intersection
wins, so the instance / part / depth maps are exact labels of the very pixels that are shaded (no z-buffer
approximation, no painter's order, no nearest-K cap). The crop window is the PhD's frozen P0 rule
(scripts/cmp728/croprule.py), computed from the element's BIM prism exactly as for real frames, and the crop is
rendered directly at 576 x 768.

Public API (exact signatures)
-----------------------------
sample_storey(rng) -> dict(beam_soffit, slab_soffit, slab_above)                       D7 storey distribution
make_static_scene(storey, rng=None) -> dict                                            51 targets, 4 core walls,
                                                                                         beams and joints
sample_stages(target_key, target_stage, rng) -> dict {key: stage}                     D7 neighbour rule
stage_map_hash(stages) -> str                                                          sha256 of the stage map
sample_camera(target_key, rng, d_range=(1.5, 9.0), max_tries=400) -> dict              reference D7 pose sampler
build_prisms(static, stages, arm, rng, camera, target_key) -> dict (the scene)
crop_window(target_key, camera) -> [x0, y0, x1, y1] or None                            croprule P0 window
render_crop(prisms, camera, window, arm, rng, target_key, out_wh=(576, 768)) -> dict(
    bgr uint8 (768, 576, 3), inst int32 (768, 576), part uint8 (768, 576), depth float32 (768, 576),
    solo_px, vis_px, vis_frac, occluded_by, clutter_tries,
    plus jpeg_q, window, occ_element_px, occ_clutter_px, static_vis_frac, band)
visibility(prisms, camera, window, target_key, out_wh=OUT_WH, with_clutter=False) -> dict  ids only (~11 ms)
encode_crop(out) -> bytes                                                              JPEG at out['jpeg_q']
scene_prisms(prisms) -> dict of arrays                                                 base + clutter prisms
add_prisms(prisms, polys, z0, z1, inst, part, mat=None, to='clutter') -> None          tests / custom scenes
band_rect(band, W, H) -> (xa, xb, ya)                                                  foreground band pixels
provenance() -> dict                                                                   sha256 of code and inputs
Constants: CLASSES, ARMS, PART_NAMES {part id: name}, ID_* (negative instance ids), CORE_ID0, BEAM_ID0,
CLUTTER_ID0, BAND_ID, OUT_WH, SEED. CLI: python -B scripts/cmp728/sim_render.py demo [n] (scratch crops in
work/out/cmp728/dev/sim_demo/).
camera = dict(x, y, psi, cam_h, pitch_deg, roll_deg) (psi in radians, counter-clockwise from +x; +pitch = nose
down; CONTRACTS.md); storey = dict(beam_soffit, slab_soffit, slab_above).
Typical use, one RNG stream per sample (pose-matched arms re-create the same stream for every arm):
    rng = np.random.default_rng([20261128, i]); storey = sample_storey(rng); static = make_static_scene(storey, rng)
    stages = sample_stages(key, label, rng); scene = build_prisms(static, stages, arm, rng, camera, key)
    win = crop_window(key, camera); out = render_crop(scene, camera, win, arm, rng, key); jpg = encode_crop(out)

Geometry and camera (task spec, followed exactly)
-------------------------------------------------
R = croprule.cam_matrix(psi, pitch, roll) (rows right, down, forward), centre (x, y, cam_h), fx = fy = 976.9,
cx = 960, cy = 540 on the virtual 1920 x 1080 frame. Output pixel (i, j) is virtual pixel
(x0 + (j + 0.5)(x1 - x0)/576, y0 + (i + 0.5)(y1 - y0)/768); its ray is d = R.T @ [(u - cx)/fx, (v - cy)/fy, 1].
Output pixels whose virtual pixel lies outside [0, 1920) x [0, 1080) are grey 128 (instance -2, part 0).
Ray / prism: the ray parameter is clipped against every footprint edge half-plane and the z slab [z0, z1]; the entry
is the hit, so side, top and bottom faces are all exact. numba kernels (@njit(cache=True)) cull each prism to its
screen-space bounding box (projected corners plus near-plane crossings, 1 px safety margin); no nearest-K cap.
Floor z = 0 inside the slab outline of site_geom.slab_outline('Kat_2'); inside a site_geom opening it is a dark void
(-6); beyond the slab edge the ray goes on to the distant background (-5). Under a slab the ceiling plane is at the
slab soffit inside the outline, otherwise sky (-5). Beams 0.25 m wide hang from the slab soffit to the beam soffit
along syn_render.beam_pairs lines between element centres (only under a slab).

IDs. Instances: 0..50 targets (index in the sorted key list, scene['key_to_id'] / scene['id_to_key']; their stage
parts carry the element's id), 51..54 core walls, 100.. beams then beam-column joints, 1000.. clutter items, 2000
foreground band, -2 outside the frame, -3 floor, -4 ceiling, -5 sky / background, -6 opening void. Parts:
1 concrete, 2 formwork_panel, 3 formwork_soldier, 4 clamp, 5 rebar, 6 tie, 7 prop, 8 panel_stack, 9 material_stack,
10 worker_body, 11 worker_helmet, 12 beam, 13 floor, 14 ceiling, 15 sky, 16 void, 17 core_wall; added: 0 outside
the frame and 18 foreground band (the spec gives no part for either). depth = camera-frame z of the hit (metres,
float32): +inf for sky / background and outside the frame, 0 for the foreground band.

Decisions where the spec is silent (each with its reason)
--------------------------------------------------------
 1. BIM prism of a target (crop window and solo mask): its footprint from z 0 to the storey's beam soffit, for every
    stage and also without a slab above. That is the as-designed top of a vertical element in this storey, and it
    keeps the prism stage-independent and slab-independent as the spec requires.
 2. Beam-column joints: under a slab every element also gets a joint prism (its footprint inset by 2 mm) from the
    beam soffit to the slab soffit, instance 100 + n_beams + element id, part 12 (beam). Under a cast slab the column
    concrete visibly runs on into the slab; without joints a concrete column ending at the beam soffit would show a
    0.40-0.50 m slot of ceiling above it wherever the 0.25 m beam does not cover it, a cue that does not exist on
    site. The 2 mm inset keeps joint faces from being coplanar with a beam face (no depth ties between instances).
 3. Core walls run from z 0 to the slab soffit under a slab and to the beam soffit otherwise (part 17).
 4. The slab above has the same 8 openings (protocol D2: Level 3 = Level 2); a ceiling ray inside one goes on to the
    background (-5), as it would through a shaft or stair opening.
 5. Neighbour stages: each non-target element shares the target's stage with p 0.6, otherwise it takes one of the two
    other stages with equal probability, so the shared share is exactly 0.6 (D7). Two draws per element always, so
    the stream use does not depend on the outcome.
 6. Random streams: build_prisms draws two 62-bit child seeds from rng (geometry, clutter) whatever the arm. Each
    element's stage geometry comes from default_rng([geometry seed, element id]); the clutter from its own stream.
    So pose-matched arms built from the same per-sample stream have identical stage geometry, and the appearance and
    clutter arms also draw identical palettes, lights, textures, backgrounds and photometric settings (render_crop's
    rng is in the same state in both); only the clutter differs. Clutter colours come from the clutter stream.
 7. Formwork details beyond the spec: one panel thickness per element; which panel pair runs past the corners is
    drawn (p 0.5); soldier depth U(0.05, 0.10) m, soldiers from U(0, 0.12) m to top - U(0, 0.10) m, the first and last
    soldier U(0, 0.03) m in from the panel ends; clamp members U(0.04, 0.08) m tall and U(0.015, 0.04) m thick, bearing
    on the soldiers, the wrapping pair overhanging the corners by U(0.03, 0.12) m; first ring at U(0.15, 0.35) m,
    rings while they end 0.10 m below the top.
 8. Bars (starter and protruding): 4 corner bars, the rest spread over the four sides in proportion to side length
    (opposite sides differ by at most one), at the cover inside the footprint. Ties: 8 x 8 mm rings around the outside
    of the bar cage at heights U(0.10, min bar height - 0.05) m. Protruding bars above concrete: one length
    U(0.6, 1.2) m per element, +- U(0, 0.05) m per bar.
 9. Clutter placement: item centres are drawn in the camera's view sector (bearing to the target +- 0.6 rad, range
    0.6 .. d + 5 m), because clutter outside the crop cannot matter. The rules hold for the plan footprint of every
    prism of an item (a stack and its timber bearers, which stick out 0.05 m past both sides of the stack; a prop's
    base plate and tube; a worker's four octagons), not only for one outline: each lies inside the slab and outside
    the openings, keeps more than 0.10 m (exact distance, no polygonal buffer) from every element's stage envelope
    (its footprint plus formwork, soldiers and clamps, so clutter never cuts through formwork) and from the core
    walls, >= 0.6 m from the camera, and >= 0.05 m from every prism of the other clutter items. Counts per draw: 1-3
    prop rectangles (1.5-5 m sides, 80 % axis-aligned) when the slab is above, 0-2 panel stacks, 1-3 material stacks
    (rebar bundle 0.4, pallet of blocks 0.4, bags 0.2), 0-2 workers; then with p 0.35 1-3 items (worker, panel stack
    or material stack) centred on the camera-target line at U(0.8, d - 0.8) m. Props: one square 48-60 mm tube on a
    0.12-0.16 m base plate; a prop under a beam or joint stops at the beam soffit (it cannot pass through the beam),
    otherwise at the slab soffit; above U(1.5, 2.0) m the texture switches to the inner tube (galvanised with p 0.6,
    pin holes every 0.10 m) below a darker collar. Stacks stand on timber bearers with p 0.5 (panels) / 0.6 (rebar).
    Workers: legs, vest band, head and helmet as stacked octagonal prisms (the head between vest and helmet is added
    for a plausible silhouette).
10. Clutter redraw (clutter arm): clutter_tries counts the draws evaluated (1 = the first draw kept). A draw is kept
    when vis_frac >= 0.5. If 20 draws all fail, the draw with the highest vis_frac (the least clutter occlusion) is
    kept and reported. Clutter can only lower visibility, so no draw can pass when the target's static visibility
    (no clutter; out['static_vis_frac']) is below 0.5; the pose sampler must prevent this, and the pose is never
    changed. Below 0.49 (VIS_MIN - VIS_TOL) the first draw is kept without redraws; from 0.49 to 0.5 all 20 draws are
    made and the best is kept, so a pose accepted by a visibility check at another resolution (144 x 192 differs by up
    to 0.007) still gets the least occluding clutter. visibility() defaults to the render size, where its value
    equals static_vis_frac exactly. render_crop stores the kept draw in prisms['clutter'] and prisms['band'].
11. Visibility: the solo mask counts only pixels inside the virtual frame. A solo pixel is occluded when the nearest
    hit is a prism of another instance with depth < entry - 0.01 m, or the foreground band. occluded_by: 'element' =
    other targets (and their stage parts), core walls, beams, joints; 'clutter' = clutter items and the band.
12. Near clip: a prism is hit only where its entry point has camera z >= 0.05 m (the camera is never that close to
    geometry). Prisms win exact depth ties with a plane; between prisms the lower index wins (base before clutter).
13. Output bgr is the image before JPEG; out['jpeg_q'] is 90 for plain and U{60..95} (drawn last from rng) otherwise;
    encode_crop(out) applies it at write time.
14. Appearance / clutter arms, beyond the spec (a camera model; the plain arm stays an ideal point-sampled render):
    (a) native-resolution camera: when the window is narrower than 576 px the shaded crop is reduced to the window's
    native size with INTER_AREA, syn_render.photometric (tone, blur, noise) runs at that size, the native pixels
    outside the frame are set to grey and the result is enlarged with INTER_CUBIC. That is how a real crop is made
    (the camera blurs and adds noise to the native frame, then croprule.cut pads with grey and enlarges), so the
    noise comes out spatially correlated and the blur scales with the enlargement. For wider windows photometric runs
    at the output size: a real crop would shrink the native noise and blur (INTER_AREA), which leaves white noise and
    a smaller blur per output pixel, and photometric draws both at the output scale over wide random ranges; an exact
    emulation would need a native-size render (up to the whole 1920 x 1080 frame) per crop; (b) the foreground band
    is drawn before syn_render.photometric (syn_gen draws it after), so noise and exposure apply to it too; (c) pixels
    outside the frame are set back to grey 128 after the photometric step, because real crops add the grey after the
    camera; (d) edge-adaptive anti-aliasing: pixels whose surface differs from a 4-neighbour get the mean of 4
    rotated-grid sub-pixel samples, as a real sensor integrates over the pixel (real crops are also area-averaged
    when the window is wider than 576 px); (e) the slab above blocks the direct light exactly (a point is sunlit only
    if its ray to the light leaves through the slab edge or an opening), so the storey interior is in shade with sun
    patches near edges; prisms cast no shadows; (f) a hemispherical ambient: downward faces (ceiling, beam soffits)
    get U(0.7, 1.3) x the ambient of upward and side faces (floor bounce). Label maps are never affected: they stay
    exact at the pixel centres.
15. Plain arm: flat albedo per part (concrete 0.62 grey, formwork panel (0.45, 0.30, 0.18), soldier (0.62, 0.50,
    0.30), clamp (0.30, 0.30, 0.32), rebar and tie (0.28, 0.22, 0.18), beam and core wall 0.62, floor 0.55, ceiling
    0.70, void 0.08, background 245), one white light from azimuth 30 deg, elevation 45 deg, Lambert with ambient 0.6.
    Clutter parts, used only in hand-made scenes (the plain arm draws no clutter): prop (0.20, 0.35, 0.65), panel
    stack (0.45, 0.30, 0.18), material stack (0.55, 0.50, 0.45), worker body (0.25, 0.25, 0.30), helmet
    (0.90, 0.90, 0.88); foreground band flat at its grey.
16. numba's cache goes to work/out/cmp728/dev/numba_cache (NUMBA_CACHE_DIR, unless already set) so that no
    __pycache__ appears next to the shared code.

Appearance palettes (sRGB albedo 0..1; generic construction knowledge only, nothing was tuned on site images)
------------------------------------------------------------------------------------------------------------
Every number is the code's. "x (1 + N(0, s)) / ch" is a per-channel factor; every colour is clipped to [0, 1].
Concrete (elements): per sample a lightness Lc ~ U(0.45, 0.80) and a warmth wc ~ U(-0.15, 1.0), from blue-grey
  (w < 0) to beige (w = 1): rgb = L (1 + 0.07 w, 1 + 0.02 w, 1 - 0.09 w). Each element (a separate pour) takes
  L = clip(Lc + N(0, 0.035), 0.45, 0.80) and w = clip(wc + N(0, 0.12), -0.15, 1.0), so every element stays inside
  the spec's lightness 0.45-0.80 and the warmth range. Structure concrete (beams, joints, core walls) uses (Lc, wc)
  with p 0.5 (same pour), otherwise its own L ~ U(0.45, 0.80), w ~ U(-0.15, 1.0).
Formwork panels (one system per sample; with p 0.25 a random system per element): film-faced plywood brown
  (0.40, 0.25, 0.15), red-brown (0.48, 0.22, 0.14), black (0.11, 0.10, 0.10), dark green (0.17, 0.27, 0.19); raw
  plywood tan (0.78, 0.63, 0.43); steel framed panels yellow (0.88, 0.70, 0.12), orange (0.90, 0.45, 0.10), red
  (0.72, 0.13, 0.11), blue-grey (0.40, 0.47, 0.54); per element x (1 + N(0, 0.05)) / ch x U(0.85, 1.12).
  Concrete splashes (0.62, 0.61, 0.58), mixed in up to 0.75, over a share set by U(0.05, 0.45) per sample.
Soldiers (one choice per sample): timber ochre (0.82, 0.64, 0.25), timber tan (0.70, 0.55, 0.36), steel grey
  (0.42, 0.43, 0.45), or the panel colour; per element x (1 + N(0, 0.04)) / ch.
Clamps (one colour per sample): dark steel (0.22, 0.22, 0.24), red-oxide primer (0.48, 0.20, 0.14), galvanised
  (0.60, 0.62, 0.64), yellow (0.82, 0.66, 0.12), blue (0.15, 0.30, 0.60); per element x (1 + N(0, 0.04)) / ch;
  rust patches (0.45, 0.25, 0.15) mixed in up to 0.5.
Rebar and ties: rust-brown (0.45, 0.26, 0.15) blended towards grey-black (0.20, 0.19, 0.18) by t ~ U(0, 1) per
  sample, x U(0.85, 1.2) per element; rust patches (0.52, 0.29, 0.15) mixed in up to U(0, 0.6) per sample.
Floor: concrete L ~ U(0.40, 0.72), w ~ U(-0.1, 0.8) (formula above); dirt (0.35, 0.30, 0.25) x U(0.6, 1.2), mixed
  in up to 0.85 over a share set by U(0.1, 0.6).
Ceiling: the structure concrete colour x U(0.9, 1.1) (lightness 0.405-0.88), plywood-imprinted with p 0.6 (panels
  U(0.6, 1.2) x U(0.6, 1.2) m, per-panel shade +-U(0.02, 0.08), darker joints) or plain.
Void (inside an opening): (0.04, 0.04, 0.05) x U(0.5, 2).
Clutter, each colour x (1 + N(0, s)) / ch x U(lo, hi) with (s, lo, hi) as given:
  props (0.04, 0.85, 1.10), one colour per prop field: blue (0.12, 0.30, 0.62), red (0.70, 0.14, 0.11), galvanised
  (0.62, 0.64, 0.66), yellow (0.86, 0.70, 0.12); base plates in the same colour; inner (upper) tube galvanised
  (0.66, 0.67, 0.69) x U(0.9, 1.05) with p 0.6, else the prop colour; collar x 0.55; x (0.80 + 0.8 z) below 0.25 m.
  panel stacks (0.05, 0.85, 1.12): any of the nine formwork colours; plywood sheet edges (0.75, 0.62, 0.45) on the
  sides (steel panels: darker frame lines); concrete splashes (0.62, 0.61, 0.58) on the top, mixed in up to 0.6.
  timber bearers (0.05, 0.85, 1.12): (0.66, 0.52, 0.34).
  rebar bundles: the rebar blend with their own t ~ U(0, 1), x U(0.85, 1.2).
  blocks (0.03, 0.90, 1.08): aerated concrete (0.86, 0.86, 0.83), red clay brick (0.62, 0.30, 0.20), concrete
  block (0.58, 0.58, 0.56), pumice block (0.70, 0.68, 0.62), on a timber pallet (0.60, 0.48, 0.32).
  bags (0.03, 0.90, 1.08): cement paper (0.72, 0.70, 0.66), kraft (0.66, 0.53, 0.36), white (0.88, 0.88, 0.85),
  red print (0.70, 0.25, 0.20).
  workers: clothing (0.05, 0.85, 1.15) navy (0.12, 0.15, 0.25), dark grey (0.22, 0.22, 0.23), black
  (0.08, 0.08, 0.09), brown (0.33, 0.25, 0.18), denim (0.20, 0.28, 0.45), olive (0.30, 0.32, 0.20); hi-vis vest
  (0.03, 0.90, 1.05) orange (0.98, 0.45, 0.08) or yellow (0.85, 0.95, 0.15) with two retro-reflective bands
  (0.80, 0.82, 0.82); skin (0.03, 0.90, 1.10) (0.85, 0.64, 0.50), (0.72, 0.52, 0.38), (0.55, 0.38, 0.26),
  (0.40, 0.27, 0.18); helmets (0.03, 0.90, 1.05) white (0.92, 0.92, 0.90), yellow (0.95, 0.80, 0.10), orange
  (0.95, 0.50, 0.10), blue (0.15, 0.35, 0.75), red (0.80, 0.15, 0.12), green (0.20, 0.60, 0.25).
  foreground band: flat grey U(20, 200) of 255, Gaussian-blurred.
Textures (object space at the hit point: along-face distance and z on side faces, the prism's local frame on top /
bottom faces, world x, y on the planes): value-noise fBm mottling, fine grain, stains, formwork-joint imprints and
tie-hole dots on formed concrete, bug holes; film-faced panels with sheet joints and concrete splashes, raw plywood
with wood grain, steel panels with stiffener ribs and frame borders; rebar ribs along z (ties: along their length)
and rust; layered panel-stack edges, rebar-bundle ends, block joints in running bond, bag seams. Octaves fade out
below twice the pixel footprint (texture LOD), and lines and dots are box-filtered over the footprint, so far
surfaces do not sparkle. Light: one directional light (elevation U(15, 75) deg, any azimuth, colour temperature
U(2700, 7500) K, Tanner Helland's blackbody fit, unit luminance), ambient U(0.35, 0.8) tinted half-way to the light,
fake ambient occlusion 1 - U(0.10, 0.35) exp(-z / U(0.05, 0.25) m) on prisms; sky and distant ground from
syn_render.procedural_background; then syn_render.photometric (gamma, contrast, brightness, vignette, blur, motion
blur, noise).
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEV = os.path.join(ROOT, "work", "out", "cmp728", "dev")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(DEV, "numba_cache"))

import cv2  # noqa: E402
from numba import njit  # noqa: E402

import croprule  # noqa: E402
import site_geom  # noqa: E402

SYN_RENDER_PATH = os.path.join(ROOT, "scripts", "syn_render.py")


def _load_syn_render():
    """scripts/syn_render.py (frozen PhD code) loaded from its file, without putting scripts/ on sys.path."""
    if "syn_render" in sys.modules:
        return sys.modules["syn_render"]
    spec = importlib.util.spec_from_file_location("syn_render", SYN_RENDER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SR = _load_syn_render()

# ---------------------------------------------------------------------------------------------- constants
FX = FY = 976.9
CX, CY = 960.0, 540.0
FRAME_W, FRAME_H = croprule.FRAME_W, croprule.FRAME_H
OUT_WH = tuple(croprule.OUT_WH)                 # (576, 768) = (width, height)
GREY = 128
T_NEAR = 0.05                                   # near clip in camera z (decision 12)
OCC_MARGIN = 0.01                               # occluder must be this much in front of the target entry
VIS_MIN = 0.5
VIS_TOL = 0.01                                  # redraws are skipped only below VIS_MIN - VIS_TOL (decision 10)
MAX_CLUTTER_TRIES = 20
SIM_FLOOR = "Kat_2"
SEED = 20261128
CLASSES = ("starter_bars", "formwork", "concrete")
ARMS = ("plain", "appearance", "clutter")
BEAM_W = 0.25
JOINT_INSET = 0.002
CLEAR_ELEM, CLEAR_CAM, CLEAR_ITEM = 0.10, 0.6, 0.05
SECTOR = 0.6
# camera-model switches of the appearance / clutter arms (decision 14); all on. Changing one changes the images
# (not the labels or the random streams), so it must be frozen with the datasets (protocol D12).
EMULATE_NATIVE_RES = True        # (a) native-resolution emulation
ANTIALIAS = True                 # (d) edge-adaptive 4-sample anti-aliasing
SLAB_SHADOW = True               # (e) the slab above blocks the direct light
HEMI_AMBIENT = True              # (f) soffits get U(0.7, 1.3) x ambient

ID_OUTSIDE, ID_FLOOR, ID_CEILING, ID_SKY, ID_VOID = -2, -3, -4, -5, -6
CORE_ID0, BEAM_ID0, CLUTTER_ID0, BAND_ID = 51, 100, 1000, 2000

(P_NONE, P_CONCRETE, P_PANEL, P_SOLDIER, P_CLAMP, P_REBAR, P_TIE, P_PROP, P_PANEL_STACK, P_MATERIAL_STACK,
 P_WORKER_BODY, P_WORKER_HELMET, P_BEAM, P_FLOOR, P_CEILING, P_SKY, P_VOID, P_CORE_WALL, P_BAND) = range(19)
PART_NAMES = {0: "outside_frame", 1: "concrete", 2: "formwork_panel", 3: "formwork_soldier", 4: "clamp", 5: "rebar",
              6: "tie", 7: "prop", 8: "panel_stack", 9: "material_stack", 10: "worker_body", 11: "worker_helmet",
              12: "beam", 13: "floor", 14: "ceiling", 15: "sky", 16: "void", 17: "core_wall",
              18: "foreground_band"}

FACE_TOP, FACE_BOTTOM = 64, 65                  # side faces are 0..n-1
K_PRISM, K_FLOOR, K_CEIL, K_SKY, K_VOID, K_OUT = 0, 1, 2, 3, 4, 5

# material classes (texture and palette), independent of the part id
(M_NONE, M_CONC, M_STRUCT, M_PANEL, M_SOLDIER, M_CLAMP, M_REBAR, M_TIE, M_PROP, M_PLATE, M_PSTACK,
 M_TIMBER, M_BUNDLE, M_PALLET, M_BAG, M_CLOTH, M_VEST, M_SKIN, M_HELMET) = range(19)
NE = 64                                         # per-instance look tables cover ids 0..63

# plain arm: flat albedo per part id (decision 15), RGB
PLAIN_ALBEDO = np.zeros((19, 3))
for _p, _c in {P_CONCRETE: (0.62, 0.62, 0.62), P_PANEL: (0.45, 0.30, 0.18), P_SOLDIER: (0.62, 0.50, 0.30),
               P_CLAMP: (0.30, 0.30, 0.32), P_REBAR: (0.28, 0.22, 0.18), P_TIE: (0.28, 0.22, 0.18),
               P_PROP: (0.20, 0.35, 0.65), P_PANEL_STACK: (0.45, 0.30, 0.18), P_MATERIAL_STACK: (0.55, 0.50, 0.45),
               P_WORKER_BODY: (0.25, 0.25, 0.30), P_WORKER_HELMET: (0.90, 0.90, 0.88), P_BEAM: (0.62, 0.62, 0.62),
               P_FLOOR: (0.55, 0.55, 0.55), P_CEILING: (0.70, 0.70, 0.70), P_SKY: (245 / 255.0,) * 3,
               P_VOID: (0.08, 0.08, 0.08), P_CORE_WALL: (0.62, 0.62, 0.62)}.items():
    PLAIN_ALBEDO[_p] = _c
PLAIN_LIGHT = np.array([math.cos(math.radians(45)) * math.cos(math.radians(30)),
                        math.cos(math.radians(45)) * math.sin(math.radians(30)), math.sin(math.radians(45))])
PLAIN_AMBIENT = 0.6
PLAIN_BACKGROUND = 245

FORM_PAL = np.array([(0.40, 0.25, 0.15), (0.48, 0.22, 0.14), (0.11, 0.10, 0.10), (0.17, 0.27, 0.19),
                     (0.78, 0.63, 0.43), (0.88, 0.70, 0.12), (0.90, 0.45, 0.10), (0.72, 0.13, 0.11),
                     (0.40, 0.47, 0.54)])
FORM_KIND = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2])          # 0 film-faced, 1 raw plywood, 2 steel framed
SOLDIER_PAL = np.array([(0.82, 0.64, 0.25), (0.70, 0.55, 0.36), (0.42, 0.43, 0.45)])
CLAMP_PAL = np.array([(0.22, 0.22, 0.24), (0.48, 0.20, 0.14), (0.60, 0.62, 0.64), (0.82, 0.66, 0.12),
                      (0.15, 0.30, 0.60)])
REBAR_RUST, REBAR_BLACK = np.array([0.45, 0.26, 0.15]), np.array([0.20, 0.19, 0.18])
PROP_PAL = np.array([(0.12, 0.30, 0.62), (0.70, 0.14, 0.11), (0.62, 0.64, 0.66), (0.86, 0.70, 0.12)])
GALVANISED = np.array([0.66, 0.67, 0.69])
GALV_R, GALV_G, GALV_B = (float(x) for x in GALVANISED)
TIMBER = np.array([0.66, 0.52, 0.34])
BLOCK_PAL = np.array([(0.86, 0.86, 0.83), (0.62, 0.30, 0.20), (0.58, 0.58, 0.56), (0.70, 0.68, 0.62)])
BLOCK_SIZE = np.array([(0.25, 0.60), (0.135, 0.19), (0.19, 0.39), (0.19, 0.39)])   # (course height, block length)
BAG_PAL = np.array([(0.72, 0.70, 0.66), (0.66, 0.53, 0.36), (0.88, 0.88, 0.85), (0.70, 0.25, 0.20)])
CLOTH_PAL = np.array([(0.12, 0.15, 0.25), (0.22, 0.22, 0.23), (0.08, 0.08, 0.09), (0.33, 0.25, 0.18),
                      (0.20, 0.28, 0.45), (0.30, 0.32, 0.20)])
VEST_PAL = np.array([(0.98, 0.45, 0.08), (0.85, 0.95, 0.15)])
SKIN_PAL = np.array([(0.85, 0.64, 0.50), (0.72, 0.52, 0.38), (0.55, 0.38, 0.26), (0.40, 0.27, 0.18)])
HELMET_PAL = np.array([(0.92, 0.92, 0.90), (0.95, 0.80, 0.10), (0.95, 0.50, 0.10), (0.15, 0.35, 0.75),
                       (0.80, 0.15, 0.12), (0.20, 0.60, 0.25)])

# look parameter vector layout (appearance arms)
(L_LX, L_LY, L_LZ, L_LR, L_LG, L_LB, L_AR, L_AG, L_AB, L_AMB, L_AOK, L_AOH, L_MOT, L_MOTLAM, L_GRAIN, L_STAIN,
 L_STAINLAM, L_STAINTHR, L_SEAMK, L_SEAMS, L_SEAMW, L_TIEON, L_TIESX, L_TIESY, L_TIER, L_BUG, L_FR, L_FG, L_FB,
 L_DR, L_DG, L_DB, L_DIRT, L_FMOT, L_FLAM, L_CR, L_CG, L_CB, L_CTYPE, L_CLX, L_CLY, L_CVAR, L_VR, L_VG, L_VB,
 L_SR, L_SG, L_SB, L_SEED, L_RUST, L_FDIRT, L_AMBDN, L_NLP) = range(53)
AA_OFFSETS = ((0.125, 0.375), (0.375, -0.125), (-0.125, -0.375), (-0.375, 0.125))   # rotated-grid 4 samples (dj, di)


# ---------------------------------------------------------------------------------------------- small helpers
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def provenance() -> dict:
    """sha256 of this script, the shared modules it uses and the geometry inputs (for result files)."""
    files = {"scripts/cmp728/sim_render.py": os.path.abspath(__file__),
             "scripts/cmp728/croprule.py": os.path.join(HERE, "croprule.py"),
             "scripts/cmp728/site_geom.py": os.path.join(HERE, "site_geom.py"),
             "scripts/syn_render.py": SYN_RENDER_PATH,
             croprule.SHEET: os.path.join(ROOT, croprule.SHEET),
             site_geom.PLAN_K3: os.path.join(ROOT, site_geom.PLAN_K3),
             site_geom.DECLARED_S4A: os.path.join(ROOT, site_geom.DECLARED_S4A)}
    return {k: _sha256(v) for k, v in files.items()}


def _ccw(poly) -> np.ndarray:
    """The polygon as a float (n, 2) array in counter-clockwise order (positive signed area)."""
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    a = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return p if a > 0 else p[::-1].copy()


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.hypot(v[0], v[1])), 1e-12)


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _box(c, L, W, yaw) -> np.ndarray:
    """Rectangle L (along yaw) x W centred on c, counter-clockwise, first edge along the length."""
    loc = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]])
    return loc @ _rot(yaw).T + np.asarray(c, float)


def _octagon(c, r, yaw) -> np.ndarray:
    a = yaw + np.arange(8) * (np.pi / 4)
    return np.c_[np.cos(a), np.sin(a)] * r + np.asarray(c, float)


def _cam(camera: dict):
    """(R world-to-camera, centre) of a camera dict."""
    R = croprule.cam_matrix(float(camera["psi"]), math.radians(float(camera["pitch_deg"])),
                            math.radians(float(camera["roll_deg"])))
    O = np.array([float(camera["x"]), float(camera["y"]), float(camera["cam_h"])])
    return R, O


def _check_storey(storey: dict) -> dict:
    bs, ss = float(storey["beam_soffit"]), float(storey["slab_soffit"])
    if not 0.0 < bs < ss:
        raise ValueError("need 0 < beam_soffit < slab_soffit, got %r" % (storey,))
    return {"beam_soffit": bs, "slab_soffit": ss, "slab_above": bool(storey["slab_above"])}


# ---------------------------------------------------------------------------------------------- prism lists
class _PrismList:
    """Collects prisms; finalize() turns them into the structure-of-arrays the numba kernels read. A prism with
    z1 <= z0 has no volume and is not added. Footprints must be convex (checked in finalize)."""

    def __init__(self):
        self.polys, self.z0, self.z1, self.inst, self.part, self.mat = [], [], [], [], [], []
        self.rgb, self.var, self.prm, self.org, self.ax = [], [], [], [], []

    def __len__(self):
        return len(self.polys)

    def add(self, poly, z0, z1, inst, part, mat, rgb=None, var=0.0, prm=None, org=None, ax=None):
        p = np.asarray(poly, float)
        if z1 <= z0:
            return
        self.polys.append(p)
        self.z0.append(float(z0))
        self.z1.append(float(z1))
        self.inst.append(int(inst))
        self.part.append(int(part))
        self.mat.append(int(mat))
        self.rgb.append((-1.0, -1.0, -1.0) if rgb is None else tuple(float(x) for x in rgb))
        self.var.append(float(var))
        pr = (0.0, 0.0, 0.0) if prm is None else tuple(float(x) for x in prm) + (0.0,) * (3 - len(prm))
        self.prm.append(pr)
        o = p.mean(0) if org is None else np.asarray(org, float)
        self.org.append((float(o[0]), float(o[1])))
        a = _unit(p[1] - p[0]) if ax is None else _unit(ax)
        self.ax.append((float(a[0]), float(a[1])))

    def finalize(self) -> dict:
        return _finalize(self)


def _finalize(pl: _PrismList) -> dict:
    """Structure of arrays: verts (V, 2) counter-clockwise per prism, vstart (P + 1), unit outward edge normals nrm
    (V, 2) and offsets off (V) with inside <=> nrm . xy <= off, z0, z1, inst, part, mat, rgb, var, prm, org, ax."""
    P = len(pl.polys)
    if P == 0:
        return _empty_arrays()
    n = np.array([len(p) for p in pl.polys], np.int64)
    if n.min() < 3 or n.max() > 16:
        raise ValueError("prism footprints need 3..16 vertices (the bounding-box kernel holds 16)")
    vstart = np.zeros(P + 1, np.int64)
    vstart[1:] = np.cumsum(n)
    verts = np.ascontiguousarray(np.concatenate(pl.polys, 0), dtype=float)
    nxt = np.arange(len(verts)) + 1
    nxt[vstart[1:] - 1] = vstart[:-1]
    area2 = np.add.reduceat(verts[:, 0] * verts[nxt, 1] - verts[nxt, 0] * verts[:, 1], vstart[:-1])
    for p in np.nonzero(area2 < 0)[0]:          # clockwise input: reverse to counter-clockwise
        verts[vstart[p]:vstart[p + 1]] = verts[vstart[p]:vstart[p + 1]][::-1].copy()
    e = verts[nxt] - verts
    ln = np.hypot(e[:, 0], e[:, 1])
    if (ln < 1e-9).any():
        raise ValueError("degenerate prism edge")
    en = e[nxt]
    if ((e[:, 0] * en[:, 1] - e[:, 1] * en[:, 0]) < -1e-9 * ln * ln[nxt]).any():
        raise ValueError("prism footprints must be convex")
    nrm = np.ascontiguousarray(np.c_[e[:, 1], -e[:, 0]] / ln[:, None])
    off = np.einsum("ij,ij->i", nrm, verts)
    return {"n": P, "verts": verts, "vstart": vstart, "nrm": nrm, "off": np.ascontiguousarray(off),
            "z0": np.array(pl.z0), "z1": np.array(pl.z1), "inst": np.array(pl.inst, np.int32),
            "part": np.array(pl.part, np.int32), "mat": np.array(pl.mat, np.int32),
            "rgb": np.array(pl.rgb, float).reshape(P, 3), "var": np.array(pl.var),
            "prm": np.array(pl.prm, float).reshape(P, 3), "org": np.array(pl.org, float).reshape(P, 2),
            "ax": np.array(pl.ax, float).reshape(P, 2)}


def _empty_arrays() -> dict:
    return {"n": 0, "verts": np.zeros((0, 2)), "vstart": np.zeros(1, np.int64), "nrm": np.zeros((0, 2)),
            "off": np.zeros(0), "z0": np.zeros(0), "z1": np.zeros(0), "inst": np.zeros(0, np.int32),
            "part": np.zeros(0, np.int32), "mat": np.zeros(0, np.int32), "rgb": np.zeros((0, 3)),
            "var": np.zeros(0), "prm": np.zeros((0, 3)), "org": np.zeros((0, 2)), "ax": np.zeros((0, 2))}


def _concat_arrays(a: dict, b: dict) -> dict:
    """Base prisms followed by clutter prisms, one index space (b's prisms come after a's)."""
    if b["n"] == 0:
        return a
    if a["n"] == 0:
        return b
    out = {"n": a["n"] + b["n"], "vstart": np.concatenate([a["vstart"], b["vstart"][1:] + a["vstart"][-1]])}
    for k in ("verts", "nrm", "off", "z0", "z1", "inst", "part", "mat", "rgb", "var", "prm", "org", "ax"):
        out[k] = np.ascontiguousarray(np.concatenate([a[k], b[k]], 0))
    return out


# ---------------------------------------------------------------------------------------------- site geometry
def _edge_bins(polys, bin_h=0.25) -> dict:
    """Edges of one or more simple, disjoint polygons, binned by y for an exact even-odd point-in-polygon test."""
    E = []
    for p in polys:
        p = np.asarray(p, float)
        q = np.roll(p, -1, 0)
        E.append(np.c_[p, q])
    E = np.concatenate(E, 0)
    ymin = float(min(E[:, 1].min(), E[:, 3].min()))
    ymax = float(max(E[:, 1].max(), E[:, 3].max()))
    nb = int(math.ceil((ymax - ymin) / bin_h)) + 1
    lists = [[] for _ in range(nb)]
    for k, (x0, y0, x1, y1) in enumerate(E):
        b0 = int(math.floor((min(y0, y1) - ymin) / bin_h))
        b1 = int(math.floor((max(y0, y1) - ymin) / bin_h))
        for b in range(max(b0, 0), min(b1, nb - 1) + 1):
            lists[b].append(k)
    bstart = np.zeros(nb + 1, np.int64)
    bstart[1:] = np.cumsum([len(x) for x in lists])
    bidx = np.array([k for x in lists for k in x], np.int64)
    return {"ex0": np.ascontiguousarray(E[:, 0]), "ey0": np.ascontiguousarray(E[:, 1]),
            "ex1": np.ascontiguousarray(E[:, 2]), "ey1": np.ascontiguousarray(E[:, 3]),
            "y0": ymin, "h": float(bin_h), "nb": nb, "bstart": bstart, "bidx": bidx}


@functools.lru_cache(maxsize=1)
def _site() -> dict:
    """Fixed site geometry (read once per process): targets in sorted key order, core walls, slab and openings."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.prepared import prep
    el = site_geom.elements()
    keys = sorted(el)
    elems = []
    for i, k in enumerate(keys):
        c = _ccw(el[k]["corners"])
        u = _unit(c[1] - c[0])
        v = np.array([-u[1], u[0]])
        A = 0.5 * float(np.hypot(*(c[1] - c[0])))
        B = 0.5 * float(np.hypot(*(c[2] - c[1])))
        elems.append({"key": k, "id": i, "corners": c, "center": c.mean(0), "u": u, "v": v, "A": A, "B": B,
                      "corners_src": np.asarray(el[k]["corners"], float),
                      "center_src": np.asarray(el[k]["center"], float)})
    walls = [_ccw(w) for w in site_geom.core_walls()]
    outline = np.asarray(site_geom.slab_outline(SIM_FLOOR), float)
    opens = [np.asarray(o, float) for o in site_geom.openings()]
    centers = np.array([e["center"] for e in elems])
    pairs = SR.beam_pairs(SimpleNamespace(centers=centers))
    free = Polygon(outline).difference(unary_union([Polygon(o) for o in opens]))
    shapely.prepare(free)               # in place: fast vectorized predicates in the clutter placer
    obst = unary_union([Polygon(e["corners"]) for e in elems] + [Polygon(w) for w in walls])
    return {"keys": keys, "elements": elems, "walls": walls, "outline": outline, "openings": opens,
            "pairs": pairs, "slab_bins": _edge_bins([outline]), "open_bins": _edge_bins(opens),
            "free": free, "free_prep": prep(free), "obst": obst}


# ---------------------------------------------------------------------------------------------- storey, stages
def sample_storey(rng) -> dict:
    """D7 storey: beam soffit U(2.35, 2.90) m, slab soffit = beam soffit + U(0.40, 0.50) m, slab above with p 0.6."""
    bs = float(rng.uniform(2.35, 2.90))
    ss = bs + float(rng.uniform(0.40, 0.50))
    return {"beam_soffit": bs, "slab_soffit": ss, "slab_above": bool(rng.random() < 0.6)}


def sample_stages(target_key: str, target_stage: str, rng) -> dict:
    """Stage of every element: the target gets target_stage; every other element shares it with p 0.6, otherwise
    one of the two other stages with equal probability (decision 5). Two draws per element, in sorted key order."""
    if target_stage not in CLASSES:
        raise ValueError(target_stage)
    keys = _site()["keys"]
    if target_key not in keys:
        raise KeyError(target_key)
    others = [c for c in CLASSES if c != target_stage]
    out = {}
    for k in keys:
        u = float(rng.random())
        w = int(rng.integers(0, 2))
        out[k] = target_stage if (k == target_key or u < 0.6) else others[w]
    return out


def stage_map_hash(stages: dict) -> str:
    """sha256 of 'key=stage' lines in sorted key order (the poses.csv 'stage map hash')."""
    txt = "\n".join("%s=%s" % (k, stages[k]) for k in sorted(stages))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def make_static_scene(storey: dict, rng=None) -> dict:
    """The storey's fixed structure: 51 targets (ids 0..50, sorted keys), 4 core walls (51..54), and under a slab the
    beams (100..) and beam-column joints (100 + n_beams + element id). rng is accepted for interface symmetry and is
    not used: the static scene is a pure function of the storey."""
    st = _check_storey(storey)
    s = _site()
    bs, ss, sa = st["beam_soffit"], st["slab_soffit"], st["slab_above"]
    C = np.array([e["center"] for e in s["elements"]])
    beams, joints = [], []
    if sa:
        for i, j in s["pairs"]:
            p = SR.rect_poly(C[i], C[j], BEAM_W)
            if p is None:
                continue
            beams.append({"id": BEAM_ID0 + len(beams), "poly": _ccw(p), "ends": (int(i), int(j)), "org": C[i],
                          "ax": _unit(C[j] - C[i])})
        for e in s["elements"]:
            A, B = e["A"] - JOINT_INSET, e["B"] - JOINT_INSET
            poly = _quads(e, np.array([[-A, A, -B, B]]))[0]
            joints.append({"id": BEAM_ID0 + len(beams) + e["id"], "poly": poly, "elem": e["id"]})
    walls = [{"id": CORE_ID0 + i, "poly": w, "z1": ss if sa else bs} for i, w in enumerate(s["walls"])]
    if joints and joints[-1]["id"] >= CLUTTER_ID0:
        raise RuntimeError("beam/joint ids overflow into the clutter range")
    return {"storey": st, "keys": list(s["keys"]), "key_to_id": {k: i for i, k in enumerate(s["keys"])},
            "id_to_key": list(s["keys"]), "elements": s["elements"], "core_walls": walls, "beams": beams,
            "joints": joints, "bim_top": bs}


# ---------------------------------------------------------------------------------------------- stage geometry
def _quads(e: dict, R) -> np.ndarray:
    """Rectangles in an element's local frame, rows (u0, u1, v0, v1) -> world (n, 4, 2), counter-clockwise."""
    R = np.asarray(R, float).reshape(-1, 4)
    lu = np.stack([R[:, 0], R[:, 1], R[:, 1], R[:, 0]], 1)
    lv = np.stack([R[:, 2], R[:, 2], R[:, 3], R[:, 3]], 1)
    return e["center"][None, None, :] + lu[..., None] * e["u"][None, None, :] + lv[..., None] * e["v"][None, None, :]


def _bar_layout(A: float, B: float, n: int, cover: float, size: float) -> np.ndarray:
    """Bar centres (n, 2) in the local frame: 4 corner bars at the cover, the rest per side in proportion to the side
    length, evenly spaced between the corners (decision 8)."""
    a = max(A - cover - size / 2, 0.5 * size)
    b = max(B - cover - size / 2, 0.5 * size)
    pts = [(-a, -b), (a, -b), (a, b), (-a, b)]
    r = n - 4
    ku = int(round(r * a / (a + b)))
    kv = r - ku
    for side, k in ((-b, ku - ku // 2), (b, ku // 2)):
        pts += [(-a + 2 * a * m / (k + 1), side) for m in range(1, k + 1)]
    for side, k in ((a, kv - kv // 2), (-a, kv // 2)):
        pts += [(side, -b + 2 * b * m / (k + 1)) for m in range(1, k + 1)]
    return np.array(pts[:n], float)


def _add_quads(pl: _PrismList, e: dict, R, z0, z1, inst, part, mat, g, prm=None):
    Q = _quads(e, R)
    z0 = np.broadcast_to(np.asarray(z0, float), (len(Q),))
    z1 = np.broadcast_to(np.asarray(z1, float), (len(Q),))
    for q, a, b in zip(Q, z0, z1):
        pl.add(q, a, b, inst, part, mat, var=float(g.random()), prm=prm, org=e["center"], ax=e["u"])


def _bars(pl, e, n, cover, size, zb, zt, g, part=P_REBAR, mat=M_REBAR):
    pts = _bar_layout(e["A"], e["B"], n, cover, size)
    h = size / 2
    R = np.c_[pts[:, 0] - h, pts[:, 0] + h, pts[:, 1] - h, pts[:, 1] + h]
    _add_quads(pl, e, R, zb, zt, e["id"], part, mat, g, prm=(size, 0, 0))
    return pts


def _stage_concrete(pl: _PrismList, e: dict, st: dict, g) -> dict:
    """Concrete: the element prism z 0..top (top = beam soffit under a slab, else U(2.6, 3.2) with 8-16 bars of
    0.6-1.2 m protruding above it)."""
    top = st["beam_soffit"] if st["slab_above"] else float(g.uniform(2.6, 3.2))
    _add_quads(pl, e, [[-e["A"], e["A"], -e["B"], e["B"]]], 0.0, top, e["id"], P_CONCRETE, M_CONC, g)
    info = {"top": top, "bars": 0}
    if not st["slab_above"]:
        n = int(g.integers(8, 17))
        size, cover, L0 = float(g.uniform(0.014, 0.025)), float(g.uniform(0.03, 0.05)), float(g.uniform(0.6, 1.2))
        L = L0 + g.uniform(-0.05, 0.05, n)
        _bars(pl, e, n, cover, size, top, top + L, g)
        info.update(bars=n, bar_len=L0)
    return info


def _stage_formwork(pl: _PrismList, e: dict, st: dict, g) -> dict:
    """Formwork: four 18-30 mm panels 0-10 mm outside each face from z 0 to top (beam soffit under a slab, else
    U(2.6, 3.3)), vertical soldiers 50-100 mm wide every 0.3-0.6 m, clamp rings of 4 members every 0.4-0.7 m
    (decision 7)."""
    A, B, i = e["A"], e["B"], e["id"]
    top = st["beam_soffit"] if st["slab_above"] else float(g.uniform(2.6, 3.3))
    th = float(g.uniform(0.018, 0.030))
    gup, gum, gvp, gvm = (float(x) for x in g.uniform(0.0, 0.010, 4))
    wrap_v = bool(g.random() < 0.5)
    uip, uim, vip, vim = A + gup, A + gum, B + gvp, B + gvm          # inner panel faces
    uop, uom, vop, vom = uip + th, uim + th, vip + th, vim + th      # outer panel faces
    if wrap_v:   # the +-v panels run past the corners
        vt, ut = (-uom, uop), (-vim, vip)
    else:
        vt, ut = (-uim, uip), (-vom, vop)
    panels = [[vt[0], vt[1], vip, vop], [vt[0], vt[1], -vom, -vim], [uip, uop, ut[0], ut[1]],
              [-uom, -uim, ut[0], ut[1]]]
    _add_quads(pl, e, panels, 0.0, top, i, P_PANEL, M_PANEL, g)
    # soldiers on the four outer faces
    ws, ds, sp, m = (float(g.uniform(0.05, 0.10)), float(g.uniform(0.05, 0.10)), float(g.uniform(0.3, 0.6)),
                     float(g.uniform(0.0, 0.03)))
    zs0, zs1 = float(g.uniform(0.0, 0.12)), top - float(g.uniform(0.0, 0.10))
    sold = []
    for (t0, t1), o, sign, along_u in ((vt, vop, 1, True), (vt, vom, -1, True), (ut, uop, 1, False),
                                       (ut, uom, -1, False)):
        usable = (t1 - t0) - 2 * m - ws
        k = 1 if usable <= 0 else 1 + int(round(usable / sp))
        cs = [0.5 * (t0 + t1)] if k == 1 else list(t0 + m + ws / 2 + np.arange(k) * usable / (k - 1))
        n0, n1 = (o, o + ds) if sign > 0 else (-o - ds, -o)
        for c in cs:
            sold.append([c - ws / 2, c + ws / 2, n0, n1] if along_u else [n0, n1, c - ws / 2, c + ws / 2])
    _add_quads(pl, e, sold, zs0, zs1, i, P_SOLDIER, M_SOLDIER, g)
    # clamp rings around the soldiers
    hc, tc, sc = float(g.uniform(0.04, 0.08)), float(g.uniform(0.015, 0.04)), float(g.uniform(0.4, 0.7))
    zc, ov = float(g.uniform(0.15, 0.35)), float(g.uniform(0.03, 0.12))
    wrap_c = bool(g.random() < 0.5)
    sup, sum_, svp, svm = uop + ds, uom + ds, vop + ds, vom + ds
    if wrap_c:
        ring = [[-(sum_ + tc + ov), sup + tc + ov, svp, svp + tc], [-(sum_ + tc + ov), sup + tc + ov, -svm - tc, -svm],
                [sup, sup + tc, -svm, svp], [-sum_ - tc, -sum_, -svm, svp]]
    else:
        ring = [[sup, sup + tc, -(svm + tc + ov), svp + tc + ov], [-sum_ - tc, -sum_, -(svm + tc + ov), svp + tc + ov],
                [-sum_, sup, svp, svp + tc], [-sum_, sup, -svm - tc, -svm]]
    n_rings = 0
    while zc + hc <= top - 0.10:
        _add_quads(pl, e, ring, zc, zc + hc, i, P_CLAMP, M_CLAMP, g)
        zc += sc
        n_rings += 1
    return {"top": top, "panel_t": th, "soldiers": len(sold), "rings": n_rings}


def _stage_starter(pl: _PrismList, e: dict, st: dict, g) -> dict:
    """Starter bars: 4-16 square bars 14-25 mm at 30-50 mm cover, 0.5-1.3 m (+-0.1) tall, 0-3 ties of 8 mm bars,
    an optional kicker 0.05-0.15 m tall (p 0.3), and nothing else."""
    n = int(g.integers(4, 17))
    size, cover, H0 = float(g.uniform(0.014, 0.025)), float(g.uniform(0.03, 0.05)), float(g.uniform(0.5, 1.3))
    Hs = np.maximum(H0 + g.uniform(-0.1, 0.1, n), 0.3)
    pts = _bars(pl, e, n, cover, size, 0.0, Hs, g)
    nt = int(g.integers(0, 4))
    hi = float(Hs.min()) - 0.05
    zt = np.sort(g.uniform(0.10, max(hi, 0.11), nt))
    a = float(np.abs(pts[:, 0]).max()) + size / 2
    b = float(np.abs(pts[:, 1]).max()) + size / 2
    tb = 0.008
    ring = [[-(a + tb), a + tb, b, b + tb], [-(a + tb), a + tb, -b - tb, -b], [a, a + tb, -b, b], [-a - tb, -a, -b, b]]
    for z in zt:
        _add_quads(pl, e, ring, z - tb / 2, z + tb / 2, e["id"], P_TIE, M_TIE, g)
    kick = 0.0
    if g.random() < 0.3:
        kick = float(g.uniform(0.05, 0.15))
        _add_quads(pl, e, [[-e["A"], e["A"], -e["B"], e["B"]]], 0.0, kick, e["id"], P_CONCRETE, M_CONC, g)
    return {"top": float(Hs.max()), "bars": n, "bar_h": H0, "ties": nt, "kicker": kick}


STAGE_BUILDERS = {"concrete": _stage_concrete, "formwork": _stage_formwork, "starter_bars": _stage_starter}


def _local_extent(pl: _PrismList, n0: int, e: dict) -> tuple:
    """Local-frame bounding rectangle (u0, u1, v0, v1) of prisms n0.. of an element, footprint included."""
    P = np.concatenate([np.asarray(p) for p in pl.polys[n0:]] + [e["corners"]], 0) - e["center"]
    lu, lv = P @ e["u"], P @ e["v"]
    return float(lu.min()), float(lu.max()), float(lv.min()), float(lv.max())


# ---------------------------------------------------------------------------------------------- scene
def build_prisms(static: dict, stages: dict, arm: str, rng, camera: dict, target_key: str) -> dict:
    """The scene of one sample: stage geometry of every element (stages[key]), core walls, beams and joints (under a
    slab), the target's BIM prism, and for arm 'clutter' one clutter draw plus the clutter stream for redraws.
    Draws exactly two numbers from rng whatever the arm (decision 6)."""
    if arm not in ARMS:
        raise ValueError("arm must be one of %s" % (ARMS,))
    st = static["storey"]
    tid = static["key_to_id"][target_key]
    by_id = {e["id"]: e for e in static["elements"]}
    if tid not in by_id:
        raise KeyError("target %s is not among the scene's elements" % target_key)
    seeds = rng.integers(0, 2 ** 62, size=2)
    base = _PrismList()
    envelopes, info = {}, {}
    for e in static["elements"]:
        g = np.random.default_rng([int(seeds[0]), e["id"]])
        n0 = len(base)
        stage = stages[e["key"]]
        info[e["key"]] = dict(stage=stage, **STAGE_BUILDERS[stage](base, e, st, g))
        envelopes[e["id"]] = _quads(e, [_local_extent(base, n0, e)])[0]
    gs = np.random.default_rng([int(seeds[0]), 999])
    for w in static["core_walls"]:
        base.add(w["poly"], 0.0, w["z1"], w["id"], P_CORE_WALL, M_STRUCT, var=float(gs.random()))
    for b in static["beams"]:
        base.add(b["poly"], st["beam_soffit"], st["slab_soffit"], b["id"], P_BEAM, M_STRUCT, var=float(gs.random()),
                 org=b["org"], ax=b["ax"])
    for j in static["joints"]:
        e = _site()["elements"][j["elem"]]
        base.add(j["poly"], st["beam_soffit"], st["slab_soffit"], j["id"], P_BEAM, M_STRUCT, var=float(gs.random()),
                 org=e["center"], ax=e["u"])
    te = by_id[tid]
    bim = _PrismList()
    bim.add(te["corners"], 0.0, static["bim_top"], tid, P_CONCRETE, M_CONC, org=te["center"], ax=te["u"])
    scene = {"arm": arm, "target_key": target_key, "target_id": tid, "storey": dict(st), "camera": dict(camera),
             "key_to_id": static["key_to_id"], "id_to_key": static["id_to_key"], "stages": dict(stages),
             "stage_info": info, "base": base.finalize(), "bim": bim.finalize(), "clutter": _empty_arrays(),
             "band": None, "clutter_rng": None, "clutter_ctx": None, "clutter_info": None}
    if arm == "clutter":
        crng = np.random.default_rng(int(seeds[1]))
        ctx = _clutter_context(static, envelopes, camera, te)
        cl, band, cinfo = _draw_clutter(ctx, crng)
        scene.update(clutter=cl, band=band, clutter_rng=crng, clutter_ctx=ctx, clutter_info=cinfo)
    return scene


def add_prisms(prisms: dict, polys, z0, z1, inst, part, mat=None, to="clutter") -> None:
    """Append prisms to a scene ('clutter' or 'base'; for tests and hand-made scenes). They are cast like any other
    prism; render_crop only redraws clutter in arm 'clutter'."""
    pl = _PrismList()
    polys = [np.asarray(p, float) for p in polys]
    z0 = np.broadcast_to(np.asarray(z0, float), (len(polys),))
    z1 = np.broadcast_to(np.asarray(z1, float), (len(polys),))
    for p, a, b in zip(polys, z0, z1):
        pl.add(p, a, b, inst, part, M_CONC if mat is None else mat, rgb=(0.5, 0.5, 0.5))
    prisms[to] = _concat_arrays(prisms[to], pl.finalize())


def scene_prisms(prisms: dict) -> dict:
    """All prisms of a scene in render index order (base, then the current clutter draw)."""
    return _concat_arrays(prisms["base"], prisms["clutter"])


# ---------------------------------------------------------------------------------------------- clutter
def _clutter_context(static: dict, envelopes: dict, camera: dict, te: dict) -> SimpleNamespace:
    """Fixed inputs of the clutter draws of one scene: storey, free area (slab minus openings), the blocked area
    (union of the elements' stage envelopes and the core walls, unbuffered: the 0.10 m clearance is tested with an
    exact distance), beams and joints (where a prop must stop at the beam soffit), camera and target."""
    import shapely
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    from shapely.prepared import prep
    s = _site()
    st = static["storey"]
    block = unary_union([Polygon(p) for p in envelopes.values()] + [Polygon(w["poly"]) for w in static["core_walls"]])
    shapely.prepare(block)
    beams = None
    if st["slab_above"]:
        beams = prep(unary_union([Polygon(b["poly"]) for b in static["beams"]] +
                                 [Polygon(j["poly"]) for j in static["joints"]]))
    cam = np.array([float(camera["x"]), float(camera["y"])])
    tgt = te["center"]
    d = float(np.hypot(*(tgt - cam)))
    return SimpleNamespace(st=st, free=s["free"], block=block, beams=beams, cam=cam, cam_pt=Point(cam),
                           tgt=tgt, d=d, psi0=float(math.atan2(tgt[1] - cam[1], tgt[0] - cam[0])))


class _Placer:
    """Placement rules of decision 9, applied to the plan footprint of every prism of an item (a stack and its
    bearers, a prop's plate and tube, a worker's four octagons), not to one summary outline. Each footprint must lie
    inside the slab and outside the openings, keep a distance > CLEAR_ELEM from the blocked area (exact:
    shapely.dwithin on the unbuffered union) and >= CLEAR_CAM from the camera, and keep >= CLEAR_ITEM from every
    footprint of the items placed before. A bounding circle per item skips the exact test for far item pairs."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.items = []                         # (centre, bounding radius, object array of shapely polygons)

    @staticmethod
    def geom(polys) -> tuple:
        """(centre, bounding radius, polygons) of an item's prism footprints, the form ok() and add() take."""
        from shapely.geometry import Polygon
        V = np.concatenate([np.asarray(p, float) for p in polys], 0)
        c = V.mean(0)
        G = np.empty(len(polys), dtype=object)
        G[:] = [Polygon(p) for p in polys]
        return c, float(np.hypot(*(V - c).T).max()), G

    def ok(self, g) -> bool:
        import shapely
        c, r, G = g
        ctx = self.ctx
        if shapely.distance(ctx.cam_pt, G).min() < CLEAR_CAM:
            return False
        if not shapely.contains(ctx.free, G).all() or shapely.dwithin(ctx.block, G, CLEAR_ELEM).any():
            return False
        for (c2, r2, G2) in self.items:
            if np.hypot(*(c - c2)) < r + r2 + CLEAR_ITEM and \
                    shapely.distance(G[:, None], G2[None, :]).min() < CLEAR_ITEM:
                return False
        return True

    def add(self, g) -> None:
        self.items.append(g)


def _jit(rng, rgb, s=0.05, lo=0.85, hi=1.12):
    return np.clip(np.asarray(rgb, float) * (1 + rng.normal(0, s, 3)) * rng.uniform(lo, hi), 0.0, 1.0)


def _sector_point(ctx, rng, rmin, rmax):
    r = float(rng.uniform(rmin, max(rmax, rmin + 0.1)))
    th = ctx.psi0 + float(rng.uniform(-SECTOR, SECTOR))
    return ctx.cam + r * np.array([math.cos(th), math.sin(th)])


def _yaw(rng, aligned_p=0.5):
    if rng.random() < aligned_p:
        return float(rng.integers(0, 2)) * (math.pi / 2)
    return float(rng.uniform(0, math.pi))


def _item_panel_stack(rng, c, yaw):
    """Stack of formwork panels on optional timber bearers (0.08 m wide, 0.05 m past both sides of the stack).
    Returns the prism specs (footprint, z0, z1, part, material, colour, prm); the placer checks every footprint."""
    L, W, H = float(rng.uniform(1.2, 2.7)), float(rng.uniform(0.5, 1.2)), float(rng.uniform(0.1, 1.5))
    k = int(rng.integers(0, len(FORM_PAL)))
    col = _jit(rng, FORM_PAL[k])
    steel = FORM_KIND[k] == 2
    tp = float(rng.uniform(0.10, 0.12)) if steel else float(rng.uniform(0.018, 0.027))
    hb = float(rng.uniform(0.06, 0.10)) if rng.random() < 0.5 else 0.0
    poly = _box(c, L, W, yaw)
    specs = [(poly, hb, hb + H, P_PANEL_STACK, M_PSTACK, col, (tp, 1.0 if steel else 0.0, 0.0))]
    if hb > 0:
        tcol = _jit(rng, TIMBER)
        R = _rot(yaw)
        for f in (-0.3, 0.3):
            specs.append((_box(c + R @ np.array([f * L, 0.0]), 0.08, W + 0.1, yaw), 0.0, hb, P_PANEL_STACK,
                          M_TIMBER, tcol, (0, 0, 0)))
    return specs


def _item_material_stack(rng, c, yaw):
    """Rebar bundle (p 0.4, on timber bearers with p 0.6), pallet of blocks (p 0.4) or a pile of bags (p 0.2).
    Returns the prism specs."""
    u = rng.random()
    R = _rot(yaw)
    if u < 0.4:
        L, W, H = float(rng.uniform(3, 12)), float(rng.uniform(0.2, 0.5)), float(rng.uniform(0.1, 0.3))
        dia = float(rng.uniform(0.012, 0.032))
        col = np.clip(REBAR_RUST + (REBAR_BLACK - REBAR_RUST) * rng.uniform(0, 1), 0, 1) * rng.uniform(0.85, 1.2)
        hb = float(rng.uniform(0.06, 0.10)) if rng.random() < 0.6 else 0.0
        specs = [(_box(c, L, W, yaw), hb, hb + H, P_MATERIAL_STACK, M_BUNDLE, np.clip(col, 0, 1), (dia, 0, 0))]
        if hb > 0:
            tcol = _jit(rng, TIMBER)
            for f in (-0.4, 0.0, 0.4):
                specs.append((_box(c + R @ np.array([f * L, 0.0]), 0.08, W + 0.1, yaw), 0.0, hb, P_MATERIAL_STACK,
                              M_TIMBER, tcol, (0, 0, 0)))
        return specs
    if u < 0.8:
        L, W, H = float(rng.uniform(1.0, 1.2)), float(rng.uniform(1.0, 1.2)), float(rng.uniform(0.5, 1.2))
        k = int(rng.integers(0, len(BLOCK_PAL)))
        col = _jit(rng, BLOCK_PAL[k], 0.03, 0.9, 1.08)
        hp = float(rng.uniform(0.12, 0.15))
        return [(_box(c, L, W, yaw), 0.0, H, P_MATERIAL_STACK, M_PALLET, col, (hp, BLOCK_SIZE[k, 0], BLOCK_SIZE[k, 1]))]
    L, W, H = float(rng.uniform(0.8, 1.6)), float(rng.uniform(0.5, 1.2)), float(rng.uniform(0.12, 0.9))
    col = _jit(rng, BAG_PAL[int(rng.integers(0, len(BAG_PAL)))], 0.03, 0.9, 1.08)
    return [(_box(c, L, W, yaw), 0.0, H, P_MATERIAL_STACK, M_BAG, col, (float(rng.uniform(0.10, 0.15)), 0, 0))]


def _item_worker(rng, c, yaw):
    """Worker-sized figure: legs, vest band, head and helmet as stacked octagonal prisms (r 0.20-0.25 m, 1.6-1.85 m).
    Returns the prism specs."""
    r, H = float(rng.uniform(0.20, 0.25)), float(rng.uniform(1.6, 1.85))
    rh, hh = float(rng.uniform(0.10, 0.12)), float(rng.uniform(0.10, 0.13))
    cloth = _jit(rng, CLOTH_PAL[int(rng.integers(0, len(CLOTH_PAL)))], 0.05, 0.85, 1.15)
    vest = _jit(rng, VEST_PAL[int(rng.integers(0, len(VEST_PAL)))], 0.03, 0.9, 1.05)
    skin = _jit(rng, SKIN_PAL[int(rng.integers(0, len(SKIN_PAL)))], 0.03, 0.9, 1.1)
    helm = _jit(rng, HELMET_PAL[int(rng.integers(0, len(HELMET_PAL)))], 0.03, 0.9, 1.05)
    return [(_octagon(c, r, yaw), 0.0, 0.50 * H, P_WORKER_BODY, M_CLOTH, cloth, (0, 0, 0)),
            (_octagon(c, r + 0.005, yaw), 0.50 * H, 0.80 * H, P_WORKER_BODY, M_VEST, vest, (0, 0, 0)),
            (_octagon(c, rh, yaw), 0.80 * H, H - hh, P_WORKER_BODY, M_SKIN, skin, (0, 0, 0)),
            (_octagon(c, rh + float(rng.uniform(0.025, 0.04)), yaw), H - hh, H, P_WORKER_HELMET, M_HELMET, helm,
             (0, 0, 0))]


def _draw_clutter(ctx, rng):
    """One clutter draw (decision 9). Returns (finalized prism arrays, band dict or None, info dict)."""
    from shapely.geometry import Polygon
    st = ctx.st
    pl = _PrismList()
    placer = _Placer(ctx)
    counts = {"props": 0, "panel_stacks": 0, "material_stacks": 0, "workers": 0, "line_items": 0}
    nid = [CLUTTER_ID0]

    def emit(specs):
        for poly, z0, z1, part, mat, col, prm in specs:
            pl.add(poly, z0, z1, nid[0], part, mat, rgb=col, var=float(rng.random()), prm=prm)
        nid[0] += 1

    # props on grids over 1-3 rectangles, only under a slab
    if st["slab_above"]:
        for _ in range(int(rng.integers(1, 4))):
            c = _sector_point(ctx, rng, 0.6, ctx.d + 5.0)
            Lr, Wr = float(rng.uniform(1.5, 5.0)), float(rng.uniform(1.5, 5.0))
            yaw = _yaw(rng, 0.8)
            gx, gy = float(rng.uniform(0.9, 1.5)), float(rng.uniform(0.9, 1.5))
            ox, oy = float(rng.uniform(0, gx)), float(rng.uniform(0, gy))
            col = _jit(rng, PROP_PAL[int(rng.integers(0, len(PROP_PAL)))], 0.04, 0.85, 1.1)
            galv = float(rng.random() < 0.6)            # galvanised inner (upper) tube, else painted like the rest
            galv_l = float(rng.uniform(0.9, 1.05))
            ts, plate = float(rng.uniform(0.048, 0.060)), float(rng.uniform(0.12, 0.16))
            plate_h, split = float(rng.uniform(0.006, 0.012)), float(rng.uniform(1.5, 2.0))
            R = _rot(yaw)
            us = np.arange(-Lr / 2 + ox, Lr / 2, gx)
            vs = np.arange(-Wr / 2 + oy, Wr / 2, gy)
            for uu in us:
                for vv in vs:
                    if counts["props"] >= 90:
                        continue
                    p = c + R @ np.array([uu, vv])
                    fp, tube = _box(p, plate, plate, yaw), _box(p, ts, ts, yaw)
                    g = placer.geom([fp, tube])
                    if not placer.ok(g):
                        continue
                    top = st["beam_soffit"] if ctx.beams.intersects(Polygon(tube)) else st["slab_soffit"]
                    emit([(fp, 0.0, plate_h, P_PROP, M_PLATE, col, (0, 0, 0)),
                          (tube, 0.0, top, P_PROP, M_PROP, col, (min(split, top - 0.3), galv, galv_l))])
                    placer.add(g)
                    counts["props"] += 1

    def place(maker, key, rmin, rmax, tries=15, center=None):
        for _ in range(tries):
            c = _sector_point(ctx, rng, rmin, rmax) if center is None else center()
            specs = maker(rng, c, _yaw(rng, 0.5) if maker is not _item_worker else float(rng.uniform(0, 0.8)))
            g = placer.geom([s[0] for s in specs])
            if placer.ok(g):
                emit(specs)
                placer.add(g)
                counts[key] += 1
                return True
        return False

    for _ in range(int(rng.integers(0, 3))):
        place(_item_panel_stack, "panel_stacks", 1.0, ctx.d + 5.0)
    for _ in range(int(rng.integers(1, 4))):
        place(_item_material_stack, "material_stacks", 1.0, ctx.d + 5.0)
    for _ in range(int(rng.integers(0, 3))):
        place(_item_worker, "workers", 1.0, ctx.d + 5.0)
    # with p 0.35, 1-3 items on the camera-target line between 0.8 m and d - 0.8 m
    if rng.random() < 0.35 and ctx.d - 0.8 > 0.8:
        dirv = (ctx.tgt - ctx.cam) / ctx.d
        for _ in range(int(rng.integers(1, 4))):
            maker = (_item_worker, _item_panel_stack, _item_material_stack)[int(rng.integers(0, 3))]
            place(maker, "line_items", 0, 0, tries=12,
                  center=lambda: ctx.cam + float(rng.uniform(0.8, ctx.d - 0.8)) * dirv)
    band = None
    if rng.random() < 0.12:
        band = {"side": int(rng.integers(0, 2)), "frac": float(rng.uniform(0.05, 0.28)),
                "ya": float(rng.uniform(0.0, 0.4)), "grey": float(rng.uniform(20, 200))}
    counts["band"] = band is not None
    counts["instances"] = nid[0] - CLUTTER_ID0
    return pl.finalize(), band, counts


def _redraw_clutter(scene: dict) -> None:
    cl, band, info = _draw_clutter(scene["clutter_ctx"], scene["clutter_rng"])
    scene.update(clutter=cl, band=band, clutter_info=info)


def band_rect(band, W: int, H: int) -> tuple:
    """Output-pixel rectangle (xa, xb, ya) of the foreground band: columns [xa, xb), rows [ya, H) (syn_gen rule)."""
    if band is None:
        return 0, 0, H
    pw = max(1, int(band["frac"] * W))
    ya = int(band["ya"] * H)
    return (0, pw, ya) if band["side"] == 0 else (W - pw, W, ya)


# ---------------------------------------------------------------------------------------------- camera, window
def crop_window(target_key: str, camera: dict):
    """The P0 crop window [x0, y0, x1, y1) of the target's BIM prism (z 0.20-3.20 m silhouette) for this camera,
    exactly as for real frames (croprule.silhouette_points / window_of, croprule.Camera()). None if behind."""
    s = _site()
    e = s["elements"][s["keys"].index(target_key)]
    R, O = _cam(camera)
    sp = croprule.silhouette_points(e["corners_src"], e["center_src"], O, R, croprule.Camera())
    if sp is None:
        return None
    return [int(x) for x in croprule.window_of(*sp)]


def sample_camera(target_key: str, rng, d_range=(1.5, 9.0), max_tries=400) -> dict:
    """A reference D7 pose for a target (tests and smoke runs; sim_dataset.py owns the dataset's pose list): the
    centre 1.5-9 m from the target centre, on the slab, outside openings, >= 0.5 m from every element footprint and
    core wall; heading at the target + N(0, 6 deg) clipped to +-15 deg; height U(1.30, 1.55) m; pitch N(3, 3) deg
    clipped to [-6, 12]; roll N(0, 1.5) deg clipped to +-5. Visibility is not checked here (see visibility())."""
    from shapely.geometry import Point
    s = _site()
    c = s["elements"][s["keys"].index(target_key)]["center"]
    for _ in range(max_tries):
        d = float(rng.uniform(*d_range))
        phi = float(rng.uniform(-math.pi, math.pi))
        xy = c + d * np.array([math.cos(phi), math.sin(phi)])
        P = Point(xy)
        if not s["free_prep"].contains(P) or s["obst"].distance(P) < 0.5:
            continue
        psi = math.atan2(c[1] - xy[1], c[0] - xy[0]) + math.radians(float(np.clip(rng.normal(0, 6), -15, 15)))
        cam = {"x": float(xy[0]), "y": float(xy[1]), "psi": float(psi), "cam_h": float(rng.uniform(1.30, 1.55)),
               "pitch_deg": float(np.clip(rng.normal(3, 3), -6, 12)),
               "roll_deg": float(np.clip(rng.normal(0, 1.5), -5, 5))}
        if crop_window(target_key, cam) is not None:
            return cam
    raise RuntimeError("no camera found for %s" % target_key)


def _rays(R, window, W, H):
    """Ray directions (H, W, 3) of the output pixels and the inside-the-virtual-frame mask (H, W)."""
    x0, y0, x1, y1 = (float(v) for v in window)
    u = x0 + (np.arange(W) + 0.5) * (x1 - x0) / W
    v = y0 + (np.arange(H) + 0.5) * (y1 - y0) / H
    xn = (u - CX) / FX
    yn = (v - CY) / FY
    dirs = xn[None, :, None] * R[0][None, None, :] + yn[:, None, None] * R[1][None, None, :] + R[2][None, None, :]
    inframe = ((v >= 0) & (v < FRAME_H))[:, None] & ((u >= 0) & (u < FRAME_W))[None, :]
    return np.ascontiguousarray(dirs), np.ascontiguousarray(inframe)


# ---------------------------------------------------------------------------------------------- numba kernels
@njit(cache=True, error_model="numpy")
def _bboxes(verts, vstart, z0, z1, O, R, wx0, wy0, sx, sy, W, H, tnear):
    """Output-pixel bounding box (i0, i1, j0, j1) of each prism's part with camera z >= tnear / 2 (projected
    corners plus near-plane crossings of the 3n edges, 1 px margin); empty boxes have i0 > i1."""
    P = z0.shape[0]
    out = np.empty((P, 4), np.int64)
    pts = np.empty((32, 3))
    zc = 0.5 * tnear
    for p in range(P):
        a = vstart[p]
        n = vstart[p + 1] - a
        for k in range(n):
            wx = verts[a + k, 0] - O[0]
            wy = verts[a + k, 1] - O[1]
            for h in range(2):
                wz = (z0[p] if h == 0 else z1[p]) - O[2]
                q = 2 * k + h
                pts[q, 0] = R[0, 0] * wx + R[0, 1] * wy + R[0, 2] * wz
                pts[q, 1] = R[1, 0] * wx + R[1, 1] * wy + R[1, 2] * wz
                pts[q, 2] = R[2, 0] * wx + R[2, 1] * wy + R[2, 2] * wz
        umin, umax, vmin, vmax = 1e300, -1e300, 1e300, -1e300
        cnt = 0
        for q in range(2 * n):
            if pts[q, 2] >= zc:
                u = FX * pts[q, 0] / pts[q, 2] + CX
                v = FY * pts[q, 1] / pts[q, 2] + CY
                umin = min(umin, u)
                umax = max(umax, u)
                vmin = min(vmin, v)
                vmax = max(vmax, v)
                cnt += 1
        for k in range(n):
            k2 = (k + 1) % n
            for e in range(3):
                if e == 0:
                    qa, qb = 2 * k, 2 * k + 1
                elif e == 1:
                    qa, qb = 2 * k, 2 * k2
                else:
                    qa, qb = 2 * k + 1, 2 * k2 + 1
                da = pts[qa, 2] - zc
                db = pts[qb, 2] - zc
                if (da < 0.0) != (db < 0.0):
                    s = da / (da - db)
                    x = pts[qa, 0] + s * (pts[qb, 0] - pts[qa, 0])
                    y = pts[qa, 1] + s * (pts[qb, 1] - pts[qa, 1])
                    u = FX * x / zc + CX
                    v = FY * y / zc + CY
                    umin = min(umin, u)
                    umax = max(umax, u)
                    vmin = min(vmin, v)
                    vmax = max(vmax, v)
                    cnt += 1
        if cnt == 0:
            out[p, 0], out[p, 1], out[p, 2], out[p, 3] = 1, 0, 1, 0
            continue
        jf0 = (umin - wx0) / sx - 0.5
        jf1 = (umax - wx0) / sx - 0.5
        fi1 = (vmax - wy0) / sy - 0.5
        fi0 = (vmin - wy0) / sy - 0.5
        if jf1 < -2.0 or fi1 < -2.0 or jf0 > W + 1.0 or fi0 > H + 1.0:
            out[p, 0], out[p, 1], out[p, 2], out[p, 3] = 1, 0, 1, 0
            continue
        j0 = max(int(np.floor(max(jf0, -2.0))) - 1, 0)
        j1 = min(int(np.ceil(min(jf1, W + 1.0))) + 1, W - 1)
        i0 = max(int(np.floor(max(fi0, -2.0))) - 1, 0)
        i1 = min(int(np.ceil(min(fi1, H + 1.0))) + 1, H - 1)
        out[p, 0], out[p, 1], out[p, 2], out[p, 3] = i0, i1, j0, j1
    return out


@njit(cache=True, error_model="numpy")
def _cast(vstart, nrm, off, z0, z1, bbox, O, dirs, inframe, tbuf, pbuf, fbuf, poff, tnear):
    """Nearest entry of each ray into each prism (convex footprint half-planes and the z slab), within the prism's
    box; updates tbuf / pbuf / fbuf where strictly nearer (so on exact ties the lower prism index wins)."""
    P = z0.shape[0]
    ox, oy, oz = O[0], O[1], O[2]
    for p in range(P):
        i0, i1, j0, j1 = bbox[p, 0], bbox[p, 1], bbox[p, 2], bbox[p, 3]
        if i0 > i1 or j0 > j1:
            continue
        a = vstart[p]
        b = vstart[p + 1]
        za = z0[p]
        zb = z1[p]
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if not inframe[i, j]:
                    continue
                dx = dirs[i, j, 0]
                dy = dirs[i, j, 1]
                dz = dirs[i, j, 2]
                if dz > 0.0:
                    tn = (za - oz) / dz
                    tf = (zb - oz) / dz
                    fc = FACE_BOTTOM
                elif dz < 0.0:
                    tn = (zb - oz) / dz
                    tf = (za - oz) / dz
                    fc = FACE_TOP
                else:
                    if oz < za or oz > zb:
                        continue
                    tn = -1e300
                    tf = 1e300
                    fc = -1
                if tf < tnear or tn >= tbuf[i, j]:
                    continue
                ok = True
                for q in range(a, b):
                    den = nrm[q, 0] * dx + nrm[q, 1] * dy
                    num = off[q] - (nrm[q, 0] * ox + nrm[q, 1] * oy)
                    if den < 0.0:
                        t = num / den
                        if t > tn:
                            tn = t
                            fc = q - a
                    elif den > 0.0:
                        t = num / den
                        if t < tf:
                            tf = t
                    elif num < 0.0:
                        ok = False
                        break
                    if tn > tf:
                        ok = False
                        break
                if ok and tn >= tnear and tn < tbuf[i, j]:
                    tbuf[i, j] = tn
                    pbuf[i, j] = p + poff
                    fbuf[i, j] = fc


@njit(cache=True, error_model="numpy")
def _pip(px, py, ex0, ey0, ex1, ey1, y0, h, nb, bstart, bidx):
    """Exact even-odd point-in-polygon test over the binned edges of _edge_bins."""
    b = int(np.floor((py - y0) / h))
    if b < 0 or b >= nb:
        return False
    inside = False
    for q in range(bstart[b], bstart[b + 1]):
        e = bidx[q]
        ya = ey0[e]
        yb = ey1[e]
        if (ya > py) != (yb > py):
            xi = ex0[e] + (py - ya) * (ex1[e] - ex0[e]) / (yb - ya)
            if px < xi:
                inside = not inside
    return inside


@njit(cache=True, error_model="numpy")
def _planes(tbuf, pbuf, dirs, inframe, O, slab_above, soffit,
            sx0, sy0, sx1, sy1, sb_y0, sb_h, sb_nb, sb_start, sb_idx,
            ox0, oy0, ox1, oy1, ob_y0, ob_h, ob_nb, ob_start, ob_idx, kind):
    """Floor (z 0 inside the slab; void inside an opening; background beyond the edge) and ceiling (slab soffit
    inside the slab and outside the openings, only under a slab), where nearer than the prism hit (prisms win ties).
    Writes kind (K_*) for every pixel and the plane depth into tbuf."""
    H, W = tbuf.shape
    for i in range(H):
        for j in range(W):
            if not inframe[i, j]:
                kind[i, j] = K_OUT
                continue
            dz = dirs[i, j, 2]
            tp = tbuf[i, j]
            got = False
            if dz < 0.0:
                t = -O[2] / dz
                if t < tp:
                    x = O[0] + t * dirs[i, j, 0]
                    y = O[1] + t * dirs[i, j, 1]
                    if _pip(x, y, sx0, sy0, sx1, sy1, sb_y0, sb_h, sb_nb, sb_start, sb_idx):
                        if _pip(x, y, ox0, oy0, ox1, oy1, ob_y0, ob_h, ob_nb, ob_start, ob_idx):
                            kind[i, j] = K_VOID
                        else:
                            kind[i, j] = K_FLOOR
                        tbuf[i, j] = t
                        pbuf[i, j] = -1
                        got = True
            elif dz > 0.0 and slab_above:
                t = (soffit - O[2]) / dz
                if t < tp:
                    x = O[0] + t * dirs[i, j, 0]
                    y = O[1] + t * dirs[i, j, 1]
                    if _pip(x, y, sx0, sy0, sx1, sy1, sb_y0, sb_h, sb_nb, sb_start, sb_idx) and not \
                            _pip(x, y, ox0, oy0, ox1, oy1, ob_y0, ob_h, ob_nb, ob_start, ob_idx):
                        kind[i, j] = K_CEIL
                        tbuf[i, j] = t
                        pbuf[i, j] = -1
                        got = True
            if not got:
                kind[i, j] = K_PRISM if pbuf[i, j] >= 0 else K_SKY


@njit(cache=True, error_model="numpy")
def _vis_counts(tsolo, tbuf, pbuf, inst, inframe, target, margin, bxa, bxb, bya):
    """(solo, occluded by element-type instances, occluded by clutter / band) over in-frame solo pixels."""
    H, W = tsolo.shape
    solo = 0
    oe = 0
    oc = 0
    for i in range(H):
        for j in range(W):
            if not inframe[i, j]:
                continue
            ts = tsolo[i, j]
            if not ts < 1e300:
                continue
            solo += 1
            if i >= bya and j >= bxa and j < bxb:
                oc += 1
                continue
            p = pbuf[i, j]
            if p >= 0:
                q = inst[p]
                if q != target and tbuf[i, j] < ts - margin:
                    if q >= CLUTTER_ID0:
                        oc += 1
                    else:
                        oe += 1
    return solo, oe, oc


@njit(cache=True, error_model="numpy")
def _fill_rays(R, wx0, wy0, sx, sy, dj, di, mask, dirs, inframe):
    """Directions of sub-pixel samples (offset dj, di output pixels from the centre) for masked pixels only; inframe
    marks the masked samples that fall inside the virtual frame."""
    H, W = mask.shape
    for i in range(H):
        for j in range(W):
            if not mask[i, j]:
                inframe[i, j] = False
                continue
            u = wx0 + (j + 0.5 + dj) * sx
            v = wy0 + (i + 0.5 + di) * sy
            inframe[i, j] = u >= 0.0 and u < FRAME_W and v >= 0.0 and v < FRAME_H
            xn = (u - CX) / FX
            yn = (v - CY) / FY
            for c in range(3):
                dirs[i, j, c] = xn * R[0, c] + yn * R[1, c] + R[2, c]


@njit(cache=True, error_model="numpy")
def _edge_mask(kind, pbuf, fbuf):
    """Pixels whose surface (kind, prism, face) differs from a 4-neighbour: where anti-aliasing samples go."""
    H, W = kind.shape
    out = np.zeros((H, W), np.bool_)
    for i in range(H):
        for j in range(W):
            for di, dj in ((0, 1), (1, 0)):
                i2 = i + di
                j2 = j + dj
                if i2 < H and j2 < W:
                    if kind[i, j] != kind[i2, j2] or pbuf[i, j] != pbuf[i2, j2] or fbuf[i, j] != fbuf[i2, j2]:
                        out[i, j] = True
                        out[i2, j2] = True
    return out


# ---------------------------------------------------------------------------------------------- procedural texture
@njit(cache=True, error_model="numpy")
def _u32(x):
    x = x & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x45D9F3B) & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x45D9F3B) & 0xFFFFFFFF
    return (x >> 16) ^ x


@njit(cache=True, error_model="numpy")
def _h2(ix, iy, seed):
    """Hash of an integer lattice point to [0, 1). Products stay below 2**63 (no signed overflow)."""
    h = ((ix & 0xFFFFFFFF) * 73856093) ^ ((iy & 0xFFFFFFFF) * 19349663) ^ ((seed & 0xFFFFFFFF) * 83492791)
    return _u32(h) * 2.3283064365386963e-10


@njit(cache=True, error_model="numpy")
def _vn(x, y, seed):
    """2-D value noise in [0, 1] with smoothstep interpolation."""
    fx = np.floor(x)
    fy = np.floor(y)
    ix = np.int64(fx)
    iy = np.int64(fy)
    tx = x - fx
    ty = y - fy
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    a = _h2(ix, iy, seed)
    b = _h2(ix + 1, iy, seed)
    c = _h2(ix, iy + 1, seed)
    d = _h2(ix + 1, iy + 1, seed)
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty


@njit(cache=True, error_model="numpy")
def _lod(lam, fp):
    """Weight of a feature of size lam seen with pixel footprint fp: 1 above 2 fp, 0 below fp."""
    w = lam / fp - 1.0
    return 0.0 if w <= 0.0 else (1.0 if w >= 1.0 else w)


@njit(cache=True, error_model="numpy")
def _fbm(x, y, seed, octaves, lam0, fp):
    """Centred value-noise fBm (about -0.5..0.5), base wavelength lam0 m, gain 0.5; octaves fade out below 2 fp."""
    s = 0.0
    amp = 1.0
    lam = lam0
    norm = 2.0 * (1.0 - 0.5 ** octaves)
    for o in range(octaves):
        w = _lod(lam, fp)
        if w <= 0.0:
            break
        s += amp * w * (_vn(x / lam, y / lam, seed + 1013 * o) - 0.5)
        amp *= 0.5
        lam *= 0.5
    return s / norm


@njit(cache=True, error_model="numpy")
def _line(x, period, width, fp):
    """Coverage (0..1) of lines of the given width every period, box-filtered over the pixel footprint."""
    d = abs(x - period * np.floor(x / period + 0.5))
    we = max(width, fp)
    c = (0.5 * we - d) / max(fp, 1e-6) + 0.5
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    return c * width / we


@njit(cache=True, error_model="numpy")
def _dots(s, w, gx, gy, r, fp):
    """Coverage of round dots of radius r at the centres of a gx x gy grid, box-filtered over the footprint."""
    ds = s - gx * (np.floor(s / gx) + 0.5)
    dw = w - gy * (np.floor(w / gy) + 0.5)
    d = math.sqrt(ds * ds + dw * dw)
    re = max(r, fp)
    c = (re - d) / max(fp, 1e-6) + 0.5
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    return c * (r / re) * (r / re)


@njit(cache=True, error_model="numpy")
def _clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


@njit(cache=True, error_model="numpy")
def _albedo(m, qi, f, s, w, lx, ly, z, fp, flen, zlo, zhi, sd, pr, pg, pb, q0, q1, q2,
            LP, EC, EF, EFK, EFS, ES, ESK, ECL, ER):
    """Albedo (r, g, b) of a prism surface point from its material class m (M_*). (s, w) = along-face distance and z
    on side faces, (lx, ly) on top / bottom faces; flen = face length; zlo / zhi = prism z range; sd = seed;
    (pr, pg, pb) = explicit clutter colour; q0..q2 = material parameters (prm)."""
    side = f < FACE_TOP
    qq = qi if qi < NE else NE - 1
    if not side:
        s = lx
        w = ly
    if m == M_CONC or m == M_STRUCT:
        if m == M_CONC:
            br, bg, bb = EC[qq, 0], EC[qq, 1], EC[qq, 2]
        else:
            br, bg, bb = LP[L_SR], LP[L_SG], LP[L_SB]
        a = 1.0 + 2.0 * LP[L_MOT] * _fbm(s, w, sd, 4, LP[L_MOTLAM], fp)
        a += LP[L_GRAIN] * _lod(0.005, fp) * (2.0 * _vn(s / 0.005, w / 0.005, sd + 7) - 1.0)
        st = 0.5 + _fbm(s + 17.3, 0.7 * w, sd + 11, 2, LP[L_STAINLAM], fp)
        if st > LP[L_STAINTHR]:
            a -= LP[L_STAIN] * (st - LP[L_STAINTHR]) / (1.0 - LP[L_STAINTHR] + 1e-6)
        if side:
            c = max(_line(s, LP[L_SEAMS], 0.004, fp), _line(w, LP[L_SEAMW], 0.004, fp))
            a *= 1.0 - LP[L_SEAMK] * c
            if m == M_CONC and LP[L_TIEON] > 0.5 and flen > 0.6:
                a *= 1.0 - 0.6 * _dots(s, w, LP[L_TIESX], LP[L_TIESY], LP[L_TIER], fp)
        if LP[L_BUG] > 0.0 and _vn(s / 0.004, w / 0.004, sd + 5) > 1.0 - LP[L_BUG]:
            a *= 1.0 - 0.45 * _lod(0.004, fp)
        return br * a, bg * a, bb * a
    if m == M_PANEL:
        br, bg, bb = EF[qq, 0], EF[qq, 1], EF[qq, 2]
        kd = EFK[qq]
        sm = EFS[qq]
        a = 1.0 + 0.09 * _fbm(s, w, sd, 3, 0.6, fp)
        if kd == 1:
            warp = _fbm(s, w, sd + 3, 2, 0.5, fp)
            a *= 1.0 + 0.10 * math.sin(6.283185307179586 * (s / 0.009 + 6.0 * warp)) * _lod(0.009, fp)
            a *= 1.0 + 0.12 * _fbm(4.0 * s, 0.25 * w, sd + 21, 2, 0.3, fp)
        elif kd == 2:
            a *= 1.0 + 0.14 * _line(w, 0.30 + 0.2 * (sd % 7) / 7.0, 0.04, fp)
            a *= 1.0 + 0.12 * _line(s, sm, 0.07, fp)
        c = max(_line(s, sm, 0.004, fp), _line(w, 2.0 * sm, 0.004, fp))
        a *= 1.0 - 0.45 * c
        sp = 0.5 + _fbm(s + 5.1, w + 2.3, sd + 9, 3, 0.35, fp)
        mx = 0.75 * _clamp01((sp - (1.0 - LP[L_FDIRT])) / 0.08)
        return (br * a * (1 - mx) + 0.62 * mx, bg * a * (1 - mx) + 0.61 * mx, bb * a * (1 - mx) + 0.58 * mx)
    if m == M_SOLDIER or m == M_TIMBER:
        if m == M_SOLDIER:
            br, bg, bb = ES[qq, 0], ES[qq, 1], ES[qq, 2]
            timber = ESK[qq] == 0
        else:
            br, bg, bb = pr, pg, pb
            timber = True
        a = 1.0 + 0.10 * _fbm(s, w, sd, 3, 0.4, fp)
        if timber:
            warp = _fbm(s, w, sd + 3, 2, 0.3, fp)
            g = math.sin(6.283185307179586 * ((s if m == M_SOLDIER else w) / 0.007 + 5.0 * warp))
            a *= 1.0 + 0.09 * g * _lod(0.007, fp)
        return br * a, bg * a, bb * a
    if m == M_CLAMP:
        br, bg, bb = ECL[qq, 0], ECL[qq, 1], ECL[qq, 2]
        a = 1.0 + 0.10 * _fbm(s, w, sd, 2, 0.1, fp)
        r = _clamp01((0.5 + _fbm(s, w, sd + 4, 2, 0.08, fp) - 0.62) * 5.0) * 0.5
        return (br * a * (1 - r) + 0.45 * r, bg * a * (1 - r) + 0.25 * r, bb * a * (1 - r) + 0.15 * r)
    if m == M_REBAR or m == M_TIE or m == M_BUNDLE:
        if m == M_BUNDLE:
            br, bg, bb = pr, pg, pb
        else:
            br, bg, bb = ER[qq, 0], ER[qq, 1], ER[qq, 2]
        a = 1.0
        if m == M_REBAR and side:
            a -= 0.35 * _line(w, 0.0125, 0.0035, fp)
        elif m == M_TIE and side:
            a -= 0.35 * _line(s, 0.0125, 0.0035, fp)
        elif m == M_BUNDLE:
            dia = q0
            if side and (f % 2) == 0:
                a -= 0.55 * _line(w - zlo, dia, 0.25 * dia, fp)
            elif side:
                a = 0.55 + 0.6 * _dots(s, w - zlo, dia, dia, 0.45 * dia, fp)
            else:
                a -= 0.55 * _line(ly, dia, 0.25 * dia, fp)
        rr = LP[L_RUST] * _clamp01(1.6 * (0.5 + _fbm(3.0 * s, w, sd, 2, 0.06, fp)) - 0.4)
        return (br * a * (1 - rr) + 0.52 * a * rr, bg * a * (1 - rr) + 0.29 * a * rr, bb * a * (1 - rr) + 0.15 * a * rr)
    if m == M_PROP or m == M_PLATE:
        a = 1.0 + 0.08 * _fbm(s, w, sd, 2, 0.2, fp)
        if m == M_PROP and z >= q0:              # inner (upper) tube: galvanised or painted, with pin holes
            if side:
                a *= 1.0 - 0.7 * _dots(s, w, max(flen, 1e-3), 0.10, 0.007, fp)
            if q1 > 0.5:
                return GALV_R * q2 * a, GALV_G * q2 * a, GALV_B * q2 * a
        elif m == M_PROP:
            if z > q0 - 0.08:                    # collar and adjusting nut at the top of the outer tube
                a *= 0.55
            if z < 0.25:
                a *= 0.80 + 0.8 * z
        return pr * a, pg * a, pb * a
    if m == M_PSTACK:
        a = 1.0 + 0.08 * _fbm(s, w, sd, 3, 0.4, fp)
        if side:
            c = _line(w - zlo, q0, 0.35 * q0, fp)
            if q1 < 0.5:
                return (pr * a * (1 - 0.8 * c) + 0.75 * 0.8 * c, pg * a * (1 - 0.8 * c) + 0.62 * 0.8 * c,
                        pb * a * (1 - 0.8 * c) + 0.45 * 0.8 * c)
            a *= 1.0 - 0.3 * c
        else:
            sp = 0.5 + _fbm(s + 5.1, w + 2.3, sd + 9, 3, 0.35, fp)
            mx = 0.6 * _clamp01((sp - 0.7) / 0.08)
            return (pr * a * (1 - mx) + 0.62 * mx, pg * a * (1 - mx) + 0.61 * mx, pb * a * (1 - mx) + 0.58 * mx)
        return pr * a, pg * a, pb * a
    if m == M_PALLET:
        a = 1.0 + 0.06 * _fbm(s, w, sd, 3, 0.3, fp)
        if side and z - zlo < q0:
            a *= 1.0 - 0.6 * _line(s, 0.35, 0.10, fp)
            return 0.60 * a, 0.48 * a, 0.32 * a
        if side:
            zz = z - zlo - q0
            course = np.floor(zz / q1)
            shift = 0.5 * q2 * (course % 2.0)
            c = max(_line(zz, q1, 0.010, fp), _line(s + shift, q2, 0.010, fp))
        else:
            c = max(_line(lx, q2, 0.010, fp), _line(ly, q1 * 1.5, 0.010, fp))
        a *= 1.0 - 0.35 * c
        return pr * a, pg * a, pb * a
    if m == M_BAG:
        a = 1.0 + 0.16 * _fbm(s, w, sd, 3, 0.12, fp)
        if side:
            a *= 1.0 - 0.35 * _line(w - zlo, q0, 0.012, fp)
        return pr * a, pg * a, pb * a
    if m == M_CLOTH:
        a = 1.0 + 0.24 * _fbm(s, w, sd, 3, 0.12, fp)
        return pr * a, pg * a, pb * a
    if m == M_VEST:
        rel = (z - zlo) / max(zhi - zlo, 1e-3)
        if side and ((0.28 < rel < 0.40) or (0.62 < rel < 0.74)):
            return 0.80, 0.82, 0.82
        a = 1.0 + 0.10 * _fbm(s, w, sd, 2, 0.12, fp)
        return pr * a, pg * a, pb * a
    if m == M_SKIN or m == M_HELMET:
        a = 1.0 + 0.06 * _fbm(s, w, sd, 2, 0.08, fp)
        if m == M_HELMET and not side:
            a *= 1.08
        return pr * a, pg * a, pb * a
    return 0.5, 0.5, 0.5


@njit(cache=True, error_model="numpy")
def _shade_app(kind, pbuf, fbuf, tbuf, dirs, O, pix_scale, verts, vstart, nrm, z0, z1, inst, mat, rgb, var, prm,
               org, ax, LP, EC, EF, EFK, EFS, ES, ESK, ECL, ER, slab_shadow, soffit,
               sx0, sy0, sx1, sy1, sb_y0, sb_h, sb_nb, sb_start, sb_idx,
               ox0, oy0, ox1, oy1, ob_y0, ob_h, ob_nb, ob_start, ob_idx, out):
    """Appearance-arm shading of every prism, floor, ceiling and void pixel (RGB, 0..255 float) into out. Under a
    slab the direct light is blocked exactly by the slab above: a point is sunlit only if its ray towards the light
    crosses the soffit plane outside the slab outline or inside an opening (prisms cast no shadows)."""
    H, W = kind.shape
    lx_, ly_, lz_ = LP[L_LX], LP[L_LY], LP[L_LZ]
    amb = LP[L_AMB]
    seed0 = np.int64(LP[L_SEED])
    for i in range(H):
        for j in range(W):
            k = kind[i, j]
            if k == K_SKY or k == K_OUT:
                continue
            dx = dirs[i, j, 0]
            dy = dirs[i, j, 1]
            dz = dirs[i, j, 2]
            dn = math.sqrt(dx * dx + dy * dy + dz * dz)
            t = tbuf[i, j]
            X = O[0] + t * dx
            Y = O[1] + t * dy
            Z = O[2] + t * dz
            ao = 1.0
            if k == K_PRISM:
                p = pbuf[i, j]
                f = fbuf[i, j]
                flen = 0.0
                if f == FACE_TOP:
                    nx, ny, nz = 0.0, 0.0, 1.0
                    s = 0.0
                elif f == FACE_BOTTOM:
                    nx, ny, nz = 0.0, 0.0, -1.0
                    s = 0.0
                else:
                    q = vstart[p] + f
                    nx, ny, nz = nrm[q, 0], nrm[q, 1], 0.0
                    q2 = q + 1 if q + 1 < vstart[p + 1] else vstart[p]
                    ex, ey = -ny, nx
                    s = (X - verts[q, 0]) * ex + (Y - verts[q, 1]) * ey
                    flen = math.sqrt((verts[q2, 0] - verts[q, 0]) ** 2 + (verts[q2, 1] - verts[q, 1]) ** 2)
                cosi = abs(nx * dx + ny * dy + nz * dz) / dn
                fp = t * pix_scale * dn / max(cosi, 0.2)
                rx = X - org[p, 0]
                ry = Y - org[p, 1]
                lx = rx * ax[p, 0] + ry * ax[p, 1]
                ly = -rx * ax[p, 1] + ry * ax[p, 0]
                sd = (np.int64(var[p] * 1e9) ^ (seed0 + 7919 * np.int64(inst[p]))) + 131 * np.int64(f)
                r, g, b = _albedo(mat[p], inst[p], f, s, Z, lx, ly, Z, fp, flen, z0[p], z1[p], sd,
                                  rgb[p, 0], rgb[p, 1], rgb[p, 2], prm[p, 0], prm[p, 1], prm[p, 2],
                                  LP, EC, EF, EFK, EFS, ES, ESK, ECL, ER)
                ao = 1.0 - LP[L_AOK] * math.exp(-max(Z, 0.0) / LP[L_AOH])
            elif k == K_FLOOR or k == K_VOID:
                nx, ny, nz = 0.0, 0.0, 1.0
                fp = t * pix_scale * dn / max(abs(dz) / dn, 0.05)
                if k == K_VOID:
                    a = 1.0 + 0.4 * _fbm(X, Y, seed0 + 3, 2, 0.5, fp)
                    r, g, b = LP[L_VR] * a, LP[L_VG] * a, LP[L_VB] * a
                    nz = 0.0
                else:
                    a = 1.0 + 2.0 * LP[L_FMOT] * _fbm(X, Y, seed0 + 101, 4, LP[L_FLAM], fp)
                    a += 0.06 * _lod(0.006, fp) * (2.0 * _vn(X / 0.006, Y / 0.006, seed0 + 103) - 1.0)
                    dd = 0.5 + _fbm(X + 3.7, Y - 1.3, seed0 + 105, 3, 1.1, fp)
                    mx = 0.85 * _clamp01((dd - (1.0 - LP[L_DIRT])) / 0.15)
                    r = (LP[L_FR] * (1 - mx) + LP[L_DR] * mx) * a
                    g = (LP[L_FG] * (1 - mx) + LP[L_DG] * mx) * a
                    b = (LP[L_FB] * (1 - mx) + LP[L_DB] * mx) * a
            else:   # ceiling
                nx, ny, nz = 0.0, 0.0, -1.0
                fp = t * pix_scale * dn / max(abs(dz) / dn, 0.05)
                a = 1.0 + 0.12 * _fbm(X, Y, seed0 + 201, 3, 0.7, fp)
                if LP[L_CTYPE] < 0.5:
                    pv = _h2(np.int64(np.floor(X / LP[L_CLX])), np.int64(np.floor(Y / LP[L_CLY])), seed0 + 203) - 0.5
                    a *= 1.0 + 2.0 * LP[L_CVAR] * pv
                    a *= 1.0 - 0.3 * max(_line(X, LP[L_CLX], 0.004, fp), _line(Y, LP[L_CLY], 0.004, fp))
                r, g, b = LP[L_CR] * a, LP[L_CG] * a, LP[L_CB] * a
            ndl = nx * lx_ + ny * ly_ + nz * lz_
            if ndl < 0.0:
                ndl = 0.0
            if ndl > 0.0 and slab_shadow and Z < soffit - 1e-6 and lz_ > 1e-6:
                sh = (soffit - Z) / lz_
                ex = X + sh * lx_
                ey = Y + sh * ly_
                if _pip(ex, ey, sx0, sy0, sx1, sy1, sb_y0, sb_h, sb_nb, sb_start, sb_idx) and not \
                        _pip(ex, ey, ox0, oy0, ox1, oy1, ob_y0, ob_h, ob_nb, ob_start, ob_idx):
                    ndl = 0.0
            hemi = 1.0 if nz >= 0.0 else 1.0 + nz * (1.0 - LP[L_AMBDN])     # bounce light on soffits
            ir = amb * hemi * LP[L_AR] + (1.0 - amb) * ndl * LP[L_LR]
            ig = amb * hemi * LP[L_AG] + (1.0 - amb) * ndl * LP[L_LG]
            ib = amb * hemi * LP[L_AB] + (1.0 - amb) * ndl * LP[L_LB]
            out[i, j, 0] = min(255.0 * max(r, 0.0) * ir * ao, 255.0)
            out[i, j, 1] = min(255.0 * max(g, 0.0) * ig * ao, 255.0)
            out[i, j, 2] = min(255.0 * max(b, 0.0) * ib * ao, 255.0)


@njit(cache=True, error_model="numpy")
def _shade_plain(kind, pbuf, fbuf, part, nrm, vstart, TAB, L, amb, out):
    """Plain arm: flat albedo per part, Lambert with one fixed light and ambient amb (RGB, 0..255 float)."""
    H, W = kind.shape
    for i in range(H):
        for j in range(W):
            k = kind[i, j]
            if k == K_PRISM:
                p = pbuf[i, j]
                f = fbuf[i, j]
                pi_ = part[p]
                if f == FACE_TOP:
                    nx, ny, nz = 0.0, 0.0, 1.0
                elif f == FACE_BOTTOM:
                    nx, ny, nz = 0.0, 0.0, -1.0
                else:
                    q = vstart[p] + f
                    nx, ny, nz = nrm[q, 0], nrm[q, 1], 0.0
            elif k == K_FLOOR:
                pi_ = P_FLOOR
                nx, ny, nz = 0.0, 0.0, 1.0
            elif k == K_CEIL:
                pi_ = P_CEILING
                nx, ny, nz = 0.0, 0.0, -1.0
            elif k == K_VOID:
                pi_ = P_VOID
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                continue
            ndl = nx * L[0] + ny * L[1] + nz * L[2]
            sh = amb + (1.0 - amb) * (ndl if ndl > 0.0 else 0.0)
            for c in range(3):
                out[i, j, c] = 255.0 * TAB[pi_, c] * sh


# ---------------------------------------------------------------------------------------------- appearance look
def _kelvin_rgb(T: float) -> np.ndarray:
    """Blackbody colour of temperature T (K), Tanner Helland's fit, scaled to unit Rec.709 luminance."""
    t = T / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = np.clip(np.array([r, g, b]), 0, 255) / 255.0
    return c / float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _concrete_rgb(L, w):
    L = np.asarray(L, float)[..., None]
    w = np.asarray(w, float)[..., None]
    return np.clip(L * (1 + np.array([0.07, 0.02, -0.09]) * w), 0, 1)


def _sample_look(rng) -> dict:
    """Per-sample palettes, textures and light of the appearance arms. A fixed number of draws (stream alignment
    between the appearance and clutter arms, decision 6). Palettes: module docstring."""
    LP = np.zeros(L_NLP)
    el, az = math.radians(rng.uniform(15, 75)), rng.uniform(0, 2 * math.pi)
    LP[L_LX:L_LZ + 1] = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    lc = _kelvin_rgb(float(rng.uniform(2700, 7500)))
    ac = 0.5 + 0.5 * lc
    ac = ac / float(0.2126 * ac[0] + 0.7152 * ac[1] + 0.0722 * ac[2])
    LP[L_LR:L_LB + 1] = lc
    LP[L_AR:L_AB + 1] = ac
    LP[L_AMB] = rng.uniform(0.35, 0.8)
    LP[L_AOK], LP[L_AOH] = rng.uniform(0.10, 0.35), rng.uniform(0.05, 0.25)
    Lc, wc = rng.uniform(0.45, 0.80), rng.uniform(-0.15, 1.0)
    EC = _concrete_rgb(np.clip(Lc + rng.normal(0, 0.035, NE), 0.45, 0.80),      # per element, kept inside the
                       np.clip(wc + rng.normal(0, 0.12, NE), -0.15, 1.0))       # sample ranges (spec 0.45-0.80)
    same = rng.random() < 0.5
    Ls, ws = rng.uniform(0.45, 0.80), rng.uniform(-0.15, 1.0)
    LP[L_SR:L_SB + 1] = _concrete_rgb(Lc if same else Ls, wc if same else ws)
    LP[L_MOT], LP[L_MOTLAM], LP[L_GRAIN] = rng.uniform(0.03, 0.12), rng.uniform(0.25, 0.9), rng.uniform(0.02, 0.08)
    LP[L_STAIN], LP[L_STAINLAM], LP[L_STAINTHR] = rng.uniform(0.0, 0.25), rng.uniform(0.3, 1.2), rng.uniform(0.55, 0.8)
    LP[L_SEAMK], LP[L_SEAMS], LP[L_SEAMW] = rng.uniform(0.0, 0.12), rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2)
    LP[L_TIEON] = float(rng.random() < 0.5)
    LP[L_TIESX], LP[L_TIESY], LP[L_TIER] = rng.uniform(0.45, 0.9), rng.uniform(0.45, 0.9), rng.uniform(0.008, 0.015)
    LP[L_BUG] = rng.uniform(0.0, 0.03)
    # formwork: one system per sample, or (p 0.25) a random system per element
    sysk = int(rng.integers(0, len(FORM_PAL)))
    per_el = rng.random() < 0.25
    elk = rng.integers(0, len(FORM_PAL), NE)
    kinds = elk if per_el else np.full(NE, sysk)
    EF = np.clip(FORM_PAL[kinds] * (1 + rng.normal(0, 0.05, (NE, 3))) * rng.uniform(0.85, 1.12, (NE, 1)), 0, 1)
    EFK = FORM_KIND[kinds].astype(np.int64)
    EFS = rng.uniform(0.6, 1.2, NE)
    sk = int(rng.integers(0, 4))
    ES = np.clip((EF.copy() if sk == 3 else np.tile(SOLDIER_PAL[sk], (NE, 1)))
                 * (1 + rng.normal(0, 0.04, (NE, 3))), 0, 1)
    ESK = np.full(NE, 0 if sk < 2 else 1, np.int64)
    ECL = np.clip(np.tile(CLAMP_PAL[int(rng.integers(0, len(CLAMP_PAL)))], (NE, 1))
                  * (1 + rng.normal(0, 0.04, (NE, 3))), 0, 1)
    tr = rng.uniform(0, 1)
    ER = np.clip((REBAR_RUST + (REBAR_BLACK - REBAR_RUST) * tr)[None, :] * rng.uniform(0.85, 1.2, (NE, 1)), 0, 1)
    LP[L_RUST] = rng.uniform(0.0, 0.6)
    LP[L_FDIRT] = rng.uniform(0.05, 0.45)
    LP[L_FR:L_FB + 1] = _concrete_rgb(rng.uniform(0.40, 0.72), rng.uniform(-0.1, 0.8))
    LP[L_DR:L_DB + 1] = np.clip(np.array([0.35, 0.30, 0.25]) * rng.uniform(0.6, 1.2), 0, 1)
    LP[L_DIRT], LP[L_FMOT], LP[L_FLAM] = rng.uniform(0.1, 0.6), rng.uniform(0.05, 0.15), rng.uniform(0.6, 2.0)
    LP[L_CR:L_CB + 1] = np.clip(LP[L_SR:L_SB + 1] * rng.uniform(0.9, 1.1), 0, 1)
    LP[L_CTYPE] = 0.0 if rng.random() < 0.6 else 1.0
    LP[L_CLX], LP[L_CLY], LP[L_CVAR] = rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), rng.uniform(0.02, 0.08)
    LP[L_VR:L_VB + 1] = np.array([0.04, 0.04, 0.05]) * rng.uniform(0.5, 2.0)
    LP[L_SEED] = float(rng.integers(0, 2 ** 31))
    LP[L_AMBDN] = rng.uniform(0.7, 1.3)
    if not HEMI_AMBIENT:              # drawn anyway, so the stream does not depend on the switch
        LP[L_AMBDN] = 1.0
    return {"LP": LP, "EC": np.ascontiguousarray(EC), "EF": np.ascontiguousarray(EF), "EFK": EFK,
            "EFS": EFS, "ES": np.ascontiguousarray(ES), "ESK": ESK, "ECL": np.ascontiguousarray(ECL),
            "ER": np.ascontiguousarray(ER)}


# ---------------------------------------------------------------------------------------------- rendering
def _cast_set(arr: dict, O, R, window, W, H, dirs, inframe, tbuf, pbuf, fbuf, poff: int) -> None:
    if arr["n"] == 0:
        return
    x0, y0, x1, y1 = (float(v) for v in window)
    bb = _bboxes(arr["verts"], arr["vstart"], arr["z0"], arr["z1"], O, R, x0, y0, (x1 - x0) / W, (y1 - y0) / H,
                 W, H, T_NEAR)
    _cast(arr["vstart"], arr["nrm"], arr["off"], arr["z0"], arr["z1"], bb, O, dirs, inframe, tbuf, pbuf, fbuf,
          poff, T_NEAR)


def _buffers(H, W):
    return np.full((H, W), np.inf), np.full((H, W), -1, np.int32), np.full((H, W), -1, np.int32)


def _vis_of(counts) -> tuple:
    solo, oe, oc = (int(x) for x in counts)
    vis = solo - oe - oc
    frac = vis / solo if solo > 0 else 0.0
    by = {(False, False): "none", (True, False): "element", (False, True): "clutter",
          (True, True): "both"}[(oe > 0, oc > 0)]
    return solo, vis, float(frac), by, oe, oc


def _geometry_pass(scene, camera, window, W, H, with_clutter=True, redraw=False):
    """Cast base, solo and clutter prisms (with the clutter redraw loop when redraw is True). Returns the buffers,
    the combined prism arrays and the visibility statistics."""
    R, O = _cam(camera)
    dirs, inframe = _rays(R, window, W, H)
    base = scene["base"]
    tb, pb, fb = _buffers(H, W)
    _cast_set(base, O, R, window, W, H, dirs, inframe, tb, pb, fb, 0)
    ts, ps, fs = _buffers(H, W)
    _cast_set(scene["bim"], O, R, window, W, H, dirs, inframe, ts, ps, fs, 0)
    tid = scene["target_id"]
    st_counts = _vis_counts(ts, tb, pb, base["inst"], inframe, tid, OCC_MARGIN, 0, 0, H)
    static_vis = _vis_of(st_counts)[2]
    tries = 0
    if not with_clutter:
        return dict(R=R, O=O, dirs=dirs, inframe=inframe, tbuf=tb, pbuf=pb, fbuf=fb, arrays=base,
                    vis=_vis_of(st_counts), static_vis=static_vis, tries=0, band=None)
    best = None
    n_try = MAX_CLUTTER_TRIES if redraw else 1
    for k in range(1, n_try + 1):
        if k > 1:
            _redraw_clutter(scene)
        cl = scene["clutter"]
        t1, p1, f1 = tb.copy(), pb.copy(), fb.copy()
        _cast_set(cl, O, R, window, W, H, dirs, inframe, t1, p1, f1, base["n"])
        arrays = _concat_arrays(base, cl)
        bxa, bxb, bya = band_rect(scene["band"], W, H)
        v = _vis_of(_vis_counts(ts, t1, p1, arrays["inst"], inframe, tid, OCC_MARGIN, bxa, bxb, bya))
        tries = k
        cand = dict(R=R, O=O, dirs=dirs, inframe=inframe, tbuf=t1, pbuf=p1, fbuf=f1, arrays=arrays, vis=v,
                    static_vis=static_vis, tries=k, band=scene["band"], clutter=cl, info=scene["clutter_info"])
        if best is None or v[2] > best["vis"][2]:
            best = cand
        if v[2] >= VIS_MIN or static_vis < VIS_MIN - VIS_TOL:
            best = cand
            break
    if best["clutter"] is not scene["clutter"]:      # restore the kept draw
        scene.update(clutter=best["clutter"], band=best["band"], clutter_info=best["info"])
    best["tries"] = tries
    return best


def _planes_of(g, scene, H, W):
    s = _site()
    sb, ob = s["slab_bins"], s["open_bins"]
    kind = np.empty((H, W), np.int8)
    st = scene["storey"]
    _planes(g["tbuf"], g["pbuf"], g["dirs"], g["inframe"], g["O"], st["slab_above"], st["slab_soffit"],
            sb["ex0"], sb["ey0"], sb["ex1"], sb["ey1"], sb["y0"], sb["h"], sb["nb"], sb["bstart"], sb["bidx"],
            ob["ex0"], ob["ey0"], ob["ex1"], ob["ey1"], ob["y0"], ob["h"], ob["nb"], ob["bstart"], ob["bidx"], kind)
    return kind


def _label_maps(kind, g, arrays, band, W, H):
    inst = np.full((H, W), ID_SKY, np.int32)
    part = np.full((H, W), P_SKY, np.uint8)
    pr = kind == K_PRISM
    pidx = g["pbuf"][pr]
    inst[pr] = arrays["inst"][pidx]
    part[pr] = arrays["part"][pidx]
    for k, i_, p_ in ((K_FLOOR, ID_FLOOR, P_FLOOR), (K_CEIL, ID_CEILING, P_CEILING), (K_VOID, ID_VOID, P_VOID),
                      (K_OUT, ID_OUTSIDE, P_NONE)):
        m = kind == k
        inst[m] = i_
        part[m] = p_
    depth = g["tbuf"].astype(np.float32)
    depth[(kind == K_SKY) | (kind == K_OUT)] = np.inf
    bm = _band_mask(band, kind)
    inst[bm] = BAND_ID
    part[bm] = P_BAND
    depth[bm] = 0.0
    return inst, part, depth


def _band_mask(band, kind) -> np.ndarray:
    """Output pixels covered by the foreground band: its rectangle, inside the virtual frame only (outside the frame
    a crop is grey whatever stands in front of the camera)."""
    H, W = kind.shape
    m = np.zeros((H, W), bool)
    if band is not None:
        xa, xb, ya = band_rect(band, W, H)
        m[ya:, xa:xb] = True
        m &= kind != K_OUT
    return m


def _shade(kind, pbuf, fbuf, tbuf, dirs, O, pix_scale, arrays, look, scene, out) -> None:
    """_shade_app with the scene's prism arrays, look and slab (for the slab shadow)."""
    s = _site()
    sb, ob = s["slab_bins"], s["open_bins"]
    st = scene["storey"]
    _shade_app(kind, pbuf, fbuf, tbuf, dirs, O, pix_scale, arrays["verts"], arrays["vstart"], arrays["nrm"],
               arrays["z0"], arrays["z1"], arrays["inst"], arrays["mat"], arrays["rgb"], arrays["var"], arrays["prm"],
               arrays["org"], arrays["ax"], look["LP"], look["EC"], look["EF"], look["EFK"], look["EFS"], look["ES"],
               look["ESK"], look["ECL"], look["ER"], bool(st["slab_above"] and SLAB_SHADOW), st["slab_soffit"],
               sb["ex0"], sb["ey0"], sb["ex1"], sb["ey1"], sb["y0"], sb["h"], sb["nb"], sb["bstart"], sb["bidx"],
               ob["ex0"], ob["ey0"], ob["ex1"], ob["ey1"], ob["y0"], ob["h"], ob["nb"], ob["bstart"], ob["bidx"], out)


def _antialias(img, kind, g, arrays, scene, window, W, H, look, bg_rgb) -> None:
    """Edge-adaptive anti-aliasing of the appearance arms (decision 14d): every pixel whose surface differs from a
    4-neighbour is replaced by the mean of 4 rotated-grid sub-pixel samples (cast, classified and shaded exactly like
    the centre sample). Label maps are not touched: they stay exact at the pixel centres."""
    edge = _edge_mask(kind, g["pbuf"], g["fbuf"])
    if not edge.any():
        return
    x0, y0, x1, y1 = (float(v) for v in window)
    sx, sy = (x1 - x0) / W, (y1 - y0) / H
    s = _site()
    sb, ob = s["slab_bins"], s["open_bins"]
    st = scene["storey"]
    acc = np.zeros((int(edge.sum()), 3))
    dirs = np.zeros((H, W, 3))                  # only edge pixels are written and read in every pass
    inside = np.zeros((H, W), np.bool_)
    tb, pb, fb = _buffers(H, W)
    k2 = np.empty((H, W), np.int8)
    sub = np.zeros((H, W, 3))
    for dj, di in AA_OFFSETS:
        _fill_rays(g["R"], x0, y0, sx, sy, dj, di, edge, dirs, inside)
        tb.fill(np.inf)
        pb.fill(-1)
        fb.fill(-1)
        _cast_set(arrays, g["O"], g["R"], window, W, H, dirs, inside, tb, pb, fb, 0)
        _planes(tb, pb, dirs, inside, g["O"], st["slab_above"], st["slab_soffit"],
                sb["ex0"], sb["ey0"], sb["ex1"], sb["ey1"], sb["y0"], sb["h"], sb["nb"], sb["bstart"], sb["bidx"],
                ob["ex0"], ob["ey0"], ob["ex1"], ob["ey1"], ob["y0"], ob["h"], ob["nb"], ob["bstart"], ob["bidx"], k2)
        _shade(k2, pb, fb, tb, dirs, g["O"], sx / FX, arrays, look, scene, sub)   # every edge pixel is written:
        skyk = edge & (k2 == K_SKY)                                                # surfaces here, sky and
        sub[skyk] = bg_rgb[skyk]                                                   # outside-frame samples below
        sub[edge & ~inside] = GREY
        acc += sub[edge]
    img[edge] = acc / len(AA_OFFSETS)


def _camera_stage(bgr, window, kind, rng) -> np.ndarray:
    """syn_render.photometric (gamma, contrast, brightness, vignette, blur, motion blur, noise) at the scale where a
    real camera applies it (decision 14a). A real crop is cut from the native 1920 x 1080 frame, which already carries
    the camera's tone curve, blur and noise; croprule.cut pads it with grey and resizes it. So when the window is
    narrower than the output, the shaded crop is reduced to the window's native size (INTER_AREA), photometric runs
    there, the native pixels outside the frame are set to grey 128 and the result is enlarged with INTER_CUBIC, as
    croprule.cut does: the noise comes out spatially correlated and the blur scales with the enlargement, as in a real
    crop. Otherwise photometric runs at the output size. Output pixels outside the frame are grey 128 at the end
    (decision 14c). The number of rng draws depends only on the window, so the appearance and clutter arms stay
    aligned."""
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in window)
    if EMULATE_NATIVE_RES and (x1 - x0) < W:
        wn, hn = x1 - x0, y1 - y0
        small = SR.photometric(cv2.resize(bgr, (wn, hn), interpolation=cv2.INTER_AREA), rng)
        un, vn = x0 + np.arange(wn), y0 + np.arange(hn)
        small[~(((vn >= 0) & (vn < FRAME_H))[:, None] & ((un >= 0) & (un < FRAME_W))[None, :])] = GREY
        bgr = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    else:
        bgr = SR.photometric(bgr, rng)
    bgr[kind == K_OUT] = GREY
    return bgr


def visibility(prisms: dict, camera: dict, window, target_key: str, out_wh=OUT_WH, with_clutter=False) -> dict:
    """Target visibility only (no shading, no redraw): for pose selection against the static scene (D7: visible
    share >= 0.5). The default out_wh is the render size, so the value is exactly the static visibility that
    render_crop's redraw rule sees (decision 10); about 11 ms per call. A smaller out_wh is faster but differs by up
    to about 0.007 (measured on 400 poses at 144 x 192)."""
    if prisms["target_key"] != target_key:
        raise ValueError("scene was built for %s" % prisms["target_key"])
    W, H = int(out_wh[0]), int(out_wh[1])
    has = prisms["clutter"]["n"] > 0 or prisms["band"] is not None
    g = _geometry_pass(prisms, camera, window, W, H, with_clutter=bool(with_clutter and has))
    solo, vis, frac, by, oe, oc = g["vis"]
    return {"solo_px": solo, "vis_px": vis, "vis_frac": frac, "occluded_by": by}


def render_crop(prisms: dict, camera: dict, window, arm: str, rng, target_key: str, out_wh=OUT_WH) -> dict:
    """Render one crop (see the module docstring). prisms is the scene from build_prisms (arm and target_key must
    match it); window the P0 window from crop_window (not None); rng the per-sample stream after build_prisms (read
    only by the appearance and clutter arms: look, background, photometric and JPEG quality, in that order); out_wh
    = (width, height), 3:4. In arm 'clutter' a redraw replaces prisms['clutter'] / prisms['band'] by the kept draw
    (decision 10); a hand-made clutter-arm scene without a clutter stream cannot be redrawn. solo_px = 0 (target not
    in the crop) gives vis_frac 0.0."""
    scene = prisms
    if arm != scene["arm"]:
        raise ValueError("scene was built for arm %s, not %s" % (scene["arm"], arm))
    if target_key != scene["target_key"]:
        raise ValueError("scene was built for %s, not %s" % (scene["target_key"], target_key))
    window = [int(v) for v in window]
    W, H = int(out_wh[0]), int(out_wh[1])
    has_clutter = arm == "clutter" or scene["clutter"]["n"] > 0 or scene["band"] is not None
    g = _geometry_pass(scene, camera, window, W, H, with_clutter=has_clutter, redraw=(arm == "clutter"))
    kind = _planes_of(g, scene, H, W)
    arrays = g["arrays"]
    band = g["band"]
    inst, part, depth = _label_maps(kind, g, arrays, band, W, H)
    solo, vis, frac, by, oe, oc = g["vis"]
    img = np.zeros((H, W, 3))
    if arm == "plain":
        _shade_plain(kind, g["pbuf"], g["fbuf"], arrays["part"], arrays["nrm"], arrays["vstart"], PLAIN_ALBEDO,
                     PLAIN_LIGHT, PLAIN_AMBIENT, img)
        img[kind == K_SKY] = PLAIN_BACKGROUND
        img[kind == K_OUT] = GREY
        bgr = np.ascontiguousarray(np.clip(np.rint(img[..., ::-1]), 0, 255).astype(np.uint8))
        if band is not None:          # only in hand-made scenes: the plain arm never draws clutter
            bgr[_band_mask(band, kind)] = int(round(band["grey"]))
        jpeg_q = 90
    else:
        look = _sample_look(rng)
        x0, y0, x1, y1 = window
        _shade(kind, g["pbuf"], g["fbuf"], g["tbuf"], g["dirs"], g["O"], (x1 - x0) / W / FX, arrays, look, scene, img)
        bg = SR.procedural_background(H, W, rng)
        bg_rgb = bg[..., ::-1].astype(float)
        sky = kind == K_SKY
        img[sky] = bg_rgb[sky]
        img[kind == K_OUT] = GREY
        if ANTIALIAS:
            _antialias(img, kind, g, arrays, scene, window, W, H, look, bg_rgb)
        bgr = np.ascontiguousarray(np.clip(np.rint(img[..., ::-1]), 0, 255).astype(np.uint8))
        if band is not None:
            xa, xb, ya = band_rect(band, W, H)
            bgr[ya:, xa:xb] = int(round(band["grey"]))
            ks = 2 * max(1, int(round(10.5 * W / 1280.0))) + 1
            bgr[:, xa:xb] = cv2.GaussianBlur(np.ascontiguousarray(bgr[:, xa:xb]), (ks, ks), 0)
        bgr = _camera_stage(bgr, window, kind, rng)
        jpeg_q = int(rng.integers(60, 96))
    return {"bgr": bgr, "inst": inst, "part": part, "depth": depth, "solo_px": solo, "vis_px": vis,
            "vis_frac": frac, "occluded_by": by, "clutter_tries": int(g["tries"]), "jpeg_q": jpeg_q,
            "window": window, "occ_element_px": oe, "occ_clutter_px": oc, "static_vis_frac": float(g["static_vis"]),
            "band": band is not None}


def encode_crop(out: dict) -> bytes:
    """JPEG bytes of a rendered crop at its quality (90 plain, U{60..95} otherwise)."""
    return croprule.encode_jpeg(out["bgr"], out["jpeg_q"])


# ---------------------------------------------------------------------------------------------- CLI
def _demo(n: int = 6) -> None:
    """Write a few crops of every arm to work/out/cmp728/dev/sim_demo/ (scratch)."""
    out_dir = os.path.join(DEV, "sim_demo")
    os.makedirs(out_dir, exist_ok=True)
    keys = _site()["keys"]
    rows = []
    for k in range(n):
        r0 = np.random.default_rng([SEED, k])
        key = keys[int(r0.integers(0, len(keys)))]
        stage = CLASSES[k % 3]
        storey = sample_storey(r0)
        cam = sample_camera(key, r0)
        static = make_static_scene(storey, r0)
        stages = sample_stages(key, stage, r0)
        win = crop_window(key, cam)
        for arm in ARMS:
            rng = np.random.default_rng([SEED, k, 1])
            sc = build_prisms(static, stages, arm, rng, cam, key)
            o = render_crop(sc, cam, win, arm, rng, key)
            p = os.path.join(out_dir, "demo_%02d_%s.jpg" % (k, arm))
            with open(p + ".tmp", "wb") as f:
                f.write(encode_crop(o))
            os.replace(p + ".tmp", p)
            rows.append({"k": k, "arm": arm, "key": key, "stage": stage, "vis_frac": o["vis_frac"],
                         "occluded_by": o["occluded_by"], "clutter_tries": o["clutter_tries"]})
    p = os.path.join(out_dir, "demo.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "provenance": provenance()}, f, indent=1)
    os.replace(p + ".tmp", p)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        _demo(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
