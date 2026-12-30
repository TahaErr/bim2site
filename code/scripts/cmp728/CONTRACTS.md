# CMP 728 course pipeline: data contracts (v2, 2026-11-28 01:25 +0300)

All modules in scripts/cmp728/ follow these contracts and the design decisions D1-D14 in
work/out/cmp728/protocol.md (Section 1). Outputs go to work/out/cmp728/. Paths are relative to the project root
unless stated. Python 3.13 (anaconda, `python` in Git Bash), numpy 2.x, torch 2.11
(cu128), shapely 2.1, scipy, scikit-learn 1.7, opencv, pycolmap 4.2, ifcopenshell 0.8.5.

v2 adds: real-frame geometry, the crop rule, simulator outputs, feature and model paths. Every v1 item still holds,
except where v2 overrides it (the camera height and the crop rule).

## Names
- Floors: "Kat_1", "Kat_2" (real tests). "Kat_3" exists only in simulation (no accepted registration). PhD floor
  codes: "1d" = Kat_1, "2d" = Kat_2.
- Elements (targets): the 51 non-artefact rectangles of work/out/q7/k2acc/register/sheet_k13.json. K13_1 is excluded.
  Keys are produced by the PhD's col_keys rule: the cid, or 'cid@<index into sheet_k13 columns>' when a cid repeats
  (only S9021: S9021@23 is the 0.5x0.5 column and S9021@42 is the 1.85x0.25 wall). A floor-column id is
  '<floor code>_<key>', e.g. '2d_S9021@23'.
- Classes (index order is fixed): 0 "starter_bars", 1 "formwork", 2 "concrete".
- Extra user-label values (never predicted): "mixed_unclear", "not_a_column".
- Training arms: "plain", "appearance", "clutter". Baselines: "vlm_qwen25vl7b", "constant_concrete".
- Seeds: training seeds 0, 1, 2; tour seeds 0, 1, 2; simulator pose seed 20261128.

## Frames and units
- Plan frame ('sheet_00 frame'): metres, right-handed, axes along the DWG axes, z up from the walking surface of the
  storey. Yaw/heading psi is counter-clockwise from +x, in radians in code (degrees in PhD CSV files).
- Camera rows are right, down, forward. +pitch = nose down (verify_attitude.cam_matrix convention, the poses.csv
  convention). Pixel u is to the right and v down; origin at the top-left pixel corner; pixel centres at +0.5.
- Virtual / real camera: 1920x1080, pinhole, fx = fy = 976.9 (= 960/tan 44.5 deg), cx 960, cy 540. Real frames use
  their own map's camera (fx, fy, cx, cy from work/sfm/K2A_<f>_gate_a/sfm.json). Distortion (k1 about 0.007) is
  ignored in projection; this is declared.
- Robot camera: level, height 1.43 m (median of the real walk). Simulator crops sample height, pitch and roll per D7.

## Geometry input (consumed by robot.py)
- Obstacles: a list of polygons, each an (N, 2) float array in plan metres: elements, core walls and openings.
- Boundary: the slab outline polygon; outside it is occupied.
- Walked area: cells within 1.0 m of the usable real camera positions of that floor.

## Robot (robot.py) - unchanged from v1
Unicycle; |v| <= 0.5 m/s; |omega| <= 1.0 rad/s; |dv/dt| <= 0.5 m/s^2; |domega/dt| <= 2.0 rad/s^2; dt 0.05 s; footprint
radius 0.30 m; grid 0.10 m inflated by radius + 0.05 m; A* or dijkstra on the 8-connected grid plus line-of-sight
shortcutting; pure pursuit with lookahead 0.6 m; turn in place; capture at <= 0.10 m and <= 2 deg; collisions are
checked on the un-inflated grid; tour order is nearest neighbour plus 2-opt; localization noise x,y N(0, 0.05 m), psi
N(0, 0.2 deg).

## Crop rule (shared by simulator and real crops; the PhD's frozen P0/W6 rule)
1. Silhouette: project the element's footprint prism at 12 heights z = linspace(0.20, 3.20, 12) m above the walking
   surface. Take the two silhouette corners (extreme bearings) and their image points: left (12 x 2) and right
   (12 x 2).
2. Natural window: w_mid = the box width at mid-height. Horizontal margin = max(1.0 * w_mid, 48 px) on each side.
   Vertical extent = the union of the left and right points clipped to the frame rows, with a margin of
   max(0.08 * clipped height, 48 px) above and below.
3. Window: the smallest 3:4 (w:h) window containing the natural window, centred horizontally on the box centre; it
   may be slid only vertically to stay inside the frame; anything still outside the 1920x1080 frame is grey (128).
4. Output: one isotropic resize to 576x768 (INTER_AREA when shrinking, INTER_CUBIC when enlarging), JPEG quality 90.
Reference implementation: scripts/w6_zoom.py natural_window / fixed_window / cut_fixed, and scripts/crop_std.py
(frozen; import, never edit). Real re-cuts at zero pose noise must reproduce the views.json 'window' within 2 px.

## Simulator outputs (sim_render.py, sim_dataset.py)
- work/out/cmp728/sim/<arm>/img/<sample_id>.jpg: 576x768 crops, JPEG quality 90 for plain, U{60..95} for the other
  arms.
- work/out/cmp728/sim/poses.csv: one row per sample. Columns: sample_id, split (train|val), target_key, label (class
  name), stage map hash, camera x, y, psi, cam_h, pitch_deg, roll_deg, beam_soffit, slab_soffit, slab_above (0/1),
  window x0, y0, x1, y1, seed.
- work/out/cmp728/sim/<arm>/manifest.csv: sample_id, split, label, vis_frac (target visible / target solo pixels),
  occluded_by (none|element|clutter|both), clutter_tries, img path, sha256.

## Real crops (real_frames.py, tours.py)
- work/out/cmp728/real/tours.json: per floor and tour seed, the start pose, goal order, per column {status in
  captured|timeout|unreachable|not_accepted, goal pose, reached pose, chosen view item, pose distance m, heading
  difference deg, path length, time}, plus the trajectory file path.
- work/out/cmp728/real/crops_manifest.csv: crop_id, variant (noise|zero), floor, tour, column_id, view_item, frame,
  frame_path, noise_dx, noise_dy, noise_dpsi_deg, x0, y0, x1, y1, crop_path, sha256.
  crop_id = '<variant>_<floor code>_<key>_tour<k>'.

## Features and models (features.py, train_head.py)
- DINOv2 ViT-S/14, offline: torch.hub.load(~/.cache/torch/hub/facebookresearch_dinov2_main, 'dinov2_vits14',
  source='local', pretrained=False), then load_state_dict(torch.load(.../checkpoints/dinov2_vits14_pretrain.pth,
  weights_only=True), strict=True). Input: RGB 576x768 resized to 392x518 (bicubic), ImageNet mean and std. Feature:
  concat(x_norm_clstoken, mean of x_norm_patchtokens), 768-d float32.
- work/out/cmp728/features/<set>.npz {ids, feats (N, 768) float32, sha256 (N,)}. Sets: sim_<arm>, real_noise,
  real_zero.
- work/out/cmp728/models/<arm>_seed<k>.pt, plus <arm>_seed<k>.json (training curve, best epoch, sim val macro-F1).
- Predictions: work/out/cmp728/preds/<variant>/<model>_seed<k>.csv (columns as v1). The simulator cross-arm matrix
  goes to work/out/cmp728/preds_sim/<train_arm>_seed<k>__on_<test_arm>.csv.

## Predictions (unchanged from v1)
Columns: crop_id, model, seed, pred, p_starter_bars, p_formwork, p_concrete.

## User labels (unchanged from v1)
{ "labeler": "user", "pass": 1 or 2, "items": [ {"floor": ..., "column_id": ..., "label": one of the classes or
extra values, "time": ISO string} ] }

## Atomic writes and hashes
Write to <path>.tmp, then os.replace. Every result file records the sha256 of its inputs and of the script that
wrote it.
