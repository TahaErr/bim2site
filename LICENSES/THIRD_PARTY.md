# Models, programs and assets of others

No model, program or asset of the three tables below is copied into this repository. Some code files hold ports of code
of others, see "Ported code". The heads and the flight policy in `checkpoints/` were trained in this project.
`assets.csv` lists the asset files with their source, size and SHA-256.

## Models

| Resource | Version | Licence |
|---|---|---|
| DINOv2 ViT-S/14 (first site), ViT-B/14 (second site) | hub copy, commit not recorded | Apache-2.0 |
| V-JEPA 2 ViT-L, `facebook/vjepa2-vitl-fpc64-256` | revision b3c1679b7c34 | MIT, as in the report (no licence file in the local copy) |
| Qwen2.5-VL-3B-Instruct | revision 66285546d2b8 | Qwen Research License, non-commercial use only |
| Qwen3-VL-4B-Instruct | revision ebb281ec70b0 | Apache-2.0 |
| Qwen2.5-VL-7B, `qwen2.5vl:7b` in Ollama | digest 5ced39dfa4ba | Apache-2.0 |
| Qwen3-VL-8B, `qwen3-vl:8b-instruct` in Ollama | digest 70e58e37beb1 | Apache-2.0 |

No LoRA adapter is in this repository. The adapters of Qwen2.5-VL-3B fall under the Qwen Research License.

## Programs

| Program | Version | Licence |
|---|---|---|
| PyTorch | 2.11.0 | BSD-3-Clause |
| scikit-learn | 1.7.2 | BSD-3-Clause |
| Transformers, PEFT | 5.20.2, 0.21.2 | Apache-2.0 |
| Stable-Baselines3, Gymnasium | 2.9.2, 1.4.0 | MIT |
| NVIDIA Isaac Sim | 6.2.0 | NVIDIA licence, no redistribution |
| three.js | 0.170.0 | MIT |
| Ollama (runs Qwen2.5-VL-7B and Qwen3-VL-8B) | 0.40.16 (first site), 0.40.22 (second site) | MIT |
| Brush | 0.3.0 | Apache-2.0 |
| COLMAP through pycolmap | 4.2.0 | BSD |
| IfcOpenShell | 0.8.5 | LGPL-3.0 or later |
| Ultralytics (a detector used to place the second-site walks) | 8.4.144 | AGPL-3.0 |

The licences of the other packages in `env/requirements.txt` are on their package pages.

## Ported code

`code/scripts/isaac/jsmath.py` and `code/scripts/isaac/jsnum.py` are Python ports of functions of V8 and of fdlibm, the
library that V8 uses for them. The notices of both are in `FDLIBM_V8.txt`.

These files in `code/scripts/` hold ports of parts of three.js 0.170.0. The notice is in `THREE_JS.txt`.

| File | Ported part |
|---|---|
| `isaac/look.py` | sky shader, colour conversion, fog and ACES tone mapping |
| `isaac/meshes.py` | cylinder geometry |
| `isaac/m4_checks.py` | matrix from position, quaternion and scale, and quaternion product |
| `cmp728/sim3d/web/datagen_math.js`, `samedata/sim3d/web/datagen_math.js` | quaternion from a rotation matrix |
| `cmp728/sim3d/web/datagen_render.js`, `samedata/sim3d/web/datagen_render.js` | noise of the ambient occlusion pass |
| `cmp728/sim3d/web/sensors.js`, `samedata/sim3d/web/sensors.js` | matrices of the ACES tone mapping |

## Measured values

Most colours in `code/scripts/isaac/pbr.py` come from published measurements and standards or are derived from them.
The other colours and most roughness values are estimates. The file marks each material as measured, derived or
estimated and names the sources it has. The Physically Based database is CC0. The Spectral Materials Database of
J. A. Jakubiec is public and states no licence.

## Assets

| Asset | Source | Licence |
|---|---|---|
| 16 sky photos, 4k HDR | Poly Haven | CC0 |
| 10 texture sets, 2k | Poly Haven | CC0 |
| 4 construction workers | NVIDIA Isaac Sim asset server | NVIDIA Isaac Sim Additional Software and Materials License |

The NVIDIA characters may not be redistributed, so their files are not in this repository. They can be seen in the
Isaac Sim videos. No figure of a paper is used.
