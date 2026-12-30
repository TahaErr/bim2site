# Detailed guide

This guide describes the files of the repository in detail. The report it refers to is the final report of the course
CMP 728 Robot Learning, which has the title "Train in the BIM, Inspect the Site: Sim-Trained Perception for a
Construction-Inspection Robot".

The repository holds the code, the stored answers of the second-site readers, one row for each flight, small model
files, the videos and one command that recomputes the result tables. An archive with the same code, without the videos,
was handed in with the report. It also holds three files of `data/first_site/` that are not here. `labels.csv` gives the
labels of the first-site elements, and 46 of them also belong to a test of the doctoral work.
`predictions_noise.csv` and `predictions_zero.csv` give the answers of the readers for these elements, and the labels
can be worked out from the answers and the scores. The archive also holds nine scripts that are left out here, see
"What is not here, and why".

## One command

```bash
bash reproduce.sh
```

It needs Python 3 with numpy. It took about 2 seconds on the author's machine (Ryzen 7 9800X3D, CPU only). With
matplotlib it also draws the accuracy figure. On Windows use Git Bash, or run `python reproduce_tables.py`. Another
interpreter can be chosen with `PYTHON=/path/to/python bash reproduce.sh`.

The script reads `data/`, computes the scores with the same resampling as the original scorers, and compares them with
stored values, which are copied to `expected/`. It prints PASS or FAIL for each value and exits with 0 only if every
compared value passes. The tolerance is 1e-9 where the source file stores the full value and 5e-4 where it stores a
rounded one.

There are 1,415 stored values. The 398 values of the first site need the three files that are not here, so the command
compares the other 1,017 and marks the 398 with SKIP in `results/comparison.csv`. In the archive, which has these files,
it gave 1,415 PASS and 0 FAIL. The files in `results/` come from that run, and running the command here replaces all of
them except the `first_site_*.csv` files and the figure with both sites. Here the script draws the second site alone, in
`results/figure_accuracy_second_site.pdf`. The tables are written to `results/tables.md`, which then has no first-site
tables, and to one CSV file for each table.

The stored values have three origins:

| Values | Origin |
|---|---|
| 902 | files that the scoring scripts of the project wrote between 28 November and 22 December 2026 |
| 503 | second-site scores, intervals and simulator differences, recalculated on 26 December, after the first scores |
| 10 | coverage intervals of five planners on the 40 held-out scenes, calculated on 28 December 2026 for the report |

Of the 1,415 values, 104 are simple arithmetic from stored values and are marked as derived. Each value in `expected/`
names its source file, some with a shorter folder name. These files are in the project folder of the author and not in
this repository. The scores of the first-site heads on held-out renders are read from a file, so for them only the mean
over the seeds is checked.

## Flight demo

```bash
python fly_demo.py          # one random floor plan at three prop densities, about one minute
python fly_demo.py --all    # nine random storeys, four to five minutes

python draw_flights.py --out flight.mp4    # the flights on one storey as a video, one to two minutes
```

The demo flies the learned policy and the greedy planner on storeys that are made from code and a seed. It needs
numpy 2, scipy, shapely, opencv-python, torch, gymnasium and stable-baselines3, and no GPU. It accepts only the
validation seeds 2000 to 2002 and does not fly the test storeys (seeds 1000 to 1049) again. On these nine storeys the
learned policy covers 0.908 of the columns on average, and greedy covers all of them. The worst flight of the learned
policy views 9 of 32 columns (seed 2000, high density). All 18 flights were equal to the recorded ones on the author's
machine. On another machine a flight can differ, because one changed step changes the rest of the flight.

`draw_flights.py` flies both planners on one of these storeys and draws the map, the path and the viewed columns. It
also needs pillow and the program ffmpeg. The options `--seed` and `--level` choose the storey.

## What the command repeats and what it does not

It repeats the last step: from the stored answers, probabilities and flight rows to the scores, intervals, differences
and failure counts.

It does not repeat rendering, training, feature extraction, the answers of the vision-language models or the flights in
the building. These need the building model, the site images or a GPU for many hours. The whole pipeline was never
repeated from start to end. The code of these steps is in `code/` for reading.

## From the report to the files

The table, figure and section numbers are those of the final report. Every file `results/first_site_*.csv` needs the
three files that are not here and is stored as the archive run made it.

| Report | Produced by the command | Not recomputed |
|---|---|---|
| Table 1, main result | `results/first_site_noise.csv`, `..._differences.csv` | time per crop |
| Hypotheses, appearance against the VLM | `results/first_site_noise_differences.csv` | |
| Restricted answers (Section 6) | `results/first_site_noise_restricted.csv` | |
| Table 2, flights | `results/flights_heldout40_deterministic.csv`, `..._differences.csv` | |
| Table 3, failures | `results/first_site_noise_failures.csv` | |
| Recall of formwork and concrete | `results/first_site_noise_recall.csv` | |
| Table 4, seeds and storeys | `results/first_site_noise.csv`, `results/first_site_noise_storeys.csv` | |
| Table 5, training sets | `results/second_site_11nov_training_sets.csv` | |
| Figure 1, example crops | | all, it shows site images |
| Figure 2, accuracy | `results/figure_accuracy.pdf`, `results/second_site_11nov_window.csv` | panel (a), it needs the three files that are not here |
| Figure 3, simulators | | all, rendering needs the building model |
| Figure 4a, pose noise | | all |
| Figure 4b, random storeys | `results/flights_random150.csv`, `..._differences.csv` | |
| Figure 5a, coverage of each scene | | drawing, the values are in `data/flights/heldout40.csv` |
| Coverage without one scene, 0.954 | `results/tables.md`, note of the 40 held-out scenes | |
| Figure 5b and 5c, flight paths | | both, they need the plan of the building |
| Second-site gain and mask crops | `results/second_site_11nov_window_differences.csv`, `..._mask_...` | |
| Differences between simulators | `results/second_site_11nov_window_simulators.csv` | |
| Second visit, 18 November | `results/second_site_18nov_window.csv`, `..._differences.csv` | |
| Poses without noise (Appendix) | `results/first_site_zero.csv` | |
| Errors on the mixed storey, 13 % to 88 % | `results/second_site_11nov_window_errors.csv`, storey S2 | |
| Flights with sampled actions | `results/flights_heldout40_sampled.csv`, `results/flights_random150_sampled.csv` | |

These numbers of the report are also not recomputed:

- first site: the robot tours with their lengths, viewing distances and the number of distinct views, the checks of the
  projected boxes, the left-out crops, the scores on twins, the masking of the surroundings, the comparison of further
  training data, and the agreement of the ten repeated labels (kappa 0.808);
- second site: the placement of the walks on the plan, the left-out crops, the interval with resampled seeds, the
  classifier that sees no pixel (0.817), and the effect of pose noise;
- flight: the share of a flight inside an area of 1 m x 1 m (85 % to 96 %), the coverage on the validation scenes (0.951
  and 0.986), and the single flight in the twin of the second site;
- all run times.

## Folders

| Path | Content |
|---|---|
| `data/first_site/` | scores of the nine first-site heads on held-out renders |
| `data/second_site/` | crops of two visits with element, storey, state, and answers of 78 readers (mask crops: 36) |
| `data/flights/` | one row for each flight: 40 held-out scenes and 150 random storeys, also with sampled actions |
| `expected/` | stored values with the name of their source, and the recorded flights of the demo |
| `results/` | output of the command in the archive, with the first-site tables |
| `code/scripts/` | cleaned copies of the project code, see below |
| `configs/` | seeds, prompts, and settings of the heads, the LoRA runs and the flight policy |
| `checkpoints/` | nine first-site heads, 60 second-site heads, the flight policy and the hybrid selector |
| `env/` | pinned packages of both Python environments, and the machine |
| `LICENSES/` | licences of models, programs, assets and ported code, and a list of asset files with their source |

Elements have ordinal names (S2-07) in the sort order of the original identifiers, so the resampling draws the
same elements. A person who has the element list of the building can therefore map the names back. The second-site
tables name the storeys S1 to S3 and the crops by number.

The first-site test has 50 elements of the lower storey (A) and 48 of the upper storey (B). The author had labelled 46
upper-storey elements before, on 26 October 2026, for a test of the doctoral work.

The code has these parts:

| Folder in `code/scripts/` | Content |
|---|---|
| `cmp728` | first site: 2.5-D renderer, robot, crop rule, heads, zero-shot model, scorer, twins, browser simulator |
| `samedata` | second site: three simulators with equal views, heads, LoRA runs, scoring, first drone code |
| `samedata_next3` | drone environment, training and flight code of the selected policy |
| `isaac` | scene building, rendering, sensors and checks in Isaac Sim |
| `p2_common.py`, `p2_head.py`, `p2_lora.py`, `syn_render.py`, `p0_common.py` | helpers from the doctoral work |

## Names in the code

| Name | Meaning |
|---|---|
| `Kat_1`, `1d` | lower storey of the first site (Kat is Turkish for storey) |
| `Kat_2`, `2d` | upper storey of the first site |
| `saha2`, `S2K1w`, `S2K2w`, `S2K3w` | second site, and its three storeys on 11 November |
| `S2K2v18a`, `S2K2v18b`, `S2K3v18` | walks at the second site on 18 November |
| `dokulmus`, `kalipta`, `filiz` | concrete, formwork, starter bars |
| `aksam1212`, `pool1213` | list of 101 frames for the check of the simulators, and the training pool |
| `gercekci-v2` | first data set of the browser simulator |
| `sim25d`, `browser`, `isaac_varied` | 2.5-D renderer, browser simulator, Isaac Sim with varied light |
| `isaac_single`, `isaac_even` | Isaac Sim with one clear sky, and with even light |
| `_nosite` | the same training set without site clutter |
| `bal3`, `f1003` | balanced crop list of 4,809 crops, and an earlier list |
| `lockin`, `realtest` | scripts of the second-site test |
| `m0` to `m5`, `M1` to `M5` | building steps of the Isaac Sim tool |
| `e5127354c1703815`, `cNNN_dNN` | id of the base scene, and one random draw of its look and clutter |
| `proto1213`, `carryover` | frame plan of a prototype render, and the scene variant with the look of the browser simulator |
| `e2e_isaac_ft`, `a5_nr`, `e2e_mask_mem_nr` | the learned flight policy, its last training stage, its observation |
| `e2e_mask_long`, `learned_before_isaac` | the policy before training in Isaac Sim scenes |
| `learned_rules_off` | the learned policy flown without the no-return and fallback rules of the mask |
| `learned_before_rules` | the policy before its last training stage, also flown without these two rules |
| "the user" | the author of the project, who labelled the images and took the decisions |
| "development agent labels" | labels that a language model made for the doctoral work, used only during development |
| `D11`, `Section 24`, `R5`, `Task 22` | decisions, protocol sections, rulings and work steps of internal documents |
| "sealed" | test data of the doctoral work that the code must not touch |
| `docs/superpowers`, `.superpowers` | folders with internal design documents and logs, not included |
| `K2LAB` | the earlier labelling of 46 upper-storey elements for a test of the doctoral work |
| `P0`, `P1`, `P2`, `W6` | steps of the doctoral work |
| `q7`, `sfm`, `p2_student`, `w6_columns`, `visit2`, `main_finding` | folders of the doctoral work |
| `acc3`, `k2acc`, `demo_vlm`, `p1_teacher` | scripts and folders of the doctoral work |
| `site_final` | the detector that was used to place the second-site walks on the plan |
| `K13_1` | an artefact of the drawing, which the code leaves out |
| `replay`, `kontrol`, `ros2`, `real`, `labels` | folders of the first-site study that some scripts refuse to open |

Comments and pages of the project are partly in Turkish. The short Turkish quotes are decisions of the author. Results
that are marked as held back belong to the doctoral work. They were kept from the author so that a blind check stayed
blind, and no table here uses them.

Comments and messages describe the project at the time of writing. Some first-site files say that the upper storey
still waits for its labels, for example `cmp728/remedies.py` and `cmp728/study_figures.py`. Both storeys were labelled
and scored later, and the report has both.

## What is not here, and why

- The labels of the first-site elements and the answers of the readers for them, see the top of this page. The lower
  storey shows only concrete. For the upper storey only counts and scores are given.
- Site images, crops and label pages. They show private construction sites. Only the inspection tour in `videos/` and
  its preview `docs/media/tour_real.webp` show some of the views.
- The building model, the drawings, and the scene and plan files made from them. They are not the author's to share.
  Videos 2 to 6 and some pictures in `docs/media/` show renders of the model. Video 6 has no view from above, because
  the layout of the storey could be rebuilt from it.
- Structure-from-motion models, camera poses and Gaussian-splatting twins. They are made from the site images.
- `register_sfm.py`, `run_sfm.py`, `eval_real_plan.py`, `saha2_cut.py` and the package `siteloc`. This is unpublished
  doctoral code. Scripts that import them can be read but not run.
- Nine scripts of `samedata` that mapped the second-site walks and placed them on the plan: `realtest_sfm.py`,
  `realtest_sfm_k2a.py`, `realtest_colreg.py`, `realtest_cloudreg.py`, `realtest_slabreg.py`, `realtest_barreg.py`,
  `realtest_barfeet.py`, `realtest_bars.py` and `realtest_xvisit.py`. The method is not published yet. Two checks of
  its results are still in the code, `check` in `realtest_loc.py` and `tears` in `lockin_mapseeds.py`.
- The 28 LoRA adapters of the second site, with 120 to 132 MB each. GitHub allows 100 MB for one file.
- The base models. The model pages offer them.
- NVIDIA character files, three.js and Poly Haven files. `LICENSES/assets.csv` gives source and SHA-256 of the assets.
- Internal logs, plans and design documents, an old README of the first-site code, and `make_report.py`, which built an
  internal web page.

## Changes to the code

`code/ORIGINAL_SHA256.csv` lists every code file with the hash of the copy, and with the hash of the original where the
text did not change. 125 of the files here were cleaned, 11 changed only in line endings, and the others are
unchanged. The cleaning replaced:

- personal paths and one private host name;
- the folder of the Isaac Sim environment, now `D:/isaac` (constant `ISX` in `isaac/paths.py`);
- one element identifier of the building model in a test;
- names of folders and pages with labels, keys or scores of other studies, which the code refuses to open. Their
  new names hold the word `closed`. The id of one scene that is never opened is now `c105edc105edc105`. The other
  folder names of the doctoral work are unchanged, see "Names in the code";
- element numbers, frame names and most column sections of the sites in comments, tests and one output text. The new
  ones do not exist on the sites. Level heights, element counts, model offsets and a few single sizes of the buildings
  are still in the code;
- quoted messages of the author in comments, a wrong date in two files, and some notes about the state of the project.

It also removed the section "Forbidden" of `cmp728/CONTRACTS.md`, a list of folders that must not be opened, and a list
of doctoral scripts in `p0_common.py`.

No scoring rule, threshold or formula was changed. One text check changed. `cmp728/failure_taxonomy.py` stops if an
element number reaches an output page, and it searched for the number range of the site. The copy searches for the
letter S with any four digits, which includes that range.

Some scripts and two tests compare the hash of another file with its original value, and they report a difference for
the cleaned files. The scripts expect the folder layout of the project (`work/out/...`), so most of them do not run
here.

## Tests

`env/unit_tests.csv` lists every test file with its result. For this run the archive was unpacked into a new folder
outside the project. No test needs the three data files or the nine scripts that only the archive holds.

- 111 of the 161 Python test files pass, with 2,426 tests. `test_vlm_baseline.py` is a script and runs without pytest.
- All 17 JavaScript test files pass, with 418 tests (`node --test`, Node.js 24).
- 50 Python test files do not pass here. 37 need project data, site images or a model file that is not here.
  10 need three.js, and one of these also needs a project record. One checks the hashes of files that the cleaning
  changed. The other two, `cmp728/test_twin_clean.py` and `cmp728/test_twin_ablation.py`, need only an empty temporary
  folder and pass when they are run as scripts.

The results are from Windows 11, and the tests were not run on Linux. There, `isaac/tests/test_paths.py` and
`isaac/tests/test_m5_paths.py` should fail, because they expect Windows paths. The file `cmp728/test_model.py` passes
only if the code and the ViT-S/14 weights of DINOv2 are in the `torch.hub` cache.

On Windows, use a folder with a short path, because long paths stop some tests.

This runs one file in Git Bash:

```bash
cd code && KMP_DUPLICATE_LIB_OK=TRUE python -m pytest scripts/samedata_next3/tests/test_dr_env.py
```

The Python of Anaconda needs this variable. Without it, the two files `test_dr_policies.py` stop without a message and
never end.

## Model files are pickles

The `.joblib` files and the `.zip` files of the flight policy hold Python pickles, and loading a pickle can run code.
Load them only if you trust this repository. The second-site heads need scikit-learn 1.7.2, and the policy needs
Stable-Baselines3 2.9.2 and numpy 2. The first-site heads (`.pt`) need PyTorch and can be loaded with
`weights_only=True`.

## Licence

The author has not chosen a licence for the code of this project.
