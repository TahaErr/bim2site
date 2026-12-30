<p align="center">
  <img src="docs/media/hero.webp" width="100%" alt="A drive through a storey with formwork. The picture is split into the 2.5-D renderer, the browser simulator and Isaac Sim, all seen from the same camera.">
</p>

<h1 align="center">Train in the BIM, Inspect the Site</h1>

<p align="center">
  Sim-trained perception for a construction-inspection robot<br>
  <sub>Taha Yasin Er, CMP 728 Robot Learning, Hacettepe University, December 2026</sub>
</p>

<p align="center">
  <a href="#videos">Videos</a> &nbsp;|&nbsp;
  <a href="#results">Results</a> &nbsp;|&nbsp;
  <a href="#reproduce-the-tables">Reproduce</a> &nbsp;|&nbsp;
  <a href="#repository">Repository</a> &nbsp;|&nbsp;
  <a href="docs/GUIDE.md">Detailed guide</a>
</p>

An inspection robot on a construction site has to read whether each column shows starter bars, formwork or concrete.
Labelled site images are scarce, but the building information model (BIM) can be rendered in any state. In this project,
readers of the column state are trained only on such renders and tested on images of two real sites. A drone also learns
in simulation to view every column of a storey full of formwork props.

<p align="center">
  <img src="docs/media/overview.png" width="100%" alt="Overview. The BIM is rendered with known states at three levels of randomization, and a reader learns to tell starter bars, formwork and concrete apart. A robot follows an A* tour, and a drone flies a learned policy.">
</p>

## Videos

The pictures are previews, and each one opens its full video in the browser. All eight videos are on
[one page](https://tahaerr.github.io/bim2site/videos/).

<table>
<tr>
<td width="50%" valign="top">
<a href="https://tahaerr.github.io/bim2site/videos/1_inspection_tour_real_images.mp4"><img src="docs/media/tour_real.webp" width="100%" alt="The path of the inspection tour and the camera view of the robot"></a>
<b>Inspection tour on real images</b><br>
A simulated robot follows an A* tour past 39 columns and walls of the second site. Its camera views are phone frames
taken near the same place. Qwen2.5-VL-3B, fine-tuned on Isaac Sim renders, reads each element and asks for another view
when it is unsure. All 39 are cast concrete, and it read 38 of them correctly.
</td>
<td width="50%" valign="top">
<a href="https://tahaerr.github.io/bim2site/videos/2_one_tour_three_simulators.mp4"><img src="docs/media/three_simulators.webp" width="100%" alt="The same view in three simulators and the class labels"></a>
<b>One tour in three simulators</b><br>
The 2.5-D renderer, the browser simulator and Isaac Sim show the same building model from the same camera poses. The
fourth picture gives the class labels that come with the renders.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://tahaerr.github.io/bim2site/videos/6_learned_flight_drone_camera.mp4"><img src="docs/media/learned_flight.webp" width="100%" alt="The learned flight seen from the camera of the drone, with a counter of the columns that have been viewed"></a>
<b>Learned drone flight in Isaac Sim</b><br>
A recorded flight, seen from the camera of the drone. The policy steers with range scans and uses no images. The
counter shows how many columns have been viewed. At the end these are all 54 columns that can be reached.
</td>
<td width="50%" valign="top">
<a href="https://tahaerr.github.io/bim2site/videos/8_failed_flight_random_storey.mp4"><img src="docs/media/flight_failure.webp" width="100%" alt="Maps of a failed flight of the learned policy and of the greedy planner on the same random storey"></a>
<b>A failed flight on a random storey</b><br>
On this storey with dense props the same policy stays in one place after 9 of 32 columns (left). The greedy planner
views all 32 (right). Each map is filled in by the scans of the flight.
</td>
</tr>
</table>

The folder [videos](videos) also holds the tour in each simulator alone and a random storey on which both planners view
every column.

## Results

<p align="center">
  <img src="docs/media/results.png" width="100%" alt="Scores of all readers at both sites with 95 % intervals. The values are in results/first_site_noise.csv and results/second_site_11nov_window.csv.">
</p>

At the first site, renders with randomized appearance raised the macro-F1 from 0.503 (plain renders) to 0.818. Adding
site clutter to the renders lowered it to 0.686. A zero-shot vision-language model, Qwen2.5-VL-7B, reached 0.634 on the
same crops.

At the second site the state of an element almost follows its storey, so naming the most frequent state of each storey
already gives a balanced accuracy of 0.931. Zero-shot Qwen3-VL-4B reached 0.942 and fine-tuning on Isaac Sim renders
gave 0.968. This gain was not robust. It was absent for one of three seeds, with masked surroundings and on a second
visit a week later. Qwen3-VL-4B and its training set were also chosen after other models had been scored on the same
images.

The flights were scored on 40 held-out scenes. Coverage is the share of the reachable columns that a flight views. The
greedy planner flies to the nearest column that still needs a view. The hybrid planner has learned which viewpoint to
visit next. Both take the shortest path on the map that is built during the flight.

| Planner | Coverage | 95 % interval | Complete flights | Path |
|---|---|---|---|---|
| Learned policy (PPO with an action mask) | 0.955 | 0.898 to 0.995 | 36 of 40 | 625 m |
| Greedy | 0.971 | 0.920 to 0.998 | 32 of 40 | 274 m |
| Hybrid | 0.998 | 0.996 to 1.000 | 35 of 40 | 337 m |
| Oracle, which knows the true map | 1.000 | 1.000 to 1.000 | 40 of 40 | 267 m |

The learned policy passed the required coverage of 0.90, but it did not outperform the greedy planner. The 40 scenes
share the floor plan and the props of the training scenes and differ mainly in their workers. On 150 random storeys with
new floor plans the policy covered 0.899 of the columns, which is below the 0.90 required there, and the greedy planner
covered all of them. An earlier rule that allowed no step to be refused at an obstacle was not met.

## Reproduce the tables

```bash
git clone https://github.com/TahaErr/bim2site.git
cd bim2site
bash reproduce.sh
```

The command needs Python 3 with numpy and takes about 2 seconds on a CPU. It recomputes the scores, intervals and
differences from the stored answers and flight logs, compares 1,017 values with the stored ones and writes the tables to
`results/tables.md`. On Windows use Git Bash, or run `python reproduce_tables.py`.

The labels of the first-site elements are not in this repository, because some of them also belong to a test of the
author's doctoral work. The answers of the readers for these elements are left out too, because the labels can be worked
out from the answers and the scores. The first-site tables are therefore stored in `results/` but not recomputed here.

The learned policy can also be flown on random storeys that are made from a seed. This takes one to two minutes on a CPU
and needs the packages that `env/requirements.txt` names for it. The second command draws the flights as a video and
also needs ffmpeg.

```bash
python fly_demo.py
python draw_flights.py --out flight.mp4
```

## Repository

| Path | Content |
|---|---|
| `code/` | simulators, training, scoring and flight code |
| `configs/` | seeds, prompts and settings of the models |
| `data/` | the answers of the second-site readers and one row for each flight |
| `checkpoints/` | 69 heads (small classifiers on the features of frozen vision models), the flight policy, the hybrid planner |
| `expected/`, `results/` | stored values, and the tables made from the data |
| `env/` | package versions, the machine and the results of the unit tests |
| `videos/`, `docs/` | videos, figures and the [detailed guide](docs/GUIDE.md) |
| `LICENSES/` | licences of the models, programs and assets of others |

The guide lists every table and figure of the course report with its file, if there is one. It also explains the names
in the code and lists what is missing.

## What is not here

The files of the building model and the drawings are not the author's to share, and the site images show private
construction sites. Videos 2 to 6 and some pictures show renders of the model, and only the first video and its preview
show views of a site. Without the model and the images, rendering, training and feature extraction cannot be repeated,
so the code of these steps is here for reading. The camera poses come from an unpublished localization method of the
author's doctoral work. This method and the scripts that placed the second-site walks on the plan are not included
either. The LoRA adapters are too large for GitHub.

## Limits

The main test rests on one building with 13 elements in formwork, and the author made all labels. The robot and the
drone move only in simulation, and the drone knows its exact position.

## Acknowledgements

The author thanks the construction company for access to both sites and for the permission to use the site data. Claude
(Anthropic), used through Claude Code, wrote most of the code and ran the experiments under the author's direction. No
licence has been chosen for the code of this project.
