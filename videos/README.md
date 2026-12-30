# Videos

The page https://tahaerr.github.io/bim2site/videos/ plays all eight videos in the browser. GitHub itself offers
the files as downloads. In a copy of the repository, `videos/index.html` is the same page.

| File | Length | Content |
|---|---|---|
| [1_inspection_tour_real_images.mp4](1_inspection_tour_real_images.mp4) | 42 s | an A* tour at the second site, with the answers of the fine-tuned Qwen2.5-VL-3B on real phone frames |
| [2_one_tour_three_simulators.mp4](2_one_tour_three_simulators.mp4) | 19 s | one tour in the 2.5-D renderer, the browser simulator and Isaac Sim, and the class labels |
| [3_tour_2p5d_renderer.mp4](3_tour_2p5d_renderer.mp4) | 19 s | the same tour in the 2.5-D renderer |
| [4_tour_browser_simulator.mp4](4_tour_browser_simulator.mp4) | 19 s | the same tour in the browser simulator |
| [5_tour_isaac_sim.mp4](5_tour_isaac_sim.mp4) | 19 s | the same tour in Isaac Sim |
| [6_learned_flight_drone_camera.mp4](6_learned_flight_drone_camera.mp4) | 31 s | a recorded flight of the learned policy, seen from the camera of the drone in Isaac Sim |
| [7_random_storey_beside_greedy.mp4](7_random_storey_beside_greedy.mp4) | 27 s | the learned policy and the greedy planner on a random storey, where both view all 18 columns |
| [8_failed_flight_random_storey.mp4](8_failed_flight_random_storey.mp4) | 30 s | another random storey, where the learned policy stays in one place after 9 of 32 columns |

In video 1 the robot is simulated, and each camera view is a phone frame recorded within 0.3 m of its pose. The model
asks for another view when its confidence is below 0.9989, a threshold set on renders. The tour has 52 views, 13 of them
second or third views. Views 9 to 24 are cut from the clip. All 39 elements are cast concrete, and 38 were read
correctly. People and most of the surroundings of the site were blurred for the video. The model read the original
frames.

Videos 2 to 5 show 95 of 103 camera poses at five times the speed of the drive. Eight poses are left out, and small
areas are blurred in some frames. The two workers near the camera appear only in Isaac Sim, while the small
figures in the background stand in all three simulators.

Video 6 replays a flight on a validation scene, with one picture for every six steps of 0.25 m. The 40 held-out scenes
of the test are not shown. The drone flies 1.5 m above the floor. The policy uses range scans and no images, so the
camera picture is only for illustration. All 54 reachable columns have been viewed after 1,702 steps. There is no view
from above, because the layout of the building could be rebuilt from it.

Videos 7 and 8 show two validation storeys that are made from a seed. The 150 random storeys of the test are not shown.
The maps start with the outline and the columns only, and the scans of the range sensor fill in the rest. A column
turns green with its first valid view. Two commands draw these videos:

```bash
python draw_flights.py --seed 2001 --level high --out 7.mp4
python draw_flights.py --seed 2000 --level high --speed 4 --out 8.mp4
```
