# Trajectory files of M4 (format m4-trajectory-1)

A tour of the ground robot or the drone is stored as two files in `work/out/isaac/m4/trajectories/` (the folder that
`m4_paths.m4_folder('trajectories')` names): `<stem>.npz` with the arrays and `<stem>.json` with the meta data. The
json file is written last and holds the sha256 of the npz file under `npz_sha256`. tour_build.py writes three
records beside each tour in the same pair of files, `<stem>_imu`, `<stem>_odometry` and `<stem>_readouts` (see The
records). `traj_read.read(stem)` reads both
through the project's guards and refuses a file whose format or checksum differs. traj_read needs only Python's
standard library, numpy and the project's `paths` and `m4_paths`, so another simulation's converter can use it.

## Frames and units

- The scene frame is the scene package's local frame: x and y in the plan in metres, z the height in metres. All
  positions, velocities and accelerations of the tour files are given in it; the IMU records hold readings in the
  IMU's own axes (see The records).
- Times are in seconds from the start of the tour. Angles are in radians except where a name ends in `_deg` and in
  the drone's `gimbal` array, which holds degrees.
- Quaternions are unit quaternions in the order w, x, y, z, with w >= 0, and turn a vector from the body or sensor
  frame into the scene frame.
- `base_link` is the body frame, x forward, y left and z up. For the robot it lies on the floor under the turning
  axis (z equals the storey's floor top), for the drone at the centre of the cage.
- `camera_link` is the camera frame with x forward, y left and z up. `camera_optical` is the same camera with z
  forward, x right and y down, as ROS 2 optical frames are. The robot's camera sits on the mast 1.43 m above the
  floor and stays level. The drone's camera sits at the centre of the cage on an ideal gimbal: its yaw follows the
  body, its pitch follows the gimbal command and its roll is 0 whatever the body's tilt.
- A sensor's mount is its position in `base_link`. The IMU, the LiDARs and the depth camera keep the axes of
  `base_link`; the drone's gimbal camera does not (above).

## The json file

| Key | Content |
|---|---|
| format | `m4-trajectory-1` |
| vehicle, kind | `robot` or `drone`; `browser` or `device` (the profile) |
| tour, seed, dataset, draw, inputs | the tour's name and seed, the dataset and draw it came from, and its input files with their sha256 |
| profile | the whole vehicle profile (limits, sizes, sensors) as `profiles.profile` gives it |
| sampling | `camera_hz` and `lidar_window_s` (None stores every LiDAR sweep) |
| sample_hz, duration_s | 200 and the tour's length in seconds |
| frames, mounts | the frame names above, and the mounts of the profile's sensors: the camera in every profile, the IMU in the device profiles and the depth camera in the robot's device profile |
| lidars | per LiDAR its rate in Hz, its mount and the number of stored sweeps |
| floor_tops | the floor top of every storey in metres |
| floor_slabs | the drone only: per storey its floor slabs as an outer ring and holes of (x, y) points |
| start, storey | the robot only: the exact start (x, y, heading) and the storey of the tour |
| goals | robot: `id`, `status`, `goal_pose`, `reached_pose`, `arrival_t` (None if unreached); drone: `pose`, `arrival_t` |
| flights | the drone's groups of consecutive legs, each within the drone's flight time; null for the robot |
| scene_draw | the draw's seeds, sun elevation and azimuth, clutter density and requested and mixed storey states, which the sensor outputs and the checks read |
| code, versions, tour_script_sha256 | the code hashes of trajectory.py and the modules it imports (the records hold those of every module that tour_build.py imports), Python's and numpy's versions, and for the robot the sha256 of robot.py |

The file holds no clock time, so one tour built twice gives the same bytes.

## The arrays

The samples are taken at t = k / 200 s for k = 0, 1, 2 and so on up to the tour's length. Every sample comes from the
exact form below and is given back bit for bit by `trajectory.evaluate(content, t)`.

| Array | Shape | Content |
|---|---|---|
| t | (N,) | sample times |
| p, q | (N, 3), (N, 4) | position and quaternion of `base_link` |
| v, a | (N, 3) | linear velocity and acceleration in the scene frame (for the browser robot see below) |
| omega_b | (N, 3) | body rates in `base_link` |
| cam_p, cam_q | (N, 3), (N, 4) | position and quaternion of `camera_link` |
| cam_pitch_up_deg | (N,) | the camera's pitch in degrees, positive up |
| storey | (N,) | the robot's storey; for the drone the highest storey whose floor top lies below the body and whose floor slabs cover its plan position, or -1 |
| crop_pose | (N, 6) | x, y, z, h, yaw_deg, pitch_deg of the camera in the crop rule's convention: h the height above the storey's floor (NaN for the drone), pitch positive nose down |
| wheel | (N, 2) | the robot's device profile only: left and right wheel speeds in rad/s for Clearpath's effective track |
| cam_sample_t, cam_sample_pose | (n,), (n, 7) | the camera samples: times and poses x, y, z, h, yaw_deg, pitch_deg, roll_deg (h NaN where the pose has none; pitch positive nose down, the crop rule's sign, as in crop_pose) |
| d455_t, d455_pose | (n,), (n, 7) | the robot's device profile only: the depth camera's samples in the same form, level from its mount |
| lidar_NAME_span | (W, 2) | per stored sweep of the LiDAR NAME its start and end time, i / rate and (i + 1) / rate |
| lidar_NAME_offsets | (W + 1,) | the rows of each sweep in lidar_NAME_poses |
| lidar_NAME_poses | (K, 8) | time, x, y, z and quaternion w, x, y, z of the sensor: a sweep's first row at its start, its last at its end and the rows between on the 200 Hz grid |

The camera samples lie at k / camera_hz for k = 0, 1, 2 and so on and at every goal's arrival time; a regular time
within 1e-9 s of an arrival time gives way to it. A camera sample at a stored drone pose copies that pose unchanged.
The stored sweeps are those that end by lidar_window_s or by the tour's end, whichever comes first.

## The exact form

- Robot: `cmd` (S, 2) holds the commanded speed v in m/s and turn rate omega in rad/s of every step of 0.05 s, and
  the json's `start` the exact start. In the browser profile each step holds its command and integrates the unicycle
  exactly, as robot.py does. In the device profile each step ramps v and omega at constant rates from the previous
  command (from rest before the first step), with the heading exact and the position by Simpson's rule over 32
  parts. `ground_tour.pose_at` evaluates both. A time within 1e-9 s of a step boundary belongs to the step that starts
  there. In the browser profile `a` is the step's change of speed over its 0.05 s, (v_i - v_(i-1)) / 0.05, along the
  heading, plus v omega across it; it is not the derivative of the stored v, which stays constant within a step.
- Drone: `coeffs` (M, 8, 3), `seg_times` (M,) and `leg_index` (M,) hold the septic polynomials of every leg's segments
  in normalised time s = (t - t_i) / T_i, where t is the time since the leg's start, t_i the segment's start within
  the leg and T_i its duration: the position is the sum over k = 0 to 7 of `coeffs[i, k]` s^k (ascending powers, so
  numpy.polyval would read them reversed), and leg l starts at the sum of the earlier legs' durations;
  `yaw_knots` (L, 2, 2) holds each leg's [[0, yaw0], [duration, yaw1]] with yaw1 unwrapped, and the yaw is
  yaw0 + (yaw1 - yaw0)(3 tau^2 - 2 tau^3) with tau = t / duration (zero rate at both ends); `gimbal` (L, 2) each
  leg's camera pitch at its start and end in degrees, positive up, reached at a constant rate; `points` and
  `points_leg` the waypoints. Each leg starts and ends at rest, and the legs follow one another. Attitude, body
  rates and specific force follow by differential flatness in the device profile; in the browser profile the body
  stays level. `drone_tour.flat_state` evaluates them.

## Reading a file

```python
import traj_read
content = traj_read.read(stem)                       # {'meta': ..., 'arrays': ...}
for sample in traj_read.camera_samples(content):      # [{'t': ..., 'pose': {...}}]
    ...
for sample in traj_read.d455_samples(content):        # the robot's device profile: the D455's samples
    ...
for sweep in traj_read.sweep_poses(content, "vlp16"): # [{'t0': ..., 't1': ..., 'poses': (K, 8)}]
    ...
```

## The records

Each record is a pair `<stem>_<record>.npz` and `<stem>_<record>.json`, the json written last with the npz's sha256 and
the code hashes of every module that tour_build.py imports; `traj_read.read` reads tours only, so a record is read
with numpy and the json module (or `paths.load_npz` and `paths.decode_json`). All arrays are float64.

| Record | Profile | Arrays | Meta |
|---|---|---|---|
| imu | device | t, accel (n, 3), gyro (n, 3), bias_accel (n, 3), bias_gyro (n, 3), at 200 Hz: accel the specific force R^T (a + g e_z) at the mount in the IMU's axes (the body's x forward, y left and z up) in m/s^2 with g = 9.80665, gyro the body rates in rad/s in the same axes, both with their white noise and bias inside, and the bias walks alone beside them | seed_root `imu_device` and its seed |
| imu | browser | t, accel (n, 3), gyro (n, 3), at 10 Hz from 0.1 s: lidar.js imuFrom's readings in the same axes and units, with g = 9.81 and its noise inside | seed_root `imu_browser` and its seed |
| odometry | robot, device | t, x, y, yaw, dist, pos_err at 200 Hz | the stream's and the platform's seeds, the drawn scale, diameter_diff, robot_track_factor, track_factor, kappa_m and track_m, and diameter_diff_sign, the sign convention in words |
| odometry | robot, browser | t, x, y, yaw, dist, pos_err at each step of 0.05 s | seed_root `odometry_browser`, its seed, the drawn scale and bias |
| odometry | drone | t, dist (the path length) | none beyond the checksum and the code |
| readouts | both | t, speed, height, gimbal_deg, path_len, and pos_err for the robot | none beyond the checksum and the code |
