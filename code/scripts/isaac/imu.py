"""The IMU of M4 (M4 Task 8): the browser's imuFrom ported bit for bit, and the device IMU of a data sheet.

The browser IMU (lidar.js imuFrom, gaussian and rotationMatrix) compares two poses dt apart: the body rates are the
logarithm of R_prev^T R_cur divided by dt, the world acceleration a finite difference of the poses' velocities, and the
reading R_mid^T (a + 9.81 e_z), R_mid half-way along the rotation; then Gaussian noise of 0.02 m/s^2 and 0.002 rad/s per
axis, six draws in the order ax, ay, az, gx, gy, gz. The port uses V8's Math.log, Math.sin, Math.cos, Math.atan2 and the
n-argument Math.hypot (jsmath, jsnum), so that node gives the same doubles.

The device IMU reads the exact specific force R^T (a_mount + g e_z) and body rates of the trajectory at its mount, at
the data sheet's rate, and adds Kalibr's noise model: white noise of density N (per-sample sigma N sqrt(rate)) and a
bias random walk of density K = sqrt(3) B^2 / (2 N), B the bias instability, starting at zero (per-sample step
K sqrt(dt)); the Allan deviation sqrt(N^2 / tau + K^2 tau / 3) then has its floor B at tau = 2 N^2 / B^2.

Interface:
    GRAVITY = 9.81; IMU_NOISE = {'accelSigma': 0.02, 'gyroSigma': 0.002}
    Gaussian(rng); Gaussian.of(rng) -> the generator's own Gaussian (its spare kept per generator, as lidar.js's
        WeakMap); calling it gives one standard normal draw.
    rotation_matrix(yaw, pitch, roll) -> list[float]: Rz(yaw) Ry(-pitch) Rx(roll), row-major 9.
    imu_from(prev, cur, dt, rng, noise=None) -> {accel, gyro}: lidar.js imuFrom; noise None the default sigmas, False
        none, or a dict with accelSigma and gyroSigma.
    browser_record(content, seed, noise=None) -> record {arrays t, accel, gyro; meta seed_root 'imu_browser', seed}
        readings every 0.1 s from t = 0.1 s, each from the poses 0.1 s apart (positions and attitude from
        trajectory.evaluate, velocities as the page builds them: the robot's speed at t = i 0.05 is the command of step
        i - 1, 0 at t = 0), on one mulberry32(seed).
    device_exact(content, prof, times) -> (accel (n, 3), gyro (n, 3)) without noise.
    device_noise(n, rate_hz, nd, bi, rng) -> (noise (n, 3) with the bias, bias (n, 3)).
    device_record(content, prof, seed) -> record {arrays t, accel, gyro, bias_accel, bias_gyro; meta seed_root
        'imu_device', seed [seed_for(seed, 'imu_device')]} at the profile's IMU rate, the draws from
        numpy.random.default_rng of that seed list: the accelerometer's white noise and bias steps, then the gyro's.
    allan_deviation(x, dt, taus) -> (len(taus),) or (len(taus), k): the overlapping Allan deviation per column.
It reads and writes no file; it imports jsmath, jsnum and trajectory.
"""
from __future__ import annotations

import math
import weakref

import numpy as np

import jsmath
import jsnum
import trajectory

GRAVITY = 9.81
IMU_NOISE = {"accelSigma": 0.02, "gyroSigma": 0.002}
BROWSER_DT = 0.1


# ------------------------------------------------------------------------------------------------- JS semantics

def _number(x) -> float:
    """JavaScript's Number(x) for the values a pose or dt can hold."""
    if x is None:
        return 0.0
    if x is jsnum.UNDEFINED:
        return math.nan
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s == "":
            return 0.0
        if s in ("Infinity", "+Infinity"):
            return math.inf
        if s == "-Infinity":
            return -math.inf
        try:
            return float(s) if s.lower() not in ("inf", "+inf", "-inf", "infinity", "nan") or s == "NaN" else math.nan
        except ValueError:
            return math.nan
    return math.nan


def _num(x, d: float) -> float:
    """lidar.js num: d for undefined, null and '', else Number(x) when finite, else d."""
    if x is None or x is jsnum.UNDEFINED or (isinstance(x, str) and x == ""):
        return d
    v = _number(x)
    return v if math.isfinite(v) else d


def _jmax(a: float, b: float) -> float:
    """Math.max of two numbers (NaN wins)."""
    if a != a or b != b:
        return math.nan
    return float(a if a > b or (a == b and not (a == 0.0 and math.copysign(1.0, a) < 0)) else b)


def _div(a: float, b: float) -> float:
    """a / b with JavaScript's results for a zero divisor."""
    if b != 0.0:
        return a / b
    if a != a or a == 0.0:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


# ---------------------------------------------------------------------------------------------------- the browser

class Gaussian:
    """lidar.js gaussian for one generator: u = 1 - f(), v = f(), the pair's second value kept as the spare."""

    _OF: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

    def __init__(self, rng):
        self.rng = rng
        self.spare = None

    @classmethod
    def of(cls, rng) -> "Gaussian":
        g = cls._OF.get(rng)
        if g is None:
            g = cls(rng)
            cls._OF[rng] = g
        return g

    def __call__(self) -> float:
        if self.spare is not None:
            s, self.spare = self.spare, None
            return s
        u = 1 - self.rng()
        v = self.rng()
        r = math.sqrt(-2 * jsmath.js_log(u if u > 0 else 1e-300))
        a = 2 * math.pi * v
        self.spare = r * jsnum.js_sin(a)
        return r * jsnum.js_cos(a)


def rotation_matrix(yaw, pitch, roll) -> list[float]:
    """lidar.js rotationMatrix: Rz(yaw) Ry(-pitch) Rx(roll), row-major."""
    cy, sy = jsnum.js_cos(yaw), jsnum.js_sin(yaw)
    cp, sp = jsnum.js_cos(pitch), jsnum.js_sin(pitch)
    cr, sr = jsnum.js_cos(roll), jsnum.js_sin(roll)
    return [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr,
            sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr,
            sp, cp * sr, cp * cr]


def _mul3(a, b) -> list[float]:
    return [a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j] for i in range(3) for j in range(3)]


def _mul_t3(a, b) -> list[float]:
    return [a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j] for i in range(3) for j in range(3)]


def _log_rotation(r) -> list[float]:
    rx, ry, rz = r[7] - r[5], r[2] - r[6], r[3] - r[1]
    s = 0.5 * jsmath.js_hypot_n(rx, ry, rz)
    c = 0.5 * (r[0] + r[4] + r[8] - 1)
    angle = jsnum.js_atan2(s, c)
    if s > 1e-9:
        k = angle / (2 * s)
        return [rx * k, ry * k, rz * k]
    if c > 0:
        return [0.5 * rx, 0.5 * ry, 0.5 * rz]
    d = [r[0], r[4], r[8]]
    i = 0 if d[0] >= d[1] and d[0] >= d[2] else (1 if d[1] >= d[2] else 2)
    a = [0.0, 0.0, 0.0]
    a[i] = math.sqrt(_jmax(0.0, 0.5 * (d[i] + 1)))
    j, k = (i + 1) % 3, (i + 2) % 3
    a[j] = _div(r[3 * i + j] + r[3 * j + i], 4 * a[i])
    a[k] = _div(r[3 * i + k] + r[3 * k + i], 4 * a[i])
    sg = -1 if a[0] * rx + a[1] * ry + a[2] * rz < 0 else 1
    return [sg * a[0] * angle, sg * a[1] * angle, sg * a[2] * angle]


def _exp_rotation(wx, wy, wz) -> list[float]:
    th = jsmath.js_hypot_n(wx, wy, wz)
    if th < 1e-12:
        return [1.0, -wz, wy, wz, 1.0, -wx, -wy, wx, 1.0]
    kx, ky, kz = wx / th, wy / th, wz / th
    s, c = jsnum.js_sin(th), jsnum.js_cos(th)
    v = 1 - c
    return [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
            ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
            kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v]


def _pose_values(p) -> dict:
    o = p if isinstance(p, dict) else {}
    vx, vy = _num(o.get("vx"), math.nan), _num(o.get("vy"), math.nan)
    return {"x": _num(o.get("x"), 0.0), "y": _num(o.get("y"), 0.0), "z": _num(o.get("z"), 0.0),
            "yaw": _num(o.get("yaw"), _num(o.get("psi"), 0.0)), "pitch": _num(o.get("pitch"), 0.0),
            "roll": _num(o.get("roll"), 0.0), "hasV": math.isfinite(vx) and math.isfinite(vy), "vx": vx, "vy": vy,
            "vz": _num(o.get("vz"), 0.0)}


def imu_from(prev, cur, dt, rng, noise=None) -> dict:
    """lidar.js imuFrom (module docstring)."""
    a = _pose_values(prev)
    b = _pose_values(cur)
    rb = rotation_matrix(b["yaw"], b["pitch"], b["roll"])
    rm = rb
    gx = gy = gz = ax = ay = az = 0.0
    h = _number(dt)
    if h > 0 and math.isfinite(h):
        ra = rotation_matrix(a["yaw"], a["pitch"], a["roll"])
        w = _log_rotation(_mul_t3(ra, rb))
        gx, gy, gz = w[0] / h, w[1] / h, w[2] / h
        rm = _mul3(ra, _exp_rotation(0.5 * w[0], 0.5 * w[1], 0.5 * w[2]))
        mx, my, mz = (b["x"] - a["x"]) / h, (b["y"] - a["y"]) / h, (b["z"] - a["z"]) / h
        if a["hasV"] and b["hasV"]:
            ax, ay, az = (b["vx"] - a["vx"]) / h, (b["vy"] - a["vy"]) / h, (b["vz"] - a["vz"]) / h
        elif b["hasV"]:
            ax, ay, az = (2 * (b["vx"] - mx)) / h, (2 * (b["vy"] - my)) / h, (2 * (b["vz"] - mz)) / h
        elif a["hasV"]:
            ax, ay, az = (2 * (mx - a["vx"])) / h, (2 * (my - a["vy"])) / h, (2 * (mz - a["vz"])) / h
    fz = az + GRAVITY
    accel = [rm[0] * ax + rm[3] * ay + rm[6] * fz, rm[1] * ax + rm[4] * ay + rm[7] * fz,
             rm[2] * ax + rm[5] * ay + rm[8] * fz]
    gyro = [gx, gy, gz]
    if noise is not False:
        nz = noise if isinstance(noise, dict) else IMU_NOISE
        sa = _jmax(0.0, _num(nz.get("accelSigma"), IMU_NOISE["accelSigma"]))
        sg = _jmax(0.0, _num(nz.get("gyroSigma"), IMU_NOISE["gyroSigma"]))
        if sa > 0 or sg > 0:
            if not callable(rng):
                raise ValueError("imu_from needs a generator for its noise (the page's Math.random has no port)")
            gauss = Gaussian.of(rng)
            for i in range(3):
                accel[i] += sa * gauss()
            for i in range(3):
                gyro[i] += sg * gauss()
    return {"accel": accel, "gyro": gyro}


def _browser_pose(content, t: float) -> dict:
    row = trajectory.evaluate(content, t)
    p = row["p"]
    if content["meta"]["vehicle"] == "robot":
        psi = row["psi"]
        cmd = content["arrays"]["cmd"]
        i = int(round(t / float(content["meta"]["profile"]["dt"])))
        v = float(cmd[i - 1, 0]) if i >= 1 else 0.0
        return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": psi, "pitch": 0.0, "roll": 0.0,
                "vx": v * jsnum.js_cos(psi), "vy": v * jsnum.js_sin(psi), "vz": 0.0}
    v = row["v"]
    return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": float(row["yaw"]), "pitch": 0.0,
            "roll": 0.0, "vx": float(v[0]), "vy": float(v[1]), "vz": float(v[2])}


def browser_record(content, seed: int, noise=None) -> dict:
    """The page's IMU readings along the tour (module docstring)."""
    rng = jsnum.mulberry32(seed)
    end = float(content["meta"]["duration_s"])
    n = int(math.floor(end * 10 + 1e-9))
    prev = _browser_pose(content, 0.0)
    ts, acc, gyr = [], [], []
    for k in range(1, n + 1):
        t = k / 10
        cur = _browser_pose(content, t)
        r = imu_from(prev, cur, BROWSER_DT, rng, noise)
        ts.append(t)
        acc.append(r["accel"])
        gyr.append(r["gyro"])
        prev = cur
    return {"arrays": {"t": np.array(ts, np.float64), "accel": np.array(acc, np.float64).reshape(-1, 3),
                       "gyro": np.array(gyr, np.float64).reshape(-1, 3)},
            "meta": {"seed_root": "imu_browser", "seed": int(seed)}}


# ----------------------------------------------------------------------------------------------------- the device

def device_exact(content, prof, times) -> tuple[np.ndarray, np.ndarray]:
    """The exact specific force and body rates at the profile's IMU mount at the times (module docstring)."""
    mount = np.asarray(prof["mounts"]["imu"], float)
    g = np.array([0.0, 0.0, float(prof["gravity"])])
    robot = content["meta"]["vehicle"] == "robot"
    if not robot and np.any(mount != 0.0):
        raise ValueError("the drone's IMU must sit at the body's centre (no angular acceleration is stored)")
    acc, gyr = [], []
    for t in times:
        row = trajectory.evaluate(content, float(t))
        r = trajectory._matrix(row["q"])
        a = np.asarray(row["a"], float)
        w_b = np.asarray(row["omega_b"], float)
        if robot:
            arm = r @ mount
            w_w = np.array([0.0, 0.0, w_b[2]])
            al_w = np.array([0.0, 0.0, float(row["alpha"])])
            a = a + np.cross(al_w, arm) + np.cross(w_w, np.cross(w_w, arm))
        acc.append(r.T @ (a + g))
        gyr.append(w_b)
    return np.array(acc, np.float64).reshape(-1, 3), np.array(gyr, np.float64).reshape(-1, 3)


def device_noise(n: int, rate_hz: float, nd: float, bi: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """White noise of density nd plus a bias walk from zero whose Allan floor is bi, on three axes."""
    dt = 1.0 / float(rate_hz)
    k = math.sqrt(3.0) * bi * bi / (2.0 * nd)
    white = rng.standard_normal((n, 3)) * (nd * math.sqrt(rate_hz))
    steps = rng.standard_normal((max(n - 1, 0), 3)) * (k * math.sqrt(dt))
    bias = np.zeros((n, 3))
    if n > 1:
        bias[1:] = np.cumsum(steps, axis=0)
    return white + bias, bias


def device_record(content, prof, seed: int) -> dict:
    """The device IMU's readings along the tour (module docstring)."""
    imu = prof["imu"]
    rate = float(imu["rate_hz"])
    end = float(content["meta"]["duration_s"])
    n = int(math.floor(end * rate + 1e-9)) + 1
    t = np.arange(n) / rate
    exact_a, exact_g = device_exact(content, prof, t)
    s = jsnum.seed_for(seed, "imu_device")
    rng = np.random.default_rng([s])
    noise_a, bias_a = device_noise(n, rate, float(imu["accel_nd"]), float(imu["accel_bi"]), rng)
    noise_g, bias_g = device_noise(n, rate, float(imu["gyro_nd"]), float(imu["gyro_bi"]), rng)
    return {"arrays": {"t": t, "accel": exact_a + noise_a, "gyro": exact_g + noise_g, "bias_accel": bias_a,
                       "bias_gyro": bias_g},
            "meta": {"seed_root": "imu_device", "seed": [s]}}


def allan_deviation(x, dt: float, taus) -> np.ndarray:
    """The overlapping Allan deviation of each column of x at the taus (rounded to whole samples)."""
    x = np.asarray(x, float)
    flat = x.ndim == 1
    x2 = x.reshape(len(x), -1)
    theta = np.vstack([np.zeros((1, x2.shape[1])), np.cumsum(x2, axis=0) * dt])
    n = len(x2)
    out = []
    for tau in taus:
        m = max(1, int(round(float(tau) / dt)))
        if 2 * m > n:
            raise ValueError(f"tau {tau} needs at least {2 * m} samples, the record has {n}")
        d = theta[2 * m:] - 2.0 * theta[m:n + 1 - m] + theta[:n + 1 - 2 * m]
        tau_m = m * dt
        out.append(np.sqrt(np.sum(d * d, axis=0) / (2.0 * tau_m * tau_m * (n + 1 - 2 * m))))
    res = np.array(out)
    return res[:, 0] if flat else res
