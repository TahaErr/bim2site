"""The browser's vehicle steps for driving by keys: ports of vehicles.js GroundVehicle and Drone (M4 Task 4).

They serve M7's driving by keys and the browser profile's carry-over check, and they make no tours (Tasks 5 and 6
plan and drive the tours). Each step equals vehicles.js's in node bit for bit (node/vehicles_ref.mjs, fn 'drive';
tests/test_vehicles.py): Math.sin and Math.cos are jsnum.js_sin and js_cos, Math.hypot jsnum.js_hypot, JavaScript's %
math.fmod, and a key is read by JavaScript's truthiness.

Interface:
    GROUND, DRONE: read-only mappings of vehicles.js's limits (radians and their degree twins); DT_MAX = 0.1.
    unicycle_step(x, y, psi, v, w, dt) -> list: the exact unicycle pose after dt at constant (v, w) (robot.py
        step_unicycle), straight when |w| < 1e-9.
    wrap_angle(a) -> float: the angle in [-pi, pi) (NaN for a value that is not finite, as JavaScript's % gives).
    GroundVehicle(x, y, psi, storey, floor_top=0.0)
        fields x, y, psi, v, w, pitch, storey (0 unless a whole number), floor_top; step(keys: dict, dt, world=None)
        -> {'bumped': bool, 'stuck': bool} with keys fwd, back, left, right, up and down; camera(world=None) -> dict
        {x, y, z, yaw, pitch, pitchDeg}.
    Drone(x, y, z, yaw)
        fields x, y, z, yaw, vx, vy, vz (world frame), wz, gimbal; step(keys, dt, world=None) with keys fwd, back,
        left, right, up, down, yawLeft, yawRight, gimbalUp and gimbalDown; camera() -> dict.
A world is a collision.CollisionWorld (any object with its methods); without one the vehicles move freely. The module
reads and writes no file and imports only the standard library and jsnum.
"""
from __future__ import annotations

import math
import types

import jsnum

DEG = math.pi / 180
DT_MAX = 0.1
GROUND = types.MappingProxyType({
    "radius": 0.30, "cameraHeight": 1.43,
    "vMax": 0.5, "wMax": 1.0, "aMax": 0.5, "alphaMax": 2.0,
    "pitchMin": -40 * DEG, "pitchMax": 40 * DEG, "pitchRate": 45 * DEG,
    "pitchMinDeg": -40, "pitchMaxDeg": 40, "pitchRateDeg": 45,
    "bandLow": 0.05, "bandHigh": 1.6,
    "floorTol": 0.03, "floorLevelTol": 0.30,
})
DRONE = types.MappingProxyType({
    "radius": 0.35,
    "vHorizontal": 2.0, "vVertical": 1.0, "aHorizontal": 2.0, "aVertical": 1.5,
    "yawRate": 90 * DEG, "yawRateDeg": 90,
    "gimbalMin": -90 * DEG, "gimbalMax": 30 * DEG, "gimbalRate": 60 * DEG,
    "gimbalMinDeg": -90, "gimbalMaxDeg": 30, "gimbalRateDeg": 60,
    "groundClearance": 0.35, "boundsMargin": 20,
})


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _finite_or(x, d):
    v = jsnum.js_number(x)
    return v if math.isfinite(v) else d


def _clamp_dt(dt) -> float:
    d = jsnum.js_number(dt)
    if not math.isfinite(d):
        return 0
    return _clamp(d, 0, DT_MAX)


def _key(keys: dict, name: str) -> int:
    return 1 if jsnum.truthy(keys.get(name, jsnum.UNDEFINED)) else 0


def wrap_angle(a) -> float:
    """vehicles.js wrapAngle: (a + pi) % (2 pi), moved into [0, 2 pi), minus pi."""
    a = float(a)
    if not math.isfinite(a):
        return math.nan
    t = math.fmod(a + math.pi, 2 * math.pi)
    return (t + 2 * math.pi if t < 0 else t) - math.pi


def unicycle_step(x, y, psi, v, w, dt) -> list:
    """vehicles.js unicycleStep: [x, y, psi] after dt at constant (v, w), exact for the arc."""
    if abs(w) < 1e-9:
        return [x + v * jsnum.js_cos(psi) * dt, y + v * jsnum.js_sin(psi) * dt, psi + w * dt]
    p1 = psi + w * dt
    return [x + (v / w) * (jsnum.js_sin(p1) - jsnum.js_sin(psi)), y - (v / w) * (jsnum.js_cos(p1) - jsnum.js_cos(psi)),
            p1]


def _all_finite(*xs) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in xs)


class GroundVehicle:
    """vehicles.js GroundVehicle: a unicycle with robot.py's limits and exact arc integration."""

    def __init__(self, x, y, psi, storey=0, floor_top=0.0):
        self.x = _finite_or(x, 0)
        self.y = _finite_or(y, 0)
        self.psi = wrap_angle(_finite_or(psi, 0))
        self.v = 0
        self.w = 0
        self.pitch = 0
        whole = isinstance(storey, (int, float)) and not isinstance(storey, bool) and math.isfinite(storey) and float(
            storey).is_integer()
        self.storey = int(storey) if whole else 0
        self.floor_top = _finite_or(floor_top, 0)

    @property
    def pitch_deg(self) -> float:
        return self.pitch / DEG

    def step(self, keys, dt, world=None) -> dict:
        """One step of dt (clamped to [0, 0.1] s, 0 when not finite) under the held keys; {'bumped', 'stuck'}."""
        h = _clamp_dt(dt)
        g = GROUND
        stuck = False
        if world is not None:
            self.floor_top = world.floor_top(self.storey)
            stuck = not world.ground_free(self.x, self.y, self.storey, g["radius"])
        if h == 0:
            return {"bumped": False, "stuck": stuck}
        k = keys if isinstance(keys, dict) else {}
        look = _key(k, "up") - _key(k, "down")
        self.pitch = _clamp(self.pitch + look * g["pitchRate"] * h, g["pitchMin"], g["pitchMax"])
        v_des = g["vMax"] if _key(k, "fwd") and not _key(k, "back") else 0
        w_des = (_key(k, "left") - _key(k, "right")) * g["wMax"]
        v = _clamp(v_des, self.v - g["aMax"] * h, self.v + g["aMax"] * h)
        v = _clamp(v, 0, g["vMax"])
        w = _clamp(w_des, self.w - g["alphaMax"] * h, self.w + g["alphaMax"] * h)
        w = _clamp(w, -g["wMax"], g["wMax"])
        x, y, psi = unicycle_step(self.x, self.y, self.psi, v, w, h)
        if not _all_finite(x, y, psi):
            return {"bumped": False, "stuck": stuck}
        bumped = False
        if world is not None and (x != self.x or y != self.y):
            if not world.ground_may_move(self.x, self.y, x, y, self.storey, g["radius"]):
                bumped = True
                x = self.x
                y = self.y
                v = 0
        self.x = x
        self.y = y
        self.psi = wrap_angle(psi)
        self.v = v
        self.w = w
        return {"bumped": bumped, "stuck": stuck}

    def camera(self, world=None) -> dict:
        """{x, y, z, yaw, pitch, pitchDeg}: the camera 1.43 m above the storey's floor_top, looking along psi."""
        ft = world.floor_top(self.storey) if world is not None else self.floor_top
        return {"x": self.x, "y": self.y, "z": ft + GROUND["cameraHeight"], "yaw": self.psi, "pitch": self.pitch,
                "pitchDeg": self.pitch / DEG}


class Drone:
    """vehicles.js Drone: body-frame velocity commands, a world-frame velocity state, and sliding collisions."""

    def __init__(self, x, y, z, yaw):
        self.x = _finite_or(x, 0)
        self.y = _finite_or(y, 0)
        self.z = _finite_or(z, 0)
        self.yaw = wrap_angle(_finite_or(yaw, 0))
        self.vx = 0
        self.vy = 0
        self.vz = 0
        self.wz = 0
        self.gimbal = 0

    @property
    def gimbal_deg(self) -> float:
        return self.gimbal / DEG

    def step(self, keys, dt, world=None) -> dict:
        """One step of dt under the held keys; {'bumped', 'stuck'} (vehicles.js Drone.step)."""
        h = _clamp_dt(dt)
        d = DRONE
        r = d["radius"]
        split = world is not None
        env = True
        clr = True
        if split:
            env = world.sphere_in_envelope(self.x, self.y, self.z, r)
            clr = world.sphere_clear(self.x, self.y, self.z, r)
        stuck = not (env and clr)
        if h == 0:
            return {"bumped": False, "stuck": stuck}
        k = keys if isinstance(keys, dict) else {}
        gim = _key(k, "gimbalUp") - _key(k, "gimbalDown")
        self.gimbal = _clamp(self.gimbal + gim * d["gimbalRate"] * h, d["gimbalMin"], d["gimbalMax"])
        self.wz = (_key(k, "yawLeft") - _key(k, "yawRight")) * d["yawRate"]
        f = _key(k, "fwd") - _key(k, "back")
        s = _key(k, "left") - _key(k, "right")
        m = jsnum.js_hypot(f, s)
        if m > 0:
            f = (f / m) * d["vHorizontal"]
            s = (s / m) * d["vHorizontal"]
        c = jsnum.js_cos(self.yaw)
        sn = jsnum.js_sin(self.yaw)
        tx = c * f - sn * s
        ty = sn * f + c * s
        tz = (_key(k, "up") - _key(k, "down")) * d["vVertical"]
        dvx = tx - self.vx
        dvy = ty - self.vy
        dm = jsnum.js_hypot(dvx, dvy)
        lim = d["aHorizontal"] * h
        if dm > lim:
            dvx *= lim / dm
            dvy *= lim / dm
        nvx = self.vx + dvx
        nvy = self.vy + dvy
        sp = jsnum.js_hypot(nvx, nvy)
        if sp > d["vHorizontal"]:
            nvx *= d["vHorizontal"] / sp
            nvy *= d["vHorizontal"] / sp
        nvz = _clamp(self.vz + _clamp(tz - self.vz, -d["aVertical"] * h, d["aVertical"] * h), -d["vVertical"],
                     d["vVertical"])
        dx = 0.5 * (self.vx + nvx) * h
        dy = 0.5 * (self.vy + nvy) * h
        dz = 0.5 * (self.vz + nvz) * h
        if not _all_finite(dx, dy, dz, nvx, nvy, nvz):
            return {"bumped": False, "stuck": stuck}
        self.vx = nvx
        self.vy = nvy
        self.vz = nvz
        self.yaw = wrap_angle(self.yaw + self.wz * h)
        if world is None:
            self.x += dx
            self.y += dy
            self.z += dz
            return {"bumped": False, "stuck": False}
        if stuck and split:
            def try_move(x0, y0, z0, x1, y1, z1):
                p = world.clamp_to_envelope(x1, y1, z1, r)
                along = world.sphere_in_envelope(x0, y0, z0, r)
                return p if world.sphere_may_move(x0, y0, z0, p[0], p[1], p[2], r, along) else None

            full = try_move(self.x, self.y, self.z, self.x + dx, self.y + dy, self.z + dz)
            if full is not None:
                self.x, self.y, self.z = full
                return {"bumped": False, "stuck": stuck}
            p = [self.x, self.y, self.z]
            if dx != 0:
                q = try_move(p[0], p[1], p[2], p[0] + dx, p[1], p[2])
                if q is not None:
                    p = q
                else:
                    self.vx = 0
            if dy != 0:
                q = try_move(p[0], p[1], p[2], p[0], p[1] + dy, p[2])
                if q is not None:
                    p = q
                else:
                    self.vy = 0
            if dz != 0:
                q = try_move(p[0], p[1], p[2], p[0], p[1], p[2] + dz)
                if q is not None:
                    p = q
                else:
                    self.vz = 0
            self.x, self.y, self.z = p
            return {"bumped": True, "stuck": stuck}
        if world.sphere_free(self.x + dx, self.y + dy, self.z + dz, r):
            self.x += dx
            self.y += dy
            self.z += dz
            return {"bumped": False, "stuck": stuck}
        x, y, z = self.x, self.y, self.z
        if dx != 0:
            if world.sphere_free(x + dx, y, z, r):
                x += dx
            else:
                self.vx = 0
        if dy != 0:
            if world.sphere_free(x, y + dy, z, r):
                y += dy
            else:
                self.vy = 0
        if dz != 0:
            if world.sphere_free(x, y, z + dz, r):
                z += dz
            else:
                self.vz = 0
        self.x = x
        self.y = y
        self.z = z
        return {"bumped": True, "stuck": stuck}

    def camera(self, world=None) -> dict:
        """{x, y, z, yaw, pitch, pitchDeg}: pitch is the gimbal angle (-pi/2 straight down)."""
        return {"x": self.x, "y": self.y, "z": self.z, "yaw": self.yaw, "pitch": self.gimbal,
                "pitchDeg": self.gimbal / DEG}
