/**
 * vehicles.js -- CMP 728 3D simulator: ground vehicle and drone kinematics, and their collisions.
 *
 * Plain ES module (imports only ./stages.js); data contract: scripts/cmp728/sim3d/CONTRACT.md (version 1).
 * Scene local frame: z up, metres. All angles are radians (yaw counter-clockwise from +x; pitch and gimbal positive
 * up, negative down); the limit objects also carry the degree values (*Deg). camera() also returns pitchDeg.
 *
 * Exports
 * - GROUND, DRONE: the limits (contract; robot.py for the ground vehicle). DT_MAX = 0.1 s.
 * - CollisionWorld(scene, effective, sceneSeed): obstacle prisms in a uniform spatial hash (2 m cells).
 *   effective: resolveStates() output, or a model-2 effective object (resolveStoreys() output with its element Map
 *   and sceneSeed; stages.js, "Element states"); without one, every storey is concrete with its slab above (the
 *   legacy object). Either may carry `exists` (an array indexed by element id, an object keyed by id, a Set of ids, or
 *   a function (element, index) -> bool) and `sceneSeed`. Elements without an entry follow stages.elementExists. A
 *   column or wall collides by its own state (stages.stateOfElement: on a mixed storey its own, else its storey's).
 *   The scene seed (third argument, effective.sceneSeed, effective.seed or scene.seed) gives the formwork tops exactly
 *   as stages.verticalParts draws them with that seed; a missing seed counts as 0 in both.
 *   - groundFree(x, y, storeyIndex, radius = 0.30): the point is on the floor of that storey, and the disc keeps clear
 *     of every obstacle overlapping the band 0.05-1.6 m above the storey's floor_top. groundStatus(...) ->
 *     {onFloor, clear} gives the two parts. On the floor: inside an existing floor slab of the storey and not in one
 *     of its holes, or within GROUND.floorTol = 0.03 m of one. A floor slab of storey k is an existing slab with
 *     storey k whose top lies within GROUND.floorLevelTol = 0.30 m of that storey's floor_top.
 *   - sphereFree(x, y, z, r = 0.35): sphereClear (no obstacle intersected) and sphereInEnvelope (z >= groundZ + r,
 *     and the sphere inside scene.bounds grown by 20 m). groundZ = min(floor_top of the lowest selected storey, 0):
 *     the IFC 0 level, where the page draws the ground around the building, or the lowest floor when that lies below
 *     it (a basement). Over the lowest floor slab the slab's own collision keeps the sphere r above its top.
 *   - groundMayMove(x0, y0, x1, y1, storeyIndex, radius = 0.30), sphereMayMove(x0, y0, z0, x1, y1, z1, r = 0.35,
 *     path = true): the move rules of the vehicles (below).
 *   - floorTop(storeyIndex), floorExists(storeyIndex), clampToEnvelope(x, y, z, r).
 * - GroundVehicle({x, y, psi}, storeyIndex): unicycle with robot.py's limits and exact arc integration.
 * - Drone({x, y, z, yaw}): body-frame velocity commands, world-frame velocity state.
 * - unicycleStep, wrapAngle (helpers).
 *
 * Geometry (exact): a box obstacle is an oriented plan rectangle times [z0, z1]; circle and sphere tests use the
 * closest point of the box. A slab is its footprint polygon minus its holes (even-odd per ring, y-binned edges) over
 * [z0, z1]. A sphere meets a slab when its centre's z distance dz to [z0, z1] is < r and the plan distance from the
 * centre to the slab area (0 inside it, else the nearest edge of any ring) is < sqrt(r^2 - dz^2). Touching (distance
 * exactly r) is free. The move rule of a pose that is not free uses the exact signed distances (negative inside) of
 * the same prisms, in plan for the ground disc and in 3D for the sphere.
 *
 * Kinematics and decisions where the contract is silent (each with its reason)
 * - dt is clamped to [0, 0.1] s per call; a non-finite dt is a step of 0 (nothing changes).
 * - Ground vehicle: v_des = 0.5 m/s while 'fwd' is held without 'back', else 0, so 'back' (or releasing 'fwd')
 *   brakes at 0.5 m/s^2 and v never goes below 0 (robot.py never reverses); w_des = 1.0 rad/s * (left - right).
 *   Commands are rate limited, then clipped (robot.py limit_commands), held over the step and integrated exactly
 *   (robot.py step_unicycle). A blocked move keeps x and y, sets v = 0 and keeps the new heading (turning goes on),
 *   as sim_walk.py does. From a free pose only the end pose of a step is tested: at most 5 cm of travel per step,
 *   far below any obstacle's size plus the 0.6 m disc. pitch: 'up' raises the view at 45 deg/s, 'down' lowers it,
 *   within [-40, 40] deg. camera().z = floor_top + 1.43 (from the world given to step or camera, else the pose's
 *   floorTop).
 * - Drone: commands forward (fwd - back), left (left - right), up (up - down) in the body frame; the horizontal
 *   command has magnitude 2.0 m/s in any direction (diagonals are not faster), vertical 1.0 m/s. The velocity
 *   (vx, vy, vz) is kept in the WORLD frame, so turning while flying does not swing the velocity round instantly:
 *   the horizontal velocity moves towards the command by at most 2.0 m/s^2 * dt (vector magnitude), the vertical by
 *   1.5 m/s^2 * dt; the displacement is the exact one of that constant acceleration ((v0 + v1) / 2 * dt). The yaw
 *   rate is the command (+-90 deg/s, no acceleration limit is given); the gimbal moves at 60 deg/s within
 *   [-90, 30] deg. Collision: the full move is tried, then x, y and z alone in turn from the position reached so far
 *   (sliding along surfaces); a blocked axis keeps its coordinate and its world velocity is set to 0. At most
 *   0.2 m of travel per step, well under the 0.7 m sphere, so nothing can be tunnelled through.
 * - A vehicle that is not free where it stands (placed inside something, or the states changed around it) is not
 *   frozen, and it cannot go deeper either. A move may break only the conditions that already fail, never one that
 *   holds: the ground vehicle keeps the floor if it is on one, and the drone is held in the envelope (its target is
 *   clamped into it). And no obstacle that the disc or the sphere overlaps may come nearer to its centre: the signed
 *   distance from the centre to that obstacle never decreases (sim_walk.py's rule for clutter). The rule is checked
 *   every 2 cm along the straight path of the step (the chord of the ground vehicle's arc, under 1 mm off it). So a
 *   vehicle backs out of an obstacle but never crosses its middle and comes out on the far side; a start within 1 cm
 *   of the middle may leave by either side. A drone outside the envelope (below the ground, say) is clamped back in,
 *   and only the end of that move is checked, so that it is not held under the lowest slab. The drone slides here
 *   too: the full move, then x, y and z alone. Once free, the normal rules apply again.
 * - step() returns {bumped, stuck}: bumped = the move was refused (in part, for the drone); stuck = not free where it
 *   stood before the step, computed whenever a world is given, whether or not the vehicle moves.
 * - The floor tolerance, GROUND.floorTol = 0.03 m: abutting floor slabs leave seams of a few millimetres (modelling
 *   tolerances; bim_scene.py also simplifies each footprint by 5 mm and rounds it to 0.1 mm). A seam that counted
 *   as no floor would stop the vehicle for good, because every refused step sets v to 0 and it creeps up to the seam
 *   again. With the tolerance, seams up to 6 cm wide are floor, and the centre may come 3 cm past a slab edge or into
 *   a hole. That shows nothing new: the disc already hangs 0.30 m over the edges.
 * - The floor level, GROUND.floorLevelTol = 0.30 m: bim_scene.py gives every slab its IFC storey, so a canopy, a
 *   sunshade or a roof contained in a storey shares its index. Only the slabs whose top lies within 0.30 m of the
 *   storey's floor_top are its floor (bim_scene.py's own floor_top takes the slabs within 1.0 m of the elevation);
 *   the others are obstacles only.
 */
import { ceilingAbove, elementExists, obstacleOf, resolveStates, stateOfElement } from './stages.js';

const DEG = Math.PI / 180;
const CELL = 2.0;
const PATH_STEP = 0.02;          // m: the rule of a pose that is not free is checked this often along a move
const PATH_SAMPLES_MAX = 4096;   // guards against absurd move lengths
const SD_TOL = 1e-9;             // m: a signed distance "decreases" only by more than this (rounding)

export const DT_MAX = 0.1;

export const GROUND = Object.freeze({
  radius: 0.30, cameraHeight: 1.43,
  vMax: 0.5, wMax: 1.0, aMax: 0.5, alphaMax: 2.0,                 // m/s, rad/s, m/s^2, rad/s^2 (robot.py)
  pitchMin: -40 * DEG, pitchMax: 40 * DEG, pitchRate: 45 * DEG,  // rad, rad/s
  pitchMinDeg: -40, pitchMaxDeg: 40, pitchRateDeg: 45,
  bandLow: 0.05, bandHigh: 1.6,                                    // m above floor_top
  floorTol: 0.03, floorLevelTol: 0.30,                             // m (see the header)
});

export const DRONE = Object.freeze({
  radius: 0.35,
  vHorizontal: 2.0, vVertical: 1.0, aHorizontal: 2.0, aVertical: 1.5,   // m/s, m/s^2
  yawRate: 90 * DEG, yawRateDeg: 90,                                      // rad/s, deg/s
  gimbalMin: -90 * DEG, gimbalMax: 30 * DEG, gimbalRate: 60 * DEG,       // rad, rad/s
  gimbalMinDeg: -90, gimbalMaxDeg: 30, gimbalRateDeg: 60,
  groundClearance: 0.35, boundsMargin: 20,                                // m
});

// ------------------------------------------------------------------------------------------------ helpers

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function finiteOr(x, d) {
  const v = Number(x);
  return Number.isFinite(v) ? v : d;
}

function clampDt(dt) {
  const d = Number(dt);
  if (!Number.isFinite(d)) return 0;
  return clamp(d, 0, DT_MAX);
}

function pick(...xs) {
  for (const x of xs) if (x !== undefined && x !== null) return x;
  return undefined;
}

/** An angle in [-pi, pi). */
export function wrapAngle(a) {
  const t = (a + Math.PI) % (2 * Math.PI);
  return (t < 0 ? t + 2 * Math.PI : t) - Math.PI;
}

/** The exact unicycle pose after dt at constant (v, w) (robot.py step_unicycle). Returns [x, y, psi]. */
export function unicycleStep(x, y, psi, v, w, dt) {
  if (Math.abs(w) < 1e-9) return [x + v * Math.cos(psi) * dt, y + v * Math.sin(psi) * dt, psi + w * dt];
  const p1 = psi + w * dt;
  return [x + (v / w) * (Math.sin(p1) - Math.sin(psi)), y - (v / w) * (Math.cos(p1) - Math.cos(psi)), p1];
}

function zGap(z, z0, z1) {
  return z < z0 ? z0 - z : z > z1 ? z - z1 : 0;
}

/** Squared plan distance from (x, y) to an oriented rectangle (0 inside). */
function boxDist2(b, x, y) {
  const dx = x - b.cx;
  const dy = y - b.cy;
  const lu = dx * b.ux + dy * b.uy;
  const lv = -dx * b.uy + dy * b.ux;
  const qu = lu > b.a ? lu - b.a : lu < -b.a ? lu + b.a : 0;
  const qv = lv > b.b ? lv - b.b : lv < -b.b ? lv + b.b : 0;
  return qu * qu + qv * qv;
}

function segDist2(x0, y0, x1, y1, px, py) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const L2 = dx * dx + dy * dy;
  let t = L2 > 0 ? ((px - x0) * dx + (py - y0) * dy) / L2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const qx = x0 + t * dx - px;
  const qy = y0 + t * dy - py;
  return qx * qx + qy * qy;
}

/** Signed plan distance from (x, y) to an oriented rectangle: the distance outside, minus the depth inside. */
function boxSigned(b, x, y) {
  const dx = x - b.cx;
  const dy = y - b.cy;
  const qu = Math.abs(dx * b.ux + dy * b.uy) - b.a;
  const qv = Math.abs(-dx * b.uy + dy * b.ux) - b.b;
  return qu > 0 || qv > 0 ? Math.hypot(Math.max(qu, 0), Math.max(qv, 0)) : Math.max(qu, qv);
}

/** The exact signed distance to the right prism (plan signed distance p) x [z0, z1] at height z. */
function prismSigned(p, z, z0, z1) {
  const qz = Math.abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0);
  return p > 0 || qz > 0 ? Math.hypot(Math.max(p, 0), Math.max(qz, 0)) : Math.max(p, qz);
}

/**
 * ok(a, b) for consecutive points a -> b of the straight path p0 -> p1, PATH_STEP or less apart (at most
 * PATH_SAMPLES_MAX steps); true if every step passes.
 */
function alongPath(x0, y0, z0, x1, y1, z1, ok) {
  const n = Math.min(PATH_SAMPLES_MAX, Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0, z1 - z0) / PATH_STEP)));
  let ax = x0, ay = y0, az = z0;
  for (let i = 1; i <= n; i++) {
    const t = i / n;
    const bx = i === n ? x1 : x0 + t * (x1 - x0);
    const by = i === n ? y1 : y0 + t * (y1 - y0);
    const bz = i === n ? z1 : z0 + t * (z1 - z0);
    if (!ok(ax, ay, az, bx, by, bz)) return false;
    ax = bx;
    ay = by;
    az = bz;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------ spatial hash

class SpatialHash {
  constructor(cell) {
    this.cell = cell;
    this.cells = new Map();
    this.big = [];                 // items whose box covers too many cells, tested on every query
    this.stamp = 0;
  }

  static key(ix, iy) {
    return (ix + 1048576) * 2097152 + (iy + 1048576);
  }

  insert(item, minx, miny, maxx, maxy) {
    const c = this.cell;
    const ix0 = Math.floor(minx / c), ix1 = Math.floor(maxx / c);
    const iy0 = Math.floor(miny / c), iy1 = Math.floor(maxy / c);
    if (![ix0, ix1, iy0, iy1].every(Number.isFinite)) return;
    const inRange = Math.max(Math.abs(ix0), Math.abs(ix1), Math.abs(iy0), Math.abs(iy1)) < 1048575;
    if (!inRange || (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 65536) {
      this.big.push(item);
      return;
    }
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        const k = SpatialHash.key(ix, iy);
        let arr = this.cells.get(k);
        if (!arr) {
          arr = [];
          this.cells.set(k, arr);
        }
        arr.push(item);
      }
    }
  }

  /** Calls fn(item) once per item whose cells meet the box; stops (and returns true) when fn returns true. */
  query(minx, miny, maxx, maxy, fn) {
    const s = ++this.stamp;
    for (const it of this.big) {
      if (it.stamp !== s) {
        it.stamp = s;
        if (fn(it)) return true;
      }
    }
    const c = this.cell;
    const ix0 = Math.floor(minx / c), ix1 = Math.floor(maxx / c);
    const iy0 = Math.floor(miny / c), iy1 = Math.floor(maxy / c);
    if (![ix0, ix1, iy0, iy1].every(Number.isFinite)) return false;
    if ((ix1 - ix0 + 1) * (iy1 - iy0 + 1) > this.cells.size) {   // a huge query: walk the filled cells instead
      for (const [k, arr] of this.cells) {
        const ix = Math.floor(k / 2097152) - 1048576;
        const iy = (k % 2097152) - 1048576;
        if (ix < ix0 || ix > ix1 || iy < iy0 || iy > iy1) continue;
        for (const it of arr) {
          if (it.stamp !== s) {
            it.stamp = s;
            if (fn(it)) return true;
          }
        }
      }
      return false;
    }
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        const arr = this.cells.get(SpatialHash.key(ix, iy));
        if (!arr) continue;
        for (const it of arr) {
          if (it.stamp !== s) {
            it.stamp = s;
            if (fn(it)) return true;
          }
        }
      }
    }
    return false;
  }
}

// ------------------------------------------------------------------------------------------------ slabs

function ringOf(raw) {
  if (!Array.isArray(raw)) return null;
  const pts = [];
  for (const p of raw) {
    if (!Array.isArray(p) || p.length < 2) return null;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const q = pts[pts.length - 1];
    if (q && q[0] === x && q[1] === y) continue;
    pts.push([x, y]);
  }
  if (pts.length > 1) {
    const f = pts[0];
    const l = pts[pts.length - 1];
    if (f[0] === l[0] && f[1] === l[1]) pts.pop();
  }
  return pts.length >= 3 ? pts : null;
}

function makeSlab(e, rings, z0, z1) {
  let ne = 0;
  for (const r of rings) ne += r.length;
  const ex0 = new Float64Array(ne), ey0 = new Float64Array(ne), ex1 = new Float64Array(ne), ey1 = new Float64Array(ne);
  const er = new Int32Array(ne);
  let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
  let k = 0;
  rings.forEach((r, ri) => {
    for (let i = 0; i < r.length; i++) {
      const p = r[i];
      const q = r[(i + 1) % r.length];
      ex0[k] = p[0]; ey0[k] = p[1]; ex1[k] = q[0]; ey1[k] = q[1]; er[k] = ri;
      k++;
      minx = Math.min(minx, p[0]); maxx = Math.max(maxx, p[0]);
      miny = Math.min(miny, p[1]); maxy = Math.max(maxy, p[1]);
    }
  });
  // edges binned by y for the even-odd test (an edge is listed in every bin its y range meets)
  const h = Math.max((maxy - miny) / 256, 0.25);
  const nb = Math.floor((maxy - miny) / h) + 1;
  const span = (i) => [clamp(Math.floor((Math.min(ey0[i], ey1[i]) - miny) / h), 0, nb - 1),
    clamp(Math.floor((Math.max(ey0[i], ey1[i]) - miny) / h), 0, nb - 1)];
  const bstart = new Int32Array(nb + 1);
  for (let i = 0; i < ne; i++) {
    const [b0, b1] = span(i);
    for (let b = b0; b <= b1; b++) bstart[b + 1]++;
  }
  for (let b = 0; b < nb; b++) bstart[b + 1] += bstart[b];
  const fill = bstart.slice(0, nb);
  const bidx = new Int32Array(bstart[nb]);
  for (let i = 0; i < ne; i++) {
    const [b0, b1] = span(i);
    for (let b = b0; b <= b1; b++) bidx[fill[b]++] = i;
  }
  return {
    kind: 'slab', id: e.id, storey: e.storey, z0, z1, minx, miny, maxx, maxy,
    ne, ex0, ey0, ex1, ey1, er, nRings: rings.length, y0: miny, h, nb, bstart, bidx,
    parity: new Uint8Array(rings.length), stamp: 0,
  };
}

/** True if (x, y) lies inside the slab's outer ring and in none of its holes. */
function insideArea(s, x, y) {
  if (!(x >= s.minx && x <= s.maxx && y >= s.miny && y <= s.maxy)) return false;
  const b = Math.floor((y - s.y0) / s.h);
  if (b < 0 || b >= s.nb) return false;
  const par = s.parity;
  par.fill(0);
  for (let j = s.bstart[b]; j < s.bstart[b + 1]; j++) {
    const i = s.bidx[j];
    const ya = s.ey0[i];
    const yb = s.ey1[i];
    if ((ya > y) !== (yb > y)) {
      const xi = s.ex0[i] + ((y - ya) * (s.ex1[i] - s.ex0[i])) / (yb - ya);
      if (x < xi) par[s.er[i]] ^= 1;
    }
  }
  if (!par[0]) return false;
  for (let r = 1; r < s.nRings; r++) if (par[r]) return false;
  return true;
}

/** Signed plan distance from (x, y) to the slab's area: the distance to its nearest edge, negative inside. */
function slabSigned(s, x, y) {
  let d2 = Infinity;
  for (let i = 0; i < s.ne; i++) {
    const q = segDist2(s.ex0[i], s.ey0[i], s.ex1[i], s.ey1[i], x, y);
    if (q < d2) d2 = q;
  }
  const d = Math.sqrt(d2);
  return insideArea(s, x, y) ? -d : d;
}

// ------------------------------------------------------------------------------------------------ the world

export class CollisionWorld {
  constructor(scene, effective, sceneSeed) {
    const sc = scene && typeof scene === 'object' ? scene : {};
    this.storeys = Array.isArray(sc.storeys) ? sc.storeys : [];
    const eff = effective && typeof effective === 'object'
      ? effective
      : resolveStates(this.storeys, this.storeys.map(() => 'concrete'), true);
    this.effective = eff;
    this.sceneSeed = pick(sceneSeed, eff.sceneSeed, eff.seed, sc.seed);
    this.hash = new SpatialHash(CELL);
    this.boxes = [];
    this.slabs = [];
    const elements = Array.isArray(sc.elements) ? sc.elements : [];
    elements.forEach((e, i) => {
      if (!e || typeof e !== 'object' || !this._exists(e, i, eff)) return;
      if (e.role === 'slab') {
        this._addSlab(e);
        return;
      }
      const s = e.storey;
      // a column or wall collides by its own state (stages.stateOfElement); obstacleOf ignores the state otherwise.
      // Its forms run to z1 under a ceiling, cast or slab formwork (stages.ceilingAbove), as the page draws them.
      const ob = obstacleOf(e, this.storeys[s], stateOfElement(e, eff) ?? 'none', ceilingAbove(eff, s),
        this.sceneSeed);
      if (ob) this._addBox(e, ob);
    });
    const M = DRONE.boundsMargin;
    const b = sc.bounds;
    const lo = b && Array.isArray(b.min) ? b.min.slice(0, 3).map(Number) : [];
    const hi = b && Array.isArray(b.max) ? b.max.slice(0, 3).map(Number) : [];
    this.bounds = lo.length === 3 && hi.length === 3 && [...lo, ...hi].every(Number.isFinite)
      ? { min: lo.map((v) => v - M), max: hi.map((v) => v + M) }
      : null;
    // the ground: the IFC 0 level, or the lowest floor when it lies below it (see the header)
    const ft0 = this.storeys.length ? Number(this.storeys[0].floor_top) : NaN;
    const low = Number.isFinite(ft0) ? ft0 : lo.length === 3 && Number.isFinite(lo[2]) ? lo[2] : 0;
    this.groundZ = Math.min(low, 0);
    // the 20 m margin of the bounds never ends above the ground: outside a scene of high storeys the drone may still
    // fly down to the ground drawn by the page
    if (this.bounds) this.bounds.min[2] = Math.min(this.bounds.min[2], this.groundZ);
  }

  _exists(e, i, eff) {
    const ex = eff.exists;
    const id = Number.isInteger(e.id) ? e.id : i;
    if (typeof ex === 'function') return Boolean(ex(e, i));
    if (ex instanceof Set) return ex.has(id);
    if (ex && typeof ex === 'object') {
      const v = ex[id];
      if (v !== undefined && v !== null) return Boolean(v);
    }
    return elementExists(e, eff);
  }

  _addBox(e, ob) {
    const o = ob.obb;
    const box = { kind: 'box', id: e.id, role: e.role, storey: e.storey, cx: o.cx, cy: o.cy, ux: o.ux, uy: o.uy,
      a: o.a, b: o.b, z0: ob.z0, z1: ob.z1, stamp: 0 };
    const hx = Math.abs(o.ux) * o.a + Math.abs(o.uy) * o.b;
    const hy = Math.abs(o.uy) * o.a + Math.abs(o.ux) * o.b;
    this.hash.insert(box, o.cx - hx, o.cy - hy, o.cx + hx, o.cy + hy);
    this.boxes.push(box);
  }

  _addSlab(e) {
    const outer = ringOf(e.footprint);
    let z0 = Number(e.z0);
    let z1 = Number(e.z1);
    if (!outer || !Number.isFinite(z0) || !Number.isFinite(z1)) return;
    if (z1 < z0) [z0, z1] = [z1, z0];
    const holes = (Array.isArray(e.holes) ? e.holes : []).map(ringOf).filter(Boolean);
    const s = makeSlab(e, [outer, ...holes], z0, z1);
    // the storey whose floor this slab is: its own, when its top lies at that storey's floor level; else none (-1)
    const k = e.storey;
    s.floorOf = Number.isInteger(k) && k >= 0 && k < this.storeys.length
      && Math.abs(z1 - this.floorTop(k)) <= GROUND.floorLevelTol ? k : -1;
    this.hash.insert(s, s.minx, s.miny, s.maxx, s.maxy);
    for (let i = 0; i < s.ne; i++) {
      const ed = { kind: 'edge', slab: s, x0: s.ex0[i], y0: s.ey0[i], x1: s.ex1[i], y1: s.ey1[i], stamp: 0 };
      this.hash.insert(ed, Math.min(ed.x0, ed.x1), Math.min(ed.y0, ed.y1), Math.max(ed.x0, ed.x1),
        Math.max(ed.y0, ed.y1));
    }
    this.slabs.push(s);
  }

  /** floor_top of a storey (the index is clamped to the selected storeys; 0 without storeys). */
  floorTop(storeyIndex) {
    const n = this.storeys.length;
    if (!n) return 0;
    const i = clamp(Math.round(finiteOr(storeyIndex, 0)), 0, n - 1);
    return finiteOr(this.storeys[i].floor_top, 0);
  }

  /** Whether the floor slab of a storey exists (rule 1 for the lowest, else the slab above the storey below). */
  floorExists(storeyIndex) {
    const k = Math.round(finiteOr(storeyIndex, -1));
    if (k < 0 || k >= this.storeys.length) return false;
    if (k === 0) return true;
    const sa = this.effective.slabAbove;
    return Array.isArray(sa) && Boolean(sa[k - 1]);
  }

  /** {onFloor, clear} of the ground vehicle's disc at (x, y) on a storey (see groundFree). */
  groundStatus(x, y, storeyIndex, radius = GROUND.radius) {
    const r = Math.max(0, finiteOr(radius, GROUND.radius));
    if (!Number.isFinite(x) || !Number.isFinite(y)) return { onFloor: false, clear: false };
    const k = Math.round(finiteOr(storeyIndex, 0));
    // on the floor: inside a floor slab of the storey, or within floorTol of one (an edge of any of its rings)
    const t = GROUND.floorTol;
    const onFloor = this.hash.query(x - t, y - t, x + t, y + t, (it) => {
      if (it.kind === 'slab') return it.floorOf === k && insideArea(it, x, y);
      if (it.kind === 'edge') return it.slab.floorOf === k && segDist2(it.x0, it.y0, it.x1, it.y1, x, y) <= t * t;
      return false;
    });
    const ft = this.floorTop(k);
    const lo = ft + GROUND.bandLow;
    const hi = ft + GROUND.bandHigh;
    const r2 = r * r;
    const blocked = this.hash.query(x - r, y - r, x + r, y + r, (it) => {
      if (it.kind === 'box') return it.z0 < hi && it.z1 > lo && boxDist2(it, x, y) < r2;
      const s = it.kind === 'slab' ? it : it.slab;
      if (!(s.z0 < hi && s.z1 > lo)) return false;
      return it.kind === 'slab' ? insideArea(s, x, y) : segDist2(it.x0, it.y0, it.x1, it.y1, x, y) < r2;
    });
    return { onFloor, clear: !blocked };
  }

  /** True if the ground vehicle's disc may stand at (x, y) on the storey (CONTRACT.md, ground vehicle). */
  groundFree(x, y, storeyIndex, radius = GROUND.radius) {
    const st = this.groundStatus(x, y, storeyIndex, radius);
    return st.onFloor && st.clear;
  }

  /**
   * True if the ground vehicle's disc may move from (x0, y0) to (x1, y1) on the storey. From a free pose: the end is
   * free. From a pose that is not free (see the header): it keeps the floor if it stands on it, and every 2 cm along
   * the straight path no obstacle of the band that the disc overlaps comes nearer to its centre.
   */
  groundMayMove(x0, y0, x1, y1, storeyIndex, radius = GROUND.radius) {
    if (![x0, y0, x1, y1].every(Number.isFinite)) return false;
    const r = Math.max(0, finiteOr(radius, GROUND.radius));
    const k = Math.round(finiteOr(storeyIndex, 0));
    const here = this.groundStatus(x0, y0, k, r);
    const there = this.groundStatus(x1, y1, k, r);
    if (here.onFloor && !there.onFloor) return false;
    if (here.clear) return there.clear;
    return alongPath(x0, y0, 0, x1, y1, 0, (ax, ay, az, bx, by) => this._discNoDeeper(ax, ay, bx, by, k, r));
  }

  /** False if a band obstacle that the disc overlaps at (x1, y1) is nearer its centre there than at (x0, y0). */
  _discNoDeeper(x0, y0, x1, y1, k, r) {
    const ft = this.floorTop(k);
    const lo = ft + GROUND.bandLow;
    const hi = ft + GROUND.bandHigh;
    // a slab that the disc meets has its own item in a cell of the query box, so its edge items are not needed
    const deeper = this.hash.query(x1 - r, y1 - r, x1 + r, y1 + r, (it) => {
      if (it.kind === 'edge' || !(it.z0 < hi && it.z1 > lo)) return false;
      const sd = it.kind === 'box' ? boxSigned : slabSigned;
      const d1 = sd(it, x1, y1);
      return d1 < r && d1 < sd(it, x0, y0) - SD_TOL;
    });
    return !deeper;
  }

  /** True if the sphere meets no obstacle prism and no existing slab. */
  sphereClear(x, y, z, r = DRONE.radius) {
    const rr = Math.max(0, finiteOr(r, DRONE.radius));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
    const r2 = rr * rr;
    const hit = this.hash.query(x - rr, y - rr, x + rr, y + rr, (it) => {
      if (it.kind === 'box') {
        const dz = zGap(z, it.z0, it.z1);
        return dz < rr && boxDist2(it, x, y) + dz * dz < r2;
      }
      const s = it.kind === 'slab' ? it : it.slab;
      const dz = zGap(z, s.z0, s.z1);
      if (!(dz < rr)) return false;
      if (it.kind === 'slab') return insideArea(s, x, y);
      return segDist2(it.x0, it.y0, it.x1, it.y1, x, y) < r2 - dz * dz;
    });
    return !hit;
  }

  /** True if the sphere is at or above groundZ + r and inside the scene bounds grown by 20 m. */
  sphereInEnvelope(x, y, z, r = DRONE.radius) {
    const rr = Math.max(0, finiteOr(r, DRONE.radius));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
    if (z - rr < this.groundZ) return false;
    const b = this.bounds;
    if (!b) return true;
    return x - rr >= b.min[0] && x + rr <= b.max[0] && y - rr >= b.min[1] && y + rr <= b.max[1]
      && z - rr >= b.min[2] && z + rr <= b.max[2];
  }

  /** True if the drone's sphere may be at (x, y, z) (CONTRACT.md, drone). */
  sphereFree(x, y, z, r = DRONE.radius) {
    return this.sphereInEnvelope(x, y, z, r) && this.sphereClear(x, y, z, r);
  }

  /**
   * The obstacle part of the drone's rule for a pose that is not free (see the header): true if no obstacle that the
   * sphere overlaps comes nearer to its centre, every 2 cm along the straight path p0 -> p1 (path true) or at p1 only
   * (path false). From a clear p0 this asks that the sphere stay clear. The envelope is not tested here.
   */
  sphereMayMove(x0, y0, z0, x1, y1, z1, r = DRONE.radius, path = true) {
    if (![x0, y0, z0, x1, y1, z1].every(Number.isFinite)) return false;
    const rr = Math.max(0, finiteOr(r, DRONE.radius));
    const ok = (ax, ay, az, bx, by, bz) => this._sphereNoDeeper(ax, ay, az, bx, by, bz, rr);
    return path ? alongPath(x0, y0, z0, x1, y1, z1, ok) : ok(x0, y0, z0, x1, y1, z1);
  }

  /** False if an obstacle that the sphere overlaps at p1 is nearer its centre there than at p0 (3D signed distance). */
  _sphereNoDeeper(x0, y0, z0, x1, y1, z1, r) {
    const deeper = this.hash.query(x1 - r, y1 - r, x1 + r, y1 + r, (it) => {
      if (it.kind === 'edge' || !(zGap(z1, it.z0, it.z1) < r)) return false;
      const sd = it.kind === 'box' ? boxSigned : slabSigned;
      const d1 = prismSigned(sd(it, x1, y1), z1, it.z0, it.z1);
      return d1 < r && d1 < prismSigned(sd(it, x0, y0), z0, it.z0, it.z1) - SD_TOL;
    });
    return !deeper;
  }

  /** The nearest point at which a sphere of radius r satisfies sphereInEnvelope. */
  clampToEnvelope(x, y, z, r = DRONE.radius) {
    const rr = Math.max(0, finiteOr(r, DRONE.radius));
    let px = x, py = y, pz = Math.max(z, this.groundZ + rr);
    const b = this.bounds;
    if (b) {
      const lim = (v, lo, hi) => (lo <= hi ? clamp(v, lo, hi) : 0.5 * (lo + hi));
      px = lim(px, b.min[0] + rr, b.max[0] - rr);
      py = lim(py, b.min[1] + rr, b.max[1] - rr);
      pz = lim(pz, Math.max(b.min[2] + rr, this.groundZ + rr), b.max[2] - rr);
    }
    return [px, py, pz];
  }
}

// ------------------------------------------------------------------------------------------------ ground vehicle

export class GroundVehicle {
  /** pose: {x, y, psi} (psi = heading, rad) and optionally floorTop (used until a world is given). */
  constructor(pose = {}, storeyIndex = 0) {
    const p = pose && typeof pose === 'object' ? pose : {};
    this.x = finiteOr(p.x, 0);
    this.y = finiteOr(p.y, 0);
    this.psi = wrapAngle(finiteOr(p.psi, 0));
    this.v = 0;                                 // m/s, forward only
    this.w = 0;                                 // rad/s
    this.pitch = 0;                             // rad, positive up
    this.storey = Number.isInteger(storeyIndex) ? storeyIndex : 0;
    this.floorTop = finiteOr(p.floorTop, 0);
  }

  get pitchDeg() {
    return this.pitch / DEG;
  }

  /**
   * keys: {fwd, back, left, right, up, down}; dt in s; world: a CollisionWorld or null. Returns {bumped, stuck}
   * (stuck: not free where it stood, whenever a world is given; see the header).
   */
  step(keys, dt, world) {
    const h = clampDt(dt);
    const G = GROUND;
    let stuck = false;
    if (world) {
      if (typeof world.floorTop === 'function') this.floorTop = world.floorTop(this.storey);
      if (typeof world.groundFree === 'function') stuck = !world.groundFree(this.x, this.y, this.storey, G.radius);
    }
    if (h === 0) return { bumped: false, stuck };
    const k = keys && typeof keys === 'object' ? keys : {};
    const look = (k.up ? 1 : 0) - (k.down ? 1 : 0);
    this.pitch = clamp(this.pitch + look * G.pitchRate * h, G.pitchMin, G.pitchMax);
    const vDes = k.fwd && !k.back ? G.vMax : 0;
    const wDes = ((k.left ? 1 : 0) - (k.right ? 1 : 0)) * G.wMax;
    let v = clamp(vDes, this.v - G.aMax * h, this.v + G.aMax * h);
    v = clamp(v, 0, G.vMax);
    let w = clamp(wDes, this.w - G.alphaMax * h, this.w + G.alphaMax * h);
    w = clamp(w, -G.wMax, G.wMax);
    let [x, y, psi] = unicycleStep(this.x, this.y, this.psi, v, w, h);
    if (![x, y, psi].every(Number.isFinite)) return { bumped: false, stuck };
    let bumped = false;
    if (world && (x !== this.x || y !== this.y)) {
      const ok = typeof world.groundMayMove === 'function'
        ? world.groundMayMove(this.x, this.y, x, y, this.storey, G.radius)
        : world.groundFree(x, y, this.storey, G.radius);
      if (!ok) {
        bumped = true;
        x = this.x;
        y = this.y;
        v = 0;
      }
    }
    this.x = x;
    this.y = y;
    this.psi = wrapAngle(psi);
    this.v = v;
    this.w = w;
    return { bumped, stuck };
  }

  /** {x, y, z, yaw, pitch, pitchDeg}: the camera 1.43 m above the storey's floor_top, looking along psi. */
  camera(world) {
    const ft = world && typeof world.floorTop === 'function' ? world.floorTop(this.storey) : this.floorTop;
    return { x: this.x, y: this.y, z: ft + GROUND.cameraHeight, yaw: this.psi, pitch: this.pitch,
      pitchDeg: this.pitch / DEG };
  }
}

// ------------------------------------------------------------------------------------------------ drone

export class Drone {
  /** pose: {x, y, z, yaw}. Velocities (vx, vy, vz) are in the world (scene) frame; wz is the yaw rate. */
  constructor(pose = {}) {
    const p = pose && typeof pose === 'object' ? pose : {};
    this.x = finiteOr(p.x, 0);
    this.y = finiteOr(p.y, 0);
    this.z = finiteOr(p.z, 0);
    this.yaw = wrapAngle(finiteOr(p.yaw, 0));
    this.vx = 0;                                // m/s, world frame
    this.vy = 0;
    this.vz = 0;
    this.wz = 0;                                // rad/s
    this.gimbal = 0;                            // rad, positive up, -pi/2 straight down
  }

  get gimbalDeg() {
    return this.gimbal / DEG;
  }

  /** The velocity in the body frame: {forward, left, up} in m/s. */
  bodyVelocity() {
    const c = Math.cos(this.yaw);
    const s = Math.sin(this.yaw);
    return { forward: c * this.vx + s * this.vy, left: -s * this.vx + c * this.vy, up: this.vz };
  }

  /**
   * keys: {fwd, back, left, right, up, down, yawLeft, yawRight, gimbalUp, gimbalDown}; dt in s; world: a
   * CollisionWorld or null (free flight). Returns {bumped, stuck} (stuck: not free where it stood, whenever a world
   * is given; see the header).
   */
  step(keys, dt, world) {
    const h = clampDt(dt);
    const D = DRONE;
    const R = D.radius;
    const split = Boolean(world) && typeof world.sphereClear === 'function'
      && typeof world.sphereInEnvelope === 'function' && typeof world.clampToEnvelope === 'function'
      && typeof world.sphereMayMove === 'function';
    let env = true;
    let clr = true;
    if (split) {
      env = world.sphereInEnvelope(this.x, this.y, this.z, R);
      clr = world.sphereClear(this.x, this.y, this.z, R);
    } else if (world && typeof world.sphereFree === 'function') {
      clr = world.sphereFree(this.x, this.y, this.z, R);
    }
    const stuck = !(env && clr);
    if (h === 0) return { bumped: false, stuck };
    const k = keys && typeof keys === 'object' ? keys : {};
    const g = (k.gimbalUp ? 1 : 0) - (k.gimbalDown ? 1 : 0);
    this.gimbal = clamp(this.gimbal + g * D.gimbalRate * h, D.gimbalMin, D.gimbalMax);
    this.wz = ((k.yawLeft ? 1 : 0) - (k.yawRight ? 1 : 0)) * D.yawRate;
    // the body-frame command, in the world frame at the current yaw
    let f = (k.fwd ? 1 : 0) - (k.back ? 1 : 0);
    let s = (k.left ? 1 : 0) - (k.right ? 1 : 0);
    const m = Math.hypot(f, s);
    if (m > 0) {
      f = (f / m) * D.vHorizontal;
      s = (s / m) * D.vHorizontal;
    }
    const c = Math.cos(this.yaw);
    const sn = Math.sin(this.yaw);
    const tx = c * f - sn * s;
    const ty = sn * f + c * s;
    const tz = ((k.up ? 1 : 0) - (k.down ? 1 : 0)) * D.vVertical;
    // acceleration limits: horizontal as a vector, vertical on its own
    let dvx = tx - this.vx;
    let dvy = ty - this.vy;
    const dm = Math.hypot(dvx, dvy);
    const lim = D.aHorizontal * h;
    if (dm > lim) {
      dvx *= lim / dm;
      dvy *= lim / dm;
    }
    let nvx = this.vx + dvx;
    let nvy = this.vy + dvy;
    const sp = Math.hypot(nvx, nvy);
    if (sp > D.vHorizontal) {
      nvx *= D.vHorizontal / sp;
      nvy *= D.vHorizontal / sp;
    }
    const nvz = clamp(this.vz + clamp(tz - this.vz, -D.aVertical * h, D.aVertical * h), -D.vVertical, D.vVertical);
    const dx = 0.5 * (this.vx + nvx) * h;
    const dy = 0.5 * (this.vy + nvy) * h;
    const dz = 0.5 * (this.vz + nvz) * h;
    if (![dx, dy, dz, nvx, nvy, nvz].every(Number.isFinite)) return { bumped: false, stuck };
    this.vx = nvx;
    this.vy = nvy;
    this.vz = nvz;
    this.yaw = wrapAngle(this.yaw + this.wz * h);
    if (!world) {
      this.x += dx;
      this.y += dy;
      this.z += dz;
      return { bumped: false, stuck: false };
    }
    if (stuck && split) {
      // not free where it stands: never frozen, never deeper (see the header). Each try is clamped into the
      // envelope; one that starts inside the envelope is checked along its path, one from outside at its end only.
      const tryMove = (x0, y0, z0, x1, y1, z1) => {
        const p = world.clampToEnvelope(x1, y1, z1, R);
        const along = world.sphereInEnvelope(x0, y0, z0, R);
        return world.sphereMayMove(x0, y0, z0, p[0], p[1], p[2], R, along) ? p : null;
      };
      const full = tryMove(this.x, this.y, this.z, this.x + dx, this.y + dy, this.z + dz);
      if (full) {
        [this.x, this.y, this.z] = full;
        return { bumped: false, stuck };
      }
      let p = [this.x, this.y, this.z];
      if (dx !== 0) {
        const q = tryMove(p[0], p[1], p[2], p[0] + dx, p[1], p[2]);
        if (q) p = q;
        else this.vx = 0;
      }
      if (dy !== 0) {
        const q = tryMove(p[0], p[1], p[2], p[0], p[1] + dy, p[2]);
        if (q) p = q;
        else this.vy = 0;
      }
      if (dz !== 0) {
        const q = tryMove(p[0], p[1], p[2], p[0], p[1], p[2] + dz);
        if (q) p = q;
        else this.vz = 0;
      }
      [this.x, this.y, this.z] = p;
      return { bumped: true, stuck };
    }
    if (world.sphereFree(this.x + dx, this.y + dy, this.z + dz, R)) {
      this.x += dx;
      this.y += dy;
      this.z += dz;
      return { bumped: false, stuck };
    }
    let x = this.x, y = this.y, z = this.z;
    if (dx !== 0) {
      if (world.sphereFree(x + dx, y, z, R)) x += dx;
      else this.vx = 0;
    }
    if (dy !== 0) {
      if (world.sphereFree(x, y + dy, z, R)) y += dy;
      else this.vy = 0;
    }
    if (dz !== 0) {
      if (world.sphereFree(x, y, z + dz, R)) z += dz;
      else this.vz = 0;
    }
    this.x = x;
    this.y = y;
    this.z = z;
    return { bumped: true, stuck };
  }

  /** {x, y, z, yaw, pitch, pitchDeg}: pitch is the gimbal angle (rad; -pi/2 straight down). */
  camera() {
    return { x: this.x, y: this.y, z: this.z, yaw: this.yaw, pitch: this.gimbal, pitchDeg: this.gimbal / DEG };
  }
}
