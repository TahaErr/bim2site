"""Draw the learned policy beside the greedy planner on a random planar storey, as a video (CPU, no private data).

Run:  python draw_flights.py --seed 2001 --level high --out flight.mp4             all 18 columns viewed by both
      python draw_flights.py --seed 2000 --level high --speed 4 --out failure.mp4  the learned policy gets stuck

Both flights start at the same point and run on the same clock (--speed steps per video frame, 25 frames per second).
The map of a panel is the online map of that flight. It holds only the outline and the columns at the start, and the
scans of the range sensor fill in the rest. A column turns green with its first valid view. The storeys and the seeds
are those of fly_demo.py. The video needs ffmpeg on the path. Without --out the script writes only the last frame as a
PNG.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "code" / "scripts" / "samedata_next3"))
import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402
from PIL import Image, ImageDraw, ImageFont             # noqa: E402

SEEDS, LEVELS, ARM = (2000, 2001, 2002), ("low", "mid", "high"), "e2e_mask_mem_nr"
DENSITY = {"low": "low", "mid": "medium", "high": "high"}
W, H, FPS, INTRO, HOLD, PULSE = 1920, 1080, 25, 15, 75, 14
CREAM, UNKNOWN, FREE, BROWN = (246, 241, 231), (226, 217, 200), (255, 253, 248), (47, 36, 28)
SOFT, MATCHA, SENSOR, PATH = (122, 106, 90), (78, 107, 55), (176, 196, 148), (190, 110, 50)
PANEL_W, PANEL_X, MAP_Y, MAP_H = 888, (48, 984), 212, 572
BITS = 4                                                # sub-pixel bits of the OpenCV drawing calls
AA = cv2.LINE_AA


def font(size, bold=False):
    for name in ("calibrib.ttf", "DejaVuSans-Bold.ttf") if bold else ("calibri.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size if name.startswith("c") else int(size * 0.84))
        except OSError:
            pass
    return ImageFont.load_default(size)


def text(img, xy, s, size, color=BROWN, bold=False, anchor="ls"):
    """Write s into the RGB array img. xy is the anchor point (Pillow's anchor codes). Returns the right edge."""
    f = font(size, bold)
    x0, y0, x1, y1 = (int(v) for v in f.getbbox(s, anchor=anchor))
    x0, y0, x1, y1 = xy[0] + x0 - 2, xy[1] + y0 - 2, xy[0] + x1 + 3, xy[1] + y1 + 3
    part = Image.fromarray(img[y0:y1, x0:x1])
    ImageDraw.Draw(part).text((xy[0] - x0, xy[1] - y0), s, font=f, fill=color, anchor=anchor)
    img[y0:y1, x0:x1] = np.asarray(part)
    return x1


class Panel:
    """One flight: replays the recorded poses through the online map and draws the map, the path and the views."""

    def __init__(self, world, storey, result, name, x, speed):
        self.world, self.storey, self.r, self.name, self.left, self.speed = world, storey, result, name, x, speed
        self.true = world.true_grid(storey)
        self.map = world.OnlineMap(self.true, prior_occ=world.bim_prior(storey))
        self.path = np.asarray(result["path"], float)
        self.w, self.h = storey.outline.max(0)
        self.s = s = min(PANEL_W / self.w, MAP_H / self.h)
        self.x, self.y = x + (PANEL_W - s * self.w) / 2, MAP_Y + (MAP_H - s * self.h) / 2
        self.first = {}                                 # step of the first valid view of each column
        for cid, _vx, _vy, step in result["view_log"]:
            self.first.setdefault(cid, step)
        self.done, self.ranges = -1, None

    def px(self, p):
        """Plan metres to pixels with BITS sub-pixel bits (y goes up in the plan)."""
        p = np.atleast_2d(np.asarray(p, float))
        q = np.stack([self.x + p[:, 0] * self.s, self.y + (self.h - p[:, 1]) * self.s], 1)
        return np.round(q * (1 << BITS)).astype(np.int32)

    def dot(self, img, p, radius, color, width=-1):
        x, y = (int(v) for v in self.px(p)[0])
        cv2.circle(img, (x, y), int(radius * (1 << BITS)), color, width, AA, BITS)

    def advance(self, n):
        """Take the scans up to pose n, so the map holds what the drone has seen."""
        for i in range(self.done + 1, n + 1):
            self.ranges = self.world.scan(self.true, self.path[i])
            self.map.update(self.path[i], self.ranges)
            self.done = i

    def draw(self, img, step):
        n = min(step, len(self.path) - 1)
        self.advance(n)
        colors = np.array([UNKNOWN, FREE, BROWN], np.uint8)[self.map.state]
        colors[self.map.prior] = FREE                   # the columns are drawn below, as outlines
        x0, y0 = int(round(self.x)), int(round(self.y))
        size = int(round(self.w * self.s)), int(round(self.h * self.s))
        res, half, (ox, oy) = self.true.res, 0.5 / self.s, self.true.origin[:2]
        k = 1.0 / (self.s * res)                        # map cells per pixel
        m = np.array([[k, 0, (half - ox) / res - 0.5], [0, -k, (self.h - half - oy) / res - 0.5]], float)
        img[y0:y0 + size[1], x0:x0 + size[0]] = cv2.warpAffine(
            colors, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        ang, here = self.world.beam_angles(len(self.ranges)), self.path[n]
        over = img.copy()
        cv2.fillPoly(over, [self.px(here + self.ranges[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1))], SENSOR, AA,
                     BITS)
        dark = (img.astype(int).sum(2) < 330)[..., None]
        img[:] = np.where(dark, img, cv2.addWeighted(over, 0.45, img, 0.55, 0))
        cv2.polylines(img, [self.px(self.path[:n + 1])], False, PATH, 3, AA, BITS)
        self.dot(img, self.path[0], 7, CREAM)
        self.dot(img, self.path[0], 7, PATH, 3)
        for cid, poly in zip(self.storey.column_ids, self.storey.columns):
            seen = self.first.get(cid, step + 1) <= step
            cv2.fillPoly(img, [self.px(poly)], MATCHA if seen else CREAM, AA, BITS)
            cv2.polylines(img, [self.px(poly)], True, MATCHA if seen else BROWN, 2, AA, BITS)
            age = (step - self.first[cid]) / (PULSE * self.speed) if seen else 1
            if age < 1 and step <= self.r["steps"]:
                self.dot(img, np.mean(poly, 0), 9 + 26 * age, MATCHA, 2)
        cv2.rectangle(img, (x0, y0), (x0 + size[0], y0 + size[1]), BROWN, 2, AA)
        self.dot(img, here, 11, CREAM)
        self.dot(img, here, 8, BROWN)
        self.numbers(img, step, n)

    def numbers(self, img, step, n):
        total, right = self.r["columns_reachable"], self.left + PANEL_W
        seen = sum(s <= step for s in self.first.values())
        state, color = f"{min(step, self.r['steps']):,} steps", SOFT
        ended, complete = step >= self.r["steps"], self.r["end_reason"] == "complete"
        if ended:
            state = ("finished after " if complete else "stopped at the limit of ") + state
            color = MATCHA if complete else PATH
        text(img, (self.left, 192), self.name, 36, bold=True)
        text(img, (right, 192), state, 30, color, bold=ended, anchor="rs")
        y = MAP_Y + MAP_H + 62
        x = text(img, (self.left, y), f"{seen} of {total}", 46, bold=True)
        text(img, (x + 12, y), "columns viewed", 30, SOFT)
        text(img, (right, y), f"path {int(n * self.world.STEP_M + 0.5)} m", 30, SOFT, anchor="rs")
        cv2.rectangle(img, (self.left, y + 22), (right, y + 38), UNKNOWN, -1)
        cv2.rectangle(img, (self.left, y + 22), (self.left + int(PANEL_W * seen / total), y + 38), MATCHA, -1)


def legend(img):
    x, y = 48, 1010
    items = [("column still to view", 256), ("column viewed", 200), ("prop, wall or box found by the sensor", 432),
             ("not seen yet", 174), ("start", 90), ("path", 90), ("drone and sensor range", 290)]
    for i, (label, width) in enumerate(items):
        c, a, b = (x + 14, y - 9), (x + 4, y - 19), (x + 24, y + 1)
        if i in (0, 1, 3):
            cv2.rectangle(img, a, b, (CREAM, MATCHA, None, UNKNOWN)[i], -1)
            cv2.rectangle(img, a, b, (BROWN, MATCHA, None, UNKNOWN)[i], 2)
        elif i == 2:
            cv2.rectangle(img, (x + 11, y - 12), (x + 17, y - 6), BROWN, -1)
        elif i == 4:
            cv2.circle(img, c, 7, PATH, 3, AA)
        elif i == 5:
            cv2.line(img, (x + 1, y - 9), (x + 26, y - 9), PATH, 3, AA)
        else:
            cv2.circle(img, c, 13, SENSOR, -1, AA)
            cv2.circle(img, c, 8, BROWN, -1, AA)
        text(img, (x + 36, y), label, 25, SOFT)
        x += width + 27


def encoder(name):
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-movflags", "+faststart", name], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description="Draw the learned policy beside the greedy planner on a random storey.")
    ap.add_argument("--seed", type=int, default=2001, choices=SEEDS)
    ap.add_argument("--level", default="high", choices=LEVELS, help="prop density")
    ap.add_argument("--speed", type=int, default=2, help="flight steps per video frame")
    ap.add_argument("--out", help="name of the MP4 file")
    ap.add_argument("--still", help="name of a PNG file of the last frame")
    args = ap.parse_args()
    if args.out and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on the path. Use --still for a picture without a video.")
    import torch
    from stable_baselines3 import PPO
    import dr_nets                                      # noqa: F401  the policy file names its network classes
    import dr_policies as P
    import dr_world as world
    torch.set_num_threads(1)
    storey = world.make_storey(args.seed, args.level)
    model = PPO.load(HERE / "checkpoints" / "flight" / "learned_policy.zip", device="cpu")
    flights = [("Learned policy", P.run_e2e(storey, model, None, True, arm=ARM)),
               ("Greedy planner", P.run_greedy(storey))]
    for name, r in flights:
        print(f"{name}: {r['columns_viewed']} of {r['columns_reachable']} columns, {r['steps']} steps, {r['path_m']} m")
        if len(r["path"]) != r["steps"] + 1:
            sys.exit("A refused step has no pose, so this flight cannot be replayed step by step.")
    base = np.full((H, W, 3), CREAM, np.uint8)
    (w, h), n_props = storey.outline.max(0), storey.meta["n_props"]
    text(base, (48, 78), "One random storey, two planners", 50, bold=True)
    text(base, (48, 124), f"{w:.0f} m by {h:.0f} m, {len(storey.columns)} columns, {n_props} props, "
         f"{DENSITY[args.level]} prop density. Both know the outline and the columns before the flight and find the "
         "rest with a range sensor.", 28, SOFT)
    legend(base)
    panels = [Panel(world, storey, r, name, x, args.speed) for (name, r), x in zip(flights, PANEL_X)]
    last = max(r["steps"] for _, r in flights)
    clock = [0] * INTRO + list(range(0, last, args.speed)) + [last] * HOLD if args.out else [last]
    video, img, shown = encoder(args.out) if args.out else None, None, None
    for step in clock:
        if step != shown:
            img, shown = base.copy(), step
            for p in panels:
                p.draw(img, step)
        if video:
            video.stdin.write(img.tobytes())
    if video:
        video.stdin.close()
        if video.wait() != 0:
            sys.exit("ffmpeg failed")
        print(f"{args.out}: {len(clock)} frames, {len(clock) / FPS:.1f} s")
    if args.still or not args.out:
        name = args.still or f"flights_{args.seed}_{args.level}.png"
        Image.fromarray(img).save(name)
        print(name)


if __name__ == "__main__":
    main()
