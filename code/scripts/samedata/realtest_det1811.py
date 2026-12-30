"""site_final column boxes on every frame of one 18 Nov clip (the user's second real test, 19 Dec 2026), with
realtest.py detect's weights, confidence and image size; one file per clip, det1811_<clip>.json beside det.json.
The GPU trains the masked VLMs on 19 Dec, so --device cpu is allowed; boxes may differ from a GPU run in the last
decimals. Claude does not open any frame.

  python -B scripts/samedata/realtest_det1811.py --clip S2K3v18 --device cpu
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realtest as RT                                         # noqa: E402

CLIPS = ("S2K2v18a", "S2K2v18b", "S2K3v18")


def main(argv=None) -> int:
    from ultralytics import YOLO
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True, choices=CLIPS)
    ap.add_argument("--device", default="0")
    a = ap.parse_args(argv)
    name = f"det1811_{a.clip}.json"
    if os.path.exists(os.path.join(RT.OUT, name)):
        raise SystemExit(f"{name} exists")
    yolo, det, t0 = YOLO(RT.WEIGHTS), {}, time.time()
    names = sorted(n for n in os.listdir(os.path.join(RT.FRAMES, a.clip)) if n.endswith(".jpg"))
    for s in range(0, len(names), 32):
        chunk = names[s:s + 32]
        res = yolo.predict([os.path.join(RT.FRAMES, a.clip, n) for n in chunk], imgsz=RT.IMGSZ, conf=RT.CONF,
                           device=a.device, verbose=False)
        for n, r in zip(chunk, res):
            det[n] = [[round(v, 1) for v in b] + [round(float(c), 3)]
                      for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        if s % 640 == 0:
            print(f"{a.clip}: {s + len(chunk)}/{len(names)} frames, {time.time() - t0:.0f} s", flush=True)
    path = RT.write_new(name, {"what": f"site_final column boxes on every frame of the 18 Nov clip {a.clip}",
                               "weights_sha1": RT.sha1(RT.WEIGHTS), "conf": RT.CONF, "imgsz": RT.IMGSZ,
                               "device": a.device, "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "det": det})
    print(f"detect: {len(det)} frames, {sum(len(b) for b in det.values())} boxes, {time.time() - t0:.0f} s, {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
