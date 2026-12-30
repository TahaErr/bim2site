"""Cut the second site's 18 Nov 2026 videos at 3 Hz exactly as the 11 Nov ones (scripts/saha2_cut.cut, which runs
q7_kat2_extract with -noautorotate: the phone's -90 degree display matrix is ignored, the stored 1920 x 1080
frames are kept, as the user asked on 19 Dec 2026).

The user's choice (19 Dec 2026): storey 2 ('2 kat', '2 kat devam') and storey 3 ('3 kat'); on 18 Nov storey 2 is all
cast and storey 3 in formwork. The declaration goes to work/out/saha2/split/F1811.json (F0.json is not touched).

  python -B scripts/samedata/saha2_cut_1811.py [--stem S]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import saha2_cut as SC                                        # noqa: E402

SRC = "path/to/videos"          # folder of the site videos
DECL = os.path.join(REPO, "work", "out", "saha2", "split", "F1811.json")
VIDEOS = [("2 kat.mp4", "S2K2v18a", 2), ("2 kat devam.mp4", "S2K2v18b", 2), ("3 kat.mp4", "S2K3v18", 3)]
STATES = {2: "dokulmus (all cast, user 19 Dec)", 3: "kalipta (formwork, user 19 Dec)"}


def sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def declare() -> list:
    if os.path.exists(DECL):
        return json.load(open(DECL, encoding="utf-8"))["videos"]
    vids = []
    for name, stem, storey in VIDEOS:
        p = os.path.join(SRC, name)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                                   capture_output=True, text=True, check=True).stdout.strip())
        vids.append({"file": name, "stem": stem, "storey": storey, "visit": "2026-11-18", "duration_s": round(dur, 3),
                     "bytes": os.path.getsize(p), "sha1": sha1(p), "state_user": STATES[storey]})
    with open(DECL, "xb") as fh:
        fh.write((json.dumps({"what": "second site, 18 Nov 2026 visit, videos chosen by the user on 19 Dec 2026",
                              "source_dir": SRC, "videos": vids}, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return vids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stem")
    a = ap.parse_args(argv)
    SC.SRC = SRC
    for v in sorted(declare(), key=lambda v: v["duration_s"]):
        if a.stem and v["stem"] != a.stem:
            continue
        SC.cut(v)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
