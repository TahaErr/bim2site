"""Tests of scripts/samedata/hlg_cut.py (M5 Task 27): the ffmpeg cut of the HLG sets.

The flags are checked against the real cut's source, scripts/q7_kat2_extract.py (run_chunk's command and main's --q
default) and scripts/saha2_cut.py (the Q that the Saha 2 cut passes as --q), parsed with ast as text; the round trip
also runs run_chunk's own command list, evaluated from that source with start 0, dur 1, rate 3 and that q, on the same
frame written as a raw file. The tests that start ffmpeg skip when it is not on PATH; the others replace
subprocess.run and shutil.which in hlg_cut where ffmpeg would start. Every file is written into pytest's tmp_path, to
which the tests point paths.ISX_OUT and paths.OUT_DIR (M5's places, read at call time), and hlg_cut.read_plan is
replaced by a synthetic plan.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SAMEDATA = os.path.dirname(HERE)
SCRIPTS = os.path.dirname(SAMEDATA)
if SAMEDATA not in sys.path:
    sys.path.insert(0, SAMEDATA)

import hlg_cut as HC  # noqa: E402  (it puts scripts/isaac on sys.path)
import hlg_chain  # noqa: E402
import m5_paths  # noqa: E402
import paths as P  # noqa: E402

Q7 = os.path.join(SCRIPTS, "q7_kat2_extract.py")     # the real cut (Kat 2), read as text only
SAHA2 = os.path.join(SCRIPTS, "saha2_cut.py")        # the Saha 2 cut, which runs it with --q Q
W, H = 1920, 1080
PLAN = "t27"
SHA = "ab" * 32
KEYS = ("c000_f0001", "drone_browser-0003")
BANNER = "ffmpeg version 0.0-test Copyright (c) the test"
OUT_STREAM = "mjpeg, yuv420p(pc, bt2020nc/bt2020/arib-std-b67, progressive), 1920x1080, q=2-31, 200 kb/s, 25 fps"
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")


# ------------------------------------------------------------------------------------------------ the real cut

def _source(path: str) -> ast.Module:
    with open(path, "rb") as f:
        return ast.parse(f.read().decode("utf-8"), path)


def _assigned(node) -> dict:
    """{name: value node} of the assignments to one name within node."""
    return {t.id: n.value for n in ast.walk(node) if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}


def real_cut() -> dict:
    """The real cut parsed from q7_kat2_extract.py: {"words": run_chunk's cmd list with each constant as it is, a name
    as "<name>", str(q) as "<q>" and any other element as "<expr>"; "cmd" and "vf": the ast nodes of cmd and vf;
    "template": vf's format string; "out": the last part of the output path; "q": main's --q default}."""
    tree = _source(Q7)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_chunk")
    names = _assigned(run)
    cmd, vf = names["cmd"], names["vf"]
    words = []
    for e in cmd.elts:
        if isinstance(e, ast.Constant):
            words.append(e.value)
        elif isinstance(e, ast.Name):
            words.append(f"<{e.id}>")
        elif isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "str":
            words.append(f"<{e.args[0].id}>")
        else:
            words.append("<expr>")
    q = [kw.value.value for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
         and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--q"
         for kw in n.keywords if kw.arg == "default"]
    assert isinstance(vf, ast.BinOp) and isinstance(vf.op, ast.Mod) and len(q) == 1
    return {"words": words, "cmd": cmd, "vf": vf, "template": vf.left.value, "out": cmd.elts[-1].args[-1].value,
            "q": q[0]}


def saha2_q() -> int:
    """The Q of saha2_cut.py ("RATE, CHUNK, Q = ..."), checked to be what it passes to the cutter as --q."""
    tree = _source(SAHA2)
    q = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple):
            names = [t.id for t in n.targets[0].elts]
            if "Q" in names:
                q = n.value.elts[names.index("Q")].value
    common = _assigned(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cut"))["common"]
    k = [e.value if isinstance(e, ast.Constant) else None for e in common.elts].index("--q")
    passed = common.elts[k + 1]
    assert isinstance(passed, ast.Call) and passed.func.id == "str" and passed.args[0].id == "Q"
    return q


def filters(chain: str) -> list:
    """The filters of an ffmpeg filter chain, split at its commas outside quotes and escapes."""
    out, part, quoted, escaped = [], "", False, False
    for ch in chain:
        if escaped:
            part, escaped = part + ch, False
        elif ch == "\\":
            part, escaped = part + ch, True
        elif ch == "'":
            part, quoted = part + ch, not quoted
        elif ch == "," and not quoted:
            out, part = out + [part], ""
        else:
            part += ch
    return out + [part]


def real_cut_command(executable: str, video: str, tmp: str) -> list:
    """run_chunk's own command list, evaluated from its source with start 0, dur 1, rate 3 and main's q, for the raw
    file video and the output folder tmp, with ffmpeg as executable and hlg_cut.RAW_INPUT (the phone's stream tags)
    put before its -i."""
    real = real_cut()
    names = {"start": 0.0, "dur": 1.0, "rate": 3.0, "q": real["q"], "video": video, "tmp": tmp, "os": os}
    builtins = {"__builtins__": {"str": str}}
    names["vf"] = eval(compile(ast.Expression(real["vf"]), Q7, "eval"), builtins, names)
    cmd = eval(compile(ast.Expression(real["cmd"]), Q7, "eval"), builtins, names)
    k = cmd.index("-i")
    return [executable] + cmd[1:k] + list(HC.RAW_INPUT) + cmd[k:]


# ------------------------------------------------------------------------------------------------ frames and files

def ramp_planes(shift: int = 0) -> dict:
    """1920 x 1080 limited-range planes whose codes change along rows and columns (shift moves the luma)."""
    xs, ys = np.arange(W), np.arange(H)
    cx, cy = np.arange(W // 2), np.arange(H // 2)
    return {"y": (64 + (xs[None, :] + 3 * ys[:, None] + shift) % 877).astype(np.uint16),
            "cb": (64 + (2 * cx[None, :] + cy[:, None]) % 897).astype(np.uint16),
            "cr": (64 + (cx[None, :] + 5 * cy[:, None]) % 897).astype(np.uint16)}


def signal_planes() -> dict:
    """hlg_chain's planes of a smooth colour gradient (Task 4's smooth_gradient: R' across, G' down, B' between)."""
    across = np.broadcast_to((np.arange(W) / (W - 1))[None, :], (H, W))
    down = np.broadcast_to((np.arange(H) / (H - 1))[:, None], (H, W))
    return hlg_chain.planes_10bit(np.stack([across, down, 1.0 - (across + down) / 2.0], axis=-1))


def packed(planes: dict) -> list:
    """The bytes of each plane as yuv420p10le holds it: little-endian 16-bit words, row by row."""
    return [planes[k].astype("<u2").tobytes() for k in ("y", "cb", "cr")]


def adler(planes: dict) -> tuple:
    """(the planes' Adler-32 sums from 0, one per plane, and the frame's over the three in turn), as showinfo gives."""
    sums, total = [], 0
    for data in packed(planes):
        sums.append(zlib.adler32(data, 0))
        total = zlib.adler32(data, total)
    return sums, total


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put(path, data: bytes) -> str:
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return path


def read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def snapshot(root) -> dict:
    """{path: bytes} of every file under root."""
    return {os.path.join(d, n): read(os.path.join(d, n)) for d, _, names in os.walk(root) for n in names}


def jpeg_of(width: int = W, height: int = H) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), 100, np.uint8))
    assert ok
    return buf.tobytes()


def forbid(*args, **kwargs):
    raise AssertionError(f"a process was started: {args!r}")


@pytest.fixture
def m5(tmp_path, monkeypatch):
    """M5's places in tmp_path: paths.ISX_OUT = tmp_path/isx and paths.OUT_DIR = tmp_path/out."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return tmp_path


def fake_plan(monkeypatch, keys=KEYS) -> None:
    """hlg_cut.read_plan replaced: the plan PLAN of the frames keys, with the sha256 SHA."""
    content = {"name": PLAN, "frames": [{"key": key} for key in keys]}

    def read_plan(name):
        assert name == PLAN
        return copy.deepcopy(content), SHA

    monkeypatch.setattr(HC, "read_plan", read_plan)


def make_encoded(sets=("varied", "even"), keys=KEYS, meta_over=None, files_over=None, planes_over=None) -> dict:
    """{(set, key): folder} of encoded folders as post_m5 leaves them to the cut: planes.npz and meta.json (the plan's
    sha256, the key, the set and the sha256 of each file before it, no rgb.jpg). meta_over {(set, key): fields}
    changes the meta.json of single folders, files_over {(set, key): {file: sha256}} their files record and
    planes_over {(set, key): planes} their planes."""
    out = {}
    for n, set_name in enumerate(sets):
        for m, key in enumerate(keys):
            folder = m5_paths.m5_folder("encoded", PLAN, set_name, key)
            planes = (planes_over or {}).get((set_name, key), ramp_planes(10 * n + m))
            data = P.npz_bytes(**planes)
            put(os.path.join(folder, "planes.npz"), data)
            files = {"planes.npz": sha256(data), "sem.png": "1" * 64, "inst.png": "2" * 64, "depth.png": "3" * 64,
                     **(files_over or {}).get((set_name, key), {})}
            meta = {"format": "m5-encoded/1", "plan": PLAN, "plan_sha256": SHA, "key": key, "set": set_name,
                    "files": files, **(meta_over or {}).get((set_name, key), {})}
            put(os.path.join(folder, "meta.json"), m5_paths.record_bytes(meta))
            out[set_name, key] = folder
    return out


class FakeFfmpeg:
    """subprocess.run in hlg_cut replaced: "-version" gives BANNER, a cut gives the stdout, stderr and exit code set,
    and calls keeps each command with the sha256 of its input."""

    def __init__(self, stdout: bytes, stderr: str, returncode: int = 0):
        self.stdout, self.stderr, self.returncode, self.calls = stdout, stderr, returncode, []

    def __call__(self, cmd, input=None, capture_output=False, **kwargs):
        if list(cmd[1:]) == ["-version"]:
            return subprocess.CompletedProcess(cmd, 0, (BANNER + "\nbuilt with a test\n").encode(), b"")
        self.calls.append((list(cmd), sha256(input)))
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr.encode())


def fake_log(planes: dict, frames: int = 1, fmt: str = "yuv420p10le", cl: str = "left", size: str = "1920x1080",
             tags: str = "tv bt2020nc bt2020 arib-std-b67", sums=None, out_stream: str = OUT_STREAM) -> str:
    """ffmpeg's messages of a cut in the form of the installed ffmpeg 8.1.2: the input, the mapping, showinfo's frame
    and colour lines per frame (the planes' Adler-32 sums unless sums gives others) and the output stream."""
    plane_sums, total = adler(planes) if sums is None else sums
    rng, space, prim, trc = tags.split()
    lines = ["Input #0, rawvideo, from 'pipe:0':",
             "  Duration: N/A, start: 0.000000, bitrate: 1244160 kb/s",
             "  Stream #0:0: Video: rawvideo (Y3[11][10] / 0xA0B3359), yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67), "
             "1920x1080, 1244160 kb/s, 25 tbr, 25 tbn",
             "Stream mapping:",
             "  Stream #0:0 -> #0:0 (rawvideo (native) -> mjpeg (native))",
             "[Parsed_showinfo_0 @ 000001] config in time_base: 1/25, frame_rate: 25/1",
             "[Parsed_showinfo_0 @ 000001] config out time_base: 0/0, frame_rate: 0/0"]
    for n in range(frames):
        lines.append(f"[Parsed_showinfo_0 @ 000001] n:   {n} pts:      {n} pts_time:{0.04 * n:g}       "
                     f"duration:      1 duration_time:0.04    fmt:{fmt} cl:{cl} sar:0/1 s:{size} i:P iskey:1 type:I "
                     f"checksum:{total:08X} plane_checksum:[{' '.join(f'{s:08X}' for s in plane_sums)}] "
                     f"mean:[502 512 512] stdev:[174.4 187.4 176.3]")
        lines.append(f"[Parsed_showinfo_0 @ 000001] color_range:{rng} color_space:{space} color_primaries:{prim} "
                     f"color_trc:{trc}")
    lines += ["Output #0, image2pipe, to 'pipe:1':", "  Metadata:", "    encoder         : Lavf62.12.102",
              f"  Stream #0:0: Video: {out_stream}, 25 tbn",
              "frame=    1 fps=0.0 q=2.0 Lsize=      38KiB time=00:00:00.04 bitrate=7871.8kbits/s speed=2.39x"]
    return "\n".join(lines) + "\n"


def use_fake(monkeypatch, fake: FakeFfmpeg) -> None:
    monkeypatch.setattr(HC.shutil, "which", lambda name: "fake-ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr(HC.subprocess, "run", fake)


# ------------------------------------------------------------------------------------------------ the brief's tests

def test_flags_match_the_real_cut():
    real = real_cut()
    words = real["words"]
    # the real cut: ffmpeg -hide_banner -nostats -y -noautorotate -copyts -ss S -t D -i V -vf "select=...,showinfo"
    # -fps_mode passthrough -q:v Q <tmp>/f_%05d.jpg; select chooses the frames of a 1/3 s grid, showinfo logs them
    assert [f.split("=", 1)[0] for f in filters(real["template"])] == ["select", "showinfo"]    # no colour filter
    assert real["q"] == 2 and saha2_q() == 2          # Kat 2 at main's default, Saha 2 with its Q
    assert real["out"].endswith(".jpg")               # the image2 muxer, whose .jpg name chose the mjpeg encoder
    i = words.index("-i")
    assert words[i + 2:] == ["-vf", "<vf>", "-fps_mode", "passthrough", "-q:v", "<q>", "<expr>"]
    ours = HC.command("ffmpeg")
    k = ours.index("-i")
    assert ours.count("-i") == 1 and ours[k + 1] == "pipe:0"
    # the encoding: the real cut's options in its order, its filter chain without select, its quality
    kept = ",".join(f for f in filters(real["template"]) if not f.startswith("select="))
    assert kept == "showinfo"
    assert ours[k + 2:k + 8] == ["-vf", kept, "-fps_mode", "passthrough", "-q:v", str(real["q"])]
    # the output: the pipe form of the image2 muxer with the encoder that the .jpg name chose, to stdout
    assert ours[k + 8:] == ["-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
    # the real cut's flags before its input that apply to one raw frame; -y, -copyts, -ss and -t do not (ffmpeg
    # writes no file, and nothing is seeked or timed)
    for flag in ("-hide_banner", "-nostats", "-noautorotate"):
        assert flag in words[:i] and flag in ours[:k]
    assert {"-y", "-copyts", "-ss", "-t"} <= set(words[:i]) and not {"-y", "-n", "-copyts", "-ss", "-t"} & set(ours)
    # nothing converts colour: no other filter, no output pixel format, no tag on the output
    assert not {"-pix_fmt", "-filter:v", "-filter_complex", "-color_range", "-colorspace", "-color_primaries",
                "-color_trc", "-chroma_sample_location"} & set(ours[k:])
    assert ours.count("-vf") == 1


def test_input_is_tagged_as_the_phones_stream():
    # raw yuv420p10le of 1920 x 1080, limited range, BT.2020 non-constant-luminance matrix and primaries, HLG and
    # left chroma siting (the phone's stream as the real cut's logs give it), on stdin
    assert HC.command("C:/x/ffmpeg.exe") == [
        "C:/x/ffmpeg.exe", "-hide_banner", "-nostats", "-noautorotate", "-f", "rawvideo", "-pix_fmt", "yuv420p10le",
        "-s", "1920x1080", "-color_range", "tv", "-colorspace", "bt2020nc", "-color_primaries", "bt2020",
        "-color_trc", "arib-std-b67", "-chroma_sample_location", "left", "-i", "pipe:0", "-vf", "showinfo",
        "-fps_mode", "passthrough", "-q:v", "2", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
    assert HC.SIZE == (1920, 1080) and HC.PLANES == ("y", "cb", "cr")


def test_planes_pack_as_yuv420p10le():
    y = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.uint16)
    cb, cr = np.array([[9, 1023]], np.uint16), np.array([[0, 512]], np.uint16)
    assert HC.pack({"y": y, "cb": cb, "cr": cr}) == struct.pack("<12H", 1, 2, 3, 4, 5, 6, 7, 8, 9, 1023, 0, 512)
    # a whole frame: the Y plane, then Cb, then Cr, each row by row in little-endian 16-bit words, 3 W H bytes
    planes = ramp_planes()
    data = HC.pack(planes)
    assert len(data) == 3 * W * H == 6220800
    words = np.frombuffer(data, "<u2")
    assert np.array_equal(words[:W * H].reshape(H, W), planes["y"])
    assert np.array_equal(words[W * H:W * H * 5 // 4].reshape(H // 2, W // 2), planes["cb"])
    assert np.array_equal(words[W * H * 5 // 4:].reshape(H // 2, W // 2), planes["cr"])
    # the codes, not their storage: big-endian, wider and non-contiguous arrays give the same bytes
    assert HC.pack({k: v.astype(">u2") for k, v in planes.items()}) == data
    assert HC.pack({k: v.astype(np.int64) for k, v in planes.items()}) == data
    assert HC.pack({k: np.asfortranarray(v) for k, v in planes.items()}) == data
    # what one yuv420p10le frame cannot carry
    bad = [{"y": y.astype(np.float32), "cb": cb, "cr": cr},                    # not integer codes
           {"y": y, "cb": cb, "cr": np.array([[0, 1024]], np.uint16)},          # above 10 bits
           {"y": y.astype(np.int16) - 2, "cb": cb, "cr": cr},                   # below 0
           {"y": y[:, :3], "cb": cb, "cr": cr},                                 # an odd width
           {"y": y, "cb": cb[:, :1], "cr": cr},                                 # chroma not of half the size
           {"y": y[:0], "cb": cb[:0], "cr": cr[:0]},                            # empty
           {"y": y, "cb": cb}]                                                  # no Cr
    for planes in bad:
        with pytest.raises(ValueError):
            HC.pack(planes)


def test_refuses_an_existing_rgb_jpg(m5, monkeypatch):
    folder = m5_paths.m5_folder("encoded", PLAN, "varied", KEYS[0])
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**ramp_planes()))
    old = put(os.path.join(folder, "rgb.jpg"), b"the encoder's jpeg")
    monkeypatch.setattr(HC.subprocess, "run", forbid)                 # ffmpeg must not start
    monkeypatch.setattr(HC.shutil, "which", forbid)                   # nor be looked for
    with pytest.raises(FileExistsError, match=r"rgb\.jpg exists.*never overwritten.*rename"):
        HC.cut(src, old)
    assert read(old) == b"the encoder's jpeg"
    # cut_plan: one rgb.jpg among the plan's folders stops the run before anything is written
    fake_plan(monkeypatch)
    make_encoded(("single", "even_nosite"))
    put(os.path.join(m5_paths.m5_folder("encoded", PLAN, "even_nosite", KEYS[1]), "rgb.jpg"), b"x")
    before = snapshot(m5)
    with pytest.raises(FileExistsError, match=rf"even_nosite {KEYS[1]}: .*rgb\.jpg exists"):
        HC.cut_plan(PLAN, ("single", "even_nosite"))
    assert snapshot(m5) == before


@needs_ffmpeg
def test_ffmpeg_round_trip(m5, tmp_path):
    planes = signal_planes()
    folder = m5_paths.m5_folder("encoded", PLAN, "varied", KEYS[0])
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**planes))
    out = os.path.join(folder, "rgb.jpg")
    record = HC.cut(src, out)
    data = read(out)
    executable = shutil.which("ffmpeg")
    assert record["command"] == HC.command(executable)
    assert (record["sha256"], record["bytes"], record["planes_sha256"]) == (sha256(data), len(data), sha256(read(src)))
    assert (record["planes"], record["out"]) == (P.posix(src), P.posix(out))
    banner = subprocess.run([executable, "-version"], capture_output=True, encoding="utf-8",
                            errors="replace").stdout.splitlines()[0].strip()
    assert record["ffmpeg"] == {"executable": executable, "version": banner.split()[2], "banner": banner}
    # ffmpeg read exactly these planes: showinfo's checksums are their Adler-32 sums, recorded
    sums, total = adler(planes)
    assert record["checksums"] == {"planes": [f"{s:08X}" for s in sums], "frame": f"{total:08X}"}
    assert record["streams"]["output"].startswith("Stream #0:0: Video: mjpeg, yuv420p(pc, bt2020nc/bt2020/arib-std-b67")
    # byte for byte the real cutter's own command (run_chunk's, start 0, dur 1, rate 3, q 2) on the same frame
    # written as a raw file, with the phone's input tags before its -i: the pipes change nothing
    yuv = put(tmp_path / "rawin" / "frame.yuv", b"".join(packed(planes)))
    os.makedirs(tmp_path / "cutter")
    command = real_cut_command(executable, yuv, str(tmp_path / "cutter"))
    done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr[-2000:]
    assert os.listdir(tmp_path / "cutter") == ["f_00001.jpg"]
    assert read(tmp_path / "cutter" / "f_00001.jpg") == data
    # cv2.imread reads it as the real frames are read: 8-bit BGR of the phone's size, with no colour conversion
    # (on average within 2 levels per channel of hlg_chain's numpy cut of the same planes)
    bgr = cv2.imread(out)
    assert bgr.shape == (H, W, 3) and bgr.dtype == np.uint8
    diff = np.abs(bgr.astype(np.int16) - hlg_chain.cut_bgr(planes).astype(np.int16))
    assert diff.reshape(-1, 3).mean(axis=0).max() < 2.0


# ------------------------------------------------------------------------------------------------ cut

def test_planes_must_be_the_phones_frame(m5):
    folder = m5_paths.m5_folder("encoded", PLAN, "varied", KEYS[0])
    good = ramp_planes()
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**good))
    planes, data = HC.read_planes(src)
    assert data == read(src) and list(planes) == ["y", "cb", "cr"]
    assert all(np.array_equal(planes[k], good[k]) for k in good)
    small = {"y": np.full((4, 6), 64, np.uint16), "cb": np.full((2, 3), 512, np.uint16),
             "cr": np.full((2, 3), 512, np.uint16)}
    cases = {"small.npz": (small, r"6 x 4.*1920 x 1080"),
             "nocr.npz": ({"y": good["y"], "cb": good["cb"]}, r"y, cb and cr"),
             "extra.npz": ({**good, "rgb": good["cb"]}, r"y, cb and cr"),
             "high.npz": ({**good, "cb": good["cb"] + 200}, r"0 to 1023")}
    for name, (arrays, message) in cases.items():
        path = put(os.path.join(folder, name), P.npz_bytes(**arrays))
        with pytest.raises(ValueError, match=message):
            HC.read_planes(path)
    pickled = os.path.join(folder, "pickled.npz")
    with open(pickled, "xb") as f:
        np.savez(f, y=np.array([{"a": 1}], dtype=object), cb=good["cb"], cr=good["cr"])
    with pytest.raises(ValueError):
        HC.read_planes(pickled)


def test_reads_and_writes_only_in_m5s_places(m5, tmp_path, monkeypatch):
    monkeypatch.setattr(HC.subprocess, "run", forbid)
    data = P.npz_bytes(**ramp_planes())
    inside = m5_paths.m5_folder("encoded", PLAN, "varied", KEYS[0])
    src_in = put(os.path.join(inside, "planes.npz"), data)
    src_out = put(tmp_path / "elsewhere" / "planes.npz", data)      # under pytest's root, outside M5's places
    os.makedirs(os.path.join(P.ISX_OUT, "m4", "x"))
    before = snapshot(tmp_path)
    for src, out in ((src_out, os.path.join(inside, "rgb.jpg")), (src_in, str(tmp_path / "elsewhere" / "rgb.jpg")),
                     (src_in, os.path.join(P.ISX_OUT, "m4", "x", "rgb.jpg")),
                     (src_in, os.path.join(P.ISX_OUT, "m5x", "rgb.jpg"))):
        with pytest.raises(PermissionError, match="M5's places"):
            HC.cut(src, out)
    assert snapshot(tmp_path) == before


def test_stops_without_ffmpeg(m5, monkeypatch):
    monkeypatch.setattr(HC.shutil, "which", lambda name: None)
    monkeypatch.setattr(HC.subprocess, "run", forbid)
    folder = m5_paths.m5_folder("encoded", PLAN, "varied", KEYS[0])
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**ramp_planes()))
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        HC.cut(src, os.path.join(folder, "rgb.jpg"))
    assert sorted(os.listdir(folder)) == ["planes.npz"]
    fake_plan(monkeypatch)
    with pytest.raises(ValueError, match="no encoded folder"):         # the folders are checked first
        HC.cut_plan(PLAN, ("even",))
    make_encoded(("even",))
    before = snapshot(m5)
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        HC.cut_plan(PLAN, ("even",))
    assert snapshot(m5) == before


def test_a_cut_that_ffmpeg_logs_as_expected_is_written(m5, monkeypatch):
    planes = ramp_planes(7)
    folder = m5_paths.m5_folder("encoded", PLAN, "single", KEYS[1])
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**planes))
    jpeg = jpeg_of()
    fake = FakeFfmpeg(jpeg, fake_log(planes))
    use_fake(monkeypatch, fake)
    record = HC.cut(src, os.path.join(folder, "rgb.jpg"))
    assert read(os.path.join(folder, "rgb.jpg")) == jpeg
    assert fake.calls == [(HC.command("fake-ffmpeg"), sha256(HC.pack(planes)))]     # the packed planes on stdin
    sums, total = adler(planes)
    assert record["checksums"] == {"planes": [f"{s:08X}" for s in sums], "frame": f"{total:08X}"}
    assert record["ffmpeg"] == {"executable": "fake-ffmpeg", "version": "0.0-test", "banner": BANNER}
    assert record["showinfo"][0].startswith("n:   0 pts:") and "fmt:yuv420p10le cl:left" in record["showinfo"][0]
    assert record["showinfo"][1] == "color_range:tv color_space:bt2020nc color_primaries:bt2020 color_trc:arib-std-b67"
    assert record["streams"] == {
        "input": "Stream #0:0: Video: rawvideo (Y3[11][10] / 0xA0B3359), yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67),"
                 " 1920x1080, 1244160 kb/s, 25 tbr, 25 tbn",
        "mapping": "Stream #0:0 -> #0:0 (rawvideo (native) -> mjpeg (native))",
        "output": f"Stream #0:0: Video: {OUT_STREAM}, 25 tbn"}
    assert record["sha256"] == sha256(jpeg) and record["bytes"] == len(jpeg)


@pytest.mark.parametrize("case", ["exit", "no frame", "two frames", "other planes", "other format", "other siting",
                                  "other size", "other tags", "converted output", "not a jpeg", "other jpeg size"])
def test_ffmpeg_output_is_checked_before_writing(m5, monkeypatch, case):
    planes = ramp_planes(3)
    folder = m5_paths.m5_folder("encoded", PLAN, "even", KEYS[0])
    src = put(os.path.join(folder, "planes.npz"), P.npz_bytes(**planes))
    sums, total = adler(planes)
    log, jpeg, code, message = {
        "exit": (fake_log(planes), jpeg_of(), 1, r"exit 1"),
        "no frame": (fake_log(planes, frames=0), jpeg_of(), 0, r"showinfo logged 0 frames"),
        "two frames": (fake_log(planes, frames=2), jpeg_of(), 0, r"showinfo logged 2 frames"),
        "other planes": (fake_log(planes, sums=([sums[0], sums[1], sums[2] ^ 1], total)), jpeg_of(), 0,
                         r"checksums .* not these planes'"),
        "other format": (fake_log(planes, fmt="yuv420p"), jpeg_of(), 0, r"fmt 'yuv420p', not 'yuv420p10le'"),
        "other siting": (fake_log(planes, cl="center"), jpeg_of(), 0, r"cl 'center', not 'left'"),
        "other size": (fake_log(planes, size="1920x1088"), jpeg_of(), 0, r"s '1920x1088', not '1920x1080'"),
        "other tags": (fake_log(planes, tags="tv bt709 bt709 bt709"), jpeg_of(), 0,
                       r"color_space 'bt709', not 'bt2020nc'"),
        "converted output": (fake_log(planes, out_stream=OUT_STREAM.replace("yuv420p(pc", "yuvj444p(pc")), jpeg_of(),
                             0, r"output stream"),
        "not a jpeg": (fake_log(planes), b"\x89PNG\r\n\x1a\n" + bytes(100), 0, r"not a JPEG"),
        "other jpeg size": (fake_log(planes), jpeg_of(960, 540), 0, r"decodes to \(540, 960, 3\)")}[case]
    use_fake(monkeypatch, FakeFfmpeg(jpeg, log, code))
    with pytest.raises(RuntimeError, match=message):
        HC.cut(src, os.path.join(folder, "rgb.jpg"))
    assert sorted(os.listdir(folder)) == ["planes.npz"]


# ------------------------------------------------------------------------------------------------ cut_plan and main

def test_sets_are_the_hlg_sets(m5, monkeypatch):
    assert HC.HLG_SETS == ("varied", "single", "even", "varied_nosite", "single_nosite", "even_nosite")
    fake_plan(monkeypatch)
    for sets in (("plain",), ("varied", "varied"), (), "varied", ("varied", "nosite")):
        with pytest.raises(ValueError):
            HC.cut_plan(PLAN, sets)


@pytest.mark.parametrize("case", ["no folder", "unfinished", "no planes", "plan sha256", "set", "key", "no files",
                                  "planes sha256", "encoder's jpeg", "encoder's jpeg on disk", "small planes"])
def test_cut_plan_checks_every_folder_before_writing(m5, monkeypatch, case):
    fake_plan(monkeypatch)
    monkeypatch.setattr(HC.subprocess, "run", forbid)
    monkeypatch.setattr(HC.shutil, "which", forbid)
    target = ("even", KEYS[1])
    small = {"y": np.full((4, 6), 64, np.uint16), "cb": np.full((2, 3), 512, np.uint16),
             "cr": np.full((2, 3), 512, np.uint16)}
    meta_over = {"plan sha256": {"plan_sha256": "cd" * 32}, "set": {"set": "varied"}, "key": {"key": KEYS[0]},
                 "no files": {"files": None}}.get(case)
    files_over = {"planes sha256": {"planes.npz": "0" * 64}, "encoder's jpeg": {"rgb.jpg": "4" * 64},
                  "encoder's jpeg on disk": {"rgb.jpg": "4" * 64}}.get(case)
    folders = make_encoded(("varied", "even"), meta_over={target: meta_over} if meta_over else None,
                           files_over={target: files_over} if files_over else None,
                           planes_over={target: small} if case == "small planes" else None)
    folder = folders[target]
    if case == "no folder":
        os.rename(folder, folder + ".20261213-1200")
    elif case == "unfinished":
        os.rename(os.path.join(folder, "meta.json"), os.path.join(folder, "meta.json.20261213-1200"))
    elif case == "no planes":
        os.rename(os.path.join(folder, "planes.npz"), os.path.join(folder, "planes.npz.20261213-1200"))
    elif case == "encoder's jpeg on disk":                             # a folder of post_m5 before Task 26
        put(os.path.join(folder, "rgb.jpg"), b"the encoder's jpeg")
    before = snapshot(m5)
    # an encoder's JPEG is named as such, also when it lies on disk: renaming rgb.jpg alone would not do
    detail = r"meta\.json records an rgb\.jpg, the encoder's JPEG" if case.startswith("encoder's") else ""
    with pytest.raises(ValueError, match=rf"even {KEYS[1]}: {detail}"):
        HC.cut_plan(PLAN, ("varied", "even"))
    assert snapshot(m5) == before


@needs_ffmpeg
def test_cut_plan_writes_each_rgb_jpg_as_a_new_file(m5, monkeypatch):
    fake_plan(monkeypatch)
    folders = make_encoded(("single", "even_nosite"))
    before = snapshot(m5)
    run = HC.cut_plan(PLAN, ["single", "even_nosite"])
    after = snapshot(m5)
    assert set(after) - set(before) == {os.path.join(f, "rgb.jpg") for f in folders.values()}
    assert all(after[p] == before[p] for p in before)                  # nothing else changed
    executable = shutil.which("ffmpeg")
    assert (run["format"], run["plan"], run["plan_sha256"]) == (HC.FORMAT, PLAN, SHA)
    assert (run["sets"], run["keys"], run["frames"]) == (["single", "even_nosite"], list(KEYS), 2)
    assert run["command"] == HC.command(executable) and run["ffmpeg"]["executable"] == executable
    assert run["folders"] == {s: P.posix(m5_paths.m5_folder("encoded", PLAN, s)) for s in ("single", "even_nosite")}
    for (set_name, key), folder in folders.items():
        entry, data = run["cuts"][set_name][key], after[os.path.join(folder, "rgb.jpg")]
        assert entry["sha256"] == sha256(data) and entry["bytes"] == len(data)
        assert entry["planes_sha256"] == sha256(after[os.path.join(folder, "planes.npz")])
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (H, W, 3)
    assert len({run["cuts"][s][k]["sha256"] for s, k in folders}) == 4  # each the cut of its own planes
    assert set(run["code"]) == {"hlg_cut.py", "plan.py", "paths.py", "m5_paths.py"}
    assert set(run["seconds"]) == {"check", "cut", "total"}


@needs_ffmpeg
def test_main_writes_the_run_record_and_log_line(m5, monkeypatch, capsys):
    fake_plan(monkeypatch)
    folders = make_encoded(("varied",))
    assert HC.main(["--plan", PLAN, "--sets", "varied"]) == 0
    records = m5_paths.m5_folder("records", "hlg_cut")
    (name,) = os.listdir(records)
    assert re.fullmatch(rf"{PLAN}_\d{{8}}-\d{{6}}\.json", name)
    run = json.loads(read(os.path.join(records, name)))
    assert run["format"] == HC.FORMAT and run["sets"] == ["varied"] and list(run["cuts"]["varied"]) == list(KEYS)
    assert all(os.path.isfile(os.path.join(f, "rgb.jpg")) for f in folders.values())
    log = read(os.path.join(P.OUT_DIR, "LOG.md")).decode("utf-8")
    assert log.count("\n") == 1 and "hlg_cut.py" in log and name in log and "2 rgb.jpg" in log
    assert "cut 2 rgb.jpg" in capsys.readouterr().out


def test_main_stops_on_a_refusal(m5, monkeypatch):
    fake_plan(monkeypatch)
    monkeypatch.setattr(HC.subprocess, "run", forbid)
    make_encoded(("varied",), keys=KEYS[:1])                           # the second frame was never encoded
    before = snapshot(m5)
    with pytest.raises(SystemExit, match=rf"STOP: varied {KEYS[1]}: no encoded folder"):
        HC.main(["--plan", PLAN, "--sets", "varied"])
    assert snapshot(m5) == before                                       # no rgb.jpg, no run record, no LOG.md line
    for argv in (["--plan", PLAN, "--sets", "plain"], ["--plan", "q7_x"], ["--plan", "../x"]):
        with pytest.raises(SystemExit):
            HC.main(argv)
    assert snapshot(m5) == before


def test_cut_plan_refuses_a_skip_of_an_unknown_draw(m5, monkeypatch):
    fake_plan(monkeypatch)
    with pytest.raises(ValueError, match="c999_d00"):
        HC.cut_plan(PLAN, ("single",), skip_draws=("c999_d00",))
