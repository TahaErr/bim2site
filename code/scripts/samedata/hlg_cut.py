"""The ffmpeg cut of the HLG sets (M5 Task 27): each colour frame's rgb.jpg cut by ffmpeg from its planes.npz, as the
real frames were cut.

The real Kat 2 and Saha 2 frames were cut by ffmpeg (scripts/saha2_cut.py running scripts/q7_kat2_extract.py, whose
run_chunk holds the command) from the phone's 10-bit HLG stream to JPEG with -vf "select=...,showinfo" -fps_mode
passthrough -q:v 2 and no colour filter: 10-bit limited range became 8-bit full range, while the HLG transfer and the
BT.2020 primaries and matrix were never converted (design 5.5). On the user's decision of 13 December 2026 ("ffmpeg ile
kes", design 5.12 item 5) the colour frames of M5's HLG sets are cut the same way, by the installed ffmpeg, from the
10-bit limited Y'CbCr 4:2:0 planes that post_m5.py keeps beside each frame: planes.npz holds y (uint16, H x W), cb and
cr (uint16, H/2 x W/2), the codes of hlg_chain.planes_10bit. The module lives in scripts/samedata, since scripts/isaac
admits no subprocess (tests/test_guarded_io.py). The real frames are not cut again.

The command (command()):

    ffmpeg -hide_banner -nostats -noautorotate -f rawvideo -pix_fmt yuv420p10le -s 1920x1080 -color_range tv
        -colorspace bt2020nc -color_primaries bt2020 -color_trc arib-std-b67 -chroma_sample_location left -i pipe:0
        -vf showinfo -fps_mode passthrough -q:v 2 -f image2pipe -c:v mjpeg pipe:1

The input is one raw yuv420p10le frame of the phone's 1920 x 1080 on stdin (pack: the Y plane, then Cb, then Cr, row
by row, little-endian 16-bit words), tagged as the phone's stream is in the real cut's logs (RAW_INPUT): limited range,
the BT.2020 non-constant-luminance matrix, the BT.2020 primaries, HLG (arib-std-b67) and left chroma siting. The
encoding is the real cut's (ENCODING): its showinfo filter without the select filter, which chose the frames of a 1/3 s
grid from a video, then -fps_mode passthrough and -q:v 2, with no colour filter and no output pixel format, so that
ffmpeg's own converter makes the 8-bit full-range 4:2:0 JPEG as it made the real frames. The output is the pipe form of
the real cut's image2 muxer with the mjpeg encoder that its .jpg file name chose (OUTPUT); this module reads it from
stdout and writes it as a new file. The real cut's -y, -copyts, -ss and -t are left out: ffmpeg writes no file here,
and one raw frame is neither sought nor timed. The pipes change no byte: the JPEG equals the one that the real cutter's
own command writes from the same frame given as a raw file (tests/test_hlg_cut.py, test_ffmpeg_round_trip).

Before a JPEG is written, cut checks ffmpeg's messages and output: exit code 0; one frame through showinfo (the real
cut's pattern, SHOWINFO_FRAME), whose plane checksums are the planes' Adler-32 sums (from 0, as showinfo computes
them), so that ffmpeg read exactly these planes; showinfo's format yuv420p10le, size 1920x1080 and siting left
(FRAME_FIELDS) and its colour tags tv, bt2020nc, bt2020 and arib-std-b67 (TAGS); the output stream "Video: mjpeg,
yuv420p(pc, bt2020nc/bt2020/arib-std-b67" (OUTPUT_STREAM), 8-bit full range with the tags passed on, as the real
cut's logs give it; and a JPEG that cv2 decodes into BGR of (1080, 1920, 3). A failed check raises RuntimeError, and
nothing is written.

Interface:
    FORMAT, SIZE, PLANES, MAX_CODE, HLG_SETS, FFMPEG, GLOBAL_OPTIONS, RAW_INPUT, ENCODING, OUTPUT, SHOWINFO_FRAME,
    FRAME_FIELDS, TAGS, OUTPUT_STREAM, CUT_FIELDS, RECORDS
    command(executable="ffmpeg") -> list: the cut's command.
    pack(planes) -> bytes: one raw yuv420p10le frame of 10-bit planes {"y", "cb", "cr"} of any even size.
    read_planes(planes_npz) -> (planes, bytes): a planes.npz of the phone's 1920 x 1080, with the file's bytes.
    find_ffmpeg() -> str; ffmpeg_version(executable) -> {"executable", "version", "banner"}.
    check_log(log, planes) -> {"checksums", "showinfo", "streams"}; check_jpeg(data) -> None.
    cut(planes_npz, out_jpg) -> dict: the cut of one frame into the new file out_jpg: {"planes", "planes_sha256",
        "out", "sha256" (the JPEG's), "bytes", "command", "ffmpeg", "checksums", "showinfo", "streams", "seconds"}.
    read_plan(name) -> (plan, sha256); check_sets(sets) -> tuple.
    cut_plan(plan, sets) -> dict: the cut of every frame of the plan in each HLG set given; the run record (FORMAT).
    code_hashes() -> dict; versions() -> dict; main(argv) -> int:

    PYTHONIOENCODING=utf-8 python -B scripts/samedata/hlg_cut.py --plan <name> [--sets varied single ...]

cut_plan reads the plan (read_plan) and, before anything is written, checks the encoded folder
m5_paths.m5_folder("encoded", plan, set, key) of every frame in every set given (the sets in the order given, the
frames in the plan's order): the folder exists; it is finished (meta.json, which post_m5.py writes last); its meta.json
names the plan's sha256 (plan_sha256), the set and the key, and its record of files holds no rgb.jpg (an encoder's
JPEG, as post_m5.py wrote one before Task 26, refused as such even when the file lies beside it); the folder holds no
rgb.jpg (FileExistsError with the rename instruction: outputs are never overwritten); and planes.npz reads with
read_planes and has the sha256 that meta.json records for it. Any other refusal is a ValueError naming the set and the
key. ffmpeg is then found on PATH (FileNotFoundError otherwise), and each frame is cut into its folder's rgb.jpg; a
failure there is a RuntimeError naming the set, the key and the rgb.jpg written before it. main writes the run record
as m5_folder("records", RECORDS)/<plan>_<YYYYmmdd-HHMMSS>.json, appends a LOG.md line through paths.log_line, prints
the count and returns 0, and ends with SystemExit naming a refusal.

The module reads and writes only in M5's places, paths.OUT_DIR/m5 and paths.ISX_OUT/m5 (read at call time;
PermissionError elsewhere), and LOG.md through paths.log_line. Reads pass paths.check_allowed (paths.read_bytes, but for
the sha256 of this file and plan.py, read directly), writes pass paths.check_writable (paths.write_new, which never
overwrites, and paths.make_folder), and nothing is deleted. It imports paths and m5_paths from scripts/isaac, plan from
scripts/samedata, numpy and cv2, and it runs ffmpeg through subprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zlib

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ISAAC_DIR = os.path.join(os.path.dirname(_HERE), "isaac")
for _folder in (_HERE, ISAAC_DIR):
    if _folder not in sys.path:
        sys.path.append(_folder)

import m5_paths  # noqa: E402  (M5's places and records)
import paths  # noqa: E402  (the read and write guards, the file helpers and LOG.md)
import plan as plan_module  # noqa: E402  (scripts/samedata/plan.py, the one reader of plans)

FORMAT = "m5-hlg-cut/1"                        # cut_plan's run record
SIZE = (1920, 1080)                            # the phone's frames, width x height, as M5 renders them
PLANES = ("y", "cb", "cr")                     # planes.npz's arrays (post_m5.py, from hlg_chain.planes_10bit)
MAX_CODE = 1023                                # the largest 10-bit code
# the colour sets of M5 that take the HLG chain (design 5.12); the plain set's colour is encode.post_rgb's rgb.png
HLG_SETS = ("varied", "single", "even", "varied_nosite", "single_nosite", "even_nosite")
FFMPEG = "ffmpeg"                              # found on PATH, as the real cut and the M5 HLG check found it
GLOBAL_OPTIONS = ("-hide_banner", "-nostats")  # the real cut's, which shape only ffmpeg's messages
# the phone's stream as the real cut's logs give it: one raw 10-bit 4:2:0 frame, limited range, BT.2020 matrix and
# primaries, HLG and left chroma siting
RAW_INPUT = ("-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{SIZE[0]}x{SIZE[1]}", "-color_range", "tv",
             "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
             "-chroma_sample_location", "left")
ENCODING = ("-vf", "showinfo", "-fps_mode", "passthrough", "-q:v", "2")   # the real cut's, without its select filter
OUTPUT = ("-f", "image2pipe", "-c:v", "mjpeg", "pipe:1")  # the image2 muxer's pipe form, with its .jpg's encoder
SHOWINFO_FRAME = re.compile(r"Parsed_showinfo.*?n:\s*\d+.*?pts_time:\s*([-\d.]+)")    # the real cut's pattern
FRAME_FIELDS = {"fmt": "yuv420p10le", "cl": "left", "s": f"{SIZE[0]}x{SIZE[1]}"}     # showinfo's view of the input
TAGS = {"color_range": "tv", "color_space": "bt2020nc", "color_primaries": "bt2020", "color_trc": "arib-std-b67"}
OUTPUT_STREAM = "Video: mjpeg, yuv420p(pc, bt2020nc/bt2020/arib-std-b67"   # 8-bit full range, the tags passed on
# what cut_plan's run record keeps of each cut beside the run's command and ffmpeg, which every cut shares
CUT_FIELDS = ("planes_sha256", "sha256", "bytes", "checksums", "showinfo", "streams", "seconds")
RECORDS = "hlg_cut"                            # main's run records: m5_paths.m5_folder("records", RECORDS)
_VERSIONS: dict = {}                           # {executable: the banner line of its -version}, once per process


# ------------------------------------------------------------------------------------------------ the frame

def command(executable: str = FFMPEG) -> list:
    """The cut's command with ffmpeg at executable: GLOBAL_OPTIONS, the real cut's -noautorotate, RAW_INPUT, the
    input pipe:0 (stdin), ENCODING and OUTPUT, to pipe:1 (stdout)."""
    return [executable, *GLOBAL_OPTIONS, "-noautorotate", *RAW_INPUT, "-i", "pipe:0", *ENCODING, *OUTPUT]


def _codes(planes) -> list:
    """[y, cb, cr] of planes as arrays; ValueError unless planes holds the three, as integer codes from 0 to MAX_CODE
    of shapes (H, W), (H/2, W/2) and (H/2, W/2) with H and W even and above 0."""
    missing = [k for k in PLANES if k not in planes]
    if missing:
        raise ValueError(f"the planes lack {paths.joined(missing)}")
    arrays = [np.asarray(planes[k]) for k in PLANES]
    y = arrays[0]
    if not all(np.issubdtype(a.dtype, np.integer) for a in arrays):
        raise ValueError(f"the planes must hold integer codes; their types are {[str(a.dtype) for a in arrays]}")
    half = (y.shape[0] // 2, y.shape[1] // 2) if y.ndim == 2 else None
    if half is None or 0 in y.shape or y.shape[0] % 2 or y.shape[1] % 2 or any(a.shape != half for a in arrays[1:]):
        raise ValueError(f"4:2:0 planes need luma of shape (H, W) with H and W even and above 0 and chroma of shape "
                         f"(H/2, W/2); their shapes are {[a.shape for a in arrays]}")
    if any(int(a.min()) < 0 or int(a.max()) > MAX_CODE for a in arrays):
        raise ValueError(f"10-bit codes must lie within 0 to {MAX_CODE}")
    return arrays


def pack(planes) -> bytes:
    """One raw yuv420p10le frame of the 10-bit planes {"y", "cb", "cr"}: the Y plane, then Cb (U), then Cr (V), row by
    row, each code a little-endian 16-bit word, 3 W H bytes in all. ValueError for planes that are not integer codes
    from 0 to 1023 of 4:2:0 shapes (_codes)."""
    return b"".join(a.astype("<u2").tobytes() for a in _codes(planes))


def _adler(planes) -> tuple:
    """([the Adler-32 sum from 0 of each plane's bytes as pack writes them], the frame's sum over the three in turn):
    the checksums that ffmpeg's showinfo gives of the frame that it reads."""
    sums, total = [], 0
    for a in _codes(planes):
        data = a.astype("<u2").tobytes()
        sums.append(zlib.adler32(data, 0))
        total = zlib.adler32(data, total)
    return sums, total


def _m5_place(path: str, what: str) -> str:
    """path made absolute when it lies in one of M5's places, paths.OUT_DIR/m5 and paths.ISX_OUT/m5 (read at call
    time); PermissionError naming what otherwise."""
    full = os.path.abspath(path)
    form = full.replace("\\", "/").lower()
    roots = [os.path.abspath(os.path.join(top, m5_paths.M5)) for top in (paths.OUT_DIR, paths.ISX_OUT)]
    if any(form.startswith(root.replace("\\", "/").lower() + "/") for root in roots):
        return full
    raise PermissionError(f"{what} {paths.posix(full)} lies outside M5's places "
                          f"({paths.joined([paths.posix(r) for r in roots])}); the cut reads and writes only there")


def read_planes(planes_npz: str) -> tuple:
    """(planes {"y", "cb", "cr"}, the file's bytes) of the planes.npz at planes_npz, which must lie in M5's places
    (PermissionError otherwise), read once through paths.read_bytes and decoded without pickles (paths.decode_npz).
    ValueError naming the file unless it holds exactly the arrays y, cb and cr, codes that pack takes, of the phone's
    1920 x 1080."""
    path = _m5_place(planes_npz, "planes.npz")
    name = paths.posix(path)
    data = paths.read_bytes(path)
    arrays = paths.decode_npz(data, name)
    if sorted(arrays) != sorted(PLANES):
        held = paths.joined(sorted(arrays)) if arrays else "none"
        raise ValueError(f"{name} holds the arrays {held}, not exactly y, cb and cr")
    try:
        y = _codes(arrays)[0]
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from None
    if y.shape != (SIZE[1], SIZE[0]):
        raise ValueError(f"{name}: the planes are of {y.shape[1]} x {y.shape[0]} pixels, not the phone's {SIZE[0]} x "
                         f"{SIZE[1]}")
    return {k: arrays[k] for k in PLANES}, data


# ------------------------------------------------------------------------------------------------ ffmpeg

def find_ffmpeg() -> str:
    """The path of ffmpeg on PATH (shutil.which of FFMPEG); FileNotFoundError when there is none."""
    executable = shutil.which(FFMPEG)
    if executable is None:
        raise FileNotFoundError(f"no {FFMPEG} on PATH; the cut runs the installed ffmpeg, as the real cut did")
    return executable


def ffmpeg_version(executable: str) -> dict:
    """{"executable", "version" (the banner's third word, such as 8.1.2-full_build-www.gyan.dev), "banner" (the first
    line of `executable -version`, which begins 'ffmpeg version ')}; -version runs once per executable and process.
    RuntimeError when it fails or gives no such line."""
    if executable not in _VERSIONS:
        done = subprocess.run([executable, "-version"], capture_output=True)
        text = done.stdout.decode("utf-8", "replace").strip()
        first = text.splitlines()[0].strip() if text else ""
        if done.returncode != 0 or not first.startswith("ffmpeg version "):
            raise RuntimeError(f"{executable} -version gave no banner line ('ffmpeg version ...'): {first!r}")
        _VERSIONS[executable] = first
    banner = _VERSIONS[executable]
    return {"executable": executable, "version": banner.split()[2], "banner": banner}


def _message(line: str) -> str:
    """line without the '[name @ address] ' that ffmpeg puts before a filter's message, stripped."""
    return line.split("] ", 1)[1].strip() if line.startswith("[") and "] " in line else line.strip()


def _stream_lines(log: str) -> dict:
    """{"input", "mapping", "output"}: the first video stream line under 'Input #', the first line under 'Stream
    mapping:' and the first video stream line under 'Output #' of ffmpeg's messages, stripped; RuntimeError naming
    the lines that are missing."""
    found, section = {}, None
    for raw in log.splitlines():
        line = raw.strip()
        if raw.startswith("Input #"):
            section = "input"
        elif raw.startswith("Output #"):
            section = "output"
        elif raw.startswith("Stream mapping:"):
            section = "mapping"
        elif section and section not in found and line.startswith("Stream #"):
            if section == "mapping" or " Video: " in line:
                found[section] = line
    missing = [k for k in ("input", "mapping", "output") if k not in found]
    if missing:
        raise RuntimeError(f"ffmpeg's messages hold no {paths.joined(missing)} stream line")
    return {k: found[k] for k in ("input", "mapping", "output")}


def check_log(log: str, planes) -> dict:
    """ffmpeg's messages log of a cut of planes, checked: one frame line of showinfo (SHOWINFO_FRAME) with FRAME_FIELDS
    and the planes' checksums (_adler), one colour line with TAGS, and an output stream line holding OUTPUT_STREAM.
    Returns {"checksums": {"planes": [three hex sums], "frame": hex sum}, "showinfo": [the frame line, the colour
    line] without their filter tags, "streams": _stream_lines}; RuntimeError naming the first difference."""
    lines = log.splitlines()
    frames = [line for line in lines if SHOWINFO_FRAME.search(line)]
    if len(frames) != 1:
        raise RuntimeError(f"ffmpeg's showinfo logged {len(frames)} frames, not one")
    frame = _message(frames[0])
    fields = dict(re.findall(r"(?:^|\s)(fmt|cl|s|checksum):(\S+)", frame))
    for name, want in FRAME_FIELDS.items():
        if fields.get(name) != want:
            raise RuntimeError(f"ffmpeg's showinfo gives {name} {fields.get(name)!r}, not {want!r}")
    sums, total = _adler(planes)
    want = {"planes": [f"{s:08X}" for s in sums], "frame": f"{total:08X}"}
    plane_sums = re.search(r"plane_checksum:\[([0-9A-Fa-f ]+)\]", frame)
    got = {"planes": plane_sums.group(1).upper().split() if plane_sums else None,
           "frame": fields.get("checksum", "").upper() or None}
    if got != want:
        raise RuntimeError(f"ffmpeg's showinfo checksums {got} are not these planes' {want}: ffmpeg did not read the "
                           "planes given")
    colours = [_message(line) for line in lines if "Parsed_showinfo" in line and "color_range:" in line]
    if len(colours) != 1:
        raise RuntimeError(f"ffmpeg's showinfo logged {len(colours)} colour lines, not one")
    tags = dict(re.findall(r"(color_range|color_space|color_primaries|color_trc):(\S+)", colours[0]))
    for name, tag in TAGS.items():
        if tags.get(name) != tag:
            raise RuntimeError(f"ffmpeg's showinfo gives {name} {tags.get(name)!r}, not {tag!r}")
    streams = _stream_lines(log)
    if OUTPUT_STREAM not in streams["output"]:
        raise RuntimeError(f"ffmpeg's output stream is {streams['output']!r}, without {OUTPUT_STREAM!r} (8-bit full "
                           "range, the tags passed on)")
    return {"checksums": want, "showinfo": [frame, colours[0]], "streams": streams}


def check_jpeg(data: bytes) -> None:
    """RuntimeError unless data is a JPEG (start and end of image markers) that cv2 decodes, as cv2.imread reads the
    real frames, into BGR of the phone's (1080, 1920, 3)."""
    if data[:2] != b"\xff\xd8" or data[-2:] != b"\xff\xd9":
        raise RuntimeError(f"ffmpeg's output is not a JPEG: {len(data)} bytes without the start and end of image "
                           "markers")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    shape = None if image is None else image.shape
    if shape != (SIZE[1], SIZE[0], 3):
        raise RuntimeError(f"ffmpeg's JPEG decodes to {shape}, not {(SIZE[1], SIZE[0], 3)}")


def cut(planes_npz: str, out_jpg: str) -> dict:
    """The cut of one frame: the planes of planes_npz (read_planes) packed on ffmpeg's stdin, ffmpeg's JPEG checked
    (check_log, check_jpeg) and written as the new file out_jpg (paths.write_new). Returns {"planes", "out" (both
    absolute, forward slashes), "planes_sha256", "sha256" and "bytes" (the JPEG's), "command", "ffmpeg"
    (ffmpeg_version), "checksums", "showinfo", "streams" (check_log) and "seconds" (ffmpeg's run)}. Both paths must
    lie in M5's places (PermissionError); FileExistsError with the rename instruction, before anything is read, when
    out_jpg exists (never overwritten); FileNotFoundError without its folder or without ffmpeg on PATH; ValueError
    for planes that read_planes refuses; RuntimeError when ffmpeg fails or a check does. Nothing is written then."""
    out = paths.check_writable(_m5_place(out_jpg, "the cut's JPEG"))
    shown = paths.posix(out)
    if os.path.lexists(out):
        raise FileExistsError(f"{shown} exists; outputs are never overwritten: {paths.rename_text(shown)}")
    if not os.path.isdir(os.path.dirname(out)):
        raise FileNotFoundError(f"no folder {paths.posix(os.path.dirname(out))} for {os.path.basename(out)}")
    planes, data = read_planes(planes_npz)
    raw = pack(planes)
    executable = find_ffmpeg()
    version = ffmpeg_version(executable)
    cmd = command(executable)
    began = time.time()
    done = subprocess.run(cmd, input=raw, capture_output=True)
    seconds = time.time() - began
    log = done.stderr.decode("utf-8", "replace")
    source = paths.posix(planes_npz)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {source} (exit {done.returncode}): {log.strip()[-1500:]}")
    checked = check_log(log, planes)
    check_jpeg(done.stdout)
    paths.write_new(out, done.stdout)
    return {"planes": source, "planes_sha256": paths.sha256(data), "out": shown, "sha256": paths.sha256(done.stdout),
            "bytes": len(done.stdout), "command": cmd, "ffmpeg": version, **checked, "seconds": round(seconds, 3)}


# ------------------------------------------------------------------------------------------------ a plan

def read_plan(name: str) -> tuple:
    """(the plan name, the sha256 of its file's bytes), read by scripts/samedata's plan.read_plan (its guard admits only
    the plans folder; it checks the .sha256 file, the bytes' form and check_plan), as m5_stages.read_plan reads it.
    ValueError for a name that is not plain."""
    if not paths.is_plain(name):
        raise ValueError(f"{name!r} is not a plain plan name")
    content = plan_module.read_plan(name)
    return content, plan_module.sha256(plan_module.plan_bytes(content))  # read_plan found these bytes the file's


def check_sets(sets) -> tuple:
    """sets as a tuple when it is a selection of HLG_SETS, at least one and none twice; ValueError otherwise (the plain
    set's colour is encode.post_rgb's rgb.png, which no cut makes)."""
    if isinstance(sets, str) or not sets:
        raise ValueError(f"the sets are a list of HLG sets ({paths.joined(list(HLG_SETS))}), not {sets!r}")
    sets = tuple(sets)
    other = [s for s in sets if s not in HLG_SETS]
    if other:
        raise ValueError(f"{paths.joined([repr(s) for s in other])}: not among the HLG sets "
                         f"{paths.joined(list(HLG_SETS))} (the plain set's colour is rgb.png, not a cut)")
    twice = sorted({s for s in sets if sets.count(s) > 1})
    if twice:
        raise ValueError(f"the sets name {paths.joined(twice)} twice")
    return sets


def _check_folder(plan: str, sha: str, set_name: str, key: str) -> str:
    """The sha256 of the planes.npz in the encoded folder of frame key in set_name once the folder passes cut_plan's
    checks, in the module docstring's order: FileExistsError for an rgb.jpg in a folder whose meta.json records none,
    a ValueError naming the set and the key for the other refusals."""
    where = f"{set_name} {key}"
    folder = m5_paths.m5_folder("encoded", plan, set_name, key)
    if not os.path.isdir(folder):
        raise ValueError(f"{where}: no encoded folder {paths.posix(folder)}; post_m5.py encodes it first")
    meta_path, planes_path = os.path.join(folder, "meta.json"), os.path.join(folder, "planes.npz")
    if not os.path.isfile(meta_path):
        raise ValueError(f"{where}: {paths.posix(folder)} holds no meta.json, which post_m5.py writes last: an "
                         "unfinished folder")
    try:
        meta = paths.read_json(meta_path)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{where}: meta.json is not a JSON object")
    for field, want in (("plan_sha256", sha), ("set", set_name), ("key", key)):
        if meta.get(field) != want:
            raise ValueError(f"{where}: meta.json names the {field} {meta.get(field)!r}, not {want!r}")
    files = meta.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{where}: meta.json holds no record of its files")
    if "rgb.jpg" in files:
        raise ValueError(f"{where}: meta.json records an rgb.jpg, the encoder's JPEG (post_m5.py before Task 26); "
                         "the cut makes only an rgb.jpg that the encoder left to it, so the set is encoded again "
                         "after its folder is renamed")
    rgb = paths.posix(os.path.join(folder, "rgb.jpg"))
    if os.path.lexists(rgb):
        raise FileExistsError(f"{where}: {rgb} exists; outputs are never overwritten: {paths.rename_text(rgb)}")
    if not os.path.isfile(planes_path):
        raise ValueError(f"{where}: {paths.posix(folder)} holds no planes.npz")
    try:
        _, data = read_planes(planes_path)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    digest = paths.sha256(data)
    if files.get("planes.npz") != digest:
        raise ValueError(f"{where}: planes.npz has the sha256 {digest}, while meta.json records "
                         f"{files.get('planes.npz')!r}")
    return digest


def cut_plan(plan: str, sets, skip_draws=()) -> dict:
    """The cut of every frame of the plan plan in each HLG set of sets into its encoded folder's new rgb.jpg (module
    docstring), every folder checked before anything is written. Returns the run record: {"format", "plan",
    "plan_sha256", "sets", "frames", "keys", "folders" ({set: its encoded folder}), "command", "ffmpeg", "input",
    "output", "cuts" ({set: {key: the cut's CUT_FIELDS}}), "code", "versions", "seconds" ({"check", "cut",
    "total"})}. ValueError for sets that check_sets refuses and for a folder's refusal, FileExistsError for an rgb.jpg
    that exists and FileNotFoundError without ffmpeg, all before anything is written; RuntimeError naming the set, the
    key and the rgb.jpg written before it when a cut fails. skip_draws: draws whose frames are left out
    (m5_paths.without_draws; the record's "skipped_draws" and "skipped_frames"), the user's decision of 17
    Dec 2026."""
    began = time.time()
    sets = check_sets(sets)
    content, sha = read_plan(plan)
    content, skipped = m5_paths.without_draws(content, skip_draws)
    keys = [frame["key"] for frame in content["frames"]]
    planes_sha = {(set_name, key): _check_folder(plan, sha, set_name, key) for set_name in sets for key in keys}
    executable = find_ffmpeg()
    version = ffmpeg_version(executable)
    checked = time.time()
    cuts: dict = {set_name: {} for set_name in sets}
    written: list = []
    for set_name in sets:
        for key in keys:
            folder = m5_paths.m5_folder("encoded", plan, set_name, key)
            try:
                record = cut(os.path.join(folder, "planes.npz"), os.path.join(folder, "rgb.jpg"))
                if record["planes_sha256"] != planes_sha[set_name, key]:
                    raise RuntimeError(f"planes.npz changed after the check; its rgb.jpg, {record['out']}, was cut "
                                       "from bytes that meta.json does not record")
            except Exception as e:
                before = (f"{len(written)} rgb.jpg written before it, the last {written[-1]}" if written else
                          "no rgb.jpg written before it")
                raise RuntimeError(f"{set_name} {key}: {e} ({before})") from e
            cuts[set_name][key] = {name: record[name] for name in CUT_FIELDS}
            written.append(record["out"])
    done = time.time()
    return {"format": FORMAT, "plan": plan, "plan_sha256": sha, "sets": list(sets), "frames": len(keys), "keys": keys,
            "skipped_draws": list(skip_draws), "skipped_frames": skipped,
            "folders": {set_name: paths.posix(m5_paths.m5_folder("encoded", plan, set_name)) for set_name in sets},
            "command": command(executable), "ffmpeg": version,
            "input": "each frame's planes.npz as one raw yuv420p10le frame (pack) on ffmpeg's stdin",
            "output": "ffmpeg's stdout, checked and written as the frame's new rgb.jpg",
            "cuts": cuts, "code": code_hashes(), "versions": versions(),
            "seconds": {"check": round(checked - began, 3), "cut": round(done - checked, 3),
                        "total": round(done - began, 3)}}


def code_hashes() -> dict:
    """{file: sha256} of this module and plan.py (in scripts/samedata, outside the read guard's places, read directly)
    and of the scripts/isaac modules that it imports, paths.py and m5_paths.py (read through paths.read_bytes)."""
    out = {}
    for name in ("hlg_cut.py", "plan.py"):
        with open(os.path.join(_HERE, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    for name in ("paths.py", "m5_paths.py"):
        out[name] = paths.sha256(paths.read_bytes(os.path.join(ISAAC_DIR, name)))
    return out


def versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}


# ------------------------------------------------------------------------------------------------ the command line

def _name(text: str) -> str:
    """--plan: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _record_path(folder: str, stem: str) -> str:
    """folder/<stem>.json, or folder/<stem>-<n>.json with the first n from 1 whose file does not exist yet."""
    path, n = os.path.join(folder, stem + ".json"), 0
    while os.path.lexists(path):
        n += 1
        path = os.path.join(folder, f"{stem}-{n}.json")
    return path


def main(argv: list[str] | None = None) -> int:
    """Cut --plan's frames in --sets (default: all of HLG_SETS) with cut_plan, write the run record into
    m5_folder("records", RECORDS), append a LOG.md line and print the count; SystemExit naming a refusal."""
    parser = argparse.ArgumentParser(description="Cut each frame's rgb.jpg of a plan's HLG sets from its planes.npz "
                                                 "with ffmpeg, as the real frames were cut (hlg_cut.py, M5 Task 27).")
    parser.add_argument("--plan", required=True, type=_name, help="a plan of work/out/samedata/plans")
    parser.add_argument("--sets", nargs="+", choices=HLG_SETS, default=list(HLG_SETS),
                        help="the HLG sets to cut (default: all six)")
    parser.add_argument("--skip-draws", nargs="+", type=_name, default=[],
                        help="draws whose frames are left out (the run record names them and their frames)")
    args = parser.parse_args(argv)
    try:
        run = cut_plan(args.plan, args.sets, args.skip_draws)
    except (ValueError, OSError, RuntimeError) as e:
        raise SystemExit(f"STOP: {e}") from None
    folder = paths.make_folder(m5_paths.m5_folder("records", RECORDS))
    path = _record_path(folder, f"{args.plan}_{time.strftime('%Y%m%d-%H%M%S')}")
    paths.write_new(path, m5_paths.record_bytes(run))
    count = run["frames"] * len(run["sets"])
    paths.log_line(f"The M5 HLG cut (scripts/samedata/hlg_cut.py, Task 27) cut {count} rgb.jpg of plan {args.plan} in "
                   f"the sets {paths.joined(run['sets'])} ({run['frames']} frames each) from their planes.npz with "
                   f"ffmpeg {run['ffmpeg']['version']} (the real cut's -vf showinfo -fps_mode passthrough -q:v 2, no "
                   f"colour filter) into {paths.posix(m5_paths.m5_folder('encoded', args.plan))}/<set>/<key>/; run "
                   f"record {paths.shown(path)}.")
    print(f"cut {count} rgb.jpg of plan {args.plan} in {paths.joined(run['sets'])} with ffmpeg "
          f"{run['ffmpeg']['version']} in {run['seconds']['total']:.1f} s; run record {paths.posix(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
