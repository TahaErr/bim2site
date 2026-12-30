"""M5 Task 3: the HLG chain (hlg_chain.py), which makes an Isaac image travel the way the real Kat 2 and Saha 2
frames travelled: exposure with the key E_KEY, BT.709 to BT.2020 primaries, a clip to [0, 1], the HLG curve of
ITU-R BT.2100, 10-bit limited Y'CbCr 4:2:0 with left chroma siting, the cut to 8-bit full range, a JPEG and the JFIF
(BT.601) decode that cv2.imread applies to the real frames.

The expected values are worked out by hand from the standards (BT.2100's curve and Round, BT.2087's matrix, BT.2020's
weights, the JFIF equations) and written as literals or as the brief's formulas; none comes from hlg_chain itself.
Beyond the brief: CODE_FILES is the module's import closure (Global Constraints), chain's record is plain JSON that
names the chain's settings and assumptions, chain's jpeg holds the bytes that its bgr is decoded from, and input that
the chain cannot carry (a value that is not finite, a float16 overflow, an odd size, a signal outside [0, 1]) is
refused. The JPEG step's limit (review round 1): the JPEG holds the 8-bit planes where their JFIF colour lies inside
0 to 255 and the clipped colour's Y'CbCr where it leaves that range (read back with Pillow without a colour
conversion); jfif_out_of_range marks those pixels and chain's record gives their share.
"""
from __future__ import annotations

import io
import json
import math
from decimal import Decimal

import cv2
import numpy as np
import pytest
from PIL import Image

import hlg_chain as H
from conftest import import_closure

# 10-bit limited codes (Y', Cb, Cr) of signal colours E' = (R', G', B'), worked out with Y' = 0.2627 R' + 0.6780 G' +
# 0.0593 B', Cb = (B' - Y') / 1.8814, Cr = (R' - Y') / 1.4746, Round(876 Y' + 64) and Round(896 C + 512): black,
# white, the six colour bars and two mid colours (none lies near a half)
CODES = {(0.0, 0.0, 0.0): (64, 512, 512), (1.0, 1.0, 1.0): (940, 512, 512), (1.0, 0.0, 0.0): (294, 387, 960),
         (0.0, 1.0, 0.0): (658, 189, 100), (0.0, 0.0, 1.0): (116, 960, 476), (1.0, 1.0, 0.0): (888, 64, 548),
         (0.0, 1.0, 1.0): (710, 637, 64), (1.0, 0.0, 1.0): (346, 835, 924), (0.25, 0.5, 0.75): (457, 655, 391),
         (0.9, 0.6, 0.3): (643, 340, 657)}
# flat patches of 10-bit codes (Y', Cb, Cr) for the JFIF equations: five inside the equations' 0 to 255, and the 100 %
# BT.2020 red, whose green the equations put at -11.3, which libjpeg clips to 0
PATCHES = ((502, 512, 512), (300, 400, 600), (700, 600, 450), (450, 350, 380), (800, 520, 560), (294, 387, 960))
RED_CODES = (294, 387, 960)
# the colours of CODES whose JFIF colour leaves 0 to 255 after the cut, worked out with the brief's 8-bit codes and the
# JFIF equations: the six 100 % colour bars (green of red -11.31, of green 288.21, of blue -21.56, of yellow 276.56,
# of cyan 266.31, of magenta -33.21); black, white and the two mid colours stay inside
OUT_OF_RANGE = {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0)}


def plane_set(y, cb, cr) -> dict:
    """10-bit planes as planes_10bit gives them: uint16 luma (H, W) and chroma (H/2, W/2)."""
    return {"y": np.asarray(y, np.uint16), "cb": np.asarray(cb, np.uint16), "cr": np.asarray(cr, np.uint16)}


def test_oetf_points():
    assert H.hlg_oetf(1 / 12) == 0.5                   # where the two branches meet, exactly
    assert abs(H.hlg_oetf(1.0) - 1.0) <= 1e-6
    assert H.hlg_oetf(0.0) == 0.0
    # one point of each branch by hand: sqrt(3 / 48) = 0.25; a ln(12 E - b) + c at E = 0.25 and 0.5
    got = H.hlg_oetf(np.array([1 / 48, 0.25, 0.5]))
    assert np.abs(got - np.array([0.25, 0.738549268, 0.871643471])).max() <= 1e-9
    x = np.linspace(0.0, 1.0, 1000)
    assert np.abs(H.hlg_inverse(H.hlg_oetf(x)) - x).max() <= 1e-12
    assert H.hlg_inverse(0.5) == 1 / 12                # 0.5 belongs to the square-root branch
    # strictly increasing, also across the joint: 1/12 and the next double above it are on different branches
    grid = np.sort(np.concatenate([np.linspace(0.0, 1.0, 100001), [1 / 12, np.nextafter(1 / 12, 1.0)]]))
    assert np.all(np.diff(H.hlg_oetf(grid)) > 0)


def test_matrix_rows_sum_to_one():
    # summed as the decimals they are written in: rows two and three sum to 0.999999, and binary doubles put row
    # three's sum 2.9e-17 beyond the tolerance
    for row in H.BT709_TO_BT2020:
        assert abs(sum(Decimal(repr(v)) for v in row) - 1) <= Decimal("1e-6"), row
    # grey in, grey out, from below black (clipped to 0) to past the clip (E = 0.265 x 5 = 1.325 at the top)
    levels = np.linspace(-1.0, 5.0, 601)
    sig = H.signal(np.repeat(levels[:, None], 3, axis=1), 1.0)
    assert sig.dtype == np.float64 and sig.shape == (601, 3)
    assert np.abs(sig - sig[:, :1]).max() <= 1e-6
    assert np.all(sig[levels <= 0] == 0.0) and np.all(sig[levels > 0] > 0.0) and abs(sig.max() - 1.0) <= 1e-6
    # BT.2408: the meter's key, an 18 % grey at scale 1, lands at 38 % of the signal: sqrt(3 x 0.0477) = 0.378286
    assert np.abs(H.signal(np.full((1, 3), 0.18), 1.0) - 0.378286).max() <= 1e-6
    # the primaries at E = 1 x RGB (scale 0.18 / 0.0477) come out as the matrix's columns through the curve
    want = np.array([[0.914035070, 0.455292214, 0.221749859],    # linear red: E = (0.627404, 0.069097, 0.016391)
                     [0.792268052, 0.984618562, 0.513515187],    # linear green
                     [0.360470526, 0.184623942, 0.979773355]])   # linear blue
    assert np.abs(H.signal(np.eye(3), 0.18 / 0.0477) - want).max() <= 1e-9


def test_planes_codes():
    for colour, (y, cb, cr) in CODES.items():
        planes = H.planes_10bit(np.full((2, 4, 3), colour))
        assert all(planes[k].dtype == np.uint16 for k in ("y", "cb", "cr"))
        assert planes["y"].shape == (2, 4) and planes["cb"].shape == planes["cr"].shape == (1, 2)
        assert np.all(planes["y"] == y) and np.all(planes["cb"] == cb) and np.all(planes["cr"] == cr), colour
    # 4:2:0 with left siting: a block's chroma is the mean of its two rows at its even column, quantised once
    image = np.zeros((2, 4, 3))
    image[0, 0], image[1, 0] = (1, 0, 0), (0, 0, 1)    # block 0, even column: red over blue
    image[0, 1], image[1, 1] = (0, 1, 0), (1, 0, 1)    # block 0, odd column: green over magenta
    image[0, 2], image[1, 2] = (1, 1, 0), (0, 1, 1)    # block 1, even column: yellow over cyan
    image[0, 3], image[1, 3] = (1, 0, 0), (1, 0, 0)    # block 1, odd column: red over red
    planes = H.planes_10bit(image)
    assert planes["y"].tolist() == [[294, 658, 888, 294], [116, 346, 710, 294]]
    # red over blue: Cb 896 (-0.139630 + 0.5) / 2 + 512 = 673.45 and Cr 717.98; the mean of the codes 387 and 960
    # would round to 674
    assert planes["cb"].tolist() == [[673, 351]] and planes["cr"].tolist() == [[718, 306]]
    image[:, 1] = image[:, 3] = 0.3                    # the odd columns change and the chroma does not
    planes = H.planes_10bit(image)
    assert planes["cb"].tolist() == [[673, 351]] and planes["cr"].tolist() == [[718, 306]]


def test_cut_of_grey_ramp():
    # the range step alone, with BT.2100's Round as in the 10-bit step (a half goes up: luma 210 gives 42.5 and so 43,
    # chroma 64 gives 0.5 and so 1), clipped to 0 to 255 (chroma 960 gives 255.5)
    luma, chroma = [64, 65, 100, 210, 502, 794, 900, 940], [64, 65, 300, 511, 512, 700, 959, 960]
    eight = H.planes_8bit(plane_set([luma * 2] * 2, [chroma], [chroma[::-1]]))
    assert all(eight[k].dtype == np.uint8 for k in ("y", "cb", "cr"))
    assert eight["y"].tolist() == [[0, 0, 10, 43, 128, 213, 243, 255] * 2] * 2
    assert eight["cb"].tolist() == [[1, 1, 68, 128, 128, 182, 255, 255]]
    assert eight["cr"].tolist() == [[255, 255, 182, 128, 128, 68, 1, 1]]
    # a grey ramp over every legal luma code, chroma 512, through the JPEG round trip
    width = 880
    ramp = np.minimum(64 + np.arange(width), 940)
    bgr = H.cut_bgr(plane_set(np.tile(ramp, (16, 1)), np.full((8, width // 2), 512), np.full((8, width // 2), 512)))
    assert bgr.dtype == np.uint8 and bgr.shape == (16, width, 3)
    assert (bgr.max(axis=2).astype(int) - bgr.min(axis=2)).max() <= 1          # B, G and R equal within 1 level
    y8 = np.floor((ramp - 64) * 255 / 876 + 0.5)                               # the brief's y8 of the ramp
    assert np.abs(bgr.astype(int) - y8[None, :, None]).max() <= 1


def test_chain_is_deterministic_and_monotonic():
    rng = np.random.default_rng(20261212)
    rgb = rng.uniform(0.0, 4.0, (32, 48, 3)).astype(np.float16)              # HdrColor is float16
    first, second = H.chain(rgb, 1.3), H.chain(rgb.copy(), 1.3)
    assert first["bgr"].tobytes() == second["bgr"].tobytes() and first["jpeg"] == second["jpeg"]
    assert all(first["planes"][k].tobytes() == second["planes"][k].tobytes() for k in ("y", "cb", "cr"))
    assert first["record"] == second["record"]
    # brighter linear light never gives darker luma: per pixel in the 10-bit luma, for brighter light and for twice
    # the scale
    for brighter in (H.chain(rgb.astype(np.float64) * 1.5 + 0.01, 1.3), H.chain(rgb, 2.6)):
        assert np.all(brighter["planes"]["y"] >= first["planes"]["y"])
    # and in the decoded greys of 64 flat patches of rising light, each patch 16 x 16 (one 4:2:0 block of the JPEG)
    levels = np.repeat(np.linspace(0.0, 4.5, 64), 16)
    bgr = H.chain(np.repeat(np.repeat(levels[None, :, None], 16, axis=0), 3, axis=2), 1.0)["bgr"]
    patches = bgr.astype(int).reshape(16, 64, 16, 3)
    low, high = patches.min(axis=(0, 2, 3)), patches.max(axis=(0, 2, 3))
    assert np.all(high[:-1] <= low[1:]) and low[0] == 0 and high[-1] == 255


def test_jfif_equations():
    for y, cb, cr in PATCHES:
        y8 = math.floor((y - 64) * 255 / 876 + 0.5)
        cb8 = min(math.floor((cb - 512) * 255 / 896 + 128 + 0.5), 255)
        cr8 = min(math.floor((cr - 512) * 255 / 896 + 128 + 0.5), 255)
        rgb = np.array([y8 + 1.402 * (cr8 - 128),
                        y8 - 0.344136 * (cb8 - 128) - 0.714136 * (cr8 - 128),
                        y8 + 1.772 * (cb8 - 128)])
        assert bool(np.all((rgb >= 0) & (rgb <= 255))) == ((y, cb, cr) != RED_CODES)   # only the red leaves 0 to 255
        bgr = H.cut_bgr(plane_set(np.full((16, 16), y), np.full((8, 8), cb), np.full((8, 8), cr)), quality=100)
        assert bgr.shape == (16, 16, 3)
        assert np.abs(bgr[..., ::-1] - np.clip(rgb, 0, 255)).max() <= 1, (y, cb, cr)


# Beyond the brief


def test_code_files_are_the_import_closure():
    assert len(H.CODE_FILES) == len(set(H.CODE_FILES))
    assert set(H.CODE_FILES) == import_closure("hlg_chain.py") == {"hlg_chain.py"}


def test_chain_record_and_jpeg():
    rgb = np.zeros((2, 4, 3))
    rgb[0, 0] = 4.0                                    # E = 0.265 x 4 = 1.06 in every BT.2020 channel: clipped
    rgb[0, 1] = (4.0, 0.0, 0.0)                        # E = (0.665, 0.073, 0.017): not clipped
    out = H.chain(rgb, 1.0)
    assert set(out) == {"bgr", "planes", "jpeg", "record"}
    record = out["record"]
    assert json.loads(json.dumps(record, allow_nan=False)) == record          # plain JSON, as meta.json holds it
    assert record["scale"] == 1.0 and abs(record["gain"] - 0.265) <= 1e-15
    assert record["e_key"] == 0.0477 and record["meter_key"] == 0.18 and record["jpeg_quality"] == 95
    assert record["clipped_share"] == 1 / 8
    text = " ".join(record["assumptions"])
    for phrase in ("BT.709", "HLG curve", "HEVC", "ICC", "BT.2408", "-q:v 2", "0 to 255"):
        assert phrase in text, phrase
    assert out["jpeg"][:2] == b"\xff\xd8"
    assert np.array_equal(cv2.imdecode(np.frombuffer(out["jpeg"], np.uint8), cv2.IMREAD_COLOR), out["bgr"])
    assert np.array_equal(H.cut_bgr(out["planes"]), out["bgr"])


def test_jfif_out_of_range():
    for colour, (y, cb, cr) in CODES.items():
        mask = H.jfif_out_of_range(plane_set(np.full((2, 4), y), np.full((1, 2), cb), np.full((1, 2), cr)))
        assert mask.dtype == bool and mask.shape == (2, 4)
        assert np.all(mask == (colour in OUT_OF_RANGE)), colour
    # per pixel: the 100 % BT.2020 green beside grey 0.5 (codes 502, 512, 512)
    planes = plane_set([[658, 658, 502, 502]] * 2, [[189, 512]], [[100, 512]])
    assert H.jfif_out_of_range(planes).tolist() == [[True, True, False, False]] * 2
    # a pixel's own luma with its block's chroma: chroma codes (326, 443) cut to (75, 108), whose JFIF green is
    # y8 + 32.52; luma 867 cuts to 234 (green 266.52, outside) and 752 to 200 (green 232.52, inside)
    planes = plane_set([[867, 752], [752, 867]], [[326]], [[443]])
    assert H.jfif_out_of_range(planes).tolist() == [[True, False], [False, True]]
    # the edge of the range, after the rounding: luma 64 and 67 cut to 0 and 1, chroma Cr 509 to 127, so red is
    # Round(-1.402) = -1 (outside) and Round(-0.402) = 0 (inside); luma 940, 937 and 933 cut to 255, 254 and 253,
    # chroma Cb 516 to 129, so blue is 257 and 256 (outside) and Round(254.772) = 255 (inside)
    planes = plane_set([[64, 67, 940, 937], [67, 64, 933, 933]], [[512, 516]], [[509, 512]])
    assert H.jfif_out_of_range(planes).tolist() == [[True, False, True, True], [False, True, False, False]]


def test_chain_records_the_out_of_range_share():
    # BT.709 green at scale 1: 4.0 cuts to the 8-bit codes (234, 75, 108), whose JFIF colour (205.96, 266.52, 140.08)
    # leaves 0 to 255; 2.0 cuts to (200, 72, 108), JFIF (171.96, 233.55, 100.77), inside. Each fills two 2 x 2 blocks.
    rgb = np.zeros((2, 4, 3))
    rgb[:, :2, 1] = 4.0
    rgb[:, 2:, 1] = 2.0
    out = H.chain(rgb, 1.0)
    assert out["planes"]["y"].tolist() == [[867, 867, 752, 752]] * 2
    assert H.jfif_out_of_range(out["planes"]).tolist() == [[True, True, False, False]] * 2
    assert out["record"]["jfif_out_of_range_share"] == 0.5
    assert H.chain(np.full((2, 4, 3), 0.18), 1.0)["record"]["jfif_out_of_range_share"] == 0.0


def _stored_ycbcr(data: bytes) -> tuple:
    """(luma (H, W), chroma (H/2, W/2, 2)), uint8, that the JPEG bytes data store, read with Pillow without a colour
    conversion: the luma at full size, the chroma at half size, where libjpeg decodes it at its own resolution with no
    upsampling."""
    with Image.open(io.BytesIO(data)) as image:
        image.draft("YCbCr", image.size)
        assert image.mode == "YCbCr"
        luma = np.asarray(image)[..., 0]
    with Image.open(io.BytesIO(data)) as image:
        image.draft("YCbCr", (image.width // 2, image.height // 2))
        assert image.mode == "YCbCr" and image.size == (luma.shape[1] // 2, luma.shape[0] // 2)
        chroma = np.asarray(image)[..., 1:]
    return luma, chroma


def test_jpeg_holds_the_planes_where_their_colour_is_in_range():
    # a 32 x 32 signal image, its left half a flat colour and its right half grey 0.5 (8-bit codes 128, 128, 128), each
    # half whole JPEG blocks, at quality 100. Where the 8-bit planes' JFIF colour lies inside 0 to 255, the JPEG holds
    # the planes within 1. Where it leaves that range (the 100 % BT.2020 green and red), the JPEG holds the Y'CbCr of
    # the clipped colour, by JFIF's forward equations Y = 0.299 R + 0.587 G + 0.114 B, Cb = -0.168736 R - 0.331264 G +
    # 0.5 B + 128 and Cr = 0.5 R - 0.418688 G - 0.081312 B + 128: green's clipped (9, 255, 10) and red's (245, 0, 3).
    # This is the stated limit of the JPEG step (cv2 writes a JPEG from BGR only).
    eight = {(0.25, 0.5, 0.75): (114, 169, 94), (0.9, 0.6, 0.3): (169, 79, 169), (0.0, 1.0, 0.0): (173, 36, 11),
             (1.0, 0.0, 0.0): (67, 92, 255)}
    clipped = {(0.0, 1.0, 0.0): (153.516, 47.009, 24.921), (1.0, 0.0, 0.0): (73.597, 88.160, 250.256)}
    for colour, planes8 in eight.items():
        image = np.full((32, 32, 3), 0.5)
        image[:, :16] = colour
        luma, chroma = _stored_ycbcr(H.jpeg_bytes(H.planes_10bit(image), 100))
        assert luma.shape == (32, 32) and chroma.shape == (16, 16, 2)
        assert np.abs(luma[:, 16:].astype(int) - 128).max() <= 1 and np.abs(chroma[:, 8:].astype(int) - 128).max() <= 1
        if colour in clipped:
            want = clipped[colour]
            assert np.abs(luma[:, :16] - want[0]).max() <= 1.5 and np.abs(chroma[:, :8] - want[1:]).max() <= 1.5
            assert np.abs(luma[:, :16].astype(int) - planes8[0]).min() > 1, colour      # not the planes' luma
        else:
            assert np.abs(luma[:, :16].astype(int) - planes8[0]).max() <= 1, colour
            assert np.abs(chroma[:, :8].astype(int) - np.array(planes8[1:])).max() <= 1, colour


def _planes(height=2, width=2, dtype=np.uint16) -> dict:
    return {"y": np.full((height, width), 64, dtype), "cb": np.full((height // 2, width // 2), 512, dtype),
            "cr": np.full((height // 2, width // 2), 512, dtype)}


REFUSED = {
    "curve below 0": lambda: H.hlg_oetf(np.array([-0.01, 0.5])),
    "curve above 1": lambda: H.hlg_oetf(1.01),
    "inverse of nan": lambda: H.hlg_inverse(np.array([0.2, np.nan])),
    "inverse above 1": lambda: H.hlg_inverse(1.5),
    "signal of inf": lambda: H.signal(np.array([[0.1, np.inf, 0.2]]), 1.0),
    "signal of nan": lambda: H.signal(np.array([[0.1, np.nan, 0.2]]), 1.0),
    "signal of four channels": lambda: H.signal(np.zeros((2, 2, 4)), 1.0),
    "signal at scale 0": lambda: H.signal(np.zeros((2, 2, 3)), 0.0),
    "signal at scale nan": lambda: H.signal(np.zeros((2, 2, 3)), float("nan")),
    "planes of an odd height": lambda: H.planes_10bit(np.zeros((3, 2, 3))),
    "planes of an odd width": lambda: H.planes_10bit(np.zeros((2, 5, 3))),
    "planes of no pixels": lambda: H.planes_10bit(np.zeros((0, 2, 3))),
    "planes above 1": lambda: H.planes_10bit(np.full((2, 2, 3), 1.2)),
    "planes of nan": lambda: H.planes_10bit(np.full((2, 2, 3), np.nan)),
    "cut of chroma of another size": lambda: H.cut_bgr({**_planes(4, 4), "cb": np.full((1, 2), 512, np.uint16)}),
    "cut of float planes": lambda: H.cut_bgr(_planes(dtype=np.float64)),
    "cut at quality 0": lambda: H.cut_bgr(_planes(), 0),
    "cut at quality 101": lambda: H.cut_bgr(_planes(), 101),
    "chain of a float16 overflow": lambda: H.chain(np.full((2, 2, 3), np.inf, np.float16), 1.0),
    "out-of-range mask of float planes": lambda: H.jfif_out_of_range(_planes(dtype=np.float64)),
    "out-of-range mask of an odd width": lambda: H.jfif_out_of_range(_planes(2, 3)),
}


@pytest.mark.parametrize("case", REFUSED)
def test_bad_input_is_refused(case):
    with pytest.raises(ValueError):
        REFUSED[case]()
