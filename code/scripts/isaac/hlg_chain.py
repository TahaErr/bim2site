"""The HLG chain (M5 Task 3): an Isaac image made to travel the way the real Kat 2 and Saha 2 frames travelled.

The phone (Galaxy S25) records 10-bit HEVC with the HLG transfer and the BT.2020 primaries and matrix, limited range,
4:2:0 with left chroma siting. scripts/saha2_cut.py cut the frames with ffmpeg (q7_kat2_extract.run_chunk) to JPEG at
-q:v 2 without any colour filter: 10-bit limited range became 8-bit full range, while the HLG transfer and the BT.2020
primaries and matrix were never converted. The frames are read with cv2.imread, which applies the JFIF (BT.601)
equations. This module makes an image of linear light in BT.709 primaries travel the same way, in numpy and
deterministically (design 5.5):

1. Exposure: E = g s RGB, with s the scale of the S25 meter and g = GAIN = E_KEY / METER_KEY. E_KEY 0.0477 puts the
   meter's key, a grey of METER_KEY 0.18, at 38 % of the HLG signal, where ITU-R BT.2408 puts an 18 % grey card.
2. Primaries: linear BT.709 to linear BT.2020 by BT709_TO_BT2020 (ITU-R BT.2087), then a clip to [0, 1].
3. The HLG curve of ITU-R BT.2100: E' = sqrt(3 E) up to E = 1/12, else a ln(12 E - b) + c (HLG_A, HLG_B, HLG_C).
4. Y'CbCr with the BT.2020 non-constant-luminance weights: Y' = KR R' + KG G' + KB B', Cb = (B' - Y') / CB_DIV and
   Cr = (R' - Y') / CR_DIV; 10-bit limited range, Round(876 Y' + 64) and Round(896 C + 512) with BT.2100's Round,
   Sign(x) Floor(|x| + 0.5); 4:2:0 with left siting: a chroma sample is the mean of the two rows of its 2 x 2 block at
   the block's even (left) column, quantised once.
5. The cut: 10-bit limited to 8-bit full range without a transfer or primary conversion, y8 = Round((y - 64) 255 /
   876) and c8 = Round((c - 512) 255 / 896 + 128), clipped to 0 to 255; a JPEG at JPEG_QUALITY; the JFIF equations
   R = Y + 1.402 (Cr - 128), G = Y - 0.344136 (Cb - 128) - 0.714136 (Cr - 128), B = Y + 1.772 (Cb - 128) decode it
   into 8-bit BGR, as cv2.imread decodes the real frames. cv2 writes a JPEG from BGR only, so the 8-bit planes become
   BGR by those equations (each chroma sample over its 2 x 2 block, rounded and clipped to 0 to 255 as libjpeg clips),
   which cv2.imencode turns back into Y'CbCr 4:2:0: the JPEG holds the planes up to rounding, and the clipped colour
   where the equations leave 0 to 255. cv2.imdecode then decodes it as cv2.imread would.

That clip is the JPEG step's stated limit (ASSUMPTIONS). ffmpeg's JPEG of the real frames holds the planes themselves,
so where the equations leave 0 to 255 (bright saturated colours, such as the 100 % BT.2020 primaries and secondaries)
a flat region decodes to the same clipped colour, while the pixels whose 4:2:0 chroma upsampling reaches across its
edge decode differently (up to 25 levels in green beside a 100 % BT.2020 green next to grey). jfif_out_of_range marks
the pixels whose JFIF colour leaves 0 to 255, and the record gives their share. A Pillow JPEG written from Y'CbCr
would avoid the clip but would not hold the planes either in the project environment: its Pillow uses IJG libjpeg 9,
which downsamples the chroma in the DCT domain (a 16 x 16 DCT kept to 8 x 8) instead of keeping the 4:2:0 samples.

The rounded constants put the curve's log branch 4.7e-10 above 0.5 at E = 1/12, so hlg_oetf steps up by that much
there and stays increasing; hlg_inverse undoes each branch (v up to 0.5 is the square-root branch).

Interface:
    BT709_TO_BT2020, HLG_A, HLG_B, HLG_C, E_KEY, METER_KEY, GAIN, KR, KG, KB, CB_DIV, CR_DIV, JPEG_QUALITY,
    ASSUMPTIONS (recorded with every frame), CODE_FILES
    hlg_oetf(e) -> ndarray: E' of linear light E in [0, 1] (BT.2100's HLG curve), float64.
    hlg_inverse(v) -> ndarray: E of a signal v in [0, 1], the inverse of each branch, float64.
    signal(rgb_linear709, scale) -> ndarray: E' in [0, 1] (BT.2020, float64, the input's shape (..., 3)) of linear
        BT.709 light at the meter's scale: steps 1 to 3.
    planes_10bit(signal_rgb) -> {"y": uint16 (H, W), "cb", "cr": uint16 (H/2, W/2)}: step 4.
    planes_8bit(planes) -> {"y": uint8 (H, W), "cb", "cr": uint8 (H/2, W/2)}: the range step of the cut.
    jpeg_bytes(planes, quality=JPEG_QUALITY) -> bytes: the cut's JPEG of the 10-bit planes.
    jfif_out_of_range(planes) -> bool (H, W): True where the JFIF colour of the cut's 8-bit planes leaves 0 to 255, so
        that the JPEG holds the clipped colour there (the JPEG step's limit).
    cut_bgr(planes, quality=JPEG_QUALITY) -> uint8 BGR (H, W, 3): that JPEG as cv2 decodes it (step 5).
    chain(rgb_linear709, scale) -> {"bgr", "planes", "jpeg", "record"}: all steps; jpeg holds the bytes that bgr is
        decoded from (the frame's rgb.jpg), and record the scale, the chain's settings, the share of pixels clipped at
        E = 1, the share of pixels whose JFIF colour leaves 0 to 255 and ASSUMPTIONS, as plain JSON.
Every function refuses with ValueError what the chain cannot carry: values that are not finite (a float16 overflow
among them), a signal outside [0, 1], an odd or empty size, planes of other shapes or of a type that is not integer, a
scale that is not finite and above 0, a JPEG quality outside 1 to 100.

The Kat_1d frames were cut with cv2.VideoCapture on another path, which this chain does not match. JPEG_QUALITY 95
stands for ffmpeg's -q:v 2; the M5 HLG check runs synthetic images through the real cut path (ffmpeg, then cv2.imread)
against cut_bgr. The module reads and writes no file and imports numpy and cv2 only, no engine.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# hlg_chain.py and every scripts/isaac module that it imports, directly or through another module (none)
CODE_FILES = ("hlg_chain.py",)

# linear BT.709 to linear BT.2020 (ITU-R BT.2087), rows applied to (R, G, B); the rows sum to 1 within 1e-6
BT709_TO_BT2020 = ((0.627404, 0.329283, 0.043313), (0.069097, 0.919540, 0.011362), (0.016391, 0.088013, 0.895595))
HLG_A = 0.17883277                     # ITU-R BT.2100's HLG constants: a,
HLG_B = 0.28466892                     # b = 1 - 4 a
HLG_C = 0.55991073                     # and c = 0.5 - a ln(4 a)
E_KEY = 0.0477                         # where the meter's key lands in HLG scene light (ITU-R BT.2408)
METER_KEY = 0.18                       # the meter's key, the S25 profile's key
GAIN = E_KEY / METER_KEY               # g of E = g s RGB
KR, KG, KB = 0.2627, 0.6780, 0.0593    # BT.2020's non-constant-luminance weights of R', G' and B'
CB_DIV, CR_DIV = 1.8814, 1.4746        # 2 (1 - KB) and 2 (1 - KR)
JPEG_QUALITY = 95                      # an assumption for ffmpeg's -q:v 2, checked by the M5 HLG check
ASSUMPTIONS = (
    "HdrColor is linear light in BT.709 primaries; the code never says so, and the textures are read as sRGB",
    "the phone applies only the HLG curve; its own tone mapping, white balance, sharpening and noise reduction are "
    "unknown and left out",
    "no HEVC compression is simulated",
    "the cut JPEG frames carry no ICC profile",
    "E_KEY 0.0477 follows ITU-R BT.2408, which puts an 18 % grey card at 38 % of the HLG signal",
    "JPEG quality 95 stands for ffmpeg's -q:v 2",
    "cv2 writes a JPEG from BGR only, so where the 8-bit planes' JFIF colour leaves 0 to 255 the cut's JPEG holds the "
    "clipped colour, not the planes as ffmpeg's JPEG does; pixels beside such a region decode differently, and "
    "jfif_out_of_range_share gives the share of such pixels",
)


def _round(x) -> np.ndarray:
    """BT.2100's Round(x) = Sign(x) Floor(|x| + 0.5): a half goes away from zero."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _unit(x, what: str) -> np.ndarray:
    """x as float64; ValueError naming what unless every value is finite and within [0, 1]."""
    a = np.asarray(x, np.float64)
    bad = int(np.count_nonzero(~np.isfinite(a)))
    if bad:
        raise ValueError(f"{what} holds {bad} values that are not finite")
    if a.size and (a.min() < 0.0 or a.max() > 1.0):
        raise ValueError(f"{what} must lie within [0, 1]; it runs from {a.min()!r} to {a.max()!r}")
    return a


def hlg_oetf(e) -> np.ndarray:
    """E' of linear light e in [0, 1] by BT.2100's HLG curve: sqrt(3 e) up to e = 1/12, else a ln(12 e - b) + c."""
    e = _unit(e, "the light given to the HLG curve")
    out = np.empty_like(e)
    low = e <= 1.0 / 12.0
    out[low] = np.sqrt(3.0 * e[low])
    out[~low] = HLG_A * np.log(12.0 * e[~low] - HLG_B) + HLG_C
    return out


def hlg_inverse(v) -> np.ndarray:
    """Linear light E of a signal v in [0, 1]: v^2 / 3 up to v = 0.5, else (exp((v - c) / a) + b) / 12."""
    v = _unit(v, "the signal given to the inverse HLG curve")
    out = np.empty_like(v)
    low = v <= 0.5
    out[low] = v[low] * v[low] / 3.0
    out[~low] = (np.exp((v[~low] - HLG_C) / HLG_A) + HLG_B) / 12.0
    return out


def _scene_light(rgb_linear709, scale) -> np.ndarray:
    """E in BT.2020 primaries before the clip, float64: GAIN scale RGB through BT709_TO_BT2020, each output channel
    a sum of products over the last axis (elementwise, so the bytes do not depend on a BLAS library)."""
    rgb = np.asarray(rgb_linear709, np.float64)        # float16 converts exactly
    if rgb.ndim < 1 or rgb.shape[-1] != 3:
        raise ValueError(f"the linear image needs three channels (R, G, B) on its last axis; its shape is {rgb.shape}")
    bad = int(np.count_nonzero(~np.isfinite(rgb).all(axis=-1)))
    if bad:
        raise ValueError(f"the linear image holds values that are not finite (a float16 overflow among them) on {bad} "
                         "pixels")
    s = float(scale)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(f"the exposure scale must be finite and above 0, not {scale!r}")
    e = (GAIN * s) * rgb
    return np.stack([m[0] * e[..., 0] + m[1] * e[..., 1] + m[2] * e[..., 2] for m in BT709_TO_BT2020], axis=-1)


def signal(rgb_linear709, scale: float) -> np.ndarray:
    """E' in [0, 1], float64 (BT.2020, the shape of rgb_linear709) of linear BT.709 light rgb_linear709 ((..., 3)) at
    the meter's scale: E = GAIN scale RGB, BT709_TO_BT2020, a clip to [0, 1] and hlg_oetf."""
    return hlg_oetf(np.clip(_scene_light(rgb_linear709, scale), 0.0, 1.0))


def planes_10bit(signal_rgb) -> dict:
    """The 10-bit limited Y'CbCr 4:2:0 planes of a signal image signal_rgb ((H, W, 3) E' in [0, 1], BT.2020; H and
    W even): {"y": uint16 (H, W), "cb": uint16 (H/2, W/2), "cr": uint16 (H/2, W/2)}. Y' = KR R' + KG G' + KB B',
    Cb = (B' - Y') / CB_DIV, Cr = (R' - Y') / CR_DIV; a chroma sample is the mean of its 2 x 2 block's two rows at the
    block's even column (left siting); the codes are Round(876 Y' + 64) and Round(896 C + 512) (BT.2100's Round)."""
    s = _unit(signal_rgb, "the signal image")
    if s.ndim != 3 or s.shape[2] != 3 or s.shape[0] % 2 or s.shape[1] % 2 or 0 in s.shape:
        raise ValueError(f"4:2:0 planes need a signal image of shape (H, W, 3) with H and W even and above 0; its "
                         f"shape is {s.shape}")
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    y = KR * r + KG * g + KB * b
    cb, cr = (b - y) / CB_DIV, (r - y) / CR_DIV
    cb = (cb[0::2, 0::2] + cb[1::2, 0::2]) / 2.0
    cr = (cr[0::2, 0::2] + cr[1::2, 0::2]) / 2.0
    return {"y": _round(876.0 * y + 64.0).astype(np.uint16), "cb": _round(896.0 * cb + 512.0).astype(np.uint16),
            "cr": _round(896.0 * cr + 512.0).astype(np.uint16)}


def _plane_values(planes: dict) -> tuple:
    """(y, cb, cr) of planes as float64; ValueError unless they are integer arrays of shapes (H, W), (H/2, W/2) and
    (H/2, W/2) with H and W even and above 0."""
    arrays = [np.asarray(planes[k]) for k in ("y", "cb", "cr")]
    y, cb, cr = arrays
    if not all(np.issubdtype(a.dtype, np.integer) for a in arrays):
        raise ValueError(f"the planes must hold integer codes; their types are {[str(a.dtype) for a in arrays]}")
    half = (y.shape[0] // 2, y.shape[1] // 2) if y.ndim == 2 else None
    if half is None or 0 in y.shape or y.shape[0] % 2 or y.shape[1] % 2 or not cb.shape == cr.shape == half:
        raise ValueError(f"4:2:0 planes need luma of shape (H, W) with H and W even and above 0 and chroma of shape "
                         f"(H/2, W/2); their shapes are {y.shape}, {cb.shape} and {cr.shape}")
    return tuple(a.astype(np.float64) for a in arrays)


def planes_8bit(planes: dict) -> dict:
    """The cut's range step: 10-bit limited planes (planes_10bit's) as 8-bit full-range planes, without a transfer or
    primary conversion: y8 = Round((y - 64) 255 / 876) and c8 = Round((c - 512) 255 / 896 + 128) (BT.2100's Round),
    clipped to 0 to 255, as uint8 of the same shapes."""
    y, cb, cr = _plane_values(planes)

    def chroma(c):
        return np.clip(_round((c - 512.0) * 255.0 / 896.0 + 128.0), 0, 255).astype(np.uint8)

    return {"y": np.clip(_round((y - 64.0) * 255.0 / 876.0), 0, 255).astype(np.uint8), "cb": chroma(cb),
            "cr": chroma(cr)}


def _jfif_values(eight: dict) -> np.ndarray:
    """float64 B, G, R (H, W, 3) of 8-bit planes by the JFIF equations, each chroma sample over its 2 x 2 block,
    rounded (BT.2100's Round) and not yet clipped."""
    y = eight["y"].astype(np.float64)
    cb, cr = (np.repeat(np.repeat(eight[k].astype(np.float64) - 128.0, 2, axis=0), 2, axis=1) for k in ("cb", "cr"))
    return _round(np.stack([y + 1.772 * cb, y - 0.344136 * cb - 0.714136 * cr, y + 1.402 * cr], axis=-1))


def _jfif_bgr(eight: dict) -> np.ndarray:
    """uint8 BGR (H, W, 3) of 8-bit planes: _jfif_values clipped to 0 to 255 as libjpeg clips."""
    return np.clip(_jfif_values(eight), 0, 255).astype(np.uint8)


def jfif_out_of_range(planes: dict) -> np.ndarray:
    """bool (H, W) of 10-bit planes: True where the JFIF colour of their 8-bit planes (planes_8bit; each chroma sample
    over its 2 x 2 block, rounded) leaves 0 to 255 in a channel, where jpeg_bytes clips it. There the cut's JPEG holds
    the clipped colour's Y'CbCr instead of the planes: a flat region of one such colour decodes to the same colour,
    while pixels whose 4:2:0 chroma upsampling reaches across its edge decode differently from a JPEG that holds the
    planes, as ffmpeg's JPEG of the real frames does."""
    values = _jfif_values(planes_8bit(planes))
    return ((values < 0.0) | (values > 255.0)).any(axis=-1)


def jpeg_bytes(planes: dict, quality: int = JPEG_QUALITY) -> bytes:
    """The cut's JPEG of 10-bit planes: planes_8bit, BGR by the JFIF equations, cv2.imencode at quality (an integer
    from 1 to 100) with 4:2:0 chroma, which turns the BGR back into the planes up to rounding where their JFIF colour
    lies inside 0 to 255; where it leaves that range (jfif_out_of_range), the JPEG holds the clipped colour."""
    if isinstance(quality, bool) or not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 100:
        raise ValueError(f"the JPEG quality must be an integer from 1 to 100, not {quality!r}")
    bgr = _jfif_bgr(planes_8bit(planes))
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                         cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return buf.tobytes()


def _decode(data: bytes) -> np.ndarray:
    """uint8 BGR (H, W, 3) of JPEG bytes as cv2.imread decodes a file (IMREAD_COLOR: the JFIF equations)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("cv2.imdecode cannot decode the cut's JPEG")
    return image


def cut_bgr(planes: dict, quality: int = JPEG_QUALITY) -> np.ndarray:
    """uint8 BGR (H, W, 3) of 10-bit planes after the cut: jpeg_bytes at quality, decoded as cv2.imread decodes the
    real frames."""
    return _decode(jpeg_bytes(planes, quality))


def chain(rgb_linear709, scale: float) -> dict:
    """The whole chain for linear BT.709 light rgb_linear709 ((H, W, 3), HdrColor's float16 or any float; H and W even)
    at the meter's scale: {"bgr": uint8 BGR (H, W, 3) as cv2.imread reads the frame, "planes": planes_10bit's planes,
    "jpeg": the JPEG bytes that bgr is decoded from (the frame's rgb.jpg), "record": a plain JSON dict of the scale,
    the chain's settings, "clipped_share" (the share of pixels whose BT.2020 light E exceeds 1 in a channel before the
    clip), "jfif_out_of_range_share" (the share of pixels that jfif_out_of_range marks, where the JPEG holds the
    clipped colour instead of the planes) and ASSUMPTIONS}."""
    light = _scene_light(rgb_linear709, scale)
    planes = planes_10bit(hlg_oetf(np.clip(light, 0.0, 1.0)))
    data = jpeg_bytes(planes)
    clipped = int(np.count_nonzero((light > 1.0).any(axis=-1)))
    outside = int(np.count_nonzero(jfif_out_of_range(planes)))
    record = {"scale": float(scale), "gain": GAIN, "e_key": E_KEY, "meter_key": METER_KEY,
              "bt709_to_bt2020": [list(row) for row in BT709_TO_BT2020], "clip": [0.0, 1.0],
              "hlg": {"a": HLG_A, "b": HLG_B, "c": HLG_C},
              "ycbcr": {"kr": KR, "kg": KG, "kb": KB, "cb_div": CB_DIV, "cr_div": CR_DIV, "bits": 10,
                        "range": "limited", "subsampling": "4:2:0", "chroma_siting": "left"},
              "cut": {"bits": 8, "range": "full", "conversion": "none of transfer, primaries or matrix",
                      "decode": "JFIF (BT.601) equations, cv2.imdecode"},
              "jpeg_quality": JPEG_QUALITY, "clipped_share": clipped / (light.shape[0] * light.shape[1]),
              "jfif_out_of_range_share": outside / (light.shape[0] * light.shape[1]),
              "assumptions": list(ASSUMPTIONS)}
    return {"bgr": _decode(data), "planes": planes, "jpeg": data, "record": record}
