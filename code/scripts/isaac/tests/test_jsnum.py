"""M2 Task 2: JavaScript numbers (jsnum), checked against stages.js and V8 through node/stages_ref.mjs. M3 Task 2 adds
V8's Math.sin and Math.cos, Number() of a string and the one UNDEFINED object."""
import copy
import math
import pickle
import struct

import numpy as np
import pytest

import jsnum
from conftest import NODE_MAX_BYTES, NODE_VERSION, STAGES_SHA256_PREFIX, needs_node, node_bytes, run_node


def sign(x: float) -> float:
    """The sign bit of x as 1.0 or -1.0 (copysign), which tells -0.0 from 0.0."""
    return math.copysign(1.0, x)


def same_number(a: float, b: float) -> bool:
    """a and b are the same JavaScript number: both NaN, or equal with the same sign (so -0 is not 0)."""
    return (math.isnan(a) and math.isnan(b)) or (a == b and sign(a) == sign(b))


def test_seed_vectors():
    assert jsnum.seed_for(20261129, 0) == 282527773 and jsnum.seed_for(20261129, 933) == 838199214
    r = jsnum.mulberry32(jsnum.seed_for(20261129, 0))
    assert [round(r(), 12) for _ in range(3)] == [0.725505715003, 0.520786620677, 0.067481232341]
    assert jsnum.seed_for(jsnum.seed_for(20261129, 17), "bars") == 3463201398
    assert jsnum.seed_for(jsnum.seed_for(20261129, 17), "faces") == 759002348
    assert jsnum.seed_for(None, 0) == jsnum.seed_for(0, 0) == 4082071331
    assert round(jsnum.mulberry32(0)(), 12) == 0.266429208685

def test_round_rules():
    assert jsnum.js_round(28.5) == 29 and jsnum.js_round(-1.5) == -1 and jsnum.js_round(2.4999999) == 2
    assert jsnum.round_half_even(28.5) == 28 and jsnum.round_half_even(29.5) == 30

@needs_node
def test_hypot_matches_node(tmp_path):
    pairs = np.random.default_rng(7).normal(size=(10000, 2)) * [3.0, 0.01]
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "Math.hypot", "args": [x, y]} for x, y in pairs]}, tmp_path)
    assert [jsnum.js_hypot(x, y) for x, y in pairs] == ref["results"]          # bit-equal

@needs_node
def test_atan2_matches_node(tmp_path):
    # 20000 pairs from numpy seed 8: random unit axes, axes within 1e-6 of the grid directions, and both frame
    # orientations (uy, ux) and (ux, -uy); js_atan2 equals node's Math.atan2 bit for bit
    rng = np.random.default_rng(8)
    angles = np.concatenate([rng.uniform(0, 2 * np.pi, 5000),                                   # random unit axes
                             rng.integers(0, 4, 5000) * (np.pi / 2) + rng.uniform(-1e-6, 1e-6, 5000)])  # near the grid
    axes = [(float(np.cos(t)), float(np.sin(t))) for t in angles]
    pairs = [(uy, ux) for ux, uy in axes] + [(ux, -uy) for ux, uy in axes]
    assert len(pairs) == 20000
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "Math.atan2", "args": [y, x]} for y, x in pairs]}, tmp_path)
    assert [jsnum.js_atan2(y, x) for y, x in pairs] == ref["results"]          # bit-equal


# Beyond the brief's list: the special values of Math.atan2 and Math.hypot that JSON can carry (signed zeros, x = 1,
# quotients past 2 ** 60 and below 2 ** -60, subnormals); seedFor on seeds of every kind (integers in and out of the
# 32-bit range, numbers that are not integers, whose JavaScript strings are hashed, strings with characters beyond the
# BMP, null and booleans); and Math.round at the edges of its rule.

SPECIAL_PAIRS = [(0.0, 1.0), (-0.0, 1.0), (0.0, -1.0), (-0.0, -1.0), (1.0, 0.0), (1.0, -0.0), (-1.0, 0.0),
                 (-1.0, -0.0), (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (2.0, 1.0), (-0.3, 1.0),
                 (1e-300, 1.0), (1e300, 1e-300), (-1e300, -1e-300), (1e-300, -1e300), (-1e-300, -1e300),
                 (1e-300, 1e300), (5e-324, 1.0), (1.0, 5e-324), (5e-324, -5e-324), (1e308, 1e308), (3.0, 4.0),
                 (1e-320, 3e-320), (0.4375, 1.0), (0.6875, 1.0), (1.1875, 1.0), (2.4375, 1.0), (2.0 ** 66, 1.0),
                 (1.5, -1.0), (-7.0, -3.0), (-2.0 ** -29, 1.0)]


@needs_node
def test_special_values_match_node(tmp_path):
    cases = [{"fn": "Math.atan2", "args": [y, x]} for y, x in SPECIAL_PAIRS]
    cases += [{"fn": "Math.hypot", "args": [x, y]} for x, y in SPECIAL_PAIRS]
    ref = run_node("stages_ref.mjs", {"cases": cases}, tmp_path)["results"]
    assert [jsnum.js_atan2(y, x) for y, x in SPECIAL_PAIRS] == ref[:len(SPECIAL_PAIRS)]
    assert [jsnum.js_hypot(x, y) for x, y in SPECIAL_PAIRS] == ref[len(SPECIAL_PAIRS):]
    # minor 94: the oracle marks -0, so the signs of the zeros are compared too
    got = [jsnum.js_atan2(y, x) for y, x in SPECIAL_PAIRS] + [jsnum.js_hypot(x, y) for x, y in SPECIAL_PAIRS]
    assert [sign(v) for v in got] == [sign(v) for v in ref] and sum(sign(v) < 0 and v == 0 for v in ref) == 2

BEYOND_ASCII = ("".join(map(chr, (0xE7, 0x11F, 0x131, 0x15F))), chr(0x1F600))    # BMP letters, a surrogate pair
SEEDS = [0, 1, 17, 933, -1, 20261129, 2 ** 31 - 1, -2 ** 31, -2 ** 31 - 1, 2 ** 32 - 1, 2 ** 32, 2 ** 53, 2 ** 64 + 1,
         4000000000, 3.0, -0.0, 3.5, 0.1, -2.5, 1e-7, 1e-6, -2.5e-7, 123456789.125, 4294967296.5, 1e20, 1e21,
         1.5e300, 5e-324, 12345678901234567890.0, "", "bars", "faces", "wall", *BEYOND_ASCII, None, True, False]


@needs_node
def test_seed_for_matches_node(tmp_path):
    pairs = [(a, b) for a in SEEDS for b in (0, 17, "faces", -5, 3.5, None)]
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "seedFor", "args": [a, b]} for a, b in pairs]}, tmp_path)
    assert [jsnum.seed_for(a, b) for a, b in pairs] == ref["results"]

def test_math_round_edges():
    below_half = 0.49999999999999994                                # the largest double below 0.5
    assert jsnum.js_round(below_half) == 0 and jsnum.js_round(-0.5) == 0 and jsnum.js_round(0.5) == 1
    assert jsnum.js_round(2.0 ** 52 - 0.5) == 2.0 ** 52 and jsnum.js_round(-2.5) == -2
    assert str(jsnum.js_round(-0.25)) == "-0.0" and str(jsnum.js_round(-0.5)) == "-0.0"         # Math.round's -0
    assert [jsnum.round_half_even(x) for x in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, 2.6)] == [0, 2, 2, 0, -2, -2, 2, 3]
    assert jsnum.integer(jsnum.mulberry32(1), 3, 3) == 3 and jsnum.integer(jsnum.mulberry32(1), 2.7, 9.2) in range(2, 9)


# M3 Task 2: V8's sin and cos (fdlibm), Number() of a string, and UNDEFINED as one object

@needs_node
def test_sin_cos_match_node(tmp_path):
    rng = np.random.default_rng(13)
    xs = [0.0, -0.0, 1e-300, math.pi / 4, math.pi / 2, -math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi,
          2 ** 19 * math.pi / 2, *(k * (math.pi / 2) for k in range(4))]
    xs += [*rng.uniform(0, 2 * math.pi, 10000), *rng.uniform(0, math.pi, 10000), *rng.uniform(-0.07, 0.07, 5000)]
    xs += [a + b for a, b in rng.uniform(-math.pi, math.pi, (5000, 2))]
    xs = [float(x) for x in xs]
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "map", "args": [f, [[x] for x in xs]]}
                                                for f in ("Math.sin", "Math.cos")]}, tmp_path)
    assert ref["node"] == NODE_VERSION and ref["stages_sha256"].startswith(STAGES_SHA256_PREFIX)
    assert [jsnum.js_sin(x) for x in xs] == ref["results"][0] and [jsnum.js_cos(x) for x in xs] == ref["results"][1]
    assert math.copysign(1.0, ref["results"][0][1]) == math.copysign(1.0, jsnum.js_sin(-0.0)) == -1.0
    assert sum(math.cos(x) != c for x, c in zip(xs, ref["results"][1])) > 100     # the port is needed
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


def test_sin_cos_limits():
    assert math.isnan(jsnum.js_sin(math.inf)) and math.isnan(jsnum.js_cos(math.nan))
    assert math.isnan(jsnum.js_sin(-math.inf)) and math.isnan(jsnum.js_cos(math.inf))
    with pytest.raises(ValueError):
        jsnum.js_cos(2 ** 20 * math.pi)
    with pytest.raises(ValueError):
        jsnum.js_sin(-1.7e6)                   # past the medium path's high word 0x413921FB, about 1.647e6
    assert jsnum.js_sin(1.6e6) == jsnum.js_sin(1.6e6)                       # inside it
    assert jsnum.js_cos(-0.0) == 1.0 and sign(jsnum.js_sin(-1e-300)) == -1.0


def test_fdlibm_tables_match_their_words():
    # each constant of the sin and cos port is the double of the hex words in fdlibm's comments
    words = {"S": [(0xBFC55555, 0x55555549), (0x3F811111, 0x1110F8A6), (0xBF2A01A0, 0x19C161D5),
                   (0x3EC71DE3, 0x57B1FE7D), (0xBE5AE5E6, 0x8A2B9CEB), (0x3DE5D93A, 0x5ACFD57C)],
             "C": [(0x3FA55555, 0x5555554C), (0xBF56C16C, 0x16C15177), (0x3EFA01A0, 0x19CB1590),
                   (0xBE927E4F, 0x809C52AD), (0x3E21EE9E, 0xBDB4B1C4), (0xBDA8FAE9, 0xBE8838D4)],
             "PIO2": [(0x3FE45F30, 0x6DC9C883), (0x3FF921FB, 0x54400000), (0x3DD0B461, 0x1A626331),
                      (0x3DD0B461, 0x1A600000), (0x3BA3198A, 0x2E037073), (0x3BA3198A, 0x2E000000),
                      (0x397B839A, 0x252049C1)]}

    def double(high, low):
        return struct.unpack(">d", struct.pack(">II", high, low))[0]
    assert list(jsnum._S) == [double(*w) for w in words["S"]] and list(jsnum._C) == [double(*w) for w in words["C"]]
    assert [jsnum._INVPIO2, jsnum._PIO2_1, jsnum._PIO2_1T, jsnum._PIO2_2, jsnum._PIO2_2T, jsnum._PIO2_3,
            jsnum._PIO2_3T] == [double(*w) for w in words["PIO2"]]
    # npio2_hw: the high words of n x pi / 2 for n = 1 to 32
    assert list(jsnum._NPIO2_HW) == [struct.unpack(">II", struct.pack(">d", n * (math.pi / 2)))[0]
                                     for n in range(1, 33)]


NUMBER_STRINGS = [" 3 ", "3e0", ".5", "5.", "+1", "-0", "1e3", "0x10", "0b11", "0o7", "-0x10", "0x", "1_0", "3a",
                  "inf", "Infinity", "-Infinity", "", "\t\n",
                  # beyond the brief: other white space, case, empty parts, digits that are not ASCII, and sizes
                  "\u00a0 7 \ufeff", "\u2028 2 \u2029", "\u3000-4.5e-1\u205f", "\x1c3", "\x853", "0X1F", "0B10",
                  "0O17", "+Infinity", "INFINITY", "Infinityx", "+0x1", "0x1_0", "0b", "0o8", "00", "007", "-.5e-3",
                  ".", "+", "-", "e5", "1e", "1e+", "1.e2", "\u0663", "1e400", "-1e400", "4.9e-324", "2e-324",
                  "0x" + "f" * 300, "9007199254740993", "1" * 400]


@needs_node
def test_js_number_strings(tmp_path):
    # js_number against node's Number on each string, compared with == (NaN with NaN, -0.0 by its sign)
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "Number", "args": [s]} for s in NUMBER_STRINGS]},
                   tmp_path)["results"]
    got = [jsnum.js_number(s) for s in NUMBER_STRINGS]
    assert [s for s, g, r in zip(NUMBER_STRINGS, got, ref, strict=True) if not same_number(g, r)] == []
    assert sum(math.isnan(r) for r in ref) >= 20 and math.inf in ref and -math.inf in ref and -0.0 in ref
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


def test_js_number_strings_without_node():
    assert jsnum.js_number(" 3 ") == 3.0 and jsnum.js_number("") == 0.0 and jsnum.js_number("\t\n") == 0.0
    assert sign(jsnum.js_number("-0")) == -1.0 and jsnum.js_number("0x10") == 16.0 and jsnum.js_number("0b11") == 3.0
    assert all(math.isnan(jsnum.js_number(s)) for s in ("1_0", "inf", "nan", "-0x10", "0x", "3a", "\x1c3"))
    assert jsnum.js_number("Infinity") == math.inf and jsnum.js_number("-Infinity") == -math.inf
    with pytest.raises(TypeError):
        jsnum.js_number([1])


def test_undefined_is_one_object():
    assert copy.copy(jsnum.UNDEFINED) is copy.deepcopy(jsnum.UNDEFINED) is jsnum.UNDEFINED
    assert pickle.loads(pickle.dumps(jsnum.UNDEFINED)) is jsnum.UNDEFINED
    assert copy.deepcopy({"a": [jsnum.UNDEFINED]})["a"][0] is jsnum.UNDEFINED
    assert math.isnan(jsnum.js_number(jsnum.UNDEFINED)) and not jsnum.truthy(jsnum.UNDEFINED)
