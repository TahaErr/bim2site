"""M4 Task 1: V8's Math.log and n-argument Math.hypot (jsmath), checked bit for bit against node/jsmath_ref.mjs.

The sensor ports of M4 (lidar.js gaussian, scan()'s Box-Muller, sensors.js gauss, imuFrom's logRotation and
expRotation) call Math.log and a three-argument Math.hypot, which jsnum does not port. The inputs cover fdlibm's
branches of __ieee754_log: zero and negative numbers, subnormals, infinity and NaN, x near 1 (|f| < 2 ** -20), both
sides of the normalisation at sqrt(2) and of the polynomial's split (hx - 0x6147a and 0x6b851 - hx), powers of two and
seeded doubles of every exponent.
"""
import math
import struct

import numpy as np

import jsmath as J
import jsnum
from conftest import NODE_MAX_BYTES, NODE_VERSION, needs_node, node_bytes, run_node

SPECIAL = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def bits(x: float) -> bytes:
    """The 8 bytes of the double x (so -0.0 differs from 0.0 and NaN compares by its bits)."""
    return struct.pack("<d", float(x))


def enc(x: float):
    """x as the request carries it: NaN, the infinities and -0 as strings, other doubles as numbers."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0 and math.copysign(1.0, x) < 0:
        return "-0"
    return x


def dec(y) -> float:
    """A result as run_node returns it (the special strings already read back), as a double."""
    return float(y)


def from_words(hi: int, lo: int) -> float:
    """The double whose high and low 32-bit words are hi and lo."""
    return struct.unpack("<d", struct.pack("<Q", ((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)))[0]


def special_doubles() -> list:
    """Doubles at fdlibm log's branches: signed zeros, negative numbers, infinities, NaN, subnormals, the smallest
    normal, the largest double, 1 and its neighbours, |x - 1| around 2 ** -20, powers of two, the normalisation at
    sqrt(2) (high word 0x3ff6a09e) and the polynomial's split (0x3ff6147a, 0x3ff6b851), each with its neighbours."""
    xs = [0.0, -0.0, -1.0, -1e-300, -math.inf, math.inf, math.nan, 5e-324, 1e-310, 2.2250738585072009e-308,
          2.2250738585072014e-308, 1.7976931348623157e308, 1.0, 2.0, 0.5, math.e, 10.0, 0.1, math.sqrt(2.0),
          math.sqrt(0.5), 1e-300, 1e300, 3.0, 0.75, 1.5]
    one = 1.0
    for k in range(1, 9):
        xs += [np.nextafter(one, 2.0 * k) if k == 1 else one + k * 2.0 ** -52, one - k * 2.0 ** -53]
    for e in (-21, -20, -19):
        xs += [1.0 + 2.0 ** e, 1.0 - 2.0 ** e, 1.0 + 3 * 2.0 ** e, 1.0 - 1.5 * 2.0 ** e]
    xs += [2.0 ** k for k in range(-1074, 1024, 13)]
    for hi in (0x3FF6A09E, 0x3FF6147A, 0x3FF6B851, 0x3FE6A09E, 0x3FE6147A, 0x3FE6B851):
        for d in (-1, 0, 1):
            for lo in (0, 0xFFFFFFFF, 0x80000000):
                xs.append(from_words(hi + d, lo))
    for hi in (0x000FFFFF, 0x00000001, 0x00080000):            # subnormals by their words
        xs += [from_words(hi, 0), from_words(hi, 0xFFFFFFFF)]
    return [float(x) for x in xs]


def seeded_doubles(n: int, seed: int = 20261211) -> list:
    """n positive doubles from numpy's generator seed: random finite bit patterns (every exponent, subnormals
    included), uniform numbers in (0, 1], numbers within 2 ** -19 of 1 and exp of uniform exponents, a quarter each."""
    rng = np.random.default_rng(seed)
    q = n // 4
    raw = rng.integers(0, 0x7FF0000000000000, size=q, dtype=np.int64)          # sign clear, exponent below 0x7ff
    patterns = [struct.unpack("<d", struct.pack("<q", int(v)))[0] for v in raw]
    unit = [float(1.0 - u) for u in rng.random(q)]                               # (0, 1]
    near_one = [float(1.0 + u) for u in rng.uniform(-2.0 ** -19, 2.0 ** -19, q)]
    wide = [float(math.exp(u)) for u in rng.uniform(-700.0, 700.0, n - 3 * q)]
    return patterns + unit + near_one + wide


def hypot_cases(n: int, seed: int = 20261212) -> list:
    """n three-argument lists: random signs and magnitudes over 10 ** -300 to 10 ** 300, with zeros, -0, equal
    magnitudes, huge beside tiny, and infinity beside NaN in every position."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        scale = 10.0 ** rng.uniform(-300, 300, 3)
        values = [float(v) for v in rng.choice((-1.0, 1.0), 3) * rng.random(3) * scale]
        kind = i % 10
        if kind == 1:
            values[int(rng.integers(3))] = 0.0
        elif kind == 2:
            values[int(rng.integers(3))] = -0.0
        elif kind == 3:
            values = [0.0, -0.0, 0.0]
        elif kind == 4:
            values[1] = values[0]
        elif kind == 5:
            values = [float(rng.random() * 1e300), float(rng.random() * 1e-300), float(rng.random())]
        elif kind == 6:
            pos = rng.permutation(3)
            values[pos[0]] = math.inf if rng.random() < 0.5 else -math.inf
            values[pos[1]] = math.nan
        elif kind == 7:
            values[int(rng.integers(3))] = math.nan
        elif kind == 8:
            values[int(rng.integers(3))] = -math.inf
        cases.append(values)
    return cases


@needs_node
def test_js_log_matches_v8(tmp_path):
    xs = special_doubles() + seeded_doubles(2000)
    ref = run_node("jsmath_ref.mjs", {"cases": [{"fn": "log", "args": [[enc(x)] for x in xs]}]}, tmp_path)
    assert ref["node"] == NODE_VERSION
    assert [bits(J.js_log(x)) for x in xs] == [bits(dec(y)) for y in ref["results"][0]]
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


@needs_node
def test_js_hypot_n_matches_v8(tmp_path):
    cases = hypot_cases(3000)
    short = [[], [3.0], [-0.0], [math.nan], [math.inf, math.nan], [1e308, 1e308], [3.0, 4.0, 12.0, 84.0]]
    ref = run_node("jsmath_ref.mjs", {"cases": [{"fn": "hypot", "args": [[enc(v) for v in c] for c in cases]},
                                                {"fn": "hypot", "args": [[enc(v) for v in c] for c in short]}]},
                   tmp_path)
    assert [bits(J.js_hypot_n(*c)) for c in cases] == [bits(dec(y)) for y in ref["results"][0]]
    assert [bits(J.js_hypot_n(*c)) for c in short] == [bits(dec(y)) for y in ref["results"][1]]


def test_js_hypot_n_equals_js_hypot():
    rng = np.random.default_rng(20261213)
    pairs = [(float(a), float(b)) for a, b in rng.normal(size=(480, 2)) * [3.0, 0.01]]
    pairs += [(0.0, -0.0), (-0.0, -0.0), (math.inf, math.nan), (math.nan, 1.0), (-math.inf, 2.0), (1e308, 1e308),
              (5e-324, 5e-324), (1e-300, 1e300), (3.0, 4.0), (-3.0, 4.0), (0.0, 5.0), (math.nan, math.nan),
              (2.0 ** -1074, 1.0), (1.0, 2.0 ** 60), (7.0, 7.0), (-1e-310, 1e-310), (math.inf, math.inf),
              (0.1, 0.2), (1.0, 1.0), (math.nan, -math.inf)]
    assert len(pairs) == 500
    assert [bits(J.js_hypot_n(a, b)) for a, b in pairs] == [bits(jsnum.js_hypot(a, b)) for a, b in pairs]


def test_js_log_specials():                            # the values that do not need node: IEEE's own answers
    assert J.js_log(1.0) == 0.0 and math.copysign(1.0, J.js_log(1.0)) > 0
    assert J.js_log(0.0) == -math.inf and J.js_log(-0.0) == -math.inf
    assert math.isnan(J.js_log(-1.0)) and math.isnan(J.js_log(math.nan)) and math.isnan(J.js_log(-math.inf))
    assert J.js_log(math.inf) == math.inf
    assert abs(J.js_log(math.e) - 1.0) <= 2.0 ** -52 and J.js_log(2.0) == 0.6931471805599453
