"""V8's Math.log and n-argument Math.hypot in Python, bit for bit (M4 Task 1).

The sensor ports of M4 draw Gaussian noise through Box-Muller (lidar.js gaussian, scan()'s inline draws, sensors.js
gauss), which calls Math.log, and imuFrom's logRotation and expRotation call a three-argument Math.hypot. Python's
math.log and jsnum.js_hypot (two arguments) do not give V8's bits, so a later draw would move. This module ports both.

Interface:
    js_log(x: float) -> float
        fdlibm's __ieee754_log as V8 carries it (src/base/ieee754.cc, log): the double split into its words, the
        exponent k, f = x - 1 after the normalisation at sqrt(2), s = f / (2 + f), the Lg1 to Lg7 polynomial and the
        special cases (log(+-0) = -Infinity, log of a negative number or NaN is NaN, log(Infinity) = Infinity).
    js_hypot_n(*xs: float) -> float
        V8's MathHypot (src/builtins/math.tq) for any number of arguments: 0 without arguments; Infinity when an
        argument is infinite, even beside NaN; else NaN when one is NaN; 0 when the largest magnitude is 0; else the
        squares of each magnitude divided by the largest, summed in argument order with Kahan's compensation, and
        sqrt(sum) * largest.

NaN results are math.nan. The module reads and writes no file and imports only math and struct.
"""
from __future__ import annotations

import math
import struct

# fdlibm's constants of e_log.c, each with its hex words
_LN2_HI = 6.93147180369123816490e-01         # 3fe62e42 fee00000
_LN2_LO = 1.90821492927058770002e-10         # 3dea39ef 35793c76
_TWO54 = 1.80143985094819840000e+16          # 43500000 00000000
_LG1 = 6.666666666666735130e-01              # 3FE55555 55555593
_LG2 = 3.999999999940941908e-01              # 3FD99999 9997FA04
_LG3 = 2.857142874366239149e-01              # 3FD24924 94229359
_LG4 = 2.222219843214978396e-01              # 3FCC71C5 1D8E78AF
_LG5 = 1.818357216161805012e-01              # 3FC74664 96CB03DE
_LG6 = 1.531383769920937332e-01              # 3FC39A09 D078C69F
_LG7 = 1.479819860511658591e-01              # 3FC2F112 DF3E5244


def _words(x: float) -> tuple[int, int]:
    """The high word of x as a signed 32-bit integer and its low word as an unsigned one (EXTRACT_WORDS)."""
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    hi = bits >> 32
    return (hi - 0x100000000 if hi & 0x80000000 else hi), bits & 0xFFFFFFFF


def _with_high_word(x: float, hi: int) -> float:
    """x with its high word set to hi (SET_HIGH_WORD)."""
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    return struct.unpack("<d", struct.pack("<Q", ((hi & 0xFFFFFFFF) << 32) | (bits & 0xFFFFFFFF)))[0]


def js_log(x: float) -> float:
    """V8's Math.log(x): a line-by-line port of fdlibm's __ieee754_log (V8's base::ieee754::log)."""
    x = float(x)
    hx, lx = _words(x)
    k = 0
    if hx < 0x00100000:                              # x < 2 ** -1022
        if ((hx & 0x7FFFFFFF) | lx) == 0:
            return -math.inf                         # log(+-0) = -Infinity
        if hx < 0:
            return math.nan                          # log of a negative number (or of NaN with its sign bit) is NaN
        k -= 54
        x *= _TWO54                                  # a subnormal number, scaled up
        hx, _ = _words(x)
    if hx >= 0x7FF00000:
        return math.nan if math.isnan(x) else x + x  # Infinity stays Infinity, NaN stays NaN
    k += (hx >> 20) - 1023
    hx &= 0x000FFFFF
    i = (hx + 0x95F64) & 0x100000
    x = _with_high_word(x, hx | (i ^ 0x3FF00000))  # normalise x or x / 2
    k += i >> 20
    f = x - 1.0
    if (0x000FFFFF & (2 + hx)) < 3:                  # -2 ** -20 <= f < 2 ** -20
        if f == 0.0:
            if k == 0:
                return 0.0
            dk = float(k)
            return dk * _LN2_HI + dk * _LN2_LO
        r = f * f * (0.5 - 0.33333333333333333 * f)
        if k == 0:
            return f - r
        dk = float(k)
        return dk * _LN2_HI - ((r - dk * _LN2_LO) - f)
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147A
    w = z * z
    j = 0x6B851 - hx
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    i |= j
    r = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + r))
        return dk * _LN2_HI - ((hfsq - (s * (hfsq + r) + dk * _LN2_LO)) - f)
    if k == 0:
        return f - s * (f - r)
    return dk * _LN2_HI - ((s * (f - r) - dk * _LN2_LO) - f)


def js_hypot_n(*xs: float) -> float:
    """V8's Math.hypot(...xs) for any number of arguments (MathHypot in src/builtins/math.tq)."""
    if not xs:
        return 0.0
    magnitudes = []
    one_is_nan = False
    largest = 0.0
    for value in xs:
        v = float(value)
        if math.isnan(v):
            one_is_nan = True
            magnitudes.append(0.0)
        else:
            a = abs(v)
            magnitudes.append(a)
            if a > largest:
                largest = a
    if largest == math.inf:
        return math.inf
    if one_is_nan:
        return math.nan
    if largest == 0:
        return 0.0
    total = 0.0
    compensation = 0.0
    for a in magnitudes:
        n = a / largest
        summand = n * n - compensation
        preliminary = total + summand
        compensation = (preliminary - total) - summand
        total = preliminary
    return math.sqrt(total) * largest
