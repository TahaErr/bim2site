"""JavaScript numbers for the port of the browser simulator: the seeded random numbers of stages.js, Math.round,
Math.hypot and Math.atan2, each giving the same double as node, and JavaScript's reading of JSON values.

stages.js (scripts/cmp728/sim3d/web, frozen) draws every random number from a mulberry32 stream seeded through
seedFor. The port keeps each 32-bit value unsigned and masks it after every multiply and add, which gives the bits of
JavaScript's int32 views (Math.imul, |, ^ and >>>); imul alone returns Math.imul's signed value. hash_string hashes
the UTF-16 code units of a string (FNV-1a), and to_u32 turns any seed into an unsigned 32-bit integer as toU32 does: a
number that is no 32-bit integer is hashed through its JavaScript string (Number::toString, built here from the
shortest digits that repr gives).

js_round is Math.round (halves toward +infinity, with its -0) and round_half_even is stages.js's roundHalfEven, written
with js_round as stages.js writes it. Python's math.hypot, math.atan2, math.sin and math.cos differ from V8's by an ulp
or two on many inputs, so js_hypot ports V8's Math.hypot (src/builtins/math.tq: the magnitudes scaled by the largest, a
Kahan-compensated sum of their squares), js_atan2 V8's base::ieee754::atan2 (src/base/ieee754.cc), which is fdlibm's
e_atan2.c with the atan of s_atan.c and their constant tables, and js_sin and js_cos V8's base::ieee754::sin and cos,
fdlibm's s_sin.c and s_cos.c with __kernel_sin, __kernel_cos and __ieee754_rem_pio2 up to its medium path (node v24.19.0
has no flag for other trigonometry). Every module that needs a sine or cosine of a JavaScript value calls js_sin and
js_cos. tests/test_jsnum.py checks them against node.

UNDEFINED, at, js_number and truthy read the values of a JSON document as JavaScript does, for states.py and parts.py.
UNDEFINED is JavaScript's undefined where Number tells it from null, the default of dict.get for a key that is absent;
everywhere else None stands for both, and at gives None for an index outside the array. UNDEFINED is one object, which
copy, deepcopy and pickle keep. js_number is Number (UNDEFINED reads as NaN and None as 0, and a string as ECMAScript's
StringToNumber reads it), and truthy is JavaScript's truthiness (UNDEFINED and None are false). The module needs the
standard library only.
"""
from __future__ import annotations

import math
import numbers
import re
import struct
from typing import Callable

_MASK = 0xFFFFFFFF
_TWO32 = 4294967296.0                          # stages.js TWO32


def u32(x) -> int:
    """x >>> 0, JavaScript's ToUint32: the integer part of a finite number modulo 2 ** 32, and 0 for NaN and the
    infinities."""
    if isinstance(x, numbers.Integral):
        return int(x) & _MASK
    x = float(x)
    return int(x) & _MASK if math.isfinite(x) else 0     # int() truncates toward zero, as ToUint32 does


def imul(a, b) -> int:
    """Math.imul(a, b): the low 32 bits of the product of the 32-bit integers of a and b, as a signed integer."""
    p = (u32(a) * u32(b)) & _MASK
    return p - 0x100000000 if p & 0x80000000 else p


def hash_string(s: str) -> int:
    """stages.js hashString: FNV-1a over the UTF-16 code units of s (a lone surrogate counts as one unit), unsigned."""
    h = 0x811C9DC5
    for (unit,) in struct.iter_unpack("<H", s.encode("utf-16-le", "surrogatepass")):
        h = ((h ^ unit) * 0x01000193) & _MASK
    return h


def to_u32(x) -> int:
    """stages.js toU32: a string hashed (hash_string); None (undefined or null) 0; a bool 0 or 1; a number that is not
    finite 0, an integer in [-2 ** 31, 2 ** 32 - 1] x >>> 0, and any other number the hash of its JavaScript string.
    A Python int counts as the double that JSON would give node. TypeError for any other value."""
    if isinstance(x, str):
        return hash_string(x)
    if x is None:
        return 0
    if isinstance(x, bool):
        return int(x)
    if not isinstance(x, numbers.Real):
        raise TypeError(f"to_u32: no JavaScript seed for a {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        return 0
    if v.is_integer() and -0x80000000 <= v <= 0xFFFFFFFF:
        return int(v) & _MASK
    return hash_string(_js_string(v))


def _js_string(v: float) -> str:
    """String(v) for a finite double: ECMAScript's Number::toString with radix 10, from the shortest round-trip digits
    of repr (k digits s and the exponent n with v = 0.s x 10 ** n)."""
    if v == 0:
        return "0"
    if v < 0:
        return "-" + _js_string(-v)
    mantissa, _, exponent = repr(v).partition("e")
    whole, _, fraction = mantissa.partition(".")
    digits = (whole + fraction).lstrip("0")
    n = len(whole) + int(exponent or 0) - (len(whole + fraction) - len(digits))
    digits = digits.rstrip("0")
    k = len(digits)
    if k <= n <= 21:
        return digits + "0" * (n - k)
    if 0 < n <= 21:
        return digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return "0." + "0" * -n + digits
    e = n - 1
    return (digits if k == 1 else digits[0] + "." + digits[1:]) + ("e+" if e >= 0 else "e-") + str(abs(e))


def fmix32(h) -> int:
    """stages.js fmix32: the murmur3 finalizer of the 32-bit integer h, unsigned."""
    h = u32(h)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _MASK
    h ^= h >> 16
    return h


def mulberry32(seed) -> Callable[[], float]:
    """stages.js mulberry32: a generator of floats in [0, 1), each a multiple of 2 ** -32, whose state starts at
    to_u32(seed)."""
    a = to_u32(seed)

    def next_value() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & _MASK
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & _MASK
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & _MASK)) & _MASK
        return (t ^ (t >> 14)) / _TWO32

    return next_value


def uniform(rng: Callable[[], float], lo, hi) -> float:
    """stages.js uniform: lo + (hi - lo) * rng(), one draw."""
    return lo + (hi - lo) * rng()


def integer(rng: Callable[[], float], lo, hi_exclusive) -> int:
    """stages.js integer: an integer in [floor(lo), floor(hi_exclusive)) from one draw; floor(lo) without a draw when
    that range is empty."""
    first = math.floor(lo)
    n = math.floor(hi_exclusive) - first
    if not n > 0:
        return first
    return first + min(n - 1, math.floor(rng() * n))


def seed_for(scene_seed, element_id) -> int:
    """stages.js seedFor: the stream seed of one element, a 32-bit mix of (scene seed, element id), unsigned."""
    s = fmix32(to_u32(scene_seed) ^ 0x9E3779B9)
    return fmix32(u32(s + imul(to_u32(element_id) ^ 0x7F4A7C15, 0x2545F491)))


def js_round(x) -> float:
    """Math.round: the integer nearest to x, a half going toward +infinity; -0.0 for x in [-0.5, 0) and for -0.0; NaN
    and the infinities as they are. x - floor(x) is exact for every double, so no half is lost to rounding."""
    x = float(x)
    if not math.isfinite(x):
        return x
    f = math.floor(x)
    r = float(f + 1) if x - f >= 0.5 else float(f)
    return -0.0 if r == 0 and math.copysign(1.0, x) < 0 else r


def round_half_even(x) -> float:
    """stages.js roundHalfEven (Python's round for floats): a half goes to the even neighbour, as
    `Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x)`."""
    x = float(x)
    if math.isfinite(x) and abs(math.fmod(x, 1.0)) == 0.5:
        return 2 * js_round(x / 2)
    return js_round(x)


def js_hypot(x, y) -> float:
    """V8's Math.hypot(x, y): infinity when an argument is infinite, NaN when one is NaN, 0 when both are 0; otherwise
    each magnitude divided by the largest, their squares summed in argument order with Kahan's compensation, and
    sqrt(sum) * largest."""
    magnitudes = []
    one_is_nan = False
    largest = 0.0
    for v in (float(x), float(y)):
        if math.isnan(v):
            one_is_nan = True
            magnitudes.append(0.0)
        else:
            magnitudes.append(abs(v))
            largest = max(largest, abs(v))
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


# fdlibm's tables (s_atan.c and e_atan2.c), each checked against its hex words
_ATAN_HI = (4.63647609000806093515e-01,      # atan(0.5)hi 0x3FDDAC67 0x0561BB4F
            7.85398163397448278999e-01,      # atan(1.0)hi 0x3FE921FB 0x54442D18
            9.82793723247329054082e-01,      # atan(1.5)hi 0x3FEF730B 0xD281F69B
            1.57079632679489655800e+00)      # atan(inf)hi 0x3FF921FB 0x54442D18
_ATAN_LO = (2.26987774529616870924e-17,      # atan(0.5)lo 0x3C7A2B7F 0x222F65E2
            3.06161699786838301793e-17,      # atan(1.0)lo 0x3C81A626 0x33145C07
            1.39033110312309984516e-17,      # atan(1.5)lo 0x3C700788 0x7AF0CBBD
            6.12323399573676603587e-17)      # atan(inf)lo 0x3C91A626 0x33145C07
_AT = (3.33333333333329318027e-01,           # 0x3FD55555 0x5555550D
       -1.99999999998764832476e-01,          # 0xBFC99999 0x9998EBC4
       1.42857142725034663711e-01,           # 0x3FC24924 0x920083FF
       -1.11111104054623557880e-01,          # 0xBFBC71C6 0xFE231671
       9.09088713343650656196e-02,           # 0x3FB745CD 0xC54C206E
       -7.69187620504482999495e-02,          # 0xBFB3B0F2 0xAF749A6D
       6.66107313738753120669e-02,           # 0x3FB10D66 0xA0D03D51
       -5.83357013379057348645e-02,          # 0xBFADDE2D 0x52DEFD9A
       4.97687799461593236017e-02,           # 0x3FA97B4B 0x24760DEB
       -3.65315727442169155270e-02,          # 0xBFA2B444 0x2C6A6C2F
       1.62858201153657823623e-02)           # 0x3F90AD3A 0xE322DA11
_TINY = 1.0e-300
_PI_O_4 = 7.8539816339744827900e-01          # 0x3FE921FB 0x54442D18
_PI_O_2 = 1.5707963267948965580e+00          # 0x3FF921FB 0x54442D18
_PI = 3.1415926535897931160e+00              # 0x400921FB 0x54442D18
_PI_LO = 1.2246467991473531772e-16           # 0x3CA1A626 0x33145C07


def _words(x: float) -> tuple[int, int]:
    """fdlibm's EXTRACT_WORDS: (the high word of the double x as a signed 32-bit integer, its low word unsigned)."""
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    high = bits >> 32
    return (high - 0x100000000 if high & 0x80000000 else high), bits & _MASK


def _atan(x: float) -> float:
    """V8's base::ieee754::atan, fdlibm's s_atan.c: the argument reduced to one of five ranges, then an odd and an
    even polynomial."""
    hx = _words(x)[0]
    ix = hx & 0x7FFFFFFF
    if ix >= 0x44100000:                       # |x| >= 2 ** 66
        low = _words(x)[1]
        if ix > 0x7FF00000 or (ix == 0x7FF00000 and low != 0):
            return x + x                       # NaN
        return _ATAN_HI[3] + _ATAN_LO[3] if hx > 0 else -_ATAN_HI[3] - _ATAN_LO[3]
    if ix < 0x3FDC0000:                        # |x| < 0.4375
        if ix < 0x3E400000 and 1.0e300 + x > 1.0:          # |x| < 2 ** -27
            return x
        reduced = -1
    else:
        x = abs(x)
        if ix < 0x3FF30000:                    # |x| < 1.1875
            if ix < 0x3FE60000:                # 7/16 <= |x| < 11/16
                reduced, x = 0, (2.0 * x - 1.0) / (2.0 + x)
            else:                              # 11/16 <= |x| < 19/16
                reduced, x = 1, (x - 1.0) / (x + 1.0)
        elif ix < 0x40038000:                  # |x| < 2.4375
            reduced, x = 2, (x - 1.5) / (1.0 + 1.5 * x)
        else:                                  # 2.4375 <= |x| < 2 ** 66
            reduced, x = 3, -1.0 / x
    z = x * x
    w = z * z
    s1 = z * (_AT[0] + w * (_AT[2] + w * (_AT[4] + w * (_AT[6] + w * (_AT[8] + w * _AT[10])))))
    s2 = w * (_AT[1] + w * (_AT[3] + w * (_AT[5] + w * (_AT[7] + w * _AT[9]))))
    if reduced < 0:
        return x - x * (s1 + s2)
    z = _ATAN_HI[reduced] - ((x * (s1 + s2) - _ATAN_LO[reduced]) - x)
    return -z if hx < 0 else z


def js_atan2(y, x) -> float:
    """V8's Math.atan2(y, x), base::ieee754::atan2 (fdlibm's e_atan2.c): the special cases of NaN, x = 1, zeros and
    infinities, then atan(|y / x|) moved into the quadrant of (x, y)."""
    y, x = float(y), float(x)
    hx, lx = _words(x)
    ix = hx & 0x7FFFFFFF
    hy, ly = _words(y)
    iy = hy & 0x7FFFFFFF
    if (ix | ((lx | (-lx & _MASK)) >> 31)) > 0x7FF00000 or (iy | ((ly | (-ly & _MASK)) >> 31)) > 0x7FF00000:
        return x + y                           # x or y is NaN
    if ((hx - 0x3FF00000) | lx) == 0:          # x = 1.0
        return _atan(y)
    m = ((hy >> 31) & 1) | ((hx >> 30) & 2)    # 2 * sign(x) + sign(y)
    if (iy | ly) == 0:                         # y = 0
        return (y, y, _PI + _TINY, -_PI - _TINY)[m]
    if (ix | lx) == 0:                         # x = 0
        return -_PI_O_2 - _TINY if hy < 0 else _PI_O_2 + _TINY
    if ix == 0x7FF00000:                       # x is infinite
        if iy == 0x7FF00000:
            return (_PI_O_4 + _TINY, -_PI_O_4 - _TINY, 3.0 * _PI_O_4 + _TINY, -3.0 * _PI_O_4 - _TINY)[m]
        return (0.0, -0.0, _PI + _TINY, -_PI - _TINY)[m]
    if iy == 0x7FF00000:                       # y is infinite
        return -_PI_O_2 - _TINY if hy < 0 else _PI_O_2 + _TINY
    k = (iy - ix) >> 20
    if k > 60:                                 # |y / x| > 2 ** 60
        z = _PI_O_2 + 0.5 * _PI_LO
        m &= 1
    elif hx < 0 and k < -60:                   # 0 > |y| / x > -2 ** -60
        z = 0.0
    else:
        z = _atan(abs(y / x))                  # y / x is safe here
    if m == 0:
        return z
    if m == 1:
        return -z
    if m == 2:
        return _PI - (z - _PI_LO)
    return (z - _PI_LO) - _PI


# fdlibm's tables of k_sin.c, k_cos.c and e_rem_pio2.c (V8's base::ieee754), each checked against its hex words
_S = (-1.66666666666666324348e-01,           # S1 0xBFC55555 0x55555549
      8.33333333332248946124e-03,            # S2 0x3F811111 0x1110F8A6
      -1.98412698298579493134e-04,           # S3 0xBF2A01A0 0x19C161D5
      2.75573137070700676789e-06,            # S4 0x3EC71DE3 0x57B1FE7D
      -2.50507602534068634195e-08,           # S5 0xBE5AE5E6 0x8A2B9CEB
      1.58969099521155010221e-10)            # S6 0x3DE5D93A 0x5ACFD57C
_C = (4.16666666666666019037e-02,            # C1 0x3FA55555 0x5555554C
      -1.38888888888741095749e-03,           # C2 0xBF56C16C 0x16C15177
      2.48015872894767294178e-05,            # C3 0x3EFA01A0 0x19CB1590
      -2.75573143513906633035e-07,           # C4 0xBE927E4F 0x809C52AD
      2.08757232129817482790e-09,            # C5 0x3E21EE9E 0xBDB4B1C4
      -1.13596475577881948265e-11)           # C6 0xBDA8FAE9 0xBE8838D4
_INVPIO2 = 6.36619772367581382433e-01        # 53 bits of 2 / pi 0x3FE45F30 0x6DC9C883
_PIO2_1 = 1.57079632673412561417e+00         # the first 33 bits of pi / 2 0x3FF921FB 0x54400000
_PIO2_1T = 6.07710050650619224932e-11        # pi / 2 - _PIO2_1 0x3DD0B461 0x1A626331
_PIO2_2 = 6.07710050630396597660e-11         # the second 33 bits 0x3DD0B461 0x1A600000
_PIO2_2T = 2.02226624879595063154e-21        # pi / 2 - (_PIO2_1 + _PIO2_2) 0x3BA3198A 0x2E037073
_PIO2_3 = 2.02226624871116645580e-21         # the third 33 bits 0x3BA3198A 0x2E000000
_PIO2_3T = 8.47842766036889956997e-32        # pi / 2 - (_PIO2_1 + _PIO2_2 + _PIO2_3) 0x397B839A 0x252049C1
_NPIO2_HW = (0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C, 0x4025FDBB, 0x402921FB,
             0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C, 0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB,
             0x403AB41B, 0x403C463A, 0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C,
             0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB, 0x404858EB, 0x404921FB)
_MEDIUM_HW = 0x413921FB                      # the medium path's last high word, about |x| = 1.647e6


def _from_words(high: int, low: int) -> float:
    """fdlibm's INSERT_WORDS: the double of the high word high (as unsigned 32 bits) and the low word low."""
    return struct.unpack("<d", struct.pack("<Q", ((high & _MASK) << 32) | (low & _MASK)))[0]


def _kernel_sin(x: float, y: float, iy: int) -> float:
    """fdlibm's __kernel_sin: sin(x + y) for |x + y| <= pi / 4, y the tail of a reduced argument (iy 0 when y is
    0), by an odd polynomial."""
    ix = _words(x)[0] & 0x7FFFFFFF
    if ix < 0x3E400000:                        # |x| < 2 ** -27, where (int) x is 0
        return x
    z = x * x
    v = z * x
    r = _S[1] + z * (_S[2] + z * (_S[3] + z * (_S[4] + z * _S[5])))
    if iy == 0:
        return x + v * (_S[0] + z * r)
    return x - ((z * (0.5 * y - v * r) - y) - v * _S[0])


def _kernel_cos(x: float, y: float) -> float:
    """fdlibm's __kernel_cos: cos(x + y) for |x + y| <= pi / 4, by an even polynomial, with the term qx split off
    for |x| >= 0.3."""
    ix = _words(x)[0] & 0x7FFFFFFF
    if ix < 0x3E400000:                        # |x| < 2 ** -27, where (int) x is 0
        return 1.0
    z = x * x
    r = z * (_C[0] + z * (_C[1] + z * (_C[2] + z * (_C[3] + z * (_C[4] + z * _C[5])))))
    if ix < 0x3FD33333:                        # |x| < 0.3
        return 1.0 - (0.5 * z - (z * r - x * y))
    qx = 0.28125 if ix > 0x3FE90000 else _from_words(ix - 0x00200000, 0)     # |x| > 0.78125, else x / 4
    hz = 0.5 * z - qx
    a = 1.0 - qx
    return a - (hz - (z * r - x * y))


def _rem_pio2(x: float) -> tuple[int, float, float]:
    """fdlibm's __ieee754_rem_pio2 for a finite x up to its medium path: (n, y0, y1) with x - n pi / 2 = y0 + y1 in
    [-pi / 4, pi / 4]. ValueError past the medium path, the high word 0x413921FB (about |x| = 1.647e6, although
    fdlibm's comment names 2 ** 19 x pi / 2), whose large-argument reduction is not ported."""
    hx = _words(x)[0]
    ix = hx & 0x7FFFFFFF
    if ix <= 0x3FE921FB:                       # |x| ~<= pi / 4: no reduction
        return 0, x, 0.0
    if ix < 0x4002D97C:                        # |x| < 3 pi / 4: n = +-1
        sign = 1.0 if hx > 0 else -1.0
        z = x - sign * _PIO2_1
        if ix != 0x3FF921FB:                   # 33 + 53 bits of pi are enough
            y0 = z - sign * _PIO2_1T
            return int(sign), y0, (z - y0) - sign * _PIO2_1T
        z -= sign * _PIO2_2                    # near pi / 2: 33 + 33 + 53 bits
        y0 = z - sign * _PIO2_2T
        return int(sign), y0, (z - y0) - sign * _PIO2_2T
    if ix > _MEDIUM_HW:
        raise ValueError(f"{x!r} is past the medium path of V8's sin and cos reduction (|x| about 1.647e6), "
                         "whose large-argument reduction is not ported")
    t = abs(x)
    n = int(t * _INVPIO2 + 0.5)
    fn = float(n)
    r = t - fn * _PIO2_1
    w = fn * _PIO2_1T                          # the first round, good to 85 bits
    if n < 32 and ix != _NPIO2_HW[n - 1]:
        y0 = r - w                             # quick check: no cancellation
    else:
        j = ix >> 20
        y0 = r - w
        if j - ((_words(y0)[0] >> 20) & 0x7FF) > 16:      # a second round, good to 118 bits
            t = r
            w = fn * _PIO2_2
            r = t - w
            w = fn * _PIO2_2T - ((t - r) - w)
            y0 = r - w
            if j - ((_words(y0)[0] >> 20) & 0x7FF) > 49:  # a third round, 151 bits
                t = r
                w = fn * _PIO2_3
                r = t - w
                w = fn * _PIO2_3T - ((t - r) - w)
                y0 = r - w
    y1 = (r - y0) - w
    if hx < 0:
        return -n, -y0, -y1
    return n, y0, y1


def js_sin(x) -> float:
    """V8's Math.sin(x), base::ieee754::sin (fdlibm's s_sin.c): the kernel within pi / 4, NaN for an infinity or NaN,
    else x reduced by n pi / 2 and the kernel of n mod 4. ValueError past the reduction's medium path (_rem_pio2)."""
    x = float(x)
    ix = _words(x)[0] & 0x7FFFFFFF
    if ix <= 0x3FE921FB:
        return _kernel_sin(x, 0.0, 0)
    if ix >= 0x7FF00000:
        return x - x                           # NaN for an infinity or NaN
    n, y0, y1 = _rem_pio2(x)
    q = n & 3
    if q == 0:
        return _kernel_sin(y0, y1, 1)
    if q == 1:
        return _kernel_cos(y0, y1)
    if q == 2:
        return -_kernel_sin(y0, y1, 1)
    return -_kernel_cos(y0, y1)


def js_cos(x) -> float:
    """V8's Math.cos(x), base::ieee754::cos (fdlibm's s_cos.c), with the same reduction and kernels as js_sin."""
    x = float(x)
    ix = _words(x)[0] & 0x7FFFFFFF
    if ix <= 0x3FE921FB:
        return _kernel_cos(x, 0.0)
    if ix >= 0x7FF00000:
        return x - x                           # NaN for an infinity or NaN
    n, y0, y1 = _rem_pio2(x)
    q = n & 3
    if q == 0:
        return _kernel_cos(y0, y1)
    if q == 1:
        return -_kernel_sin(y0, y1, 1)
    if q == 2:
        return -_kernel_cos(y0, y1)
    return _kernel_sin(y0, y1, 1)


# the values of a JSON document as JavaScript reads them, for states.py and parts.py

class _Undefined:
    """JavaScript's undefined: one object, which copy, deepcopy and pickle keep (M2 minor 109)."""
    __slots__ = ()

    def __repr__(self) -> str:
        return "jsnum.UNDEFINED"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "UNDEFINED"                     # pickle stores the module attribute jsnum.UNDEFINED


UNDEFINED = _Undefined()                       # a key that is absent: JavaScript's undefined


def at(seq, i):
    """seq[i] as JavaScript reads an array: None (undefined) unless seq is a list or tuple and i a whole number in
    [0, len(seq)); a bool is no index."""
    if not isinstance(seq, (list, tuple)) or isinstance(i, bool) or not isinstance(i, numbers.Real):
        return None
    i = float(i)
    return seq[int(i)] if i.is_integer() and 0 <= i < len(seq) else None


# ECMAScript's StrWhiteSpaceChar: TAB, VT, FF, ZWNBSP, the Unicode space separators (Zs) and the line terminators
_JS_SPACE = ("\t\v\f\ufeff \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
             "\u202f\u205f\u3000\n\r\u2028\u2029")
_DECIMAL = re.compile(r"[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
_NON_DECIMAL = re.compile(r"0(?:[xX][0-9a-fA-F]+|[oO][0-7]+|[bB][01]+)")


def _string_to_number(s: str) -> float:
    """ECMAScript's StringToNumber: white space and line terminators dropped at both ends, "" 0, an optional sign
    with a decimal literal or Infinity its value, an unsigned 0x, 0o or 0b integer literal its value (both rounded to
    the nearest double, ties to even), anything else NaN."""
    s = s.strip(_JS_SPACE)
    if s == "":
        return 0.0
    if _DECIMAL.fullmatch(s):
        return float(s.replace("Infinity", "inf"))
    if _NON_DECIMAL.fullmatch(s):
        value = int(s[2:], {"x": 16, "o": 8, "b": 2}[s[1].lower()])
        try:
            return float(value)
        except OverflowError:                  # past the largest double: Infinity, as for a decimal literal
            return math.inf
    return math.nan


def js_number(x) -> float:
    """JavaScript's Number(x) for the values of a JSON document: UNDEFINED NaN, None (null) 0, a bool 0 or 1, a number
    as a float, a string as StringToNumber reads it (_string_to_number). TypeError for any other value."""
    if x is UNDEFINED:
        return math.nan
    if x is None:
        return 0.0
    if isinstance(x, numbers.Real):
        return float(x)
    if isinstance(x, str):
        return _string_to_number(x)
    raise TypeError(f"no JavaScript number for a {type(x).__name__}")


def truthy(v) -> bool:
    """JavaScript's truthiness of a JSON value: false for UNDEFINED, None (undefined or null), False, 0, NaN and "";
    true for everything else, an empty dict, list or tuple included."""
    if v is UNDEFINED:
        return False
    if v is None or isinstance(v, bool):
        return bool(v)
    if isinstance(v, numbers.Real):
        return not (v == 0 or math.isnan(v))
    if isinstance(v, str):
        return v != ""
    return True
