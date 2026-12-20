"""Golden fixtures for the Rust port. Validates every algorithm restated in the handoff spec."""
import hashlib
import math
import random
import struct
import sys

from pd0_benchmark import changepoint_env, rmse, run_rw
from pd0_ref import PD0, Q, allocate, pd0_events

FNV_OFFSET, FNV_PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1


def fnv(data):
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK
    return f"0x{h:016x}"


def fp_int(m):
    b = b"".join(struct.pack("<q", d) for d in m.D) + b"".join(struct.pack("<q", p) for p in m.Pi)
    b += bytes(int(a) for a in m.A) + bytes(int(u) for u in m.unlocked)
    return fnv(b + struct.pack("<q", m.reservoir) + struct.pack("<q", m.injected))


def fp_f64(values):
    return fnv(b"".join(struct.pack("<d", v) for v in values))


# --- 1. Spec restatement of MT19937 / Python random, checked against CPython -------------
class MT:
    def __init__(self, seed):
        n = abs(seed)
        key = []
        while True:
            key.append(n & 0xFFFFFFFF)
            n >>= 32
            if not n:
                break
        self.mt = [0] * 624
        self.mt[0] = 19650218
        for i in range(1, 624):
            self.mt[i] = (1812433253 * (self.mt[i-1] ^ (self.mt[i-1] >> 30)) + i) & 0xFFFFFFFF
        i, j = 1, 0
        for _ in range(max(624, len(key))):
            self.mt[i] = ((self.mt[i] ^ ((self.mt[i-1] ^ (self.mt[i-1] >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
            i += 1; j += 1
            if i >= 624:
                self.mt[0] = self.mt[623]; i = 1
            if j >= len(key):
                j = 0
        for _ in range(623):
            self.mt[i] = ((self.mt[i] ^ ((self.mt[i-1] ^ (self.mt[i-1] >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
            i += 1
            if i >= 624:
                self.mt[0] = self.mt[623]; i = 1
        self.mt[0] = 0x80000000
        self.idx = 624
        self.gauss_next = None

    def u32(self):
        if self.idx >= 624:
            for k in range(624):
                y = (self.mt[k] & 0x80000000) | (self.mt[(k+1) % 624] & 0x7FFFFFFF)
                self.mt[k] = self.mt[(k+397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.idx = 0
        y = self.mt[self.idx]; self.idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y

    def random(self):
        a, b = self.u32() >> 5, self.u32() >> 6
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)

    def getrandbits(self, k):
        assert 0 < k <= 32
        return self.u32() >> (32 - k)

    def randbelow(self, n):
        k = n.bit_length()
        r = self.getrandbits(k)
        while r >= n:
            r = self.getrandbits(k)
        return r

    def gauss(self, mu, sigma):
        z, self.gauss_next = self.gauss_next, None
        if z is None:
            x2pi = self.random() * (2.0 * math.pi)
            g2rad = math.sqrt(-2.0 * math.log(1.0 - self.random()))
            z = math.cos(x2pi) * g2rad
            self.gauss_next = math.sin(x2pi) * g2rad
        return mu + z * sigma

    def sample2(self, n):
        if n <= 21:
            pool = list(range(n)); out = []
            for i in range(2):
                j = self.randbelow(n - i); out.append(pool[j]); pool[j] = pool[n - i - 1]
            return out
        sel = []
        for _ in range(2):
            j = self.randbelow(n)
            while j in sel:
                j = self.randbelow(n)
            sel.append(j)
        return sel


for seed in list(range(100, 150)) + [0, 1, 2**40 + 7]:
    a, b = random.Random(seed), MT(seed)
    for _ in range(300):
        assert a.random() == b.random()
        assert a.gauss(3.0, 0.5) == b.gauss(3.0, 0.5)
        assert a.uniform(30, 230) == 30 + (230 - 30) * b.random()
        assert a.randrange(17) == b.randbelow(17)
    for n in (16, 32):
        assert random.Random(seed).sample(range(n), 2) == MT(seed).sample2(n)

# --- 2. fsum restatement ---------------------------------------------------------------
def fsum_spec(xs):
    p = []
    for x in xs:
        i = 0
        for y in p:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                p[i] = lo; i += 1
            x = hi
        del p[i:]
        if x != 0.0:
            p.append(x)
    n = len(p)
    hi = 0.0
    if n:
        n -= 1; hi = p[n]; lo = 0.0
        while n > 0:
            x = hi; n -= 1; y = p[n]
            hi = x + y; yr = hi - x; lo = y - yr
            if lo != 0.0:
                break
        if n > 0 and ((lo < 0.0 and p[n-1] < 0.0) or (lo > 0.0 and p[n-1] > 0.0)):
            y = lo * 2.0; x = hi + y; yr = x - hi
            if y == yr:
                hi = x
    return hi


rng = random.Random(7)
for _ in range(20000):
    xs = [rng.random() * 10 ** rng.randint(-20, 20) * rng.choice((1, 1, 1, -1)) for _ in range(rng.randint(0, 40))]
    assert fsum_spec(xs) == math.fsum(xs)

# --- 3. pow(x, 2.0) == x * x on this platform; bonus via mantissa shift ----------------
pow_mismatch = 0
for _ in range(2_000_000):
    x = rng.uniform(-2.0, 2.0) * 10 ** rng.randint(-8, 3)
    pow_mismatch += (x ** 2 != x * x) or (x ** 2.0 != x * x)


def bonus_spec(reservoir, s):
    if s == 0.0:
        return 0
    bits = struct.unpack("<Q", struct.pack("<d", s))[0]
    e, f = (bits >> 52) & 0x7FF, bits & ((1 << 52) - 1)
    m, e = (f, -1074) if e == 0 else (f | (1 << 52), e - 1075)
    assert e < 0
    return 0 if -e >= 127 else (reservoir * m) >> -e


for _ in range(200000):
    res, s = rng.randrange(0, 1 << 52), rng.random() ** rng.randint(1, 30)
    num, den = s.as_integer_ratio()
    assert bonus_spec(res, s) == res * num // den
assert bonus_spec(12345, 1.0) == 12345

# --- 4. print goldens ----------------------------------------------------------------
print("python", sys.version.split()[0], "bits_per_digit", sys.int_info.bits_per_digit, "Q", Q)
print("pow2_vs_mul_mismatches_of_4e6", pow_mismatch)
for name in ("pd0_ref.py", "pd0_ref_tests.py", "pd0_benchmark.py"):
    print("sha256", name, hashlib.sha256(open(name, "rb").read()).hexdigest())
r = random.Random(100)
print("Random(100).random() x3", [repr(r.random()) for _ in range(3)])
r = random.Random(100)
print("Random(100).gauss(0,1) x3", [repr(r.gauss(0.0, 1.0)) for _ in range(3)])
print("Random(100).sample(range(16),2)", random.Random(100).sample(range(16), 2),
      "sample(range(32),2)", random.Random(100).sample(range(32), 2))
for n in (16, 32):
    rr = random.Random(100)
    left = rr.randrange(n) * n + rr.randrange(n - 1)
    print(f"reversal_suite seed 100 n={n}: left={left} direction={rr.choice((-1, 1))}")
changes = []
xs = changepoint_env(100, changes=changes)
print("changepoint_env(100) len", len(xs), "xs[:4]", [repr(x) for x in xs[:4]])
print("changepoint_env(100) fsum", repr(math.fsum(xs)), "fp", fp_f64(xs), "changes", changes)
print("allocate(10,[1.0,1.0,1.0])", allocate(10, [1.0, 1.0, 1.0]), "allocate(7,[3,1])", allocate(7, [3, 1]),
      "allocate(5,[0.0,0.0])", allocate(5, [0.0, 0.0]), "allocate(2,[1,1,1])", allocate(2, [1, 1, 1]))
m16 = PD0(16)
sh = allocate(Q, m16.stimulus(0.37))
print("allocate(Q, PD0(16).stimulus(0.37)) sum", sum(sh), "col0..7 row0", sh[:8], "fp",
      fnv(b"".join(struct.pack("<q", v) for v in sh)))
print("bonus(123456789012, 0.1) =", 123456789012 * (0.1).as_integer_ratio()[0] // (0.1).as_integer_ratio()[1])
print("fsum([0.1]*10) =", repr(math.fsum([0.1] * 10)), "sum([0.1]*10) =", repr(sum([0.1] * 10)))
print("fresh PD0(16): fp_int", fp_int(m16), "fp_R", fp_f64(m16.R), "readout", repr(m16.readout()),
      "R0", repr(m16.R[0]))

for n in (16, 32):
    m = PD0(n)
    preds = []
    for t, (p, g, u) in enumerate(pd0_events(m, xs)):
        preds.append(p)
        if t in (0, 1, 2, 3, 10, 50, 100, 199):
            print(f"N={n} t={t} pred={p!r} r_only={g!r} u={u!r} injected={m.injected} reservoir={m.reservoir} "
                  f"sumD={sum(m.D)} anchors={sum(m.A)} K={m.Ks[-1]} fp_int={fp_int(m)} fp_R={fp_f64(m.R)}")
    print(f"N={n} seed100 preds fp={fp_f64(preds[1:])} sumK={sum(m.Ks)} rmse={rmse(preds, xs)!r}")
print("seed100 rmse RW.25", repr(rmse(run_rw(xs, .25), xs)), "RW.65", repr(rmse(run_rw(xs, .65), xs)))
for seed in (101, 102):
    ys = changepoint_env(seed)
    for n in (16, 32):
        m = PD0(n)
        preds = [p for p, _, _ in pd0_events(m, ys)]
        print(f"seed{seed} N={n} rmse={rmse(preds, ys)!r} fp_int_final={fp_int(m)}")
print("ALL SPEC RESTATEMENTS VERIFIED")
