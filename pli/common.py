"""Shared definitions for the PLI still-image codec (format version 1).

Everything here is normative: the C decoder (decoder/plidec.c) mirrors it exactly.

Pipeline: RGB -> YCbCr (JFIF) 4:4:4 -> 32x32 superblocks split into 32/16/8 DCT blocks
-> dead-zone quantization -> DC DPCM (MED predictor on an 8x8-cell grid) and AC run/size
tokens -> static context-selected tANS with built-in tables.
Decoder extras: per-band reconstruction bias; frequency-domain chroma-from-luma.
"""
import math
import numpy as np

MAGIC = b"PLI1"
AQ_MULT = (0.70, 0.84, 1.0, 1.19)   # per-superblock AC step multipliers (2-bit level)
SB = 32                     # superblock size
TABLE_LOG = 11              # tANS state bits
L = 1 << TABLE_LOG

# ---- AC token alphabet: (run 0..15, sizeclass 1..6) -> run*6 + sc-1 ; EOB ; ZRL -------------
N_SC = 6
EOB = 16 * N_SC             # 96
ZRL = EOB + 1               # 97
AC_ALPHA = ZRL + 1          # 98
DC_ALPHA = 16               # residual size category 0..15

N_BANDS = 5
N_NZB = 4
N_AC_CTX = 2 * 2 * N_BANDS * N_NZB      # pc(2) x sizeclass(2) x band(5) x nz bucket(4) = 80
N_DC_CTX = 2 * 3
N_CTX = N_AC_CTX + N_DC_CTX


def zigzag(n):
    """Generalised JPEG zig-zag: list of (row, col)."""
    out = []
    for s in range(2 * n - 1):
        lo, hi = max(0, s - n + 1), min(s, n - 1)
        rows = range(hi, lo - 1, -1) if s % 2 == 0 else range(lo, hi + 1)
        out.extend((r, s - r) for r in rows)
    return out


ZZ = {n: np.array(zigzag(n)) for n in (8, 16, 32)}
ZZ_FLAT = {n: ZZ[n][:, 0] * n + ZZ[n][:, 1] for n in ZZ}


def band_of(k, n):
    kn = (k * 64) // (n * n)
    if kn <= 2:
        return 0
    if kn <= 5:
        return 1
    if kn <= 14:
        return 2
    if kn <= 27:
        return 3
    return 4


BAND = {n: np.array([band_of(k, n) for k in range(n * n)]) for n in ZZ}


def nz_bucket(a):
    return 0 if a == 0 else 1 if a <= 2 else 2 if a <= 6 else 3


def ac_ctx(pc, n, band, nzb):
    return ((pc * 2 + (0 if n == 8 else 1)) * N_BANDS + band) * N_NZB + nzb


def dc_ctx(pc, b):
    return N_AC_CTX + pc * 3 + b


def dct_matrix(n):
    m = np.zeros((n, n))
    for k in range(n):
        a = math.sqrt((1 if k == 0 else 2) / n)
        for i in range(n):
            m[k, i] = a * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return m


DCT = {n: dct_matrix(n) for n in (8, 16, 32)}


class Params:
    """Header parameters (all stored as small integers)."""

    def __init__(self, s16=160, lw16=144, cmul16=16, cw16=48, dcw16=16, kcb=0, kcr=0, tableset=0, bias=None, dbk=48):
        self.s16, self.lw16, self.cmul16, self.cw16, self.dcw16 = s16, lw16, cmul16, cw16, dcw16
        self.kcb, self.kcr, self.tableset = kcb, kcr, tableset
        self.dbk = dbk
        self.bias = bias if bias is not None else [[4] * N_BANDS, [4] * N_BANDS]  # units of 1/32

    def pack(self, w, h):
        b = bytearray(MAGIC)
        b += int(w).to_bytes(2, "little") + int(h).to_bytes(2, "little")
        b += int(self.s16).to_bytes(2, "little")
        b += bytes([self.lw16, self.cmul16, self.cw16, self.dcw16])
        b += int(self.kcb).to_bytes(1, "little", signed=True) + int(self.kcr).to_bytes(1, "little", signed=True)
        b += bytes([self.tableset])
        nib = self.bias[0] + self.bias[1]
        for i in range(0, 10, 2):
            b.append((nib[i] & 15) | ((nib[i + 1] & 15) << 4))
        b.append(self.dbk)
        return bytes(b)

    HEADER_SIZE = 23
    DBK_OFFSET = 22

    def ac_steps(self, pc, n):
        """Quantizer step per natural-order coefficient of an n x n block (AC; DC entry unused)."""
        u = np.arange(n)
        fr2 = (u[:, None] ** 2 + u[None, :] ** 2) / float(n * n)
        S = self.s16 / 16.0
        if pc == 0:
            st = S * (1.0 + (self.lw16 / 16.0) * fr2)
        else:
            st = S * (self.cmul16 / 16.0) * (1.0 + (self.cw16 / 16.0) * fr2)
        return st

    def dc_step(self, pc, n):
        S = self.s16 / 16.0
        st = S * (self.dcw16 / 16.0) * (n / 8.0)
        if pc == 1:
            st *= self.cmul16 / 16.0
        return st


def med(a, b, c):
    if c >= max(a, b):
        return min(a, b)
    if c <= min(a, b):
        return max(a, b)
    return a + b - c


def size_cat(v):
    return int(abs(int(v))).bit_length()


# ------------------------------------ tANS ------------------------------------------------

def normalize(counts, total=L):
    """Counts -> frequencies summing to `total`, each >= 1."""
    counts = np.asarray(counts, dtype=np.float64)
    n = len(counts)
    if counts.sum() <= 0:
        counts = np.ones(n)
    p = counts / counts.sum()
    f = np.maximum(1, np.floor(p * (total - n) + 0.5).astype(np.int64) + 1)
    # fix the sum on the largest entries
    diff = total - int(f.sum())
    order = np.argsort(-f)
    i = 0
    while diff != 0:
        j = order[i % n]
        if diff > 0:
            f[j] += 1
            diff -= 1
        elif f[j] > 1:
            f[j] -= 1
            diff += 1
        i += 1
    return f


def spread(freq):
    step = (L >> 1) + (L >> 3) + 3
    tab = np.zeros(L, dtype=np.int64)
    pos = 0
    for s, f in enumerate(freq):
        for _ in range(int(f)):
            tab[pos] = s
            pos = (pos + step) & (L - 1)
    return tab


class TansTable:
    def __init__(self, freq):
        self.freq = np.asarray(freq, dtype=np.int64)
        assert self.freq.sum() == L and (self.freq >= 1).all()
        sp = spread(self.freq)
        nxt = self.freq.copy()
        self.enc = [np.zeros(int(f), dtype=np.int64) for f in self.freq]
        for u in range(L):
            s = sp[u]
            nx = nxt[s]
            nxt[s] += 1
            self.enc[s][nx - self.freq[s]] = u + L
        self.cost = -np.log2(self.freq / L)  # bits per symbol (approx.)


def load_tables(path):
    raw = np.fromfile(path, dtype="<u2")
    assert raw[0] == N_CTX
    out, i = [], 1
    for c in range(N_CTX):
        a = AC_ALPHA if c < N_AC_CTX else DC_ALPHA
        out.append(raw[i:i + a].astype(np.int64))
        i += a
    return out


def save_tables(path, freqs):
    arr = [np.array([N_CTX], dtype="<u2")] + [np.asarray(f, dtype="<u2") for f in freqs]
    np.concatenate(arr).tofile(path)


def default_freqs():
    out = []
    for c in range(N_CTX):
        if c < N_AC_CTX:
            cnt = np.zeros(AC_ALPHA)
            for r in range(16):
                for sc in range(1, N_SC + 1):
                    cnt[r * N_SC + sc - 1] = 2.0 ** (-r * 0.5 - sc)
            cnt[EOB] = 0.3
            cnt[ZRL] = 0.01
        else:
            cnt = np.array([2.0 ** (-abs(s - 2)) for s in range(DC_ALPHA)])
        out.append(normalize(cnt * 1e6))
    return out


def encode_events(events, tables):
    """events in decode order: ('s', ctx, sym) or ('r', value, nbits). Returns bytes."""
    pushes = []
    X = L
    for ev in reversed(events):
        if ev[0] == "r":
            if ev[2]:
                pushes.append((ev[1], ev[2]))
        else:
            t = tables[ev[1]]
            s = ev[2]
            f = int(t.freq[s])
            nb = 0
            while (X >> nb) >= 2 * f:
                nb += 1
            if nb:
                pushes.append((X & ((1 << nb) - 1), nb))
            X = int(t.enc[s][(X >> nb) - f])
    pushes.append((X - L, TABLE_LOG))
    # pack in reverse push order, MSB first
    acc, nacc, out = 0, 0, bytearray()
    for v, nb in reversed(pushes):
        acc = (acc << nb) | v
        nacc += nb
        while nacc >= 8:
            nacc -= 8
            out.append((acc >> nacc) & 0xFF)
        acc &= (1 << nacc) - 1
    if nacc:
        out.append((acc << (8 - nacc)) & 0xFF)
    return bytes(out)
