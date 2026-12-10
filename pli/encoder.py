"""PLI encoder (reference, Python/numpy)."""
import numpy as np

from . import common as C

KR, KB = 0.299, 0.114


def rgb_to_ycc(rgb):
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return [y, cb, cr]


def pad(img, m=C.SB):
    h, w = img.shape
    H, W = -(-h // m) * m, -(-w // m) * m
    return np.pad(img, ((0, H - h), (0, W - w)), mode="edge")


def block_dct(plane, n):
    H, W = plane.shape
    b = plane.reshape(H // n, n, W // n, n).transpose(0, 2, 1, 3)
    D = C.DCT[n]
    return np.einsum("ki,abij,lj->abkl", D, b, D, optimize=True)


class Enc:
    def __init__(self, params, tables, lam_mult=0.3, theta=0.27, chroma_w=1.0, aq_thresholds=(0.3, 0.65, 1.4)):
        self.p = params
        self.tables = tables
        self.S = params.s16 / 16.0
        self.lam0 = lam_mult * self.S ** 2
        self.lam = self.lam0
        self.aq_thresholds = aq_thresholds
        self.mult = 1.0
        self.theta = theta
        self.cw = [1.0, chroma_w, chroma_w]
        self.steps = {(pc, n): params.ac_steps(pc, n).flatten()[C.ZZ_FLAT[n]] for pc in (0, 1) for n in (8, 16, 32)}
        self.dcst = {(pc, n): params.dc_step(pc, n) for pc in (0, 1) for n in (8, 16, 32)}
        self.bias = {(pc, n): np.array([params.bias[pc][b] for b in C.BAND[n]]) / 32.0 for pc in (0, 1) for n in (8, 16, 32)}
        # per-context symbol cost tables
        self.cost = [t.cost for t in tables]
        self.bias_stats = np.zeros((2, C.N_BANDS, 2))

    # ---------------------------------------------------------------- block quantization
    def quant_block(self, zz, pc, n, nzb, final=False):
        """zz: AC+DC coefficients in zig-zag order. Returns (q (int array, DC slot unused), D_ac, R_ac)."""
        st = self.steps[(pc, n)] * self.mult
        a = np.abs(zz)
        q = np.floor(a / st + self.theta).astype(np.int64)
        q[0] = 0
        bias = self.bias[(pc, n)]
        nzpos = np.nonzero(q)[0]
        D0 = float((zz[1:] ** 2).sum())
        if len(nzpos) == 0:
            return q, D0, self._eob_cost(pc, n, 1, nzb)
        rec = np.where(q > 0, (q - bias) * st, 0.0)
        delta = (a - rec) ** 2 - a ** 2
        band = C.BAND[n]
        nn = n * n
        best_J = D0 * 1.0 + self.lam * self._eob_cost(pc, n, 1, nzb)
        best_t = 0
        R = 0.0
        D = D0
        prev = 0
        for j, k in enumerate(nzpos):
            run = k - prev - 1
            pos = prev + 1
            while run >= 16:
                R += self.cost[C.ac_ctx(pc, n, band[pos], nzb)][C.ZRL]
                run -= 16
                pos += 16
            m = int(q[k])
            size = m.bit_length()
            sc = min(size, C.N_SC)
            R += self.cost[C.ac_ctx(pc, n, band[pos], nzb)][run * C.N_SC + sc - 1]
            R += size + (size - 5 if size >= C.N_SC else 0)  # mantissa+sign, unary escape
            D += delta[k]
            prev = k
            eob = self._eob_cost(pc, n, k + 1, nzb) if k + 1 < nn else 0.0
            J = D + self.lam * (R + eob)
            if J < best_J:
                best_J, best_t = J, j + 1
        if best_t < len(nzpos):
            q[nzpos[best_t]:] = 0
        kept = nzpos[:best_t]
        Dk = D0 + float(delta[kept].sum())
        if final:
            s = np.sign(zz[kept])
            for k in kept:
                b = band[k]
                self.bias_stats[pc, b, 0] += q[k] - a[k] / st[k]
                self.bias_stats[pc, b, 1] += 1
            q[kept] = (q[kept] * s).astype(np.int64)
        return q, Dk, (best_J - Dk) / self.lam

    def _eob_cost(self, pc, n, pos, nzb):
        return self.cost[C.ac_ctx(pc, n, C.BAND[n][pos], nzb)][C.EOB]

    def dc_rate(self, pc, res):
        sc = C.size_cat(res)
        return self.cost[C.dc_ctx(pc, min(2, (sc + 1) // 2))][sc] + sc

    # ---------------------------------------------------------------- top level
    def encode(self, rgb):
        h, w = rgb.shape[:2]
        planes = [pad(x) for x in rgb_to_ycc(rgb)]
        H, W = planes[0].shape
        coefs = {(p, n): block_dct(planes[p], n) for p in range(3) for n in (8, 16, 32)}
        # chroma-from-luma factors from 8x8 AC energy correlation (original luma as proxy)
        y8 = coefs[(0, 8)].copy()
        y8[..., 0, 0] = 0
        ks = []
        for p in (1, 2):
            c8 = coefs[(p, 8)].copy()
            c8[..., 0, 0] = 0
            k = float((c8 * y8).sum() / max(1e-9, (y8 * y8).sum()))
            ks.append(int(np.clip(round(k * 64), -128, 127)))
        self.p.kcb, self.p.kcr = ks
        kf = [0.0, ks[0] / 64.0, ks[1] / 64.0]

        cy8, cx8 = H // 8, W // 8
        dcg = np.zeros((3, cy8, cx8), dtype=np.int64)
        scg = np.zeros((3, cy8, cx8), dtype=np.int64)
        nzg = np.zeros((3, cy8, cx8), dtype=np.int64)
        mean8 = [planes[p].reshape(cy8, 8, cx8, 8).mean(axis=(1, 3)) for p in range(3)]
        events = []

        def nb_ctx(grid, p, cy, cx):
            L_ = grid[p, cy, cx - 1] if cx > 0 else None
            A_ = grid[p, cy - 1, cx] if cy > 0 else None
            if L_ is not None and A_ is not None:
                return (L_ + A_ + 1) >> 1
            return L_ if L_ is not None else (A_ if A_ is not None else 0)

        def zz_of(p, n, by, bx):
            return coefs[(p, n)][by, bx].flatten()[C.ZZ_FLAT[n]]

        def rd_block(n, by, bx):
            """Approximate J for coding block (n, by, bx) in all planes."""
            J = 0.0
            cy, cx = by * n // 8, bx * n // 8
            for p in range(3):
                pc = 0 if p == 0 else 1
                zz = zz_of(p, n, by, bx)
                if p:
                    zz = zz - kf[p] * np.concatenate([[0.0], zz_of(0, n, by, bx)[1:]])
                pre = int((np.floor(np.abs(zz[1:]) / (self.steps[(pc, n)][1:] * self.mult) + self.theta) > 0).sum())
                nzb = C.nz_bucket(min(63, (pre * 64 + n * n // 2) // (n * n)))
                _, D, R = self.quant_block(zz, pc, n, nzb)
                ds = self.dcst[(pc, n)]
                idx = round(zz[0] / ds)
                ref = mean8[p][cy, cx - 1] if cx > 0 else (mean8[p][cy - 1, cx] if cy > 0 else 0.0)
                pred = round(ref * n / ds)
                D += (zz[0] - idx * ds) ** 2
                R += self.dc_rate(pc, idx - pred)
                J += self.cw[p] * D + self.lam * R
            return J

        def emit_block(n, by, bx):
            cy, cx = by * n // 8, bx * n // 8
            c8 = n // 8
            yrec = None
            for p in range(3):
                pc = 0 if p == 0 else 1
                zz = zz_of(p, n, by, bx)
                if p:
                    zz = zz - kf[p] * yrec
                # DC
                ds = self.dcst[(pc, n)]
                idx = int(round(zz[0] / ds))
                if cy == 0 and cx == 0:
                    pred = 0
                elif cy == 0:
                    pred = dcg[p, cy, cx - 1]
                elif cx == 0:
                    pred = dcg[p, cy - 1, cx]
                else:
                    pred = C.med(dcg[p, cy, cx - 1], dcg[p, cy - 1, cx], dcg[p, cy - 1, cx - 1])
                res = idx - int(pred)
                sc = C.size_cat(res)
                t = nb_ctx(scg, p, cy, cx)
                b = 0 if t == 0 else 1 if t <= 2 else 2
                events.append(("s", C.dc_ctx(pc, b), sc))
                if sc:
                    events.append(("r", res if res > 0 else res + (1 << sc) - 1, sc))
                # AC
                nzb = C.nz_bucket(nb_ctx(nzg, p, cy, cx))
                q, _, _ = self.quant_block(zz, pc, n, nzb, final=True)
                nzpos = np.nonzero(q)[0]
                band = C.BAND[n]
                prev = 0
                for k in nzpos:
                    run = k - prev - 1
                    pos = prev + 1
                    while run >= 16:
                        events.append(("s", C.ac_ctx(pc, n, band[pos], nzb), C.ZRL))
                        run -= 16
                        pos += 16
                    v = int(q[k])
                    m = abs(v)
                    size = m.bit_length()
                    sc_ = min(size, C.N_SC)
                    events.append(("s", C.ac_ctx(pc, n, band[pos], nzb), run * C.N_SC + sc_ - 1))
                    if size >= C.N_SC:
                        events.append(("r", ((1 << (size - C.N_SC)) - 1) << 1, size - C.N_SC + 1))
                    if size > 1:
                        events.append(("r", m - (1 << (size - 1)), size - 1))
                    events.append(("r", 1 if v < 0 else 0, 1))
                    prev = k
                if prev + 1 < n * n:
                    events.append(("s", C.ac_ctx(pc, n, band[prev + 1], nzb), C.EOB))
                nnz = len(nzpos)
                dcg[p, cy:cy + c8, cx:cx + c8] = idx
                scg[p, cy:cy + c8, cx:cx + c8] = sc
                nzg[p, cy:cy + c8, cx:cx + c8] = min(63, (nnz * 64 + n * n // 2) // (n * n))
                if p == 0:
                    st = self.steps[(0, n)] * self.mult
                    bias = self.bias[(0, n)]
                    yrec = np.where(q != 0, np.sign(q) * (np.abs(q) - bias) * st, 0.0)
                    yrec[0] = 0.0

        # Adaptive quantization (encoder-only decision; the decoder just reads a 2-bit level).
        # Activity = COUNT of luma 8x8 AC coefficients that survive quantization at the base step
        # (an L0 count, no norm, no logarithm), compared with the image's median count through a
        # fixed ratio-threshold table. Deliberately avoids norm/log-based activity measures
        # (see research/patent-landscape.md, US11363268B2) and max/min-activity interpolation
        # (US8817884B2).
        ac = coefs[(0, 8)]
        st8 = self.p.ac_steps(0, 8)
        sig = (np.abs(ac) >= st8 * (1.0 - self.theta))
        sig[..., 0, 0] = False
        cnt = sig.sum(axis=(2, 3)).reshape(H // C.SB, 4, W // C.SB, 4).sum(axis=(1, 3)).astype(np.float64)
        ratio = (cnt + 4.0) / (np.median(cnt) + 4.0)
        aql = np.digitize(ratio, self.aq_thresholds)          # 0..3
        for sy in range(H // C.SB):
            for sx in range(W // C.SB):
                lvl = int(aql[sy, sx])
                self.mult = C.AQ_MULT[lvl]
                self.lam = self.lam0 * self.mult ** 2
                bits = self.lam  # cost of one split flag (1 bit)
                events.append(("r", lvl, 2))
                j32 = rd_block(32, sy, sx)
                quads = []
                jsplit = bits
                for qy in range(2):
                    for qx in range(2):
                        by, bx = sy * 2 + qy, sx * 2 + qx
                        j16 = rd_block(16, by, bx) + bits
                        j8 = sum(rd_block(8, by * 2 + a, bx * 2 + b) for a in range(2) for b in range(2)) + bits
                        quads.append(j8 < j16)
                        jsplit += min(j16, j8)
                if j32 + bits <= jsplit:
                    events.append(("r", 0, 1))
                    emit_block(32, sy, sx)
                else:
                    events.append(("r", 1, 1))
                    for i, (qy, qx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                        by, bx = sy * 2 + qy, sx * 2 + qx
                        events.append(("r", 1 if quads[i] else 0, 1))
                        if quads[i]:
                            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                                emit_block(8, by * 2 + a, bx * 2 + b)
                        else:
                            emit_block(16, by, bx)
        self.events = events
        payload = C.encode_events(events, self.tables)
        return self.p.pack(w, h) + payload

    def measured_bias(self):
        out = [[4] * C.N_BANDS, [4] * C.N_BANDS]
        for pc in range(2):
            for b in range(C.N_BANDS):
                s, n = self.bias_stats[pc, b]
                if n > 0:
                    out[pc][b] = int(np.clip(round(s / n * 32), 0, 15))
        return out


def default_lw16(s16):
    """Luma frequency-weighting slope as a function of step size (tuned on Kodak 3/8/19):
    flat-ish at fine steps, steep at coarse steps. Sent in the header, so decoders don't care."""
    lo, hi = np.log(50.0), np.log(250.0)
    t = float(np.clip((np.log(s16) - lo) / (hi - lo), 0.0, 1.0))
    return int(round(32 + t * (144 - 32)))


def encode(rgb, s16, tables, passes=2, **kw):
    kw.setdefault("lw16", default_lw16(s16))
    p = C.Params(s16=s16, **{k: v for k, v in kw.items() if k in ("lw16", "cmul16", "cw16", "dcw16", "tableset", "dbk")})
    ekw = {k: v for k, v in kw.items() if k in ("lam_mult", "theta", "chroma_w", "aq_thresholds")}
    for i in range(passes):
        e = Enc(p, tables, **ekw)
        data = e.encode(rgb)
        if i + 1 < passes:
            p.bias = e.measured_bias()
    return data, e
