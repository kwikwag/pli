/* PLI reference decoder (format version 1). Mirrors pli/common.py.
 *
 *   plidec <tables.bin> <in.pli> <out.ppm> [iterations]
 *
 * With iterations > 1, decodes repeatedly and prints the best wall time (single thread).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef PROF
#include <x86intrin.h>
static uint64_t T_idct, T_dbk, T_col, T_tot;
#define TIC uint64_t _t0 = __rdtsc();
#define TOC(v) v += __rdtsc() - _t0;
#else
#define TIC
#define TOC(v)
#endif

#define TABLE_LOG 11
#define L (1 << TABLE_LOG)
#define SB 32
#define N_SC 6
#define EOB (16 * N_SC)
#define ZRL (EOB + 1)
#define AC_ALPHA (ZRL + 1)
#define DC_ALPHA 16
#define N_BANDS 5
#define N_NZB 4
#define N_AC_CTX (2 * 2 * N_BANDS * N_NZB)
#define N_DC_CTX 6
#define N_CTX (N_AC_CTX + N_DC_CTX)

typedef struct { uint16_t newx; uint8_t sym; uint8_t nb; } DEnt;

static DEnt dtab[N_CTX][L];

static void build_table(DEnt *t, const uint16_t *freq, int alpha) {
    uint8_t spread[L];
    int step = (L >> 1) + (L >> 3) + 3, pos = 0;
    for (int s = 0; s < alpha; s++)
        for (int i = 0; i < freq[s]; i++) { spread[pos] = (uint8_t)s; pos = (pos + step) & (L - 1); }
    uint32_t next[256];
    for (int s = 0; s < alpha; s++) next[s] = freq[s];
    for (int u = 0; u < L; u++) {
        int s = spread[u];
        uint32_t nx = next[s]++;
        int lg = 31 - __builtin_clz(nx);
        int nb = TABLE_LOG - lg;
        t[u].sym = (uint8_t)s;
        t[u].nb = (uint8_t)nb;
        t[u].newx = (uint16_t)((nx << nb) - L);
    }
}

static int load_tables(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint16_t n;
    if (fread(&n, 2, 1, f) != 1 || n != N_CTX) { fclose(f); return -1; }
    for (int c = 0; c < N_CTX; c++) {
        int a = c < N_AC_CTX ? AC_ALPHA : DC_ALPHA;
        uint16_t fr[256];
        if (fread(fr, 2, (size_t)a, f) != (size_t)a) { fclose(f); return -1; }
        uint32_t sum = 0;
        for (int i = 0; i < a; i++) sum += fr[i];
        if (sum != L) { fclose(f); return -1; }
        build_table(dtab[c], fr, a);
    }
    fclose(f);
    return 0;
}

/* ------------------------------------------------------------------ bit reader (MSB first) */
typedef struct { const uint8_t *p, *end; uint64_t buf; int bits; } BR;

/* Branch-free refill: one unaligned big-endian 64-bit load. The input buffer must have at least
 * 8 readable zero bytes past `end` (decode() callers pad it). */
static inline void br_refill(BR *b) {
    uint64_t v;
    memcpy(&v, b->p, 8);
    v = __builtin_bswap64(v);
    b->buf |= v >> b->bits;
    b->p += (63 - b->bits) >> 3;
    b->bits |= 56;
    if (b->p > b->end) b->p = b->end;
}
static inline uint32_t br_read(BR *b, int n) {
    if (!n) return 0;
    if (b->bits < n) br_refill(b);
    uint32_t v = (uint32_t)(b->buf >> (64 - n));
    b->buf <<= n;
    b->bits -= n;
    return v;
}

/* ------------------------------------------------------------------ format tables */
static int zz[3][1024];      /* zig-zag -> natural index, for n = 8,16,32 */
static uint8_t bandk[3][1024];
static float dct[3][32 * 32]; /* dct[k*n + i] */

static int nidx(int n) { return n == 8 ? 0 : n == 16 ? 1 : 2; }

static int band_of(int k, int n) {
    int kn = (k * 64) / (n * n);
    return kn <= 2 ? 0 : kn <= 5 ? 1 : kn <= 14 ? 2 : kn <= 27 ? 3 : 4;
}

static void init_format(void) {
    for (int t = 0; t < 3; t++) {
        int n = 8 << t, k = 0;
        for (int s = 0; s < 2 * n - 1; s++) {
            int lo = s - n + 1 > 0 ? s - n + 1 : 0, hi = s < n - 1 ? s : n - 1;
            if (s % 2 == 0) for (int r = hi; r >= lo; r--) zz[t][k++] = r * n + (s - r);
            else for (int r = lo; r <= hi; r++) zz[t][k++] = r * n + (s - r);
        }
        for (k = 0; k < n * n; k++) bandk[t][k] = (uint8_t)band_of(k, n);
        for (int kk = 0; kk < n; kk++)
            for (int i = 0; i < n; i++)
                dct[t][kk * n + i] = (float)(sqrt((kk == 0 ? 1.0 : 2.0) / n) * cos(M_PI * (2 * i + 1) * kk / (2.0 * n)));
    }
}

typedef struct {
    int w, h, s16, lw16, cmul16, cw16, dcw16, kc[2], tableset;
    int bias[2][N_BANDS];
    int dbk;
} Hdr;

/* ------------------------------------------------------------------ decoder state */
typedef struct {
    Hdr hd;
    int W, H, cw8, ch8;
    float *plane[3];
    int *dcg[3], *scg[3], *nzg[3];
    int *blk;          /* per 8x8 cell: id of the transform block covering it */
    uint8_t *flat[3];  /* per cell: block had no non-zero AC coefficient in this plane */
    float step[2][3][1024]; /* zig-zag order */
    float dcst[2][3];
    float biasf[2][N_BANDS];
    BR br;
    uint32_t x;
    float coef[1024] __attribute__((aligned(32)));
    float yrec[1024] __attribute__((aligned(32)));
} Dec;

static inline int dsym(Dec *d, int ctx) {
    const DEnt e = dtab[ctx][d->x];
    d->x = e.newx + br_read(&d->br, e.nb);
    return e.sym;
}

static inline int nbctx(const int *g, int cw, int cy, int cx) {
    int hl = cx > 0, ha = cy > 0;
    if (hl && ha) return (g[cy * cw + cx - 1] + g[(cy - 1) * cw + cx] + 1) >> 1;
    if (hl) return g[cy * cw + cx - 1];
    if (ha) return g[(cy - 1) * cw + cx];
    return 0;
}
static inline int nzb_of(int a) { return a == 0 ? 0 : a <= 2 ? 1 : a <= 6 ? 2 : 3; }
static inline int med(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return a + b - c;
}

/* ---- 8-lane vector helpers (GCC/Clang vector extensions; compile to AVX2/NEON/SSE pairs) */
typedef float v8f __attribute__((vector_size(32)));
typedef int32_t v8i __attribute__((vector_size(32)));
static inline v8f ld8(const float *p) { v8f v; memcpy(&v, p, sizeof v); return v; }
static inline void st8(float *p, v8f v) { memcpy(p, &v, sizeof v); }
static inline v8f bc8(float x) { return (v8f){x, x, x, x, x, x, x, x}; }
static inline v8f blend8(v8i m, v8f a, v8f b) { return (v8f)(((v8i)a & m) | ((v8i)b & ~m)); }
static inline v8f abs8(v8f a) { v8i m = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff}; return (v8f)((v8i)a & m); }

/* Inverse DCT: out = D^T * coef * D, touching only coefficient rows <= maxr and columns <= maxc. */
static inline __attribute__((always_inline)) void idct_put(const float *coef, int n, int maxr, int maxc, float *dst, int stride) {
    const float *D = dct[nidx(n)];
    const int NV = n / 8, NVc = maxc / 8 + 1;
    if (maxr == 0 && maxc == 0) { /* DC only: flat block */
        v8f v = bc8(coef[0] * D[0] * D[0]);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < NV; k++) st8(dst + (size_t)i * stride + 8 * k, v);
        return;
    }
    float tmp[32 * 32] __attribute__((aligned(32)));
    /* stage 1: tmp[i][:] = sum_{k<=maxr} D[k][i] * coef[k][:]   (only the first NVc vectors are non-zero).
     * Even/odd symmetry D[k][n-1-i] = (-1)^k D[k][i]: rows i and n-1-i share the even and odd sums. */
    for (int i = 0; i < n / 2; i++) {
        for (int v = 0; v < NVc; v++) {
            v8f ev = bc8(D[i]) * ld8(coef + 8 * v), od = bc8(0.f);
            for (int k = 1; k <= maxr; k += 2) {
                od += bc8(D[k * n + i]) * ld8(coef + k * n + 8 * v);
                if (k + 1 <= maxr) ev += bc8(D[(k + 1) * n + i]) * ld8(coef + (k + 1) * n + 8 * v);
            }
            st8(tmp + i * n + 8 * v, ev + od);
            st8(tmp + (n - 1 - i) * n + 8 * v, ev - od);
        }
    }
    /* stage 2: out[i][:] = sum_{l<=maxc} tmp[i][l] * D[l][:] */
    for (int i = 0; i < n; i++) {
        const float *t = tmp + i * n;
        for (int v = 0; v < NV; v++) {
            v8f acc = bc8(t[0]) * ld8(D + 8 * v);
            for (int l = 1; l <= maxc; l++) acc += bc8(t[l]) * ld8(D + l * n + 8 * v);
            st8(dst + (size_t)i * stride + 8 * v, acc);
        }
    }
}

/* fixed-size wrappers so the compiler specialises the loops for each n */
static void idct8(const float *c, int r, int k, float *d, int s) { idct_put(c, 8, r, k, d, s); }
static void idct16(const float *c, int r, int k, float *d, int s) { idct_put(c, 16, r, k, d, s); }
static void idct32(const float *c, int r, int k, float *d, int s) { idct_put(c, 32, r, k, d, s); }

static const float AQ_MULT[4] = {0.70f, 0.84f, 1.0f, 1.19f};

static void decode_block(Dec *d, int n, int by, int bx, float mult) {
    int t = nidx(n), nn = n * n, c8 = n / 8;
    int cy = by * c8, cx = bx * c8;
    float *coef = d->coef, *yrec = d->yrec;
    int ymaxr = 0, ymaxc = 0;
    for (int p = 0; p < 3; p++) {
        int pc = p ? 1 : 0;
        int *dcg = d->dcg[p], *scg = d->scg[p], *nzg = d->nzg[p];
        int cw = d->cw8;
        /* DC */
        int pred;
        if (cy == 0 && cx == 0) pred = 0;
        else if (cy == 0) pred = dcg[cy * cw + cx - 1];
        else if (cx == 0) pred = dcg[(cy - 1) * cw + cx];
        else pred = med(dcg[cy * cw + cx - 1], dcg[(cy - 1) * cw + cx], dcg[(cy - 1) * cw + cx - 1]);
        int tsc = nbctx(scg, cw, cy, cx);
        int b = tsc == 0 ? 0 : tsc <= 2 ? 1 : 2;
        int sc = dsym(d, N_AC_CTX + pc * 3 + b);
        int res = 0;
        if (sc) {
            int v = (int)br_read(&d->br, sc);
            res = v >= (1 << (sc - 1)) ? v : v - (1 << sc) + 1;
        }
        int idx = pred + res;
        coef[0] = (float)idx * d->dcst[pc][t];
        /* AC */
        int nzb = nzb_of(nbctx(nzg, cw, cy, cx));
        int ctxbase = (pc * 2 + (n == 8 ? 0 : 1)) * N_BANDS;
        int pos = 1, nnz = 0, maxr = 0, maxc = 0;
        const float *st = d->step[pc][t];
        while (pos < nn) {
            int sym = dsym(d, (ctxbase + bandk[t][pos]) * N_NZB + nzb);
            if (sym == EOB) break;
            if (sym == ZRL) { pos += 16; continue; }
            int run = sym / N_SC, size = sym % N_SC + 1;
            pos += run;
            if (size == N_SC) while (br_read(&d->br, 1)) size++;
            uint32_t ms = br_read(&d->br, size);       /* mantissa bits then sign bit */
            int m = (1 << (size - 1)) | (int)(ms >> 1);
            int neg = (int)(ms & 1);
            float v = ((float)m - d->biasf[pc][bandk[t][pos]]) * st[pos] * mult;
            int ni = zz[t][pos];
            coef[ni] = neg ? -v : v;
            int r = ni / n, c = ni % n;
            if (r > maxr) maxr = r;
            if (c > maxc) maxc = c;
            nnz++;
            pos++;
        }
        if (p == 0) {
            for (int r = 0; r <= maxr; r++) memcpy(yrec + r * n, coef + r * n, sizeof(float) * (size_t)(maxc + 1));
            yrec[0] = 0.f;
            ymaxr = maxr; ymaxc = maxc;
        } else if (d->hd.kc[p - 1]) {
            float k = d->hd.kc[p - 1] / 64.f;
            for (int r = 0; r <= ymaxr; r++)
                for (int c = 0; c <= ymaxc; c++) coef[r * n + c] += k * yrec[r * n + c];
            if (ymaxr > maxr) maxr = ymaxr;
            if (ymaxc > maxc) maxc = ymaxc;
        }
        int nzv = (nnz * 64 + nn / 2) / nn;
        if (nzv > 63) nzv = 63;
        for (int yy = 0; yy < c8; yy++)
            for (int xx = 0; xx < c8; xx++) {
                int o = (cy + yy) * cw + cx + xx;
                dcg[o] = idx; scg[o] = sc; nzg[o] = nzv;
                d->flat[p][o] = nnz == 0;
                d->blk[o] = cy * cw + cx;
            }
#ifdef STATS
        { extern long st_cnt[3][4], st_r[3], st_c[3]; int q = (maxr == 0 && maxc == 0) ? 0 : (maxr < 4 && maxc < 4) ? 1 : (maxr < n / 2 && maxc < n / 2) ? 2 : 3;
          st_cnt[t][q]++; st_r[t] += maxr; st_c[t] += maxc; }
#endif
        float *dst = d->plane[p] + (size_t)(by * n) * d->W + bx * n;
        { TIC
#ifdef NOIDCT
        (void)dst;
#else
        if (n == 8) idct8(coef, maxr, maxc, dst, d->W);
        else if (n == 16) idct16(coef, maxr, maxc, dst, d->W);
        else idct32(coef, maxr, maxc, dst, d->W);
#endif
        TOC(T_idct) }
        for (int r = 0; r <= maxr; r++) memset(coef + r * n, 0, sizeof(float) * (size_t)(maxc + 1)); /* keep buffer zero */
    }
}

static int parse_header(const uint8_t *buf, size_t len, Hdr *h) {
    if (len < 23 || memcmp(buf, "PLI1", 4)) return -1;
    h->w = buf[4] | buf[5] << 8;
    h->h = buf[6] | buf[7] << 8;
    h->s16 = buf[8] | buf[9] << 8;
    h->lw16 = buf[10]; h->cmul16 = buf[11]; h->cw16 = buf[12]; h->dcw16 = buf[13];
    h->kc[0] = (int8_t)buf[14]; h->kc[1] = (int8_t)buf[15];
    h->tableset = buf[16];
    for (int i = 0; i < 10; i++) {
        int v = (buf[17 + i / 2] >> ((i & 1) * 4)) & 15;
        h->bias[i / N_BANDS][i % N_BANDS] = v;
    }
    h->dbk = buf[22];
    return 0;
}

/* ------------------------------------------------------------------ post-filter
 * Applied on transform-block edges (8-pixel granularity), vertical edges first, then horizontal.
 * Strength comes from ONE global header value (dbk) and the plane's base step; per-edge choice
 * between a light and a strong filter depends only on whether the decoded blocks on both sides
 * carry any AC energy. No per-block quantizer is used (there is none).
 */
/* Filters 8 independent lines at once. P[0..3] = p3,p2,p1,p0 ; Q[0..3] = q0,q1,q2,q3 (one lane per line). */
static inline void filt8(v8f *P, v8f *Q, float alpha, float beta, float tc, int strong) {
    v8f p3 = P[0], p2 = P[1], p1 = P[2], p0 = P[3], q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3];
    v8f A = bc8(alpha), B = bc8(beta), T = bc8(tc);
    v8i m = (abs8(p0 - q0) < A) & (abs8(p1 - p0) < B) & (abs8(q1 - q0) < B);
    v8f delta = ((q0 - p0) * 4.f + (p1 - q1)) * 0.125f;
    delta = blend8(delta > T, T, delta);
    delta = blend8(delta < -T, -T, delta);
    v8f np0 = blend8(m, p0 + delta, p0), nq0 = blend8(m, q0 - delta, q0), np1 = p1, np2 = p2, nq1 = q1, nq2 = q2;
    if (strong) {
        v8i ms = m & (abs8(p2 - p0) < B) & (abs8(q2 - q0) < B);
        np0 = blend8(ms, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1) * 0.125f, np0);
        np1 = blend8(ms, (p2 + p1 + p0 + q0) * 0.25f, p1);
        np2 = blend8(ms, (2 * p3 + 3 * p2 + p1 + p0 + q0) * 0.125f, p2);
        nq0 = blend8(ms, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2) * 0.125f, nq0);
        nq1 = blend8(ms, (p0 + q0 + q1 + q2) * 0.25f, q1);
        nq2 = blend8(ms, (2 * q3 + 3 * q2 + q1 + q0 + p0) * 0.125f, q2);
    }
    P[1] = np2; P[2] = np1; P[3] = np0; Q[0] = nq0; Q[1] = nq1; Q[2] = nq2;
}

static void deblock(Dec *d, int p) {
    const Hdr *h = &d->hd;
    float S = h->s16 / 16.f * (p ? h->cmul16 / 16.f : 1.f);
    float alpha = h->dbk / 16.f * S / 8.f, beta = alpha * 0.35f, tc = alpha * 0.5f;
    int cw = d->cw8, ch = d->ch8, W = d->W;
    float *pl = d->plane[p];
    const uint8_t *fl = d->flat[p];
    /* vertical edges: 8 rows x (4 left + 4 right) pixels, transposed into lanes */
    for (int cy = 0; cy < ch; cy++)
        for (int cx = 1; cx < cw; cx++) {
            int o = cy * cw + cx;
            if (d->blk[o] == d->blk[o - 1]) continue;
            float *base = pl + (size_t)(cy * 8) * W + cx * 8 - 4;
            float tile[8][8] __attribute__((aligned(32)));
            v8f P[4], Q[4];
            for (int r = 0; r < 8; r++) memcpy(tile[r], base + (size_t)r * W, 32);
            for (int c = 0; c < 4; c++) {
                P[c] = (v8f){tile[0][c], tile[1][c], tile[2][c], tile[3][c], tile[4][c], tile[5][c], tile[6][c], tile[7][c]};
                Q[c] = (v8f){tile[0][c + 4], tile[1][c + 4], tile[2][c + 4], tile[3][c + 4], tile[4][c + 4], tile[5][c + 4], tile[6][c + 4], tile[7][c + 4]};
            }
            filt8(P, Q, alpha, beta, tc, fl[o] && fl[o - 1]);
            for (int r = 0; r < 8; r++) {
                float *row = base + (size_t)r * W;
                row[1] = P[1][r]; row[2] = P[2][r]; row[3] = P[3][r];
                row[4] = Q[0][r]; row[5] = Q[1][r]; row[6] = Q[2][r];
            }
        }
    /* horizontal edges: lanes are 8 adjacent columns, no transpose needed */
    for (int cy = 1; cy < ch; cy++)
        for (int cx = 0; cx < cw; cx++) {
            int o = cy * cw + cx;
            if (d->blk[o] == d->blk[o - cw]) continue;
            float *base = pl + (size_t)(cy * 8) * W + cx * 8;
            v8f P[4], Q[4];
            for (int k = 0; k < 4; k++) { P[k] = ld8(base - (size_t)(4 - k) * W); Q[k] = ld8(base + (size_t)k * W); }
            filt8(P, Q, alpha, beta, tc, fl[o] && fl[o - cw]);
            for (int k = 1; k < 4; k++) st8(base - (size_t)(4 - k) * W, P[k]);
            for (int k = 0; k < 3; k++) st8(base + (size_t)k * W, Q[k]);
        }
}

/* Decodes into rgb (w*h*3). Returns 0 on success. */
static int decode(const uint8_t *buf, size_t len, uint8_t **rgb_out, int *w_out, int *h_out) {
    static Dec d; /* large (coefficient buffers); not reentrant in this prototype */
    memset(&d, 0, sizeof d);
    if (parse_header(buf, len, &d.hd)) return -1;
    Hdr *h = &d.hd;
    d.W = (h->w + SB - 1) / SB * SB;
    d.H = (h->h + SB - 1) / SB * SB;
    d.cw8 = d.W / 8; d.ch8 = d.H / 8;
    float S = h->s16 / 16.f;
    for (int pc = 0; pc < 2; pc++) {
        for (int t = 0; t < 3; t++) {
            int n = 8 << t;
            for (int k = 0; k < n * n; k++) {
                int ni = zz[t][k], u = ni / n, v = ni % n;
                float fr2 = (float)(u * u + v * v) / (float)(n * n);
                d.step[pc][t][k] = pc == 0 ? S * (1.f + h->lw16 / 16.f * fr2)
                                           : S * (h->cmul16 / 16.f) * (1.f + h->cw16 / 16.f * fr2);
            }
            d.dcst[pc][t] = S * (h->dcw16 / 16.f) * (n / 8.f) * (pc ? h->cmul16 / 16.f : 1.f);
        }
        for (int b = 0; b < N_BANDS; b++) d.biasf[pc][b] = h->bias[pc][b] / 32.f;
    }
    size_t cells = (size_t)d.cw8 * d.ch8;
    for (int p = 0; p < 3; p++) {
        d.plane[p] = malloc(sizeof(float) * (size_t)d.W * d.H);
        d.dcg[p] = calloc(cells, sizeof(int));
        d.scg[p] = calloc(cells, sizeof(int));
        d.nzg[p] = calloc(cells, sizeof(int));
        d.flat[p] = calloc(cells, 1);
    }
    d.blk = calloc(cells, sizeof(int));
    d.br.p = buf + 23; d.br.end = buf + len; d.br.buf = 0; d.br.bits = 0;
    d.x = br_read(&d.br, TABLE_LOG);
    for (int sy = 0; sy < d.H / SB; sy++)
        for (int sx = 0; sx < d.W / SB; sx++) {
            float mult = AQ_MULT[br_read(&d.br, 2)];
            if (!br_read(&d.br, 1)) { decode_block(&d, 32, sy, sx, mult); continue; }
            static const int qo[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
            for (int q = 0; q < 4; q++) {
                int by = sy * 2 + qo[q][0], bx = sx * 2 + qo[q][1];
                if (br_read(&d.br, 1))
                    for (int e = 0; e < 4; e++) decode_block(&d, 8, by * 2 + qo[e][0], bx * 2 + qo[e][1], mult);
                else
                    decode_block(&d, 16, by, bx, mult);
            }
        }
#ifndef NODBK
    { TIC
    if (h->dbk) for (int p = 0; p < 3; p++) deblock(&d, p);
    TOC(T_dbk) }
#endif
    int ok = d.x == 0; /* encoder starts in state L -> decoder must end in state 0 */
    uint8_t *rgb = malloc((size_t)h->w * h->h * 3);
    { TIC
#ifdef NOCOLOR
    memset(rgb, 0, (size_t)h->w * h->h * 3);
    for (int y = 0; y < 0; y++) {
#else
    for (int y = 0; y < h->h; y++) {
#endif
        const float *Y = d.plane[0] + (size_t)y * d.W, *Cb = d.plane[1] + (size_t)y * d.W, *Cr = d.plane[2] + (size_t)y * d.W;
        uint8_t *o = rgb + (size_t)y * h->w * 3;
        for (int x = 0; x < h->w; x++) {
            float yy = Y[x] + 128.5f, cb = Cb[x], cr = Cr[x];
            float r = yy + 1.402f * cr, g = yy - 0.344136f * cb - 0.714136f * cr, b = yy + 1.772f * cb;
            r = r < 0.f ? 0.f : r > 255.f ? 255.f : r;
            g = g < 0.f ? 0.f : g > 255.f ? 255.f : g;
            b = b < 0.f ? 0.f : b > 255.f ? 255.f : b;
            o[3 * x] = (uint8_t)(int)r;
            o[3 * x + 1] = (uint8_t)(int)g;
            o[3 * x + 2] = (uint8_t)(int)b;
        }
    }
    TOC(T_col) }
    for (int p = 0; p < 3; p++) { free(d.plane[p]); free(d.dcg[p]); free(d.scg[p]); free(d.nzg[p]); free(d.flat[p]); }
    free(d.blk);
    *rgb_out = rgb; *w_out = h->w; *h_out = h->h;
    return ok ? 0 : 2;
}

#ifdef STATS
long st_cnt[3][4], st_r[3], st_c[3];
#endif
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: plidec tables.bin in.pli out.ppm [iters]\n"); return 1; }
    init_format();
    if (load_tables(argv[1])) { fprintf(stderr, "bad tables\n"); return 1; }
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = calloc((size_t)len + 16, 1); /* zero padding for the bit reader */
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) { fclose(f); return 1; }
    fclose(f);
    int iters = argc > 4 ? atoi(argv[4]) : 1;
    double best = 1e9;
    uint8_t *rgb = NULL;
    int w = 0, h = 0, rc = 0;
    for (int i = 0; i < iters; i++) {
        if (rgb) free(rgb);
        double t0 = now();
#ifdef PROF
        uint64_t c0 = __rdtsc();
#endif
        rc = decode(buf, (size_t)len, &rgb, &w, &h);
#ifdef PROF
        T_tot += __rdtsc() - c0;
#endif
        double t = now() - t0;
        if (t < best) best = t;
        if (rc == -1) { fprintf(stderr, "bad header\n"); return 1; }
    }
    if (rc == 2) fprintf(stderr, "warning: final tANS state mismatch (stream corrupt?)\n");
    FILE *o = fopen(argv[3], "wb");
    fprintf(o, "P6\n%d %d\n255\n", w, h);
    fwrite(rgb, 1, (size_t)w * h * 3, o);
    fclose(o);
    if (iters > 1) printf("%.3f\n", best * 1000.0);
#ifdef PROF
    printf("share: idct %.0f%%  deblock %.0f%%  colour %.0f%%  rest(entropy, dequant, alloc) %.0f%%\n", 100.0*T_idct/T_tot, 100.0*T_dbk/T_tot, 100.0*T_col/T_tot, 100.0*(T_tot-T_idct-T_dbk-T_col)/T_tot);
#endif
#ifdef STATS
    for (int t = 0; t < 3; t++) { long tot = st_cnt[t][0]+st_cnt[t][1]+st_cnt[t][2]+st_cnt[t][3];
      printf("n=%d blocks=%ld dc-only=%ld small(<4)=%ld half=%ld full=%ld avg maxr=%.1f maxc=%.1f\n", 8<<t, tot, st_cnt[t][0], st_cnt[t][1], st_cnt[t][2], st_cnt[t][3], tot? (double)st_r[t]/tot:0, tot? (double)st_c[t]/tot:0); }
#endif
    return rc;
}
