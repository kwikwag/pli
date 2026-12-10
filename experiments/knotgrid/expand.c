/* Linear resampling on independent x and y masks. Each input row expands once. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t lo, weight; } Entry;

static int axis(Entry *map, const uint8_t *bits, uint32_t n, uint32_t expected) {
    uint32_t last = 0, count = 0;
    if (!(bits[0] & 1) || !(bits[(n-1)/8] & (1u<<((n-1)%8)))) return -1;
    for (uint32_t i = 0; i < n; ++i) {
        if (!(bits[i/8] & (1u<<(i%8)))) continue;
        for (uint32_t j = last+1; j < i; ++j) {
            map[j] = (Entry){count-1, (uint32_t)((256ULL*(j-last)+(i-last)/2)/(i-last))};
        }
        map[i] = (Entry){count++, 0};
        last = i;
    }
    return count == expected ? 0 : -1;
}

static void row(uint8_t *out, const uint8_t *src, const Entry *map, uint32_t w, uint32_t sw) {
    if (sw == w) { memcpy(out, src, 3u*w); return; }
    for (uint32_t x = 0; x < w; ++x) {
        const uint8_t *a = src+3*map[x].lo;
        unsigned t = map[x].weight;
        if (!t) { memcpy(out+3*x, a, 3); continue; }
        for (unsigned c = 0; c < 3; ++c)
            out[3*x+c] = ((256-t)*a[c]+t*a[3+c]+128)>>8;
    }
}

/* Input is sw*sh RGB triples. Masks are ceil(w/8) and ceil(h/8) bytes.
   Caller supplies room for w*h RGB triples. */
int kg_expand(const uint8_t *src, uint32_t sw, uint32_t sh, const uint8_t *mx,
              const uint8_t *my, uint32_t w, uint32_t h, uint8_t *out) {
    if (!src || !out || !mx || !my || !w || !h || !sw || !sh ||
        sw > w || sh > h || (uint64_t)w*h > 50000000) return -1;
    Entry *xs = malloc(sizeof(*xs)*w), *ys = malloc(sizeof(*ys)*h);
    int result = -1;
    if (!xs || !ys || axis(xs,mx,w,sw) || axis(ys,my,h,sh)) goto done;
    size_t pitch = 3u*w;
    /* Write knot rows directly to their final destination, then fill gaps. */
    uint32_t prev = 0;
    for (uint32_t y = 0; y < h; ++y) {
        if (!(my[y/8] & (1u<<(y%8)))) continue;
        uint8_t *cur = out+y*pitch;
        row(cur, src+(size_t)ys[y].lo*sw*3, xs, w, sw);
        const uint8_t *base = out+prev*pitch;
        for (uint32_t j = prev+1; j < y; ++j) {
            unsigned t = ys[j].weight;
            uint8_t *dst = out+j*pitch;
            for (size_t k = 0; k < pitch; ++k)
                dst[k] = ((256-t)*base[k]+t*cur[k]+128)>>8;
        }
        prev = y;
    }
    result = 0;
done:
    free(xs); free(ys);
    return result;
}
