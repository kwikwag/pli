/* Typecase v1. The caller owns the tightly packed RGB24 output buffer. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct { uint8_t row[4][12]; } Stamp;

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static void paint(Stamp *s, unsigned q, const uint8_t *ink) {
    unsigned y = (q >> 1)*2, x = (q & 1)*6;
    memcpy(s->row[y]+x, ink, 6);
    memcpy(s->row[y+1]+x, ink+6, 6);
}

/* Return 0 on success, -1 for malformed input or an insufficient buffer. */
int typecase_decode(const uint8_t *p, size_t len, uint8_t *rgb, size_t cap) {
    if (!p || !rgb || len < 16 || memcmp(p, "TYP1", 4)) return -1;
    size_t w = le32(p+4), h = le32(p+8);
    unsigned inks = p[12] + 256u*p[13], stamps = p[14] + 256u*p[15];
    if (!w || !h || w > cap/3/h || !inks || inks > 256 || stamps > 256) return -1;
    const uint8_t *end = p+len, *ink = p+16;
    if (len-16 < 12u*inks + 4u*stamps) return -1;
    p = ink + 12u*inks;
    Stamp atlas[256], scratch;
    for (unsigned i = 0; i < stamps; ++i) {
        for (unsigned q = 0; q < 4; ++q) {
            unsigned k = *p++;
            if (k >= inks) return -1;
            paint(&atlas[i], q, ink+12*k);
        }
    }
    size_t x = 0, y = 0;
    while (y < h && p < end) {
        unsigned tag = *p++, mode = tag >> 5, count = (tag & 31)+1;
        unsigned stride = mode == 5 ? 4 : mode == 0 ? 1 : 2;
        unsigned repeat = 0;
        if (mode == 6) {
            if (p == end || (repeat = *p++) >= stamps) return -1;
        } else if (mode > 5 || (size_t)(end-p) < stride*count) {
            return -1;
        }
        while (count--) {
            if (y >= h) return -1;
            const Stamp *tile = &scratch;
            if (mode == 6) {
                tile = &atlas[repeat];
            } else if (mode == 5) {
                for (unsigned q = 0; q < 4; ++q) {
                    unsigned k = *p++;
                    if (k >= inks) return -1;
                    paint(&scratch, q, ink+12*k);
                }
            } else {
                unsigned s = *p++;
                if (s >= stamps) return -1;
                tile = &atlas[s];
                if (mode) {
                    unsigned k = *p++;
                    if (k >= inks) return -1;
                    scratch = *tile;
                    paint(&scratch, mode-1, ink+12*k);
                    tile = &scratch;
                }
            }
            size_t cols = w-x < 4 ? w-x : 4, rows = h-y < 4 ? h-y : 4;
            uint8_t *dst = rgb+3*(y*w+x);
            if (cols == 4 && rows == 4) {
                for (unsigned r = 0; r < 4; ++r) memcpy(dst+r*w*3, tile->row[r], 12);
            } else {
                for (unsigned r = 0; r < rows; ++r) memcpy(dst+r*w*3, tile->row[r], 3*cols);
            }
            x += cols;
            if (x == w) { x = 0; y += rows; }
        }
    }
    return y == h && p == end ? 0 : -1;
}
