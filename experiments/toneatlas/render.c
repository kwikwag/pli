/* The caller supplies an output buffer of 3*w*h bytes. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

int tone_render(const uint8_t *side, size_t side_size, const uint8_t *plane,
                size_t plane_size, uint32_t w, uint32_t h, unsigned tile,
                unsigned flags, uint8_t *out) {
    unsigned n = flags & 65535, raw = flags >> 16;
    size_t pixels = (size_t)w * h;
    if (!side || !plane || !out || !w || !h || (uint64_t)w * h > 32000000 ||
        !n || n > 256 || tile > 255 || (!tile && n != 1) || raw > 1)
        return -1;
    size_t cols = tile ? (w + tile - 1) / tile : 0;
    size_t groups = tile ? cols * ((h + tile - 1) / tile) : 0;
    size_t side_len = n * 768 + groups;
    uint8_t *meta = malloc(side_len), *gray = raw ? malloc(pixels) : NULL;
    uint8_t *atlas = malloc(n * 768);
    int rc = -1;
    if (!meta || !atlas || (raw && !gray))
        goto done;
    if (ZSTD_decompress(meta, side_len, side, side_size) != side_len)
        goto done;
    if (raw) {
        if (ZSTD_decompress(gray, pixels, plane, plane_size) != pixels)
            goto done;
        plane = gray;
    } else if (plane_size != pixels)
        goto done;
    for (unsigned k = 0; k < n; k++) {
        for (unsigned c = 0; c < 3; c++) {
            uint8_t value = 0;
            for (unsigned y = 0; y < 256; y++) {
                value += meta[(c * n + k) * 256 + y];
                atlas[(k * 256 + y) * 3 + c] = value;
            }
        }
    }
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w;) {
            unsigned k =
                tile ? meta[n * 768 + (y / tile) * cols + x / tile] : 0;
            if (k >= n)
                goto done;
            unsigned span = tile && tile < w - x ? tile : w - x;
            const uint8_t *curve = atlas + k * 768;
            for (unsigned j = 0; j < span; j++) {
                memcpy(out, curve + 3u * (*plane++), 3);
                out += 3;
            }
            x += span;
        }
    }
    rc = 0;
done:
    free(meta);
    free(atlas);
    free(gray);
    return rc;
}

static int integer(const uint8_t **p, const uint8_t *end, uint32_t *result) {
    uint32_t value = 0;
    for (unsigned shift = 0; shift <= 28 && *p < end; shift += 7) {
        unsigned byte = *(*p)++;
        if (shift == 28 && byte > 15)
            return -1;
        value |= (uint32_t)(byte & 127) << shift;
        if (byte < 128) {
            *result = value;
            return 0;
        }
    }
    return -1;
}

int row_render(const uint8_t *src, size_t len, uint32_t w, uint32_t h,
               uint8_t *out) {
    if (!src || !out || !w || !h || (uint64_t)w * h > 32000000)
        return -1;
    unsigned long long size = ZSTD_getFrameContentSize(src, len);
    if (!size || size > 8ull * w * h + 8ull * h)
        return -1;
    uint8_t *ops = malloc((size_t)size);
    if (!ops)
        return -1;
    int rc = -1;
    if (ZSTD_decompress(ops, size, src, len) != size)
        goto done;
    const uint8_t *p = ops, *end = ops + size;
    size_t pitch = 3u * w;
    for (unsigned y = 0; y < h; y++) {
        uint32_t back = 0;
        if (integer(&p, end, &back) || back > y)
            goto done;
        if (back)
            memcpy(out, out - back * pitch, pitch);
        else {
            if (end - p < 3)
                goto done;
            for (unsigned x = 0; x < w; x++)
                memcpy(out + 3 * x, p, 3);
            p += 3;
        }
        uint32_t pos = 0, gap, count;
        for (;;) {
            if (integer(&p, end, &gap))
                goto done;
            if (!gap)
                break;
            if (--gap > w - pos)
                goto done;
            pos += gap;
            if (integer(&p, end, &count) || !count || count > w - pos ||
                (size_t)(end - p) < 3u * count)
                goto done;
            memcpy(out + 3 * pos, p, 3u * count);
            pos += count;
            p += 3u * count;
        }
        out += pitch;
    }
    rc = p == end ? 0 : -1;
done:
    free(ops);
    return rc;
}
