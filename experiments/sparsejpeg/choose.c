/* Select an AC path in zigzag order. All arrays use contiguous blocks of 64. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void choose_ac(const int16_t *source, size_t blocks, const int16_t *step,
               const uint8_t *bits, double price, int work, int16_t *out) {
    for (size_t b = 0; b < blocks; b++, source += 64, out += 64) {
        double cost[64] = {0};
        int prev[64], at[64] = {0}, levels[64], used = 1, tail = 0;
        double best_end = price * bits[0];
        out[0] = (int16_t)lround((double)source[0] / step[0]);
        for (int i = 1; i < 64; i++) {
            out[i] = 0;
            int magnitude = abs(source[i]), q = step[i],
                nearest = (magnitude + q / 2) / q;
            if (!nearest)
                continue;
            int category = 0;
            for (int v = nearest; v; v >>= 1)
                category++;
            double best = HUGE_VAL;
            int selected = nearest, predecessor = 0;
            /* Compare the nearest level with the largest in the cheaper
               category. Distortion is relative to coding the coefficient as
               zero. */
            for (int option = 0; option < 2; option++) {
                int k = category - option;
                if (!k)
                    break;
                int value = option ? (1 << k) - 1 : nearest;
                double delta =
                    (double)value * q * (value * q - 2.0 * magnitude);
                for (int p = 0; p < used; p++) {
                    int gap = i - at[p] - 1;
                    int rate =
                        (gap / 16) * bits[240] + bits[(gap % 16) * 16 + k] + k;
                    /* Penalize symbol dispatch and long Huffman codes in work
                       mode. Also price waking up a block that could decode as
                       DC only. */
                    int overhead =
                        work ? 3 + 4 * (bits[(gap % 16) * 16 + k] > 8) +
                                   6 * (p == 0)
                             : 0;
                    double trial = cost[p] + delta + price * (rate + overhead);
                    if (trial < best) {
                        best = trial;
                        selected = value;
                        predecessor = p;
                    }
                }
            }
            at[used] = i;
            prev[used] = predecessor;
            cost[used] = best;
            levels[used] = source[i] < 0 ? -selected : selected;
            double finish = best + (i == 63 ? 0 : price * bits[0]);
            if (finish < best_end) {
                best_end = finish;
                tail = used;
            }
            used++;
        }
        while (tail) {
            out[at[tail]] = (int16_t)levels[tail];
            tail = prev[tail];
        }
    }
}
