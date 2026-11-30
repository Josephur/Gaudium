/* Differential test of the firmware's index against exhaustive suffix search,
 * including absolute cursor rollover refusal and repeated ring eviction. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "index.h"

int main(void) {
    static struct history_index index;
    static int32_t stream[10000];
    struct history_reply r;
    const uint32_t base = UINT32_MAX - 10000;
    uint32_t random = 3491, hits = 0;
    for (uint32_t i = 0; i < 10000; ++i) {
        random = 1664525u * random + 1013904223u;
        stream[i] = i % 79 < 50 ? (int32_t)(i % 9) : (int32_t)(random >> 28);
        if (i % 257 == 0) stream[i] = -1;
        unsigned want = i % (HISTORY_ROWS + 1);
        assert(gaudium_history_process(&index, i ? HISTORY_APPEND : HISTORY_RESET,
                                       7, base + i, 1, want, &stream[i], &r) == 0);
        uint32_t end = i + 1, lo = end > HISTORY_WINDOW ? end - HISTORY_WINDOW : 0;
        unsigned n = 0;
        for (uint32_t q = i; q >= lo + HISTORY_KEY; --q) {
            int match = 1;
            for (unsigned k = 1; k <= HISTORY_KEY; ++k)
                if (stream[end-k] < 0 || stream[end-k] != stream[q-k]) match = 0;
            if (!match) continue;
            while (n < want && stream[q + n % (end-q)] >= 0) {
                assert(r.ids[n] == stream[q + n % (end-q)]);
                ++n;
            }
            if (n) assert(r.source == base + q);
            break;
        }
        assert(r.epoch == 7 && r.end == base + end && r.count == n);
        hits += n > 0;
    }
    assert(gaudium_history_process(&index, HISTORY_APPEND, 7, UINT32_MAX, 1, 1, stream, &r) == 1);
    assert(gaudium_history_process(&index, HISTORY_APPEND, 8, UINT32_MAX, 0, 1, stream, &r) == 4);
    assert(gaudium_history_process(&index, HISTORY_RESET, 8, 0, 0, 0, stream, &r) == 0);
    assert(r.end == 0 && r.count == 0 && r.epoch == 8);
    printf("10000 indexed queries, %u nonempty, ring eviction and final uint32 cursor passed\n", hits);
}
