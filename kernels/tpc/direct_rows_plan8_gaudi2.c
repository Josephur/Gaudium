// T=8, and with -DROWS_BELOW_8 T=5..7. One invocation emits one train of 8 T words. The owner
// issues two identical launches at disjoint destinations and owns two
// pairs of position and count vectors.
//   rid            i32 {8, T}             router IDs, ascending per row
//   pos            i32 {8, T}             pos[k, t] = slot * T + row
//   compact_words  u32 {offset + 8 T}    one train of route words
//   scnt           i32 {8 T}              live rows of each slot
// Index space {1}. Scalar: the word offset of the publication (< 32).
// Only scalar global loads and stores, as in the Wave planner. No special
// function, so no lookup table and no small-VLM launch.
__local__ int OPEN[256];
__local__ int CNT[64];
__local__ int EXP[64];
#include "direct_rows_from.h"

#if defined(DIRECT_ROWS_FROM)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor from, unsigned offset)
#else
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, unsigned offset)
#endif
{
    // The descriptor starts at the preceding 128-byte boundary. Store
    // precisely 8 T words and leave the prefix and every other layer intact.
    if (offset >= 32u) return;
    const int T = get_dim_size(rid, 1);
    const int S = 8 * T;
#if defined(ROWS_BELOW_8)
    if (T < 5 || T > 7) return;
#else
    if (T != 8) return;
#endif

    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word per launch.
    int bad = 0;
    READ_FROM(T)
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int id = ROUTE(k, t);
            bad |= (id < 0) | (id > 255);
        }
    }
    for (int e = 0; e < 256; ++e) OPEN[e] = -1;
    for (int s = 0; s < S; ++s) { CNT[s] = 0; EXP[s] = 0; }

    // Row by row, route by route. Join the open slot of the expert, or
    // open the next slot when it has none or its slot holds T rows.
    int used = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int5 at = {k, t, 0, 0, 0};
            int p = -1;
            if (!bad) {
                const int id = ROUTE(k, t);
                int s = OPEN[id];
                if (s < 0 || CNT[s] == T) {
                    s = used++;
                    OPEN[id] = s;
                    EXP[s] = id;
                }
                p = s * T + CNT[s];
                CNT[s] += 1;
            }
            s_i32_st_g(gen_addr(at, pos), p);
        }
    }
    for (int s = 0; s < S; ++s) {
        unsigned word = CNT[s] ? (((unsigned)CNT[s]) << 16) | (unsigned)EXP[s] : 0u;
        // One row of expert 0xffff: the firmware latches its table fault
        // and completes the slot as a null descriptor.
        if (bad && s == 0) word = 0x0001ffffu;
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), CNT[s]);
        s_i32_st_g(gen_addr(((int5){(int)offset + s, 0, 0, 0, 0}), compact_words), (int)word);
    }
}
