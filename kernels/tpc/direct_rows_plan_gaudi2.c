// Qwen4 BF16 verify with T rows (1..4). A single point groups the 8 T routed
// assignments by expert and publishes the words of both projections.
//   rid            i32 {8, T}             router IDs, ascending per row
//   pos            i32 {8, T}             pos[k, t] = slot * T + row
//   compact_words  u32 {offset + 16 T}    W12 words, then the same W3 words
//   scnt           i32 {8 T}              live rows of each slot
// -DPROJECTIONS=n (n > 2, products stored in pieces) publishes the words n times: 8 T n <= 64.
// -DLISTED=T plans exactly T rows and also writes the published words, without the offset, to
//   words          i32 {8 T PROJECTIONS}  for the launches that publish the other projections
// Index space {1}. Scalar: the word offset of the publication (< 32).
// Only scalar global loads and stores, as in the Wave planner. No special
// function, so no lookup table and no small-VLM launch.
#ifndef PROJECTIONS
#define PROJECTIONS 2
#endif
__local__ int OPEN[256];
__local__ int CNT[32];
__local__ int EXP[32];
#include "direct_rows_from.h"

#if defined(DIRECT_ROWS_FROM)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor from, unsigned offset)
#elif defined(LISTED)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor words, unsigned offset)
#else
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, unsigned offset)
#endif
{
    // The descriptor starts at the preceding 128-byte boundary. Store
    // precisely 16 T words and leave the prefix and every other layer intact.
    if (offset >= 32u) return;
    const int T = get_dim_size(rid, 1);
    const int S = 8 * T;
#if defined(LISTED)
    if (T != LISTED || S * PROJECTIONS > 64) return;
#elif PROJECTIONS > 2
    if (T < 1 || S * PROJECTIONS > 64) return;
#else
    if (T < 1 || T > 4) return;
#endif

    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word per projection.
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
#ifdef LISTED
        for (int p = 0; p < PROJECTIONS; ++p) s_i32_st_g(gen_addr(((int5){p * S + s, 0, 0, 0, 0}), words), (int)word);
#endif
#if PROJECTIONS > 2
        for (int p = 1; p < PROJECTIONS; ++p) s_i32_st_g(gen_addr(((int5){(int)offset + p * S + s, 0, 0, 0, 0}), compact_words), (int)word);
#else
        s_i32_st_g(gen_addr(((int5){(int)offset + S + s, 0, 0, 0, 0}), compact_words), (int)word);
#endif
    }
}
