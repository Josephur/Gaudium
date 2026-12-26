// Qwen4 BF16 verify with T rows (1..4). A single point groups the 8 T routed
// assignments by expert and publishes the words of both projections.
//   rid            i32 {8, T}             router IDs, ascending per row
//   pos            i32 {8, T}             pos[k, t] = slot * T + row
//   compact_words  u32 {offset + 16 T}    W12 words, then the same W3 words
//   scnt           i32 {8 T}              live rows of each slot
// -DPROJECTIONS=n (n > 2, products stored in pieces) publishes the words n times: 8 T n <= 64.
// -DLISTED=T plans exactly T rows (0: any number of them) and also writes the published words, without the offset, to
//   words          i32 {8 T PROJECTIONS}  for the launches that publish the other projections or read the experts
// Index space {1}. Scalar: the word offset of the publication (< 32).
// Only scalar global loads and stores, as in the Wave planner. No special
// function, so no lookup table and no small-VLM launch.
#ifndef PROJECTIONS
#define PROJECTIONS 2
#endif
#include "direct_rows_slots.h"

#ifdef LISTED
#define LIST_ARG tensor words,
#else
#define LIST_ARG
#endif
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, LIST_ARG ROWS_FROM_ARG unsigned offset)
{
    // The descriptor starts at the preceding 128-byte boundary. Store
    // precisely 16 T words and leave the prefix and every other layer intact.
    if (offset >= 32u) return;
    const int T = get_dim_size(rid, 1);
    const int S = 8 * T;
#if defined(LISTED) && LISTED > 0
    if (T != LISTED || S * PROJECTIONS > 64) return;
#elif PROJECTIONS > 2
    if (T < 1 || S * PROJECTIONS > 64) return;
#else
    if (T < 1 || T > 4) return;
#endif
    const int used = slots_of_rows(rid, pos, ROWS_FROM T);
    for (int s = 0; s < S; ++s) {
        const int word = word_of_slot(s, used);
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), rows_of_slot(s, used));
        #pragma unroll
        for (int p = 0; p < PROJECTIONS; ++p) {
            s_i32_st_g(gen_addr(((int5){(int)offset + p * S + s, 0, 0, 0, 0}), compact_words), word);
#ifdef LISTED
            s_i32_st_g(gen_addr(((int5){p * S + s, 0, 0, 0, 0}), words), word);
#endif
        }
    }
}
