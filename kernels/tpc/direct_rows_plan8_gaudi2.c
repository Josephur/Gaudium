// T=8, with -DROWS_BELOW_8 T=5..7 and with -DROWS_FROM_5 T=5..8. One invocation emits one train of 8 T words. The owner
// issues two identical launches at disjoint destinations and owns two
// pairs of position and count vectors.
//   rid            i32 {8, T}             router IDs, ascending per row
//   pos            i32 {8, T}             pos[k, t] = slot * T + row
//   compact_words  u32 {offset + 8 T}    one train of route words
//   scnt           i32 {8 T}              live rows of each slot
// -DLISTED also writes the train's words, without the offset, to
//   words          i32 {8 T}
// Index space {1}. Scalar: the word offset of the publication (< 32).
// Only scalar global loads and stores, as in the Wave planner. No special
// function, so no lookup table and no small-VLM launch.
#include "direct_rows_slots.h"

#ifdef LISTED
#define LIST_ARG tensor words,
#else
#define LIST_ARG
#endif
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, LIST_ARG ROWS_FROM_ARG unsigned offset)
{
    // The descriptor starts at the preceding 128-byte boundary. Store
    // precisely 8 T words and leave the prefix and every other layer intact.
    if (offset >= 32u) return;
    const int T = get_dim_size(rid, 1);
#if defined(ROWS_BELOW_8)
    if (T < 5 || T > 7) return;
#elif defined(ROWS_FROM_5)
    if (T < 5 || T > 8) return;
#else
    if (T != 8) return;
#endif
    const int used = slots_of_rows(rid, pos, ROWS_FROM T);
    for (int s = 0; s < 8 * T; ++s) {
        const int word = word_of_slot(s, used);
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), rows_of_slot(s, used));
        s_i32_st_g(gen_addr(((int5){(int)offset + s, 0, 0, 0, 0}), compact_words), word);
#ifdef LISTED
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), words), word);
#endif
    }
}
