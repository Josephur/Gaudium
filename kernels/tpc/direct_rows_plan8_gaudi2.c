// The slots of a step of eight rows, with -DROWS_FROM_5 of five to eight. A launch may write 64 route words, so it writes
// those of one product, and direct_rows_copy_list publishes them once more for the other.
//   rid            i32 {8 T}              router IDs, ascending per row
//   pos            i32 {8 T}              pos[8 t + k] = slot * T + row
//   compact_words  u32 {offset + 8 T}    one train of route words
//   scnt           i32 {8 T}              live rows of each slot
// -DLISTED also writes the words, without the offset, to
//   words          i32 {8 T}
// Index space {1}. Scalar: the word offset of the publication (< 32).
// No special function, so no lookup table and no small-VLM launch.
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
    const int T = get_dim_size(rid, 0) >> 3;
#ifdef ROWS_FROM_5
    if (T < 5 || T > 8) return;
#else
    if (T != 8) return;
#endif
    const Slots o = slots_of_rows(rid, ROWS_FROM T);
    put(compact_words, (int)offset, o.word, 8 * T);
    put(pos, 0, o.pos, 8 * T);
    put(scnt, 0, o.count, 8 * T);
#ifdef LISTED
    put(words, 0, o.word, 8 * T);
#endif
}
