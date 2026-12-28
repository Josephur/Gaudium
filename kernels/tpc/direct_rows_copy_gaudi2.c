// The route words of a list, one per physical work descriptor, once more to where a train reads them.
//   words          u32 {n}            what the planner listed
//   published      u32 {offset + n}   starts at the preceding cache line, whose prefix is owned by the operation before
// Index space {1}. Scalar: the word offset of the publication (< 32). -DWORDS=n publishes n of them, WORDS=0 the whole list.
#ifndef WORDS
#define WORDS 64
#endif
void main(tensor words, tensor published, unsigned offset)
{
    // TODO(rusty-bends-overhaul): only the aligned prefix plus the words are addressable. Preserve both the prefix and all
    // trailing words.
    const int n = WORDS ? WORDS : get_dim_size(words, 0);
    if (offset >= 32u || n < 1 || n > 64) return;
    v_u32_st_tnsr_partial((int5){(int)offset, 0, 0, 0, 0}, published, v_u32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, words), n - 1, 0);
}
