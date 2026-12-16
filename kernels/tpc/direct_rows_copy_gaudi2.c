// One route word per physical work descriptor. The descriptor starts at
// the preceding cache line. The prefix is owned by the preceding operation.
void main(tensor words, tensor published, unsigned offset)
{
    // TODO(rusty-bends-overhaul): only the aligned prefix plus the 64 words
    // are addressable. Preserve both the prefix and all trailing words.
    if (offset >= 32u) return;
    for (int i = 0; i < 64; ++i) {
        const int5 src = {i, 0, 0, 0, 0};
        const int5 dst = {(int)offset + i, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(dst, published), s_i32_ld_g(gen_addr(src, words)));
    }
}
