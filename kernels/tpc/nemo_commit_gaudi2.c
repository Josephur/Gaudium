// Copy a contiguous range of opaque rows. The host packs {source row, destination row,
// count} into one line of the prompt control slab. One point owns at most 64 words.
// TODO(rusty-bends-overhaul): validated row ranges fit both flat tensors, including a
// final partial vector of FP8 scales. No padding word is stored.
void main(tensor src, tensor control, tensor dst, int words, int src_rows, int dst_rows)
{
    const int5 idx = get_index_space_offset(), size = get_index_space_size();
    const int from = s_i32_ld_g(gen_addr((int5){0}, control));
    const int to = s_i32_ld_g(gen_addr((int5){1}, control));
    const int rows = s_i32_ld_g(gen_addr((int5){2}, control));
    if (words <= 0 || from < 0 || to < 0 || rows <= 0 ||
        rows > src_rows - from ||
        rows > dst_rows - to) return;
    const int n = rows * words;
    for (int i = idx[0]; i < idx[0] + size[0]; ++i) {
        const int off = i * 64;
        if (off >= n) break;
        const int5 a = {from * words + off, 0, 0, 0, 0};
        const int5 b = {to * words + off, 0, 0, 0, 0};
        const int last = n - off < 64 ? n - off - 1 : 63;
        v_i32_st_tnsr_partial(b, dst, v_i32_ld_tnsr_b(a, src), last, 0);
    }
}
