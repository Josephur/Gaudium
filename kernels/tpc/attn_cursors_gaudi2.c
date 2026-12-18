// gaudium_attn_cursors: the group cursors of a paired 512-row prompt tile's resident attention jobs, written on the card
// by the tile's own query work instead of a host upload before each of its page steps.
//  in0 cursor int32 {1}        the tile's first row position
//  out0 lines int32 {32, G}    one 128-byte line per group: word 0 of line g = cursor - g x rows, the relative cursor
//                              the resident job of group g reads. The other 31 words of each line are not written.
//  scalar: rows (key rows per group)
// Index space {1}: one scalar pass, as gaudium_fpos.
void main(tensor cursor, tensor lines, int rows)
{
    int5 c = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(c, cursor));
    const int groups = get_dim_size(lines, 1);
    for (int g = 0; g < groups; ++g) {
        c[1] = g;
        s_i32_st_g(gen_addr(c, lines), cur - g * rows);
    }
}
