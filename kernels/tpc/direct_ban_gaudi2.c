// gaudium direct_ban: the logits of `count` neighbouring token ids become the lowest finite bf16 value, in every row, so no pick (arg-max,
// sampler, host) takes them; the rest of the row keeps its bits. A finite value: readers that refuse a row with an infinity accept it.
//  out0 y bf16 {V, T}, updated in place.   V a multiple of 128.   scalars: first, count (count <= 32768).
//  index space {vectors of 128 ids that hold a banned id, T}, from the vector of `first`.
void main(tensor y, int first, int count)
{
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    const ushort128 lane = read_lane_id_2b_b();
    const ushort128 n = (unsigned short)count;
    const short128 bits = (short)0xFF7F;
    const bfloat128 low = *(bfloat128*)&bits;
    const int base = first & ~127;
    for (int b = off[0]; b < off[0] + size[0]; ++b) {
        // lane - rel, modulo 2^16: below count exactly for the banned ids of this vector
        const ushort128 rel = (unsigned short)(first - base - b * 128);
        const ushort128 d = lane - rel;
        for (int t = off[1]; t < off[1] + size[1]; ++t) {
            const int5 c = {base + b * 128, t, 0, 0, 0};
            v_bf16_st_tnsr(c, y, v_bf16_sel_less_u16_b(d, n, low, v_bf16_ld_tnsr_b(c, y)));
        }
    }
}
