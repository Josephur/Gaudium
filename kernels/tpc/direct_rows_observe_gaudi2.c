// After the target drains, project its first row onto the observer's
// one-row wire format. Slots are opened in row and then router order.
// The anchor has eight distinct experts, so it owns the first position
// in each of the first eight slots at every decode width.
//
// routes: 32,768 u32 words, covering one complete Compact arena.
// offsets: 40 u32 word offsets into that arena, one per layer.
// planes: 32 x 40 u32. Half a cache line is padding between layers.
// slots: 8, 16, 32 or 64. One index point owns one layer.
void main(tensor routes, tensor offsets, tensor planes, unsigned slots)
{
    const int begin = get_index_space_offset()[0];
    const int end = begin + get_index_space_size()[0];
    for (int l = begin; l < end; ++l) {
        if ((unsigned)l >= 40u) continue;
        unsigned off = (unsigned)s_i32_ld_g(gen_addr(((int5){l, 0, 0, 0, 0}), offsets));
        // TODO(rusty-bends-overhaul): Both train spans fit the drained
        // arena. Neither a route word nor a count is used as an address.
        const int width = (slots >= 8u) & (slots <= 64u) & ((slots & (slots - 1u)) == 0u);
        for (int j = 0; j < 8; ++j) {
            int entry = 0;
            if (width && off <= 32768u - 2u * slots) {
                const int i = (int)off + j;
                unsigned a = (unsigned)s_i32_ld_g(gen_addr(((int5){i, 0, 0, 0, 0}), routes));
                unsigned b = (unsigned)s_i32_ld_g(gen_addr(((int5){i + (int)slots, 0, 0, 0, 0}), routes));
                unsigned n = a >> 16;
                if ((a == b) & (n > 0u) & (n <= (slots >> 3)) & ((a & 65535u) < 256u)) {
                    entry = (int)(65536u | (a & 255u));
                }
            }
            // Zero makes the unmodified observer report a gap on any
            // malformed or discordant pair, even if the low bytes agree.
            s_i32_st_g(gen_addr(((int5){j, l, 0, 0, 0}), planes), entry);
            s_i32_st_g(gen_addr(((int5){j + 8, l, 0, 0, 0}), planes), entry);
        }
    }
}
