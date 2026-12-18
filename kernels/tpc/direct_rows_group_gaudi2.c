// One point groups 16, 32 or 64 query rows by expert, keeping up to eight rows
// per output slot. A second program publishes one 64-word projection at
// a time so the two projections can use the same grouping and counts.
__local__ int OPEN[256];
__local__ int WORD[320];

void main(tensor rid, tensor pos, tensor compact_words, tensor scnt)
{
    const int T = get_dim_size(rid, 1);
    if (T != 16 && T != 32 && T != 64) return;
    // TODO(rusty-bends-overhaul): the first slot for each of D experts
    // costs one assignment, each additional slot costs eight more.
    // D + floor((512-D)/8) <= 288. Round up to five 64-slot lists.
    const int S = T == 64 ? 320 : 8 * T;

    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word per launch.
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int id = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            bad |= (id < 0) | (id > 255);
        }
    }
    for (int e = 0; e < 256; ++e) OPEN[e] = -1;
    for (int s = 0; s < S; ++s) WORD[s] = 0;

    // Row by row, route by route. Join the open slot of the expert, or
    // open the next slot when it has none or its slot holds eight rows.
    int used = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int5 at = {k, t, 0, 0, 0};
            int p = -1;
            if (!bad) {
                const int id = s_i32_ld_g(gen_addr(at, rid));
                int s = OPEN[id];
                if (s < 0 || (WORD[s] >> 16) == 8) {
                    s = used++;
                    OPEN[id] = s;
                    WORD[s] = id;
                }
                p = s * 8 + (WORD[s] >> 16);
                WORD[s] += 1 << 16;
            }
            s_i32_st_g(gen_addr(at, pos), p);
        }
    }
    for (int s = 0; s < S; ++s) {
        unsigned word = (unsigned)WORD[s];
        // One row of expert 0xffff: the firmware latches its table fault
        // and completes the slot as a null descriptor.
        if (bad && s == 0) word = 0x0001ffffu;
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), WORD[s] >> 16);
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), compact_words), (int)word);
    }
}
