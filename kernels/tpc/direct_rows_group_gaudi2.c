// One point groups the query rows of a step by expert, keeping up to SLOT_ROWS rows per output
// slot. A second program publishes one 64-word projection at a time so the two projections can
// use the same grouping and counts. The base object takes 16, 32 or 64 rows, eight to a slot.
// Wider prompt tiles are grouped on every core (direct_rows_share_gaudi2.c).
// -DDIRECT_GROUP_TRIM builds a T=64-only variant that reads packed `sp_rp_first`
// (`cur0`) to skip routing padded tail rows [active_T..64) (writing pos = -1).
// -DROWS_BY_8 takes the other multiples of eight rows below 64: 24, 40, 48 and 56.
#define SLOT_ROWS 8
#define MAX_SLOTS 320
__local__ int OPEN[256];
__local__ int WORD[MAX_SLOTS];
#include "direct_rows_from.h"

#if defined(DIRECT_GROUP_TRIM)
void main(tensor rid, tensor cur0, tensor pos, tensor compact_words, tensor scnt)
#elif defined(DIRECT_ROWS_FROM)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor from)
#else
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt)
#endif
{
    const int T = get_dim_size(rid, 1);
#if defined(DIRECT_GROUP_TRIM)
    if (T != 64) return;
    // TODO(rusty-bends-overhaul): fail-safe decode of packed sp_rp_first (`cur0`),
    // matching direct_gdn_f32rc_gaudi2.o; 0, negative, or >64 falls back to all 64 rows.
    const int S = 320;
    const int first_raw = s_i32_ld_g(gen_addr(((int5){0, 0, 0, 0, 0}), cur0));
    const int valid_pack = (first_raw >= 0);
    const int raw_commit = valid_pack ? (int)(((unsigned int)first_raw >> 24) & 0x7Fu) : 0;
    const int active_T = (raw_commit > 0 && raw_commit <= T) ? raw_commit : T;
#else
#if defined(ROWS_BY_8)
    if (T < 24 || T > 56 || T % 8 != 0 || T == 32) return;
#else
    if (T != 16 && T != 32 && T != 64) return;
#endif
    // TODO(rusty-bends-overhaul): the first slot for each of D experts
    // costs one assignment, each additional slot costs eight more.
    // D + floor((512-D)/8) <= 288. Round up to five 64-slot lists.
#if defined(ROWS_BY_8)
    const int S = T == 24 ? 192 : 320;
#else
    const int S = T == 64 ? 320 : 8 * T;
#endif
#endif

    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word in the first list.
    int bad = 0;
    READ_FROM(T)
#if defined(DIRECT_GROUP_TRIM)
    for (int t = 0; t < active_T; ++t) {
#else
    for (int t = 0; t < T; ++t) {
#endif
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int id = ROUTE(k, t);
            bad |= (id < 0) | (id > 255);
        }
    }
#pragma unroll 8
    for (int e = 0; e < 256; ++e) OPEN[e] = 0;
#pragma unroll 8
    for (int s = 0; s < S; ++s) WORD[s] = 0;

    // OPEN is the next position within the expert's current slot.
    // A multiple of eight marks either an unseen expert or a full slot.
    int used = 0;
    for (int t = 0; t < T; ++t) {
        int id[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#if defined(DIRECT_GROUP_TRIM)
            id[k] = t < active_T ? ROUTE(k, t) : 0;
#else
            id[k] = ROUTE(k, t);
#endif
        }
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            const int5 at = {k, t, 0, 0, 0};
            int p = -1;
#if defined(DIRECT_GROUP_TRIM)
            if (!bad && t < active_T) {
#else
            if (!bad) {
#endif
                const int e = id[k];
                const int next = OPEN[e];
                const int row = next & (SLOT_ROWS - 1);
                p = row == 0 ? used * SLOT_ROWS : next;
                used += row == 0;
                OPEN[e] = p + 1;
                WORD[p / SLOT_ROWS] = e | ((row + 1) << 16);
            }
            s_i32_st_g(gen_addr(at, pos), p);
        }
    }
#pragma unroll 8
    for (int s = 0; s < S; ++s) {
        unsigned word = (unsigned)WORD[s];
        // One row of expert 0xffff: the firmware latches its table fault
        // and completes the slot as a null descriptor.
        if (bad && s == 0) word = 0x0001ffffu;
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), WORD[s] >> 16);
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), compact_words), (int)word);
    }
}
