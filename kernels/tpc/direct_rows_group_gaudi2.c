// One point groups the query rows of a step by expert, keeping up to SLOT_ROWS rows per output
// slot. A second program publishes one 64-word projection at a time so the two projections can
// use the same grouping and counts. The base object takes 16, 32 or 64 rows, eight to a slot.
// -DDIRECT_GROUP_WIDE takes any prompt tile: its width and its number of slots are the sizes of
// its tensors, up to MAX_SLOTS, and the rows of a slot (a power of two up to 64) its scalar.
// -DDIRECT_GROUP_TRIM builds a T=64-only variant that reads packed `sp_rp_first`
// (`cur0`) to skip routing padded tail rows [active_T..64) (writing pos = -1).
#if defined(DIRECT_GROUP_WIDE)
#define MAX_SLOTS 1024
#else
#define SLOT_ROWS 8
#define MAX_SLOTS 320
#endif
__local__ int OPEN[256];
__local__ int WORD[MAX_SLOTS];
#include "direct_rows_from.h"

#if defined(DIRECT_GROUP_TRIM)
void main(tensor rid, tensor cur0, tensor pos, tensor compact_words, tensor scnt)
#elif defined(DIRECT_GROUP_WIDE)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, int slot_rows)
#elif defined(DIRECT_ROWS_FROM)
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor from)
#else
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt)
#endif
{
    const int T = get_dim_size(rid, 1);
#if defined(DIRECT_GROUP_WIDE)
    // TODO(rusty-bends-overhaul): the first slot for each of D <= 256 experts costs one
    // assignment, each further slot slot_rows more: 256 + floor((8T - 256) / slot_rows) slots
    // for T >= 32, which WORD must hold. The lists hold the slots of the experts the model has;
    // rows that need more slots than they have group nothing.
    const int S = get_dim_size(compact_words, 0);
    if (slot_rows != 32 && slot_rows != 64) return;
    const int shift = slot_rows == 64 ? 6 : 5;
    const int full = slot_rows - 1;
    if (T < 64 || (S & 63) != 0 || S > MAX_SLOTS || 256 + ((8 * T - 256) >> shift) > MAX_SLOTS) return;
#elif defined(DIRECT_GROUP_TRIM)
    if (T != 64) return;
    // TODO(rusty-bends-overhaul): fail-safe decode of packed sp_rp_first (`cur0`),
    // matching direct_gdn_f32rc_gaudi2.o; 0, negative, or >64 falls back to all 64 rows.
    const int S = 320;
    const int first_raw = s_i32_ld_g(gen_addr(((int5){0, 0, 0, 0, 0}), cur0));
    const int valid_pack = (first_raw >= 0);
    const int raw_commit = valid_pack ? (int)(((unsigned int)first_raw >> 24) & 0x7Fu) : 0;
    const int active_T = (raw_commit > 0 && raw_commit <= T) ? raw_commit : T;
#else
    if (T != 16 && T != 32 && T != 64) return;
    // TODO(rusty-bends-overhaul): the first slot for each of D experts
    // costs one assignment, each additional slot costs eight more.
    // D + floor((512-D)/8) <= 288. Round up to five 64-slot lists.
    const int S = T == 64 ? 320 : 8 * T;
#endif

#if defined(DIRECT_GROUP_WIDE)
    // One core groups all 8 T assignments before any expert product can start, so the loop is short:
    // OPEN[e] is the position after the expert's last row. A multiple of slot_rows means that it has no
    // slot yet or a full one, and the row opens the next. Loads and stores run eight at a time.
    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word in the first list.
    for (int e = 0; e < 256; ++e) OPEN[e] = 0;
    unsigned any = 0;
    int next = 0;   // slot_rows * slots in use
    int slot = (unsigned)&WORD[0];
    for (int t = 0; t < T; ++t) {
        __global__ int* in = (__global__ int*)gen_addr(((int5){0, t, 0, 0, 0}), rid);
        __global__ int* out = (__global__ int*)gen_addr(((int5){0, t, 0, 0, 0}), pos);
        int id[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) id[k] = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
        unsigned at[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { any |= (unsigned)id[k]; id[k] &= 255; at[k] = (unsigned)&OPEN[0] + 4 * id[k]; }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int p = s_i32_ld_l(at[k]);
            const _Bool open = (p & full) != 0;
            p = s_i32_mov(next, 0, p, open, 1);
            s_i32_st_l(slot, id[k] | slot_rows << 16, 0, open, 1);   // full, until the loop below corrects the open slots
            slot = s_i32_add(slot, 4, 0, slot, open, 1);
            next = s_i32_add(next, slot_rows, 0, next, open, 1);
            s_i32_st_l(at[k], p + 1);
            s_i32_st_g_inc(&out, p);
        }
    }
    const int bad = any > 255 || (next >> shift) > S;   // the union of IDs 0..255 is at most 255, and any other ID has a higher bit
    for (int s = bad ? 0 : next >> shift; s < S; ++s) WORD[s] = 0;
    if (!bad) {
        for (int e = 0; e < 256; ++e) {
            const int last = OPEN[e] - 1;
            if (last >= 0) WORD[last >> shift] = e | ((last & full) + 1) << 16;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            __global__ int* out = (__global__ int*)gen_addr(((int5){0, t, 0, 0, 0}), pos);
#pragma unroll
            for (int k = 0; k < 8; ++k) s_i32_st_g_inc(&out, -1);
        }
    }
#else
    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word in the first list.
    int bad = 0;
    READ_FROM(T)
#if defined(DIRECT_GROUP_TRIM)
    for (int t = 0; t < active_T; ++t) {
#else
    for (int t = 0; t < T; ++t) {
#endif
        for (int k = 0; k < 8; ++k) {
            const int id = ROUTE(k, t);
            bad |= (id < 0) | (id > 255);
        }
    }
    for (int e = 0; e < 256; ++e) OPEN[e] = -1;
    for (int s = 0; s < S; ++s) WORD[s] = 0;

    // Row by row, route by route. Join the open slot of the expert, or
    // open the next slot when it has none or its slot holds SLOT_ROWS rows.
    int used = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int5 at = {k, t, 0, 0, 0};
            int p = -1;
#if defined(DIRECT_GROUP_TRIM)
            if (!bad && t < active_T) {
#else
            if (!bad) {
#endif
                const int id = ROUTE(k, t);
                int s = OPEN[id];
                if (s < 0 || (WORD[s] >> 16) == SLOT_ROWS) {
                    s = used++;
                    OPEN[id] = s;
                    WORD[s] = id;
                }
                p = s * SLOT_ROWS + (WORD[s] >> 16);
                WORD[s] += 1 << 16;
            }
            s_i32_st_g(gen_addr(at, pos), p);
        }
    }
#endif
#if defined(DIRECT_GROUP_WIDE)
    __global__ int* cnt = (__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), scnt);
    __global__ int* word = (__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), compact_words);
    for (int s = 0; s < S; s += 8) {
        int w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = WORD[s + j];
#pragma unroll
        for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&cnt, w[j] >> 16);
        // One row of expert 0xffff: the firmware latches its table fault
        // and completes the slot as a null descriptor.
        if (bad && s == 0) w[0] = 0x0001ffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&word, w[j]);
    }
#else
    for (int s = 0; s < S; ++s) {
        unsigned word = (unsigned)WORD[s];
        // One row of expert 0xffff: the firmware latches its table fault
        // and completes the slot as a null descriptor.
        if (bad && s == 0) word = 0x0001ffffu;
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), scnt), WORD[s] >> 16);
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), compact_words), (int)word);
    }
#endif
}
