// The slots of the routed experts for steps of 1 to 8 rows, shared by the planners of direct_rows_plan_gaudi2.c and
// direct_rows_plan8_gaudi2.c (rows by expert) and by the one-row builds of the two gathers.
#pragma once
#ifdef DIRECT_ONE_ROW
// One row: its routes are of eight different experts, so route k has slot k to itself and nothing is grouped. Writes the places,
// the counts and the words of both products, and returns whether the ids are ones an expert has.
static inline bool plan_one_row(tensor rid, tensor pos, tensor compact_words, tensor scnt, unsigned offset)
{
    // The eight ids are asked for together: they are in one cache line.
    int id[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) id[k] = s_i32_ld_g(gen_addr(((int5){k, 0, 0, 0, 0}), rid));
    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other
    // ID publishes no position, no count and one refused word per projection.
    unsigned any = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) any |= (unsigned)id[k];
    const bool good = any < 256u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int word = good ? (0x10000 | id[k]) : k == 0 ? 0x0001ffff : 0;
        s_i32_st_g(gen_addr(((int5){(int)offset + k, 0, 0, 0, 0}), compact_words), word);
        s_i32_st_g(gen_addr(((int5){(int)offset + 8 + k, 0, 0, 0, 0}), compact_words), word);
        s_i32_st_g(gen_addr(((int5){k, 0, 0, 0, 0}), pos), good ? k : -1);
        s_i32_st_g(gen_addr(((int5){k, 0, 0, 0, 0}), scnt), good ? 1 : 0);
    }
    return good;
}
#else
__local__ int OPEN[256];
__local__ int WORD[64];
__local__ int IDS[64];
#include "direct_rows_from.h"
#ifdef DIRECT_ROWS_FROM
#define ROWS_FROM_ARG tensor from,
#define ROWS_FROM from,
#else
#define ROWS_FROM_ARG
#define ROWS_FROM
#endif

// Groups the routes of T rows: writes pos[k, t] = slot * T + row and leaves `rows << 16 | expert` of each slot in WORD.
// Returns the slots in use, or -1 for an ID that no expert has.
// TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other ID publishes no position, no count and one refused
// word per projection.
static inline int slots_of_rows(tensor rid, tensor pos, ROWS_FROM_ARG int T)
{
    unsigned any = 0;
    READ_FROM(T)
    for (int t = 0; t < T; ++t) {
        // (the routes of a row are in one cache line, so they are asked for together)
        int id[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) id[k] = ROUTE(k, t);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { any |= (unsigned)id[k]; IDS[8 * t + k] = id[k] & 255; }
    }
    const bool good = any < 256u;
    // Row by row, route by route. Join the open slot of the expert, or
    // open the next slot when it has none or its slot holds T rows.
    int used = 0;
    for (int i = 0; i < 8 * T; ++i) {
        int p = -1;
        if (good) {
            const int id = IDS[i];
            // OPEN starts with any values: an entry counts only where it names a slot that this expert opened.
            // TODO(rusty-bends-overhaul): a stale entry never joins a row to the slot of another expert.
            int s = OPEN[id];
            int word = (unsigned)s < (unsigned)used ? WORD[s] : -1;
            if ((word & 0xffff) != id || (word >> 16) == T) {
                s = used++;
                OPEN[id] = s;
                word = id;
            }
            p = s * T + (word >> 16);
            WORD[s] = word + 0x10000;
        }
        s_i32_st_g(gen_addr(((int5){i & 7, i >> 3, 0, 0, 0}), pos), p);
    }
    return good ? used : -1;
}

// The word of slot s. One row of expert 0xffff: the firmware latches its table fault and completes the slot as a null descriptor.
static inline int word_of_slot(int s, int used) { return s < used ? WORD[s] : used < 0 && s == 0 ? 0x0001ffff : 0; }
static inline int rows_of_slot(int s, int used) { return s < used ? WORD[s] >> 16 : 0; }
#endif
