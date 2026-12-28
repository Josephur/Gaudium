// The slots of the routed experts for steps of 1 to 8 rows, shared by the planners of direct_rows_plan_gaudi2.c and
// direct_rows_plan8_gaudi2.c (rows by expert) and by the one-row builds of the two gathers.
// The route ids and the positions of all rows are one dimension here, {8 T}, so that one vector holds them.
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
#include "direct_rows_from.h"
#ifdef DIRECT_ROWS_FROM
#define ROWS_FROM_ARG tensor from,
#define ROWS_FROM from,
#else
#define ROWS_FROM_ARG
#define ROWS_FROM
#endif
#define LANE ((int64)V_LANE_ID_32)
#define GROUP(x, g) ({ const int64 x_ = (x); v_i32_mov_dual_group_all_b(x_, 0xFFFFFFFF, g, g, g, g, MkWrA(0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF), x_); })
// Element e of each dual group in its every lane.
#define ELEM(x, e) ({ int64 any_; v_i32_shuffle_b((x), (uchar256)(unsigned char)(((e) & 7) | ((e) >> 3) << 5 | 0x80), 0, any_); })
// The body for every route i of the step, in their order, with those of the vectors a and b in every lane of x and y.
#define EACH_ROUTE(a, x, b, y, body) \
    for (int g = 0; 16 * g < n; ++g) { \
        int64 a_g, b_g; \
        if (g < 2) { if (g == 0) { a_g = GROUP(a, 0); b_g = GROUP(b, 0); } else { a_g = GROUP(a, 1); b_g = GROUP(b, 1); } } \
        else { if (g == 2) { a_g = GROUP(a, 2); b_g = GROUP(b, 2); } else { a_g = GROUP(a, 3); b_g = GROUP(b, 3); } } \
        _Pragma("unroll") for (int e = 0; e < 16; ++e) { const int64 x = ELEM(a_g, e), y = ELEM(b_g, e); body } \
    }

// Lane i of `pos`: the position of route i % 8 of row i / 8. Lane s of `count` and `word`: the live rows of slot s and
// `rows << 16 | expert`, zero for a slot that is not used.
typedef struct { int64 pos, count, word; } Slots;

// Groups the routes of T rows (at most 8). Row by row and route by route, a route joins the open slot of its expert, or opens the
// next slot when it has none or its slot holds T rows. The routes are read at once and never looked at one by one from the memory:
// a round trip there costs more than all of this.
// TODO(rusty-bends-overhaul): Only IDs 0..255 enable a layer. Any other ID publishes no position, no count and one refused
// word per projection.
static inline Slots slots_of_rows(tensor rid, ROWS_FROM_ARG int T)
{
    const int n = 8 * T;
    const int64 lane = LANE;
    int64 id = v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, rid);
#ifdef DIRECT_ROWS_FROM
    // TODO(rusty-bends-overhaul): every row takes the routes of one row of the step.
    {
        const int64 row = v_i32_shr_b(lane, 3);
        int64 of = row, taken = {0};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int64 f = v_i32_ld_tnsr_b((int5){0, t < T ? t : 0, 0, 0, 0}, from);
            f = v_i32_sub_b(ELEM(GROUP(f, 0), 1), 1);
            // (as unsigned numbers, those below zero are past the step too)
            of = v_i32_mov_vb(f, 0, of, v_i32_cmp_eq_vb(row, t, 0, (bool64){0}, v_u32_cmp_less_b((uint64)f, (unsigned)T)));
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int64 two = g < 2 ? (g == 0 ? GROUP(id, 0) : GROUP(id, 1)) : (g == 2 ? GROUP(id, 2) : GROUP(id, 3));
            #pragma unroll
            for (int up = 0; up < 2; ++up) {
                // element k of row 2 g + up in the lanes k and k + 8 of each dual group
                const uchar256 pat = ((read_lane_id_1b_b() >> 2) & 7) | (unsigned char)(up << 5 | 0x80);
                int64 any_;
                taken = v_i32_mov_vb(v_i32_shuffle_b(two, pat, 0, any_), 0, taken, v_i32_cmp_eq_b(of, 2 * g + up));
            }
        }
        id = taken;
    }
#endif
    const bool64 live = v_i32_cmp_less_b(lane, n);
    id = v_i32_mov_vb(id, 0, (int64){0}, live);

    // How many routes before each one are of its expert.
    int64 before = {0}, seen = {0};
    EACH_ROUTE(id, x, id, y, {
        seen = v_i32_or_b(seen, y);
        before = v_i32_add_vb(before, 1, 0, before, v_i32_cmp_eq_vb(id, x, 0, (bool64){0}, v_i32_cmp_grt_b(lane, 16 * g + e)));
    })
    // An expert takes a further slot after every T routes. (More than T are of one expert only where a row names it twice.)
    int64 at = before, key = id;
    #pragma unroll
    for (int b = 0; b < 7; ++b) {
        const bool64 full = v_i32_cmp_geq_b(at, T);
        at = v_i32_sub_vb(at, T, 0, at, full);
        key = v_i32_add_vb(key, 0x100, 0, key, full);
    }
    // The slot that each route opened or joined. A route that opens none looks for a key that nobody has.
    const int64 opens = v_i32_mov_vb(v_i32_sel_eq_i32_b(at, 0, 1, 0), 0, (int64){0}, live);
    const int64 opened = v_i32_sel_eq_i32_b(opens, 1, key, -1);
    int64 used = {0}, slot = -1;
    EACH_ROUTE(opened, x, opens, y, {
        slot = v_i32_sel_eq_i32_b(key, x, used, slot);
        used = v_i32_add_b(used, y);
    })
    slot = v_i32_mov_vb(slot, 0, (int64)-1, live);
    // The rows and the expert of each slot.
    int64 count = {0}, expert = {0};
    EACH_ROUTE(slot, x, id, y, {
        const bool64 mine = v_i32_cmp_eq_b(lane, x);
        count = v_i32_add_vb(count, 1, 0, count, mine);
        expert = v_i32_mov_vb(y, 0, expert, mine);
    })
    // slot * T + at
    #pragma unroll
    for (int b = 0; b < 4; ++b) at = v_i32_add_b(at, v_i32_shl_b(slot, b), 0, at, (T >> b) & 1);

    const bool64 bad = v_u32_cmp_grt_b((uint64)seen, 255u);
    Slots o;
    o.pos = v_i32_mov_vb(-1, 0, at, bad);
    o.count = v_i32_mov_vb(0, 0, count, bad);
    // (one row of expert 0xffff: the firmware latches its table fault and completes the slot as a null descriptor)
    o.word = v_i32_mov_vb(v_i32_sel_eq_i32_b(lane, 0, 0x0001ffff, 0), 0, v_i32_or_b(expert, v_i32_shl_b(count, 16)), bad);
    return o;
}
// The first n lanes of `x` to the elements of `t` from `at` on.
static inline void put(tensor t, int at, int64 x, int n) { v_i32_st_tnsr_partial((int5){at, 0, 0, 0, 0}, t, x, n - 1, 0); }
#endif
