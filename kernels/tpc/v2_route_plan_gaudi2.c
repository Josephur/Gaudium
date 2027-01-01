// v2_route_plan_gaudi2.c: device-side ascending-ID expert router & compact 4-word slot_meta
// planner for V2 FP8-143 SRAM-B living-row MoE across all widths T = 1..=4,096 (zero host
// round-trips, zero read-back of stored outputs, zero integer division, zero w1/w2/row_meta
// job-table expansion).
//
// Compact slot_meta i32 {4, N_slots}:
//   word 0: e                                       (expert ID in 0..E-1, or -1 if empty slot)
//   word 1: w1_tile_base                            (exp_meta[0, e])
//   word 2: (l_live4 << 16) | (tiles_w1 << 1) | uhi (l_live4=exp_meta[3,e], tw1=exp_meta[1,e], uhi=exp_meta[2,e]&1)
//   word 3: (p_base_w2 << 7) | used                 (p_base_w2=exp_meta[2,e]>>1, used in 0..=H, H <= 64)
//
// Builds:
//   default (v2_route_plan_gaudi2.o, 1 core, T <= 64 — ~100 stores at T=1, ~400 at T=4):
//     in0  ids       i32 {K, T}
//     in1  rw_in     f32 {K, T}
//     in2  exp_meta  i32 {4, E}       [w1_tile_base, tiles_w1, (p_base_w2<<1)|use_hi, l_live4]
//     out0 row_map   i32 {M_total}    active token index per pooled row (inactive skipped via slot_meta.used)
//     out1 slot_map  i32 {4, K, T}    {y_hi_vec, y_lo_vec, rg, expert_id} in ascending expert_id order
//     out2 rw_sorted f32 {K, T}       router weights in matching ascending expert_id order
//     out3 slot_meta i32 {4, N_slots} compact 4-word slot metadata
//     Scalars: pack_hd = h_shift | (d_lat << 16), n_slots
//     Index space: 1D {1}
//
//   -DPLAN_COUNT (v2_plan_count_gaudi2.o, G <= 24 cores, T > 64 — Pass 1 of 3, paired with nc_wave_sum):
//     in0  ids       i32 {K, T}
//     in1  rw_in     f32 {K, T}
//     out0 hist_out  i32 {E, G}
//     out1 rw_sorted f32 {K, T}
//     Scalar: t_per_g (= ceil(T / G))
//     Index space: 1D {G}
//
//   -DPLAN_PLACE (v2_plan_place_gaudi2.o, G <= 24 cores, T > 64 — Pass 3 of 3 after nc_wave_sum):
//     in0  ids       i32 {K, T}
//     in1  exp_meta  i32 {4, E}
//     in2  before_in i32 {E, G + 1}   (before_in[:, G] holds total CNT[e])
//     out0 row_map   i32 {M_total}
//     out1 slot_map  i32 {4, K, T}
//     out2 slot_meta i32 {4, N_slots}
//     Scalars: pack_hd = h_shift | (d_lat << 16), n_slots, pack_ts = t_per_g | (s_per_g << 16)
//     Index space: 1D {G}
//
//   -DEMIT_ROUTES (v2_route_plan_r_gaudi2.o and -DPLAN_PLACE -DEMIT_ROUTES v2_plan_place_r_gaudi2.o):
//     Appends out_last route_words i32/u32 {N_slots * (w1_cols + w2_cols)} and scalar
//     pack_wc = w_exp | (c_waves << 8) | (w1_cols << 20) | (w2_cols << 26), emitting
//     CompactTrain::fp32_with_layout route words ((used > 0) ? (((2 * used) << 16) | u) : 0)
//     in column-tile-outer, bank-slot-inner order per chunk with zero integer division.
//
// Distinct input/output parameter names across builds guarantee zero read-back within any launch.
#define V2_MAX_E 512
#define V2_MAX_K 16
#define V2_MAX_SLOTS 2048
#define V2_GPTR(t_, c0_, c1_) (__global__ int*)gen_addr(((int5){(c0_), (c1_), 0, 0, 0}), (t_))
#define V2_FPTR(t_, c0_, c1_) (__global__ float*)gen_addr(((int5){(c0_), (c1_), 0, 0, 0}), (t_))

// Include the original column in each key to keep ties stable. Sorting keys alone
// lets count and placement share the ordering without moving FP32 payloads.
static inline void v2_sort_keys(tensor ids, int t, int K, int E, int (&key)[V2_MAX_K])
{
    __global__ int* ip = V2_GPTR(ids, 0, t);
    if (K <= 10) {
        int lane[10];
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            int e = s_i32_ld_g_inc(&ip, 0, 0, k < K, 0);
            if ((unsigned)e >= (unsigned)E) e = 0;
            lane[k] = k < K ? (e << 4) | k : (V2_MAX_E << 4);
        }
        // Odd-even merge network with the six high sentinel lanes removed.
#define V2_PAIR(i, j) do { \
    const int a = lane[i], b = lane[j]; \
    lane[i] = s_i32_min(a, b); \
    lane[j] = s_i32_max(a, b); \
} while (0)
        V2_PAIR(0, 1); V2_PAIR(2, 3); V2_PAIR(4, 5); V2_PAIR(6, 7); V2_PAIR(8, 9);
        V2_PAIR(0, 2); V2_PAIR(1, 3); V2_PAIR(4, 6); V2_PAIR(5, 7);
        V2_PAIR(1, 2); V2_PAIR(5, 6); V2_PAIR(0, 4); V2_PAIR(3, 7);
        V2_PAIR(2, 6); V2_PAIR(1, 5); V2_PAIR(0, 8);
        V2_PAIR(2, 4); V2_PAIR(3, 5);
        V2_PAIR(1, 2); V2_PAIR(3, 4); V2_PAIR(5, 6);
        V2_PAIR(4, 8); V2_PAIR(1, 9);
        V2_PAIR(2, 4); V2_PAIR(6, 8); V2_PAIR(5, 9);
        V2_PAIR(3, 5); V2_PAIR(7, 9); V2_PAIR(1, 2);
        V2_PAIR(3, 4); V2_PAIR(5, 6); V2_PAIR(7, 8);
#undef V2_PAIR
#pragma unroll
        for (int k = 0; k < 10; ++k) key[k] = lane[k];
    } else {
        for (int k = 0; k < K; ++k) {
            int e = s_i32_ld_g_inc(&ip, 0, 0, 1, 0);
            if ((unsigned)e >= (unsigned)E) e = 0;
            const int v = (e << 4) | k;
            int pos = k;
            while (pos > 0 && key[pos - 1] > v) {
                key[pos] = key[pos - 1];
                --pos;
            }
            key[pos] = v;
        }
    }
}

#if defined(PLAN_COUNT)

__local__ int LC[V2_MAX_E];

void main(tensor ids, tensor rw_in, tensor hist_out, tensor rw_sorted, int t_per_g)
{
    const int K = get_dim_size(ids, 0);
    const int T = get_dim_size(ids, 1);
    const int E = get_dim_size(hist_out, 0);
    const int G = get_dim_size(hist_out, 1);
    if (K <= 0 || K > V2_MAX_K || T <= 0 || E <= 0 || E > V2_MAX_E || G <= 0 || t_per_g <= 0) return;

    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int g_end = off[0] + sz[0] < G ? off[0] + sz[0] : G;

    for (int g = off[0]; g < g_end; ++g) {
        // Round up within LC, whose capacity is a multiple of 16.
        for (int e = 0; e < E; e += 16) {
#pragma unroll
            for (int j = 0; j < 16; ++j) LC[e + j] = 0;
        }

        const int t0 = g * t_per_g;
        const int t1 = t0 + t_per_g < T ? t0 + t_per_g : T;
        for (int t = t0; t < t1; ++t) {
            int key[V2_MAX_K];
            v2_sort_keys(ids, t, K, E, key);
            __global__ float* wp = V2_FPTR(rw_sorted, 0, t);
#pragma unroll 2
            for (int k = 0; k < K; ++k) {
                const int e = key[k] >> 4;
                s_f32_st_g_inc(&wp, s_f32_ld_g(V2_FPTR(rw_in, key[k] & 15, t)));
                const unsigned at = (unsigned)&LC[0] + 4u * (unsigned)e;
                s_i32_st_l(at, s_i32_ld_l(at) + 1);
            }
        }

        __global__ int* hp = V2_GPTR(hist_out, 0, g);
        for (int e = 0; e < E; e += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&hp, LC[e + j]);
        }
    }
}

#else

__local__ int CNT[V2_MAX_E];
__local__ int BASE_SLOT[V2_MAX_E];
__local__ int FILL[V2_MAX_E];
// 6 KiB (CNT, BASE_SLOT, FILL) + 8 KiB (SLOT_E) + 64 B (SEEN) <= 16 KiB SLM.
__local__ int SLOT_E[V2_MAX_SLOTS];
#ifndef PLAN_PLACE
__local__ unsigned SEEN[V2_MAX_E / 32];
#endif

static inline int v2_emit_slot_meta(
    tensor exp_meta,
    tensor slot_meta,
    int s,
    int H,
    int H_shift)
{
    const int e = SLOT_E[s];
    __global__ int* sp = V2_GPTR(slot_meta, 0, s);
    if (e >= 0) {
        __global__ int* ep = V2_GPTR(exp_meta, 0, e);
        const int tbase = s_i32_ld_g_inc(&ep, 0, 0, 1, 0);
        const int tw1 = s_i32_ld_g_inc(&ep, 0, 0, 1, 0);
        const unsigned p_hi = (unsigned)s_i32_ld_g_inc(&ep, 0, 0, 1, 0);
        const int l_live4 = s_i32_ld_g_inc(&ep, 0, 0, 1, 0);
        const int rem = CNT[e] - ((s - BASE_SLOT[e]) << H_shift);
        const int used = rem < H ? rem : H;
        const int w2 = (int)(((unsigned)l_live4 << 16) | (((unsigned)tw1 & 0x7FFFu) << 1) | (p_hi & 1u));
        const int w3 = (int)(((p_hi >> 1) << 7) | ((unsigned)used & 0x7Fu));
        s_i32_st_g_inc(&sp, e);
        s_i32_st_g_inc(&sp, tbase);
        s_i32_st_g_inc(&sp, w2);
        s_i32_st_g_inc(&sp, w3);
        return used;
    } else {
        s_i32_st_g_inc(&sp, -1);
        s_i32_st_g_inc(&sp, 0);
        s_i32_st_g_inc(&sp, 0);
        s_i32_st_g_inc(&sp, 0);
        return 0;
    }
}

#if defined(EMIT_ROUTES)
static inline void v2_divmod_small(int num, int den, int& out_q, int& out_r)
{
    int q = 0, r = num;
#pragma unroll
    for (int sh = 11; sh >= 0; --sh) {
        const int step = den << sh;
        if (r >= step) {
            r -= step;
            q += (1 << sh);
        }
    }
    out_q = q;
    out_r = r;
}

static inline void v2_emit_slot_routes(
    tensor route_words,
    int used,
    int w0,
    int dw,
    int w_cnt,
    int u,
    int w_exp,
    int w1_cols,
    int w2_cols,
    int w1_step,
    int w2_step)
{
    const int word = (used > 0) ? ((((2 * used) & 0xFFFF) << 16) | (u & 0xFFFF)) : 0;
    const int chunk_base = w0 * (w1_step + w2_step);
    const int w1_base = chunk_base + dw * w1_step + u;
    for (int c = 0; c < w1_cols; ++c) {
        s_i32_st_g(gen_addr(((int5){w1_base + c * w_exp, 0, 0, 0, 0}), route_words), word);
    }
    const int w2_base = chunk_base + w_cnt * w1_step + dw * w2_step + u;
    for (int c = 0; c < w2_cols; ++c) {
        s_i32_st_g(gen_addr(((int5){w2_base + c * w_exp, 0, 0, 0, 0}), route_words), word);
    }
}
#endif

static inline int v2_assign_expert(int e, int cur_slot, int n_slots, int H_shift, int H_mask)
{
    BASE_SLOT[e] = cur_slot;
    const int ns = (CNT[e] + H_mask) >> H_shift;
    const int end = s_i32_min(cur_slot + ns, n_slots);
    while (cur_slot < end) SLOT_E[cur_slot++] = e;
    return cur_slot;
}

static inline void v2_assign_slots(int E, int n_slots, int H_shift, int H_mask)
{
    int cur_slot = 0;
#ifdef PLAN_PLACE
    for (int e = 0; e < E; ++e)
        cur_slot = v2_assign_expert(e, cur_slot, n_slots, H_shift, H_mask);
#else
    // Visit exactly the initialized counts, in increasing expert order.
    for (int b = 0; b < (E + 31) / 32; ++b) {
        unsigned mask = SEEN[b];
        while (mask != 0) {
            const int e = 32 * b + (int)s_u32_find_first(mask, SW_FIND_ONE | SW_LSB);
            mask &= mask - 1;
            cur_slot = v2_assign_expert(e, cur_slot, n_slots, H_shift, H_mask);
        }
    }
#endif
    while (cur_slot < n_slots) {
        SLOT_E[cur_slot] = -1;
        ++cur_slot;
    }
}

static inline void v2_place_tokens(
    tensor ids,
    tensor row_map,
    tensor slot_map,
    int K,
    int E,
    int t0,
    int t1,
    int n_slots,
    int H_shift,
    int H_mask,
    int y_vecs_per_row)
{
    for (int t = t0; t < t1; ++t) {
        int key[V2_MAX_K];
        v2_sort_keys(ids, t, K, E, key);
#pragma unroll 2
        for (int k = 0; k < K; ++k) {
            const int e = key[k] >> 4;
            const unsigned at = (unsigned)&FILL[0] + 4u * (unsigned)e;
            const int p = s_i32_ld_l(at);
            s_i32_st_l(at, p + 1);
            const int s = BASE_SLOT[e] + (p >> H_shift);
            const int j = p & H_mask;
            __global__ int* sm = (__global__ int*)gen_addr(((int5){0, k, t, 0, 0}), slot_map);
            if (s < n_slots) {
                const int rg = (s << H_shift) + j;
                s_i32_st_g(gen_addr(((int5){rg, 0, 0, 0, 0}), row_map), t);
                s_i32_st_g_inc(&sm, (2 * rg) * y_vecs_per_row);
                s_i32_st_g_inc(&sm, (2 * rg + 1) * y_vecs_per_row);
                s_i32_st_g_inc(&sm, rg);
                s_i32_st_g_inc(&sm, e);
            } else {
                // Unreachable when host proves n_slots >= u_max + (K*T - u_max)/H; never store OOB.
                s_i32_st_g_inc(&sm, 0);
                s_i32_st_g_inc(&sm, 0);
                s_i32_st_g_inc(&sm, 0);
                s_i32_st_g_inc(&sm, e);
            }
        }
    }
}

#if defined(PLAN_PLACE)

void main(
    tensor ids,
    tensor exp_meta,
    tensor before_in,
    tensor row_map,
    tensor slot_map,
    tensor slot_meta,
#if defined(EMIT_ROUTES)
    tensor route_words,
#endif
    int pack_hd,
    int n_slots,
    int pack_ts
#if defined(EMIT_ROUTES)
    , int pack_wc
#endif
)
{
    const int K = get_dim_size(ids, 0);
    const int T = get_dim_size(ids, 1);
    const int E = get_dim_size(exp_meta, 1);
    const int G = get_dim_size(before_in, 1) - 1;

    const unsigned u_hd = (unsigned)pack_hd;
    const int H_shift = (int)(u_hd & 0xFFu);
    const int d_lat = (int)(u_hd >> 16);
    const unsigned u_ts = (unsigned)pack_ts;
    const int t_per_g = (int)(u_ts & 0xFFFFu);
    const int s_per_g = (int)(u_ts >> 16);

    if (K <= 0 || K > V2_MAX_K || T <= 0 || E <= 0 || E > V2_MAX_E || G <= 0) return;
    if (H_shift < 0 || H_shift > 6 || d_lat <= 0 || n_slots <= 0 || n_slots > V2_MAX_SLOTS) return;
    if (t_per_g <= 0 || s_per_g <= 0) return;

#if defined(EMIT_ROUTES)
    const unsigned u_wc = (unsigned)pack_wc;
    const int w_exp = (int)(u_wc & 0xFFu);
    const int c_waves = (int)((u_wc >> 8) & 0xFFFu);
    const int w1_cols = (int)((u_wc >> 20) & 0x3Fu);
    const int w2_cols = (int)((u_wc >> 26) & 0x3Fu);
    if (w_exp <= 0 || w_exp > 6 || c_waves <= 0 || w1_cols <= 0 || w2_cols <= 0) return;
    int n_waves = 0, rem_n = 0;
    v2_divmod_small(n_slots, w_exp, n_waves, rem_n);
    if (rem_n != 0 || c_waves > n_waves) return;
    const int w1_step = w_exp * w1_cols;
    const int w2_step = w_exp * w2_cols;
    if (get_dim_size(route_words, 0) < n_waves * (w1_step + w2_step)) return;
#endif

    const int H = 1 << H_shift;
    const int H_mask = H - 1;
    const int y_vecs_per_row = d_lat >> 6;

    // Load total CNT[0..E] = before_in[:, G] and assign deterministic BASE_SLOT & SLOT_E in SLM.
    __global__ int* tot = V2_GPTR(before_in, 0, G);
    for (int e = 0; e < E; e += 8) {
        int n[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&tot, 0, 0, 1, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) CNT[e + j] = n[j];
    }
    v2_assign_slots(E, n_slots, H_shift, H_mask);

    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int g_end = off[0] + sz[0] < G ? off[0] + sz[0] : G;

    for (int g = off[0]; g < g_end; ++g) {
        __global__ int* bf = V2_GPTR(before_in, 0, g);
        for (int e = 0; e < E; e += 8) {
            int n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&bf, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) FILL[e + j] = n[j];
        }

        const int t0 = g * t_per_g;
        const int t1 = t0 + t_per_g < T ? t0 + t_per_g : T;
        v2_place_tokens(ids, row_map, slot_map, K, E, t0, t1, n_slots, H_shift, H_mask, y_vecs_per_row);

        const int s0 = g * s_per_g;
        const int s1 = s0 + s_per_g < n_slots ? s0 + s_per_g : n_slots;
#if defined(EMIT_ROUTES)
        int w_cur = 0, u_cur = 0;
        if (s0 < s1) {
            v2_divmod_small(s0, w_exp, w_cur, u_cur);
        }
        int ch_cur = 0, dw_cur = 0;
        if (s0 < s1) {
            v2_divmod_small(w_cur, c_waves, ch_cur, dw_cur);
        }
        int w0_cur = ch_cur * c_waves;
        int w_cnt_cur = w0_cur + c_waves < n_waves ? c_waves : (n_waves - w0_cur);
#endif
        for (int s = s0; s < s1; ++s) {
            const int used = v2_emit_slot_meta(exp_meta, slot_meta, s, H, H_shift);
#if defined(EMIT_ROUTES)
            v2_emit_slot_routes(
                route_words, used, w0_cur, dw_cur, w_cnt_cur, u_cur, w_exp, w1_cols, w2_cols, w1_step, w2_step);
            if (++u_cur == w_exp) {
                u_cur = 0;
                if (++dw_cur == c_waves) {
                    dw_cur = 0;
                    w0_cur += c_waves;
                    w_cnt_cur = w0_cur + c_waves < n_waves ? c_waves : (n_waves - w0_cur);
                }
            }
#else
            (void)used;
#endif
        }
    }
}

#else // Single-pass V2RoutePlan (1 core, T <= 64)

void main(
    tensor ids,
    tensor rw_in,
    tensor exp_meta,
    tensor row_map,
    tensor slot_map,
    tensor rw_sorted,
    tensor slot_meta,
#if defined(EMIT_ROUTES)
    tensor route_words,
#endif
    int pack_hd,
    int n_slots
#if defined(EMIT_ROUTES)
    , int pack_wc
#endif
)
{
    const int K = get_dim_size(ids, 0);
    const int T = get_dim_size(ids, 1);
    const int E = get_dim_size(exp_meta, 1);

    const unsigned u_hd = (unsigned)pack_hd;
    const int H_shift = (int)(u_hd & 0xFFu);
    const int d_lat = (int)(u_hd >> 16);

    if (K <= 0 || K > V2_MAX_K || T <= 0 || E <= 0 || E > V2_MAX_E) return;
    if (H_shift < 0 || H_shift > 6 || d_lat <= 0 || n_slots <= 0 || n_slots > V2_MAX_SLOTS) return;

#if defined(EMIT_ROUTES)
    const unsigned u_wc = (unsigned)pack_wc;
    const int w_exp = (int)(u_wc & 0xFFu);
    const int c_waves = (int)((u_wc >> 8) & 0xFFFu);
    const int w1_cols = (int)((u_wc >> 20) & 0x3Fu);
    const int w2_cols = (int)((u_wc >> 26) & 0x3Fu);
    if (w_exp <= 0 || w_exp > 6 || c_waves <= 0 || w1_cols <= 0 || w2_cols <= 0) return;
    int n_waves = 0, rem_n = 0;
    v2_divmod_small(n_slots, w_exp, n_waves, rem_n);
    if (rem_n != 0 || c_waves > n_waves) return;
    const int w1_step = w_exp * w1_cols;
    const int w2_step = w_exp * w2_cols;
    if (get_dim_size(route_words, 0) < n_waves * (w1_step + w2_step)) return;
#endif

    const int H = 1 << H_shift;
    const int H_mask = H - 1;
    const int y_vecs_per_row = d_lat >> 6;

#pragma unroll
    for (int b = 0; b < V2_MAX_E / 32; ++b) SEEN[b] = 0;

    for (int t = 0; t < T; ++t) {
        int key[V2_MAX_K];
        v2_sort_keys(ids, t, K, E, key);
        __global__ float* wp = V2_FPTR(rw_sorted, 0, t);
        for (int k = 0; k < K; ++k) {
            const int e = key[k] >> 4;
            s_f32_st_g_inc(&wp, s_f32_ld_g(V2_FPTR(rw_in, key[k] & 15, t)));
            const unsigned bit = 1u << (e & 31);
            const unsigned old = SEEN[e >> 5];
            SEEN[e >> 5] = old | bit;
            if (old & bit) {
                CNT[e] += 1;
            } else {
                CNT[e] = 1;
                FILL[e] = 0;
            }
        }
    }

    v2_assign_slots(E, n_slots, H_shift, H_mask);
    v2_place_tokens(ids, row_map, slot_map, K, E, 0, T, n_slots, H_shift, H_mask, y_vecs_per_row);

#if defined(EMIT_ROUTES)
    int w0_cur = 0, dw_cur = 0, u_cur = 0;
    int w_cnt_cur = c_waves < n_waves ? c_waves : n_waves;
#endif
    for (int s = 0; s < n_slots; ++s) {
        const int used = v2_emit_slot_meta(exp_meta, slot_meta, s, H, H_shift);
#if defined(EMIT_ROUTES)
        v2_emit_slot_routes(
            route_words, used, w0_cur, dw_cur, w_cnt_cur, u_cur, w_exp, w1_cols, w2_cols, w1_step, w2_step);
        if (++u_cur == w_exp) {
            u_cur = 0;
            if (++dw_cur == c_waves) {
                dw_cur = 0;
                w0_cur += c_waves;
                w_cnt_cur = w0_cur + c_waves < n_waves ? c_waves : (n_waves - w0_cur);
            }
        }
#else
        (void)used;
#endif
    }
}

#endif
#endif
