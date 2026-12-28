// gaudium_nc_wave_{plan,count,sum,place}: on-card wave-packed expert router & CompactTrain
// route-word publisher for unified MXFP4 MoE across all widths T = 1..=1,024, E <= 512, K <= 16.
//
// Groups active experts in ascending ID order into waves of at most W distinct experts and at most
// S_wave slots (each slot up to H_slot rows, H_slot in {1, 2, 4, 8, 16, 32}). Every expert e's
// assignments map contiguously to [BASE[e] .. BASE[e] + count[e]) in pooled row order (even when a
// hot expert spans consecutive waves, because every split boundary occurs on full H_slot slots).
//
// Builds:
//   -DSINGLE  (nc_wave_plan_gaudi2.o, 1 core, T <= 64):
//       in0  rid    i32 {K, T}
//       out0 pos    i32 {K, T}
//       out1 who    i32 {32, N_waves}      (128B cache-line aligned per wave; unused = -1)
//       out2 routes u32 {N_waves * S_wave * (P_w1 + P_w2)}
//       scalars: (E, pack_wh, pack_p)
//       index space: {1}
//   -DCOUNT   (nc_wave_count_gaudi2.o, G <= 24 cores, T > 64):
//       in0  rid    i32 {K, T}
//       out0 hist   i32 {E, G}             (E multiple of 64, <= 512)
//       index space: {G}
//   -DSUM     (nc_wave_sum_gaudi2.o, 1 core vectorized):
//       in0  hist   i32 {E, G}
//       out0 before i32 {E, G + 1}         (before[:, G] holds total count per expert)
//       index space: {1}
//   -DPLACE   (nc_wave_place_gaudi2.o, G <= 24 cores, T > 64):
//       in0  rid    i32 {K, T}
//       in1  before i32 {E, G + 1}
//       out0 pos    i32 {K, T}
//       out1 who    i32 {32, N_waves}
//       out2 routes u32 {N_waves * S_wave * (P_w1 + P_w2)}
//       scalars: (E, pack_wh, pack_p)
//       index space: {G}   (g == 0 also emits who and routes)
//
// Scalar packing for SINGLE and PLACE:
//   pack_wh = W | (S_wave << 8) | (H_slot << 16)
//   pack_p  = P_w1 | (P_w2 << 8) | (layout_mode << 16)
//     layout_mode == 0: all-w1-then-all-w2 (w1 waves 0..N_waves x P_w1, then w2 waves 0..N_waves x P_w2)
//     layout_mode == 1: interleaved per wave (for each wave w: P_w1 + P_w2 copies of wave w's words)
//
// Fail-closed: any out-of-range expert ID (< 0 or >= E), invalid scalar, or wave overflow sets all
// pos = -1, all who = -1, all routes = 0 except routes[0] = 0x0001FFFF (rejected by MME firmware).
#define MAX_E 512
#define BAD_CNT (1 << 20)
#define BLOCK_ROWS(T_, G_) (((T_) + (G_) - 1) / (G_))
#define G_PTR(t_, c0_, c1_) (__global__ int*)gen_addr(((int5){(c0_), (c1_), 0, 0, 0}), (t_))

#if defined(COUNT)

void main(tensor rid, tensor hist)
{
    const int K = get_dim_size(rid, 0);
    const int T = get_dim_size(rid, 1);
    const int E = get_dim_size(hist, 0);
    const int G = get_dim_size(hist, 1);
    if (E <= 0 || E > MAX_E || K <= 0 || K > 16 || G <= 0) return;
    const int R = BLOCK_ROWS(T, G);
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    for (int g = off[0]; g < off[0] + sz[0]; ++g) {
        // One vector per 64 experts. Each ID increments at most one lane.
        // Repeated routes update the same lane in order.
        const int64 lane = (int64)read_lane_id_4b_b();
        int64 bins[MAX_E / 64];
#pragma unroll
        for (int v = 0; v < MAX_E / 64; ++v) bins[v] = 0;
        const int end = s_i32_min(T, (g + 1) * R);
        int bad = 0;
        for (int t = g * R; t < end; ++t) {
            __global__ int* in = G_PTR(rid, 0, t);
#pragma unroll 5
            for (int k = 0; k < K; ++k) {
                const int id = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
                bad |= (unsigned)id >= (unsigned)E;
#pragma unroll
                for (int v = 0; v < MAX_E / 64; ++v)
                    bins[v] = v_i32_sel_eq_i32_b(lane + 64 * v, id, bins[v] + 1, bins[v]);
            }
        }
        if (bad) bins[0] = v_i32_sel_eq_i32_b(lane, 0, BAD_CNT, bins[0]);
#pragma unroll
        for (int v = 0; v < MAX_E / 64; ++v)
            v_i32_st_tnsr(((int5){64 * v, g, 0, 0, 0}), hist, bins[v], 0, 64 * v < E);
    }
}

#elif defined(SUM)

void main(tensor hist, tensor before)
{
    const int E = get_dim_size(hist, 0);
    const int G = get_dim_size(hist, 1);
    // A full expert histogram has eight independent prefixes. Keep
    // their coordinates live and advance one group after every store.
    const int5 step = {0, 1, 0, 0, 0};
    if (E == MAX_E) {
        int5 at[8];
        int64 sum[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            at[j] = (int5){64 * j, 0, 0, 0, 0};
            sum[j] = 0;
        }
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int64 n = v_i32_ld_tnsr_b(at[j], hist);
                v_i32_st_tnsr(at[j], before, sum[j]);
                sum[j] += n;
                at[j] += step;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v_i32_st_tnsr(at[j], before, sum[j]);
        return;
    }
    // For short histograms a single running prefix avoids masked work.
    if (E < MAX_E / 2) {
        for (int c = 0; c < E; c += 64) {
            int5 at = {c, 0, 0, 0, 0};
            int64 sum = 0;
#pragma unroll 8
            for (int g = 0; g < G; ++g) {
                const int64 n = v_i32_ld_tnsr_b(at, hist);
                v_i32_st_tnsr(at, before, sum);
                sum += n;
                at[1] += 1;
            }
            v_i32_st_tnsr(at, before, sum);
        }
        return;
    }
    // Interleave independent prefixes to cover the latency of the preceding sum.
    // E is a multiple of 64, so the tail contains only whole vectors.
    for (int c = 0; c < E; c += 64 * 8) {
        int64 sum[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[j] = 0;
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int5 at = {c + 64 * j, g, 0, 0, 0};
                const bool valid = c + 64 * j < E;
                const int64 n = v_i32_ld_tnsr_b(at, hist, 0, 0, valid);
                v_i32_st_tnsr(at, before, sum[j], 0, valid);
                sum[j] += n;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v_i32_st_tnsr(((int5){c + 64 * j, G, 0, 0, 0}), before, sum[j], 0, c + 64 * j < E);
    }
}

#else

__local__ int CNT[MAX_E];
__local__ int BASE[MAX_E];
#ifdef SINGLE
__local__ unsigned ACTIVE[MAX_E / 32];
#else
__local__ int TAB[MAX_E];
#endif
__local__ int WHO_W[32];
__local__ int WORD_W[64];

static inline void emit_wave(
    tensor who,
    tensor routes,
    int w,
    int N_waves,
    int S_wave,
    int P_w1,
    int P_w2,
    int layout_mode
)
{
    __global__ int* wp = G_PTR(who, 0, w);
    for (int j = 0; j < 32; j += 8) {
        int experts[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) experts[i] = WHO_W[j + i];
#pragma unroll
        for (int i = 0; i < 8; ++i) s_i32_st_g_inc(&wp, experts[i]);
    }
    const int ptot = P_w1 + P_w2;
    const int first = layout_mode == 0 ? w * P_w1 : w * ptot;
    const int second = layout_mode == 0 ? N_waves * P_w1 + w * P_w2 : first + P_w1;
    for (int q = 0; q < ptot; ++q) {
        const int off = (q < P_w1 ? first + q : second + q - P_w1) * S_wave;
        __global__ int* rp = G_PTR(routes, off, 0);
        int s = 0;
        for (; s + 8 <= S_wave; s += 8) {
            int words[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) words[i] = WORD_W[s + i];
#pragma unroll
            for (int i = 0; i < 8; ++i) s_i32_st_g_inc(&rp, words[i]);
        }
        for (; s < S_wave; ++s) s_i32_st_g_inc(&rp, WORD_W[s]);
    }
}

// Zeroes route words [from, to) and no other: whole vectors, the last one moved back to end at `to`,
// or single words when the run is shorter than a vector.
static inline void clear_words(tensor routes, int from, int to)
{
    if (to - from >= 64) {
        for (int i = from; i < to; i += 64)
            v_i32_st_tnsr((int5){s_i32_min(i, to - 64)}, routes, (int64)0);
    } else {
        __global__ int* at = G_PTR(routes, from, 0);
        for (int i = from; i < to; ++i) s_i32_st_g_inc(&at, 0);
    }
}

// Packs experts 0..E-1 from CNT[] into waves of (W experts, S_wave slots, H_slot rows/slot).
// SINGLE fills BASE for active experts and consumes it in place.
// PLACE also initializes empty experts for the per-group prefix pass.
// Emit who and routes iff do_emit != 0. Return 1 on overflow, 0 on success.
static inline int pack_waves(
    int E,
    int W,
    int S_wave,
    int H_slot,
    int N_waves,
    int P_w1,
    int P_w2,
    int layout_mode,
    int do_emit,
    tensor who,
    tensor routes
)
{
    const int wave_rows = S_wave * H_slot;
    int w = 0;
    int w_exp = 0;
    int w_slot = 0;
    int overflow = 0;

    if (do_emit) {
#pragma unroll 8
        for (int j = 0; j < 32; ++j) WHO_W[j] = -1;
#pragma unroll 8
        for (int s = 0; s < S_wave; ++s) WORD_W[s] = 0;
    }

#ifdef SINGLE
    // Iterate the occupied bits in ascending expert order. Only validated
    // input IDs will consume BASE, so empty experts need no entry.
    int group = 0;
    unsigned active = 0;
    for (;;) {
        while (!active && group * 32 < E) active = ACTIVE[group++];
        if (!active) break;
        const int e = 32 * (group - 1) + (int)s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
        active &= active - 1;
#else
    for (int e = 0; e < E; ++e) {
#endif
        int left = CNT[e];
        if (left <= 0) {
            BASE[e] = 0;
            continue;
        }
        if (w_exp >= W || w_slot >= S_wave) {
            if (do_emit && w < N_waves) {
                emit_wave(who, routes, w, N_waves, S_wave, P_w1, P_w2, layout_mode);
#pragma unroll 8
                for (int j = 0; j < 32; ++j) WHO_W[j] = -1;
#pragma unroll 8
                for (int s = 0; s < S_wave; ++s) WORD_W[s] = 0;
            }
            ++w;
            w_exp = 0;
            w_slot = 0;
            if (w >= N_waves) {
                overflow = 1;
                break;
            }
        }
        BASE[e] = w * wave_rows + w_slot * H_slot;
        // A single slot covers most experts. Skip both split loops.
        if (left <= H_slot) {
            if (do_emit) {
                WHO_W[w_exp] = e;
                WORD_W[w_slot] = (left << 16) | w_exp;
            }
            ++w_exp;
            ++w_slot;
            continue;
        }
        while (left > 0) {
            if (w >= N_waves) {
                overflow = 1;
                break;
            }
            const int local_idx = w_exp;
            if (do_emit) WHO_W[local_idx] = e;
            ++w_exp;
            while (left > 0 && w_slot < S_wave) {
                const int m = s_i32_min(left, H_slot);
                if (do_emit) WORD_W[w_slot] = (m << 16) | local_idx;
                left -= m;
                ++w_slot;
            }
            if (left > 0) {
                if (do_emit) {
                    emit_wave(who, routes, w, N_waves, S_wave, P_w1, P_w2, layout_mode);
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) WHO_W[j] = -1;
#pragma unroll 8
                    for (int s = 0; s < S_wave; ++s) WORD_W[s] = 0;
                }
                ++w;
                w_exp = 0;
                w_slot = 0;
            }
        }
        if (overflow) break;
    }

    if (!overflow && do_emit) {
        // Flush current (possibly partially filled) wave and zero-fill all trailing empty waves.
        emit_wave(who, routes, w, N_waves, S_wave, P_w1, P_w2, layout_mode);
        for (int fw = w + 1; fw < N_waves; ++fw)
            v_i32_st_tnsr((int5){0, fw, 0, 0, 0}, who, (int64)-1);
        // The words of the empty waves are one run (mode 1) or one run per weight width (mode 0).
        const int ptot = P_w1 + P_w2, split = N_waves * P_w1;
        if (layout_mode == 0) {
            clear_words(routes, (w + 1) * P_w1 * S_wave, split * S_wave);
            clear_words(routes, (split + (w + 1) * P_w2) * S_wave, N_waves * ptot * S_wave);
        } else {
            clear_words(routes, (w + 1) * ptot * S_wave, N_waves * ptot * S_wave);
        }
    }
    return overflow;
}

static inline void emit_bad_all(
    tensor who,
    tensor routes,
    int N_waves,
    int S_wave,
    int P_w1,
    int P_w2
)
{
    for (int w = 0; w < N_waves; ++w)
        v_i32_st_tnsr((int5){0, w, 0, 0, 0}, who, (int64)-1);
    const int words = N_waves * S_wave * (P_w1 + P_w2);
    const int64 lane = (int64)read_lane_id_4b_b();
    int64 block = v_i32_sel_eq_i32_b(lane, 0, 0x0001FFFF, 0);
    for (int i = 0; i < words; i += 64) {
        v_i32_st_tnsr((int5){i}, routes, block); // the tensor ends at `words`
        block = 0;
    }
}

// Read four IDs ahead but advance each cursor in order, including repeated IDs.
static inline void place_rows(tensor rid, tensor pos, unsigned table, int K, int begin, int end)
{
    for (int t = begin; t < end; ++t) {
        __global__ int* from = G_PTR(rid, 0, t);
        __global__ int* out = G_PTR(pos, 0, t);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            int ids[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) ids[j] = s_i32_ld_g_inc(&from, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int id = ids[j];
                const unsigned at = table + 4u * (unsigned)id;
                const int p = s_i32_ld_l(at);
                s_i32_st_l(at, p + 1);
                s_i32_st_g_inc(&out, p);
            }
        }
        for (; k < K; ++k) {
            const int id = s_i32_ld_g_inc(&from, 0, 0, 1, 0);
            const unsigned at = table + 4u * (unsigned)id;
            const int p = s_i32_ld_l(at);
            s_i32_st_l(at, p + 1);
            s_i32_st_g_inc(&out, p);
        }
    }
}

#if defined(SINGLE)

void main(tensor rid, tensor pos, tensor who, tensor routes, int E, int pack_wh, int pack_p)
{
    const int K = get_dim_size(rid, 0);
    const int T = get_dim_size(rid, 1);
    const int N_waves = get_dim_size(who, 1);
    const int W = pack_wh & 0xFF;
    const int S_wave = (pack_wh >> 8) & 0xFF;
    const int H_slot = (pack_wh >> 16) & 0xFF;
    const int P_w1 = pack_p & 0xFF;
    const int P_w2 = (pack_p >> 8) & 0xFF;
    const int layout_mode = (pack_p >> 16) & 0xFF;

#pragma unroll
    for (int j = 0; j < MAX_E / 32; ++j) ACTIVE[j] = 0;
    int bad = (E <= 0 || E > MAX_E || K <= 0 || K > 16 || W <= 0 || W > 32 || S_wave < W || S_wave > 64 || H_slot <= 0 || H_slot > 32 || P_w1 <= 0 || P_w2 <= 0 || N_waves <= 0);
#pragma unroll 8
    for (int e = 0; e < s_i32_min(E, MAX_E); ++e) CNT[e] = 0;

    if (!bad) {
        for (int t = 0; t < T; ++t) {
            __global__ int* in = G_PTR(rid, 0, t);
#pragma unroll 8
            for (int k = 0; k < K; ++k) {
                const int id = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
                // Send invalid IDs to an in-range counter. The bad flag
                // discards the entire histogram before it can drive packing.
                bad |= (unsigned)id >= (unsigned)E;
                const int safe = (unsigned)id < (unsigned)E ? id : 0;
                ACTIVE[safe >> 5] |= 1u << (safe & 31);
                const unsigned at = (unsigned)&CNT[0] + 4u * (unsigned)safe;
                s_i32_st_l(at, s_i32_ld_l(at) + 1);
            }
        }
    }
    if (!bad) {
        bad = pack_waves(E, W, S_wave, H_slot, N_waves, P_w1, P_w2, layout_mode, 1, who, routes);
    }
    if (bad) {
        if (N_waves > 0 && S_wave > 0 && S_wave <= 64 && P_w1 > 0 && P_w2 > 0) {
            emit_bad_all(who, routes, N_waves, S_wave, P_w1, P_w2);
        }
        for (int t = 0; t < T; ++t) {
            __global__ int* out = G_PTR(pos, 0, t);
            for (int k = 0; k < K; ++k) s_i32_st_g_inc(&out, -1);
        }
        return;
    }

    place_rows(rid, pos, (unsigned)&BASE[0], K, 0, T);
}

#else /* PLACE */

void main(tensor rid, tensor before, tensor pos, tensor who, tensor routes, int E, int pack_wh, int pack_p)
{
    const int K = get_dim_size(rid, 0);
    const int T = get_dim_size(rid, 1);
    const int G = get_dim_size(before, 1) - 1;
    const int N_waves = get_dim_size(who, 1);
    const int W = pack_wh & 0xFF;
    const int S_wave = (pack_wh >> 8) & 0xFF;
    const int H_slot = (pack_wh >> 16) & 0xFF;
    const int P_w1 = pack_p & 0xFF;
    const int P_w2 = (pack_p >> 8) & 0xFF;
    const int layout_mode = (pack_p >> 16) & 0xFF;
    const int5 off = get_index_space_offset(), sz = get_index_space_size();

    int bad = (E <= 0 || E > MAX_E || K <= 0 || K > 16 || G <= 0 || W <= 0 || W > 32 || S_wave < W || S_wave > 64 || H_slot <= 0 || H_slot > 32 || P_w1 <= 0 || P_w2 <= 0 || N_waves <= 0);
    if (!bad) {
        __global__ int* tot = G_PTR(before, 0, G);
        int any_bad = 0;
        for (int e = 0; e < E; e += 8) {
            int n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&tot, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                any_bad |= n[j];
                CNT[e + j] = n[j];
            }
        }
        if (any_bad >= BAD_CNT) bad = 1;
    }

    const int emit_here = (off[0] == 0);
    if (!bad) {
        bad = pack_waves(E, W, S_wave, H_slot, N_waves, P_w1, P_w2, layout_mode, emit_here, who, routes);
    }
    if (bad && emit_here && N_waves > 0 && S_wave > 0 && S_wave <= 64 && P_w1 > 0 && P_w2 > 0) {
        emit_bad_all(who, routes, N_waves, S_wave, P_w1, P_w2);
    }

    const int R = BLOCK_ROWS(T, G);
    for (int g = off[0]; g < off[0] + sz[0]; ++g) {
        const int end = s_i32_min(T, (g + 1) * R);
        if (bad) {
            for (int t = g * R; t < end; ++t) {
                __global__ int* out = G_PTR(pos, 0, t);
                for (int k = 0; k < K; ++k) s_i32_st_g_inc(&out, -1);
            }
            continue;
        }
        __global__ int* in = G_PTR(before, 0, g);
        for (int e = 0; e < E; e += 8) {
            int n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) TAB[e + j] = BASE[e + j] + n[j];
        }
        place_rows(rid, pos, (unsigned)&TAB[0], K, g * R, end);
    }
}

#endif
#endif
