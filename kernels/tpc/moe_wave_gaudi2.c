// On-card Wave MME routed-MoE planner, gather/quant, fused SwiGLU, and combine kernels for G2CF_MME_INDIRECT_V1 and V2.
//
// Builds (6 ELFs from one source):
//   -DWAVE_PLAN                  gaudium_moe_wave_plan        rid i32 {K, T}, meta i32 {8}, rtr_in i32 {RTR_I32}
//                                                             -> pos i32 {K, T}, rtr_out i32 {RTR_I32}, slot_cnt i32 {S}
//   -DWAVE_PLAN -DWAVE_PLAN_FP8  gaudium_moe_wave_plan_fp8    same + slot_exp i32 {S}
//   -DWAVE_SWIGLU                gaudium_moe_wave_swiglu      gu bf16 {2*EF, C, B}, slot_cnt i32 {B}
//                                                             -> act bf16 {EF, C, B}
//   -DWAVE_GATHER_FP8            gaudium_moe_wave_gather_fp8  h2 bf16 {H, T}, pos i32 {K, T}
//                                                             -> xg8 fp8_143 {H, S*C}, x_scale f32 {1, S*C}
//   -DWAVE_SWIGLU_FP8            gaudium_moe_wave_swiglu_fp8  gu bf16 {2*EF, C, B}, s12 f32 {2*EF, NE},
//                                                             x_scale f32 {1, C, B}, slot_cnt i32 {B}, slot_exp i32 {B}
//                                                             -> act8 fp8_143 {EF, C, B}, a_scale f32 {1, C, B}
//   -DWAVE_COMB_FP8              gaudium_moe_wave_comb_fp8    yb bf16 {H, S*C}, s3 f32 {H, NE}, a_scale f32 {1, S*C},
//                                                             pos i32 {K, T}, rid i32 {K, T}, rw f32 {K, T}, mo bf16 {H, T}
//                                                             -> sr bf16 {H, T}
//
// `gaudium_moe_wave_plan` packs the K*T routed assignments deterministically into <= S slots of
// height <= C (each slot belongs to one expert), writes `pos[k, t] = slot * C + local_row` for
// `gaudium_moe_mgather` / `gaudium_moe_mcomb`, writes `slot_cnt[s]` (0..C) for `wave_swiglu`,
// and updates the dynamic u16 router table slice in-place (`rtr_in` -> `rtr_out`, same persistent
// HBM section offset 0, 0xFFFF NULL_DESC for unused slots). Threading `rtr_in -> rtr_out` across
// layers makes every layer's router write live so Synapse never demotes earlier layers' router
// tensors to scratch workspace.
#include "moe_w4_common.h"

#if defined(WAVE_PLAN)

__local__ int CUR_SLOT[512];
__local__ int SLOT_EXP[512];
__local__ int SLOT_CNT[512];
__local__ int RID_LOC[512];
__local__ int POS_LOC[512];
__local__ int RTR_TAIL[64];

static inline void rtr_flush(tensor rtr_in, tensor rtr_out, int wi, unsigned int word, int mask)
{
    if (wi < 0 || mask == 0) return;
    const int5 coord = {wi, 0, 0, 0, 0};
    unsigned int out = word;
    if (mask != 3) {
        const unsigned int old = (unsigned int)s_i32_ld_g(gen_addr(coord, rtr_in));
        if (mask == 1) {
            out = (old & 0xFFFF0000u) | (word & 0x0000FFFFu);
        } else {
            out = (old & 0x0000FFFFu) | (word & 0xFFFF0000u);
        }
    }
    s_i32_st_g(gen_addr(coord, rtr_out), (int)out);
}

#define RTR_PUT_U16(u16_idx, val16)                                                      \
    do {                                                                                 \
        const int _idx = (u16_idx);                                                      \
        if (_idx >= 0 && _idx < rtr_u16_cap) {                                           \
            const int _wi = _idx >> 1;                                                   \
            if (_wi != cur_wi) {                                                         \
                rtr_flush(rtr_in, rtr_out, cur_wi, cur_word, cur_mask);                  \
                cur_wi = _wi;                                                            \
                cur_word = 0u;                                                           \
                cur_mask = 0;                                                            \
            }                                                                            \
            const unsigned int _v = (unsigned int)(val16) & 0xFFFFu;                     \
            if (_idx & 1) {                                                              \
                cur_word = (cur_word & 0x0000FFFFu) | (_v << 16);                        \
                cur_mask |= 2;                                                           \
            } else {                                                                     \
                cur_word = (cur_word & 0xFFFF0000u) | _v;                                \
                cur_mask |= 1;                                                           \
            }                                                                            \
        }                                                                                \
    } while (0)

// A compact run fixes A/C and the B bank. Both projections consume the
// same local expert and height. Never round the writes into a dense gap.
// TODO(rusty-bends-overhaul): Each active word fits two u16 fields, all remaining words are zero.
static inline void wave_words(tensor router, int start, int width, int first, int used)
{
    for (int i = 0; i < width; ++i) {
        const int s = first + i;
        const int word = s < used ? (SLOT_CNT[s] << 16) | SLOT_EXP[s] : 0;
        s_i32_st_g(gen_addr(((int5){start + i, 0, 0, 0, 0}), router), word);
        s_i32_st_g(gen_addr(((int5){start + width + i, 0, 0, 0, 0}), router), word);
    }
}

// Eight 32-byte G2cfMmeSlotV2 records per vector. The host owns dense
// records. Only touch the two routed intervals, including their empty tails.
// TODO(rusty-bends-overhaul): active slot s has 0 < rows <= C and both
// wave-local row intervals are contained in [s*C,(s+1)*C).
static inline void wave_slots_v2(tensor router, int start, int width,
                                 int w12, int w3, int first, int used, int C)
{
    const int64 lane = (int64)read_lane_id_4b_b();
    for (int i = 0; i < width; i += 8) {
        int64 slot = 0;
        int64 delta = 0;
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
            const int s = first + i + j;
            if (s < used) {
                slot = v_i32_sel_eq_i32_b(lane, 8*j, w12 + SLOT_EXP[s], slot);
                delta = v_i32_sel_eq_i32_b(lane, 8*j, w3 - w12, delta);
                slot = v_i32_sel_eq_i32_b(lane, 8*j+1, (i+j)*C, slot);
                slot = v_i32_sel_eq_i32_b(lane, 8*j+2, (i+j)*C, slot);
                slot = v_i32_sel_eq_i32_b(lane, 8*j+3, SLOT_CNT[s], slot);
#ifdef WAVE_PLAN_FP8
                slot = v_i32_sel_eq_i32_b(lane, 8*j+4, 0x77, slot);
#endif
            }
        }
        v_i32_st_tnsr(((int5){(start + i) * 8, 0, 0, 0, 0}), router, slot);
        v_i32_st_tnsr(((int5){(start + width + i) * 8, 0, 0, 0, 0}), router, slot + delta);
    }
}

#ifdef WAVE_PLAN_FP8
void main(tensor rid, tensor meta, tensor rtr_in,
          tensor pos, tensor rtr_out, tensor slot_cnt, tensor slot_exp,
          int K, int T, int NE, int C, int S_total)
#else
void main(tensor rid, tensor meta, tensor rtr_in,
          tensor pos, tensor rtr_out, tensor slot_cnt,
          int K, int T, int NE, int C, int S_total)
#endif
{
    const int tbl_w12_base = s_i32_ld_g(gen_addr(((int5){0, 0, 0, 0, 0}), meta));
    const int tbl_w3_base  = s_i32_ld_g(gen_addr(((int5){1, 0, 0, 0, 0}), meta));
    const int rtr_off      = s_i32_ld_g(gen_addr(((int5){2, 0, 0, 0, 0}), meta));
    const int wave_stride  = s_i32_ld_g(gen_addr(((int5){3, 0, 0, 0, 0}), meta));
    const int wave_slots   = s_i32_ld_g(gen_addr(((int5){4, 0, 0, 0, 0}), meta));
    const int n_waves      = s_i32_ld_g(gen_addr(((int5){5, 0, 0, 0, 0}), meta));
    // Negative descriptor count selects V2. V1 counts are always positive.
    const int mode_count   = s_i32_ld_g(gen_addr(((int5){6, 0, 0, 0, 0}), meta));
    const int compact      = mode_count == -2;
    const int v2           = mode_count == -1 || compact;
    const int a12          = v2 ? 1 : mode_count;
    const int a3           = s_i32_ld_g(gen_addr(((int5){7, 0, 0, 0, 0}), meta));
    const int rtr_u16_cap   = get_dim_size(rtr_out, 0) * 2;
    const int rtr_total_u16 = (wave_slots * (a12 + a3));
    const int contig_rtr    = (n_waves == 1) || (wave_stride == rtr_total_u16);
    const int64 lane        = (int64)read_lane_id_4b_b();

    if (mode_count < -2 || mode_count == 0) return;
    if (v2 && (K != 8 || T < 2 || T > 16 || C != T || NE != 256 ||
               wave_slots < 8 || wave_slots > 64 || (wave_slots & 7) ||
               n_waves < 1 || n_waves > 2 || S_total != n_waves * wave_slots ||
               S_total < K*T || wave_stride != 2*wave_slots || a3 != 1 ||
               rtr_off < 0 || rtr_off > get_dim_size(rtr_out, 0)/(compact ? 1 : 8) - 2*S_total)) return;

    // Small single-wave decode has eight routes per token and one descriptor per
    // slot in each projection. Keep the row-major first-use assignment, including
    // the T=1 convention that every route owns a separate slot.
    // TODO(rusty-bends-overhaul): every route owns a unique slot row and only the router slice changes.
    if (K == 8 && T <= 8 && S_total == 8 * T && n_waves == 1 &&
        wave_slots == S_total && a12 == 1 && a3 == 1 &&
        rtr_off >= 0 && rtr_off <= rtr_u16_cap - 2 * S_total) {
        const int first_word = rtr_off >> 1;
        const int odd = !v2 && (rtr_off & 1);
        const int last_word = first_word + S_total;
        unsigned int carry = 0, tail = 0;
        if (odd) {
            carry = (unsigned int)s_i32_ld_g(gen_addr(((int5){first_word, 0, 0, 0, 0}), rtr_in)) & 0xffffu;
            tail = (unsigned int)s_i32_ld_g(gen_addr(((int5){last_word, 0, 0, 0, 0}), rtr_in)) & 0xffff0000u;
        }

        // One token assigns the eight routes to eight independent slots, even for
        // repeated experts. Emit both router projections while each pair is in registers.
        if (T == 1 && C == 1) {
            const int5 origin = {0, 0, 0, 0, 0};
            v_i32_st_tnsr(origin, pos, lane);
            v_i32_st_tnsr(origin, slot_cnt, (int64)1);
#ifdef WAVE_PLAN_FP8
            int64 e = v_i32_max_b(v_i32_ld_tnsr_b(origin, rid), 0);
            v_i32_st_tnsr(origin, slot_exp, v_i32_sel_less_i32_b(e, NE, e, 0));
#endif
            unsigned int first_w3 = 0, carry3 = 0;
            #pragma unroll
            for (int k = 0; k < 8; k += 2) {
                int a = s_i32_ld_g(gen_addr(((int5){k, 0, 0, 0, 0}), rid));
                int b = s_i32_ld_g(gen_addr(((int5){k + 1, 0, 0, 0, 0}), rid));
                if (a < 0 || a >= NE) a = 0;
                if (b < 0 || b >= NE) b = 0;
                const unsigned int a12_id = (unsigned)(tbl_w12_base + a) & 0xffffu;
                const unsigned int b12_id = (unsigned)(tbl_w12_base + b) & 0xffffu;
                const unsigned int a3_id = (unsigned)(tbl_w3_base + a) & 0xffffu;
                const unsigned int b3_id = (unsigned)(tbl_w3_base + b) & 0xffffu;
                const unsigned int w12 = odd ? carry | (a12_id << 16) : a12_id | (b12_id << 16);
                const unsigned int w3 = odd ? carry3 | (a3_id << 16) : a3_id | (b3_id << 16);
                const int wi = first_word + (k >> 1);
                s_i32_st_g(gen_addr(((int5){wi, 0, 0, 0, 0}), rtr_out), (int)w12);
                if (k == 0) first_w3 = w3;
                else s_i32_st_g(gen_addr(((int5){wi + 4, 0, 0, 0, 0}), rtr_out), (int)w3);
                carry = b12_id;
                carry3 = b3_id;
            }
            if (odd) {
                first_w3 |= carry;
                s_i32_st_g(gen_addr(((int5){last_word, 0, 0, 0, 0}), rtr_out), (int)(tail | carry3));
            }
            s_i32_st_g(gen_addr(((int5){first_word + 4, 0, 0, 0, 0}), rtr_out), (int)first_w3);
            return;
        }

        for (int t = 0; t < T; ++t) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
                if (e < 0 || e >= NE) e = 0;
                RID_LOC[t * 8 + k] = e;
                CUR_SLOT[e] = 0;
            }
        }
        int used = 0;
        int64 counts = 0;
#ifdef WAVE_PLAN_FP8
        int64 experts = -1;
#endif
        for (int t = 0; t < T; ++t) {
            int64 positions = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = RID_LOC[t * 8 + k];
                const int state = CUR_SLOT[e];
                int slot = state >> 8;
                int row = state & 255;
                if (T == 1 || row == 0 || row == C) {
                    slot = used++;
                    row = 0;
                    SLOT_EXP[slot] = e;
#ifdef WAVE_PLAN_FP8
                    experts = v_i32_sel_eq_i32_b(lane, slot, e, experts);
#endif
                }
                CUR_SLOT[e] = (slot << 8) | (row + 1);
                if (v2) SLOT_CNT[slot] = row + 1;
                counts = v_i32_sel_eq_i32_b(lane, slot, row + 1, counts);
                positions = v_i32_sel_eq_i32_b(lane, k, slot * C + row, positions);
            }
            v_i32_st_tnsr(((int5){0, t, 0, 0, 0}), pos, positions);
        }
        v_i32_st_tnsr(((int5){0, 0, 0, 0, 0}), slot_cnt, counts);
#ifdef WAVE_PLAN_FP8
        v_i32_st_tnsr(((int5){0, 0, 0, 0, 0}), slot_exp, experts);
#endif
        if (v2) {
            if (compact) wave_words(rtr_out, rtr_off, wave_slots, 0, used);
            else wave_slots_v2(rtr_out, rtr_off, wave_slots, tbl_w12_base, tbl_w3_base, 0, used, C);
            return;
        }
        // Scalar router stores share the cache domain of the two boundary reads.
        // Carry the final W12 halfword into the first W3 word on an odd start.
        int wi = first_word;
        for (int phase = 0; phase < 2; ++phase) {
            const int base = phase == 0 ? tbl_w12_base : tbl_w3_base;
            for (int s = 0; s < S_total; s += 2) {
                unsigned int a = s < used ? (unsigned int)(base + SLOT_EXP[s]) & 0xffffu : 0xffffu;
                unsigned int b = s + 1 < used ? (unsigned int)(base + SLOT_EXP[s + 1]) & 0xffffu : 0xffffu;
                unsigned int word = odd ? (carry | (a << 16)) : (a | (b << 16));
                carry = b;
                s_i32_st_g(gen_addr(((int5){wi, 0, 0, 0, 0}), rtr_out), (int)word);
                ++wi;
            }
        }
        if (odd)
            s_i32_st_g(gen_addr(((int5){last_word, 0, 0, 0, 0}), rtr_out), (int)(tail | carry));
        return;
    }

    // SLM-tiled phase-separated planner for all batch widths T = 1..65536 (K <= 16, NE <= 512, S <= 512):
    //   - T == 1 decode fast path skips CUR_SLOT[0..NE] initialization.
    //   - General path processes tokens in chunks of `t_blk_max = 512 / K` rows (`t_blk_max * K <= 512`):
    //     (A) read-only HBM burst into RID_LOC[512] (sequential L0-cache hits, zero interleaved stores),
    //     (B) pure SLM slot assignment into CUR_SLOT/SLOT_EXP/SLOT_CNT/POS_LOC[512],
    //     (C) vectorized 256-byte VPU tensor stores (`v_i32_st_tnsr`) for `pos`.
    //   - Followed by vectorized `slot_cnt`/`slot_exp` stores and vectorized 64-word `rtr_out` stores.
    if (T == 1 && C >= 1 && K <= S_total) {
        for (int k = 0; k < K; ++k) {
            RID_LOC[k] = s_i32_ld_g(gen_addr(((int5){k, 0, 0, 0, 0}), rid));
        }
        int64 pv = 0;
        for (int k = 0; k < K; ++k) {
            int e = RID_LOC[k];
            if (e < 0 || e >= NE) e = 0;
            SLOT_EXP[k] = e;
            SLOT_CNT[k] = 1;
            pv = v_i32_sel_eq_i32_b(lane, k, k * C, pv);
        }
        for (int s = K; s < S_total; ++s) {
            SLOT_EXP[s] = -1;
            SLOT_CNT[s] = 0;
        }
        v_i32_st_tnsr(((int5){0, 0, 0, 0, 0}), pos, pv);
    } else {
        for (int e = 0; e < NE; ++e) CUR_SLOT[e] = -1;
        for (int s = 0; s < S_total; ++s) {
            SLOT_EXP[s] = -1;
            SLOT_CNT[s] = 0;
        }
        int used = 0;
        const int t_blk_max = (K > 0) ? (512 / K) : 1;
        for (int t0 = 0; t0 < T; t0 += t_blk_max) {
            const int t_end = (t0 + t_blk_max < T) ? (t0 + t_blk_max) : T;
            const int n_rows = t_end - t0;

            for (int dt = 0; dt < n_rows; ++dt) {
                const int t = t0 + dt;
                for (int k = 0; k < K; ++k) {
                    RID_LOC[dt * K + k] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
                }
            }

            for (int dt = 0; dt < n_rows; ++dt) {
                for (int k = 0; k < K; ++k) {
                    int e = RID_LOC[dt * K + k];
                    if (e < 0 || e >= NE) e = 0;
                    int s = CUR_SLOT[e];
                    if (s < 0 || SLOT_CNT[s] >= C) {
                        if (used < S_total) {
                            s = used++;
                            CUR_SLOT[e] = s;
                            SLOT_EXP[s] = e;
                            SLOT_CNT[s] = 0;
                        } else {
                            s = S_total - 1;
                        }
                    }
                    int r = SLOT_CNT[s];
                    if (r < C) SLOT_CNT[s] = r + 1;
                    else r = C - 1;
                    POS_LOC[dt * K + k] = s * C + r;
                }
            }

            for (int dt = 0; dt < n_rows; ++dt) {
                int64 pv = 0;
                for (int k = 0; k < K; ++k) {
                    pv = v_i32_sel_eq_i32_b(lane, k, POS_LOC[dt * K + k], pv);
                }
                v_i32_st_tnsr(((int5){0, t0 + dt, 0, 0, 0}), pos, pv);
            }
        }
    }

    // Vectorized 256-byte VPU tensor stores for `slot_cnt` (and `slot_exp` for FP8).
    for (int s0 = 0; s0 < S_total; s0 += 64) {
        int64 cv = 0;
#ifdef WAVE_PLAN_FP8
        int64 ev = 0;
#endif
        const int lim = (s0 + 64 < S_total) ? 64 : (S_total - s0);
        for (int j = 0; j < lim; ++j) {
            cv = v_i32_sel_eq_i32_b(lane, j, SLOT_CNT[s0 + j], cv);
#ifdef WAVE_PLAN_FP8
            ev = v_i32_sel_eq_i32_b(lane, j, SLOT_EXP[s0 + j], ev);
#endif
        }
        v_i32_st_tnsr(((int5){s0, 0, 0, 0, 0}), slot_cnt, cv);
#ifdef WAVE_PLAN_FP8
        v_i32_st_tnsr(((int5){s0, 0, 0, 0, 0}), slot_exp, ev);
#endif
    }

    if (v2) {
        for (int wave = 0; wave < n_waves; ++wave) {
            const int first = wave * wave_slots;
            int used = first;
            while (used < first + wave_slots && SLOT_CNT[used]) ++used;
            if (compact) wave_words(rtr_out, rtr_off + wave * wave_stride, wave_slots, first, used);
            else wave_slots_v2(rtr_out, rtr_off + wave * wave_stride, wave_slots,
                          tbl_w12_base + wave * 2 * NE, tbl_w3_base + wave * 2 * NE,
                          first, used, C);
        }
        return;
    }
    if (contig_rtr) {
        // Read at-most-2 odd boundary words from `rtr_in` before streaming vectorized stores.
        const int rtr_span_u16 = n_waves * rtr_total_u16;
        const int head_wi = (rtr_off >= 0 && rtr_off < rtr_u16_cap && (rtr_off & 1)) ? (rtr_off >> 1) : -1;
        const int rtr_end = rtr_off + rtr_span_u16;
        const int tail_u16 = rtr_end - 1;
        const int tail_wi = (rtr_span_u16 > 0 && tail_u16 >= 0 && tail_u16 < rtr_u16_cap && (rtr_end & 1))
                                ? (tail_u16 >> 1)
                                : -1;
        const unsigned int old_head =
            (head_wi >= 0) ? (unsigned int)s_i32_ld_g(gen_addr(((int5){head_wi, 0, 0, 0, 0}), rtr_in)) : 0u;
        const unsigned int old_tail =
            (tail_wi >= 0 && tail_wi != head_wi)
                ? (unsigned int)s_i32_ld_g(gen_addr(((int5){tail_wi, 0, 0, 0, 0}), rtr_in))
                : old_head;

        // Pack router u32 words sequentially into 64-word (256-byte) cache-line-aligned VPU tensor
        // stores strictly disjoint from odd RMW boundary cache lines (`head_wi`/`tail_wi`), so no
        // 256-byte cache line is ever shared between scalar D-cache (`s_i32_ld_g`/`s_i32_st_g`)
        // and VPU `v_i32_st_tnsr`.
        const int head_cl = (head_wi >= 0) ? (head_wi >> 6) : -1;
        const int tail_cl = (tail_wi >= 0) ? (tail_wi >> 6) : -1;
        int cur_wi = -1;
        unsigned int cur_word = 0u;
        int cur_mask = 0;
        int vec_base_wi = -1;
        int vec_n = 0;
        int64 vec_w = 0;
        const int rtr_i32_cap = rtr_u16_cap >> 1;
        for (int w = 0; w < n_waves; ++w) {
            int p = rtr_off + w * wave_stride;
            for (int phase = 0; phase < 2; ++phase) {
                const int tbl_base = (phase == 0) ? tbl_w12_base : tbl_w3_base;
                const int reps = (phase == 0) ? a12 : a3;
                for (int b = 0; b < wave_slots; ++b) {
                    const int s = w * wave_slots + b;
                    const int e = (s < S_total) ? SLOT_EXP[s] : -1;
                    const unsigned int entry = (e >= 0) ? (unsigned int)(tbl_base + e) : 0xFFFFu;
                    for (int a = 0; a < reps; ++a) {
                        const int idx = p++;
                        if (idx >= 0 && idx < rtr_u16_cap) {
                            const int wi = idx >> 1;
                            if (wi != cur_wi) {
                                if (cur_wi >= 0 && cur_mask != 0) {
                                    unsigned int outw = cur_word;
                                    if (cur_mask != 3) {
                                        const unsigned int old =
                                            (cur_wi == head_wi) ? old_head : ((cur_wi == tail_wi) ? old_tail : 0u);
                                        outw = (cur_mask == 1)
                                            ? ((old & 0xFFFF0000u) | (cur_word & 0x0000FFFFu))
                                            : ((old & 0x0000FFFFu) | (cur_word & 0xFFFF0000u));
                                    }
                                    const int cur_cl = cur_wi >> 6;
                                    const int can_start_vec =
                                        (vec_n == 0) && ((cur_wi & 63) == 0) &&
                                        (cur_cl != head_cl) && (cur_cl != tail_cl) &&
                                        (cur_wi + 64 <= rtr_i32_cap);
                                    if (can_start_vec) {
                                        vec_base_wi = cur_wi;
                                    }
                                    if (can_start_vec || (vec_n > 0 && cur_wi == vec_base_wi + vec_n)) {
                                        vec_w = v_i32_sel_eq_i32_b(lane, vec_n, (int)outw, vec_w);
                                        RTR_TAIL[vec_n] = (int)outw;
                                        vec_n++;
                                        if (vec_n == 64) {
                                            v_i32_st_tnsr(((int5){vec_base_wi, 0, 0, 0, 0}), rtr_out, vec_w);
                                            vec_n = 0;
                                            vec_w = 0;
                                        }
                                    } else {
                                        for (int j = 0; j < vec_n; ++j) {
                                            s_i32_st_g(gen_addr(((int5){vec_base_wi + j, 0, 0, 0, 0}), rtr_out), RTR_TAIL[j]);
                                        }
                                        vec_n = 0;
                                        vec_w = 0;
                                        s_i32_st_g(gen_addr(((int5){cur_wi, 0, 0, 0, 0}), rtr_out), (int)outw);
                                    }
                                }
                                cur_wi = wi;
                                cur_word = 0u;
                                cur_mask = 0;
                            }
                            const unsigned int v16 = entry & 0xFFFFu;
                            if (idx & 1) {
                                cur_word = (cur_word & 0x0000FFFFu) | (v16 << 16);
                                cur_mask |= 2;
                            } else {
                                cur_word = (cur_word & 0xFFFF0000u) | v16;
                                cur_mask |= 1;
                            }
                        }
                    }
                }
            }
        }
        // Flush final word and any remaining < 64 partial vector words safely via scalar stores.
        if (cur_wi >= 0 && cur_mask != 0) {
            unsigned int outw = cur_word;
            if (cur_mask != 3) {
                const unsigned int old =
                    (cur_wi == head_wi) ? old_head : ((cur_wi == tail_wi) ? old_tail : 0u);
                outw = (cur_mask == 1)
                    ? ((old & 0xFFFF0000u) | (cur_word & 0x0000FFFFu))
                    : ((old & 0x0000FFFFu) | (cur_word & 0xFFFF0000u));
            }
            const int cur_cl = cur_wi >> 6;
            const int can_start_vec =
                (vec_n == 0) && ((cur_wi & 63) == 0) &&
                (cur_cl != head_cl) && (cur_cl != tail_cl) &&
                (cur_wi + 64 <= rtr_i32_cap);
            if (can_start_vec) {
                vec_base_wi = cur_wi;
            }
            if (can_start_vec || (vec_n > 0 && cur_wi == vec_base_wi + vec_n)) {
                vec_w = v_i32_sel_eq_i32_b(lane, vec_n, (int)outw, vec_w);
                RTR_TAIL[vec_n] = (int)outw;
                vec_n++;
                if (vec_n == 64) {
                    v_i32_st_tnsr(((int5){vec_base_wi, 0, 0, 0, 0}), rtr_out, vec_w);
                    vec_n = 0;
                }
            } else {
                for (int j = 0; j < vec_n; ++j) {
                    s_i32_st_g(gen_addr(((int5){vec_base_wi + j, 0, 0, 0, 0}), rtr_out), RTR_TAIL[j]);
                }
                vec_n = 0;
                s_i32_st_g(gen_addr(((int5){cur_wi, 0, 0, 0, 0}), rtr_out), (int)outw);
            }
        }
        for (int j = 0; j < vec_n; ++j) {
            s_i32_st_g(gen_addr(((int5){vec_base_wi + j, 0, 0, 0, 0}), rtr_out), RTR_TAIL[j]);
        }
        return;
    }

    int cur_wi = -1;
    unsigned int cur_word = 0u;
    int cur_mask = 0;
    for (int w = 0; w < n_waves; ++w) {
        int p = rtr_off + w * wave_stride;
        for (int b = 0; b < wave_slots; ++b) {
            const int s = w * wave_slots + b;
            const int e = (s < S_total) ? SLOT_EXP[s] : -1;
            const unsigned int entry = (e >= 0) ? (unsigned int)(tbl_w12_base + e) : 0xFFFFu;
            for (int a = 0; a < a12; ++a)
                RTR_PUT_U16(p++, entry);
        }
        for (int b = 0; b < wave_slots; ++b) {
            const int s = w * wave_slots + b;
            const int e = (s < S_total) ? SLOT_EXP[s] : -1;
            const unsigned int entry = (e >= 0) ? (unsigned int)(tbl_w3_base + e) : 0xFFFFu;
            for (int a = 0; a < a3; ++a)
                RTR_PUT_U16(p++, entry);
        }
    }
    rtr_flush(rtr_in, rtr_out, cur_wi, cur_word, cur_mask);
}

#elif defined(WAVE_SWIGLU)

// Fused SwiGLU for contiguous Wave 1 output `gu bf16 {2*EF, C, B}` -> `act bf16 {EF, C, B}`.
// Skips unused slots (`slot_cnt[b] <= 0`) and unused tail rows (`c >= slot_cnt[b]`).
// Index space {B}: one point per slot.
void main(tensor gu, tensor slot_cnt, tensor act)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int EF = get_dim_size(act, 0);
    const int C  = get_dim_size(act, 1);
    const int NV = EF >> 7;
    for (int b = off[0]; b < off[0] + sz[0]; ++b) {
        int cnt = s_i32_ld_g(gen_addr(((int5){b, 0, 0, 0, 0}), slot_cnt));
        if (cnt <= 0) continue;
        if (cnt > C) cnt = C;
        for (int c = 0; c < cnt; ++c) {
#ifdef WIDE_ROWS   // all vectors of a row interleaved; bit-identical
            #pragma unroll 4
#endif
            for (int v = 0; v < NV; ++v) {
                const bfloat128 gv = v_bf16_ld_tnsr_b(((int5){128 * v, c, b, 0, 0}), gu);
                const bfloat128 uv = v_bf16_ld_tnsr_b(((int5){EF + 128 * v, c, b, 0, 0}), gu);
                const float128 gf = v_convert_bf16_to_f32_all_b(gv);
                const float128 uf = v_convert_bf16_to_f32_all_b(uv);
                float128 hf;
                hf.v1 = SWIGLU(gf.v1, uf.v1);
                hf.v2 = SWIGLU(gf.v2, uf.v2);
                v_bf16_st_tnsr(((int5){128 * v, c, b, 0, 0}), act, v_convert_f32_to_bf16_all_b(hf, SW_RHNE));
            }
        }
    }
}

#elif defined(WAVE_GATHER_FP8)

// Full 64-lane max broadcast across all 4 dual groups.
#define MAX64(a_, P8_, P4_, P2_, P1_) ({                  \
    float64 _m = DGMAX((a_), P8_, P4_, P2_, P1_);         \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 1, 0, 3, 2));        \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 2, 3, 0, 1));        \
    _m; })

#define FP8_MAX_VAL 240.0f
#define FP8_INV_MAX (1.0f / 240.0f)

__local__ int PK[16];
__local__ bfloat128 XV[32];

// Dynamic per-row FP8 (E4M3) gather: quantizes each input token row `x[:, t]` once using its
// exact per-row amax (`row_s = amax / 240`, `inv_s = 240 / amax`, single-rounding F32 -> FP8)
// and scatters the quantized FP8 row + scale to `xg8[:, pos[k, t]]` and `x_scale[pos[k, t]]`
// for all `k = 0..K-1`. Rows with `amax <= W4_AMIN` (`2^-100`, ~7.89e-31f in `moe_w4_common.h`)
// are zeroed with unit scale `1.0f` to avoid reciprocal overflow.
// Index space {T}: one point per token row.
// -DDIRECT_ONE_ROW (Direct, a step of one row, K = 8): plans the row's slots too (direct_rows_slots.h), route k in slot k:
// in0 rid i32 {8, 1} -> out0 pos i32 {8, 1}, out1 the route words u32 {offset + 16}, out2 the rows a slot i32 {8}; in1 x -> out3 xg8,
// out4 x_scale. Index space {1}. Scalar: the offset.
#ifdef DIRECT_ONE_ROW
#include "direct_rows_slots.h"
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt, tensor x, tensor xg8, tensor x_scale, unsigned offset)
{
    if (offset >= 32u || !plan_one_row(rid, pos, compact_words, scnt, offset)) return;
    const int K = 8;
#else
void main(tensor x, tensor pos, tensor xg8, tensor x_scale, int K)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
#endif
    const int H  = get_dim_size(x, 0);
    const int NB = H >> 8; // number of 256-element FP8 store chunks
    const int NV = H >> 7; // number of 128-element BF16 load chunks (<= 32)
    const uchar256 P8 = xor_pat16(8), P4 = xor_pat16(4), P2 = xor_pat16(2), P1 = xor_pat16(1);

#ifdef DIRECT_ONE_ROW
    for (int t = 0; t < 1; ++t) {
        for (int k = 0; k < K; ++k) PK[k] = k;
#else
    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        for (int k = 0; k < K; ++k) PK[k] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), pos));
        if (PK[0] < 0) continue;
#endif

        float64 vmax = 0.0f;
        for (int v = 0; v < NV; ++v) {
            const bfloat128 bv = v_bf16_ld_tnsr_b(((int5){128 * v, t, 0, 0, 0}), x);
            XV[v] = bv;
            const float128 f = v_convert_bf16_to_f32_all_b(bv);
            vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)));
        }
        const float64 amax = MAX64(vmax, P8, P4, P2, P1);
        const float64 inv_v = v_f32_sel_grt_f32_b(amax, W4_AMIN, RECIP(amax) * FP8_MAX_VAL, 0.0f);
        const float64 rs_v  = v_f32_sel_grt_f32_b(amax, W4_AMIN, amax * FP8_INV_MAX, 1.0f);

        for (int b = 0; b < NB; ++b) {
            const float128 f0 = convert_bfloat128_to_float128(XV[2 * b], SW_LINEAR);
            const float128 f1 = convert_bfloat128_to_float128(XV[2 * b + 1], SW_LINEAR);
            float256 q;
            q.v1 = f0.v1 * inv_v;
            q.v2 = f0.v2 * inv_v;
            q.v3 = f1.v1 * inv_v;
            q.v4 = f1.v2 * inv_v;
            const minifloat256 q8 = convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            for (int k = 0; k < K; ++k) {
                v_f8_st_tnsr(((int5){256 * b, PK[k], 0, 0, 0}), xg8, q8);
            }
        }
        for (int k = 0; k < K; ++k) {
            v_f32_st_tnsr(((int5){0, PK[k], 0, 0, 0}), x_scale, rs_v);
        }
    }
}

#elif defined(WAVE_SWIGLU_FP8)

#define MAX64(a_, P8_, P4_, P2_, P1_) ({                  \
    float64 _m = DGMAX((a_), P8_, P4_, P2_, P1_);         \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 1, 0, 3, 2));        \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 2, 3, 0, 1));        \
    _m; })

#define FP8_MAX_VAL 240.0f
#define FP8_INV_MAX (1.0f / 240.0f)

__local__ float64 S12G[32];
__local__ float64 S12U[32];
#ifndef WIDE_ROWS
__local__ float64 HV[32];
#endif

#ifdef WIDE_ROWS
// `R` whole rows from row `c` of slot `b` (EF = 512), all their vectors in registers and in flight at once. Same operations
// per element as the plain loop below, bit-identical.
template <int R>
static inline void swiglu_rows(tensor gu, tensor x_scale, tensor act8, tensor a_scale, int c, int b,
                               uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    float64 h[R][8], vmax[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float64 xsv = s_f32_ld_g(gen_addr(((int5){0, c + r, b, 0, 0}), x_scale));
        vmax[r] = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float128 gf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){128 * v, c + r, b, 0, 0}), gu), SW_LINEAR);
            const float128 uf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){512 + 128 * v, c + r, b, 0, 0}), gu), SW_LINEAR);
            const float64 h0 = SWIGLU(gf.v1 * (xsv * S12G[2 * v]), uf.v1 * (xsv * S12U[2 * v]));
            const float64 h1 = SWIGLU(gf.v2 * (xsv * S12G[2 * v + 1]), uf.v2 * (xsv * S12U[2 * v + 1]));
            h[r][2 * v] = h0;
            h[r][2 * v + 1] = h1;
            vmax[r] = v_f32_max_b(vmax[r], v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)));
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float64 amax = MAX64(vmax[r], P8, P4, P2, P1);
        const float64 inv_v = v_f32_sel_grt_f32_b(amax, W4_AMIN, RECIP(amax) * FP8_MAX_VAL, 0.0f);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float256 q;
            q.v1 = h[r][4 * p] * inv_v;
            q.v2 = h[r][4 * p + 1] * inv_v;
            q.v3 = h[r][4 * p + 2] * inv_v;
            q.v4 = h[r][4 * p + 3] * inv_v;
            v_f8_st_tnsr(((int5){256 * p, c + r, b, 0, 0}), act8,
                         convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        v_f32_st_tnsr(((int5){0, c + r, b, 0, 0}), a_scale, v_f32_sel_grt_f32_b(amax, W4_AMIN, amax * FP8_INV_MAX, 1.0f));
    }
}
#endif

// Fused FP8 dequant + SwiGLU + dynamic per-row FP8 requant for Wave 1 output:
//   gu bf16 {2*EF, C, B}, s12 f32 {2*EF, NE}, x_scale f32 {1, C, B}, slot_cnt i32 {B}, slot_exp i32 {B}
//   -> act8 fp8_143 {EF, C, B}, a_scale f32 {1, C, B}
// Rows with `amax <= W4_AMIN` (`2^-100`, ~7.89e-31f in `moe_w4_common.h`) are zeroed with unit
// scale `1.0f` to avoid reciprocal overflow.
// Index space {B}: one point per wave slot.
// -DWIDE_ROWS -DFEW_ROWS (Direct, with SLOT_WORDS): for slots of one or two rows, a row at a time, a third of the code.
// -DSLOT_WORDS (Direct): `slot_exp` is the aligned view of the published compact route words
// (`rows << 16 | expert`, slot `b` at word `word0 + b`); the expert is the low half.
#ifdef SLOT_WORDS
void main(tensor gu, tensor s12, tensor x_scale, tensor slot_cnt, tensor slot_exp,
          tensor act8, tensor a_scale, int word0)
#else
void main(tensor gu, tensor s12, tensor x_scale, tensor slot_cnt, tensor slot_exp,
          tensor act8, tensor a_scale)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int EF = get_dim_size(act8, 0);
    const int C  = get_dim_size(act8, 1);
    const int NE = get_dim_size(s12, 1);
    const int NV = EF >> 7; // 128-element chunks (<= 16 for EF <= 2048)
#ifndef WIDE_ROWS
    const int NB = EF >> 8; // 256-element FP8 chunks
#else
    if (EF != 512) return;
#endif
    const uchar256 P8 = xor_pat16(8), P4 = xor_pat16(4), P2 = xor_pat16(2), P1 = xor_pat16(1);

    for (int b = off[0]; b < off[0] + sz[0]; ++b) {
        int cnt = s_i32_ld_g(gen_addr(((int5){b, 0, 0, 0, 0}), slot_cnt));
#ifdef FEW_ROWS   // (both words asked for together)
        int e = s_i32_ld_g(gen_addr(((int5){word0 + b, 0, 0, 0, 0}), slot_exp)) & 0xffff;
#endif
        if (cnt <= 0) continue;
        if (cnt > C) cnt = C;
#if defined(FEW_ROWS)
#elif defined(SLOT_WORDS)
        int e = s_i32_ld_g(gen_addr(((int5){word0 + b, 0, 0, 0, 0}), slot_exp)) & 0xffff;
#else
        int e = s_i32_ld_g(gen_addr(((int5){b, 0, 0, 0, 0}), slot_exp));
#endif
        if (e < 0 || e >= NE) e = 0;

        for (int v = 0; v < NV; ++v) {
            S12G[2 * v]     = v_f32_ld_tnsr_b(((int5){128 * v,           e, 0, 0, 0}), s12);
            S12G[2 * v + 1] = v_f32_ld_tnsr_b(((int5){128 * v + 64,      e, 0, 0, 0}), s12);
            S12U[2 * v]     = v_f32_ld_tnsr_b(((int5){EF + 128 * v,      e, 0, 0, 0}), s12);
            S12U[2 * v + 1] = v_f32_ld_tnsr_b(((int5){EF + 128 * v + 64, e, 0, 0, 0}), s12);
        }

#ifdef WIDE_ROWS
        int c = 0;
#ifdef FEW_ROWS
        for (; c < cnt; ++c) swiglu_rows<1>(gu, x_scale, act8, a_scale, c, b, P8, P4, P2, P1);
#else
        for (; c + 2 <= cnt; c += 2) swiglu_rows<2>(gu, x_scale, act8, a_scale, c, b, P8, P4, P2, P1);
        if (c < cnt) swiglu_rows<1>(gu, x_scale, act8, a_scale, c, b, P8, P4, P2, P1);
#endif
#else
        for (int c = 0; c < cnt; ++c) {
            const float xs = s_f32_ld_g(gen_addr(((int5){0, c, b, 0, 0}), x_scale));
            const float64 xsv = xs;
            float64 vmax = 0.0f;
            for (int v = 0; v < NV; ++v) {
                const bfloat128 gv = v_bf16_ld_tnsr_b(((int5){128 * v, c, b, 0, 0}), gu);
                const bfloat128 uv = v_bf16_ld_tnsr_b(((int5){EF + 128 * v, c, b, 0, 0}), gu);
                const float128 gf = convert_bfloat128_to_float128(gv, SW_LINEAR);
                const float128 uf = convert_bfloat128_to_float128(uv, SW_LINEAR);
                const float64 g0 = gf.v1 * (xsv * S12G[2 * v]);
                const float64 g1 = gf.v2 * (xsv * S12G[2 * v + 1]);
                const float64 u0 = uf.v1 * (xsv * S12U[2 * v]);
                const float64 u1 = uf.v2 * (xsv * S12U[2 * v + 1]);
                const float64 h0 = SWIGLU(g0, u0);
                const float64 h1 = SWIGLU(g1, u1);
                HV[2 * v]     = h0;
                HV[2 * v + 1] = h1;
                vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)));
            }
            const float64 amax = MAX64(vmax, P8, P4, P2, P1);
            const float64 inv_v = v_f32_sel_grt_f32_b(amax, W4_AMIN, RECIP(amax) * FP8_MAX_VAL, 0.0f);
            const float64 rs_v  = v_f32_sel_grt_f32_b(amax, W4_AMIN, amax * FP8_INV_MAX, 1.0f);

            for (int p = 0; p < NB; ++p) {
                float256 q;
                q.v1 = HV[4 * p]     * inv_v;
                q.v2 = HV[4 * p + 1] * inv_v;
                q.v3 = HV[4 * p + 2] * inv_v;
                q.v4 = HV[4 * p + 3] * inv_v;
                v_f8_st_tnsr(((int5){256 * p, c, b, 0, 0}), act8,
                             convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
            v_f32_st_tnsr(((int5){0, c, b, 0, 0}), a_scale, rs_v);
        }
#endif
    }
}

#elif defined(WAVE_COMB_FP8)

__local__ int PK[16];
__local__ int EK[16];
__local__ float WK[16];

// Fused FP8 dequant + weighted expert combine + shared-expert residual add:
//   yb bf16 {H, S*C}, s3 f32 {H, NE}, a_scale f32 {1, S*C}, pos i32 {K, T}, rid i32 {K, T},
//   rw f32 {K, T}, mo bf16 {H, T} -> sr bf16 {H, T}
// Index space {H/128, T}: parallelizes across both hidden chunks and tokens (saturating all 24 TPCs).
void main(tensor yb, tensor s3, tensor a_scale, tensor pos, tensor rid, tensor rw, tensor mo,
          tensor sr, int K)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int NE = get_dim_size(s3, 1);

    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
#ifdef WIDE_ROWS
        // A word from global memory takes far longer than the arithmetic of a row, so eight experts' words are asked for
        // together: a row waits for two answers, not for one after every word.
        if (K == 8) {
            int p[8], e[8];
            float w[8], as[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) p[k] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), pos));
            #pragma unroll
            for (int k = 0; k < 8; ++k) e[k] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            #pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = s_f32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rw));
            if (p[0] < 0) continue;
            #pragma unroll
            for (int k = 0; k < 8; ++k) as[k] = s_f32_ld_g(gen_addr(((int5){0, p[k], 0, 0, 0}), a_scale));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                PK[k] = p[k];
                EK[k] = (e[k] < 0 || e[k] >= NE) ? 0 : e[k];
                WK[k] = (w[k] == 0.0f) ? 0.0f : (w[k] * as[k]);
            }
        } else
#endif
        {
        for (int k = 0; k < K; ++k) PK[k] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), pos));
        if (PK[0] < 0) continue;
        for (int k = 0; k < K; ++k) {
            int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            if (e < 0 || e >= NE) e = 0;
            EK[k] = e;
            const float w = s_f32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rw));
            const float as = s_f32_ld_g(gen_addr(((int5){0, PK[k], 0, 0, 0}), a_scale));
            WK[k] = (w == 0.0f) ? 0.0f : (w * as);
        }
        }
#ifdef WIDE_ROWS
        // No weight is zero in almost every row, so nothing has to be skipped: all eight experts of two chunks in
        // flight, summed in the same order.
        int all = K == 8 && (sz[0] & 1) == 0;
        for (int k = 0; k < K; ++k) all &= WK[k] != 0.0f;
        if (all) {
            for (int v = off[0]; v < off[0] + sz[0]; v += 2) {
                float128 acc[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[i] = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){128 * (v + i), t, 0, 0, 0}), mo), SW_LINEAR);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float64 wv = WK[k];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float128 y = convert_bfloat128_to_float128(
                            v_bf16_ld_tnsr_b(((int5){128 * (v + i), PK[k], 0, 0, 0}), yb), SW_LINEAR);
                        acc[i].v1 = acc[i].v1 + (wv * v_f32_ld_tnsr_b(((int5){128 * (v + i), EK[k], 0, 0, 0}), s3)) * y.v1;
                        acc[i].v2 = acc[i].v2 + (wv * v_f32_ld_tnsr_b(((int5){128 * (v + i) + 64, EK[k], 0, 0, 0}), s3)) * y.v2;
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    v_bf16_st_tnsr(((int5){128 * (v + i), t, 0, 0, 0}), sr, convert_float128_to_bfloat128(acc[i], SW_LINEAR | SW_RHNE));
            }
            continue;
        }
#endif
        for (int v = off[0]; v < off[0] + sz[0]; ++v) {
            float128 acc = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b(((int5){128 * v, t, 0, 0, 0}), mo), SW_LINEAR);
            for (int k = 0; k < K; ++k) {
                const float wk = WK[k];
                if (wk == 0.0f) continue;
                const float64 wv = wk;
                const float128 y = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b(((int5){128 * v, PK[k], 0, 0, 0}), yb), SW_LINEAR);
                const float64 s0 = v_f32_ld_tnsr_b(((int5){128 * v,      EK[k], 0, 0, 0}), s3);
                const float64 s1 = v_f32_ld_tnsr_b(((int5){128 * v + 64, EK[k], 0, 0, 0}), s3);
                acc.v1 = acc.v1 + (wv * s0) * y.v1;
                acc.v2 = acc.v2 + (wv * s1) * y.v2;
            }
            v_bf16_st_tnsr(((int5){128 * v, t, 0, 0, 0}), sr,
                           convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE));
        }
    }
}

#endif
