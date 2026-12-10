// On-card Wave MME routed-MoE planner and fused SwiGLU kernels for G2CF_MME_INDIRECT_V1.
//
// Builds (2 ELFs from one source):
//   -DWAVE_PLAN    gaudium_moe_wave_plan    rid i32 {K, T}, meta i32 {8}, rtr_in i32 {RTR_I32}
//                                           -> pos i32 {K, T}, rtr_out i32 {RTR_I32}, slot_cnt i32 {S}
//   -DWAVE_SWIGLU  gaudium_moe_wave_swiglu  gu bf16 {2*EF, C, B}, slot_cnt i32 {B}
//                                           -> act bf16 {EF, C, B}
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

void main(tensor rid, tensor meta, tensor rtr_in,
          tensor pos, tensor rtr_out, tensor slot_cnt,
          int K, int T, int NE, int C, int S_total)
{
    const int tbl_w12_base = s_i32_ld_g(gen_addr(((int5){0, 0, 0, 0, 0}), meta));
    const int tbl_w3_base  = s_i32_ld_g(gen_addr(((int5){1, 0, 0, 0, 0}), meta));
    const int rtr_off      = s_i32_ld_g(gen_addr(((int5){2, 0, 0, 0, 0}), meta));
    const int wave_stride  = s_i32_ld_g(gen_addr(((int5){3, 0, 0, 0, 0}), meta));
    const int wave_slots   = s_i32_ld_g(gen_addr(((int5){4, 0, 0, 0, 0}), meta));
    const int n_waves      = s_i32_ld_g(gen_addr(((int5){5, 0, 0, 0, 0}), meta));
    const int a12          = s_i32_ld_g(gen_addr(((int5){6, 0, 0, 0, 0}), meta));
    const int a3           = s_i32_ld_g(gen_addr(((int5){7, 0, 0, 0, 0}), meta));
    const int rtr_u16_cap  = get_dim_size(rtr_out, 0) * 2;

    // Fast path for T == 1 (K distinct experts per token): skip clearing CUR_SLOT[0..NE).
    if (T == 1 && C >= 1 && K <= S_total) {
        int cur_wi = -1;
        unsigned int cur_word = 0u;
        int cur_mask = 0;
        for (int k = 0; k < K; ++k) {
            int e = s_i32_ld_g(gen_addr(((int5){k, 0, 0, 0, 0}), rid));
            if (e < 0 || e >= NE) e = 0;
            SLOT_EXP[k] = e;
            s_i32_st_g(gen_addr(((int5){k, 0, 0, 0, 0}), pos), k * C);
            s_i32_st_g(gen_addr(((int5){k, 0, 0, 0, 0}), slot_cnt), 1);
        }
        for (int s = K; s < S_total; ++s) {
            SLOT_EXP[s] = -1;
            s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), slot_cnt), 0);
        }
        for (int w = 0; w < n_waves; ++w) {
            int p = rtr_off + w * wave_stride;
            for (int b = 0; b < wave_slots; ++b) {
                const int s = w * wave_slots + b;
                const int e = (s < S_total) ? SLOT_EXP[s] : -1;
                const unsigned int entry = (e >= 0) ? (unsigned int)(tbl_w12_base + e) : 0xFFFFu;
                for (int a = 0; a < a12; ++a) RTR_PUT_U16(p++, entry);
            }
            for (int b = 0; b < wave_slots; ++b) {
                const int s = w * wave_slots + b;
                const int e = (s < S_total) ? SLOT_EXP[s] : -1;
                const unsigned int entry = (e >= 0) ? (unsigned int)(tbl_w3_base + e) : 0xFFFFu;
                for (int a = 0; a < a3; ++a) RTR_PUT_U16(p++, entry);
            }
        }
        rtr_flush(rtr_in, rtr_out, cur_wi, cur_word, cur_mask);
        return;
    }

    for (int e = 0; e < NE; ++e) CUR_SLOT[e] = -1;
    for (int s = 0; s < S_total; ++s) {
        SLOT_EXP[s] = -1;
        SLOT_CNT[s] = 0;
    }

    int used = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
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
            s_i32_st_g(gen_addr(((int5){k, t, 0, 0, 0}), pos), s * C + r);
        }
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

    for (int s = 0; s < S_total; ++s) {
        s_i32_st_g(gen_addr(((int5){s, 0, 0, 0, 0}), slot_cnt), SLOT_CNT[s]);
    }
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

#endif
