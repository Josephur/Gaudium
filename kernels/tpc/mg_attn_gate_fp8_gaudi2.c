// gaudium_mg_attn_gate_fp8: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating with an
// FP8-143 output for the FP8 o_proj of the Direct-SCAL engine. The FP8 projections leave a power-of-two
// factor on V and on the gate projection (static per layer): the gate is rescaled by gs before the sigmoid,
// and the gated BF16 row is scaled by cs (cast scale over the V factor) and rounded to FP8 (RNE, clipped):
//   o[t, h*128 + d] = bf16( f32(ao) * f32(bf16(sigmoid(gs * f32(gate[t, h*128 + d])))) )
//   out = fp8( o * cs ),  gs = sc[gidx], cs = sc[cidx]
// AO_F32 builds read the deinterleaved F32 online-softmax accumulator (0..63 even, 64..127 odd lanes).
// in0 ao {128, 16*T, 2} (bf16, or f32 with AO_F32), in1 gate bf16 {4096, T}, in2 sc f32 {64},
// out0 out fp8 {4096, T}. Two heads (256 channels, one FP8 vector) per point: index space {16, T}.
// scalars: T, gidx, cidx.
// The gate factor is applied in BF16: a power of two there is the same exact product as in F32.
// Points are taken two at a time, four heads whose sigmoid chains overlap (see sigmoid_lut.h).
#include "sigmoid_lut.h"
// Batched requests have independent KV rows. The batch axis follows the two
// KV heads, whereas a prefill tile interleaves time with the query groups.
#ifdef AO_BATCH
#define GATE_AO(i_) const int5 e##i_ = {0, (2 * hp + i_) & 15, (2 * hp + i_) >> 4, t, 0}; \
    const bfloat128 a##i_ = v_bf16_ld_tnsr_b(e##i_, ao);
#define GATE_A(i_) v_convert_bf16_to_f32_all_b(a##i_)
#elif defined(AO_F32)
#define GATE_AO(i_) const int5 e##i_ = {0, ((2 * hp + i_) & 15) * T + t, (2 * hp + i_) >> 4, 0, 0}; \
    const int5 d##i_ = {64, ((2 * hp + i_) & 15) * T + t, (2 * hp + i_) >> 4, 0, 0}; \
    float128 a##i_; a##i_.v1 = v_f32_ld_tnsr_b(e##i_, ao); a##i_.v2 = v_f32_ld_tnsr_b(d##i_, ao);
#define GATE_A(i_) a##i_
#else
#define GATE_AO(i_) const int5 e##i_ = {0, ((2 * hp + i_) & 15) * T + t, (2 * hp + i_) >> 4, 0, 0}; \
    const bfloat128 a##i_ = v_bf16_ld_tnsr_b(e##i_, ao);
#define GATE_A(i_) v_convert_bf16_to_f32_all_b(a##i_)
#endif
#define GATE_LD(i_) const int5 c##i_ = {(2 * hp + i_) * 128, t, 0, 0, 0}; GATE_AO(i_) \
    const bfloat128 g##i_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(c##i_, gate), gs_v);
#define GATE_ACT(i_) const float128 s##i_ = mg_gate(g##i_); \
    const bfloat128 o##i_ = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(GATE_A(i_), s##i_.v1, s##i_.v2)), cs_v);
#ifdef SCALED_BF16
#define GATE_ST(i_, j_) v_bf16_st_tnsr(c##i_, out, o##i_); v_bf16_st_tnsr(c##j_, out, o##j_);
#else
#define GATE_ST(i_, j_) { bfloat256 q; q.v1 = o##i_; q.v2 = o##j_; \
    v_f8_st_tnsr(c##i_, out, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }
#endif

#ifdef AO_BATCH
void main(tensor ao, tensor gate, tensor sc, tensor out, int gidx, int cidx)
#else
void main(tensor ao, tensor gate, tensor sc, tensor out, int T, int gidx, int cidx)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 gc_ = {gidx, 0, 0, 0, 0};
    const int5 cc_ = {cidx, 0, 0, 0, 0};
    const float gs = s_f32_ld_g(gen_addr(gc_, sc));
    const float cs = s_f32_ld_g(gen_addr(cc_, sc));
    float128 cs_pair; cs_pair.v1 = cs; cs_pair.v2 = cs;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
    float128 gs_pair; gs_pair.v1 = gs; gs_pair.v2 = gs;
    const bfloat128 gs_v = v_convert_f32_to_bf16_all_b(gs_pair);
    const int p1 = idx[0] + isz[0];
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        int hp = idx[0];
        for (; hp + 2 <= p1; hp += 2) {
            GATE_LD(0) GATE_LD(1) GATE_LD(2) GATE_LD(3)
            GATE_ACT(0) GATE_ACT(1) GATE_ACT(2) GATE_ACT(3)
            GATE_ST(0, 1) GATE_ST(2, 3)
        }
        for (; hp < p1; ++hp) {
            GATE_LD(0) GATE_LD(1)
            GATE_ACT(0) GATE_ACT(1)
            GATE_ST(0, 1)
        }
    }
}
