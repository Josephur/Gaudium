// gaudium_ik_combine: the back end of an Inkling 2 attention layer: merge the chunk partials, add the attention sink, normalise,
// and gate the result with the sigmoid of the layer's gate projection:
//   M = max(sink, max_ch m_ch);   S = exp(sink - M) + sum_ch exp(m_ch - M) s_ch;   a = sum_ch exp(m_ch - M) ao_part_ch / S
//   core = bf16( a sigmoid(gate) )
// The sink is one more logit of the row's softmax whose value is zero: it only takes probability mass.
//  in0 ao_part f32 {128, R, B}   unnormalised partial outputs, B = G nch chunk-major, R = GQ T, channels in the value rows' order
//              or the blocks that products of several heads stored (ik_parts.h)
//              (the loader stores the value projection's rows so that this f32 block is in the split layout)
//  in1 stats   f32 {64, 2, R, B}
//  in2 qx      bf16 {QW, T}: channels [goff, goff + 128 NH) the gate projection, the checkpoint's order
//  in3 sink    bf16 {NH, T};  -DHEADS: channels [soff, soff + NH) of the rows, one more scalar; soff a multiple of 128
//  out0 core   bf16 {128 NH, T}, the checkpoint's order
//  index space {NH};  -DHEADS (Direct): {NH T}, the heads' rows.   scalars: T, nch, GQ, goff
#include "ik_common.h"
#include "mg_sigmoid.h"
#include "ik_parts.h"
// The sink of head h on every lane: from the row's vector (up to 32 heads), or alone.
#define SINKV(t_) ({ const float128 _k = LDB2(sink, soff, t_); LANE((h & 1) ? _k.v2 : _k.v1, hpat); })
#define SINK(t_) const int5 _kc = {soff + h, (t_), 0, 0, 0}; const float64 sk = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(_kc, sink)));
#define LDSTATS(row_, b_) ({ float128 _s; int5 _c = {0, 0, (row_), (b_), 0}; _s.v1 = v_f32_ld_tnsr_b(_c, stats); _c[1] = 1; _s.v2 = v_f32_ld_tnsr_b(_c, stats); _s; })
// e = (exp(sink - m), exp(m_ch - m))
#define MERGE(st_, m_) float128 _d; _d.v1 = v_f32_max_b(sk - (m_), -87.0f); _d.v2 = v_f32_max_b((st_).v1 - (m_), -87.0f); const float128 e = mg_exp(_d);
#ifdef KV8
#define SCALED(inv_) ((inv_) * spv)
#else
#define SCALED(inv_) (inv_)
#endif
#define OUT(o_, S_, t_) { const float64 _i = SCALED(ik_recip(S_)); const int5 _gc = {goff + 128 * h, (t_), 0, 0, 0}; \
    const bfloat128 _g = v_bf16_ld_tnsr_b(_gc, qx); const float128 _s = mg_sigmoid(_g, v_convert_bf16_to_f32_all_b(_g)); \
    float128 _o = MUL2(o_, _i, _i); _o = MUL2(_o, _s.v1, _s.v2); STB2(128 * h, (t_), core, _o) }

#ifdef KV8
void main(tensor ao_part, tensor stats, tensor qx, tensor sink, tensor core, int T, int nch, int GQ, int goff, int spv_bits)
#elif defined(HEADS)
void main(tensor ao_part, tensor stats, tensor qx, tensor sink, tensor core, int T, int nch, int GQ, int goff, int soff)
#else
void main(tensor ao_part, tensor stats, tensor qx, tensor sink, tensor core, int T, int nch, int GQ, int goff)
#endif
{
#ifndef HEADS
    const int soff = 0;
#endif
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int G = get_dim_size(stats, 3) / nch;
    PART_FORM(ao_part)
#ifdef KV8
    const float64 spv = *(float*)&spv_bits;
#endif
    IK_RUNS(h, t0, left, T)
    for (; left > 0; ++h, t0 = 0) {
        const int t1 = s_i32_min(T, t0 + left), g = h / GQ, row0 = (h - g * GQ) * T;
        left -= t1 - t0;
        int t = t0;
        if (nch == 1 && get_dim_size(core, 0) <= 32 * 128) {
            const uchar256 hpat = LANE_PAT(h >> 1);
            for (; t + 6 <= t1; t += 6) {
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    const float64 sk = SINKV(t + k);
                    const float128 st = LDSTATS(row0 + t + k, g);
                    const float64 m = v_f32_max_b(sk, st.v1);
                    MERGE(st, m)
                    OUT(MUL2(LDPART(ao_part, row0 + t + k, g), e.v2, e.v2), MAC1(e.v2, st.v2, e.v1), t + k)
                }
            }
        }
#pragma nounroll
        for (; t < t1; ++t) {
            SINK(t)
            float64 m = sk;
            for (int ch = 0; ch < nch; ++ch) { const int5 c = {0, 0, row0 + t, ch * G + g, 0}; m = v_f32_max_b(m, v_f32_ld_tnsr_b(c, stats)); }
            float64 S = 0.f;
            float128 o; o.v1 = 0.f; o.v2 = 0.f;
#pragma nounroll
            for (int ch = 0; ch < nch; ++ch) {
                const float128 st = LDSTATS(row0 + t, ch * G + g);
                MERGE(st, m)
                S = MAC1(e.v2, st.v2, ch ? S : e.v1);
                const float128 part = LDPART(ao_part, row0 + t, ch * G + g);
                if (ch) o = MAC2(part, e.v2, e.v2, o); else o = MUL2(part, e.v2, e.v2);
            }
            OUT(o, S, t)
        }
    }
}
