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
//  -DPAGES: with the loop that takes four rows of several pages together, for prompt tiles. The bytes are the same. A decode step has
//  too few rows for it and is quicker with the shorter program.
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

#ifdef PAGES
// Row t + k of four, its coordinates from those of row t and page ch (`at`).
#define FOUR(F_) F_(0) F_(1) F_(2) F_(3)
#define M_AT(k_, dch_, c0_, c1_) ({ int5 _c = at; _c[0] = (c0_); _c[1] = (c1_); _c[2] += (k_); if (dch_) _c[3] += G; _c; })
#define M_PAIR(k_, dch_, x_) ({ float128 _v; int5 _c = M_AT(k_, dch_, 0, 0); _v.v1 = v_f32_ld_tnsr_b(_c, x_); _c[1] = 1; _v.v2 = v_f32_ld_tnsr_b(_c, x_); _v; })
#define M_PART(k_, dch_) ({ float128 _v; int5 _c = {0, at[2] + (k_), at[3], 0, 0}; if (dch_) _c[2] += G; \
    _v.v1 = v_f32_ld_tnsr_b(_c, ao_part); _c[0] = 64; _v.v2 = v_f32_ld_tnsr_b(_c, ao_part); _v; })
#define M_OPEN(k_) float64 sk##k_, m##k_, S##k_; float128 o##k_, a##k_, b##k_, e##k_; { SINK(t + k_) sk##k_ = sk; } m##k_ = sk##k_;
#define M_TOP(k_) m##k_ = v_f32_max_b(m##k_, v_f32_ld_tnsr_b(M_AT(k_, 0, 0, 0), stats));
#define M_DROP(x_, k_) v_f32_max_b((x_) - m##k_, -87.0f)
#define M_FIRST(k_) { const float128 st = M_PAIR(k_, 0, stats); float128 d; d.v1 = M_DROP(sk##k_, k_); d.v2 = M_DROP(st.v1, k_); \
    const float128 e = mg_exp(d); S##k_ = MAC1(e.v2, st.v2, e.v1); o##k_ = MUL2(M_PART(k_, 0), e.v2, e.v2); }
#define M_LOAD(k_) a##k_.v1 = v_f32_ld_tnsr_b(M_AT(k_, 0, 0, 0), stats); b##k_.v1 = v_f32_ld_tnsr_b(M_AT(k_, 1, 0, 0), stats);
#define M_EXP(k_) { float128 d; d.v1 = M_DROP(a##k_.v1, k_); d.v2 = M_DROP(b##k_.v1, k_); e##k_ = mg_exp(d); }
#define M_SUM(k_, dch_) v_f32_ld_tnsr_b(M_AT(k_, dch_, 0, 1), stats)
#define M_ADD(k_) S##k_ = MAC1(e##k_.v1, M_SUM(k_, 0), S##k_); o##k_ = MAC2(M_PART(k_, 0), e##k_.v1, e##k_.v1, o##k_); \
    S##k_ = MAC1(e##k_.v2, M_SUM(k_, 1), S##k_); o##k_ = MAC2(M_PART(k_, 1), e##k_.v2, e##k_.v2, o##k_);
#define M_LAST(k_) { const float128 st = M_PAIR(k_, 0, stats); float128 d; d.v1 = M_DROP(st.v1, k_); d.v2 = d.v1; \
    const float128 e = mg_exp(d); S##k_ = MAC1(e.v1, st.v2, S##k_); o##k_ = MAC2(M_PART(k_, 0), e.v1, e.v1, o##k_); }
#define M_OUT(k_) OUT(o##k_, S##k_, t + k_)
#endif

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
#ifdef PAGES
        // Several pages, a product a head: four rows together and two pages an exponential, so that no load and no sum waits for the
        // page before it. A row's own operations and their order are those of the rows below, and so are its bits.
        if (nch > 1 && !_halved) {
            for (; t + 4 <= t1; t += 4) {
                FOUR(M_OPEN)
                int5 at = {0, 0, row0 + t, g, 0};
#pragma nounroll
                for (int ch = 0; ch < nch; ++ch) {
                    FOUR(M_TOP)
                    at[3] += G;
                }
                at[3] = g;
                FOUR(M_FIRST)
                int ch = 1;
#pragma nounroll
                for (; ch + 2 <= nch; ch += 2) {
                    at[3] += G;
                    FOUR(M_LOAD)
                    FOUR(M_EXP)
                    FOUR(M_ADD)
                    at[3] += G;
                }
                if (ch < nch) {
                    at[3] += G;
                    FOUR(M_LAST)
                }
                FOUR(M_OUT)
            }
        }
#endif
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
