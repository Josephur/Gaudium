// gaudium_ik_mgate: an Inkling 2 message gate. With the two gate rows f (forget) and g (gain) of the low-rank projection,
//   out = (1 - tanh(f)) h + tanh(g) m
//  in0 h f32 {H, T, NQH} split layout (slice jh)   in1 m f32 {H, T, NQM} split layout (slice jm)
//  in2 fg {2 H, T}: channels [0, H) = f, [H, 2 H) = g.
//      default build: bf16, the checkpoint's channel order.   -DFG_F32: f32, split layout (the loader stores the projection's
//      rows in that order)
//  out0 out f32 {H, T} split layout.   index space {H / 128, T}.   scalars: jh, jm
//  -DNORM build (Direct only): also the norm that follows (ik_norm_gaudi2.c), with the same arithmetic:
//      in3 w bf16 {H};  out0 y bf16 {H, T}.   index space {T}.   one more scalar, the norm's eps (f32 bits)
//      The gated row stays in local memory between its sum of squares and the result; one too wide for that is computed twice.
#include "ik_common.h"
#define LD2(x_, c0_, t_, j_) ({ float128 _x; int5 _c = {(c0_), (t_), (j_), 0, 0}; _x.v1 = v_f32_ld_tnsr_b(_c, x_); _c[0] += 64; _x.v2 = v_f32_ld_tnsr_b(_c, x_); _x; })
#ifdef FG_F32
#define LDFG(c0_, t_) LD2(fg, c0_, t_, 0)
#else
#define LDFG(c0_, t_) ({ int5 _c = {(c0_), (t_), 0, 0, 0}; v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_c, fg)); })
#endif

// the gated block at channel c0 of row t
#define GATED(c0_, t_) ({ const float128 _h = LD2(h, c0_, t_, jh), _m = LD2(m, c0_, t_, jm), _f = LDFG(c0_, t_), _g = LDFG(H + (c0_), t_); \
    const float64 _f1 = TANH(_f.v1), _f2 = TANH(_f.v2), _g1 = TANH(_g.v1), _g2 = TANH(_g.v2); \
    float128 _o; _o.v1 = (1.0f - _f1) * _h.v1 + _g1 * _m.v1; _o.v2 = (1.0f - _f2) * _h.v2 + _g2 * _m.v2; _o; })

#ifdef NORM
#define KEEP 56   // vectors of local memory for the gated row (the unit has 64)
void main(tensor h, tensor m, tensor fg, tensor w, tensor out, int jh, int jm, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(out, 0), NB = H / 128;
    const float eps = *(float*)&eps_bits, invh = 1.0f / (float)H;
    const int keep = 2 * NB <= KEEP;
    float64 V[KEEP];
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        float64 a = 0.f;
        for (int b = 0; b < NB; ++b) {
            const float128 v = GATED(128 * b, t);
            if (keep) { V[2 * b] = v.v1; V[2 * b + 1] = v.v2; }
            a = a + v.v1 * v.v1 + v.v2 * v.v2;
        }
        const float64 r = v_rsqrt_f32(REDUCE64(a, P8, P4, P2, P1) * invh + eps);
        for (int b = 0; b < NB; ++b) {
            float128 v;
            if (keep) { v.v1 = V[2 * b]; v.v2 = V[2 * b + 1]; } else v = GATED(128 * b, t);
            int5 wc = {128 * b, 0, 0, 0, 0};
            const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            float128 o; o.v1 = v.v1 * r * g.v1; o.v2 = v.v2 * r * g.v2;
            int5 oc = {128 * b, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
#else
void main(tensor h, tensor m, tensor fg, tensor out, int jh, int jm)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H = get_dim_size(out, 0);
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        const float128 o = GATED(128 * b, t);
        int5 oc = {128 * b, t, 0, 0, 0};
        v_f32_st_tnsr(oc, out, o.v1); oc[0] += 64;
        v_f32_st_tnsr(oc, out, o.v2);
    }
}
#endif
