// gaudium_ik_softcap: logit soft cap + padding-tail masking (-MAX bf16 = 0xFF7F for v >= NV) on a 128-lane grid.
//   y = bf16( bf16(tanh( bf16(x / cap) )) * cap ) when cap > 0, else x; non-finite valid inputs -> quiet NaN (0x7FC0);
//   if NV > 0 and v >= NV: 0xFF7F (finite, never a false positive from padded tail)
//   in0 x bf16 {V, T}   out0 y bf16 {V, T}.   V divisible by 128.   index space {V / 128, T}.   scalars: cap_bits (f32), NV (i32)
#include "ik_common.h"
#define QUOT(x_) ({ float64 _x = (x_); float64 _q = _x * rc; float64 _e = v_f32_mac_b(_q, ncap, _x, 0, 1, 0); v_f32_mac_b(_e, rc, _q, 0, 1, 0); })

void main(tensor x, tensor y, int cap_bits, int NV)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const float cap = *(float*)&cap_bits;
    const ushort128 lane16 = read_lane_id_2b_b();
    const short128 pad_b = (short)0xFF7F;
    const bfloat128 pad = *(const bfloat128*)&pad_b;
    if (cap > 0.0f) {
        const float64 rc = 1.0f / cap, ncap = -cap;
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
        for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
            int5 c = {b * 128, t, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(c, x);
            const bool128 nf = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&xb, (short)0x7F80), (short)0x7F80);
            const float128 xf = v_convert_bf16_to_f32_all_b(xb);
            const float128 d = RBF(QUOT(xf.v1), QUOT(xf.v2));
            const float128 h = RBF(TANH(d.v1), TANH(d.v2));
            float128 o; o.v1 = h.v1 * cap; o.v2 = h.v2 * cap;
            const bfloat128 raw = v_convert_f32_to_bf16_all_b(o);
            short128 r = v_i16_mov_vb((short)0x7FC0, 0, *(const short128*)&raw, nf);
            bfloat128 out = *(const bfloat128*)&r;
            if (NV > 0) {
                const int rem = NV - b * 128;
                const int n = rem < 0 ? 0 : (rem > 128 ? 128 : rem);
                out = v_bf16_sel_less_u16_b(lane16, (unsigned short)n, out, pad);
            }
            v_bf16_st_tnsr(c, y, out);
        }
    } else {
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
        for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
            int5 c = {b * 128, t, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(c, x);
            const bool128 nf = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&xb, (short)0x7F80), (short)0x7F80);
            short128 r = v_i16_mov_vb((short)0x7FC0, 0, *(const short128*)&xb, nf);
            bfloat128 out = *(const bfloat128*)&r;
            if (NV > 0) {
                const int rem = NV - b * 128;
                const int n = rem < 0 ? 0 : (rem > 128 ? 128 : rem);
                out = v_bf16_sel_less_u16_b(lane16, (unsigned short)n, out, pad);
            }
            v_bf16_st_tnsr(c, y, out);
        }
    }
}
