// gaudium_ik_mcap: MTP block drafter logits (base[:, col] + bias + bf) -> bf16 + softcap + padding mask {V, 1}.
//   Non-finite valid sums (NaN, +/-Inf, or BF16 overflow) in 0..NV -> quiet NaN (0x7FC0); v >= NV -> finite 0xFF7F.
//   in0 base bf16 {V, TR}   in1 bias bf16 {V, 1}   in2 bf bf16 {V}   out0 y bf16 {V, 1}
//   V divisible by 128.   index space {V / 128}.   scalars: col, NV, cap_bits (f32 bits)
#include "ik_common.h"
#define QUOT(x_) ({ float64 _x = (x_); float64 _q = _x * rc; float64 _e = v_f32_mac_b(_q, ncap, _x, 0, 1, 0); v_f32_mac_b(_e, rc, _q, 0, 1, 0); })

void main(tensor base, tensor bias, tensor bf, tensor y, int col, int NV, int cap_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const float cap = *(float*)&cap_bits;
    const ushort128 lane16 = read_lane_id_2b_b();
    const short128 pad_b = (short)0xFF7F;
    const bfloat128 pad = *(const bfloat128*)&pad_b;
    if (cap > 0.0f) {
        const float64 rc = 1.0f / cap, ncap = -cap;
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int5 c = {b * 128, col, 0, 0, 0}, c0 = {b * 128, 0, 0, 0, 0};
            const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, base));
            const float128 bi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bias));
            const float128 bv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bf));
            float128 sum; sum.v1 = x.v1 + bi.v1 + bv.v1; sum.v2 = x.v2 + bi.v2 + bv.v2;
            const bfloat128 xfb = v_convert_f32_to_bf16_all_b(sum);
            const bool128 nf = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&xfb, (short)0x7F80), (short)0x7F80);
            const float128 xf = v_convert_bf16_to_f32_all_b(xfb);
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
            v_bf16_st_tnsr(c0, y, out);
        }
    } else {
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int5 c = {b * 128, col, 0, 0, 0}, c0 = {b * 128, 0, 0, 0, 0};
            const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, base));
            const float128 bi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bias));
            const float128 bv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bf));
            float128 sum; sum.v1 = x.v1 + bi.v1 + bv.v1; sum.v2 = x.v2 + bi.v2 + bv.v2;
            const bfloat128 xfb = v_convert_f32_to_bf16_all_b(sum);
            const bool128 nf = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&xfb, (short)0x7F80), (short)0x7F80);
            short128 r = v_i16_mov_vb((short)0x7FC0, 0, *(const short128*)&xfb, nf);
            bfloat128 out = *(const bfloat128*)&r;
            if (NV > 0) {
                const int rem = NV - b * 128;
                const int n = rem < 0 ? 0 : (rem > 128 ? 128 : rem);
                out = v_bf16_sel_less_u16_b(lane16, (unsigned short)n, out, pad);
            }
            v_bf16_st_tnsr(c0, y, out);
        }
    }
}
