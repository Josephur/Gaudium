// gaudium_hc_mix: the hyper-connection read-out (qwen4_exp; HF Qwen4ExpTextGatedResidual.forward, mixed_input).
//   in0 xn bf16 {S*HID, T}  the per-stream normed residual (gaudium_hc_norm)
//   in1 g  bf16 {S*HID, T}  input_mix_weight_up(silu(input_mix_weight_down(xn) / S)), the up GEMM's output (before the sigmoid)
//   out0 x bf16 {HID, T}    the block input
//   scalar: HID (multiple of 256), S
//   x[c, t] = bf16( (sum over s of p_s) * (1 / S) ),  p_s = bf16( bf16(sigmoid(g[s*HID + c])) * xn[s*HID + c] )
//   (HF: input_mix_weight = sigmoid(...) in bf16; (input_mix_weight * hyper_input_normed) in bf16; .mean(dim=-2): f32 sum, one rounding)
//   index space {HID / 256, T}
// -DREFERENCE is that formula step by step in FP32 with the library's sigmoid. The other build gives the same bits: a BF16 product rounds
// once, as the FP32 product (exact) and its conversion do, and GATE was compared for all 65,536 inputs (sim case hc_mix).
#ifdef REFERENCE
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_f32_to_bf16_all_b(_p); })
#define GATE(g) ({ const float128 _g = v_convert_bf16_to_f32_all_b(g); RBF(v_sigmoid_f32(_g.v1), v_sigmoid_f32(_g.v2)); })
#define TIMES(a, b) ({ const float128 _x = v_convert_bf16_to_f32_all_b(a), _y = v_convert_bf16_to_f32_all_b(b); RBF(_x.v1 * _y.v1, _x.v2 * _y.v2); })
#else
// The library's sigmoid is 0.5 + 0.5 * tanh(g / 2), with tanh(h) = h * P(|h|) below 1 and P(|h|) above, P a table of parabolas. So it is
// 0.5 + m * P(|h|) with m = g / 4 held between -0.5 and 0.5. From |g| = 16 on the library uses constants.
#define HALF_TANH(h, m) ({ \
    const uint64_float64_pair_t _t = v_f32_get_lut_entry_and_interval_start_b((h), 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0); \
    const float64 _d = (h) - _t.v2; \
    const float64_pair_t _c = v_f32_lookup_2c(_t.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0); \
    const float64 _c0 = v_f32_lookup_1c(_t.v1, e_fp32_tanh, SW_BV32, 0, 1, 0); \
    v_f32_mac_b(v_f32_mac_b(v_f32_mac_b(_c.v2, _d, _c.v1), _d, _c0), (m), 0.5f); })
#define GATE(g) ({ const bfloat128 _g = (g); \
    const float128 _h = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(v_bf16_mul_b(_g, 0.5f))); \
    const float128 _m = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_min_b(v_bf16_mul_b(_g, 0.25f), 0.5f), -0.5f)); \
    float128 _s; _s.v1 = HALF_TANH(_h.v1, _m.v1); _s.v2 = HALF_TANH(_h.v2, _m.v2); \
    bfloat128 _b = v_convert_f32_to_bf16_all_b(_s); \
    _b = v_bf16_sel_geq_bf16_b(_g, 16.0f, 1.0f, _b); \
    _b = v_bf16_sel_leq_bf16_b(_g, -16.0f, 0x1p-24f, _b); \
    v_bf16_sel_leq_bf16_b(_g, -18.0f, 0.0f, _b); })
#define TIMES(a, b) v_bf16_mul_b((a), (b))
#endif

void main(tensor xn, tensor g, tensor x, int HID, int S)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const float invS = 1.f / (float)S;
    const bfloat128 one = 1.0f;
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        float128 a0 = {0}, a1 = {0};
        #pragma unroll 2
        for (int s = 0; s < S; ++s) {
            int5 c = {s * HID + b * 256, t, 0, 0, 0};
            const bfloat128 x0 = v_bf16_ld_tnsr_b(c, xn), g0 = v_bf16_ld_tnsr_b(c, g); c[0] += 128;
            const bfloat128 x1 = v_bf16_ld_tnsr_b(c, xn), g1 = v_bf16_ld_tnsr_b(c, g);
            a0 = v_bf16_mac_acc32_b(TIMES(GATE(g0), x0), one, a0);
            a1 = v_bf16_mac_acc32_b(TIMES(GATE(g1), x1), one, a1);
        }
        a0.v1 *= invS; a0.v2 *= invS; a1.v1 *= invS; a1.v2 *= invS;
        int5 oc = {b * 256, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, x, v_convert_f32_to_bf16_all_b(a0)); oc[0] += 128;
        v_bf16_st_tnsr(oc, x, v_convert_f32_to_bf16_all_b(a1));
    }
}
