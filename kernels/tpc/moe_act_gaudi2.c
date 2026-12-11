// gaudium_moe_act: the routed SwiGLU activation of a MoE layer in its DENSE-MASKED form (issue #8).
//
// The layer's routed experts and its shared expert are stored as one wide MLP: NB = NE + 1 blocks of F channels (block e < NE = routed
// expert e, block NE = the shared expert). The gate and up GEMMs compute every block for every row; this kernel applies the routing:
//
//  in0 g   bf16 {NB * F, T}     W_gate h        in1 u  bf16 {NB * F, T}   W_up h
//  in2 wd2 f32  {NE/2 + 64, 2, T}   the block weights from gaudium_moe_route: w(e, t) = wd2[e >> 1, e & 1, t] (the shared block NE reads
//                                    slot [NE/2, 0]: sigmoid of the shared-expert gate)
//  out0 a  bf16 {NB * F, T}     a[e F + i, t] = bf16(silu(g) * u * w(e, t)); exactly zero for an expert the row did not select
//  index space {NB, T}: one point = one block of one row.   scalars: F (a multiple of 128), first
//  first: the block weight of block b is w(first + b, t). 0 when the wide MLP holds every routed expert and the shared one (NB = NE + 1);
//  NE when the layer's routed experts live on the host and the device holds the shared expert only (NB = 1): hybrid placement.
//
// The down GEMM then gives  sum_e w_e W_down_e (silu(W_gate_e h) * (W_up_e h)) + sg * W_down_s (...)  in one pass: the weighted
// combine of the reference is the GEMM's own accumulation. Rows cost the same as in a dense MLP (the MME reads each weight once
// whatever the row count), so this form is the right one for many rows (verify rows x batch) and needs no host in the loop.
//
// -DFP8_FUSED build (gaudium_moe_act_fp8): fuses pre-folded power-of-two per-channel W_gate / W_up dequantization scales
// (sg, su f32 {NB * F} in 128-lane deinterleaved lane256 order) and the static FP8 activation cast (cs f32 {1}) for W_down,
// emitting a fp8_143 {NB * F, T} directly (F must be a multiple of 256). Bit-identical to fp8_gemm_bf16 -> moe_act -> convert_to_fp8_bf16.
#ifdef FP8_FUSED
void main(tensor g, tensor u, tensor wd2, tensor sg, tensor su, tensor cs, tensor a, int F, int first)
#else
void main(tensor g, tensor u, tensor wd2, tensor a, int F, int first)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef FP8_FUSED
    // Load scalar cast multiplier through the L2-cached tensor load path (avoids multi-TPC scalar ld_g contention).
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = v_f32_mov_dual_group_all_b(cs0, 0xFFFFFFFF, 0, 0, 0, 0, MkWrA(0b11, 0b11, 0b11, 0b11), cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
#endif
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        for (int e = idx[0]; e < idx[0] + isz[0]; ++e) {
            const int eid = first + e; int5 wc = {eid >> 1, eid & 1, t, 0, 0};
            const float w = s_f32_ld_g(gen_addr(wc, wd2));
            if (w == 0.f) {
#ifdef FP8_FUSED
                const minifloat256 z8 = 0;
                for (int i = 0; i < F; i += 256) { int5 c = {e * F + i, t, 0, 0, 0}; v_f8_st_tnsr(c, a, z8); }
#else
                float128 z; z.v1 = 0.f; z.v2 = 0.f; const bfloat128 zb = v_convert_f32_to_bf16_all_b(z);
                for (int i = 0; i < F; i += 128) { int5 c = {e * F + i, t, 0, 0, 0}; v_bf16_st_tnsr(c, a, zb); }
#endif
            } else {
                const float64 wv = w;
#ifdef FP8_FUSED
                for (int i = 0; i < F; i += 256) {
                    int5 c0 = {e * F + i, t, 0, 0, 0};
                    int5 c1 = {e * F + i + 128, t, 0, 0, 0};
                    int5 sc0a = {e * F + i, 0, 0, 0, 0};
                    int5 sc0b = {e * F + i + 64, 0, 0, 0, 0};
                    int5 sc1a = {e * F + i + 128, 0, 0, 0, 0};
                    int5 sc1b = {e * F + i + 192, 0, 0, 0, 0};
                    float128 gg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, g));
                    float128 uu0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, u));
                    gg0.v1 = gg0.v1 * v_f32_ld_tnsr_b(sc0a, sg);
                    gg0.v2 = gg0.v2 * v_f32_ld_tnsr_b(sc0b, sg);
                    uu0.v1 = uu0.v1 * v_f32_ld_tnsr_b(sc0a, su);
                    uu0.v2 = uu0.v2 * v_f32_ld_tnsr_b(sc0b, su);
                    float128 r0;
                    r0.v1 = (gg0.v1 * v_sigmoid_f32(gg0.v1)) * uu0.v1 * wv;
                    r0.v2 = (gg0.v2 * v_sigmoid_f32(gg0.v2)) * uu0.v2 * wv;

                    float128 gg1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, g));
                    float128 uu1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, u));
                    gg1.v1 = gg1.v1 * v_f32_ld_tnsr_b(sc1a, sg);
                    gg1.v2 = gg1.v2 * v_f32_ld_tnsr_b(sc1b, sg);
                    uu1.v1 = uu1.v1 * v_f32_ld_tnsr_b(sc1a, su);
                    uu1.v2 = uu1.v2 * v_f32_ld_tnsr_b(sc1b, su);
                    float128 r1;
                    r1.v1 = (gg1.v1 * v_sigmoid_f32(gg1.v1)) * uu1.v1 * wv;
                    r1.v2 = (gg1.v2 * v_sigmoid_f32(gg1.v2)) * uu1.v2 * wv;

                    bfloat256 qp;
                    qp.v1 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r0), cs_v);
                    qp.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(r1), cs_v);
                    v_f8_st_tnsr(c0, a, convert_bfloat256_to_minifloat256(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                }
#else
                for (int i = 0; i < F; i += 128) {
                    int5 c = {e * F + i, t, 0, 0, 0};
                    float128 gg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, g));
                    float128 uu = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, u));
                    float128 r;
                    r.v1 = (gg.v1 * v_sigmoid_f32(gg.v1)) * uu.v1 * wv;
                    r.v2 = (gg.v2 * v_sigmoid_f32(gg.v2)) * uu.v2 * wv;
                    v_bf16_st_tnsr(c, a, v_convert_f32_to_bf16_all_b(r));
                }
#endif
            }
        }
    }
}
