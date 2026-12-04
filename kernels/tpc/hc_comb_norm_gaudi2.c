// gaudium_hc_comb_norm: fused hyper-connection write-back + next hyper-connection per-stream RMSNorm in ONE TPC node.
//   in0 R   bf16 {S*HID, T}  residual before the block
//   in1 blk bf16 {HID, T}    block output (token mixer or MoE)
//   in2 inj bf16 {S, T}      block_inject_weight(xn) / S
//   in3 w   bf16 {HID, S}    next HC norm weight (zero-centred: gamma = 1 + w)
//   out0 Ro bf16 {S*HID, T}  updated residual: bit-identical to gaudium_hc_combine(R, blk, inj)
//   out1 y  bf16 {S*HID, T}  normalised residual: bit-identical to gaudium_hc_norm(Ro, w)
//   scalars: HID (multiple of 256, <= 6144), S (1..4).   index space {S, T}.
//   Stages Ro in static VLM (12 KB <= 16 KB SF-limited VLM on Gaudi 2; add_norm_gaudi2.c lesson) so pass 2 never
//   re-reads the just-stored Ro from HBM.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define BCAST(v, L) ({ float64 _t = MOVDG_ALL((v), 0, 0, 0, 0, (v)); const uchar256 _p = (unsigned char)(((L) & 7) | (((L) >> 3) << 5) | 0x80); \
    v_f32_shuffle_b(_t, _p, 0, _t); })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

// Rounded Ro vectors for one stream, VLM-resident (12 KB static, NB <= 24 => HID <= 6144).
__local__ bfloat128 sv0[24], sv1[24];

void main(tensor R, tensor blk, tensor inj, tensor w, tensor Ro, tensor y, int HID, int S)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int NB = HID / 256;
    const float eps = 1e-6f, inv_n = 1.f / (float)HID;
    const float64 one = 1.f, two = 2.f;

    for (int s = idx[0]; s < idx[0] + isz[0]; ++s)
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        int5 ic = {0, t, 0, 0, 0};
        float128 iv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, inj));
        float128 sg = RBF(v_sigmoid_f32(iv.v1), v_sigmoid_f32(iv.v2));
        const float64 we = sg.v1 * two, wo = sg.v2 * two;
        float64 ws;
        if (s == 0) ws = BCAST(we, 0);
        else if (s == 1) ws = BCAST(wo, 0);
        else if (s == 2) ws = BCAST(we, 1);
        else ws = BCAST(wo, 1);

        const int base = s * HID;
        float64 sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
        for (int b = 0; b < NB; ++b) {
            int5 bc = {b * 256, t, 0, 0, 0};
            bfloat128 bb0 = v_bf16_ld_tnsr_b(bc, blk); bc[0] += 128; bfloat128 bb1 = v_bf16_ld_tnsr_b(bc, blk);
            int5 rc = {base + b * 256, t, 0, 0, 0};
            bfloat128 rb0 = v_bf16_ld_tnsr_b(rc, R); rc[0] += 128; bfloat128 rb1 = v_bf16_ld_tnsr_b(rc, R);
            float128 k0 = v_convert_bf16_to_f32_all_b(bb0), k1 = v_convert_bf16_to_f32_all_b(bb1);
            float128 r0 = v_convert_bf16_to_f32_all_b(rb0), r1 = v_convert_bf16_to_f32_all_b(rb1);
            float128 j0 = RBF(k0.v1 * ws, k0.v2 * ws), j1 = RBF(k1.v1 * ws, k1.v2 * ws);
            float128 o0; o0.v1 = r0.v1 + j0.v1; o0.v2 = r0.v2 + j0.v2;
            float128 o1; o1.v1 = r1.v1 + j1.v1; o1.v2 = r1.v2 + j1.v2;
            bfloat128 ob0 = v_convert_f32_to_bf16_all_b(o0), ob1 = v_convert_f32_to_bf16_all_b(o1);
            int5 oc = {base + b * 256, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, Ro, ob0); oc[0] += 128; v_bf16_st_tnsr(oc, Ro, ob1);
            sv0[b] = ob0; sv1[b] = ob1;
            float128 f0 = v_convert_bf16_to_f32_all_b(ob0), f1 = v_convert_bf16_to_f32_all_b(ob1);
            sq0 = sq0 + f0.v1 * f0.v1; sq1 = sq1 + f0.v2 * f0.v2;
            sq2 = sq2 + f1.v1 * f1.v1; sq3 = sq3 + f1.v2 * f1.v2;
        }
        const float64 ss = REDUCE64((sq0 + sq1) + (sq2 + sq3), P8, P4, P2, P1);
        const float64 inv = v_rsqrt_f32(ss * inv_n + eps);
        for (int b = 0; b < NB; ++b) {
            float128 f0 = v_convert_bf16_to_f32_all_b(sv0[b]), f1 = v_convert_bf16_to_f32_all_b(sv1[b]);
            int5 wc = {b * 256, s, 0, 0, 0};
            bfloat128 wb0 = v_bf16_ld_tnsr_b(wc, w); wc[0] += 128; bfloat128 wb1 = v_bf16_ld_tnsr_b(wc, w);
            float128 g0 = v_convert_bf16_to_f32_all_b(wb0), g1 = v_convert_bf16_to_f32_all_b(wb1);
            float128 n0; n0.v1 = (f0.v1 * inv) * (g0.v1 + one); n0.v2 = (f0.v2 * inv) * (g0.v2 + one);
            float128 n1; n1.v1 = (f1.v1 * inv) * (g1.v1 + one); n1.v2 = (f1.v2 * inv) * (g1.v2 + one);
            int5 oc = {base + b * 256, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(n0)); oc[0] += 128;
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(n1));
        }
    }
}
