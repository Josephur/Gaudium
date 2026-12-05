// Direct 24-TPC indexed routed-MoE matvec kernels for low-batch decode and speculative verify
// (T = 1..32). Reads only the K selected experts directly from the stacked EW12 / EW3 weight
// tensors in place (no gather copy, no 256-expert dynamic dispatch overhead). Every token t
// executes the exact same per-(t, k) dot-product and reduction order independently, so T = 1
// decode and T > 1 speculative verify are bit-identical.
//
// Builds (5 ELFs from one source):
//   -DGU            gaudium_moe_idx_gu      BF16 EW12 {H, 2*EF, NE} -> act f32 {EF, K, T}
//   -DGU -DFP8      gaudium_moe_idx_gu_fp8  FP8_143 EW12 + s12 f32 {2*EF, NE} -> act f32 {EF, K, T}
//   -DDN            gaudium_moe_idx_dn      BF16 EW3 {EF, H, NE} -> yp f32 {H, K, T}
//   -DDN -DFP8      gaudium_moe_idx_dn_fp8  FP8_143 EW3 + s3 f32 {H, NE} -> yp f32 {H, K, T}
//   -DSUM           gaudium_moe_idx_sum     yp f32 {H, K, T}, rw f32 {K, T}, mo bf16 {H, T} -> sr bf16 {H, T}

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) \
    v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; \
    _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s)
{
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

#if defined(GU)

// VLM staging for one input hidden row x[:, t] (H <= 4096 => <= 32 bfloat128 vectors = 8 KiB).
__local__ bfloat128 XV[32];

#ifdef FP8
void main(tensor x, tensor rid, tensor ew12, tensor s12, tensor act)
#else
void main(tensor x, tensor rid, tensor ew12, tensor act)
#endif
{
    const int5 off = get_index_space_offset();
    const int5 sz  = get_index_space_size();
    const int H  = get_dim_size(x, 0);
    const int EF = get_dim_size(act, 0);
    const int NE = get_dim_size(ew12, 2);
    const int NB = H >> 7;   // number of 128-element BF16 vectors along H

    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16  = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();

    int loaded_t = -1;
    for (int t = off[2]; t < off[2] + sz[2]; ++t) {
        if (t != loaded_t) {
            for (int j = 0; j < NB; ++j) {
                XV[j] = v_bf16_ld_tnsr_b(((int5){128 * j, t, 0, 0, 0}), x);
            }
            loaded_t = t;
        }
        for (int k = off[1]; k < off[1] + sz[1]; ++k) {
            const int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            for (int b = off[0]; b < off[0] + sz[0]; ++b) {
                const int rbase = 64 * b;
                if (e < 0 || e >= NE) {
                    const float64 z = 0.f;
                    v_f32_st_tnsr(((int5){rbase, k, t, 0, 0}), act, z);
                    continue;
                }
                float64 gv = 0.f;
                float64 uv = 0.f;
                for (int r = 0; r < 64; r += 4) {
                    const int rg0 = rbase + r;
                    const int ru0 = EF + rg0;
                    float128 ag0 = {0}, ag1 = {0}, ag2 = {0}, ag3 = {0};
                    float128 au0 = {0}, au1 = {0}, au2 = {0}, au3 = {0};
#ifdef FP8
                    for (int j = 0; j < NB; j += 2) {
                        const bfloat128 x0 = XV[j];
                        const bfloat128 x1 = XV[j + 1];
                        const minifloat256 wg0 = v_f8_ld_tnsr_b(((int5){128 * j, rg0,     e, 0, 0}), ew12);
                        const minifloat256 wg1 = v_f8_ld_tnsr_b(((int5){128 * j, rg0 + 1, e, 0, 0}), ew12);
                        const minifloat256 wg2 = v_f8_ld_tnsr_b(((int5){128 * j, rg0 + 2, e, 0, 0}), ew12);
                        const minifloat256 wg3 = v_f8_ld_tnsr_b(((int5){128 * j, rg0 + 3, e, 0, 0}), ew12);
                        const bfloat256 bg0 = v_convert_f8_to_bf16_all_b(wg0, SW_LINEAR);
                        const bfloat256 bg1 = v_convert_f8_to_bf16_all_b(wg1, SW_LINEAR);
                        const bfloat256 bg2 = v_convert_f8_to_bf16_all_b(wg2, SW_LINEAR);
                        const bfloat256 bg3 = v_convert_f8_to_bf16_all_b(wg3, SW_LINEAR);
                        ag0 = v_bf16_mac_acc32_b(bg0.v1, x0, ag0); ag0 = v_bf16_mac_acc32_b(bg0.v2, x1, ag0);
                        ag1 = v_bf16_mac_acc32_b(bg1.v1, x0, ag1); ag1 = v_bf16_mac_acc32_b(bg1.v2, x1, ag1);
                        ag2 = v_bf16_mac_acc32_b(bg2.v1, x0, ag2); ag2 = v_bf16_mac_acc32_b(bg2.v2, x1, ag2);
                        ag3 = v_bf16_mac_acc32_b(bg3.v1, x0, ag3); ag3 = v_bf16_mac_acc32_b(bg3.v2, x1, ag3);

                        const minifloat256 wu0 = v_f8_ld_tnsr_b(((int5){128 * j, ru0,     e, 0, 0}), ew12);
                        const minifloat256 wu1 = v_f8_ld_tnsr_b(((int5){128 * j, ru0 + 1, e, 0, 0}), ew12);
                        const minifloat256 wu2 = v_f8_ld_tnsr_b(((int5){128 * j, ru0 + 2, e, 0, 0}), ew12);
                        const minifloat256 wu3 = v_f8_ld_tnsr_b(((int5){128 * j, ru0 + 3, e, 0, 0}), ew12);
                        const bfloat256 bu0 = v_convert_f8_to_bf16_all_b(wu0, SW_LINEAR);
                        const bfloat256 bu1 = v_convert_f8_to_bf16_all_b(wu1, SW_LINEAR);
                        const bfloat256 bu2 = v_convert_f8_to_bf16_all_b(wu2, SW_LINEAR);
                        const bfloat256 bu3 = v_convert_f8_to_bf16_all_b(wu3, SW_LINEAR);
                        au0 = v_bf16_mac_acc32_b(bu0.v1, x0, au0); au0 = v_bf16_mac_acc32_b(bu0.v2, x1, au0);
                        au1 = v_bf16_mac_acc32_b(bu1.v1, x0, au1); au1 = v_bf16_mac_acc32_b(bu1.v2, x1, au1);
                        au2 = v_bf16_mac_acc32_b(bu2.v1, x0, au2); au2 = v_bf16_mac_acc32_b(bu2.v2, x1, au2);
                        au3 = v_bf16_mac_acc32_b(bu3.v1, x0, au3); au3 = v_bf16_mac_acc32_b(bu3.v2, x1, au3);
                    }
#else
                    for (int j = 0; j < NB; ++j) {
                        const bfloat128 xv = XV[j];
                        const bfloat128 wg0 = v_bf16_ld_tnsr_b(((int5){128 * j, rg0,     e, 0, 0}), ew12);
                        const bfloat128 wg1 = v_bf16_ld_tnsr_b(((int5){128 * j, rg0 + 1, e, 0, 0}), ew12);
                        const bfloat128 wg2 = v_bf16_ld_tnsr_b(((int5){128 * j, rg0 + 2, e, 0, 0}), ew12);
                        const bfloat128 wg3 = v_bf16_ld_tnsr_b(((int5){128 * j, rg0 + 3, e, 0, 0}), ew12);
                        ag0 = v_bf16_mac_acc32_b(wg0, xv, ag0);
                        ag1 = v_bf16_mac_acc32_b(wg1, xv, ag1);
                        ag2 = v_bf16_mac_acc32_b(wg2, xv, ag2);
                        ag3 = v_bf16_mac_acc32_b(wg3, xv, ag3);

                        const bfloat128 wu0 = v_bf16_ld_tnsr_b(((int5){128 * j, ru0,     e, 0, 0}), ew12);
                        const bfloat128 wu1 = v_bf16_ld_tnsr_b(((int5){128 * j, ru0 + 1, e, 0, 0}), ew12);
                        const bfloat128 wu2 = v_bf16_ld_tnsr_b(((int5){128 * j, ru0 + 2, e, 0, 0}), ew12);
                        const bfloat128 wu3 = v_bf16_ld_tnsr_b(((int5){128 * j, ru0 + 3, e, 0, 0}), ew12);
                        au0 = v_bf16_mac_acc32_b(wu0, xv, au0);
                        au1 = v_bf16_mac_acc32_b(wu1, xv, au1);
                        au2 = v_bf16_mac_acc32_b(wu2, xv, au2);
                        au3 = v_bf16_mac_acc32_b(wu3, xv, au3);
                    }
#endif
                    const float64 sg0 = REDUCE64(ag0.v1 + ag0.v2, P8, P4, P2, P1);
                    const float64 sg1 = REDUCE64(ag1.v1 + ag1.v2, P8, P4, P2, P1);
                    const float64 sg2 = REDUCE64(ag2.v1 + ag2.v2, P8, P4, P2, P1);
                    const float64 sg3 = REDUCE64(ag3.v1 + ag3.v2, P8, P4, P2, P1);
                    gv = v_f32_sel_eq_i32_b(lane, r,     sg0, gv);
                    gv = v_f32_sel_eq_i32_b(lane, r + 1, sg1, gv);
                    gv = v_f32_sel_eq_i32_b(lane, r + 2, sg2, gv);
                    gv = v_f32_sel_eq_i32_b(lane, r + 3, sg3, gv);

                    const float64 su0 = REDUCE64(au0.v1 + au0.v2, P8, P4, P2, P1);
                    const float64 su1 = REDUCE64(au1.v1 + au1.v2, P8, P4, P2, P1);
                    const float64 su2 = REDUCE64(au2.v1 + au2.v2, P8, P4, P2, P1);
                    const float64 su3 = REDUCE64(au3.v1 + au3.v2, P8, P4, P2, P1);
                    uv = v_f32_sel_eq_i32_b(lane, r,     su0, uv);
                    uv = v_f32_sel_eq_i32_b(lane, r + 1, su1, uv);
                    uv = v_f32_sel_eq_i32_b(lane, r + 2, su2, uv);
                    uv = v_f32_sel_eq_i32_b(lane, r + 3, su3, uv);
                }
#ifdef FP8
                gv = gv * v_f32_ld_tnsr_b(((int5){rbase,      e, 0, 0, 0}), s12);
                uv = uv * v_f32_ld_tnsr_b(((int5){EF + rbase, e, 0, 0, 0}), s12);
#endif
                const float64 av = (gv * v_sigmoid_f32(gv)) * uv;
                v_f32_st_tnsr(((int5){rbase, k, t, 0, 0}), act, av);
            }
        }
    }
}

#elif defined(DN)

// VLM staging for one intermediate activation row act[:, k, t] (EF <= 4096 => <= 32 bfloat128).
__local__ bfloat128 AV[32];

#ifdef FP8
void main(tensor act, tensor rid, tensor ew3, tensor s3, tensor yp)
#else
void main(tensor act, tensor rid, tensor ew3, tensor yp)
#endif
{
    const int5 off = get_index_space_offset();
    const int5 sz  = get_index_space_size();
    const int EF = get_dim_size(act, 0);
    const int NE = get_dim_size(ew3, 2);
    const int NB = EF >> 7;   // number of 128-element BF16 vectors along EF

    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16  = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int t = off[2]; t < off[2] + sz[2]; ++t) {
        for (int k = off[1]; k < off[1] + sz[1]; ++k) {
            const int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            if (e < 0 || e >= NE) {
                const float64 z = 0.f;
                for (int b = off[0]; b < off[0] + sz[0]; ++b) {
                    v_f32_st_tnsr(((int5){64 * b, k, t, 0, 0}), yp, z);
                }
                continue;
            }
            for (int j = 0; j < NB; ++j) {
                float128 p;
                p.v1 = v_f32_ld_tnsr_b(((int5){128 * j,      k, t, 0, 0}), act);
                p.v2 = v_f32_ld_tnsr_b(((int5){128 * j + 64, k, t, 0, 0}), act);
                AV[j] = v_convert_f32_to_bf16_all_b(p, SW_LINEAR | SW_RHNE);
            }
            for (int b = off[0]; b < off[0] + sz[0]; ++b) {
                const int rbase = 64 * b;
                float64 yv = 0.f;
                for (int r = 0; r < 64; r += 4) {
                    const int r0 = rbase + r;
                    float128 ay0 = {0}, ay1 = {0}, ay2 = {0}, ay3 = {0};
#ifdef FP8
                    for (int j = 0; j < NB; j += 2) {
                        const bfloat128 a0 = AV[j];
                        const bfloat128 a1 = AV[j + 1];
                        const minifloat256 w0 = v_f8_ld_tnsr_b(((int5){128 * j, r0,     e, 0, 0}), ew3);
                        const minifloat256 w1 = v_f8_ld_tnsr_b(((int5){128 * j, r0 + 1, e, 0, 0}), ew3);
                        const minifloat256 w2 = v_f8_ld_tnsr_b(((int5){128 * j, r0 + 2, e, 0, 0}), ew3);
                        const minifloat256 w3 = v_f8_ld_tnsr_b(((int5){128 * j, r0 + 3, e, 0, 0}), ew3);
                        const bfloat256 b0 = v_convert_f8_to_bf16_all_b(w0, SW_LINEAR);
                        const bfloat256 b1 = v_convert_f8_to_bf16_all_b(w1, SW_LINEAR);
                        const bfloat256 b2 = v_convert_f8_to_bf16_all_b(w2, SW_LINEAR);
                        const bfloat256 b3 = v_convert_f8_to_bf16_all_b(w3, SW_LINEAR);
                        ay0 = v_bf16_mac_acc32_b(b0.v1, a0, ay0); ay0 = v_bf16_mac_acc32_b(b0.v2, a1, ay0);
                        ay1 = v_bf16_mac_acc32_b(b1.v1, a0, ay1); ay1 = v_bf16_mac_acc32_b(b1.v2, a1, ay1);
                        ay2 = v_bf16_mac_acc32_b(b2.v1, a0, ay2); ay2 = v_bf16_mac_acc32_b(b2.v2, a1, ay2);
                        ay3 = v_bf16_mac_acc32_b(b3.v1, a0, ay3); ay3 = v_bf16_mac_acc32_b(b3.v2, a1, ay3);
                    }
#else
                    for (int j = 0; j < NB; ++j) {
                        const bfloat128 av = AV[j];
                        const bfloat128 w0 = v_bf16_ld_tnsr_b(((int5){128 * j, r0,     e, 0, 0}), ew3);
                        const bfloat128 w1 = v_bf16_ld_tnsr_b(((int5){128 * j, r0 + 1, e, 0, 0}), ew3);
                        const bfloat128 w2 = v_bf16_ld_tnsr_b(((int5){128 * j, r0 + 2, e, 0, 0}), ew3);
                        const bfloat128 w3 = v_bf16_ld_tnsr_b(((int5){128 * j, r0 + 3, e, 0, 0}), ew3);
                        ay0 = v_bf16_mac_acc32_b(w0, av, ay0);
                        ay1 = v_bf16_mac_acc32_b(w1, av, ay1);
                        ay2 = v_bf16_mac_acc32_b(w2, av, ay2);
                        ay3 = v_bf16_mac_acc32_b(w3, av, ay3);
                    }
#endif
                    const float64 s0 = REDUCE64(ay0.v1 + ay0.v2, P8, P4, P2, P1);
                    const float64 s1 = REDUCE64(ay1.v1 + ay1.v2, P8, P4, P2, P1);
                    const float64 s2 = REDUCE64(ay2.v1 + ay2.v2, P8, P4, P2, P1);
                    const float64 s3v = REDUCE64(ay3.v1 + ay3.v2, P8, P4, P2, P1);
                    yv = v_f32_sel_eq_i32_b(lane, r,     s0,  yv);
                    yv = v_f32_sel_eq_i32_b(lane, r + 1, s1,  yv);
                    yv = v_f32_sel_eq_i32_b(lane, r + 2, s2,  yv);
                    yv = v_f32_sel_eq_i32_b(lane, r + 3, s3v, yv);
                }
#ifdef FP8
                yv = yv * v_f32_ld_tnsr_b(((int5){rbase, e, 0, 0, 0}), s3);
#endif
                v_f32_st_tnsr(((int5){rbase, k, t, 0, 0}), yp, yv);
            }
        }
    }
}

#elif defined(SUM)

void main(tensor yp, tensor rw, tensor mo, tensor sr)
{
    const int5 off = get_index_space_offset();
    const int5 sz  = get_index_space_size();
    const int K = get_dim_size(rw, 0);

    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        for (int c = off[0]; c < off[0] + sz[0]; ++c) {
            const int h0 = 128 * c;
            float64 s0 = 0.f, s1 = 0.f;
            for (int k = 0; k < K; ++k) {
                const float wk = s_f32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rw));
                const float64 wv = (float64)wk;
                const float64 y0 = v_f32_ld_tnsr_b(((int5){h0,      k, t, 0, 0}), yp);
                const float64 y1 = v_f32_ld_tnsr_b(((int5){h0 + 64, k, t, 0, 0}), yp);
                s0 = s0 + wv * y0;
                s1 = s1 + wv * y1;
            }
            float128 sp; sp.v1 = s0; sp.v2 = s1;
            const bfloat128 rb = v_convert_f32_to_bf16_all_b(sp, SW_LINEAR | SW_RHNE);
            const float128 rf = v_convert_bf16_to_f32_all_b(rb);
            const float128 mf = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){h0, t, 0, 0, 0}), mo)
            );
            float128 acc; acc.v1 = mf.v1 + rf.v1; acc.v2 = mf.v2 + rf.v2;
            v_bf16_st_tnsr(
                ((int5){h0, t, 0, 0, 0}),
                sr,
                v_convert_f32_to_bf16_all_b(acc, SW_RHNE)
            );
        }
    }
}

#else
#error "Define GU, DN, or SUM"
#endif
