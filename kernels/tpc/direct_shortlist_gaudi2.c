// direct_shortlist1 / direct_shortlist2: clean-room exact top-64 BF16 logit shortlist + exact tail_max
// + full-row non-finite detection for Qwen4 Direct-SCAL K=0 and DFlash2 sampled readout.
//
// Inputs/Outputs (FCD-first dense tensors, cache-line aligned):
//   Stage 1 (direct_shortlist1_gaudi2.o):
//     logits bf16 {V, T}  (V = 128 * VB; Qwen4: V = 248320, VB = 1940)
//     -> pk i32 {64, CH, T}  chunk top-64 positive BF16 order keys (sampler::key_of_bits in 128..=65407, 0 = empty)
//     -> pi i32 {64, CH, T}  chunk top-64 global token IDs (0..V-1, -1 = empty)
//     -> pm i32 {64, CH, T}  chunk metadata: lane 0 = chunk rest_key (65th-largest key, or 0), lane 1 = nonfinite (0/1), lanes 2..63 = 0
//     scalars: int CH, int VB  (Qwen4: CH = 24, VB = 1940)
//     index space: grid = {CH * T, 1}, box = {T, 1} -> 24 TPC workers (100% TPC utilization for T = 1, 2, 4, 8)
//
//   Stage 2 (direct_shortlist2_gaudi2.o, compiled with -DSTAGE2):
//     pk i32 {64, CH, T}, pi i32 {64, CH, T}, pm i32 {64, CH, T}
//     -> out i32 {64, 3, T}  (768 bytes per row = 6 cache lines, vs 496,640 bytes full BF16 row):
//          plane 0 [0..64, 0, t]: global top-64 token IDs (descending order key, lowest ID on ties; -1 = empty)
//          plane 1 [0..64, 1, t]: global top-64 exact raw BF16 bits (low 16 bits, preserving -0.0 vs +0.0 & subnormals; 0xFF80 = empty)
//          plane 2 [0..64, 2, t]: metadata vector:
//            lane 0: tail_max raw BF16 bits (max among all V - 64 unselected elements, or 0xFF80 if none)
//            lane 1: tail_max positive order key (128..=65407, or 0 if none)
//            lane 2: nonfinite flag (1 iff ANY BF16 element in 0..V had (bits & 0x7F80) == 0x7F80, else 0)
//            lane 3: valid_count (0..=64)
//            lane 4: top0 positive order key (matches lane 0 of plane 1 when valid_count > 0, else 0)
//            lanes 5..63: 0 (reserved)
//     scalars: int CH  (Qwen4: CH = 24)
//     index space: grid = {T, 1}, box = {1, 1}
//
// Hardware invariants:
//   - Zero SFU/special-function instructions -> 80 KiB Large VLM, needs_h6 == false, small_vlm == false.
//   - Zero vector-to-scalar moves; all reductions remain in 64-lane int64 vector registers.
//   - Pure integer comparisons/selects preserve every finite BF16 bit pattern (including -0.0 and subnormals).
//   - TODO(rusty-bends-overhaul): CH * MAX_NV * 128 >= V, CH <= MAX_CH, every point writes a disjoint output slice.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MIN_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_min_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_min_b(_a, _r); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s)
{
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

#define K_SHORT 64
#define NEG_CODE ((int)0x80000000)
#define NEG_KEY 0

#ifdef STAGE2
// Supports CH <= 32 chunks (32 * 2 * 256 B = 16 KiB VLM, well inside 80 KiB Large VLM).
#define MAX_CH 32
__local__ int64 PK[MAX_CH];
__local__ int64 PI[MAX_CH];

void main(tensor pk, tensor pi, tensor pm, tensor out, int CH)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int ch = CH <= MAX_CH ? CH : MAX_CH;

    const int64 v_zero = (int64)0;
    const int64 v_one = (int64)1;
    const int64 v_neg1 = (int64)-1;
    const int64 v_neg_key = (int64)NEG_KEY;
    const int64 v_max_id = (int64)0x7fffffff;
    const int64 v_neg_inf_bf16 = (int64)0xFF80;
    const int64 v_sign16 = (int64)0x8000;
    const int64 v_low15 = (int64)0x7FFF;
    const int64 v_low16 = (int64)0xFFFF;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        int64 meta_max = v_zero;
        for (int c = 0; c < ch; ++c) {
            int5 cc = {0, c, t, 0, 0};
            PK[c] = v_i32_ld_tnsr_b(cc, pk);
            PI[c] = v_i32_ld_tnsr_b(cc, pi);
            meta_max = v_i32_max_b(meta_max, v_i32_ld_tnsr_b(cc, pm));
        }
        int64 chunk_rest = REDUCE_MAX_I(v_i32_sel_eq_i32_b(lane, v_zero, meta_max, v_neg_key), P8, P4, P2, P1);
        int64 nf = REDUCE_MAX_I(v_i32_sel_eq_i32_b(lane, v_one, meta_max, v_zero), P8, P4, P2, P1);

        // Extract global top-64: largest positive order key, lowest global ID on exact key ties.
        int64 out_k = v_neg_key;
        int64 out_i = v_neg1;
        for (int k = 0; k < K_SHORT; ++k) {
            int64 mv0 = v_neg_key, mv1 = v_neg_key, mv2 = v_neg_key, mv3 = v_neg_key;
            int c = 0;
            for (; c + 4 <= ch; c += 4) {
                mv0 = v_i32_max_b(mv0, PK[c]);
                mv1 = v_i32_max_b(mv1, PK[c + 1]);
                mv2 = v_i32_max_b(mv2, PK[c + 2]);
                mv3 = v_i32_max_b(mv3, PK[c + 3]);
            }
            for (; c < ch; ++c) {
                mv0 = v_i32_max_b(mv0, PK[c]);
            }
            int64 mv = v_i32_max_b(v_i32_max_b(mv0, mv1), v_i32_max_b(mv2, mv3));
            int64 m = REDUCE_MAX_I(mv, P8, P4, P2, P1);

            int64 cm0 = v_max_id, cm1 = v_max_id, cm2 = v_max_id, cm3 = v_max_id;
            c = 0;
            for (; c + 4 <= ch; c += 4) {
                cm0 = v_i32_min_b(cm0, v_i32_sel_eq_i32_b(PK[c], m, PI[c], v_max_id));
                cm1 = v_i32_min_b(cm1, v_i32_sel_eq_i32_b(PK[c + 1], m, PI[c + 1], v_max_id));
                cm2 = v_i32_min_b(cm2, v_i32_sel_eq_i32_b(PK[c + 2], m, PI[c + 2], v_max_id));
                cm3 = v_i32_min_b(cm3, v_i32_sel_eq_i32_b(PK[c + 3], m, PI[c + 3], v_max_id));
            }
            for (; c < ch; ++c) {
                cm0 = v_i32_min_b(cm0, v_i32_sel_eq_i32_b(PK[c], m, PI[c], v_max_id));
            }
            int64 cm = v_i32_min_b(v_i32_min_b(cm0, cm1), v_i32_min_b(cm2, cm3));
            int64 w = REDUCE_MIN_I(cm, P8, P4, P2, P1);

            int64 wk = v_i32_sel_eq_i32_b(m, v_neg_key, v_neg_key, m);
            int64 wi = v_i32_sel_eq_i32_b(m, v_neg_key, v_neg1, w);
            int64 vk = (int64)k;
            out_k = v_i32_sel_eq_i32_b(lane, vk, wk, out_k);
            out_i = v_i32_sel_eq_i32_b(lane, vk, wi, out_i);
            for (int u = 0; u < ch; ++u) {
                PK[u] = v_i32_sel_eq_i32_b(PI[u], wi, v_neg_key, PK[u]);
            }
        }

        // Exact maximum key among ALL V - 64 unselected elements across all chunks.
        int64 rem0 = v_neg_key, rem1 = v_neg_key, rem2 = v_neg_key, rem3 = v_neg_key;
        int c = 0;
        for (; c + 4 <= ch; c += 4) {
            rem0 = v_i32_max_b(rem0, PK[c]);
            rem1 = v_i32_max_b(rem1, PK[c + 1]);
            rem2 = v_i32_max_b(rem2, PK[c + 2]);
            rem3 = v_i32_max_b(rem3, PK[c + 3]);
        }
        for (; c < ch; ++c) {
            rem0 = v_i32_max_b(rem0, PK[c]);
        }
        int64 rem_v = v_i32_max_b(v_i32_max_b(rem0, rem1), v_i32_max_b(rem2, rem3));
        int64 tail_k = v_i32_max_b(REDUCE_MAX_I(rem_v, P8, P4, P2, P1), chunk_rest);

        // Bijective inverse of sampler::key_of_bits:
        //   if (k & 0x8000) != 0 -> k & 0x7FFF, else (k ^ 0xFFFF) & 0xFFFF.
        int64 out_dec = v_i32_sel_eq_i32_b(out_k & v_sign16, v_zero, (out_k ^ v_low16) & v_low16, out_k & v_low15);
        int64 out_bits = v_i32_sel_eq_i32_b(out_k, v_neg_key, v_neg_inf_bf16, out_dec);

        int64 tail_dec = v_i32_sel_eq_i32_b(tail_k & v_sign16, v_zero, (tail_k ^ v_low16) & v_low16, tail_k & v_low15);
        int64 tail_bits = v_i32_sel_eq_i32_b(tail_k, v_neg_key, v_neg_inf_bf16, tail_dec);

        // Valid entries form a dense prefix 0..valid_cnt-1.
        int64 last_valid = v_i32_sel_eq_i32_b(out_k, v_neg_key, v_neg1, lane);
        int64 valid_cnt = REDUCE_MAX_I(last_valid, P8, P4, P2, P1) + v_one;
        int64 top0_k = REDUCE_MAX_I(v_i32_sel_eq_i32_b(lane, v_zero, out_k, v_neg_key), P8, P4, P2, P1);

        int64 meta = v_zero;
        meta = v_i32_sel_eq_i32_b(lane, v_zero, tail_bits, meta);
        meta = v_i32_sel_eq_i32_b(lane, v_one, tail_k, meta);
        meta = v_i32_sel_eq_i32_b(lane, (int64)2, nf, meta);
        meta = v_i32_sel_eq_i32_b(lane, (int64)3, valid_cnt, meta);
        meta = v_i32_sel_eq_i32_b(lane, (int64)4, top0_k, meta);

        int5 o0 = {0, 0, t, 0, 0};
        int5 o1 = {0, 1, t, 0, 0};
        int5 o2 = {0, 2, t, 0, 0};
        v_i32_st_tnsr(o0, out, out_i);
        v_i32_st_tnsr(o1, out, out_bits);
        v_i32_st_tnsr(o2, out, meta);
    }
}
#else
// Zero SFU instructions => 80 KiB Large VLM.
// 176 vectors of int64 = 45,056 B (~44 KiB), supporting nv <= 88 (V <= 270,336 at CH = 24; Qwen4 uses nv = 81).
#define MAX_NV 88
__local__ int64 CODE[2 * MAX_NV];

void main(tensor logits, tensor pk, tensor pi, tensor pm, int CH, int VB)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int nv = (VB + CH - 1) / CH;

    const short128 s_zero = (short128)0;
    const short128 s_one = (short128)1;
    const short128 s_mask = (short128)0x7FFF;
    const short128 s_exp = (short128)0x7F80;

    const int64 v_zero = (int64)0;
    const int64 v_one = (int64)1;
    const int64 v_neg1 = (int64)-1;
    const int64 v_neg_code = (int64)NEG_CODE;
    const int64 v_neg_key = (int64)NEG_KEY;
    const int64 v_low16 = (int64)0xFFFF;
    const int64 v_sign16 = (int64)0x8000;

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int c = p % CH, t = p / CH;
        const int v0 = c * nv;
        int v1 = (c + 1) * nv;
        if (v1 > VB) v1 = VB;
        int ncnt = v1 > v0 ? v1 - v0 : 0;
        if (ncnt > MAX_NV) ncnt = MAX_NV;
        const int nvec = 2 * ncnt;

        // Pass 1: latch any non-finite BF16 ((u & 0x7F80) == 0x7F80), convert finite BF16 bijectively
        // to signed 16-bit order key ks in [-32640, +32639] (preserving -0.0 as -1 and +0.0 as 0),
        // pack with inverted local index into strictly unique signed int32 sort keys in VLM.
        short128 nf_acc = s_zero;
        int64 m0 = v_neg_code, m1 = v_neg_code;
        for (int r = 0; r < ncnt; ++r) {
            int5 xc = {128 * (v0 + r), t, 0, 0, 0};
            bfloat128 xb = v_bf16_ld_tnsr_b(xc, logits);
            short128 u = *(short128*)&xb;
            short128 exp = v_i16_and_b(u, s_exp);
            nf_acc = v_i16_sel_eq_i16_b(exp, s_exp, s_one, nf_acc);
            // Scrub non-finite values after latching nf_acc so 0xFFFF never collides with NEG_CODE.
            u = v_i16_sel_eq_i16_b(exp, s_exp, s_zero, u);
            short128 ks = v_i16_sel_less_i16_b(u, s_zero, u ^ s_mask, u);
            int128 kf = v_convert_i16_to_i32_all_b(ks, 0);
            int64 loc0 = (int64)(128 * r) + (lane + lane);
            int64 c0 = as_int64(as_uint64(kf.v1) << 16) | (v_low16 - loc0);
            int64 c1 = as_int64(as_uint64(kf.v2) << 16) | (v_low16 - (loc0 + v_one));
            CODE[2 * r] = c0;
            CODE[2 * r + 1] = c1;
            m0 = v_i32_max_b(m0, c0);
            m1 = v_i32_max_b(m1, c1);
        }
        int64 m = v_i32_max_b(m0, m1);

        // Pass 2: extract exact top-64 packed codes into lanes 0..63 of out_w, advancing m after
        // k = 63 as well so REDUCE_MAX_I(m) yields the exact 65th-largest code (rest_w) of this chunk.
        int64 out_w = v_neg_code;
        for (int k = 0; k < K_SHORT; ++k) {
            int64 w = REDUCE_MAX_I(m, P8, P4, P2, P1);
            out_w = v_i32_sel_eq_i32_b(lane, (int64)k, w, out_w);
            int64 b0 = v_neg_code, b1 = v_neg_code, b2 = v_neg_code, b3 = v_neg_code;
            int j = 0;
            for (; j + 4 <= nvec; j += 4) {
                int64 c0 = CODE[j], c1 = CODE[j + 1], c2 = CODE[j + 2], c3 = CODE[j + 3];
                b0 = v_i32_max_b(b0, v_i32_sel_less_i32_b(c0, w, c0, v_neg_code));
                b1 = v_i32_max_b(b1, v_i32_sel_less_i32_b(c1, w, c1, v_neg_code));
                b2 = v_i32_max_b(b2, v_i32_sel_less_i32_b(c2, w, c2, v_neg_code));
                b3 = v_i32_max_b(b3, v_i32_sel_less_i32_b(c3, w, c3, v_neg_code));
            }
            for (; j < nvec; ++j) {
                int64 c0 = CODE[j];
                b0 = v_i32_max_b(b0, v_i32_sel_less_i32_b(c0, w, c0, v_neg_code));
            }
            int64 best = v_i32_max_b(v_i32_max_b(b0, b1), v_i32_max_b(b2, b3));
            m = v_i32_sel_eq_i32_b(m, w, best, m);
        }
        int64 rest_w = REDUCE_MAX_I(m, P8, P4, P2, P1);

        // Decode to global token ID and positive order key (= sampler::key_of_bits in 128..=65407; 0 = empty).
        int64 loc = v_low16 - (out_w & v_low16);
        int64 out_i = v_i32_sel_eq_i32_b(out_w, v_neg_code, v_neg1, (int64)(128 * v0) + loc);
        int64 out_k = v_i32_sel_eq_i32_b(out_w, v_neg_code, v_neg_key, ((out_w >> 16) & v_low16) ^ v_sign16);
        int64 rest_k = v_i32_sel_eq_i32_b(rest_w, v_neg_code, v_neg_key, ((rest_w >> 16) & v_low16) ^ v_sign16);

        int128 nfi = v_convert_i16_to_i32_all_b(nf_acc, 0);
        int64 nf64 = REDUCE_MAX_I(v_i32_max_b(nfi.v1, nfi.v2), P8, P4, P2, P1);

        int64 meta = v_zero;
        meta = v_i32_sel_eq_i32_b(lane, v_zero, rest_k, meta);
        meta = v_i32_sel_eq_i32_b(lane, v_one, nf64, meta);

        int5 oc = {0, c, t, 0, 0};
        v_i32_st_tnsr(oc, pk, out_k);
        v_i32_st_tnsr(oc, pi, out_i);
        v_i32_st_tnsr(oc, pm, meta);
    }
}
#endif
