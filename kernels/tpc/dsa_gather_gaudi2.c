// dsa_gather_gaudi2.c: gathers each token's K_top (2,048) selected single-head K[256] and V[256]
// positions from NemoChonk's KV cache into contiguous BF16 MME operands `kg {256, K_top, T}` (slot
// order) and `vg {256, K_top, T}` (VPERM'd inside each 128-slot block to match dsa_softmax's
// interleaved BF16 probability output).
//
// Builds:
//   -DKV_BF16 (BF16 KV cache default, 1,024 B/tok):
//     in0 k_cache bf16 {256, Lmax}, in1 v_cache bf16 {256, Lmax}, in2 out_pos i32 {K_top, T}
//     out0 kg bf16 {256, K_top, T}, out1 vg bf16 {256, K_top, T}
//     Uninterrupted 8-row-in-flight VRF ring pipeline (32 vector loads = 8 KiB/TPC = 192 KiB
//     chip-wide in flight across 24 TPCs, 0 VLM spills), zero dead scalar prefetches on KV tensors.
//   default (FP8 KV cache option, 528 B/tok):
//     in0 k_cache fp8 {256, Lmax}, in1 v_cache fp8 {256, Lmax}, in2 kv_scale f32 {4, Lmax}, in3 out_pos i32 {K_top, T}
//     out0 kg bf16 {256, K_top, T}, out1 vg bf16 {256, K_top, T}
//     Software-pipelined 4-row VRF ring (0 VLM spills) with SW_L0CS streaming loads, 1-iteration
//     lookahead out_pos loads overlapped with VPU unpack/scale/store, paired-row VLIW-interleaved
//     FP8 unpack + scale broadcast (zero dummy vector copies), branchless 64-row VPERM adjustment,
//     single-branch steady-state loop exit.
//
// Slots with out_pos < 0 are explicitly zeroed (zero stale workspace).
// Scalars: NS. Index space 2D: {T, NS}.

#define VPERM(j) (((j) & ~127) + ((((j) & 127) < 64) ? 2 * ((j) & 127) : 2 * (((j) & 127) - 64) + 1))

// Branchless adjustment to `ov0[1]`/`ov1[1]` after advancing an aligned step when crossing a 64-row boundary:
//   - 56..63 -> 64: ov was base+128, needs base+1  (adj = -127)
//   - 120..127 -> 128: ov was base+129, needs base+128 (adj = -1)
//   - otherwise: adj = 0
#define ADJ_OV_BRANCHLESS(next_r_) do { \
    const int _nr = (next_r_); \
    const int _wrap = ((_nr & 63) == 0); \
    const int _adj = _wrap ? ((_nr & 64) ? -127 : -1) : 0; \
    ov0[1] += _adj; ov1[1] += _adj; \
} while (0)

#ifdef KV_BF16

#define LD_SLOT(u_, p_) do { \
    int5 _a = {0, (p_), 0, 0, 0}; \
    rk0_##u_ = v_bf16_ld_tnsr_b(_a, k_cache); \
    rv0_##u_ = v_bf16_ld_tnsr_b(_a, v_cache); \
    _a[0] = 128; \
    rk1_##u_ = v_bf16_ld_tnsr_b(_a, k_cache); \
    rv1_##u_ = v_bf16_ld_tnsr_b(_a, v_cache); \
} while (0)

#define ST_SLOT(u_, r_) do { \
    const int _r = (r_); \
    int5 _ok = {0, _r, t, 0, 0}; \
    int5 _ov = {0, VPERM(_r), t, 0, 0}; \
    v_bf16_st_tnsr(_ok, kg, rk0_##u_); _ok[0] = 128; v_bf16_st_tnsr(_ok, kg, rk1_##u_); \
    v_bf16_st_tnsr(_ov, vg, rv0_##u_); _ov[0] = 128; v_bf16_st_tnsr(_ov, vg, rv1_##u_); \
} while (0)

#define ONE_ROW(r_, p_) do { \
    const int _r = (r_), _p = (p_); \
    int5 _ok = {0, _r, t, 0, 0}; \
    int5 _ov = {0, VPERM(_r), t, 0, 0}; \
    if (_p < 0) { \
        v_bf16_st_tnsr(_ok, kg, zb); _ok[0] = 128; v_bf16_st_tnsr(_ok, kg, zb); \
        v_bf16_st_tnsr(_ov, vg, zb); _ov[0] = 128; v_bf16_st_tnsr(_ov, vg, zb); \
    } else { \
        int5 _ak = {0, _p, 0, 0, 0}; \
        const bfloat128 _k0 = v_bf16_ld_tnsr_b(_ak, k_cache); \
        const bfloat128 _v0 = v_bf16_ld_tnsr_b(_ak, v_cache); \
        _ak[0] = 128; \
        const bfloat128 _k1 = v_bf16_ld_tnsr_b(_ak, k_cache); \
        const bfloat128 _v1 = v_bf16_ld_tnsr_b(_ak, v_cache); \
        v_bf16_st_tnsr(_ok, kg, _k0); _ok[0] = 128; v_bf16_st_tnsr(_ok, kg, _k1); \
        v_bf16_st_tnsr(_ov, vg, _v0); _ov[0] = 128; v_bf16_st_tnsr(_ov, vg, _v1); \
    } \
} while (0)

#define DRAIN_RING() do { \
    ST_SLOT(0, ring_r0 + 0); ST_SLOT(1, ring_r0 + 1); \
    ST_SLOT(2, ring_r0 + 2); ST_SLOT(3, ring_r0 + 3); \
    ST_SLOT(4, ring_r0 + 4); ST_SLOT(5, ring_r0 + 5); \
    ST_SLOT(6, ring_r0 + 6); ST_SLOT(7, ring_r0 + 7); \
} while (0)

void main(tensor k_cache, tensor v_cache, tensor out_pos, tensor kg, tensor vg, int NS)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int K_top = get_dim_size(out_pos, 0);
    const int RS = (K_top + NS - 1) / NS;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS;
            const int r1 = (r0 + RS < K_top) ? (r0 + RS) : K_top;
            if (r0 >= r1) continue;

            prefetch((__global__ void*)gen_addr((int5){r0, t, 0, 0, 0}, out_pos));

            bfloat128 rk0_0, rk0_1, rk0_2, rk0_3, rk0_4, rk0_5, rk0_6, rk0_7;
            bfloat128 rk1_0, rk1_1, rk1_2, rk1_3, rk1_4, rk1_5, rk1_6, rk1_7;
            bfloat128 rv0_0, rv0_1, rv0_2, rv0_3, rv0_4, rv0_5, rv0_6, rv0_7;
            bfloat128 rv1_0, rv1_1, rv1_2, rv1_3, rv1_4, rv1_5, rv1_6, rv1_7;
            int ring_live = 0;
            int ring_r0 = r0;
            int rb = r0;

#pragma nounroll
            for (; rb + 8 <= r1; rb += 8) {
                if (((rb - r0) & 31) == 0 && rb + 32 < r1) {
                    prefetch((__global__ void*)gen_addr((int5){rb + 32, t, 0, 0, 0}, out_pos));
                }
                const int p0 = s_i32_ld_g(gen_addr((int5){rb + 0, t, 0, 0, 0}, out_pos));
                const int p1 = s_i32_ld_g(gen_addr((int5){rb + 1, t, 0, 0, 0}, out_pos));
                const int p2 = s_i32_ld_g(gen_addr((int5){rb + 2, t, 0, 0, 0}, out_pos));
                const int p3 = s_i32_ld_g(gen_addr((int5){rb + 3, t, 0, 0, 0}, out_pos));
                const int p4 = s_i32_ld_g(gen_addr((int5){rb + 4, t, 0, 0, 0}, out_pos));
                const int p5 = s_i32_ld_g(gen_addr((int5){rb + 5, t, 0, 0, 0}, out_pos));
                const int p6 = s_i32_ld_g(gen_addr((int5){rb + 6, t, 0, 0, 0}, out_pos));
                const int p7 = s_i32_ld_g(gen_addr((int5){rb + 7, t, 0, 0, 0}, out_pos));
                const int or_p = p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7;

                if (or_p >= 0) {
                    if (!ring_live) {
                        LD_SLOT(0, p0); LD_SLOT(1, p1); LD_SLOT(2, p2); LD_SLOT(3, p3);
                        LD_SLOT(4, p4); LD_SLOT(5, p5); LD_SLOT(6, p6); LD_SLOT(7, p7);
                        ring_live = 1;
                    } else {
                        ST_SLOT(0, ring_r0 + 0); LD_SLOT(0, p0);
                        ST_SLOT(1, ring_r0 + 1); LD_SLOT(1, p1);
                        ST_SLOT(2, ring_r0 + 2); LD_SLOT(2, p2);
                        ST_SLOT(3, ring_r0 + 3); LD_SLOT(3, p3);
                        ST_SLOT(4, ring_r0 + 4); LD_SLOT(4, p4);
                        ST_SLOT(5, ring_r0 + 5); LD_SLOT(5, p5);
                        ST_SLOT(6, ring_r0 + 6); LD_SLOT(6, p6);
                        ST_SLOT(7, ring_r0 + 7); LD_SLOT(7, p7);
                    }
                    ring_r0 = rb;
                } else {
                    if (ring_live) {
                        DRAIN_RING();
                        ring_live = 0;
                    }
                    const bfloat128 zb = 0;
                    const int and_p = p0 & p1 & p2 & p3 & p4 & p5 & p6 & p7;
                    if (and_p < 0) {
                        for (int u = 0; u < 8; ++u) {
                            const int r = rb + u;
                            int5 ok = {0, r, t, 0, 0};
                            int5 ov = {0, VPERM(r), t, 0, 0};
                            v_bf16_st_tnsr(ok, kg, zb); ok[0] = 128; v_bf16_st_tnsr(ok, kg, zb);
                            v_bf16_st_tnsr(ov, vg, zb); ov[0] = 128; v_bf16_st_tnsr(ov, vg, zb);
                        }
                    } else {
                        ONE_ROW(rb + 0, p0); ONE_ROW(rb + 1, p1);
                        ONE_ROW(rb + 2, p2); ONE_ROW(rb + 3, p3);
                        ONE_ROW(rb + 4, p4); ONE_ROW(rb + 5, p5);
                        ONE_ROW(rb + 6, p6); ONE_ROW(rb + 7, p7);
                    }
                }
            }

            if (ring_live) {
                DRAIN_RING();
            }
            if (rb < r1) {
                const bfloat128 zb = 0;
                for (; rb < r1; ++rb) {
                    const int p = s_i32_ld_g(gen_addr((int5){rb, t, 0, 0, 0}, out_pos));
                    ONE_ROW(rb, p);
                }
            }
        }
    }
}

#else

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline float64 shuf_any(float64 x, uchar256 pat) {
    float64 any_;
    return v_f32_shuffle_b(x, pat, 0, any_);
}
static inline float64 mov_dg0_any(float64 x) {
    float64 any_;
    return v_f32_mov_dual_group_all_b(x, 0xFFFFFFFF, 0, 0, 0, 0, WRA, any_);
}
#pragma clang diagnostic pop

#define LD_SLOT(u_, p_) do { \
    ak[1] = (p_); \
    rk_##u_ = v_f8_ld_tnsr_b(ak, k_cache, SW_L0CS); \
    rv_##u_ = v_f8_ld_tnsr_b(ak, v_cache, SW_L0CS); \
    rs_##u_ = v_f32_ld_tnsr_b(ak, kv_scale, SW_L0CS); \
} while (0)

#define ST_PAIR(a_, b_) do { \
    float128 _sfa; _sfa.v1 = rs_##a_; _sfa.v2 = rs_##a_; \
    float128 _sfb; _sfb.v1 = rs_##b_; _sfb.v2 = rs_##b_; \
    const float64 _spa = (float64)v_convert_f32_to_bf16_all_b(_sfa, SW_RHNE); \
    const float64 _spb = (float64)v_convert_f32_to_bf16_all_b(_sfb, SW_RHNE); \
    const bfloat256 _kba = v_convert_f8_to_bf16_all_b(rk_##a_); \
    const bfloat256 _kbb = v_convert_f8_to_bf16_all_b(rk_##b_); \
    const float64 _sda = mov_dg0_any(_spa); \
    const float64 _sdb = mov_dg0_any(_spb); \
    const bfloat256 _vba = v_convert_f8_to_bf16_all_b(rv_##a_); \
    const bfloat256 _vbb = v_convert_f8_to_bf16_all_b(rv_##b_); \
    const bfloat128 _ks0a = (bfloat128)shuf_any(_sda, P0); \
    const bfloat128 _ks1a = (bfloat128)shuf_any(_sda, P1); \
    const bfloat128 _vs0a = (bfloat128)shuf_any(_sda, P2); \
    const bfloat128 _vs1a = (bfloat128)shuf_any(_sda, P3); \
    const bfloat128 _ks0b = (bfloat128)shuf_any(_sdb, P0); \
    const bfloat128 _ks1b = (bfloat128)shuf_any(_sdb, P1); \
    const bfloat128 _vs0b = (bfloat128)shuf_any(_sdb, P2); \
    const bfloat128 _vs1b = (bfloat128)shuf_any(_sdb, P3); \
    v_bf16_st_tnsr(ok0, kg, v_bf16_mul_b(_kba.v1, _ks0a)); \
    v_bf16_st_tnsr(ok1, kg, v_bf16_mul_b(_kba.v2, _ks1a)); \
    v_bf16_st_tnsr(ov0, vg, v_bf16_mul_b(_vba.v1, _vs0a)); \
    v_bf16_st_tnsr(ov1, vg, v_bf16_mul_b(_vba.v2, _vs1a)); \
    ok0[1] += 1; ok1[1] += 1; ov0[1] += 2; ov1[1] += 2; \
    v_bf16_st_tnsr(ok0, kg, v_bf16_mul_b(_kbb.v1, _ks0b)); \
    v_bf16_st_tnsr(ok1, kg, v_bf16_mul_b(_kbb.v2, _ks1b)); \
    v_bf16_st_tnsr(ov0, vg, v_bf16_mul_b(_vbb.v1, _vs0b)); \
    v_bf16_st_tnsr(ov1, vg, v_bf16_mul_b(_vbb.v2, _vs1b)); \
    ok0[1] += 1; ok1[1] += 1; ov0[1] += 2; ov1[1] += 2; \
} while (0)

#define ST_LD_PAIR_BODY(a_, b_, pa_, pb_, LOAD_NEXT_) do { \
    float128 _sfa; _sfa.v1 = rs_##a_; _sfa.v2 = rs_##a_; \
    float128 _sfb; _sfb.v1 = rs_##b_; _sfb.v2 = rs_##b_; \
    const float64 _spa = (float64)v_convert_f32_to_bf16_all_b(_sfa, SW_RHNE); \
    const float64 _spb = (float64)v_convert_f32_to_bf16_all_b(_sfb, SW_RHNE); \
    const bfloat256 _kba = v_convert_f8_to_bf16_all_b(rk_##a_); \
    const bfloat256 _kbb = v_convert_f8_to_bf16_all_b(rk_##b_); \
    const bfloat256 _vba = v_convert_f8_to_bf16_all_b(rv_##a_); \
    const bfloat256 _vbb = v_convert_f8_to_bf16_all_b(rv_##b_); \
    LD_SLOT(a_, pa_); \
    if (LOAD_NEXT_) { (pa_) = s_i32_ld_g_inc(&pp, SW_L0CS); } \
    const float64 _sda = mov_dg0_any(_spa); \
    const float64 _sdb = mov_dg0_any(_spb); \
    LD_SLOT(b_, pb_); \
    if (LOAD_NEXT_) { (pb_) = s_i32_ld_g_inc(&pp, SW_L0CS); } \
    const bfloat128 _ks0a = (bfloat128)shuf_any(_sda, P0); \
    const bfloat128 _ks1a = (bfloat128)shuf_any(_sda, P1); \
    const bfloat128 _vs0a = (bfloat128)shuf_any(_sda, P2); \
    const bfloat128 _vs1a = (bfloat128)shuf_any(_sda, P3); \
    const bfloat128 _ks0b = (bfloat128)shuf_any(_sdb, P0); \
    const bfloat128 _ks1b = (bfloat128)shuf_any(_sdb, P1); \
    const bfloat128 _vs0b = (bfloat128)shuf_any(_sdb, P2); \
    const bfloat128 _vs1b = (bfloat128)shuf_any(_sdb, P3); \
    v_bf16_st_tnsr(ok0, kg, v_bf16_mul_b(_kba.v1, _ks0a)); \
    v_bf16_st_tnsr(ok1, kg, v_bf16_mul_b(_kba.v2, _ks1a)); \
    v_bf16_st_tnsr(ov0, vg, v_bf16_mul_b(_vba.v1, _vs0a)); \
    v_bf16_st_tnsr(ov1, vg, v_bf16_mul_b(_vba.v2, _vs1a)); \
    ok0[1] += 1; ok1[1] += 1; ov0[1] += 2; ov1[1] += 2; \
    v_bf16_st_tnsr(ok0, kg, v_bf16_mul_b(_kbb.v1, _ks0b)); \
    v_bf16_st_tnsr(ok1, kg, v_bf16_mul_b(_kbb.v2, _ks1b)); \
    v_bf16_st_tnsr(ov0, vg, v_bf16_mul_b(_vbb.v1, _vs0b)); \
    v_bf16_st_tnsr(ov1, vg, v_bf16_mul_b(_vbb.v2, _vs1b)); \
    ok0[1] += 1; ok1[1] += 1; ov0[1] += 2; ov1[1] += 2; \
} while (0)

#define ST_LD_PAIR(a_, b_, pa_, pb_)      ST_LD_PAIR_BODY(a_, b_, pa_, pb_, 0)
#define ST_LD_PAIR_NEXT(a_, b_, pa_, pb_) ST_LD_PAIR_BODY(a_, b_, pa_, pb_, 1)

#define ONE_ROW(r_, p_) do { \
    const int _r = (r_), _p = (p_); \
    const int _vr = VPERM(_r); \
    ok0[1] = _r; ok1[1] = _r; ov0[1] = _vr; ov1[1] = _vr; \
    if (_p < 0) { \
        v_bf16_st_tnsr(ok0, kg, zb); v_bf16_st_tnsr(ok1, kg, zb); \
        v_bf16_st_tnsr(ov0, vg, zb); v_bf16_st_tnsr(ov1, vg, zb); \
    } else { \
        ak[1] = _p; \
        const bfloat256 _kb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(ak, k_cache, SW_L0CS)); \
        const bfloat256 _vb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(ak, v_cache, SW_L0CS)); \
        const float64 _rs = v_f32_ld_tnsr_b(ak, kv_scale, SW_L0CS); \
        float128 _sf; _sf.v1 = _rs; _sf.v2 = _rs; \
        const float64 _sp = (float64)v_convert_f32_to_bf16_all_b(_sf, SW_RHNE); \
        const float64 _sd = mov_dg0_any(_sp); \
        v_bf16_st_tnsr(ok0, kg, v_bf16_mul_b(_kb.v1, (bfloat128)shuf_any(_sd, P0))); \
        v_bf16_st_tnsr(ok1, kg, v_bf16_mul_b(_kb.v2, (bfloat128)shuf_any(_sd, P1))); \
        v_bf16_st_tnsr(ov0, vg, v_bf16_mul_b(_vb.v1, (bfloat128)shuf_any(_sd, P2))); \
        v_bf16_st_tnsr(ov1, vg, v_bf16_mul_b(_vb.v2, (bfloat128)shuf_any(_sd, P3))); \
    } \
} while (0)

void main(tensor k_cache, tensor v_cache, tensor kv_scale, tensor out_pos, tensor kg, tensor vg, int NS)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int K_top = get_dim_size(out_pos, 0);
    const int RS = (K_top + NS - 1) / NS;
    const uchar256 P0 = 0x80, P1 = 0x81, P2 = 0x82, P3 = 0x83;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        int5 ak = {0, 0, 0, 0, 0};
        int5 ok0 = {0, 0, t, 0, 0};
        int5 ok1 = {128, 0, t, 0, 0};
        int5 ov0 = {0, 0, t, 0, 0};
        int5 ov1 = {128, 0, t, 0, 0};

        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS;
            const int r1 = (r0 + RS < K_top) ? (r0 + RS) : K_top;
            if (r0 >= r1) continue;

            __global__ int* pp = (__global__ int*)gen_addr((int5){r0, t, 0, 0, 0}, out_pos);
            int rb = r0;
            const int align_end = ((r0 + 3) & ~3) < r1 ? ((r0 + 3) & ~3) : r1;
            if (rb < align_end) {
                const bfloat128 zb = 0;
                for (; rb < align_end; ++rb) {
                    const int p = s_i32_ld_g_inc(&pp, SW_L0CS);
                    ONE_ROW(rb, p);
                }
            }

#pragma nounroll
            while (rb + 4 <= r1) {
                int p0 = s_i32_ld_g_inc(&pp, SW_L0CS);
                int p1 = s_i32_ld_g_inc(&pp, SW_L0CS);
                int p2 = s_i32_ld_g_inc(&pp, SW_L0CS);
                int p3 = s_i32_ld_g_inc(&pp, SW_L0CS);
                int or_p = (p0 | p1) | (p2 | p3);

                if (or_p >= 0) {
                    minifloat256 rk_0, rk_1, rk_2, rk_3;
                    minifloat256 rv_0, rv_1, rv_2, rv_3;
                    float64 rs_0, rs_1, rs_2, rs_3;

                    LD_SLOT(0, p0); LD_SLOT(1, p1); LD_SLOT(2, p2); LD_SLOT(3, p3);

                    int ok_r = rb;
                    const int vr0 = VPERM(ok_r);
                    ok0[1] = ok_r; ok1[1] = ok_r; ov0[1] = vr0; ov1[1] = vr0;
                    rb += 4;

                    int has_neg = 0;
                    if (rb + 4 <= r1) {
                        p0 = s_i32_ld_g_inc(&pp, SW_L0CS);
                        p1 = s_i32_ld_g_inc(&pp, SW_L0CS);
                        p2 = s_i32_ld_g_inc(&pp, SW_L0CS);
                        p3 = s_i32_ld_g_inc(&pp, SW_L0CS);
                        or_p = (p0 | p1) | (p2 | p3);

                        // Single-branch steady-state loop: `rem = r1 - 8 - rb >= 0` iff `rb + 8 <= r1`.
                        int rem = r1 - 8 - rb;
#pragma nounroll
                        while ((or_p | rem) >= 0) {
                            ST_LD_PAIR_NEXT(0, 1, p0, p1);
                            const int o0 = p0 | p1;
                            ST_LD_PAIR_NEXT(2, 3, p2, p3);
                            ok_r += 4;
                            ADJ_OV_BRANCHLESS(ok_r);
                            rem -= 4;
                            or_p = o0 | (p2 | p3);
                        }
                        rb = ok_r + 4;

                        if (or_p >= 0) {
                            ST_LD_PAIR(0, 1, p0, p1);
                            ST_LD_PAIR(2, 3, p2, p3);
                            ok_r += 4;
                            ADJ_OV_BRANCHLESS(ok_r);
                            rb += 4;
                        } else {
                            has_neg = 1;
                        }
                    }

                    ST_PAIR(0, 1); ST_PAIR(2, 3);

                    if (!has_neg) continue;
                }

                const bfloat128 zb = 0;
                const int and_p = (p0 & p1) & (p2 & p3);
                if (and_p < 0) {
                    const int vr = VPERM(rb);
                    ok0[1] = rb; ok1[1] = rb; ov0[1] = vr; ov1[1] = vr;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v_bf16_st_tnsr(ok0, kg, zb); v_bf16_st_tnsr(ok1, kg, zb);
                        v_bf16_st_tnsr(ov0, vg, zb); v_bf16_st_tnsr(ov1, vg, zb);
                        ok0[1] += 1; ok1[1] += 1; ov0[1] += 2; ov1[1] += 2;
                    }
                } else {
                    ONE_ROW(rb + 0, p0); ONE_ROW(rb + 1, p1);
                    ONE_ROW(rb + 2, p2); ONE_ROW(rb + 3, p3);
                }
                rb += 4;
            }

            if (rb < r1) {
                const bfloat128 zb = 0;
                for (; rb < r1; ++rb) {
                    const int p = s_i32_ld_g_inc(&pp, SW_L0CS);
                    ONE_ROW(rb, p);
                }
            }
        }
    }
}

#endif
