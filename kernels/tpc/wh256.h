// wh256.h: in-register 256-point orthonormal Rademacher + Fast Walsh-Hadamard Transform (H_256 D)
// for Gaudi 2 TPC-C (`--kv-cache k8v4`, issue #292).
//
// Operates directly on four `float64` vectors (v0, v1, v2, v3) = 256 f32 lanes:
//   - Forward (`wh_fwd256`):  u = H_256 (D * v),  where D = diag(+-1) and H_256 = (1/16) H_2^{\otimes 8}
//   - Inverse (`wh_inv256`):  v = D (H_256 * u)   (exact self-inverse since H_256^2 = I and D^2 = I)
//
// Also provides exact 128-lane pair deinterleave / re-interleave helpers matching Gaudi 2's
// `v_convert_bf16_to_f32_all_b` / `v_convert_f32_to_bf16_all_b` even/odd lane order.
#pragma once

#define WH_WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define WH_MOVDG(a, s0, s1, s2, s3) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, (s0), (s1), (s2), (s3), WH_WRA, (a))

static inline uchar256 wh_shuf_enc(uchar256 src)
{
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

static inline uchar256 wh_xor_pat(uchar256 l16, int s)
{
    return wh_shuf_enc(l16 ^ (unsigned char)s);
}

static inline int64 wh_rademacher_mask(uint64 ulane, int grp)
{
    // Fixed deterministic Rademacher sign bits in bit 31 (0x80000000 or 0) for indices 0..255.
    // Balanced (128 +1, 128 -1) and decorrelated from Sylvester Walsh-Hadamard basis vectors.
    uint64 x = ulane + (unsigned int)(grp << 6);
    uint64 h = x ^ (x << 13);
    h = h ^ (h >> 7);
    h = h ^ (h << 17);
    h = h ^ (x << 27) ^ ((x + 19u) << 29);
    int64 hi = *(int64*)&h;
    return v_i32_and_b(hi, (int)0x80000000u);
}

static inline float64 wh_xor_sign(float64 x, int64 mask)
{
    int64 b = v_i32_xor_b(*(int64*)&x, mask);
    return *(float64*)&b;
}

#define WH_INIT_TABLES(P1, P2, P4, P8, S1, S2, S4, S8, S16, S32, D0, D1, D2, D3) \
    const uchar256 _wh_lid8 = read_lane_id_1b_b(); \
    const uchar256 _wh_l16 = (_wh_lid8 >> 2) & 15; \
    const uchar256 P1 = wh_xor_pat(_wh_l16, 1), P2 = wh_xor_pat(_wh_l16, 2), \
                   P4 = wh_xor_pat(_wh_l16, 4), P8 = wh_xor_pat(_wh_l16, 8); \
    const uint64 _wh_ul = read_lane_id_4b_b(); \
    const int64 _wh_ln = *(int64*)&_wh_ul; \
    const int64 S1  = v_i32_shl_b(v_i32_and_b(_wh_ln, 1), 31); \
    const int64 S2  = v_i32_shl_b(v_i32_and_b(_wh_ln, 2), 30); \
    const int64 S4  = v_i32_shl_b(v_i32_and_b(_wh_ln, 4), 29); \
    const int64 S8  = v_i32_shl_b(v_i32_and_b(_wh_ln, 8), 28); \
    const int64 S16 = v_i32_shl_b(v_i32_and_b(_wh_ln, 16), 27); \
    const int64 S32 = v_i32_shl_b(v_i32_and_b(_wh_ln, 32), 26); \
    const int64 D0 = wh_rademacher_mask(_wh_ul, 0), D1 = wh_rademacher_mask(_wh_ul, 1), \
                D2 = wh_rademacher_mask(_wh_ul, 2), D3 = wh_rademacher_mask(_wh_ul, 3)

static inline float64 wh_fwht64(float64 x,
                                uchar256 P1, uchar256 P2, uchar256 P4, uchar256 P8,
                                int64 S1, int64 S2, int64 S4, int64 S8, int64 S16, int64 S32)
{
    x = v_f32_shuffle_b(x, P1, 0, x) + wh_xor_sign(x, S1);
    x = v_f32_shuffle_b(x, P2, 0, x) + wh_xor_sign(x, S2);
    x = v_f32_shuffle_b(x, P4, 0, x) + wh_xor_sign(x, S4);
    x = v_f32_shuffle_b(x, P8, 0, x) + wh_xor_sign(x, S8);
    x = WH_MOVDG(x, 1, 0, 3, 2) + wh_xor_sign(x, S16);
    x = WH_MOVDG(x, 2, 3, 0, 1) + wh_xor_sign(x, S32);
    return x;
}

#define WH_FWHT256_CORE(v0, v1, v2, v3, P1, P2, P4, P8, S1, S2, S4, S8, S16, S32) do { \
    (v0) = wh_fwht64((v0), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
    (v1) = wh_fwht64((v1), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
    (v2) = wh_fwht64((v2), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
    (v3) = wh_fwht64((v3), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
    float64 _t0 = (v0) + (v1), _t1 = (v0) - (v1); \
    float64 _t2 = (v2) + (v3), _t3 = (v2) - (v3); \
    (v0) = (_t0 + _t2) * 0.0625f; \
    (v1) = (_t1 + _t3) * 0.0625f; \
    (v2) = (_t0 - _t2) * 0.0625f; \
    (v3) = (_t1 - _t3) * 0.0625f; \
} while (0)

#define WH_FWD256(v0, v1, v2, v3, P1, P2, P4, P8, S1, S2, S4, S8, S16, S32, D0, D1, D2, D3) do { \
    (v0) = wh_xor_sign((v0), D0); (v1) = wh_xor_sign((v1), D1); \
    (v2) = wh_xor_sign((v2), D2); (v3) = wh_xor_sign((v3), D3); \
    WH_FWHT256_CORE((v0), (v1), (v2), (v3), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
} while (0)

#define WH_INV256(v0, v1, v2, v3, P1, P2, P4, P8, S1, S2, S4, S8, S16, S32, D0, D1, D2, D3) do { \
    WH_FWHT256_CORE((v0), (v1), (v2), (v3), P1, P2, P4, P8, S1, S2, S4, S8, S16, S32); \
    (v0) = wh_xor_sign((v0), D0); (v1) = wh_xor_sign((v1), D1); \
    (v2) = wh_xor_sign((v2), D2); (v3) = wh_xor_sign((v3), D3); \
} while (0)

// Deinterleave linear f32 pair (o0 = mem[0..63], o1 = mem[64..127]) into (f0 = mem[2*l], f1 = mem[2*l+1]).
// Uses only within-8-lane shuffles (PAT_GDEINT, P4) and uniform full-group swap (P8), avoiding mixed
// cross-group shuffle selectors (Gaudi 2 shuffle.f32 shares/swaps the 0x20 group bit across lane pairs).
#define WH_GROUP_EVEN_ODD(x_, out_, PAT_GDEINT, P4, P8, SEL_A) do { \
    float64 _g = v_f32_shuffle_b((x_), (PAT_GDEINT), 0, (x_)); \
    float64 _y = v_f32_shuffle_b(_g, (P8), 0, _g); \
    _y = v_f32_shuffle_b(_y, (P4), 0, _y); \
    (out_) = v_f32_sel_eq_i32_b((SEL_A), 0, _g, _y); \
} while (0)

#define WH_DEINTERLEAVE_PAIR(o0, o1, f0, f1, PAT_GDEINT, P4, P8, SEL_A) do { \
    float64 _a0, _a1; \
    WH_GROUP_EVEN_ODD((o0), _a0, PAT_GDEINT, P4, P8, SEL_A); \
    WH_GROUP_EVEN_ODD((o1), _a1, PAT_GDEINT, P4, P8, SEL_A); \
    float64 _b0 = v_f32_shuffle_b(_a0, (P8), 0, _a0); \
    float64 _b1 = v_f32_shuffle_b(_a1, (P8), 0, _a1); \
    float64 _e = v_f32_mov_dual_group_all_b(_a0, 0xFFFFFFFF, 0, 2, 0, 0, MkWrA(0b01, 0b01, 0b00, 0b00), _a0); \
    _e = v_f32_mov_dual_group_all_b(_b0, 0xFFFFFFFF, 1, 3, 0, 0, MkWrA(0b10, 0b10, 0b00, 0b00), _e); \
    _e = v_f32_mov_dual_group_all_b(_a1, 0xFFFFFFFF, 0, 0, 0, 2, MkWrA(0b00, 0b00, 0b01, 0b01), _e); \
    _e = v_f32_mov_dual_group_all_b(_b1, 0xFFFFFFFF, 0, 0, 1, 3, MkWrA(0b00, 0b00, 0b10, 0b10), _e); \
    float64 _o = v_f32_mov_dual_group_all_b(_b0, 0xFFFFFFFF, 0, 2, 0, 0, MkWrA(0b01, 0b01, 0b00, 0b00), _b0); \
    _o = v_f32_mov_dual_group_all_b(_a0, 0xFFFFFFFF, 1, 3, 0, 0, MkWrA(0b10, 0b10, 0b00, 0b00), _o); \
    _o = v_f32_mov_dual_group_all_b(_b1, 0xFFFFFFFF, 0, 0, 0, 2, MkWrA(0b00, 0b00, 0b01, 0b01), _o); \
    _o = v_f32_mov_dual_group_all_b(_a1, 0xFFFFFFFF, 0, 0, 1, 3, MkWrA(0b00, 0b00, 0b10, 0b10), _o); \
    (f0) = _e; (f1) = _o; \
} while (0)

// Re-interleave (f0 = mem[2*l], f1 = mem[2*l+1]) back into linear f32 pair (o0 = mem[0..63], o1 = mem[64..127]).
#define WH_UNGROUP_EVEN_ODD(x_, out_, PAT_GINTER, P4, P8, SEL_A) do { \
    float64 _y = v_f32_shuffle_b((x_), (P8), 0, (x_)); \
    _y = v_f32_shuffle_b(_y, (P4), 0, _y); \
    float64 _z = v_f32_sel_eq_i32_b((SEL_A), 0, (x_), _y); \
    (out_) = v_f32_shuffle_b(_z, (PAT_GINTER), 0, _z); \
} while (0)

#define WH_INTERLEAVE_PAIR(f0, f1, o0, o1, PAT_GINTER, P4, P8, SEL_A) do { \
    float64 _p0 = v_f32_shuffle_b((f0), (P8), 0, (f0)); \
    float64 _p1 = v_f32_shuffle_b((f1), (P8), 0, (f1)); \
    float64 _a0 = v_f32_mov_dual_group_all_b((f0), 0xFFFFFFFF, 0, 0, 1, 0, MkWrA(0b01, 0b00, 0b01, 0b00), (f0)); \
    _a0 = v_f32_mov_dual_group_all_b(_p0, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0b00, 0b01, 0b00, 0b01), _a0); \
    _a0 = v_f32_mov_dual_group_all_b(_p1, 0xFFFFFFFF, 0, 0, 1, 0, MkWrA(0b10, 0b00, 0b10, 0b00), _a0); \
    _a0 = v_f32_mov_dual_group_all_b((f1), 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0b00, 0b10, 0b00, 0b10), _a0); \
    float64 _a1 = v_f32_mov_dual_group_all_b((f0), 0xFFFFFFFF, 2, 0, 3, 0, MkWrA(0b01, 0b00, 0b01, 0b00), (f0)); \
    _a1 = v_f32_mov_dual_group_all_b(_p0, 0xFFFFFFFF, 0, 2, 0, 3, MkWrA(0b00, 0b01, 0b00, 0b01), _a1); \
    _a1 = v_f32_mov_dual_group_all_b(_p1, 0xFFFFFFFF, 2, 0, 3, 0, MkWrA(0b10, 0b00, 0b10, 0b00), _a1); \
    _a1 = v_f32_mov_dual_group_all_b((f1), 0xFFFFFFFF, 0, 2, 0, 3, MkWrA(0b00, 0b10, 0b00, 0b10), _a1); \
    WH_UNGROUP_EVEN_ODD(_a0, (o0), PAT_GINTER, P4, P8, SEL_A); \
    WH_UNGROUP_EVEN_ODD(_a1, (o1), PAT_GINTER, P4, P8, SEL_A); \
} while (0)
