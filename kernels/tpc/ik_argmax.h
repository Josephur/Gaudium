// Shared greedy scan. READ_BLOCK(j) supplies 128 logits as even and odd f32 lanes.
#include "ik_common.h"
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MIN64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_min_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_min_b(_a, _r); \
    _a = v_f32_min_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_min_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_min_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_min_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })

#define IK_UPDATE(a, j) do { \
    const int64 e1 = v_i32_and_b(*(const int64*)&a.v1, EXP_MASK); \
    const int64 e2 = v_i32_and_b(*(const int64*)&a.v2, EXP_MASK); \
    exp_max = v_i32_max_b(exp_max, v_i32_max_b(e1, e2)); \
    const float64 jf = (float)j; \
    j1 = v_f32_sel_grt_f32_b(a.v1, b1, jf, j1); b1 = v_f32_sel_grt_f32_b(a.v1, b1, a.v1, b1); \
    j2 = v_f32_sel_grt_f32_b(a.v2, b2, jf, j2); b2 = v_f32_sel_grt_f32_b(a.v2, b2, a.v2, b2); \
} while (0)

// Mask only the last partial block before testing exponents. Padded NaNs do not reject a token.
#define IK_ARGMAX(V) ({ \
    const int64 lane = (int64)read_lane_id_4b_b(); \
    const float64 lane2 = v_convert_i32_to_f32_b(lane, SW_RHNE) * 2.0f; \
    const int rem = V % 128; \
    const float64 NEGV = -3.4e38f, BIG = 1.0e9f; \
    const int64 EXP_MASK = 0x7F800000; \
    float64 b1 = NEGV, b2 = NEGV, j1 = 0.f, j2 = 0.f; \
    int64 exp_max = 0; \
    _Pragma("unroll 4") \
    for (int j = 0; j < V / 128; ++j) { \
        const float128 a = READ_BLOCK(j); \
        IK_UPDATE(a, j); \
    } \
    if (rem) { \
        const int j = V / 128; \
        float128 a = READ_BLOCK(j); \
        a.v1 = v_f32_sel_less_i32_b(lane, (rem + 1) / 2, a.v1, NEGV); \
        a.v2 = v_f32_sel_less_i32_b(lane, rem / 2, a.v2, NEGV); \
        IK_UPDATE(a, j); \
    } \
    const float64 m = REDUCE_MAX64(v_f32_max_b(b1, b2), P8, P4, P2, P1); \
    const float64 i1 = v_f32_sel_eq_f32_b(b1, m, j1 * 128.0f + lane2, BIG); \
    const float64 i2 = v_f32_sel_eq_f32_b(b2, m, j2 * 128.0f + lane2 + 1.0f, BIG); \
    const float64 best = REDUCE_MIN64(v_f32_min_b(i1, i2), P8, P4, P2, P1); \
    const int64 emax = REDUCE_MAX_I(exp_max, P8, P4, P2, P1); \
    const float64 out = v_f32_sel_eq_i32_b(emax, EXP_MASK, 0.0f, best); \
    v_convert_f32_to_i32_b(out, SW_RHNE, 0, 1, 0); \
})
