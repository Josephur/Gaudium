// Shared pieces of the vision encoder kernels (engine/direct_vit).
// Lane order of a pair of f32 vectors that converts to one bf16 vector: f32 lane i < 64 of the first is bf16 lane 2 i, lane i
// of the second is bf16 lane 2 i + 1.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define LANE_PATTERNS \
    const uchar256 _l16 = (read_lane_id_1b_b() >> 2) & 15; \
    const uchar256 P8 = xor_pat(_l16, 8), P4 = xor_pat(_l16, 4), P2 = xor_pat(_l16, 2), P1 = xor_pat(_l16, 1);
#define REDUCE_ADD(a) ({ float64 _a = (a); \
    _a = _a + MOVDG_ALL(_a, 1, 2, 3, 0, _a) + MOVDG_ALL(_a, 2, 3, 0, 1, _a) + MOVDG_ALL(_a, 3, 0, 1, 2, _a); \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
#define REDUCE_MAX(a) ({ float64 _a = (a); \
    _a = v_f32_max_b(_a, MOVDG_ALL(_a, 1, 2, 3, 0, _a)); _a = v_f32_max_b(_a, MOVDG_ALL(_a, 2, 3, 0, 1, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
// e^d for d <= 0 (Cody-Waite reduction, degree-6 polynomial, no lookup table)
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
// 1 / a with one Newton step on the table reciprocal
#define RECIP(a_) ({ float64 _a = (a_); float64 _q = v_reciprocal_f32(_a); _q + _q * (1.0f - _a * _q); })
// 1 / sqrt(a) with one Newton step on the table's reciprocal root
#define RSQRT(a_) ({ float64 _a = (a_); float64 _q = v_rsqrt_f32(_a); _q * (1.5f - 0.5f * _a * _q * _q); })
