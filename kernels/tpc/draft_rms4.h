// Four head rows share one reciprocal square root. REDUCE64 broadcasts each
// sum over a dual group, so every fourth lane can carry a different row.
// The final group reads its last real row again and stores only valid rows.
#define DRAFT_RMS4(rows, scales, start, count, load) do { \
    const int64 _slot = (int64)read_lane_id_4b_b() & 3; \
    float64 _packed = 0.0f; \
    _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) { \
        const int _row = start + _j < count ? start + _j : count - 1; \
        const float128 _x = load(_row); \
        rows[_j] = _x; \
        const float64 _ss = REDUCE64(_x.v1 * _x.v1 + _x.v2 * _x.v2, P8, P4, P2, P1); \
        _packed = v_f32_sel_eq_i32_b(_slot, _j, _ss, _packed); \
    } \
    scales = v_rsqrt_f32(_packed * (1.0f / 128.0f) + eps); \
} while (0)
#define DRAFT_SCALE(scales, j) v_f32_shuffle_b(scales, (uchar256)(0x80 | (j)), 0, scales)
