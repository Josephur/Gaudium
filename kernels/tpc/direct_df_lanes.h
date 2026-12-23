// Direct DFlash2 drafter: lane order between a BF16 block and its FP32 lanes.
//
// The all-lane FP32 <-> BF16 conversions pair FP32 lane k of their first
// vector with BF16 lane 2k and lane k of their second vector with BF16 lane
// 2k + 1. A tensor is in element order, so a kernel that converts must
// interleave or part 32-bit lanes. A dual group holds 16 of them in two
// groups of 8.
//
// Only two kinds of lane move are used: whole groups, and a shuffle whose
// source is the lane number xor a constant. Each destination group of such a
// pattern names one source group, so its result does not depend on which
// pattern byte supplies the group bit. An interleave is three exchanges of
// that kind, each applied to a fixed set of lanes.
typedef struct {
    uchar256 by8, by12, by6, by3;  // shuffle patterns: source lane = lane ^ n
    int64 at12, at6, at3;          // all ones in the lanes an exchange applies to
} df_lanes;

#define DF_MOVE(a, s0, s1, s2, s3, w0, w1, w2, w3, income) \
    v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, MkWrA(w0, w1, w2, w3), (income))

static inline uchar256 df_xor_pattern(uchar256 lane, int n)
{
    // Shuffle source: bits 0-2 element, bit 5 group, bit 7 enable.
    const uchar256 src = lane ^ (unsigned char)n;
    return (src & 7) | ((src >> 3) << 5) | 0x80;
}

static inline df_lanes df_lanes_init()
{
    df_lanes t;
    const uchar256 lane8 = (read_lane_id_1b_b() >> 2) & 15;  // the 32-bit lane in its dual group, in each byte
    const uint64 id = read_lane_id_4b_b();
    const int64 lane = *(const int64 *)&id & 15;
    t.by8 = df_xor_pattern(lane8, 8);
    t.by12 = df_xor_pattern(lane8, 12);
    t.by6 = df_xor_pattern(lane8, 6);
    t.by3 = df_xor_pattern(lane8, 3);
    t.at12 = 0 - (((lane + 4) >> 3) & 1);  // lanes 4..11
    t.at6 = 0 - (((lane + 2) >> 2) & 1);   // lanes 2..5 and 10..13
    t.at3 = 0 - (((lane + 1) >> 1) & 1);   // lanes 1, 2, 5, 6, 9, 10, 13, 14
    return t;
}

// The two groups of every dual group change places.
static inline int64 df_swap(int64 a, const df_lanes t) { return v_i32_shuffle_b(a, t.by8, 0, a); }

static inline int64 df_exchange(int64 a, uchar256 by, int64 at)
{
    return a ^ ((a ^ v_i32_shuffle_b(a, by, 0, a)) & at);
}

// [l0 .. l7, u0 .. u7] -> [l0, u0, l1, u1, ..., l7, u7] in every dual group.
static inline int64 df_weave(int64 a, const df_lanes t)
{
    a = df_exchange(a, t.by12, t.at12);
    a = df_exchange(a, t.by6, t.at6);
    return df_exchange(a, t.by3, t.at3);
}

// The inverse: the even lanes of a dual group to its lower group, the odd
// lanes to its upper group.
static inline int64 df_part(int64 a, const df_lanes t)
{
    a = df_exchange(a, t.by3, t.at3);
    a = df_exchange(a, t.by6, t.at6);
    return df_exchange(a, t.by12, t.at12);
}

// The lanes of `parted` (a) and of the same with its groups swapped (b) that
// the conversion pairs with the even (lower = 0b01, upper = 0b10) or the odd
// BF16 lanes: 32 lanes of the first 64 elements, then 32 of the second 64.
#define DF_FOLD_HALF(a0, b0, a1, b1, wa, wb)                         \
    ({                                                               \
        int64 z_ = DF_MOVE(a0, 0, 2, 0, 0, wa, wa, 0b00, 0b00, a0);  \
        z_ = DF_MOVE(b0, 1, 3, 0, 0, wb, wb, 0b00, 0b00, z_);        \
        z_ = DF_MOVE(a1, 0, 0, 0, 2, 0b00, 0b00, wa, wa, z_);        \
        DF_MOVE(b1, 0, 0, 1, 3, 0b00, 0b00, wb, wb, z_);             \
    })
