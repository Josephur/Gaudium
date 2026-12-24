// The sum of a row's exponentials that does not depend on their order, for the rows whose attention does not depend on where its positions
// lie (gaudium_qsa_gather -DGROUPS, gaudium_qsa_flat_softmax). Every term, 0 .. 1, is rounded once to a multiple of 2^-20 and the
// multiples are added as integers: at most 4 * 512 + 3 positions count, so the sum stays below 2^32 and no order can change it.
//  ESUM(a, e): adds the terms e to the integer lanes a (the bits of 8 + e are 0x41000000 + e * 2^20)
//  ESUM_END(a, n, ..): the f32 sum of all 64 lanes after n such steps, in every lane
//  SLOT_END(p, G): the slots of a copied row at p that can hold a position, in whole softmax steps of 384: its groups lie in the first
//      (p >> 7) + 1 pages of 128. The copy says which of these hold none (K = NaN) and writes no key behind them, the softmax reads no
//      score there. G is a multiple of 384.
#define SLOT_END(p_, G_) ({ const int _e = 384 * (((p_) >> 7) / 3 + 1); _e < (G_) ? _e : (G_); })
#define ESUM(a_, e_) { float64 _t = v_f32_add_b((e_), 8.0f); (a_) = v_i32_add_b((a_), *(int64*)&_t); }
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define ESUM_END(a_, n_, P8, P4, P2, P1) ({ int64 _a = (a_); \
    _a = v_i32_add_b(_a, MOVDG_ALLI(_a, 1, 2, 3, 0)); _a = v_i32_add_b(_a, MOVDG_ALLI(_a, 2, 3, 0, 1)); \
    _a = v_i32_add_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_add_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_add_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_add_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); \
    const unsigned _off = (unsigned)(n_) * 64u * 0x41000000u; \
    uint64 _u = v_u32_sub_b(*(uint64*)&_a, _off); \
    int64 _hi = (int64)v_u32_shr_b(_u, 12), _lo = (int64)v_u32_and_b(_u, 4095); \
    v_f32_mac_b(v_convert_i32_to_f32_b(_hi, SW_RHNE), 0.00390625f, v_f32_mul_b(v_convert_i32_to_f32_b(_lo, SW_RHNE), 9.5367431640625e-07f), 0, 1, 0); })
