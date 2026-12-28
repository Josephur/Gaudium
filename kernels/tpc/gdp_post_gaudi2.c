// gdp_post_gaudi2.c: Mamba2 gated RMSNorm (gate BEFORE norm) with per-head weights for NemoChonk GDP.
//   u[h] = o[h] * silu(z[h])                    (64 channels per head, DV = 64)
//   core[h] = (u[h] / sqrt(mean(u[h]^2) + eps)) * norm_w[h]
//
// Operands (runtime H even, <= 64):
//   in0 o       f32  {64, H, T}        (lane order from gdp_prep/gdp_grid: even 0,2..62 in DG 0..1, odd 1,3..63 in DG 2..3)
//   in1 z       bf16 {z_stride, T}     (linear BF16; head h at channel z_base + 64 * h)
//   in2 norm_w  bf16 {64 * H}          (linear BF16 checkpoint weight o_norm.weight, zero host reordering!)
//   out0 core   bf16 {64 * H, T}       (linear BF16 output for wo GEMM)
// Scalars: T, z_base, eps_bits (IEEE-754 f32 bits of norm_eps, e.g. 1e-5f = 0x3727C5AC).
// Index space: 2D {H / 2, ceil(T / 16)} (full 24-TPC occupancy on both Nano and Flash for wide T).
//
// A tile of the index space holds up to 16 rows t of one pair of heads, and both heads go through every operation together, in the
// lane order of the converted BF16 (even channels of both heads in one vector, odd in the other). Only the 64 squares of a head are
// put in the head's own lane order, for REDUCE64: its sum differs by dual group, and each channel takes the sum of the dual group it
// has in that order.
//   Pass 1, one row a turn, in three parts that each take about as long as a turn: A is the first half of the sigmoid of z (the only
//   SFU table of the pass), B its second half, u = o silu(z) into local memory (8 KiB, under the 16 KiB a kernel with an SFU table
//   may use) and u^2, C the sums of the squares into lane r of one vector per head. A turn runs A for the row after its own, B for
//   its own and C for the row before, so three rows are under way at once. The row after a tile's last is the first row of the
//   next tile, and the first row of all has its A beside the setup. (After the last tile A runs once more on that tile, unused:
//   the tiles are one loop without a branch for it.)
//   Pass 2 takes the two reciprocal square roots for all rows of the tile at once, then scales and stores linear BF16, four rows
//   at a time.
// A tile of one row (a decode step) is one chain without the lanes by row and without local memory.
// The sums stay single adds: a double add takes 6 cycles to its result and a single one 4, and both passes wait for results.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
// REDUCE64(a): a = a + (a turned by one dual group), a = a + (a turned by two), then a = a + (a with lanes l ^ 8, 4, 2, 1 of each
// dual group). Every lane of a dual group then has one sum of the 64 lanes, in an order that depends on the dual group.

// REDUCE64 without a copy of its argument: a full move or shuffle needs no income.
#define SPREAD_DG(a, s0, s1, s2, s3) ({ float64 any_; v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, any_); })
#define SPREAD_IN(a, pat) ({ float64 any_; v_f32_shuffle_b((a), pat, 0, any_); })
#define SUM64(a) ({ float64 a_ = (a); \
    a_ = a_ + SPREAD_DG(a_, 1, 2, 3, 0); a_ = a_ + SPREAD_DG(a_, 2, 3, 0, 1); \
    a_ = a_ + SPREAD_IN(a_, P8); a_ = a_ + SPREAD_IN(a_, P4); a_ = a_ + SPREAD_IN(a_, P2); a_ = a_ + SPREAD_IN(a_, P1); a_; })

static inline float128 pair64(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }

// Split 128-ch (even in v1, odd in v2) into two 64-ch head vectors matching gdp_prep/gdp_grid lane order.
static inline float64 hpair_lo(float128 f) {
    return v_f32_mov_dual_group_all_b(f.v2, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), f.v1);
}
static inline float64 hpair_hi(float128 f) {
    return v_f32_mov_dual_group_all_b(f.v1, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), f.v2);
}

// Inverse: two 64-ch head vectors back into (even, odd), the order v_convert_f32_to_bf16_all_b turns into linear BF16.
static inline float128 hpack(float64 h0, float64 h1) {
    float128 out;
    out.v1 = v_f32_mov_dual_group_all_b(h1, 0xFFFFFFFF, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), h0);
    out.v2 = v_f32_mov_dual_group_all_b(h0, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), h1);
    return out;
}

// v_sigmoid_f32 of both heads in two halves (from gdn_post_wide_gaudi2.c; bit-identical for all 65536 BF16 inputs). The values of
// the two heads stay in registers of their own where a double operation would need them moved side by side first.
struct sig2_mid { float64 ax1, ax2, r1, r2; };
struct sig2_out { float64 v1, v2; };
static inline sig2_mid sig2_a(float128 in)
{
    const float64 h05 = 0.5f;
    const float128 x = v_f32_mul_x2_b(in, h05, h05);
    const float64 ax1 = v_f32_abs_b(x.v1, 0, 0, 1, 0), ax2 = v_f32_abs_b(x.v2, 0, 0, 1, 0);
    const uint64_float64_pair_t t1 = v_f32_get_lut_entry_and_interval_start_b(ax1, 17, e_func_variant_tanh << 13,
                                                                              (uint64_float64_pair_t){0}, 1, 0);
    const uint64_float64_pair_t t2 = v_f32_get_lut_entry_and_interval_start_b(ax2, 17, e_func_variant_tanh << 13,
                                                                              (uint64_float64_pair_t){0}, 1, 0);
    const float128 val = v_f32_sub_x2_b(pair64(ax1, ax2), t1.v2, t2.v2);
    const float64 c0a = v_f32_lookup_1c(t1.v1, e_fp32_tanh, SW_BV32, 0, 1, 0);
    const float64 c0b = v_f32_lookup_1c(t2.v1, e_fp32_tanh, SW_BV32, 0, 1, 0);
    const float64_pair_t c12a = v_f32_lookup_2c(t1.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64_pair_t c12b = v_f32_lookup_2c(t2.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64 ra = v_f32_mac_b(c12a.v2, val.v1, c12a.v1, 0, 1, 0);
    const float64 rb = v_f32_mac_b(c12b.v2, val.v2, c12b.v1, 0, 1, 0);
    sig2_mid out;
    out.r1 = v_f32_mac_b(ra, val.v1, c0a, 0, 1, 0);
    out.r2 = v_f32_mac_b(rb, val.v2, c0b, 0, 1, 0);
    out.ax1 = ax1; out.ax2 = ax2;
    return out;
}
static inline float64 tanh_tail(float64 r, float64 ax, float64 sign_src)
{
    r = v_f32_sel_geq_f32_b(ax, 8.0f, 0.999999881f, r, 0, 0, 1, 0);
    r = v_f32_sel_geq_f32_b(ax, 9.0f, 1.0f, r, 0, 0, 1, 0);
    r = v_f32_form_fp_num_b(r, sign_src, r, 0x0, 0, 1, 0);
    const uint64 nan_bits = 0x7fffffff;
    return v_f32_sel_grt_u32_b(*((uint64*)&ax), 0x7f800000, *((float64*)&nan_bits), r, 0, 0, 1, 0);
}
static inline sig2_out sig2_b(float128 in, sig2_mid m)
{
    const float64 h05 = 0.5f;
    float64 r1 = v_f32_sel_less_f32_b(m.ax1, 1.0f, m.r1 * m.ax1, m.r1, 0, 0, 1, 0);
    float64 r2 = v_f32_sel_less_f32_b(m.ax2, 1.0f, m.r2 * m.ax2, m.r2, 0, 0, 1, 0);
    r1 = tanh_tail(r1, m.ax1, in.v1);
    r2 = tanh_tail(r2, m.ax2, in.v2);
    sig2_out out;
    out.v1 = v_f32_mac_b(r1, h05, h05, 0, 1, 0);
    out.v2 = v_f32_mac_b(r2, h05, h05, 0, 1, 0);
    return out;
}

__local__ float64 U[32]; // 16 rows of u, a row's two vectors side by side = 8 KiB (well within 16 KiB SFU VLM limit)

// Row t_ of the tile in three parts. f_ is z, u_ = o silu(z), sq0_ and sq1_ = u^2 of the two heads in the head's lane order.
#define PART_A0(iz_, f_, m_) { f_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iz_, z)); m_ = sig2_a(f_); }
#define PART_A(t_, f_, m_) { iz[1] = (t_); PART_A0(iz, f_, m_) }
#define PART_B(t_, f_, m_, u_, sq0_, sq1_) { \
    const sig2_out sg_ = sig2_b(f_, m_); \
    const float128 sil_ = v_f32_mul_x2_b(f_, sg_.v1, sg_.v2); \
    io0[2] = (t_); io1[2] = (t_); \
    const float64 o0_ = v_f32_ld_tnsr_b(io0, o), o1_ = v_f32_ld_tnsr_b(io1, o); \
    const float128 of_ = hpack(o0_, o1_); \
    u_ = v_f32_mul_x2_b(sil_, of_.v1, of_.v2); \
    const float128 s_ = v_f32_mul_x2_b(u_, u_.v1, u_.v2); \
    sq0_ = hpair_lo(s_); sq1_ = hpair_hi(s_); }
#define PART_C(r_, sq0_, sq1_) { \
    const float64 q0_ = SUM64(sq0_), q1_ = SUM64(sq1_); \
    ss0_all = v_f32_sel_eq_u32_b(lid16, (unsigned)(r_), q0_, ss0_all); \
    ss1_all = v_f32_sel_eq_u32_b(lid16, (unsigned)(r_), q1_, ss1_all); }
// Pass 2 of a row in parts, with its values in the variables of set n. cf has 1 / rms by row, in the lanes of the channels; pb_
// is the shuffle pattern of the first row of the four, up is where its u is.
#define ROW_LOAD(k_, n) const uchar256 pl_##n = (uchar256)(unsigned char)(pb_ + (k_)); \
    const float128 pu_##n = pair64(v_f32_ld_l_v_b(up), v_f32_ld_l_v_b(up + 256)); up += 512;
#define ROW_INV(n) const float64 pi0_##n = SPREAD_IN(cf.v1, pl_##n), pi1_##n = SPREAD_IN(cf.v2, pl_##n);
#define ROW_SCALE(n) const float128 pn_##n = v_f32_mul_x2_b(pu_##n, pi0_##n, pi1_##n); \
    const float128 ps_##n = v_f32_mul_x2_b(pn_##n, wf.v1, wf.v2);
#define ROW_STORE(n) v_bf16_st_tnsr(ic, core, v_convert_f32_to_bf16_all_b(ps_##n)); ic[1] += 1;
// the pattern that takes lane r of each dual group into its every lane
#define ROW_PATTERN(r_) (0x80u | ((unsigned)(r_) & 7u) | (((unsigned)(r_) & 8u) << 2))

void main(tensor o, tensor z, tensor norm_w, tensor core, int T, int z_base, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int hp = idx[0], tg = idx[1];
    const int hp_end = idx[0] + isz[0], tg_end = idx[1] + isz[1];
    // A of the first row: nothing below is needed before it ends
    float128 cur_f;
    sig2_mid cur_m;
    {
        const int5 first = {z_base + 128 * hp, 16 * tg, 0, 0, 0};
        PART_A0(first, cur_f, cur_m)
    }
    // A shuffle that takes lane l ^ s of each dual group into lane l: the pattern that takes every lane into itself, with the bits
    // of s where a pattern has the lane number (bits 0..2, and bit 3 of the lane in bit 5).
    const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15;
    const uchar256 same = ((l16 & 7) | ((l16 >> 3) << 5)) | 0x80;
    const uchar256 P8 = same ^ (unsigned char)0x20, P4 = same ^ (unsigned char)4, P2 = same ^ (unsigned char)2;
    const uchar256 P1 = same ^ (unsigned char)1;
    const uint64 lid16 = read_lane_id_4b_b() & 15u;
    const float eps = *(const float*)&eps_bits;
    const float inv_n = 1.0f / 64.0f;
    const float64 zero = 0.f;

    // The tiles of the index space, pairs of heads outside, as one loop. NEXT_TILE has the tile after this one, or this one again.
#define NEXT_TILE \
        int hp_next = hp, tg_next = tg + 1; \
        if (tg_next == tg_end) { tg_next = idx[1]; hp_next = hp + 1; } \
        last = hp_next == hp_end; \
        if (last) { hp_next = hp; tg_next = tg; } \
        const int z0 = z_base + 128 * hp, z0_next = z_base + 128 * hp_next; \
        int5 io0 = {0, 2 * hp, 0, 0, 0}, io1 = {0, 2 * hp + 1, 0, 0, 0}, ic = {128 * hp, tb, 0, 0, 0}; \
        const int5 iw = {128 * hp, 0, 0, 0, 0};
    int last;
#pragma nounroll
    do {
        const int tb = 16 * tg;
        float128 after_f;
        sig2_mid after_m;
        if (T - tb == 1) {
            float128 u;
            float64 sq0, sq1;
            NEXT_TILE
            PART_B(tb, cur_f, cur_m, u, sq0, sq1)
            {
                const int5 after = {z0_next, 16 * tg_next, 0, 0, 0};
                PART_A0(after, after_f, after_m)
            }
            // every lane of a dual group has its sum
            const float128 cf = hpack(v_rsqrt_f32(SUM64(sq0) * inv_n + eps), v_rsqrt_f32(SUM64(sq1) * inv_n + eps));
            const float128 nu = v_f32_mul_x2_b(u, cf.v1, cf.v2);
            const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iw, norm_w));
            v_bf16_st_tnsr(ic, core, v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(nu, wf.v1, wf.v2)));
            hp = hp_next; tg = tg_next;
        } else {
            const int n = (tb + 16 < T) ? 16 : T - tb;
            NEXT_TILE
            // Pass 1
            float64 ss0_all = zero, ss1_all = zero;
            float64 sq0_before = zero, sq1_before = zero;       // the row before row 0 is in no lane
            int5 iz = {z0, tb, 0, 0, 0};
            {
                int r = 0;
#pragma nounroll
                do {
                    float128 next_f, u;
                    float64 sq0, sq1;
                    sig2_mid next_m;
                    const int more = r < n - 1;
                    iz[0] = more ? z0 : z0_next; iz[1] = more ? tb + r + 1 : 16 * tg_next;
                    PART_A0(iz, next_f, next_m)
                    PART_B(tb + r, cur_f, cur_m, u, sq0, sq1)
                    U[2 * r] = u.v1; U[2 * r + 1] = u.v2;
                    PART_C(r - 1, sq0_before, sq1_before)
                    cur_f = next_f; cur_m = next_m; sq0_before = sq0; sq1_before = sq1;
                } while (++r < n);
            }
            PART_C(n - 1, sq0_before, sq1_before)
            after_f = cur_f; after_m = cur_m;
            // Pass 2
            const float128 cf = hpack(v_rsqrt_f32(ss0_all * inv_n + eps), v_rsqrt_f32(ss1_all * inv_n + eps));
            const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iw, norm_w));
            unsigned up = (unsigned)&U[0];
            int r = 0;
#pragma nounroll
            for (; r + 4 <= n; r += 4) {
                const unsigned pb_ = ROW_PATTERN(r);
                ROW_LOAD(0, a) ROW_LOAD(1, b) ROW_LOAD(2, c) ROW_LOAD(3, d)
                ROW_INV(a) ROW_INV(b) ROW_INV(c) ROW_INV(d)
                ROW_SCALE(a) ROW_SCALE(b) ROW_SCALE(c) ROW_SCALE(d)
                ROW_STORE(a) ROW_STORE(b) ROW_STORE(c) ROW_STORE(d)
            }
#pragma nounroll
            for (; r < n; ++r) {
                const unsigned pb_ = ROW_PATTERN(r);
                ROW_LOAD(0, a) ROW_INV(a) ROW_SCALE(a) ROW_STORE(a)
            }
            hp = hp_next; tg = tg_next;
        }
        cur_f = after_f; cur_m = after_m;
    } while (!last);
}
