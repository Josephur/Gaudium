// gdp_gate_gaudi2.c: per-token, per-head gating of NemoChonk Gated DeltaProduct (GDP).
//   g[h] = max(-exp(A_log[h]) * softplus(decay_in[h] + dt_bias[h]), lower_bound)   eg[h] = exp(g[h])
//   beta[h, m] = sigmoid(beta_in[3 * h + m])   for Householder step m = 0, 1, 2
//
// Operands (all shapes runtime; supports any H <= 64, e.g. Nano H=24, Flash H=40):
//   in0 decay_in  bf16 {D0, T}     (D0 >= H: raw w_decay projection, channel h = head h)
//   in1 beta_in   bf16 {D1, T}     (D1 >= 3*H: raw w_beta projection, channel 3*h + m = head h, step m)
//   in2 A_log     f32  {64}        (lanes 0..H-1)
//   in3 dt_bias   f32  {64}        (lanes 0..H-1)
//   in4 slot      i32  {2}         (slot[1] = valid rows in 1..T, or 0 meaning all T rows valid)
//   out0 eg       f32  {64, T}     (lane h < H: eg[t, h]; h >= H or pad row: 1.0f)
//   out1 beta     f32  {64, 3, T}  (lane h < H, dim1 = m: beta[t, h, m]; h >= H or pad row: 0.0f)
// Scalars: T, H, RG (rows per index point), lb_bits (IEEE-754 f32 bits of decay lower_bound; 0xFF800000 = -inf disables clamp).
// Index space: {ceil(T / RG)}.
//
// SFU LUT discipline: Pass 1 runs all beta sigmoids (the tanh table only); Pass 2 runs all decay softplus/exp (v_log_f32 only).
// A part with one valid row (every part of a decode step) runs both in one block; the sigmoid's lookups are its only ones.
// Uses EXPD (Cody-Waite + degree-6 polynomial) and compensated log1p softplus matching gdn_gate_gaudi2.c.
//
// beta: the sigmoid works on the row as converted (entries 2k in one register, 2k + 1 in the other); each step's entries are then
// picked from there into head order with eight shuffles that write only their own lanes. eg is bit-identical arithmetic per row.
// Local memory: 24 pick patterns (6 KiB) next to the compiler's spills; the tanh table leaves 16 KiB to a kernel.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG(a, s0, s1, s2, s3) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define DG(a, g) MOVDG((a), g, g, g, g)

#define EXPD(d_) ({ float64 _d = v_f32_min_b(v_f32_max_b((d_), -87.0f), 88.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })

static inline float64 softplus(float64 x) {
    float64 e = EXPD(-v_f32_abs_b(x));
    float64 u = e + 1.f;
    float64 l = v_log_f32(u) + (e - (u - 1.f));
    float64 sp = v_f32_max_b(x, 0.f) + l;
    return v_f32_sel_grt_f32_b(x, 20.f, x, sp);
}

#define EXPG(g_) ({ float64 _g = (g_); v_f32_sel_less_f32_b(_g, -87.f, 0.f, EXPD(_g)); })

// Convert bfloat128 into two linear float64 vectors: lo = elements 0..63, hi = elements 64..127.
// pat_lin has ((lane >> 1) & 15) encoded in shuffle byte format across all 4 bytes of each lane.
static inline float64 bf16_lo64(float128 f, int64 lane, uchar256 pat_lin) {
    float64 ev = MOVDG(f.v1, 0, 0, 1, 1);
    float64 od = MOVDG(f.v2, 0, 0, 1, 1);
    return v_f32_sel_eq_i32_b(lane & 1, 0, v_f32_shuffle_b(ev, pat_lin, 0, ev), v_f32_shuffle_b(od, pat_lin, 0, od));
}

// v_sigmoid_f32 of both halves of a converted BF16 row in two steps (from gdn_post_wide_gaudi2.c; bit-identical for all 65536
// BF16 inputs). The two halves stay in registers of their own where a double operation would need them side by side first.
static inline float128 pair64(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }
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

// The sigmoids of one converted BF16 row, ready for the picks: every lane's own dual group holds the first (e0, o0) and the second
// (e1, o1) of the two source dual groups its three entries come from. e: entries 2k, o: entries 2k + 1 (k = lane of the source).
struct gate_x { float64 e0, o0, e1, o1; };
static inline gate_x gate_spread(sig2_out s)
{
    gate_x x;
    x.e0 = MOVDG(s.v1, 0, 1, 3, 3); x.o0 = MOVDG(s.v2, 0, 1, 3, 3);
    x.e1 = MOVDG(s.v1, 1, 2, 2, 2); x.o1 = MOVDG(s.v2, 1, 2, 2, 2);
    return x;
}
// The same when 3 * H > 128: entries 128 .. 191 come from the row's second load (lanes 32 .. 63 then take from it).
static inline gate_x gate_spread_wide(sig2_out s, sig2_out w)
{
    gate_x x = gate_spread(s);
    x.e0 = v_f32_mov_dual_group_all_b(w.v1, 0xFFFFFFFF, 0, 0, 0, 0, MkWrA(0, 0, 0, 0b11), x.e0);
    x.o0 = v_f32_mov_dual_group_all_b(w.v2, 0xFFFFFFFF, 0, 0, 0, 0, MkWrA(0, 0, 0, 0b11), x.o0);
    x.e1 = v_f32_mov_dual_group_all_b(w.v1, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), x.e1);
    x.o1 = v_f32_mov_dual_group_all_b(w.v2, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), x.o1);
    return x;
}

#define U8C(x_) ((uchar256)(unsigned char)(x_))
// Lane h takes entry 3h + m. Inside the two source dual groups of its own dual group that entry has the number
// q = 3 * (h & 15) + 16 * ((h >> 4) & 1) + m = 32 * (second dual group) + 16 * (upper group) + 2 * (element) + (odd entry);
// a lane without a head gets 64 on top, which matches no pick. Eight picks (dual group, group, odd) write a lane each: a shuffle
// writes only where the pattern's bit 7 is set, and every byte of one pattern carries the same group bit.
#define GATE_LANES \
    const uchar256 lid8 = read_lane_id_1b_b(); \
    const uchar256 hl = (lid8 >> 2) & 63; \
    const uchar256 il = hl & 15; \
    const uchar256 q0 = il + il + il + (hl & 16) + v_u8_sel_less_u8_b(hl, U8C(H), U8C(0), U8C(64)); \
    const uchar256 q1 = q0 + 1; \
    const uchar256 q2 = q0 + 2;
#define GATE_PATS(m_, q_) \
    const uchar256 w##m_ = (q_) & 0xF1; \
    const uchar256 a##m_ = (((q_) >> 1) & 7) | 0x80; \
    const uchar256 b##m_ = a##m_ | 0x20; \
    const uchar256 p##m_##0 = v_u8_sel_eq_u8_b(w##m_, U8C(0x00), a##m_, U8C(0x00)); \
    const uchar256 p##m_##1 = v_u8_sel_eq_u8_b(w##m_, U8C(0x01), a##m_, U8C(0x00)); \
    const uchar256 p##m_##2 = v_u8_sel_eq_u8_b(w##m_, U8C(0x10), b##m_, U8C(0x20)); \
    const uchar256 p##m_##3 = v_u8_sel_eq_u8_b(w##m_, U8C(0x11), b##m_, U8C(0x20)); \
    const uchar256 p##m_##4 = v_u8_sel_eq_u8_b(w##m_, U8C(0x20), a##m_, U8C(0x00)); \
    const uchar256 p##m_##5 = v_u8_sel_eq_u8_b(w##m_, U8C(0x21), a##m_, U8C(0x00)); \
    const uchar256 p##m_##6 = v_u8_sel_eq_u8_b(w##m_, U8C(0x30), b##m_, U8C(0x20)); \
    const uchar256 p##m_##7 = v_u8_sel_eq_u8_b(w##m_, U8C(0x31), b##m_, U8C(0x20));
// beta of step m in head order; +0 in a lane without a head.
#define GATE_PICK(x_, P) ({ \
    float64 g_ = v_f32_shuffle_b((x_).e0, P(0), 0, zf); \
    g_ = v_f32_shuffle_b((x_).o0, P(1), 0, g_); \
    g_ = v_f32_shuffle_b((x_).e0, P(2), 0, g_); \
    g_ = v_f32_shuffle_b((x_).o0, P(3), 0, g_); \
    g_ = v_f32_shuffle_b((x_).e1, P(4), 0, g_); \
    g_ = v_f32_shuffle_b((x_).o1, P(5), 0, g_); \
    g_ = v_f32_shuffle_b((x_).e1, P(6), 0, g_); \
    g_ = v_f32_shuffle_b((x_).o1, P(7), 0, g_); g_; })

#define GATE_DECAY_SETUP \
    const int64 lane = (int64)read_lane_id_4b_b(); \
    const uchar256 e16 = (read_lane_id_1b_b() >> 3) & 15; \
    const uchar256 pat_lin = ((e16 & 7) | ((e16 >> 3) << 5)) | 0x80; \
    const float64 A = v_f32_ld_tnsr_b(zc, A_log); \
    const float64 dtb = v_f32_ld_tnsr_b(zc, dt_bias); \
    const float64 negA = -EXPD(A); \
    const float lb_s = *(const float*)&lb_bits; \
    const float64 lb = lb_s;
#define GATE_E(fd_) ({ \
    const float64 a_ = bf16_lo64((fd_), lane, pat_lin); \
    const float64 g_ = v_f32_max_b(negA * softplus(a_ + dtb), lb); \
    v_f32_sel_less_i32_b(lane, H, EXPG(g_), 1.f); })

__local__ uchar256 PT[24];             // the pick patterns of the three steps, for the row loops

void main(tensor decay_in, tensor beta_in, tensor A_log, tensor dt_bias, tensor slot,
          tensor eg, tensor beta, int T, int H, int RG, int lb_bits)
{
    const int first = get_index_space_offset()[0] * RG;
    const int behind = first + get_index_space_size()[0] * RG;
    const int end = behind < T ? behind : T;

    const int5 zc = {0, 0, 0, 0, 0};
    const int5 c1 = {1, 0, 0, 0, 0};
    const int nv = s_i32_ld_g(gen_addr(c1, slot));
    const int Te = (nv > 0 && nv < T) ? nv : T;
    const int ve = end < Te ? end : Te;          // the rows first .. ve - 1 are valid
    const bool need_s2 = (3 * H) > 128;
    const float64 zf = 0.f;

    if (ve - first == 1 && !need_s2) {
        // One valid row (every part of a decode step): beta and eg side by side in one block.
        int5 bc = {0, first, 0, 0, 0};
        const float128 fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, beta_in));
        const float128 fd = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, decay_in));
        const sig2_mid mid = sig2_a(fb);
        GATE_DECAY_SETUP
        GATE_LANES
        GATE_PATS(0, q0)
        GATE_PATS(1, q1)
        GATE_PATS(2, q2)
        const gate_x x = gate_spread(sig2_b(fb, mid));
        int5 oc = {0, 0, first, 0, 0};
#define REG0(c_) p0##c_
#define REG1(c_) p1##c_
#define REG2(c_) p2##c_
        v_f32_st_tnsr(oc, beta, GATE_PICK(x, REG0));
        oc[1] = 1; v_f32_st_tnsr(oc, beta, GATE_PICK(x, REG1));
        oc[1] = 2; v_f32_st_tnsr(oc, beta, GATE_PICK(x, REG2));
        v_f32_st_tnsr(bc, eg, GATE_E(fd));
    } else if (ve > first) {
        {
            GATE_LANES
            GATE_PATS(0, q0)
            GATE_PATS(1, q1)
            GATE_PATS(2, q2)
#define PUT(m_) PT[8 * m_] = p##m_##0; PT[8 * m_ + 1] = p##m_##1; PT[8 * m_ + 2] = p##m_##2; PT[8 * m_ + 3] = p##m_##3; \
                PT[8 * m_ + 4] = p##m_##4; PT[8 * m_ + 5] = p##m_##5; PT[8 * m_ + 6] = p##m_##6; PT[8 * m_ + 7] = p##m_##7;
            PUT(0) PUT(1) PUT(2)
        }
#define GET8 \
        const uchar256 l0 = v_u8_ld_l_v_b(pa); pa += 256; const uchar256 l1 = v_u8_ld_l_v_b(pa); pa += 256; \
        const uchar256 l2 = v_u8_ld_l_v_b(pa); pa += 256; const uchar256 l3 = v_u8_ld_l_v_b(pa); pa += 256; \
        const uchar256 l4 = v_u8_ld_l_v_b(pa); pa += 256; const uchar256 l5 = v_u8_ld_l_v_b(pa); pa += 256; \
        const uchar256 l6 = v_u8_ld_l_v_b(pa); pa += 256; const uchar256 l7 = v_u8_ld_l_v_b(pa); pa += 256;
#define LOC(c_) l##c_
        // Pass 1: all beta sigmoids (the sigmoid's table only).
        if (!need_s2) {
            // Three rows are under way in a turn: row i + 2 is loaded and gets the sigmoid's first half, row i + 1 its second half,
            // row i is picked and stored. The two turns before the first row store nothing; behind the last row it is loaded again.
            float128 fn = {zf, zf};
            sig2_mid mn = {zf, zf, zf, zf};
            sig2_out sn = {zf, zf};
#pragma nounroll
            for (int i = first - 2; i < ve; ++i) {
                const bool put = i >= first;
                const gate_x x = gate_spread(sn);
                int5 oc = {0, 0, put ? i : first, 0, 0};
                unsigned pa = (unsigned)&PT[0];
                { GET8 v_f32_st_tnsr(oc, beta, GATE_PICK(x, LOC), 0, put, 0); }
                oc[1] = 1;
                { GET8 v_f32_st_tnsr(oc, beta, GATE_PICK(x, LOC), 0, put, 0); }
                oc[1] = 2;
                { GET8 v_f32_st_tnsr(oc, beta, GATE_PICK(x, LOC), 0, put, 0); }
                sn = sig2_b(fn, mn);
                const int5 ca = {0, i + 2 < ve ? i + 2 : ve - 1, 0, 0, 0};
                fn = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca, beta_in));
                mn = sig2_a(fn);
            }
        } else {
#pragma nounroll
            for (int t = first; t < ve; ++t) {
                int5 ca = {0, t, 0, 0, 0};
                const float128 fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca, beta_in));
                ca[0] = 128;
                const float128 fw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca, beta_in));
                const sig2_mid ma = sig2_a(fa);
                const sig2_mid mw = sig2_a(fw);
                const gate_x xa = gate_spread_wide(sig2_b(fa, ma), sig2_b(fw, mw));
                int5 oa = {0, 0, t, 0, 0};
                unsigned pa = (unsigned)&PT[0];
                for (int m = 0; m < 3; ++m) {
                    GET8
                    v_f32_st_tnsr(oa, beta, GATE_PICK(xa, LOC));
                    oa[1] += 1;
                }
            }
        }
        // Pass 2: all decay softplus + clamp + exp (the logarithm's table only), four rows a turn.
        GATE_DECAY_SETUP
#pragma nounroll
        for (int t = first; t < ve; t += 4) {
            const bool h1 = t + 1 < ve, h2 = t + 2 < ve, h3 = t + 3 < ve;
            const int5 d0 = {0, t, 0, 0, 0};
            const int5 d1 = {0, h1 ? t + 1 : t, 0, 0, 0};
            const int5 d2 = {0, h2 ? t + 2 : t, 0, 0, 0};
            const int5 d3 = {0, h3 ? t + 3 : t, 0, 0, 0};
            const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d0, decay_in));
            const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d1, decay_in));
            const float128 f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d2, decay_in));
            const float128 f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d3, decay_in));
            const float64 e0 = GATE_E(f0);
            const float64 e1 = GATE_E(f1);
            const float64 e2 = GATE_E(f2);
            const float64 e3 = GATE_E(f3);
            v_f32_st_tnsr(d0, eg, e0);
            v_f32_st_tnsr(d1, eg, e1, 0, h1, 0);
            v_f32_st_tnsr(d2, eg, e2, 0, h2, 0);
            v_f32_st_tnsr(d3, eg, e3, 0, h3, 0);
        }
    }

    // The rows behind the valid ones: beta 0, eg 1.
    const float64 one = 1.f;
#pragma nounroll
    for (int t = first > ve ? first : ve; t < end; ++t) {
        const int5 ec = {0, t, 0, 0, 0};
        int5 oc = {0, 0, t, 0, 0};
        v_f32_st_tnsr(ec, eg, one);
        v_f32_st_tnsr(oc, beta, zf);
        oc[1] = 1; v_f32_st_tnsr(oc, beta, zf);
        oc[1] = 2; v_f32_st_tnsr(oc, beta, zf);
    }
}
