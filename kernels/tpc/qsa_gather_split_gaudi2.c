// Split K / V gathered sparse attention copy for QSA prompt blocks in SRAM.
//
// Splits gaudium_qsa_gather (-DWIDE_ROWS) into two half-passes so a tile of B=8 query rows
// overlaps K-gather with the previous tile's PV product and V-gather with the current tile's
// QK product inside 48 MiB SRAM (one kg + one vg + one q2 + one sel_idx, plus double-buffered P):
//   -DGATHER_K (qsa_gatherk_gaudi2.o): finds the slice's starting group in ranks via a 4-way
//       parallel search (0 loads for slice 0; <= 2 HBM round-trips for slices 1..2 up to 256K),
//       prefetches only the active slice's qbm groups up front, scans qbm in 8-register batches
//       with zero SLM spills, writes selected block indices to SRAM sel_idx {192, NS, B}, and
//       copies q2 + kg.
//   -DGATHER_V (qsa_gatherv_gaudi2.o, + -DV8 qsa_gathervv8_gaudi2.o): reads sel_idx from SRAM
//       in 8-word batches and copies VPERM'd vg rows into SRAM.
//
// Produces bit-identical q2, kg, and vg to gaudium_qsa_gather -DWIDE_ROWS (and -DV8) for all
// dense (nb <= nblk) and sparse (nb > nblk) rows, tails, and pad slots.

#define ONCE _Pragma("clang loop unroll(disable)")
#define OUT_BT(g, t) (2 * (t) + (g))
#define VPERM(j) (((j) & ~127) + ((((j) & 127) < 64) ? 2 * ((j) & 127) : 2 * (((j) & 127) - 64) + 1))

#ifdef GATHER_K

// Copy one KV head (4 consecutive rows = 8 BF16 vectors = 2 KiB) at a time so all 8 HBM loads
// stay live in VRFs without spilling or serializing onto a single VRF.
#define EMIT_K_HEAD(g_, pin_, bat_, d_) do { \
        int5 _a = {0, (pin_), (bat_), 0, 0}; \
        const bfloat128 _k0 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; const bfloat128 _k1 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = (pin_) + 1; \
        const bfloat128 _k2 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; const bfloat128 _k3 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = (pin_) + 2; \
        const bfloat128 _k4 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; const bfloat128 _k5 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = (pin_) + 3; \
        const bfloat128 _k6 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; const bfloat128 _k7 = v_bf16_ld_tnsr_b(_a, kcache); \
        int5 _o = {0, (d_), OUT_BT((g_), t), 0, 0}; \
        v_bf16_st_tnsr(_o, kg, _k0); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k1); _o[0] = 0; _o[1] += 1; \
        v_bf16_st_tnsr(_o, kg, _k2); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k3); _o[0] = 0; _o[1] += 1; \
        v_bf16_st_tnsr(_o, kg, _k4); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k5); _o[0] = 0; _o[1] += 1; \
        v_bf16_st_tnsr(_o, kg, _k6); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k7); \
    } while (0)

#define EMIT_K(b_, r_) do { \
        const int _q = 4 * (b_), _ch = _q >> lc, _pin = _q - (_ch << lc), _d = 4 * (r_); \
        const int _bat0 = _ch * 2; \
        EMIT_K_HEAD(0, _pin, _bat0, _d); \
        EMIT_K_HEAD(1, _pin, _bat0 + 1, _d); \
    } while (0)

#define ZSLOT_K(j_) do { \
        const int _j = (j_); \
        for (int _g = 0; _g < 2; ++_g) { \
            int5 _o = {0, _j, OUT_BT(_g, t), 0, 0}; \
            v_bf16_st_tnsr(_o, kg, zb); _o[0] = 128; v_bf16_st_tnsr(_o, kg, zb); \
        } \
    } while (0)

void main(tensor qb, tensor kcache, tensor qbm, tensor ranks, tensor cursor,
          tensor q2, tensor kg, tensor sel_idx,
          int T_qb, int B, int coff, int nblk, int NS, int lc)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int GQ = get_dim_size(q2, 1), G = get_dim_size(kg, 1);
    const int RS = (nblk + 1 + NS - 1) / NS;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const bfloat128 zb = 0;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t, nb = (p + 1) >> 2, ntail = p + 1 - 4 * nb;
        const int nsel = nb < nblk ? nb : nblk;
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS, r1 = (r0 + RS) < (nblk + 1) ? (r0 + RS) : (nblk + 1);
            if (r0 >= r1) continue;

            if (s == 0) {
                ONCE for (int g = 0; g < 2; ++g) ONCE for (int h = 0; h < GQ; ++h) {
                    int5 a = {0, h * T_qb + coff + t, g, 0, 0}, o = {0, h, OUT_BT(g, t), 0, 0};
                    bfloat128 x0 = v_bf16_ld_tnsr_b(a, qb); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, qb);
                    v_bf16_st_tnsr(o, q2, x0); o[0] = 128; v_bf16_st_tnsr(o, q2, x1);
                }
            }

            const int re = r1 < nsel ? r1 : nsel;
            if (r0 < re) {
                if (nb <= nblk) {
                    ONCE for (int r = r0; r < re; ++r) {
                        int5 sc = {r - r0, s, t, 0, 0};
                        s_i32_st_g(gen_addr(sc, sel_idx), r);
                        EMIT_K(r, r);
                    }
                } else {
                    const int ngs = (nb + 2047) >> 11;
                    // Find the first group g_start whose cumulative rank <= r0 < rank(g_start + 1).
                    // Slice 0 (r0 == 0) starts at group 0 with zero ranks loads; slices 1..2 use a
                    // 4-way parallel search in scalar registers (<= 2 HBM round-trips up to 256K).
                    int g_start = 0, cnt = 0;
                    if (r0 > 0 && ngs > 1) {
                        int lo = 0, hi = ngs, lo_cnt = 0;
                        ONCE while (hi - lo > 4) {
                            const int span = hi - lo;
                            const int m1 = lo + (span >> 2);
                            const int m2 = lo + (span >> 1);
                            const int m3 = lo + ((span * 3) >> 2);
                            int5 a1 = {0, m1, t, 0, 0}, a2 = {0, m2, t, 0, 0}, a3 = {0, m3, t, 0, 0};
                            const int c1 = (int)(s_u32_ld_g(gen_addr(a1, ranks)) & 0xFFFFu);
                            const int c2 = (int)(s_u32_ld_g(gen_addr(a2, ranks)) & 0xFFFFu);
                            const int c3 = (int)(s_u32_ld_g(gen_addr(a3, ranks)) & 0xFFFFu);
                            if (c3 <= r0) { lo = m3; lo_cnt = c3; }
                            else if (c2 <= r0) { lo = m2; hi = m3; lo_cnt = c2; }
                            else if (c1 <= r0) { lo = m1; hi = m2; lo_cnt = c1; }
                            else { hi = m1; }
                        }
                        if (hi - lo > 1) {
                            const int g1 = lo + 1 < hi ? lo + 1 : lo;
                            const int g2 = lo + 2 < hi ? lo + 2 : lo;
                            const int g3 = lo + 3 < hi ? lo + 3 : lo;
                            int5 a1 = {0, g1, t, 0, 0}, a2 = {0, g2, t, 0, 0}, a3 = {0, g3, t, 0, 0};
                            const int c1 = (int)(s_u32_ld_g(gen_addr(a1, ranks)) & 0xFFFFu);
                            const int c2 = (int)(s_u32_ld_g(gen_addr(a2, ranks)) & 0xFFFFu);
                            const int c3 = (int)(s_u32_ld_g(gen_addr(a3, ranks)) & 0xFFFFu);
                            if (lo + 3 < hi && c3 <= r0) { lo = lo + 3; lo_cnt = c3; }
                            else if (lo + 2 < hi && c2 <= r0) { lo = lo + 2; lo_cnt = c2; }
                            else if (lo + 1 < hi && c1 <= r0) { lo = lo + 1; lo_cnt = c1; }
                        }
                        g_start = lo;
                        cnt = lo_cnt;
                    }

                    // Prefetch up to 12 groups of qbm starting at g_start (covers the entire slice
                    // on 32K..256K with 3x less qbm traffic than full-context scans), then keep a
                    // rolling prefetch ahead if a slice spans more than 12 groups.
                    const int pf_init = (g_start + 12) < ngs ? (g_start + 12) : ngs;
                    for (int pg = g_start; pg < pf_init; ++pg) {
                        int5 pc0 = {0, pg, t, 0, 0};
                        prefetch((__global__ void*)gen_addr(pc0, qbm));
                        pc0[0] = 32;
                        prefetch((__global__ void*)gen_addr(pc0, qbm));
                    }

                    ONCE for (int g = g_start; g < ngs && cnt < re; ++g) {
                        if (g + 12 < ngs) {
                            int5 pc0 = {0, g + 12, t, 0, 0};
                            prefetch((__global__ void*)gen_addr(pc0, qbm));
                            pc0[0] = 32;
                            prefetch((__global__ void*)gen_addr(pc0, qbm));
                        }
                        // Scan 8 words at a time: issue all 8 loads before popcount, single EMIT_K body (< 20 KiB .text).
                        ONCE for (int ib = 0; ib < 32 && cnt < re; ib += 4) {
                            unsigned w[8];
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                int5 wa = {ib + u, g, t, 0, 0}, wb = {32 + ib + u, g, t, 0, 0};
                                w[2 * u]     = s_u32_ld_g(gen_addr(wa, qbm));
                                w[2 * u + 1] = s_u32_ld_g(gen_addr(wb, qbm));
                            }
                            int pcs = 0;
#pragma unroll
                            for (int u = 0; u < 8; ++u) pcs += (int)s_u32_popcnt(w[u], SW_COUNT_ONES);
                            if (pcs == 0 || cnt + pcs <= r0) { cnt += pcs; continue; }
                            ONCE for (int u = 0; u < 8 && cnt < re; ++u) {
                                unsigned x = w[u];
                                const int pc = (int)s_u32_popcnt(x, SW_COUNT_ONES);
                                if (pc == 0 || cnt + pc <= r0) { cnt += pc; continue; }
                                const int base = 2048 * g + 64 * (ib + (u >> 1)) + 32 * (u & 1);
                                while (x != 0 && cnt < re) {
                                    const int bit = (int)s_u32_find_first(x, SW_FIND_ONE | SW_LSB);
                                    x = x & (x - 1u);
                                    if (cnt >= r0) {
                                        int5 sc = {cnt - r0, s, t, 0, 0};
                                        s_i32_st_g(gen_addr(sc, sel_idx), base + bit);
                                        EMIT_K(base + bit, cnt);
                                    }
                                    ++cnt;
                                }
                            }
                        }
                    }
                }
            }

            {
                const int z0 = r0 > nsel ? r0 : nsel, z1 = r1 < nblk ? r1 : nblk;
                ONCE for (int r = z0; r < z1; ++r) {
                    ZSLOT_K(4 * r); ZSLOT_K(4 * r + 1); ZSLOT_K(4 * r + 2); ZSLOT_K(4 * r + 3);
                }
            }

            if (r1 == nblk + 1) {
                ONCE for (int i = 0; i < 4; ++i) {
                    const int j = 4 * nblk + i;
                    if (i < ntail) {
                        const int q = 4 * nb + i, ch = q >> lc, pin = q - (ch << lc);
                        for (int g = 0; g < 2; ++g) {
                            int5 a = {0, pin, ch * 2 + g, 0, 0}, o = {0, j, OUT_BT(g, t), 0, 0};
                            bfloat128 x0 = v_bf16_ld_tnsr_b(a, kcache); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, kcache);
                            v_bf16_st_tnsr(o, kg, x0); o[0] = 128; v_bf16_st_tnsr(o, kg, x1);
                        }
                    } else {
                        ZSLOT_K(j);
                    }
                }
                ONCE for (int j = 4 * nblk + 4; j < G; ++j) ZSLOT_K(j);
            }
        }
    }
}

#elif defined(GATHER_V)

#ifdef V8
#define VROW(a_, x_, y_) const bfloat256 x_##y_ = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(a_, vcache), SW_LINEAR); const bfloat128 x_ = x_##y_.v1, y_ = x_##y_.v2
#else
#define VROW(a_, x_, y_) const bfloat128 x_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 128; const bfloat128 y_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 0
#endif

// Copy one KV head (4 VPERM rows = 8 BF16 vectors / 4 FP8 vectors) at a time so all 8 loads stay
// live in VRFs before stores.
#define EMIT_V_HEAD(g_, vp_, bat_, vd_) do { \
        int5 _v = {0, (vp_), (bat_), 0, 0}; \
        VROW(_v, _u0, _u1); _v[1] += 2; \
        VROW(_v, _u2, _u3); _v[1] += 2; \
        VROW(_v, _u4, _u5); _v[1] += 2; \
        VROW(_v, _u6, _u7); \
        const int _c0 = 256 * (g_); \
        int5 _w = {_c0, (vd_), t, 0, 0}; \
        v_bf16_st_tnsr(_w, vg, _u0); _w[0] = _c0 + 128; v_bf16_st_tnsr(_w, vg, _u1); _w[0] = _c0; _w[1] += 2; \
        v_bf16_st_tnsr(_w, vg, _u2); _w[0] = _c0 + 128; v_bf16_st_tnsr(_w, vg, _u3); _w[0] = _c0; _w[1] += 2; \
        v_bf16_st_tnsr(_w, vg, _u4); _w[0] = _c0 + 128; v_bf16_st_tnsr(_w, vg, _u5); _w[0] = _c0; _w[1] += 2; \
        v_bf16_st_tnsr(_w, vg, _u6); _w[0] = _c0 + 128; v_bf16_st_tnsr(_w, vg, _u7); \
    } while (0)

#define EMIT_V(b_, r_) do { \
        const int _q = 4 * (b_), _ch = _q >> lc, _pin = _q - (_ch << lc), _d = 4 * (r_); \
        const int _vp = VPERM(_pin), _vd = VPERM(_d); \
        const int _bat0 = _ch * 2; \
        EMIT_V_HEAD(0, _vp, _bat0, _vd); \
        EMIT_V_HEAD(1, _vp, _bat0 + 1, _vd); \
    } while (0)

#define ZSLOT_V(j_) do { \
        const int _vj = VPERM(j_); \
        for (int _g = 0; _g < 2; ++_g) { \
            int5 _w = {256 * _g, _vj, t, 0, 0}; \
            v_bf16_st_tnsr(_w, vg, zb); _w[0] += 128; v_bf16_st_tnsr(_w, vg, zb); \
        } \
    } while (0)

void main(tensor vcache, tensor sel_idx, tensor cursor, tensor vg,
          int B, int coff, int nblk, int NS, int lc)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int G = get_dim_size(vg, 1);
    const int RS = (nblk + 1 + NS - 1) / NS;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const bfloat128 zb = 0;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t, nb = (p + 1) >> 2, ntail = p + 1 - 4 * nb;
        const int nsel = nb < nblk ? nb : nblk;
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS, r1 = (r0 + RS) < (nblk + 1) ? (r0 + RS) : (nblk + 1);
            if (r0 >= r1) continue;

            const int re = r1 < nsel ? r1 : nsel;
            ONCE for (int r = r0; r < re; r += 4) {
                const int rem = re - r;
                int5 c0 = {r - r0, s, t, 0, 0};
                int5 c1 = {r - r0 + (rem > 1 ? 1 : 0), s, t, 0, 0};
                int5 c2 = {r - r0 + (rem > 2 ? 2 : 0), s, t, 0, 0};
                int5 c3 = {r - r0 + (rem > 3 ? 3 : 0), s, t, 0, 0};
                const int b0 = s_i32_ld_g(gen_addr(c0, sel_idx));
                const int b1 = s_i32_ld_g(gen_addr(c1, sel_idx));
                const int b2 = s_i32_ld_g(gen_addr(c2, sel_idx));
                const int b3 = s_i32_ld_g(gen_addr(c3, sel_idx));
                EMIT_V(b0, r);
                if (rem > 1) EMIT_V(b1, r + 1);
                if (rem > 2) EMIT_V(b2, r + 2);
                if (rem > 3) EMIT_V(b3, r + 3);
            }

            {
                const int z0 = r0 > nsel ? r0 : nsel, z1 = r1 < nblk ? r1 : nblk;
                ONCE for (int zr = z0; zr < z1; ++zr) {
                    ZSLOT_V(4 * zr); ZSLOT_V(4 * zr + 1); ZSLOT_V(4 * zr + 2); ZSLOT_V(4 * zr + 3);
                }
            }

            if (r1 == nblk + 1) {
                ONCE for (int i = 0; i < 4; ++i) {
                    const int j = 4 * nblk + i;
                    if (i < ntail) {
                        const int q = 4 * nb + i, ch = q >> lc, pin = q - (ch << lc);
                        for (int g = 0; g < 2; ++g) {
                            int5 av = {0, VPERM(pin), ch * 2 + g, 0, 0};
                            int5 ov = {256 * g, VPERM(j), t, 0, 0};
                            VROW(av, y0, y1);
                            v_bf16_st_tnsr(ov, vg, y0); ov[0] += 128; v_bf16_st_tnsr(ov, vg, y1);
                        }
                    } else {
                        ZSLOT_V(j);
                    }
                }
                ONCE for (int j = 4 * nblk + 4; j < G; ++j) ZSLOT_V(j);
            }
        }
    }
}

#endif
