// gdn_solve_g4x: private solve140 trial of gaudium_gdn_solve (275 snapshot, sha256 982696ca...), same ABI and outputs.
// Not for the public SDK or Git.
//
// The reference walks the 64 rows one at a time. Each row runs 16 MACs over all 64 lanes, but only the 16 lanes of the
// row's own diagonal block carry the triangular solve. This variant computes the rows 16g + te of the four diagonal
// blocks g = 0..3 together, with block g in lane group g (lanes 16g..16g+15, the SHUFFLE / MOV_DUAL_GROUP unit). Each lane
// performs the same operations on the same operand values, in the same order, as the matching lane of the reference.
// The result is bit-identical to the reference whatever the MAC fusion, FTZ/DAZ, NaN payload and negation lowering.
//
//   Dd       one vector: group g holds row 16g+te of An restricted to block g (3 selects, no shuffles)
//   s_e      = SHUFFLE(Dd, e): group g gets An[16g+te][16g+e], the reference's multiplier for that row and step
//   Z[e]     in-block rows: group g holds D0 row 16g+e on block g, +0 until committed (as the reference's Z rows)
//   Z[16+e]  off-block rows: group g holds the value that every lane outside block g of reference row 16g+e has.
//            It is +0 unless a non-finite An entry of the block occurs. The reference computes it in its 48 off-block
//            lanes with the same multipliers, so it gets a second MAC on the same s_e.
//   a0..a3 / o0..o3   the reference's four partial sums for in-block / off-block lanes, combined ((0+1)+(2+3))
//   z * inblk         reproduced by multiplying with an opaque 1.0 vector (in-block) and +0 vector (off-block)
//   rows      unpacked as sel(group g: in-block value, other groups: off-block value of row 16g+te), then the
//            reference's D0n = -z, Dn = -(z B), Dg = (z B) Gam expressions on that vector
// Lp and Id use the reference expressions per row. Local memory use matches the reference: 16 KiB, of which the fast
// path uses Z[0..31].
//
// Fast path only for C == 64 (the solve140 fixture: C = 64, HV = 48, NCH in {4, 8}). Any other C runs the reference loop
// unchanged. Scalars: C, HV. Index space: HV * NCH points, point i -> (h = i % HV, j = i / HV).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REP_GROUP(a, gs) MOVDG_ALL((a), gs, gs, gs, gs, (a))
#define REP_ANY(dst, a, gs) do { switch (gs) { case 0: dst = REP_GROUP(a, 0); break; case 1: dst = REP_GROUP(a, 1); break; case 2: dst = REP_GROUP(a, 2); break; default: dst = REP_GROUP(a, 3); } } while (0)

__local__ float64 Z[64];

static inline uchar256 pat_of(int e) { unsigned char b = (unsigned char)((e & 7) | ((e >> 3) << 5) | 0x80); uchar256 r = b; return r; }

void main(tensor An, tensor gb2, tensor D0n, tensor Dn, tensor Dg, tensor Lp, tensor Id, int C, int HV)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 lg = lane >> 4;
    const float64 zero = 0.f;
    if (C != 64) {
        // reference loop (gdn_solve_gaudi2.c, 275 snapshot), unchanged
        for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
            const int h = i % HV, j = i / HV;
            for (int n = 0; n < 64; n += 4) { Z[n] = zero; Z[n + 1] = zero; Z[n + 2] = zero; Z[n + 3] = zero; }
            int5 gc = {0, 0, h, j, 0};
            const float64 Gam = v_f32_ld_tnsr_b(gc, gb2);
            gc[1] = 1;
            const float64 B = v_f32_ld_tnsr_b(gc, gb2);
            for (int tg = 0; tg < (C + 15) / 16; ++tg) {
                float64 Br; REP_ANY(Br, B, tg);
#pragma unroll 2
                for (int te = 0; te < 16; ++te) {
                    const int t = 16 * tg + te;
                    int5 cc = {0, t, h, j, 0};
                    const float64 At = v_f32_ld_tnsr_b(cc, An);
                    const float64 bt = v_f32_shuffle_b(Br, pat_of(te), 0, Br);
                    const float64 inblk = v_f32_sel_eq_i32_b(lg, tg, 1.f, zero);
                    const float64 one_t = v_f32_sel_eq_i32_b(lane, t, 1.f, zero);
                    v_f32_st_tnsr(cc, Lp, -At * (1.f - inblk));
                    v_f32_st_tnsr(cc, Id, one_t);
                    float64 rep; REP_ANY(rep, At, tg);
                    float64 a0 = one_t, a1 = zero, a2 = zero, a3 = zero; const int ub = 16 * tg;
#define STEP(e, acc_) acc_ = v_f32_mac_b(v_f32_shuffle_b(rep, pat_of(e), 0, rep), Z[ub + (e)], acc_)
                    STEP(0, a0); STEP(1, a1); STEP(2, a2); STEP(3, a3); STEP(4, a0); STEP(5, a1); STEP(6, a2); STEP(7, a3);
                    STEP(8, a0); STEP(9, a1); STEP(10, a2); STEP(11, a3); STEP(12, a0); STEP(13, a1); STEP(14, a2); STEP(15, a3);
#undef STEP
                    const float64 z = ((a0 + a1) + (a2 + a3)) * inblk;
                    Z[t] = z;
                    v_f32_st_tnsr(cc, D0n, -z);
                    const float64 d = z * B;
                    v_f32_st_tnsr(cc, Dn, -d);
                    v_f32_st_tnsr(cc, Dg, d * Gam);
                }
            }
        }
        return;
    }

    const int64 lig = lane & 15;                                      // lane within its group
    const int64 lhi = lane >> 6;                                      // 0 in every lane, opaque to the compiler
    const float64 onev = v_f32_sel_eq_i32_b(lhi, 0, 1.f, zero);      // the reference's inblk on in-block lanes (1.0)
    const float64 zerov = v_f32_sel_eq_i32_b(lhi, 1, 1.f, zero);     // the reference's inblk on off-block lanes (+0)
    const float64 om0 = 1.f - v_f32_sel_eq_i32_b(lg, 0, 1.f, zero);  // (1.f - inblk) of rows in block 0..3
    const float64 om1 = 1.f - v_f32_sel_eq_i32_b(lg, 1, 1.f, zero);
    const float64 om2 = 1.f - v_f32_sel_eq_i32_b(lg, 2, 1.f, zero);
    const float64 om3 = 1.f - v_f32_sel_eq_i32_b(lg, 3, 1.f, zero);

    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int h = i % HV, j = i / HV;
        for (int n = 0; n < 32; n += 4) { Z[n] = zero; Z[n + 1] = zero; Z[n + 2] = zero; Z[n + 3] = zero; }
        int5 gc = {0, 0, h, j, 0};
        const float64 Gam = v_f32_ld_tnsr_b(gc, gb2);
        gc[1] = 1;
        const float64 B = v_f32_ld_tnsr_b(gc, gb2);
#pragma unroll 2
        for (int te = 0; te < 16; ++te) {
            int5 c0 = {0, te, h, j, 0}, c1 = {0, 16 + te, h, j, 0}, c2 = {0, 32 + te, h, j, 0}, c3 = {0, 48 + te, h, j, 0};
            const float64 A0 = v_f32_ld_tnsr_b(c0, An), A1 = v_f32_ld_tnsr_b(c1, An);
            const float64 A2 = v_f32_ld_tnsr_b(c2, An), A3 = v_f32_ld_tnsr_b(c3, An);
            v_f32_st_tnsr(c0, Lp, -A0 * om0); v_f32_st_tnsr(c0, Id, v_f32_sel_eq_i32_b(lane, te, 1.f, zero));
            v_f32_st_tnsr(c1, Lp, -A1 * om1); v_f32_st_tnsr(c1, Id, v_f32_sel_eq_i32_b(lane, 16 + te, 1.f, zero));
            v_f32_st_tnsr(c2, Lp, -A2 * om2); v_f32_st_tnsr(c2, Id, v_f32_sel_eq_i32_b(lane, 32 + te, 1.f, zero));
            v_f32_st_tnsr(c3, Lp, -A3 * om3); v_f32_st_tnsr(c3, Id, v_f32_sel_eq_i32_b(lane, 48 + te, 1.f, zero));
            float64 Dd = v_f32_sel_eq_i32_b(lg, 1, A1, A0);
            Dd = v_f32_sel_eq_i32_b(lg, 2, A2, Dd);
            Dd = v_f32_sel_eq_i32_b(lg, 3, A3, Dd);
            float64 a0 = v_f32_sel_eq_i32_b(lig, te, 1.f, zero), a1 = zero, a2 = zero, a3 = zero;
            float64 o0 = zero, o1 = zero, o2 = zero, o3 = zero;
#define STEP(e, acc_, off_) { const float64 s_ = v_f32_shuffle_b(Dd, pat_of(e), 0, Dd); \
                acc_ = v_f32_mac_b(s_, Z[(e)], acc_); off_ = v_f32_mac_b(s_, Z[16 + (e)], off_); }
            STEP(0, a0, o0) STEP(1, a1, o1) STEP(2, a2, o2) STEP(3, a3, o3)
            STEP(4, a0, o0) STEP(5, a1, o1) STEP(6, a2, o2) STEP(7, a3, o3)
            STEP(8, a0, o0) STEP(9, a1, o1) STEP(10, a2, o2) STEP(11, a3, o3)
            STEP(12, a0, o0) STEP(13, a1, o1) STEP(14, a2, o2) STEP(15, a3, o3)
#undef STEP
            const float64 zin = ((a0 + a1) + (a2 + a3)) * onev;
            const float64 zof = ((o0 + o1) + (o2 + o3)) * zerov;
            Z[te] = zin;
            Z[16 + te] = zof;
#define ROW(g, cg) { const float64 z = v_f32_sel_eq_i32_b(lg, g, zin, REP_GROUP(zof, g)); \
                v_f32_st_tnsr(cg, D0n, -z); const float64 d = z * B; v_f32_st_tnsr(cg, Dn, -d); v_f32_st_tnsr(cg, Dg, d * Gam); }
            ROW(0, c0) ROW(1, c1) ROW(2, c2) ROW(3, c3)
#undef ROW
        }
    }
}
