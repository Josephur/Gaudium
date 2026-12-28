// Gaudium on-card sampler (Gumbel-max over an exactly searched top-k / top-p / min-p support). One source, six kernels
// selected by -D; the CPU mirror is gaudium/src/sampler.rs (read it first: it states the math and the support).
// Every float operation below has a twin in gaudium/src/sampler.rs in the same order (no FMA: build with -ffp-contract=off).
//   SAMP_BMAX   gaudium_samp_bmax    {NB, R}  logits bf16 {V, RL}, rsel {1}                    -> bm f32 {64, NB, R} (block max, all lanes)
//   SAMP_INIT   gaudium_samp_init    {R}      bm                                               -> st f32 {64, 8, R}   (field 4 = m)
//   SAMP_PART   gaudium_samp_part    {NB, R}  logits, rsel, spf, spi, st_prev, bm              -> part f32 {64, NB, R} (lanes 0..15)
//   SAMP_RED    gaudium_samp_red     {R}      part, spf, spi, st_prev                          -> st f32 {64, 8, R}
//   SAMP_GUMBEL gaudium_samp_gumbel  {NB, R}  logits, rsel, base, spf, spi, st_final, bm       -> gp f32 {64, 2, NB, R}
//   SAMP_FINAL  gaudium_samp_final   {R}      gp, rsel                                         -> tokens i32 {1, RL}  (column rsel + r)
// Row r of a node reads logits row rsel[0] + r. Positions: n = base[0] + off + rsel[0] + r (the sequence index of the
// token the row predicts). State fields (f32, all lanes equal): 0 lo key, 1 hi key, 2 done, 3 top-p target, 4 m.
// scalars (glue): PART/RED: iter, role; GUMBEL: off, role, searched (0 = no search rounds in this recipe).   role 0 = target row (verify), 1 = draft row (MTP).
#include "samp_noise.h"   // s_fmix32 / row_key / VLOG / VEXP / VFMIX / VGUMBEL (shared with ds_cwalk_gaudi2.c)
#define BLK 1024
#define NTH 16
#define NIT 4
#define NEGF (-1e30f)
#define PINF 3.0e38f
#define F_TOPP 1
#define F_MINP 2
#define F_COUPLED 4
#define F_DTRUNC 8
#define F_GREEDY 16   // issue #11: a greedy lane in a sampled recipe: no noise, no cuts, support { l == m }, smallest id (= argmax_fwd_bf16)

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define RED_OP(OPX, a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = OPX(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = OPX(_a, _r); \
    _a = OPX(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = OPX(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = OPX(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = OPX(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define ADDX(x, y) ((x) + (y))
#define MAXX(x, y) v_f32_max_b((x), (y))
#define MINX(x, y) v_f32_min_b((x), (y))
#define REDUCE_SUM(a) RED_OP(ADDX, a, P8, P4, P2, P1)
#define REDUCE_MAX(a) RED_OP(MAXX, a, P8, P4, P2, P1)
#define REDUCE_MIN(a) RED_OP(MINX, a, P8, P4, P2, P1)
#define LANE_PATS const uchar256 lid8 = read_lane_id_1b_b(); const uchar256 l16 = (lid8 >> 2) & 15; \
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

// ---- scalar helpers (bf16 order keys) ----
typedef union { float f; int i; unsigned u; } fu_t;
static inline unsigned s_fbits(float f) { fu_t x; x.f = f; return x.u; }
static inline float s_bitsf(unsigned u) { fu_t x; x.u = u; return x.f; }
static inline int key_of_bits(unsigned b) { return (b & 0x8000) ? (int)((~b) & 0xFFFF) : (int)(b | 0x8000); }
static inline unsigned bits_of_key(int k) { return (k & 0x8000) ? (unsigned)(k & 0x7FFF) : (unsigned)((~k) & 0xFFFF); }
static inline float val_of_key(int k) { return s_bitsf(bits_of_key(k) << 16); }
static inline int key_of(float f) { return key_of_bits(s_fbits(f) >> 16); }
static inline int key_ceil(float f) { int k = key_of(f); if (val_of_key(k) < f) k = k + 1; return k; }
static inline float ldf(tensor t, int a, int b, int c, int d) { int5 x = {a, b, c, d, 0}; return s_f32_ld_g(gen_addr(x, t)); }
static inline int ldi(tensor t, int a) { int5 x = {a, 0, 0, 0, 0}; return s_i32_ld_g(gen_addr(x, t)); }

// bracket of search round `it` for one row (shared by PART and RED); returns done
#define BRACKET(it, st, r, m, spf, spi, tact, lo, hi, done) do { \
    if ((it) == 0) { lo = key_ceil(m - ldf(spf, 1, 0, 0, 0)); hi = key_of(m); done = !(ldi(spi, 0) > 0) || !(tact); } \
    else if ((it) == NIT) { lo = (int)ldf(st, 0, 0, r, 0); hi = key_of(m); done = !(ldi(spi, 3) & F_TOPP) || !(tact); } \
    else { lo = (int)ldf(st, 0, 0, r, 0); hi = (int)ldf(st, 0, 1, r, 0); done = ldf(st, 0, 2, r, 0) != 0.0f; } } while (0)
// fl = spi[3], loaded once per kernel (a scalar global load costs ~0.2 us on the card)
#define TACTIVE(role, fl) (!((fl) & F_GREEDY) && ((role) == 0 || (((fl) & F_COUPLED) && ((fl) & F_DTRUNC))))

#if defined(SAMP_BMAX)
void main(tensor logits, tensor rsel, tensor bm)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    LANE_PATS
    const int rs = ldi(rsel, 0); const int V = get_dim_size(logits, 0);
    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const int end = idx[0] + isz[0];
        // Overlap two full-block reductions, leaving the partial
        // vocabulary block to the box containing the final index.
        const int full = s_i32_min(end, V / BLK);
#pragma unroll 2
        for (int b = idx[0]; b < full; ++b) {
            int5 c = {b * BLK, rs + r, 0, 0, 0};
            bfloat128 mx = v_bf16_ld_tnsr_b(c, logits);
#pragma unroll
            for (int q = 1; q < 8; ++q) {
                c[0] += 128;
                mx = v_bf16_max_b(mx, v_bf16_ld_tnsr_b(c, logits));
            }
            const float128 f = v_convert_bf16_to_f32_all_b(mx);
            const float64 m = REDUCE_MAX(v_f32_max_b(f.v1, f.v2));
            v_f32_st_tnsr((int5){0, b, r, 0, 0}, bm, m);
        }
        if (full < end) {
            int5 c = {full * BLK, rs + r, 0, 0, 0};
            bfloat128 mx = v_bf16_ld_tnsr_b(c, logits);
            for (int q = 1; q < (V % BLK) / 128; ++q) {
                c[0] += 128;
                mx = v_bf16_max_b(mx, v_bf16_ld_tnsr_b(c, logits));
            }
            const float128 f = v_convert_bf16_to_f32_all_b(mx);
            const float64 m = REDUCE_MAX(v_f32_max_b(f.v1, f.v2));
            v_f32_st_tnsr((int5){0, full, r, 0, 0}, bm, m);
        }
    }
}
#elif defined(SAMP_INIT)
void main(tensor bm, tensor st)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int NB = get_dim_size(bm, 1);
    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        float64 m = NEGF;
#pragma unroll 8
        for (int b = 0; b < NB; ++b) { int5 c = {0, b, r, 0, 0}; m = v_f32_max_b(m, v_f32_ld_tnsr_b(c, bm)); }
        float64 z = 0.0f;
        for (int f = 0; f < 8; ++f) { int5 o = {0, f, r, 0, 0}; v_f32_st_tnsr(o, st, f == 4 ? m : z); }
    }
}
#elif defined(SAMP_PART)
void main(tensor logits, tensor rsel, tensor spf, tensor spi, tensor st, tensor bm, tensor part, int it, int role)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int rs = ldi(rsel, 0); const int V = get_dim_size(logits, 0);
    const float invT = ldf(spf, 0, 0, 0, 0);
    const int fl = ldi(spi, 3); const int tact = TACTIVE(role, fl);
    const int phaseB = it >= NIT;
    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const float m = ldf(st, 0, 4, r, 0);
        int lo, hi, done; BRACKET(it, st, r, m, spf, spi, tact, lo, hi, done);
        if (done) {
#pragma unroll 8
            for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
                v_f32_st_tnsr((int5){0, b, r, 0, 0}, part, (float64)0.0f);
            continue;
        }
        float tv[NTH];
        { const int n = hi - lo + 1; const int s = (n + NTH - 1) / NTH;
          for (int j = 0; j < NTH; ++j) { if (n <= NTH) tv[j] = j < n ? val_of_key(lo + j) : PINF; else { int t = lo + j * s; if (t > 65535) t = 65535; tv[j] = val_of_key(t); } } }
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int5 o = {0, b, r, 0, 0};
            if (ldf(bm, 0, b, r, 0) < tv[0]) { float64 z = 0.0f; v_f32_st_tnsr(o, part, z); continue; }
            int nv = (V - b * BLK) / 128; if (nv > 8) nv = 8;
            float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            float64 a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
            for (int q = 0; q < nv; ++q) {
                int5 c = {b * BLK + 128 * q, rs + r, 0, 0, 0};
                float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, logits));
                float64 w0 = 1.0f, w1 = 1.0f;
                if (phaseB) {
                    w0 = VEXP(v_f32_max_b((f.v1 - m) * invT, -30.0f));
                    w1 = VEXP(v_f32_max_b((f.v2 - m) * invT, -30.0f));
                }
                // Accumulate even then odd in the original order.
#define ACC(j, a) do { \
    a += v_f32_sel_geq_f32_b(f.v1, tv[j], w0, 0.0f); \
    a += v_f32_sel_geq_f32_b(f.v2, tv[j], w1, 0.0f); \
} while (0)
                ACC(0, a0); ACC(1, a1); ACC(2, a2); ACC(3, a3);
                ACC(4, a4); ACC(5, a5); ACC(6, a6); ACC(7, a7);
                ACC(8, a8); ACC(9, a9); ACC(10, a10); ACC(11, a11);
                ACC(12, a12); ACC(13, a13); ACC(14, a14); ACC(15, a15);
#undef ACC
            }
            // Reduce the dual groups in the same order as REDUCE_SUM.
            // Each subsequent shuffle duplicates one more bit of the lane
            // index. Fill that bit with an independent threshold result.
#define DG_SUM(a) do { \
    a += MOVDG_ALL(a, 1, 2, 3, 0, a); \
    a += MOVDG_ALL(a, 2, 3, 0, 1, a); \
    a += v_f32_shuffle_b(a, P8, 0, a); \
} while (0)
            DG_SUM(a0); DG_SUM(a1); DG_SUM(a2); DG_SUM(a3);
            DG_SUM(a4); DG_SUM(a5); DG_SUM(a6); DG_SUM(a7);
            DG_SUM(a8); DG_SUM(a9); DG_SUM(a10); DG_SUM(a11);
            DG_SUM(a12); DG_SUM(a13); DG_SUM(a14); DG_SUM(a15);
#undef DG_SUM
#define PAIR(a, b, bit, pat) do { \
    a = v_f32_sel_eq_i32_b(lane & (bit), 0, a, b); \
    a += v_f32_shuffle_b(a, pat, 0, a); \
} while (0)
            PAIR(a0, a8, 8, P4); PAIR(a1, a9, 8, P4);
            PAIR(a2, a10, 8, P4); PAIR(a3, a11, 8, P4);
            PAIR(a4, a12, 8, P4); PAIR(a5, a13, 8, P4);
            PAIR(a6, a14, 8, P4); PAIR(a7, a15, 8, P4);
            PAIR(a0, a4, 4, P2); PAIR(a1, a5, 4, P2);
            PAIR(a2, a6, 4, P2); PAIR(a3, a7, 4, P2);
            PAIR(a0, a2, 2, P1); PAIR(a1, a3, 2, P1);
#undef PAIR
            const float64 packed = v_f32_sel_eq_i32_b(lane & 1, 0, a0, a1);
            const float64 out = v_f32_sel_less_i32_b(lane, NTH, packed, 0.0f);
            v_f32_st_tnsr(o, part, out);
        }
    }
}
#elif defined(SAMP_RED)
void main(tensor part, tensor spf, tensor spi, tensor st, tensor st_out, int it, int role)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int NB = get_dim_size(part, 1);
    const int fl = ldi(spi, 3); const int tact = TACTIVE(role, fl);
    const int phaseB = it >= NIT;
    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        const float m = ldf(st, 0, 4, r, 0);
        int lo, hi, done; BRACKET(it, st, r, m, spf, spi, tact, lo, hi, done);
        float64 vlo = (float)lo, vhi = (float)hi, vdone = 1.0f, vtarget = phaseB && it > NIT ? ldf(st, 0, 3, r, 0) : 0.0f;
        if (!done) {
            const int n = hi - lo + 1; const int s = (n + NTH - 1) / NTH;
            float64 tot = 0.0f;
#pragma unroll 8
            for (int b = 0; b < NB; ++b) { int5 c = {0, b, r, 0, 0}; tot = tot + v_f32_ld_tnsr_b(c, part); }
            float64 thr;
            if (!phaseB) thr = (float)ldi(spi, 0);
            else if (it == NIT) { vtarget = ldf(spf, 2, 0, 0, 0) * REDUCE_SUM(v_f32_sel_eq_i32_b(lane, 0, tot, 0.0f)); thr = vtarget; }
            else thr = vtarget;
            float64 cnt = REDUCE_SUM(v_f32_sel_geq_f32_b(tot, thr, 1.0f, 0.0f));
            float64 J = cnt - 1.0f;
            // J is uniform. Evaluate the two neighboring keys directly,
            // matching the unclamped unit-step case for the final bracket.
            const float64 tJ = n <= NTH ? J + (float)lo : v_f32_min_b(J * (float)s + (float)lo, 65535.0f);
            const float64 tJ1 = v_f32_min_b((J + 1.0f) * (float)s + (float)lo, 65535.0f);
            float64 neg = v_f32_sel_less_f32_b(J, 0.0f, 1.0f, 0.0f);            // J < 0: |C| < k, the bracket start stands
            vlo = v_f32_sel_eq_f32_b(neg, 1.0f, (float)lo, tJ);
            if (n <= NTH) { vhi = vlo; vdone = 1.0f; }
            else {
                float64 h1 = v_f32_sel_less_f32_b(J, (float)(NTH - 1), tJ1 - 1.0f, (float)hi);
                vhi = v_f32_sel_eq_f32_b(neg, 1.0f, (float)lo, h1);
                vdone = v_f32_sel_eq_f32_b(vlo, vhi, 1.0f, 0.0f);
            }
            if (!phaseB) vtarget = 0.0f;
        }
        float64 vm = m, z = 0.0f;
        int5 o = {0, 0, r, 0, 0};
        v_f32_st_tnsr(o, st_out, vlo); o[1] = 1; v_f32_st_tnsr(o, st_out, vhi); o[1] = 2; v_f32_st_tnsr(o, st_out, vdone);
        o[1] = 3; v_f32_st_tnsr(o, st_out, vtarget); o[1] = 4; v_f32_st_tnsr(o, st_out, vm);
        o[1] = 5; v_f32_st_tnsr(o, st_out, z); o[1] = 6; v_f32_st_tnsr(o, st_out, z); o[1] = 7; v_f32_st_tnsr(o, st_out, z);
    }
}
#elif defined(SAMP_GUMBEL)
#include "samp_block_noise.h"
void main(tensor logits, tensor rsel, tensor base, tensor spf, tensor spi, tensor st, tensor bm, tensor gp, int off, int role, int searched)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int rs = ldi(rsel, 0); const int V = get_dim_size(logits, 0);
    const float invT = ldf(spf, 0, 0, 0, 0);
    const int flags = ldi(spi, 3);
    const int noise = !(flags & F_GREEDY) && (role == 0 || (flags & F_COUPLED));
    const int tact = TACTIVE(role, flags);
    const unsigned slo = (unsigned)ldi(spi, 1), shi = (unsigned)ldi(spi, 2);
    const int pos0 = ldi(base, 0) + off + rs;
    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const float m = ldf(st, 0, 4, r, 0);
        int tau;   // searched = 0: the recipe has no search rounds (no top-k / top-p): the support is C, then min-p
        if (!noise) tau = key_of(m);
        else { tau = (tact && searched) ? (int)ldf(st, 0, 0, r, 0) : key_ceil(m - ldf(spf, 1, 0, 0, 0));
               if (tact && (flags & F_MINP)) { int km = key_ceil(m + ldf(spf, 3, 0, 0, 0)); if (km > tau) tau = km; } }
        const float thr = val_of_key(tau);
        const unsigned rk = row_key(slo, shi, (unsigned)(pos0 + r));
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            float64 bz = NEGF, bi = PINF;
            if (ldf(bm, 0, b, r, 0) < thr) {
                v_f32_st_tnsr((int5){0, 0, b, r, 0}, gp, bz);
                v_f32_st_tnsr((int5){0, 1, b, r, 0}, gp, bi);
                continue;
            }
            int nv = (V - b * BLK) / 128; if (nv > 8) nv = 8;
            if (noise) block_noise(rk, b * BLK, nv, lane);
            for (int q = 0; q < nv; ++q) {
                int5 c = {b * BLK + 128 * q, rs + r, 0, 0, 0};
                float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, logits));
                const int64 ie = lane * 2 + (b * BLK + 128 * q);
                float64 z0 = (f.v1 - m) * invT;
                float64 z1 = (f.v2 - m) * invT;
                if (noise) {
                    z0 += NOISE[2 * q];
                    z1 += NOISE[2 * q + 1];
                }
                z0 = v_f32_sel_geq_f32_b(f.v1, thr, z0, NEGF);
                z1 = v_f32_sel_geq_f32_b(f.v2, thr, z1, NEGF);
                const float64 id = v_convert_i32_to_f32_b(ie, SW_RHNE);
                bi = v_f32_sel_grt_f32_b(z0, bz, id, bi);
                bz = v_f32_max_b(z0, bz);
                bi = v_f32_sel_grt_f32_b(z1, bz, v_convert_i32_to_f32_b(ie + 1, SW_RHNE), bi);
                bz = v_f32_max_b(z1, bz);
            }
            float64 zm = REDUCE_MAX(bz);
            float64 im = REDUCE_MIN(v_f32_sel_eq_f32_b(bz, zm, bi, PINF));
            int5 o = {0, 0, b, r, 0}; v_f32_st_tnsr(o, gp, zm); o[1] = 1; v_f32_st_tnsr(o, gp, im);
        }
    }
}
#elif defined(SAMP_FINAL)
void main(tensor gp, tensor rsel, tensor tokens)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int rs = ldi(rsel, 0); const int NB = get_dim_size(gp, 2);
    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        float64 best = NEGF, bi = 0.0f;
#pragma unroll 8
        for (int b = 0; b < NB; ++b) {
            int5 c = {0, 0, b, r, 0}; float64 z = v_f32_ld_tnsr_b(c, gp); c[1] = 1; float64 i = v_f32_ld_tnsr_b(c, gp);
            bi = v_f32_sel_grt_f32_b(z, best, i, bi); best = v_f32_max_b(z, best);
        }
        int5 o = {0, rs + r, 0, 0, 0};
        v_i32_st_tnsr(o, tokens, v_convert_f32_to_i32_b(bi, SW_RHNE));
    }
}
#endif
