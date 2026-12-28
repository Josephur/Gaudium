// gaudium_draft_shortlist_head: shared family-agnostic TPC kernels for a draft-only FP8 shortlist
// LM head and 24-core on-card coupled Gumbel-max / greedy sampler (exact twin of sampler.rs).
//
// Control block `ctrl i32 {32}` (128 B = 1 single cache line, shared across all sampler launches):
//   ctrl[0..7]  : DevSampleParams::f[0..7] (f32 bits: 0=inv_t, 1=d_t, 2=top_p, 3=mpc)
//   ctrl[8..15] : DevSampleParams::i[0..7] (i32: 8=top_k, 9=seed_lo, 10=seed_hi, 11=flags)
//   ctrl[16]    : base_seq_pos (u32; row r at depth offset step_off uses seq_pos = base + step_off + r)
//   ctrl[17..31]: 0 (reserved)
//
// Builds (sampler builds MUST use -ffp-contract=off to match gaudium/src/sampler.rs bit-for-bit):
//   -DNORM_BF16_FP8       (draft_rmsnorm_fp8_gaudi2.o):
//       in0 x bf16 {C, T}, in1 w bf16 {C}
//       -> out0 out_bf16 bf16 {C, T} (bit-identical to ga_rmsnorm),
//          out1 out_fp8  f8   {C, T} (dynamic per-row upward power-of-two scaled fp8_143),
//          out2 out_scale f32 {64, T} (all 64 lanes = exact power-of-two s_x; propagates NaN/+Inf)
//       Index space: {T}. Scalar: eps_bits. (C positive multiple of 256)
//   -DSAMP_SCALE_BMAX     (draft_samp_scale_bmax_gaudi2.o):
//       in0 raw bf16 {V, T}, in1 w_scale bf16 {V}, in2 act_scale f32 {64, T}
//       -> out0 scaled bf16 {V, T}, out1 bm f32 {64, 2, NB, T} (plane 0=block max, 1=nonfinite 0/1)
//       Index space: {NB, T}, NB = ceil(V / 1024). No scalars. (V positive multiple of 128)
//   -DSAMP_BMAX_RAW       (draft_samp_bmax_raw_gaudi2.o):
//       in0 raw bf16 {V, T} -> out0 bm f32 {64, 2, NB, T} (unscaled BF16 head, 0 extra row copy)
//       Index space: {NB, T}. No scalars.
//   -DSAMP_INIT           (draft_samp_init_gaudi2.o):
//       in0 bm f32 {64, 2, NB, T} -> out0 st f32 {64, 8, T} (field 4=m, field 5=nonfinite 0/1)
//       Index space: {T}. No scalars.
//   -DSAMP_PART           (draft_samp_part_gaudi2.o):
//       in0 logits bf16 {V, T}, in1 ctrl i32 {32}, in2 st f32 {64, 8, T}, in3 bm f32 {64, 2, NB, T}
//       -> out0 part f32 {64, NB, T}. Scalars: it, role. Index space: {NB, T}.
//   -DSAMP_RED            (draft_samp_red_gaudi2.o):
//       in0 part f32 {64, NB, T}, in1 ctrl i32 {32}, in2 st f32 {64, 8, T}
//       -> out0 st_out f32 {64, 8, T} (preserves field 4=m and field 5=nonfinite).
//       Scalars: it, role. Index space: {T}.
//   -DSAMP_GUMBEL -DHAS_VMAP (draft_samp_gumbel_map_gaudi2.o):
//       in0 logits bf16 {V, T}, in1 vocab_map i32 {V} (even/odd interleaved 128-blocks),
//       in2 ctrl i32 {32}, in3 bm f32 {64, 2, NB, T}, in4 st f32 {64, 8, T}
//       -> out0 gp_z f32 {64, NB, T}, out1 gp_id i32 {64, NB, T}.
//       Scalars: step_off, role, searched. Index space: {NB, T}.
//   -DSAMP_GUMBEL         (draft_samp_gumbel_id_gaudi2.o):
//       Same as above without vocab_map (identity token IDs 0..V-1, 0 vocab_map traffic).
//   -DSAMP_FINAL          (draft_samp_final_gaudi2.o):
//       in0 gp_z f32 {64, NB, T}, in1 gp_id i32 {64, NB, T}, in2 st f32 {64, 8, T}
//       -> out0 tokens i32 {1, T} (forces 0 if nonfinite or empty support).
//       Index space: {T}. No scalars.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_F(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))

#define REDUCE_SUM64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_F(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_F(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })

#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_F(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_F(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })

#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })

#define REDUCE_MIN_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_min_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_min_b(_a, _r); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s)
{
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

#define LANE_PATS \
    const uchar256 lid8 = read_lane_id_1b_b(); \
    const uchar256 l16 = (lid8 >> 2) & 15; \
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);

#if defined(NORM_BF16_FP8)
#include "f8_row.h"

#define MAX_H_BLOCKS 56   // C <= 7168 -> 14 KiB VLM (fits in 16 KiB Small VLM with SFU LUTs)
__local__ bfloat128 OUT_BUF[MAX_H_BLOCKS];

static inline float128 pow2_fp8_scales(float64 amax)
{
    const float64 floor_s = (float64)8.673617379884035e-19f; // 2^-60
    const float64 ceil_s  = (float64)8.507059173023462e37f;  // 2^126
    const unsigned int pinf_bits = 0x7F800000u;
    const float64 pinf = *(const float*)&pinf_bits;

    float64 q = v_f32_max_b(amax * (float64)(1.0f / 240.0f), floor_s);
    q = v_f32_min_b(q, ceil_s);
    const uint64 uq   = as_uint64(q);
    const uint64 us   = (uq + (uint64)0x007FFFFFu) & (uint64)0x7F800000u;
    const uint64 uinv = (uint64)0x7F000000u - us;
    float64 sx_fin  = as_float64(us);
    float64 inv_fin = as_float64(uinv);
    // Propagate +Inf and NaN cleanly into out_scale so downstream latches non-finite fail-closed.
    sx_fin  = v_f32_sel_geq_f32_b(amax, pinf, amax, sx_fin);
    inv_fin = v_f32_sel_geq_f32_b(amax, pinf, amax, inv_fin);
    float128 res;
    res.v1 = v_f32_sel_neq_f32_b(amax, amax, amax, sx_fin);
    res.v2 = v_f32_sel_neq_f32_b(amax, amax, amax, inv_fin);
    return res;
}

void main(tensor x, tensor w, tensor out_bf16, tensor out_fp8, tensor out_scale, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    LANE_PATS
    const int C = get_dim_size(x, 0);
    const int NB = C / 128;
    const int NG = C / 256;
    const int use_vlm = (NB <= MAX_H_BLOCKS);
    const float eps = *(const float*)&eps_bits;
    const float invc = 1.0f / (float)C;

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        int5 c = {0, p, 0, 0, 0};
        // Pass 1: exact same 4-way unrolled sum-of-squares order as ga_rmsnorm.
        float128 acc; acc.v1 = 0.f; acc.v2 = 0.f;
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            c[0] = k;       const bfloat128 x0 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 128; const bfloat128 x1 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 256; const bfloat128 x2 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 384; const bfloat128 x3 = v_bf16_ld_tnsr_b(c, x);
            const float128 f0 = v_convert_bf16_to_f32_all_b(x0);
            const float128 f1 = v_convert_bf16_to_f32_all_b(x1);
            const float128 f2 = v_convert_bf16_to_f32_all_b(x2);
            const float128 f3 = v_convert_bf16_to_f32_all_b(x3);
            const float128 sq0 = v_f32_mul_x2_b(f0, f0.v1, f0.v2);
            acc = v_f32_add_x2_b(acc, sq0.v1, sq0.v2);
            const float128 sq1 = v_f32_mul_x2_b(f1, f1.v1, f1.v2);
            acc = v_f32_add_x2_b(acc, sq1.v1, sq1.v2);
            const float128 sq2 = v_f32_mul_x2_b(f2, f2.v1, f2.v2);
            acc = v_f32_add_x2_b(acc, sq2.v1, sq2.v2);
            const float128 sq3 = v_f32_mul_x2_b(f3, f3.v1, f3.v2);
            acc = v_f32_add_x2_b(acc, sq3.v1, sq3.v2);
        }
        for (; k < C; k += 128) {
            c[0] = k;
            const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const float128 sq0 = v_f32_mul_x2_b(f0, f0.v1, f0.v2);
            acc = v_f32_add_x2_b(acc, sq0.v1, sq0.v2);
        }
        const float64 s = v_rsqrt_f32(REDUCE_SUM64(acc.v1 + acc.v2, P8, P4, P2, P1) * invc + eps);

        // Pass 2: emit exact BF16 RMSNorm output + track amax (NaN/Inf-preserving).
        float64 amax = 0.0f;
        int5 wc = {0, 0, 0, 0, 0};
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const int ch = b * 128;
            c[0] = ch; wc[0] = ch;
            const float128 fx = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const float128 fw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            const float128 z = v_f32_mul_x2_b(fx, s, s);
            const float128 oo = v_f32_mul_x2_b(z, fw.v1, fw.v2);
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(oo);
            v_bf16_st_tnsr(c, out_bf16, ob);
            // A single scratch slot keeps the fallback branch out of this
            // loop. Larger rows reload the rounded values from out_bf16.
            OUT_BUF[use_vlm ? b : 0] = ob;
            const float128 of = v_convert_bf16_to_f32_all_b(ob);
            amax = v_f32_max_b(amax, v_f32_abs_b(of.v1));
            amax = v_f32_max_b(amax, v_f32_abs_b(of.v2));
            amax = v_f32_sel_neq_f32_b(of.v1, of.v1, of.v1, amax);
            amax = v_f32_sel_neq_f32_b(of.v2, of.v2, of.v2, amax);
        }
        amax = REDUCE_MAX64(amax, P8, P4, P2, P1);
        const float128 scs = pow2_fp8_scales(amax);
        const float64 sx = scs.v1;
        const float64 inv_sx = scs.v2;
        const int5 sc_o = {0, p, 0, 0, 0};
        v_f32_st_tnsr(sc_o, out_scale, sx);

        // The clamped reciprocal is a BF16-representable power of two.
        const bfloat128 inv = v_convert_f32_to_bf16_all_b((float128){inv_sx, inv_sx}, SW_RHNE);
        // Pass 3: exact power-of-two scale + store fp8_143 (256 channels/vec).
#pragma unroll 4
        for (int g = 0; g < NG; ++g) {
            bfloat128 b0, b1;
            if (use_vlm) {
                b0 = OUT_BUF[2 * g];
                b1 = OUT_BUF[2 * g + 1];
            } else {
                c[0] = 256 * g;       b0 = v_bf16_ld_tnsr_b(c, out_bf16);
                c[0] = 256 * g + 128; b1 = v_bf16_ld_tnsr_b(c, out_bf16);
            }
            const bfloat128 lo = v_bf16_mul_b(b0, inv);
            const bfloat128 hi = v_bf16_mul_b(b1, inv);
            c[0] = 256 * g;
            F8_ROW(c, out_fp8, lo, hi);
        }
    }
}

#else
// ===========================================================================
// 24-core on-card coupled Gumbel-max / greedy sampler (exact twin of sampler.rs)
// ===========================================================================
#include "samp_noise.h"

#define BLK 1024
#define NTH 16
#define NIT 4
#define NEGF (-1e30f)
#define NEGF_EXCL (-3.0e38f)
#define PINF 3.0e38f
#define BIG_ID 0x7FFFFFFF
#define EXP_MASK_I 0x7F800000
#define F_TOPP 1
#define F_MINP 2
#define F_COUPLED 4
#define F_DTRUNC 8
#define F_GREEDY 16

typedef union { float f; int i; unsigned u; } fu_t;
static inline unsigned s_fbits(float f) { fu_t x; x.f = f; return x.u; }
static inline float s_bitsf(unsigned u) { fu_t x; x.u = u; return x.f; }
static inline int key_of_bits(unsigned b) { return (b & 0x8000u) ? (int)((~b) & 0xFFFFu) : (int)(b | 0x8000u); }
static inline unsigned bits_of_key(int k) { return (k & 0x8000) ? (unsigned)(k & 0x7FFF) : (unsigned)((~k) & 0xFFFF); }
static inline float val_of_key(int k) { return s_bitsf(bits_of_key(k) << 16); }
static inline int key_of(float f) { return key_of_bits(s_fbits(f) >> 16); }
static inline int key_ceil(float f) { int k = key_of(f); if (val_of_key(k) < f) k = k + 1; return k; }

static inline float ldf(tensor t, int a, int b, int c, int d) { int5 x = {a, b, c, d, 0}; return s_f32_ld_g(gen_addr(x, t)); }
static inline int ldi(tensor t, int a) { int5 x = {a, 0, 0, 0, 0}; return s_i32_ld_g(gen_addr(x, t)); }
static inline float ldf_ctrl(tensor ctrl, int slot) { return s_bitsf((unsigned)ldi(ctrl, slot)); }

#define TACTIVE(role, fl) (!((fl) & F_GREEDY) && ((role) == 0 || (((fl) & F_COUPLED) && ((fl) & F_DTRUNC))))

#define BRACKET_CTRL(it, st, r, m, ctrl, tact, lo, hi, done) do { \
    if ((it) == 0) { lo = key_ceil((m) - ldf_ctrl((ctrl), 1)); hi = key_of((m)); done = !(ldi((ctrl), 8) > 0) || !(tact); } \
    else if ((it) == NIT) { lo = (int)ldf((st), 0, 0, (r), 0); hi = key_of((m)); done = !(ldi((ctrl), 11) & F_TOPP) || !(tact); } \
    else { lo = (int)ldf((st), 0, 0, (r), 0); hi = (int)ldf((st), 0, 1, (r), 0); done = ldf((st), 0, 2, (r), 0) != 0.0f; } \
} while (0)

#if defined(SAMP_SCALE_BMAX)
void main(tensor raw, tensor w_scale, tensor act_scale, tensor scaled, tensor bm)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    LANE_PATS
    const int V = get_dim_size(raw, 0);
    const int64 exp_mask = EXP_MASK_I;

    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const float sx = ldf(act_scale, 0, r, 0, 0);
        const int sx_nf = ((s_fbits(sx) & 0x7F800000u) == 0x7F800000u) ? 1 : 0;
        const float64 vsx = sx_nf ? 0.0f : sx;
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int nv = (V - b * BLK) / 128;
            if (nv > 8) nv = 8;
            int64 exp_max = 0;
            bfloat128 mx = (bfloat128)0;
#pragma unroll 4
            for (int q = 0; q < nv; ++q) {
                const int base = b * BLK + 128 * q;
                const int5 rc = {base, r, 0, 0, 0};
                const int5 sc = {base, 0, 0, 0, 0};
                const float128 rv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw));
                const float128 sw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, w_scale));
                float128 a;
                const float64 s1 = sw.v1 * vsx;
                const float64 s2 = sw.v2 * vsx;
                a.v1 = rv.v1 * s1;
                a.v2 = rv.v2 * s2;
                const int64 e1 = v_i32_and_b(as_int64(a.v1), exp_mask);
                const int64 e2 = v_i32_and_b(as_int64(a.v2), exp_mask);
                exp_max = v_i32_max_b(exp_max, v_i32_max_b(e1, e2));
                a.v1 = v_f32_sel_eq_i32_b(e1, exp_mask, 0.0f, a.v1);
                a.v2 = v_f32_sel_eq_i32_b(e2, exp_mask, 0.0f, a.v2);
                const bfloat128 ob = v_convert_f32_to_bf16_all_b(a, SW_RHNE);
                v_bf16_st_tnsr(rc, scaled, ob);
                mx = (q == 0) ? ob : v_bf16_max_b(mx, ob);
            }
            const float128 mf = v_convert_bf16_to_f32_all_b(mx);
            const float64 m = REDUCE_MAX64(v_f32_max_b(mf.v1, mf.v2), P8, P4, P2, P1);
            const int64 emax = REDUCE_MAX_I(exp_max, P8, P4, P2, P1);
            const float64 nf_vec = v_f32_sel_eq_i32_b(emax, exp_mask, 1.0f, sx_nf ? 1.0f : 0.0f);
            int5 o = {0, 0, b, r, 0};
            v_f32_st_tnsr(o, bm, m);
            o[1] = 1;
            v_f32_st_tnsr(o, bm, nf_vec);
        }
    }
}

#elif defined(SAMP_BMAX_RAW)
void main(tensor raw, tensor bm)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    LANE_PATS
    const int V = get_dim_size(raw, 0);
    const int64 exp_mask = EXP_MASK_I;

    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int nv = (V - b * BLK) / 128;
            if (nv > 8) nv = 8;
            int64 exp_max = 0;
            float64 m1 = NEGF_EXCL, m2 = NEGF_EXCL;
#pragma unroll 4
            for (int q = 0; q < nv; ++q) {
                const int5 rc = {b * BLK + 128 * q, r, 0, 0, 0};
                float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw));
                const int64 e1 = v_i32_and_b(as_int64(f.v1), exp_mask);
                const int64 e2 = v_i32_and_b(as_int64(f.v2), exp_mask);
                exp_max = v_i32_max_b(exp_max, v_i32_max_b(e1, e2));
                f.v1 = v_f32_sel_eq_i32_b(e1, exp_mask, NEGF_EXCL, f.v1);
                f.v2 = v_f32_sel_eq_i32_b(e2, exp_mask, NEGF_EXCL, f.v2);
                m1 = (q == 0) ? f.v1 : v_f32_max_b(m1, f.v1);
                m2 = (q == 0) ? f.v2 : v_f32_max_b(m2, f.v2);
            }
            const float64 m = REDUCE_MAX64(v_f32_max_b(m1, m2), P8, P4, P2, P1);
            const int64 emax = REDUCE_MAX_I(exp_max, P8, P4, P2, P1);
            const float64 nf_vec = v_f32_sel_eq_i32_b(emax, exp_mask, 1.0f, 0.0f);
            int5 o = {0, 0, b, r, 0};
            v_f32_st_tnsr(o, bm, m);
            o[1] = 1;
            v_f32_st_tnsr(o, bm, nf_vec);
        }
    }
}

#elif defined(SAMP_INIT)
void main(tensor bm, tensor st)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int NB = get_dim_size(bm, 2);

    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        float64 m = NEGF, nf = 0.0f;
        if ((NB & 3) == 0) {
            for (int b = 0; b < NB; b += 4) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int5 c = {0, 0, b + j, r, 0};
                    m = v_f32_max_b(m, v_f32_ld_tnsr_b(c, bm));
                    c[1] = 1;
                    nf = v_f32_max_b(nf, v_f32_ld_tnsr_b(c, bm));
                }
            }
        } else {
            for (int b = 0; b < NB; ++b) {
                m = v_f32_max_b(m, v_f32_ld_tnsr_b((int5){0, 0, b, r, 0}, bm));
                nf = v_f32_max_b(nf, v_f32_ld_tnsr_b((int5){0, 1, b, r, 0}, bm));
            }
        }
        const float64 z = 0.0f;
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            int5 o = {0, f, r, 0, 0};
            float64 val = (f == 4) ? m : ((f == 5) ? nf : z);
            v_f32_st_tnsr(o, st, val);
        }
    }
}

#elif defined(SAMP_PART)
void main(tensor logits, tensor ctrl, tensor st, tensor bm, tensor part, int it, int role)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int V = get_dim_size(logits, 0);
    const float invT = ldf_ctrl(ctrl, 0);
    const int fl = ldi(ctrl, 11);
    const int tact = TACTIVE(role, fl);
    const int phaseB = it >= NIT;

    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const float m = ldf(st, 0, 4, r, 0);
        const float nf = ldf(st, 0, 5, r, 0);
        int lo, hi, done;
        BRACKET_CTRL(it, st, r, m, ctrl, tact, lo, hi, done);
        if (nf != 0.0f) done = 1;
        if (done) {
#pragma unroll 8
            for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
                v_f32_st_tnsr((int5){0, b, r, 0, 0}, part, (float64)0.0f);
            continue;
        }
        float tv[NTH];
        {
            const int n = hi - lo + 1;
            const int s = (n + NTH - 1) / NTH;
            for (int j = 0; j < NTH; ++j) {
                if (n <= NTH) {
                    tv[j] = j < n ? val_of_key(lo + j) : PINF;
                } else {
                    int t = lo + j * s;
                    if (t > 65535) t = 65535;
                    tv[j] = val_of_key(t);
                }
            }
        }
        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            int5 o = {0, b, r, 0, 0};
            if (ldf(bm, 0, 0, b, r) < tv[0]) {
                float64 z = 0.0f;
                v_f32_st_tnsr(o, part, z);
                continue;
            }
            int nv = (V - b * BLK) / 128;
            if (nv > 8) nv = 8;
            float128 count[NTH / 2];
#pragma unroll
            for (int j = 0; j < NTH / 2; ++j) {
                count[j].v1 = 0.0f;
                count[j].v2 = 0.0f;
            }
            for (int q = 0; q < nv; ++q) {
                int5 c = {b * BLK + 128 * q, r, 0, 0, 0};
                const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, logits));
                float64 even = 1.0f, odd = 1.0f;
                if (phaseB) {
                    even = VEXP(v_f32_max_b((f.v1 - m) * invT, -30.0f));
                    odd = VEXP(v_f32_max_b((f.v2 - m) * invT, -30.0f));
                }
#pragma unroll
                for (int j = 0; j < NTH / 2; ++j) {
                    count[j] = v_f32_add_x2_b(count[j], v_f32_sel_geq_f32_b(f.v1, tv[2 * j], even, 0.0f),
                                                         v_f32_sel_geq_f32_b(f.v1, tv[2 * j + 1], even, 0.0f));
                    count[j] = v_f32_add_x2_b(count[j], v_f32_sel_geq_f32_b(f.v2, tv[2 * j], odd, 0.0f),
                                                         v_f32_sel_geq_f32_b(f.v2, tv[2 * j + 1], odd, 0.0f));
                }
            }
            float64 a[NTH];
#pragma unroll
            for (int j = 0; j < NTH / 2; ++j) {
                a[2 * j] = count[j].v1;
                a[2 * j + 1] = count[j].v2;
            }
            // Each reduction releases one lane bit for a threshold index.
            // Keep the same dual-group and shuffle order as REDUCE_SUM64.
#pragma unroll
            for (int j = 0; j < NTH; ++j) {
                a[j] += MOVDG_F(a[j], 1, 2, 3, 0, a[j]);
                a[j] += MOVDG_F(a[j], 2, 3, 0, 1, a[j]);
                a[j] += v_f32_shuffle_b(a[j], P8, 0, a[j]);
            }
#define MERGE(n, pat) do { \
    _Pragma("unroll") \
    for (int j = 0; j < n; ++j) { \
        a[j] = v_f32_sel_eq_i32_b(lane & n, 0, a[j], a[j + n]); \
        a[j] += v_f32_shuffle_b(a[j], pat, 0, a[j]); \
    } \
} while (0)
            MERGE(8, P4);
            MERGE(4, P2);
            MERGE(2, P1);
#undef MERGE
            const float64 pairs = v_f32_sel_eq_i32_b(lane & 1, 0, a[0], a[1]);
            const float64 out = v_f32_sel_less_i32_b(lane, NTH, pairs, 0.0f);
            v_f32_st_tnsr(o, part, out);
        }
    }
}

#elif defined(SAMP_RED)
void main(tensor part, tensor ctrl, tensor st, tensor st_out, int it, int role)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int NB = get_dim_size(part, 1);
    const int fl = ldi(ctrl, 11);
    const int tact = TACTIVE(role, fl);
    const int phaseB = it >= NIT;

    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        const float prev = ldf(st, 0, 3, r, 0);
        const float m = ldf(st, 0, 4, r, 0);
        const float nf = ldf(st, 0, 5, r, 0);
        int lo, hi, done;
        BRACKET_CTRL(it, st, r, m, ctrl, tact, lo, hi, done);
        if (nf != 0.0f) done = 1;
        float64 vlo = (float)lo, vhi = (float)hi, vdone = 1.0f;
        float64 vtarget = it > NIT ? prev : 0.0f;
        if (!done) {
            const int n = hi - lo + 1;
            const int s = (n + NTH - 1) / NTH;
            float64 tot = 0.0f;
#pragma unroll 4
            for (int b = 0; b < NB; ++b) {
                int5 c = {0, b, r, 0, 0};
                tot = tot + v_f32_ld_tnsr_b(c, part);
            }
            float64 thr;
            if (!phaseB) {
                thr = (float)ldi(ctrl, 8);
            } else if (it == NIT) {
                vtarget = ldf_ctrl(ctrl, 2) * REDUCE_SUM64(v_f32_sel_eq_i32_b(lane, 0, tot, 0.0f), P8, P4, P2, P1);
                thr = vtarget;
            } else {
                thr = vtarget;
            }
            float64 cnt = REDUCE_SUM64(v_f32_sel_geq_f32_b(tot, thr, 1.0f, 0.0f), P8, P4, P2, P1);
            float64 J = cnt - 1.0f;
            // J is uniform. Only the nonterminal bracket needs its successor.
            const float64 tJ = n <= NTH ? J + (float)lo : v_f32_min_b(J * (float)s + (float)lo, 65535.0f);
            const float64 tJ1 = v_f32_min_b((J + 1.0f) * (float)s + (float)lo, 65535.0f);
            float64 neg = v_f32_sel_less_f32_b(J, 0.0f, 1.0f, 0.0f);
            vlo = v_f32_sel_eq_f32_b(neg, 1.0f, (float)lo, tJ);
            if (n <= NTH) {
                vhi = vlo;
                vdone = 1.0f;
            } else {
                float64 h1 = v_f32_sel_less_f32_b(J, (float)(NTH - 1), tJ1 - 1.0f, (float)hi);
                vhi = v_f32_sel_eq_f32_b(neg, 1.0f, (float)lo, h1);
                vdone = v_f32_sel_eq_f32_b(vlo, vhi, 1.0f, 0.0f);
            }
            if (!phaseB) vtarget = 0.0f;
        }
        const float64 vm = m, vnf = nf, z = 0.0f;
        int5 o = {0, 0, r, 0, 0};
        v_f32_st_tnsr(o, st_out, vlo); o[1] = 1; v_f32_st_tnsr(o, st_out, vhi);
        o[1] = 2; v_f32_st_tnsr(o, st_out, vdone); o[1] = 3; v_f32_st_tnsr(o, st_out, vtarget);
        o[1] = 4; v_f32_st_tnsr(o, st_out, vm); o[1] = 5; v_f32_st_tnsr(o, st_out, vnf);
        o[1] = 6; v_f32_st_tnsr(o, st_out, z); o[1] = 7; v_f32_st_tnsr(o, st_out, z);
    }
}

#elif defined(SAMP_GUMBEL)
#include "samp_block_noise.h"
#if defined(HAS_VMAP)
void main(tensor logits, tensor vocab_map, tensor ctrl, tensor bm, tensor st, tensor gp_z, tensor gp_id, int step_off, int role, int searched)
#else
void main(tensor logits, tensor ctrl, tensor bm, tensor st, tensor gp_z, tensor gp_id, int step_off, int role, int searched)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATS
    const int V = get_dim_size(logits, 0);
    const float invT = ldf_ctrl(ctrl, 0);
    const float d_t  = ldf_ctrl(ctrl, 1);
    const float mpc  = ldf_ctrl(ctrl, 3);
    const unsigned slo = (unsigned)ldi(ctrl, 9);
    const unsigned shi = (unsigned)ldi(ctrl, 10);
    const int flags = ldi(ctrl, 11);
    const unsigned pos0 = (unsigned)ldi(ctrl, 16) + (unsigned)step_off;
    const int noise = !(flags & F_GREEDY) && (role == 0 || (flags & F_COUPLED));
    const int tact = TACTIVE(role, flags);
    const int64 v_big_id = BIG_ID;

    for (int r = idx[1]; r < idx[1] + isz[1]; ++r) {
        const float m = ldf(st, 0, 4, r, 0);
        const float nf = ldf(st, 0, 5, r, 0);
        int tau;
        if (!noise) {
            tau = key_of(m);
        } else {
            tau = (tact && searched) ? (int)ldf(st, 0, 0, r, 0) : key_ceil(m - d_t);
            if (tact && (flags & F_MINP)) {
                int km = key_ceil(m + mpc);
                if (km > tau) tau = km;
            }
        }
        const float thr = val_of_key(tau);
        const unsigned rk = row_key(slo, shi, pos0 + (unsigned)r);

        for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
            float64 bz = NEGF;
            int64 bi = v_big_id;
            if (nf != 0.0f || ldf(bm, 0, 0, b, r) < thr) {
                const int5 o = {0, b, r, 0, 0};
                v_f32_st_tnsr(o, gp_z, bz);
                v_i32_st_tnsr(o, gp_id, bi);
                continue;
            }
            int nv = (V - b * BLK) / 128;
            if (nv > 8) nv = 8;
#ifdef HAS_VMAP
            if (noise) block_noise(rk, b * BLK, nv, vocab_map);
#else
            if (noise) block_noise(rk, b * BLK, nv, lane);
#endif
            for (int q = 0; q < nv; ++q) {
                const int base = b * BLK + 128 * q;
                const int5 c = {base, r, 0, 0, 0};
                const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, logits));
#if defined(HAS_VMAP)
                const int5 mc0 = {base, 0, 0, 0, 0};
                const int5 mc1 = {base + 64, 0, 0, 0, 0};
                const int64 id_even = v_i32_ld_tnsr_b(mc0, vocab_map);
                const int64 id_odd  = v_i32_ld_tnsr_b(mc1, vocab_map);
#else
                const int64 id_even = lane * 2 + base;
                const int64 id_odd  = id_even + 1;
#endif
                float64 z0 = (f.v1 - m) * invT;
                float64 z1 = (f.v2 - m) * invT;
                if (noise) {
                    z0 += NOISE[2 * q];
                    z1 += NOISE[2 * q + 1];
                }
                z0 = v_f32_sel_geq_f32_b(f.v1, thr, z0, NEGF_EXCL);
                z1 = v_f32_sel_geq_f32_b(f.v2, thr, z1, NEGF_EXCL);
                const int64 tie0 = v_i32_sel_eq_f32_b(z0, bz, v_i32_min_b(id_even, bi), bi);
                bi = v_i32_sel_grt_f32_b(z0, bz, id_even, tie0);
                bz = v_f32_max_b(z0, bz);
                const int64 tie1 = v_i32_sel_eq_f32_b(z1, bz, v_i32_min_b(id_odd, bi), bi);
                bi = v_i32_sel_grt_f32_b(z1, bz, id_odd, tie1);
                bz = v_f32_max_b(z1, bz);
            }
            const float64 zm = REDUCE_MAX64(bz, P8, P4, P2, P1);
            const int64 im = REDUCE_MIN_I(v_i32_sel_eq_f32_b(bz, zm, bi, v_big_id), P8, P4, P2, P1);
            const int5 o = {0, b, r, 0, 0};
            v_f32_st_tnsr(o, gp_z, zm);
            v_i32_st_tnsr(o, gp_id, im);
        }
    }
}

#elif defined(SAMP_FINAL)
void main(tensor gp_z, tensor gp_id, tensor st, tensor tokens)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int NB = get_dim_size(gp_z, 1);
    const int64 v_big_id = BIG_ID;

    for (int r = idx[0]; r < idx[0] + isz[0]; ++r) {
        const float nf = ldf(st, 0, 5, r, 0);
        // Reduce two independent block streams. Equal maxima choose
        // the smallest vocabulary ID, including across the streams.
        float64 best = NEGF, other = NEGF;
        int64 bi = v_big_id, oi = v_big_id;
        int b = 0;
#pragma unroll 4
        for (; b + 1 < NB; b += 2) {
            const int5 c = {0, b, r, 0, 0}, d = {0, b + 1, r, 0, 0};
            const float64 z = v_f32_ld_tnsr_b(c, gp_z), w = v_f32_ld_tnsr_b(d, gp_z);
            const int64 id = v_i32_ld_tnsr_b(c, gp_id), jd = v_i32_ld_tnsr_b(d, gp_id);
            const int64 tie = v_i32_sel_eq_f32_b(z, best, v_i32_min_b(id, bi), bi);
            const int64 tie2 = v_i32_sel_eq_f32_b(w, other, v_i32_min_b(jd, oi), oi);
            bi = v_i32_sel_grt_f32_b(z, best, id, tie);
            oi = v_i32_sel_grt_f32_b(w, other, jd, tie2);
            best = v_f32_max_b(z, best);
            other = v_f32_max_b(w, other);
        }
        if (b < NB) {
            const int5 c = {0, b, r, 0, 0};
            const float64 z = v_f32_ld_tnsr_b(c, gp_z);
            const int64 id = v_i32_ld_tnsr_b(c, gp_id);
            const int64 tie = v_i32_sel_eq_f32_b(z, best, v_i32_min_b(id, bi), bi);
            bi = v_i32_sel_grt_f32_b(z, best, id, tie);
            best = v_f32_max_b(z, best);
        }
        const int64 tie = v_i32_sel_eq_f32_b(other, best, v_i32_min_b(oi, bi), bi);
        bi = v_i32_sel_grt_f32_b(other, best, oi, tie);
        int64 out = v_i32_sel_eq_i32_b(bi, v_big_id, 0, bi);
        if (nf != 0.0f) {
            out = 0;
        }
        const int5 o = {0, r, 0, 0, 0};
        v_i32_st_tnsr(o, tokens, out);
    }
}
#endif
#endif
