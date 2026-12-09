// gaudium_moe_ar_expand / gaudium_moe_ar_expandd: mixed-precision AutoRound sub-4-bit (2/3/4-bit)
// routed MoE expert expansion into BF16 scratch or hot BF16 slots (issue #295).
//
// Each weight is dequantized bit-for-bit as:
//   W = bf16_rne((q - z) * scale)
// using the exact IEEE BF16 integer identity: for q, z in [0, 15],
//   (0x4300 | q) == bf16(128.0 + q), (0x4300 | z) == bf16(128.0 + z),
// so bf16(128.0 + q) - bf16(128.0 + z) == bf16(q - z) with zero rounding error,
// followed by a single bf16 multiply by the group scale (3 VPU instructions per 128 weights).
//
// Tensors:
//   in0  codes  u8   {D0 * BITS / 8, D1, S}   packed superblocks of 512 weights along D0
//   in1  scales bf16 {D0 / G, D1, E}          per-row per-group BF16 scales (G in {32, 64, 128})
//   in2  zeros  u8   {D0 / G, D1, E}          per-row per-group U8 zero-points (0..15)
//   in3  src    i32  {U}                      source expert/slot index in codes (-1 = skip)
//   in4  who    i32  {U}                      expert index for scales/zeros (with -DDST: dst slot in W)
//   out0 W      bf16 {D0, D1, U}              expanded BF16 matrices (with -DDST: {D0, D1, slots})
// Scalar params:
//   param0: G (group_size: 32, 64, or 128)
// Compile flags: -DBITS=2 | -DBITS=3 | -DBITS=4, optional -DDST.
// Index space: {D1 / 8} (8 output rows per point). D0 is a multiple of 512 (512 <= D0 <= 4096).

#ifndef BITS
#define BITS 4
#endif

static inline bf16 load_zoff(tensor zeros, int g, int r, int x)
{
    const unsigned char z = s_u8_ld_g(gen_addr(((int5){g, r, x, 0, 0}), zeros));
    const unsigned short zb = (unsigned short)(0x4300u | (unsigned short)z);
    return *(const bf16*)&zb;
}

static inline bfloat128 dequant128(ushort128 q, bfloat128 sv, bfloat128 zv)
{
    const ushort128 qb = q | (ushort128)0x4300u;
    const bfloat128 qf = *(const bfloat128*)&qb;
    const bfloat128 diff = v_bf16_sub_b(qf, zv);
    return v_bf16_mul_b(diff, sv);
}

static inline void store_chunk(
    tensor scales, tensor zeros, tensor W,
    ushort128 q, ushort128 lane, int c, int r, int x, int out_idx, int G)
{
    bfloat128 sv, zv;
    if (G == 64) {
        const int g0 = 2 * c;
        const bf16 s0 = s_bf16_ld_g(gen_addr(((int5){g0, r, x, 0, 0}), scales));
        const bf16 s1 = s_bf16_ld_g(gen_addr(((int5){g0 + 1, r, x, 0, 0}), scales));
        const bf16 z0 = load_zoff(zeros, g0, r, x);
        const bf16 z1 = load_zoff(zeros, g0 + 1, r, x);
        sv = v_bf16_sel_less_u16_b(lane, 64, (bfloat128)s0, (bfloat128)s1);
        zv = v_bf16_sel_less_u16_b(lane, 64, (bfloat128)z0, (bfloat128)z1);
    } else if (G == 32) {
        const int g0 = 4 * c;
        const bf16 s0 = s_bf16_ld_g(gen_addr(((int5){g0, r, x, 0, 0}), scales));
        const bf16 s1 = s_bf16_ld_g(gen_addr(((int5){g0 + 1, r, x, 0, 0}), scales));
        const bf16 s2 = s_bf16_ld_g(gen_addr(((int5){g0 + 2, r, x, 0, 0}), scales));
        const bf16 s3 = s_bf16_ld_g(gen_addr(((int5){g0 + 3, r, x, 0, 0}), scales));
        const bf16 z0 = load_zoff(zeros, g0, r, x);
        const bf16 z1 = load_zoff(zeros, g0 + 1, r, x);
        const bf16 z2 = load_zoff(zeros, g0 + 2, r, x);
        const bf16 z3 = load_zoff(zeros, g0 + 3, r, x);
        const bfloat128 sv_lo = v_bf16_sel_less_u16_b(lane, 32, (bfloat128)s0, (bfloat128)s1);
        const bfloat128 sv_hi = v_bf16_sel_less_u16_b(lane, 96, (bfloat128)s2, (bfloat128)s3);
        sv = v_bf16_sel_less_u16_b(lane, 64, sv_lo, sv_hi);
        const bfloat128 zv_lo = v_bf16_sel_less_u16_b(lane, 32, (bfloat128)z0, (bfloat128)z1);
        const bfloat128 zv_hi = v_bf16_sel_less_u16_b(lane, 96, (bfloat128)z2, (bfloat128)z3);
        zv = v_bf16_sel_less_u16_b(lane, 64, zv_lo, zv_hi);
    } else {
        // G == 128
        sv = (bfloat128)s_bf16_ld_g(gen_addr(((int5){c, r, x, 0, 0}), scales));
        zv = (bfloat128)load_zoff(zeros, c, r, x);
    }
    v_bf16_st_tnsr(((int5){128 * c, r, out_idx, 0, 0}), W, dequant128(q, sv, zv));
}

static inline void expand_block_512(
    tensor codes, tensor scales, tensor zeros, tensor W,
    ushort128 lane, int m, int r, int e, int x, int out_idx, int G)
{
    const int c0 = 4 * m;
#if BITS == 4
    const uchar256 raw = v_u8_ld_tnsr_b(((int5){256 * m, r, e, 0, 0}), codes);
    const ushort256 u = convert_uchar256_to_ushort256(raw, SW_LINEAR);
    const ushort128 q0 = u.v1 & (ushort128)0x0Fu;
    const ushort128 q1 = u.v1 >> 4;
    const ushort128 q2 = u.v2 & (ushort128)0x0Fu;
    const ushort128 q3 = u.v2 >> 4;
#elif BITS == 3
    const uchar256 raw_lo = v_u8_ld_tnsr_b(((int5){192 * m, r, e, 0, 0}), codes);
    const uchar256 raw_hi = v_u8_ld_tnsr_b(((int5){192 * m + 128, r, e, 0, 0}), codes, SW_UNPACK | SW_UNPCK_4_TO_8);
    const ushort128 lo = convert_uchar256_to_ushort256(raw_lo, SW_LINEAR).v1;
    const ushort128 hi = convert_uchar256_to_ushort256(raw_hi, SW_LINEAR).v1;
    const ushort128 q0 = (lo & (ushort128)3u) | ((hi & (ushort128)1u) << 2);
    const ushort128 q1 = ((lo >> 2) & (ushort128)3u) | ((hi & (ushort128)2u) << 1);
    const ushort128 q2 = ((lo >> 4) & (ushort128)3u) | (hi & (ushort128)4u);
    const ushort128 q3 = (lo >> 6) | ((hi >> 1) & (ushort128)4u);
#elif BITS == 2
    const uchar256 raw = v_u8_ld_tnsr_b(((int5){128 * m, r, e, 0, 0}), codes);
    const ushort128 lo = convert_uchar256_to_ushort256(raw, SW_LINEAR).v1;
    const ushort128 q0 = lo & (ushort128)3u;
    const ushort128 q1 = (lo >> 2) & (ushort128)3u;
    const ushort128 q2 = (lo >> 4) & (ushort128)3u;
    const ushort128 q3 = lo >> 6;
#endif
    store_chunk(scales, zeros, W, q0, lane, c0,     r, x, out_idx, G);
    store_chunk(scales, zeros, W, q1, lane, c0 + 1, r, x, out_idx, G);
    store_chunk(scales, zeros, W, q2, lane, c0 + 2, r, x, out_idx, G);
    store_chunk(scales, zeros, W, q3, lane, c0 + 3, r, x, out_idx, G);
}

void main(tensor codes, tensor scales, tensor zeros, tensor src, tensor who, tensor W, int G)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int r0 = 8 * off[0], r1 = r0 + 8 * sz[0];
    const int U = get_dim_size(src, 0);
    const int D0 = get_dim_size(W, 0);
    const int M = D0 >> 9;
    const int S = get_dim_size(codes, 2);
    const int E = get_dim_size(scales, 2);
#ifdef DST
    const int O = get_dim_size(W, 2);
#endif
    const ushort128 lane = (ushort128)read_lane_id_2b_b();

    for (int u = 0; u < U; ++u) {
        const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), src));
        if (e < 0 || e >= S) continue;
#ifdef DST
        const int x = e;
        const int out_idx = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
        if (out_idx < 0 || out_idx >= O) continue;
#else
        const int x = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
        const int out_idx = u;
#endif
        if (x < 0 || x >= E) continue;

        for (int r = r0; r < r1; ++r) {
#if BITS == 2
            // Two 512-weight superblocks (1024 weights) per 256-byte vector load
            int m = 0;
            for (; m + 1 < M; m += 2) {
                const uchar256 raw = v_u8_ld_tnsr_b(((int5){128 * m, r, e, 0, 0}), codes);
                const ushort256 u2 = convert_uchar256_to_ushort256(raw, SW_LINEAR);
                const int c0 = 4 * m;
                store_chunk(scales, zeros, W, u2.v1 & (ushort128)3u,        lane, c0,     r, x, out_idx, G);
                store_chunk(scales, zeros, W, (u2.v1 >> 2) & (ushort128)3u, lane, c0 + 1, r, x, out_idx, G);
                store_chunk(scales, zeros, W, (u2.v1 >> 4) & (ushort128)3u, lane, c0 + 2, r, x, out_idx, G);
                store_chunk(scales, zeros, W, u2.v1 >> 6,                   lane, c0 + 3, r, x, out_idx, G);
                store_chunk(scales, zeros, W, u2.v2 & (ushort128)3u,        lane, c0 + 4, r, x, out_idx, G);
                store_chunk(scales, zeros, W, (u2.v2 >> 2) & (ushort128)3u, lane, c0 + 5, r, x, out_idx, G);
                store_chunk(scales, zeros, W, (u2.v2 >> 4) & (ushort128)3u, lane, c0 + 6, r, x, out_idx, G);
                store_chunk(scales, zeros, W, u2.v2 >> 6,                   lane, c0 + 7, r, x, out_idx, G);
            }
            if (m < M) {
                expand_block_512(codes, scales, zeros, W, lane, m, r, e, x, out_idx, G);
            }
#else
            for (int m = 0; m < M; ++m) {
                expand_block_512(codes, scales, zeros, W, lane, m, r, e, x, out_idx, G);
            }
#endif
        }
    }
}
