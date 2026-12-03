// gaudium_moe_expand: the routed experts a pass reads, expanded from the layer's packed expert store into BF16 matrices (the
// packed expert tier, gaudium/src/engine/moe.rs). The store keeps an FP8 checkpoint's own codes and block scales, one byte per
// weight; the expert-select node reads BF16. The expansion is the load-time one bit for bit:
// W = bf16_rne(code * scale), a zero as +0, with code = e4m3 (bias 7, largest finite 448, the checkpoint's format), scale = the BF16 scale of
// the code's 128 x 128 block.
//   in0  codes  u8 {D0, D1, S}              D0 = columns (the GEMM's input), D1 = rows
//   in1  scales bf16 {D0 / 128, D1 / 128, E}
//   in2  src    i32 {U}                     where entry u's codes are: an index of `codes`, -1 = none (nothing is written)
//                                           An entry whose expert is outside the scales (the router's id for a row of NaN logits) is
//                                           skipped as well: a scalar load has no bounds, and would read past the tensor
//   in3  who    i32 {U}                     the expert entry u holds: the index of its scales
//   out0 W      bf16 {D0, D1, U}
// -DTWO: a fifth input codes2 u8 {D0, D1, X}; a source index past S names its entry src - S (the prefill of a layer whose
// experts are part in slots, part staged).
// -DDST: `src` is the expert's own index of codes and scales alike, and in3 is dst i32 {U}: the entry of W (which has S' of them) that
// the expert is expanded into; the entries no dst names keep what they hold (the BF16 slots of the hot experts, moe_hot_gaudi2.c).
// A code has 4 significant bits and a scale 8, so the BF16 multiply rounds an exact 12-bit product once. Index space {D1 / 8}: one
// point = 8 rows of every entry, so the cores share whichever entries are named. D0 is 512 or a multiple of 1024, at most 4096.
#define MAXB 32   // blocks along D0 (VLM: one splat per block)

// 128 codes (zero-extended, one per lane) of one block: magnitude in bf16, exactly, then the product with the scale, negated
// for the codes with the sign bit (a zero weight is +0 whatever its code's sign: the multiplier drops a zero's sign).
static inline bfloat128 expand(ushort128 c, bfloat128 s)
{
    const ushort128 mag = (c << 4) & 0x7f0;                 // exponent and mantissa at their bf16 places, bias 7
    const ushort128 nb = mag + 0x3c00;                      // bias 7 -> 127
    const bfloat128 n = *(const bfloat128*)&nb;
    const bfloat128 d = v_bf16_mac_b(n, (bfloat128)2.0bf, (bfloat128)-0.015625bf);   // a subnormal code m is 2^-7 (1 + m / 8) here: 2 (that - 2^-7)
    const bfloat128 v = v_bf16_sel_less_u16_b(mag, 0x80, d, n);
    const bfloat128 ss = v_bf16_sel_geq_u16_b(c, 0x80, -s, s);
    return v_bf16_mul_b(v, ss);
}

#define PAIR_LD(q, j, r) const ushort256 w##q = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(((int5){128 * (j), r, e, 0, 0}), CODES), SW_LINEAR);
#define PAIR_ST(q, j, r) { int5 oc = {128 * (j), r, OUT, 0, 0}; v_bf16_st_tnsr(oc, W, expand(w##q.v1, sp[j])); oc[0] += 128; v_bf16_st_tnsr(oc, W, expand(w##q.v2, sp[(j) + 1])); }
#define STEP4(j0, j1, j2, j3, ra, rb) { PAIR_LD(0, j0, ra) PAIR_LD(1, j1, ra) PAIR_LD(2, j2, rb) PAIR_LD(3, j3, rb) \
                                        PAIR_ST(0, j0, ra) PAIR_ST(1, j1, ra) PAIR_ST(2, j2, rb) PAIR_ST(3, j3, rb) }

#ifdef DST
#define OUT d
#else
#define OUT u
#endif

// rows [r0, r1) of one entry, block row by block row (a point's rows lie in one)
#define EXPAND_ENTRY \
    for (int rb = r0; rb < r1; ) { \
        const int b = rb >> 7, re = r1 < 128 * b + 128 ? r1 : 128 * b + 128; \
        for (int j = 0; j < NB; ++j) { \
            const bf16 s = s_bf16_ld_g(gen_addr(((int5){j, b, x, 0, 0}), scales)); \
            sp[j] = (bfloat128)s; \
        } \
        /* four loads (eight 128-column blocks) at a time: half of a 2048-column row, or two rows of 512 columns */ \
        if (NB >= 8) { \
            for (int r = rb; r < re; ++r) \
                for (int j = 0; j < NB; j += 8) STEP4(j, j + 2, j + 4, j + 6, r, r) \
        } else { \
            for (int r = rb; r < re; r += 2) STEP4(0, 2, 0, 2, r, r + 1) \
        } \
        rb = re; \
    }

#ifdef TWO
void main(tensor codes, tensor scales, tensor src, tensor who, tensor codes2, tensor W)
#else
void main(tensor codes, tensor scales, tensor src, tensor who, tensor W)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int r0 = 8 * off[0], r1 = r0 + 8 * sz[0];
    const int U = get_dim_size(src, 0);
    const int D0 = get_dim_size(codes, 0);
    const int NB = D0 >> 7;
    const int E = get_dim_size(scales, 2);
    bfloat128 sp[MAXB];
#ifdef TWO
    const int S = get_dim_size(codes, 2);
#endif
    for (int u = 0; u < U; ++u) {
        const int e0 = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), src));
        if (e0 < 0) continue;
#ifdef DST
        const int x = e0, d = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
#else
        const int x = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
#endif
        if (x < 0 || x >= E) continue;
#ifdef TWO
        if (e0 >= S) {
            const int e = e0 - S;
#define CODES codes2
            EXPAND_ENTRY
#undef CODES
            continue;
        }
#endif
        const int e = e0;
#define CODES codes
        EXPAND_ENTRY
#undef CODES
    }
}
