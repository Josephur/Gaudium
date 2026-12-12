// gaudium_steer: one direction projected out of each row of C channels, C any multiple of 128 (docs/steering.md):
//   y = bf16( x - dose (x . r) r )
// in f32 with one rounding: the row and the direction meet in f32, the dot product is an f32 sum and the result is cast back once.
// One index-space member is one row and a row's dot product is accumulated in one fixed order (two accumulators, the even and the
// odd channels of each block of 128, block after block from channel 0), so a row has the same values in a pass of one row, in a
// pass of several rows and in a prefill tile of any size.
// The doses are read from device memory at each pass: the host changes them between two launches without a new recipe. At dose 0
// the result is the row itself (x - 0 r, a bf16 value cast to f32 and back; only the sign of a zero may change).
// The rows are S groups of R rows each (P = R S; a group is one lane's rows of a batched step, or the whole pass), and group s
// takes its dose from column s of the dose tensor: every lane of a step has its own dose.
//  in0 x bf16 {C, P}
//  in1 r f32 {C}, a unit vector, in LANE ORDER inside each block of 128 (lane(c) = c odd ? 64 + c / 2 : c / 2): a plain f32 load of
//      elements 0..63 / 64..127 of a block then matches the deinterleaving bf16 load of the row
//      (v_convert_bf16_to_f32_all_b puts the even channels of a block in v1 and the odd ones in v2).
//  in2 dose f32 {64, S}: column s holds group s's dose in each of its 64 elements (one vector load; no scalar load, no broadcast)
//  out0 y bf16 {C, P}.   index space {R, S}: member (i, s) is row s R + i.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

void main(tensor x, tensor r, tensor dose, tensor y)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(x, 0);
    const int R = get_dim_size(x, 1) / get_dim_size(dose, 1);
    int5 rc = {0, 0, 0, 0, 0};
    for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
    int5 dc = {0, s, 0, 0, 0};
    const float64 d = v_f32_ld_tnsr_b(dc, dose);
    for (int p = s * R + idx[0]; p < s * R + idx[0] + isz[0]; ++p) {
        int5 c = {0, p, 0, 0, 0};
        float64 a1 = 0.f, a2 = 0.f;
        for (int k = 0; k < C; k += 128) {
            c[0] = k; const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            rc[0] = k; const float64 r1 = v_f32_ld_tnsr_b(rc, r); rc[0] = k + 64; const float64 r2 = v_f32_ld_tnsr_b(rc, r);
            a1 = a1 + f.v1 * r1; a2 = a2 + f.v2 * r2;
        }
        // every lane holds the row's dot product after the reduction
        const float64 g = REDUCE64(a1 + a2, P8, P4, P2, P1) * d;
        for (int k = 0; k < C; k += 128) {
            c[0] = k; const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            rc[0] = k; const float64 r1 = v_f32_ld_tnsr_b(rc, r); rc[0] = k + 64; const float64 r2 = v_f32_ld_tnsr_b(rc, r);
            float128 o; o.v1 = f.v1 - g * r1; o.v2 = f.v2 - g * r2;
            v_bf16_st_tnsr(c, y, v_convert_f32_to_bf16_all_b(o));
        }
    }
    }
}
