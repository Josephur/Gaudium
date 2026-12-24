// gaudium_qsa_pack: where the softmax of prompt rows (gaudium_qsa_flat_softmax -DPACKED) puts the scores a row picked, so that it takes
// the exponential of few vectors and not of every position up to the row's own.
//  in0 qbm int32 {64, NBW, T}: the picked blocks of gaudium_qsa_select -DBITMAP: block 2048 s + 64 i + k is bit k of lane i of vector s,
//      block 2048 s + 64 i + 32 + k bit k of lane 32 + i (a word is the 32 blocks of a 128-position page)
//  in1 cursor int32 {1}
//  out0 plan int32 {64, 1 + NS, T}: vector 0 = the row's number of bins in lane 0 (0: the row is not packed). Lane l of vector 1 + s is
//      page 64 s + l: the bins of its two vectors of 64 positions, times 256, the first in the low half of the word and the other in
//      the high half
//  A row at p = cursor + t attends to its picked blocks and to the positions p & ~3 .. p of the block behind them, which the picks do
//  not name. Two vectors of 64 positions may share a bin when no block of four lanes is attended in both, so a bin gives every lane at
//  most one score. A vector goes to the first of the last WINDOW bins of its class (the vector's number modulo 8) that it fits, or to a
//  new one: eight vectors in a row never meet in a bin, so a loop over eight of them reads each bin before it writes any.
//  Rows with p + 1 <= dense (qsel and qbm are not written for them) and rows of more than MAXBINS bins are not packed.
//  64 rows at a time, a row to a lane.
//  scalars: dense.   Index space {ceil(T / 64)}.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define MAXBINS 128
#define VEC 256
// local memory: two squares of 64 words by 64 rows, the picks and the plan, and of every class the blocks and the numbers of its last
// WINDOW = 4 bins and how many it opened
#define PICKS 0
#define PLAN (64 * VEC)
#define STATE (128 * VEC)
#define CLASS (9 * VEC)
__local__ int64 room[128 + 8 * 9];   // (declared, so that the compiler keeps what it spills out of it)
#define LD(a_) v_i32_ld_l_v_b((unsigned)room + (a_))
#define ST(a_, x_) v_i32_st_l_v((unsigned)room + (a_), (x_))
// a step of the transposition of the square at q_: the lanes with bit s_ of vector a_ change places with those without it of vector a_ + s_
#define STEP(q_, s_, SW_) for (int _a = 0; _a < 64; ++_a) if ((_a & (s_)) == 0) { \
        const int64 _x = LD((q_) + _a * VEC), _y = LD((q_) + (_a + (s_)) * VEC), _b = lane & (s_); \
        const int64 _xs = SW_(_x), _ys = SW_(_y); \
        ST((q_) + _a * VEC, v_i32_sel_eq_i32_b(_b, 0, _x, _ys)); ST((q_) + (_a + (s_)) * VEC, v_i32_sel_eq_i32_b(_b, 0, _xs, _y)); }
#define X32(x_) MOVDG_ALLI(x_, 2, 3, 0, 1)
#define X16(x_) MOVDG_ALLI(x_, 1, 0, 3, 2)
#define X8(x_) v_i32_shuffle_b(x_, P8, 0, x_)
#define X4(x_) v_i32_shuffle_b(x_, P4, 0, x_)
#define X2(x_) v_i32_shuffle_b(x_, P2, 0, x_)
#define X1(x_) v_i32_shuffle_b(x_, P1, 0, x_)
#define TRANSPOSE(q_) { STEP(q_, 32, X32) STEP(q_, 16, X16) STEP(q_, 8, X8) STEP(q_, 4, X4) STEP(q_, 2, X2) STEP(q_, 1, X1) }
// A bin's blocks: bits 0..15, and bit 16 while no vector opened it, which every vector brings along, so that nothing fits there.
#define UNUSED 0x10000
#define FIT(c_, x_, id_) int64 id_; { const int _s = STATE + (c_) * CLASS; const int64 _x = (x_), _xx = _x | UNUSED; \
        int64 _o0 = LD(_s), _o1 = LD(_s + VEC), _o2 = LD(_s + 2 * VEC), _o3 = LD(_s + 3 * VEC); \
        int64 _i0 = LD(_s + 4 * VEC), _i1 = LD(_s + 5 * VEC), _i2 = LD(_s + 6 * VEC), _i3 = LD(_s + 7 * VEC); const int64 _n = LD(_s + 8 * VEC); \
        int64 _at = 4; \
        _at = v_i32_sel_eq_i32_b(_o3, _xx, 3, _at, SW_MASK_EQ_ZERO); _at = v_i32_sel_eq_i32_b(_o2, _xx, 2, _at, SW_MASK_EQ_ZERO); \
        _at = v_i32_sel_eq_i32_b(_o1, _xx, 1, _at, SW_MASK_EQ_ZERO); _at = v_i32_sel_eq_i32_b(_o0, _xx, 0, _at, SW_MASK_EQ_ZERO); \
        const int64 _new = v_i32_sel_eq_i32_b(_at, 4, 1, 0), _keep = _new - 1; \
        _at = v_i32_sel_eq_i32_b(_at, 4, _n & 3, _at); \
        const int64 _j0 = v_i32_sel_eq_i32_b(_new, 1, total, _i0), _j1 = v_i32_sel_eq_i32_b(_new, 1, total, _i1), \
                    _j2 = v_i32_sel_eq_i32_b(_new, 1, total, _i2), _j3 = v_i32_sel_eq_i32_b(_new, 1, total, _i3); \
        _o0 = v_i32_sel_eq_i32_b(_at, 0, (_o0 & _keep) | _x, _o0); _i0 = v_i32_sel_eq_i32_b(_at, 0, _j0, _i0); \
        _o1 = v_i32_sel_eq_i32_b(_at, 1, (_o1 & _keep) | _x, _o1); _i1 = v_i32_sel_eq_i32_b(_at, 1, _j1, _i1); \
        _o2 = v_i32_sel_eq_i32_b(_at, 2, (_o2 & _keep) | _x, _o2); _i2 = v_i32_sel_eq_i32_b(_at, 2, _j2, _i2); \
        _o3 = v_i32_sel_eq_i32_b(_at, 3, (_o3 & _keep) | _x, _o3); _i3 = v_i32_sel_eq_i32_b(_at, 3, _j3, _i3); \
        id_ = v_i32_sel_eq_i32_b(_at, 0, _i0, v_i32_sel_eq_i32_b(_at, 1, _i1, v_i32_sel_eq_i32_b(_at, 2, _i2, _i3))); \
        total = total + _new; \
        ST(_s, _o0); ST(_s + VEC, _o1); ST(_s + 2 * VEC, _o2); ST(_s + 3 * VEC, _o3); \
        ST(_s + 4 * VEC, _i0); ST(_s + 5 * VEC, _i1); ST(_s + 6 * VEC, _i2); ST(_s + 7 * VEC, _i3); ST(_s + 8 * VEC, _n + _new); }

void main(tensor qbm, tensor cursor, tensor plan, int dense)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    const int T = get_dim_size(plan, 2), NS = get_dim_size(plan, 1) - 1;
    for (int g = idx[0]; g < idx[0] + isz[0]; ++g) {
        const int t0 = 64 * g, rows = T - t0 < 64 ? T - t0 : 64, last = cur + t0 + rows;
        // the positions a row sees, its whole blocks, and the bit of the open block behind them
        const int64 see = lane + (cur + t0 + 1), blocks = v_i32_shr_b(see, 2);
        const int64 open = v_i32_sel_eq_i32_b(see, 3, 0, 1, SW_MASK_EQ_ZERO);
        int64 total = 0;
        for (int c = 0; c < 8; ++c) for (int i = 0; i < 9; ++i) ST(STATE + c * CLASS + i * VEC, i < 4 ? (int64)UNUSED : (int64)0);
        for (int s = 0; s < NS; ++s) {
            const int pages = (last + 127) / 128 - 64 * s;   // of this vector that some row of the box sees
            for (int r = 0; r < 64; ++r) {
                int64 x = 0;
                if (r < rows && pages > 0) { int5 qc = {0, s, t0 + r, 0, 0}; x = v_i32_ld_tnsr_b(qc, qbm); }
                ST(PICKS + r * VEC, x);
            }
            TRANSPOSE(PICKS)
            // (the word of page 2 h + o lies in lane 32 o + h)
            for (int pair = 0; pair < 32; ++pair) {
                for (int o = 0; o < 2; ++o) {
                    const int pg = 2 * pair + o;
                    int64 w = LD(PICKS + (pair + 32 * o) * VEC);
                    // a row's blocks end at its open one, whatever a longer or an earlier row left behind them
                    const int64 left = blocks - 32 * (64 * s + pg);
                    const int64 some = v_i32_shl_b((int64)1, v_i32_max_b(left, 0)),
                                in = v_i32_sel_less_i32_b(left, 32, v_i32_sel_less_i32_b(left, 0, 0, some - 1), -1);
                    const int64 tail = v_i32_sel_less_i32_b(left, 32, v_i32_sel_less_i32_b(left, 0, 0, v_i32_sel_eq_i32_b(open, 1, some, 0)), 0);
                    w = (w & in) | tail;
                    const uint64 hi = v_u32_shr_b(*(uint64*)&w, 16);
                    FIT((2 * pg) & 7, w & 0xFFFF, a)
                    FIT((2 * pg + 1) & 7, *(const int64*)&hi, b)
                    ST(PLAN + pg * VEC, v_i32_shl_b(a & (MAXBINS - 1), 8) | v_i32_shl_b(b & (MAXBINS - 1), 24));
                }
            }
            TRANSPOSE(PLAN)
            for (int r = 0; r < rows; ++r) { int5 pc = {0, 1 + s, t0 + r, 0, 0}; v_i32_st_tnsr(pc, plan, LD(PLAN + r * VEC)); }
        }
        ST(PLAN, v_i32_sel_grt_i32_b(see, dense, v_i32_sel_leq_i32_b(total, MAXBINS, total, 0), 0));
        for (int i = 1; i < 64; ++i) ST(PLAN + i * VEC, 0);
        TRANSPOSE(PLAN)
        for (int r = 0; r < rows; ++r) { int5 pc = {0, 0, t0 + r, 0, 0}; v_i32_st_tnsr(pc, plan, LD(PLAN + r * VEC)); }
    }
}
