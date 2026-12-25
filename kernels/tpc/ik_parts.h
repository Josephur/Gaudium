// Where a head's part of an attention's answer lies, which its value products left.
//   {128, R, B}          a product a head: page and head b, row r at {0, r, b}
//   {64 J, R, J / 2, 2, P}   P products of J heads each, which stored only the two blocks on their diagonal: head b of all is the
//                        (b mod J / 2)th of block (b div J / 2) mod 2 of product b div J, and the channels it has there are its own
// `x_`: the tensor;  PART_FORM first, then PART_AT(row, b): the coordinates of the head's first channel.
#define PART_FORM(x_) const int _halved = get_dim_size(x_, 3) == 2, _hw = _halved ? get_dim_size(x_, 2) : 1;
#define PART_AT(row_, b_) ({ const int _b = (b_), _q = _b / _hw, _i = _b - _q * _hw; int5 _c = {0, (row_), _b, 0, 0}; \
    if (_halved) { _c[0] = 128 * _i; _c[2] = _i; _c[3] = _q & 1; _c[4] = _q >> 1; } _c; })
#define LDPART(x_, row_, b_) ({ int5 _p = PART_AT(row_, b_); float128 _v; _v.v1 = v_f32_ld_tnsr_b(_p, x_); _p[0] += 64; _v.v2 = v_f32_ld_tnsr_b(_p, x_); _v; })
