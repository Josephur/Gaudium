// Direct DFlash2 drafter: BF16 to FP32, exact, in element order. A BF16 value
// is the upper half of its FP32 value, so no arithmetic is involved and every
// encoding keeps its bits. Both operands are bound as flat views of the same
// length, a multiple of 128. One point is one block of 128 elements.
#include "direct_df_lanes.h"

// 32 lanes of `even` and of `odd`, from dual groups `from` and `from + 1`,
// interleaved into 64 lanes.
#define DF_CAST_HALF(a, b)                                                  \
    ({                                                                      \
        int64 z_ = DF_MOVE(even, a, a, b, b, 0b01, 0b00, 0b01, 0b00, even); \
        z_ = DF_MOVE(even_swapped, a, a, b, b, 0b00, 0b01, 0b00, 0b01, z_); \
        z_ = DF_MOVE(odd_swapped, a, a, b, b, 0b10, 0b00, 0b10, 0b00, z_);  \
        z_ = DF_MOVE(odd, a, a, b, b, 0b00, 0b10, 0b00, 0b10, z_);          \
        df_weave(z_, lanes);                                               \
    })

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const df_lanes lanes = df_lanes_init();
    for (int i = off[0]; i < off[0] + size[0]; ++i) {
        int5 c = {128 * i, 0, 0, 0, 0};
        const bfloat128 v = v_bf16_ld_tnsr_b(c, x);
        // A 32-bit lane holds elements 2j (its lower half) and 2j + 1.
        const int64 pairs = *(const int64 *)&v;
        const int64 even = pairs << 16;                 // elements 0, 2, ..., 126 as FP32
        const int64 odd = pairs & (int)0xFFFF0000;      // elements 1, 3, ..., 127 as FP32
        const int64 even_swapped = df_swap(even, lanes), odd_swapped = df_swap(odd, lanes);
        v_i32_st_tnsr(c, y, DF_CAST_HALF(0, 1));
        c[0] += 64;
        v_i32_st_tnsr(c, y, DF_CAST_HALF(2, 3));
    }
}
