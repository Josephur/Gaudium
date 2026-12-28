// Direct DFlash2 drafter: BF16 to FP32, exact, in element order. A BF16 value
// is the upper half of its FP32 value, so no arithmetic is involved and every
// encoding keeps its bits. Both operands are bound as flat views of the same
// length, a multiple of 128. One point is one block of 128 elements.

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    #pragma unroll 8
    for (int i = off[0]; i < off[0] + size[0]; ++i) {
        int5 c = {128 * i, 0, 0, 0, 0};
        const bfloat128 v = v_bf16_ld_tnsr_b(c, x);
        // Widen the encodings as unsigned integers, including NaN payloads.
        const uint128 lanes = convert_ushort128_to_uint128(*(const ushort128 *)&v, SW_LINEAR);
        v_u32_st_tnsr(c, y, lanes.v1 << 16);
        c[0] += 64;
        v_u32_st_tnsr(c, y, lanes.v2 << 16);
    }
}
