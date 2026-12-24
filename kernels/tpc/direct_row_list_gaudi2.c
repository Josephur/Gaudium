// direct_row_list: the KEPT largest scores of each of the 128 lanes of a logits row, with the number of the vector
// each came from, the largest score left out and the smallest score of the lane. The host draws a token from this list
// instead of the whole row: every token above the largest score left out is in it.
//
// in0  x    bf16 {128 * VB, T}
// out0 list 16-bit words {128, 2 * KEPT + 2, T}: planes 0.. are keys, the largest first, planes KEPT.. the vector
//      numbers (token = 128 * number + lane), then the largest key left out, then the smallest key of the lane.
// A key is a score's bits as int16, its low 15 turned when the sign is set: keys order as the scores do, -0 below +0,
// and every number that is not finite lies outside -32640..32639. -32768 is an empty place.
// index space {T}, one row a point. scalar: VB.
#define KEPT 6
#define EMPTY ((short)-32768)

// The vectors pass a chain of places: the one that entered k vectors ago meets the k-th best of each lane, the larger
// stays, the smaller goes to the next place. The places run last to first, so each reads what the place before it left
// one vector earlier, and none waits for another. A pair holds vector numbers and keys, as sel2 returns them: this way
// the compiler keeps each pair in its registers.
#define PLACE(k, next, key, number) \
    in##next = v_i16_sel2_leq_i16_b(best##k.v2, key, best##k.v1, number); \
    best##k = v_i16_sel2_grt_i16_b(best##k.v2, key, best##k.v1, number);
#define PLACES() { \
    const short128 out = v_i16_min_b(best5.v2, in5.v2); \
    best5 = v_i16_sel2_grt_i16_b(best5.v2, in5.v2, best5.v1, in5.v1); \
    PLACE(4, 5, in4.v2, in4.v1) PLACE(3, 4, in3.v2, in3.v1) PLACE(2, 3, in2.v2, in2.v1) PLACE(1, 2, in1.v2, in1.v1) \
    PLACE(0, 1, key, number) \
    rest = v_i16_max_b(rest, out); }

void main(tensor x, tensor list, int VB)
{
    const int5 ix = get_index_space_offset();
    const int5 isz = get_index_space_size();

    for (int t = ix[0]; t < ix[0] + isz[0]; ++t) {
        short256 none;
        none.v1 = 0;
        none.v2 = EMPTY;
        short256 best0 = none, best1 = none, best2 = none, best3 = none, best4 = none, best5 = none;
        short256 in1 = none, in2 = none, in3 = none, in4 = none, in5 = none;
        short128 key = EMPTY, number = -1, rest = EMPTY, low = 32767;
        int5 c = {0, t, 0, 0, 0};
#pragma loop_taken
        for (int v = 0; v < VB; ++v) {
            PLACES()
            const short128 bits = (short128)v_bf16_ld_tnsr_b(c, x);
            c[0] += 128;
            key = v_i16_sel_less_i16_b(bits, 0, bits ^ 0x7FFF, bits);
            low = v_i16_min_b(low, key);
            number = number + 1;
        }
#pragma loop unroll(disable)
        for (int v = 0; v < KEPT; ++v) {  // the last vectors on their way
            PLACES()
            key = EMPTY;
        }
        int5 o = {0, 0, t, 0, 0};
#define OUT(v) { v_i16_st_tnsr(o, list, v); o[1] += 1; }
        OUT(best0.v2) OUT(best1.v2) OUT(best2.v2) OUT(best3.v2) OUT(best4.v2) OUT(best5.v2)
        OUT(best0.v1) OUT(best1.v1) OUT(best2.v1) OUT(best3.v1) OUT(best4.v1) OUT(best5.v1)
        OUT(rest) OUT(low)
    }
}
