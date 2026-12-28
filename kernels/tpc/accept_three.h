// Compare the three links of a fully computed chain in parallel. Only
// consecutive matches count. Emit the verify tokens through the bonus.
static inline int accept_three(tensor ids, tensor tokens, tensor emitted)
{
    int verify[4], matches[3];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        verify[i] = s_i32_ld_g(gen_addr((int5){0, i, 0, 0, 0}, tokens));
#pragma unroll
    for (int i = 0; i < 3; ++i)
        matches[i] = verify[i] == s_i32_ld_g(gen_addr((int5){i + 1, 0, 0, 0, 0}, ids));
    const int first = matches[0], second = first & matches[1];
    const int accepted = first + second + (second & matches[2]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s_i32_st_g(gen_addr((int5){i, 0, 0, 0, 0}, emitted), i <= accepted ? verify[i] : -1);
    return accepted;
}
