// A 1024-logit block uses 16 vectors (4 KiB). Generate its independent
// noise chains together, then visit the scores in the original tie order.
__local__ float64 NOISE[BLK / 64];
#ifdef HAS_VMAP
static inline void block_noise(unsigned rk, int start, int nv, tensor vocab_map)
#else
static inline void block_noise(unsigned rk, int start, int nv, int64 lane)
#endif
{
#pragma unroll 4
    for (int q = 0; q < nv; ++q) {
        const int base = start + 128 * q;
#ifdef HAS_VMAP
        const int64 even = v_i32_ld_tnsr_b((int5){base, 0, 0, 0, 0}, vocab_map);
        const int64 odd = v_i32_ld_tnsr_b((int5){base + 64, 0, 0, 0, 0}, vocab_map);
#else
        const int64 even = lane * 2 + base, odd = even + 1;
#endif
        NOISE[2 * q] = VGUMBEL(rk, even);
        NOISE[2 * q + 1] = VGUMBEL(rk, odd);
    }
}
