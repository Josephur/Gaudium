// v2_copy_fp8_gaudi2.c: vector HBM -> SRAM/HBM bank copy for opt-in
// pre-unpacked FP8-143 V2 Pass 4b experts, driven by the exact same compact 4-word slot_meta
// {4, N_slots} as v2_mxfp4_deq_fp8_gaudi2.c.
//
// Each expert e is stored contiguously in HBM in exact MME BLayout::Kn layout (using I32 {64, N}
// = 256-byte L0 cache-line vectors so even 512 full 7168x1536 Flash experts fit in 1.41B <= i32::MAX
// elements with zero 2 GiB split, and ready for direct HBM MME without repacking):
//   w1_fp8: i32 {64, d_lat * total_w1_tiles}          expert e at line w1_tbase * d_lat ([d_lat, l_pad[e]])
//   w2_fp8: i32 {64, tiles2 * 256 * total_w1_tiles}   expert e at line w1_tbase * 256 * tiles2 ([l_pad[e], d_lat])
//
// Builds:
//   default (v2_copy_fp8_w1_gaudi2.o):
//     in0  w1_fp8    i32 {64, total_w1_lines}
//     in1  slot_meta i32 {4, N_slots}
//     out0 out_bank  fp8 {256, bank_lines}
//     Scalars: w0_slot, pack_td = tiles_w1_max | (d_lat << 16), total_tiles
//     Index space: 2D {ch: d_lat / 32, u: W}
//
//   -DW2_COPY (v2_copy_fp8_w2_gaudi2.o):
//     in0  w2_fp8    i32 {64, total_w2_lines}
//     in1  slot_meta i32 {4, N_slots}
//     out0 out_bank  fp8 {256, bank_lines}
//     Scalars: w0_slot, pack_tk = tiles2 | (tiles_w1_max << 16), total_tiles
//     Index space: 3D {lt: tiles_w1_max, u: W, sub: 8}

// Both full-width streams and the strided row ranges contain whole 32-row
// blocks. Advance the two coordinates independently, including on narrow W1.
static inline void copy_lines(tensor src, tensor dst, int from, int to, int n, int rs, int rd)
{
    int5 sc = {0, from, 0, 0, 0}, dc = {0, to, 0, 0, 0};
    for (int i = 0; i < n; i += 8) {
        int64 data[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            data[j] = v_i32_ld_tnsr_b(sc, src);
            sc[1] += rs;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v_f8_st_tnsr(dc, dst, *(const minifloat256*)&data[j]);
            dc[1] += rd;
        }
    }
}

#if !defined(W2_COPY)

void main(tensor w1_fp8, tensor slot_meta, tensor out_bank, int w0_slot, int pack_td, int total_tiles)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const unsigned u_td = (unsigned)pack_td;
    const int tiles_w1_max = (int)(u_td & 0xFFFFu);
    const int d_lat = (int)(u_td >> 16);
    const int n_slots = get_dim_size(slot_meta, 1);
    const int n_ch = d_lat >> 5;
    if (tiles_w1_max <= 0 || d_lat <= 0 || n_ch <= 0) return;

    const int ch_end = off[0] + sz[0] < n_ch ? off[0] + sz[0] : n_ch;
    const int u_end = off[1] + sz[1];

    for (int u = off[1]; u < u_end; ++u) {
        const int s = w0_slot + u;
        if (s < 0 || s >= n_slots) continue;
        __global__ int* meta = (__global__ int*)gen_addr((int5){0, s, 0, 0, 0}, slot_meta);
        const int e = s_i32_ld_g_inc(&meta, 0, 0, 1, 0);
        const int tbase = s_i32_ld_g_inc(&meta, 0, 0, 1, 0);
        const unsigned m2 = (unsigned)s_i32_ld_g(meta);
        if (e < 0) continue;
        const int tw1 = (int)((m2 >> 1) & 0x7FFFu);
        if (tw1 <= 0 || tw1 > tiles_w1_max || tbase < 0 ||
            tbase > total_tiles - tw1) continue;

        const int src_exp_base = tbase * d_lat;
        const int dst_exp_base = u * (d_lat * tiles_w1_max);
        const int k0 = off[0] << 5;
        const int k1 = ch_end << 5;

        if (tw1 == tiles_w1_max) {
            copy_lines(w1_fp8, out_bank, src_exp_base + k0 * tw1, dst_exp_base + k0 * tw1, (k1 - k0) * tw1, 1, 1);
        } else {
            for (int k = k0; k < k1; k += 32) {
                for (int t = 0; t < tw1; ++t)
                    copy_lines(w1_fp8, out_bank, src_exp_base + k * tw1 + t,
                               dst_exp_base + k * tiles_w1_max + t, 32, tw1, tiles_w1_max);
            }
        }
    }
}

#else // W2_COPY

void main(tensor w2_fp8, tensor slot_meta, tensor out_bank, int w0_slot, int pack_tk, int total_tiles)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const unsigned u_tk = (unsigned)pack_tk;
    const int tiles2 = (int)(u_tk & 0xFFFFu);
    const int tiles_w1_max = (int)(u_tk >> 16);
    const int n_slots = get_dim_size(slot_meta, 1);
    if (tiles2 <= 0 || tiles_w1_max <= 0) return;

    const int lt_end = off[0] + sz[0] < tiles_w1_max ? off[0] + sz[0] : tiles_w1_max;
    const int u_end = off[1] + sz[1];
    const int sub_end = off[2] + sz[2] < 8 ? off[2] + sz[2] : 8;
    const int lines_per_sub = 32 * tiles2;
    const int lines_per_tile = 256 * tiles2;
    const minifloat256 zero = (minifloat256)0;

    for (int u = off[1]; u < u_end; ++u) {
        const int s = w0_slot + u;
        if (s < 0 || s >= n_slots) continue;
        __global__ int* meta = (__global__ int*)gen_addr((int5){0, s, 0, 0, 0}, slot_meta);
        const int e = s_i32_ld_g_inc(&meta, 0, 0, 1, 0);
        const int tbase = s_i32_ld_g_inc(&meta, 0, 0, 1, 0);
        const unsigned m2 = (unsigned)s_i32_ld_g(meta);
        if (e < 0) continue;
        const int tw1 = (int)((m2 >> 1) & 0x7FFFu);
        if (tw1 <= 0 || tw1 > tiles_w1_max || tbase < 0 ||
            tbase > total_tiles - tw1) continue;
        const int dst_exp_base = u * (tiles_w1_max * lines_per_tile);

        const int sub_line = off[2] * lines_per_sub;
        const int n_lines = (sub_end - off[2]) * lines_per_sub;
        const int stop = tw1 < lt_end ? tw1 : lt_end;
        const int start = tw1 > off[0] ? tw1 : off[0];
        int from = (tbase + off[0]) * lines_per_tile + sub_line;
        int to = dst_exp_base + off[0] * lines_per_tile + sub_line;
        for (int lt = off[0]; lt < stop; ++lt) {
            copy_lines(w2_fp8, out_bank, from, to, n_lines, 1, 1);
            from += lines_per_tile;
            to += lines_per_tile;
        }
        for (int lt = start; lt < lt_end; ++lt) {
            int5 dc = {0, to, 0, 0, 0};
#pragma unroll 8
            for (int i = 0; i < n_lines; ++i) {
                v_f8_st_tnsr(dc, out_bank, zero);
                dc[1] += 1;
            }
            to += lines_per_tile;
        }
    }
}

#endif
