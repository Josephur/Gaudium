// The grouping of a wide prompt tile's rows by expert, on every core: three launches in place of direct_rows_group's one core.
// The rows are cut into G blocks, one a core. An expert's rows keep their order and take slots of slot_rows rows that lie one
// behind the other, the experts in ascending order: row n of expert e is at position slot_rows * base[e] + n.
//   -DCOUNT  rid {8, T} -> hist {E, G}: the routes of block g to expert e.   index space {G}
//   -DSUM    hist -> before {E, G + 1}: those of the blocks before g; the last row holds all of them.   index space {1}
//   -DPLACE  rid, before -> pos {8, T}; words {S}: expert | rows << 16 of every slot; count {S}: its rows.   index space {G}: the
//            first point also writes words and count.   scalar: slot_rows (32 or 64)
// E is 64, 128 or 256. An ID outside 0..E - 1, or rows that need more than S slots, group nothing: every position is -1, every count
// is 0, and the first word is one row of expert 0xffff, which the firmware refuses.
#define BAD (1 << 20)   // more routes than any tile has, counted for expert 0
// Rows of a block: the last blocks may be short or empty.
#define BLOCK(T_, G_) (((T_) + (G_) - 1) / (G_))
#define GLOBAL(x_, i_, j_) (__global__ int*)gen_addr(((int5){(i_), (j_), 0, 0, 0}), x_)

#if defined(COUNT)
__local__ int TAB[256];
void main(tensor rid, tensor hist)
{
    const int T = get_dim_size(rid, 1), E = get_dim_size(hist, 0), G = get_dim_size(hist, 1), R = BLOCK(T, G);
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    for (int g = off[0]; g < off[0] + sz[0]; ++g) {
#pragma unroll 8
        for (int e = 0; e < 256; ++e) TAB[e] = 0;
        const int end = s_i32_min(T, (g + 1) * R);
        unsigned any = 0;
        for (int t = g * R; t < end; ++t) {
            __global__ int* in = GLOBAL(rid, 0, t);
            int id[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) id[k] = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                any |= (unsigned)id[k];
                const unsigned at = (unsigned)&TAB[0] + 4 * (id[k] & 255);
                s_i32_st_l(at, s_i32_ld_l(at) + 1);
            }
        }
        // (E is a power of two: the union of good IDs is at most E - 1, and any other ID has a higher bit)
        if (any >= (unsigned)E) TAB[0] = BAD;
        __global__ int* out = GLOBAL(hist, 0, g);
        for (int e = 0; e < E; e += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&out, TAB[e + j]);
        }
    }
}
#elif defined(SUM)
void main(tensor hist, tensor before)
{
    const int E = get_dim_size(hist, 0), G = get_dim_size(hist, 1);
    // Two independent columns keep the prefix chains in flight together.
    if (E == 128 || E == 256) {
        for (int c = 0; c < E; c += 128) {
            int5 a = {c, 0, 0, 0, 0}, b = {c + 64, 0, 0, 0, 0};
            int64 x = 0, y = 0;
#pragma unroll 8
            for (int g = 0; g < G; ++g) {
                const int64 m = v_i32_ld_tnsr_b(a, hist);
                const int64 n = v_i32_ld_tnsr_b(b, hist);
                v_i32_st_tnsr(a, before, x);
                v_i32_st_tnsr(b, before, y);
                x += m;
                y += n;
                a[1] += 1;
                b[1] += 1;
            }
            v_i32_st_tnsr(a, before, x);
            v_i32_st_tnsr(b, before, y);
        }
        return;
    }
    for (int c = 0; c < E; c += 64) {
        int5 at = {c, 0, 0, 0, 0};
        int64 sum = 0;
#pragma unroll 8
        for (int g = 0; g < G; ++g) {
            const int64 n = v_i32_ld_tnsr_b(at, hist);
            v_i32_st_tnsr(at, before, sum);
            sum += n;
            at[1] += 1;
        }
        v_i32_st_tnsr(at, before, sum);
    }
}
#else
#define MAX_SLOTS 1024
__local__ int BASE[256];
__local__ int TAB[256];
__local__ int WORD[MAX_SLOTS];
void main(tensor rid, tensor before, tensor pos, tensor words, tensor count, int slot_rows)
{
    const int T = get_dim_size(rid, 1), E = get_dim_size(before, 0), G = get_dim_size(before, 1) - 1, R = BLOCK(T, G), S = get_dim_size(words, 0);
    if ((slot_rows != 32 && slot_rows != 64) || S > MAX_SLOTS || (S & 63) != 0) return;
    const int shift = slot_rows == 64 ? 6 : 5;
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    // the first position of every expert, and the slots in use
    int next = 0, bad = 0;
    {
        __global__ int* in = GLOBAL(before, 0, G);
        for (int e = 0; e < E; e += 8) {
            int n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bad |= n[j];
                BASE[e + j] = next;
                next += (n[j] + slot_rows - 1) & -slot_rows;
            }
        }
    }
    bad = bad >= BAD || (next >> shift) > S;
    for (int g = off[0]; g < off[0] + sz[0]; ++g) {
        const int end = s_i32_min(T, (g + 1) * R);
        if (bad) {
            for (int t = g * R; t < end; ++t) {
                __global__ int* out = GLOBAL(pos, 0, t);
#pragma unroll
                for (int k = 0; k < 8; ++k) s_i32_st_g_inc(&out, -1);
            }
        }
        if (g == 0) {
#pragma unroll 8
            for (int s = 0; s < S; ++s) WORD[s] = 0;
            if (!bad) {
                __global__ int* in = GLOBAL(before, 0, G);
                for (int e = 0; e < E; ++e) {
                    int left = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
                    for (int s = BASE[e] >> shift; left > 0; left -= slot_rows, ++s) WORD[s] = e | s_i32_min(left, slot_rows) << 16;
                }
            }
            __global__ int* cnt = GLOBAL(count, 0, 0);
            __global__ int* word = GLOBAL(words, 0, 0);
            for (int s = 0; s < S; s += 8) {
                int w[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) w[j] = WORD[s + j];
#pragma unroll
                for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&cnt, w[j] >> 16);
                if (bad && s == 0) w[0] = 0x0001ffff;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_i32_st_g_inc(&word, w[j]);
            }
        }
        if (bad) continue;
        __global__ int* in = GLOBAL(before, 0, g);
        for (int e = 0; e < E; e += 8) {
            int n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) n[j] = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) TAB[e + j] = BASE[e + j] + n[j];
        }
        for (int t = g * R; t < end; ++t) {
            __global__ int* from = GLOBAL(rid, 0, t);
            __global__ int* out = GLOBAL(pos, 0, t);
            int id[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) id[k] = s_i32_ld_g_inc(&from, 0, 0, 1, 0);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned at = (unsigned)&TAB[0] + 4 * id[k];
                const int p = s_i32_ld_l(at);
                s_i32_st_l(at, p + 1);
                s_i32_st_g_inc(&out, p);
            }
        }
    }
}
#endif
