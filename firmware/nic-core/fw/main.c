/* Gaudium NIC-core firmware: boot, the runtime's start handshake, the mailbox and the workers.
 *
 * After boot a core loops forever: bump a heartbeat, copy the free-running TIMER0 beside it, note
 * the runtime's canary word, and answer at most one request from the mailbox in its own DCCM.
 *
 * What the image can touch, all of it listed by the build's audit (build.sh):
 *   - its own DCCM (control block, parameter, result and work areas, stack);
 *   - one store to config space: the start acknowledgement, to the address the runtime left in
 *     aux SCRATCHPAD_0, and only if that address has the shape of a queue manager's fence register;
 *   - aux writes to the six registers of its two spare HBM windows (regions 6 and 7) and to its
 *     own data-cache flush / invalidate registers;
 *   - loads through window 0 and loads and stores through window 1, only inside a buffer whose
 *     device address and length were checked when the window was set;
 *   - on the recorder core only, uncached loads (never stores) of three counters of each of the
 *     16 signal sets of sync manager 3, all through one function (`sm3_count`).
 * It never touches the regions the runtime uses (4: this image, 5: the runtime's pool), a queue,
 * the NIC, or any register that selects an address space, and never writes a sync object.
 * No library, no interrupts, no initialised data.
 */
#include "nicfw.h"

typedef uint32_t u32;
typedef int32_t i32;
typedef uint16_t u16;
typedef int16_t i16;
typedef uint8_t u8;
typedef int8_t i8;

#define DCCM_BASE    0x80000000u
#define DCCM_WORDS   ((volatile u32 *)DCCM_BASE)
#define PB           ((volatile struct nicfw_block *)(DCCM_BASE + NICFW_BLOCK_OFF))
#define PARAM        ((volatile u32 *)(DCCM_BASE + NICFW_PARAM_OFF))
#define RESULT       ((volatile u32 *)(DCCM_BASE + NICFW_RESULT_OFF))
#define WORK         (DCCM_BASE + NICFW_WORK_OFF)

/* aux register read/write with the register number fixed at compile time */
#define LR(n)        ({ u32 v_; __asm__ volatile("lr %0, [" #n "]" : "=r"(v_)); v_; })
#define SR(val, n)   __asm__ volatile("sr %0, [" #n "]" : : "r"((u32)(val)) : "memory")

/* one uncached 32-bit store: the start acknowledgement, nothing else */
static inline void st_di(u32 val, u32 addr)
{
    __asm__ volatile("st.di %0, [%1]" : : "r"(val), "r"(addr) : "memory");
}

/* full-width multiply, spelled out so that the compiler never picks the 16-bit encoding (the
 * checks cannot emulate it): every product of two variables in this file goes through it */
static inline i32 mul32(i32 a, i32 b)
{
    i32 r;
    __asm__("mpy %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
#define MUL(a, b)    ((u32)mul32((i32)(a), (i32)(b)))

/* arithmetic shift right by a variable count, in its 32-bit encoding (the checks run the 16-bit
 * one as a logical shift) */
static inline i32 sar(i32 v, u32 n)
{
    i32 r;
    __asm__("asr %0, %1, %2" : "=r"(r) : "r"(v), "r"(n));
    return r;
}

/* Keeps a conditional assignment a compare and a branch: without it the compiler picks the
 * min / max / abs instructions, which the checks cannot emulate (README "Emulator limits"). */
#define KEEP(v)      __asm__("" : "+r"(v))

/* in crt0.S: write every dirty data-cache line back, wait, then drop the whole cache. Nothing
 * cached may survive a window change, and device memory another engine wrote must be read anew. */
extern void dc_flush_inval(void);

/* ---------------------------------------------------------------------------------------------
 * start handshake
 * ------------------------------------------------------------------------------------------- */
static void runtime_handshake(void)
{
    u32 addr = LR(0x80000300), val = NICFW_HS_VALUE;          /* SCRATCHPAD_0 */

    PB->hs_addr = addr;
    PB->hs_cfg_addr = LR(0x80000304);                         /* SCRATCHPAD_1 */
    PB->hs_cfg_size = LR(0x80000308);                         /* SCRATCHPAD_2 */
    PB->hs_value = val;
    if ((addr & NICFW_HS_ADDR_MASK) != NICFW_HS_ADDR_BITS) {
        PB->hs_state = NICFW_HS_REFUSED;
        return;
    }
    st_di(val, addr);
    PB->hs_state = NICFW_HS_DONE;
}

/* ---------------------------------------------------------------------------------------------
 * the two spare HBM windows. Register numbers are compile-time constants:
 *   window 0 = region 6 (HBM2): LSB 0x80000160  MSB 0x80000164  OFFSET 0x80000178
 *   window 1 = region 7 (HBM3): LSB 0x80000168  MSB 0x8000016c  OFFSET 0x8000017c
 * ------------------------------------------------------------------------------------------- */
static void win_readback(u32 w)
{
    if (w == 0) { PB->win_lsb[0] = LR(0x80000160); PB->win_msb[0] = LR(0x80000164); PB->win_ofs[0] = LR(0x80000178); }
    else        { PB->win_lsb[1] = LR(0x80000168); PB->win_msb[1] = LR(0x8000016c); PB->win_ofs[1] = LR(0x8000017c); }
}

static void win_write(u32 w, u32 msb, u32 lsb, u32 ofs)
{
    if (w == 0) { SR(msb, 0x80000164); SR(lsb, 0x80000160); SR(ofs, 0x80000178); }
    else        { SR(msb, 0x8000016c); SR(lsb, 0x80000168); SR(ofs, 0x8000017c); }
    PB->win_sets = PB->win_sets + 1;
}

static u32 win_restore(u32 w)
{
    dc_flush_inval();
    win_write(w, PB->win_orig_msb[w], PB->win_orig_lsb[w], PB->win_orig_ofs[w]);
    win_readback(w);
    PB->win_len[w] = 0;
    PB->win_base[w] = 0;
    if (PB->win_msb[w] != PB->win_orig_msb[w] || PB->win_lsb[w] != PB->win_orig_lsb[w] || PB->win_ofs[w] != PB->win_orig_ofs[w]) {
        PB->win_state[w] = NICFW_WIN_ST_MISMATCH;
        return NICFW_WIN_MISMATCH;
    }
    PB->win_state[w] = NICFW_WIN_ST_ORIG;
    return NICFW_OK;
}

/* Does a run of `len` bytes at an address with low word `lo` lie inside one window? */
static inline u32 one_window(u32 lo, u32 len)
{
    if (len == 0 || len > NICFW_WIN_SPAN) return 0;
    return (lo & (NICFW_WIN_SPAN - 1u)) <= NICFW_WIN_SPAN - len;
}

/* Point window w at `len` bytes of process memory at device address hi:lo. Refuses an address
 * outside the range the runtime hands out for HBM, an odd address, an empty buffer and one that
 * crosses the window's end. On success the buffer is at win_core(w) .. + len. */
static u32 win_set(u32 w, u32 lo, u32 hi, u32 len)
{
    u32 base = lo & (NICFW_WIN_SPAN - 1u), lsb = lo >> 28;

    if ((hi & NICFW_WIN_MSB_MASK) != NICFW_WIN_MSB_BITS) return NICFW_REFUSED_ARG;
    if ((lo & 1u) || !one_window(lo, len)) return NICFW_REFUSED_ARG;
    if (PB->win_state[w] == NICFW_WIN_ST_MISMATCH) return NICFW_REFUSED_STATE;
    dc_flush_inval();
    win_write(w, hi, lsb, 0);
    win_readback(w);
    if (PB->win_msb[w] != hi || PB->win_lsb[w] != lsb || PB->win_ofs[w] != 0) {
        win_write(w, PB->win_orig_msb[w], PB->win_orig_lsb[w], PB->win_orig_ofs[w]);
        PB->win_state[w] = NICFW_WIN_ST_MISMATCH;
        PB->win_len[w] = 0;
        return NICFW_WIN_MISMATCH;
    }
    PB->win_base[w] = base;
    PB->win_len[w] = len;
    PB->win_state[w] = NICFW_WIN_ST_SET;
    return NICFW_OK;
}

static inline u32 win_core(u32 w)
{
    return (w ? NICFW_WIN1_BASE : NICFW_WIN0_BASE) + PB->win_base[w];
}

/* ---------------------------------------------------------------------------------------------
 * fixed-point decoding
 * ------------------------------------------------------------------------------------------- */
/* A BF16 element as a signed fixed-point number: significand << (exponent field - base), rounded
 * when the shift is to the right, saturated at (0x100 << maxk) - 1. */
static inline i32 dec16(u32 x, i32 base, i32 maxk, u32 *sat)
{
    u32 e, m = (x & 0x7fu) | 0x80u, v;
    i32 k, s = (i32)(x << 16) >> 31;                          /* s: 0, or -1 for a negative element */

    /* the exponent field, bits 14:7. The shift is spelled out: as plain C it compiles to a
     * bit-field extract, which the checks cannot emulate. */
    __asm__("lsr %0, %1, 7" : "=r"(e) : "r"(x));
    e &= 0xffu;
    k = (i32)e - base;
    if (e == 0) return 0;
    if (k > maxk) { v = (0x100u << maxk) - 1u; *sat = *sat + 1u; }
    else if (k >= 0) v = m << k;
    else if (k < -8) v = 0;
    else v = (m + (1u << (-k - 1))) >> (-k);
    return ((i32)v ^ s) - s;
}

/* number of bits to drop so that mag fits in `bits` bits */
static inline u32 drop_bits(u32 mag, u32 bits)
{
    u32 ex = 0, top = (1u << bits) - 1u;
    while ((mag >> ex) > top) ex++;
    return ex;
}

/* v / 2^ex rounded to nearest (ties up), then limited to +-limit */
static inline i32 round_shift(i32 v, u32 ex, i32 limit)
{
    i32 low = -limit;

    /* both limits in registers: the checks get a compare-and-branch with a constant first operand wrong */
    KEEP(limit);
    KEEP(low);
    if (ex) v = sar(v + (1 << (ex - 1)), ex);
    if (v > limit) { v = limit; KEEP(v); }
    if (v < low) { v = low; KEEP(v); }
    return v;
}

/* sign-extending loads in their 32-bit encodings (the checks zero-extend the 16-bit ones) */
static inline i32 ld_s16(const i16 *p)
{
    i32 v;
    __asm__("ldh.x %0, [%1]" : "=r"(v) : "r"(p), "m"(*p));
    return v;
}

static inline i32 ld_s8(const i8 *p)
{
    i32 v;
    __asm__("ldb.x %0, [%1]" : "=r"(v) : "r"(p), "m"(*p));
    return v;
}

/* ---------------------------------------------------------------------------------------------
 * radar: one summary (the sum of the keys of a run of positions, per kv head) per chunk of the
 * context, and the product of a step's summed queries with every summary
 * ------------------------------------------------------------------------------------------- */
#define R_ACC        ((i32 *)(WORK + 0x0000))            /* nkv * dh sums */
#define R_Q12        ((i16 *)(WORK + 0x1000))            /* nkv * dh query values, 12 bit */
#define R_LUT        ((i32 *)(WORK + 0x1800))            /* value of each one-byte code */
#define R_EXPS       ((u8 *)(WORK + 0x1c00))             /* chunk_cap * EXP_PAD: exponent of each head's summary; 0xff = no summary */
#define R_CFG        ((u32 *)(WORK + 0x3c00))
#define R_STEPS      ((i16 *)(WORK + 0x4000))            /* steps of the packed rows being summed, as integers */
#define R_STEP_ROWS  2048u                               /* rows of them fetched at a time */
#define RC_NKV       0
#define RC_DH        1
#define RC_ELEM      2
#define RC_CAP       3
#define RC_KBASE     4                                   /* with the coarser decoding of long summaries in it */
#define RC_GQ        5
#define RC_ROWBYTES  6
#define RC_POS       7
#define RC_HX        8                                   /* nkv signed words */
#define RC_QEX       16                                  /* nkv words, scratch of a score */
#define RC_COARSE    24                                  /* bits the elements are decoded coarser */
#define RC_PACKED    25
#define R_EX_NONE    0xffu

static u32 radar_config(void)
{
    u32 nkv = PARAM[NICFW_RC_NKV], dh = PARAM[NICFW_RC_DH], elem = PARAM[NICFW_RC_ELEM_BYTES];
    u32 cap = PARAM[NICFW_RC_CHUNK_CAP], gq = PARAM[NICFW_RC_GQ], bytes = PARAM[NICFW_RC_SUM_BYTES];
    u32 pos = PARAM[NICFW_RC_CHUNK_POS], packed = PARAM[NICFW_RC_PACKED], coarse = 0, group;
    u32 row_bytes, i, st;

    PB->configured = 0;
    if (nkv == 0 || nkv > NICFW_MAX_KV_HEADS || dh == 0 || (dh & 3u)) return NICFW_REFUSED_ARG;
    if (dh > NICFW_MAX_ROW_ELEMS / nkv) return NICFW_REFUSED_ARG;
    if (elem != 1u && elem != 2u) return NICFW_REFUSED_ARG;
    if (cap == 0 || cap > NICFW_MAX_CHUNKS || gq == 0 || gq > NICFW_MAX_GQ) return NICFW_REFUSED_ARG;
    row_bytes = MUL(nkv, dh) + NICFW_EXP_PAD;
    if (bytes / row_bytes < cap) return NICFW_REFUSED_ARG;    /* cap rows must fit the buffer */
    if (PARAM[NICFW_RC_K_BASE] > 255u) return NICFW_REFUSED_ARG;
    if (pos == 0) pos = NICFW_DEF_CHUNK_POS;
    if (pos > NICFW_MAX_CHUNK_POS || packed > 1u) return NICFW_REFUSED_ARG;
    while (((u32)NICFW_DEF_CHUNK_POS << coarse) < pos) coarse++;
    group = dh;                                               /* the channels one table of places covers */
    if (group > 256u) group = 256u;
    if (packed && (elem != 2u || (dh > 256u && (dh & 255u)))) return NICFW_REFUSED_ARG;
    for (i = 0; i < nkv; i++) {
        i32 hx = (i32)PARAM[NICFW_RC_HX + i];
        if (hx > 64 || hx < -64) return NICFW_REFUSED_ARG;
        R_CFG[RC_HX + i] = (u32)hx;
    }
    for (i = 0; i < 256; i++) {
        i32 v = (i32)PARAM[NICFW_RC_LUT + i];
        if (v >= (1 << 20) || v <= -(1 << 20)) return NICFW_REFUSED_ARG;
        if (!packed) v = round_shift(v, coarse, (1 << 20) - 1);
        else if (i < group && (u32)v >= group) return NICFW_REFUSED_ARG;
        R_LUT[i] = v;
    }
    st = win_set(1, PARAM[NICFW_RC_SUM_LO], PARAM[NICFW_RC_SUM_HI], MUL(cap, row_bytes));
    if (st != NICFW_OK) return st;
    R_CFG[RC_NKV] = nkv; R_CFG[RC_DH] = dh; R_CFG[RC_ELEM] = elem; R_CFG[RC_CAP] = cap;
    R_CFG[RC_KBASE] = PARAM[NICFW_RC_K_BASE] + coarse; R_CFG[RC_GQ] = gq; R_CFG[RC_ROWBYTES] = row_bytes;
    R_CFG[RC_POS] = pos; R_CFG[RC_COARSE] = coarse; R_CFG[RC_PACKED] = packed;
    for (i = 0; i < cap * NICFW_EXP_PAD; i++) R_EXPS[i] = R_EX_NONE;
    PB->saturated = 0;
    PB->configured = 1;
    return NICFW_OK;
}

/* add `n` elements at `p` to the sums of one head, starting at channel `ch` and wrapping at dh */
static void radar_add(const u8 *p, u32 n, i32 *acc, u32 ch, u32 dh, u32 elem, u32 *sat)
{
    i32 kbase = (i32)R_CFG[RC_KBASE], maxk = NICFW_ACC_MAX_SHIFT - (i32)R_CFG[RC_COARSE];
    u32 i;

    if (elem == 2u) {
        const u16 *q = (const u16 *)p;
        for (i = 0; i < n; i++) {
            acc[ch] += dec16(q[i], kbase, maxk, sat);
            ch++;
            if (ch == dh) ch = 0;
        }
    } else {
        for (i = 0; i < n; i++) {
            acc[ch] += R_LUT[p[i]];
            ch++;
            if (ch == dh) ch = 0;
        }
    }
}

/* The same for a piece `pp` of packed rows: `n` codes from byte `b` of a row on, each row's times the
 * row's step. The steps lie apart from the codes and one window is read through, so the steps of up to
 * R_STEP_ROWS rows are fetched first. */
static u32 radar_add_packed(volatile u32 *pp, i32 *acc, u32 dh, u32 *sat)
{
    i32 base = (i32)R_CFG[RC_KBASE], maxk = NICFW_STEP_MAX_SHIFT - (i32)R_CFG[RC_COARSE];
    u32 lo = pp[0], hi = pp[1], n = pp[2], b = pp[4], slo = pp[5], shi = pp[6];
    u32 rows = (b + n + dh - 1u) / dh, m, r, i, k, run, st;

    if (!one_window(lo, n) || !one_window(slo, rows * 2u)) return NICFW_REFUSED_ARG;
    for (; rows > 0; rows -= m) {
        const u16 *s;
        const i8 *p;

        m = rows;
        if (m > R_STEP_ROWS) m = R_STEP_ROWS;
        st = win_set(0, slo, shi, m * 2u);
        if (st != NICFW_OK) return st;
        s = (const u16 *)win_core(0);
        for (r = 0; r < m; r++) R_STEPS[r] = (i16)dec16(s[r], base, maxk, sat);
        run = MUL(m, dh) - b;
        if (run > n) run = n;
        st = win_set(0, lo, hi, run);
        if (st != NICFW_OK) return st;
        p = (const i8 *)win_core(0);
        for (r = 0; r < m; r++) {
            i32 step = ld_s16(R_STEPS + r);
            i32 *a = acc + b;
            k = dh - b;
            if (k > n) k = n;
            for (i = 0; i < k; i++) a[i] += mul32(ld_s8(p + i), step);
            p += k;
            n -= k;
            b = 0;
        }
        lo += run;
        slo += m * 2u;
    }
    return NICFW_OK;
}

static u32 radar_chunk(u32 chunk, u32 pieces, u32 *extra)
{
    u32 nkv = R_CFG[RC_NKV], dh = R_CFG[RC_DH], elem = R_CFG[RC_ELEM], row_bytes = R_CFG[RC_ROWBYTES];
    u32 packed = R_CFG[RC_PACKED], words = packed ? NICFW_RP_WORDS_PACKED : NICFW_RP_WORDS;
    u32 i, g, st, sat = 0, most, count[NICFW_MAX_KV_HEADS];
    i8 *row;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (chunk >= R_CFG[RC_CAP] || pieces == 0 || pieces > NICFW_MAX_PIECES) return NICFW_REFUSED_ARG;
    most = MUL(R_CFG[RC_POS], dh);
    for (g = 0; g < NICFW_MAX_KV_HEADS; g++) count[g] = 0;
    for (i = 0; i < pieces; i++) {
        volatile u32 *pp = PARAM + MUL(i, words);
        u32 n = pp[2], head = pp[3], ch = pp[4];
        if (head >= nkv || ch >= dh || n == 0 || n > most) return NICFW_REFUSED_ARG;
        count[head] += n;
        if (count[head] > most) return NICFW_REFUSED_ARG;
    }
    for (i = 0; i < MUL(nkv, dh); i++) R_ACC[i] = 0;
    for (i = 0; i < pieces; i++) {
        volatile u32 *pp = PARAM + MUL(i, words);
        u32 n = pp[2], head = pp[3], ch = pp[4];
        if (packed) {
            st = radar_add_packed(pp, R_ACC + MUL(head, dh), dh, &sat);
            if (st != NICFW_OK) return st;
            continue;
        }
        st = win_set(0, pp[0], pp[1], MUL(n, elem));
        if (st != NICFW_OK) return st;
        radar_add((const u8 *)win_core(0), n, R_ACC + MUL(head, dh), ch, dh, elem, &sat);
    }
    /* each head's sums as signed bytes with one exponent per head */
    row = (i8 *)(win_core(1) + MUL(chunk, row_bytes));
    for (g = 0; g < nkv; g++) {
        i32 *a = R_ACC + MUL(g, dh);
        i8 *out = row + MUL(g, dh);
        u32 mag = 0, ex;
        for (i = 0; i < dh; i++) {
            i32 v = a[i];
            if (v < 0) { v = -v; KEEP(v); }
            if ((u32)v > mag) { mag = (u32)v; KEEP(mag); }
        }
        ex = drop_bits(mag, 7);
        for (i = 0; i < dh; i++) out[i] = (i8)round_shift(a[i], ex, NICFW_S8_LIMIT);
        R_EXPS[chunk * NICFW_EXP_PAD + g] = (u8)ex;
        row[MUL(nkv, dh) + g] = (i8)ex;
    }
    dc_flush_inval();
    PB->saturated = PB->saturated + sat;
    *extra = sat;
    return NICFW_OK;
}

static i32 dot_s16_s8(const i16 *x, const i8 *w, u32 n)
{
    i32 acc = 0;
    u32 i;

    for (i = 0; i < n; i++) acc += mul32(ld_s16(x + i), ld_s8(w + i));
    return acc;
}

static u32 radar_score(u32 chunks, u32 rows, u32 trows, u32 *extra)
{
    u32 nkv = R_CFG[RC_NKV], dh = R_CFG[RC_DH], elem = R_CFG[RC_ELEM], gq = R_CFG[RC_GQ];
    u32 row_bytes = R_CFG[RC_ROWBYTES], packed = R_CFG[RC_PACKED], i, g, hl, r, c, st, sat = 0;
    i32 gmax = -0x7fffffff;
    const u8 *qb;
    const i8 *sum;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (chunks > R_CFG[RC_CAP] || rows == 0 || rows > NICFW_MAX_ROWS) return NICFW_REFUSED_ARG;
    if (trows == 0 || trows > NICFW_MAX_STEP_ROWS) return NICFW_REFUSED_ARG;
    for (r = 0; r < rows; r++)
        if (PARAM[NICFW_RS_ROWS + r] >= trows) return NICFW_REFUSED_ARG;
    /* the query block of kv head g: gq * trows rows of dh elements, row hl * trows + t */
    st = win_set(0, PARAM[NICFW_RS_Q_LO], PARAM[NICFW_RS_Q_HI], MUL(MUL(MUL(nkv, gq), MUL(trows, dh)), elem));
    if (st != NICFW_OK) return st;
    qb = (const u8 *)win_core(0);
    for (i = 0; i < MUL(nkv, dh); i++) R_ACC[i] = 0;
    for (g = 0; g < nkv; g++)
        for (hl = 0; hl < gq; hl++)
            for (r = 0; r < rows; r++) {
                u32 qrow = MUL(MUL(g, gq) + hl, trows) + PARAM[NICFW_RS_ROWS + r];
                radar_add(qb + MUL(MUL(qrow, dh), elem), dh, R_ACC + MUL(g, dh), 0, dh, elem, &sat);
            }
    for (g = 0; g < nkv; g++) {
        i32 *a = R_ACC + MUL(g, dh);
        i16 *out = R_Q12 + MUL(g, dh);
        u32 mag = 0, ex;
        for (i = 0; i < dh; i++) {
            i32 v = a[i];
            if (v < 0) { v = -v; KEEP(v); }
            if ((u32)v > mag) { mag = (u32)v; KEEP(mag); }
        }
        ex = drop_bits(mag, 11);
        /* in the order the summaries have their channels in */
        for (i = 0; i < dh; i++) {
            u32 at = packed ? (i & ~255u) + (u32)R_LUT[i & 255u] : i;
            out[at] = (i16)round_shift(a[i], ex, NICFW_X_LIMIT);
        }
        R_CFG[RC_QEX + g] = ex;
    }
    /* the common exponent of this answer: the largest of any term */
    for (c = 0; c < chunks; c++)
        for (g = 0; g < nkv; g++) {
            u32 kex = R_EXPS[c * NICFW_EXP_PAD + g];
            i32 e;
            if (kex == R_EX_NONE) continue;
            e = (i32)kex + (i32)R_CFG[RC_QEX + g] + (i32)R_CFG[RC_HX + g];
            if (e > gmax) { gmax = e; KEEP(gmax); }
        }
    sum = (const i8 *)win_core(1);
    for (c = 0; c < chunks; c++) {
        i32 s = 0;
        if (R_EXPS[c * NICFW_EXP_PAD] == R_EX_NONE) { RESULT[c] = 0x80000000u; continue; }
        for (g = 0; g < nkv; g++) {
            i32 d = dot_s16_s8(R_Q12 + MUL(g, dh), sum + MUL(c, row_bytes) + MUL(g, dh), dh);
            i32 sh = gmax - ((i32)R_EXPS[c * NICFW_EXP_PAD + g] + (i32)R_CFG[RC_QEX + g] + (i32)R_CFG[RC_HX + g]);
            if (sh < 31) s += sar(d, (u32)sh);
        }
        RESULT[c] = (u32)s;
    }
    PB->saturated = PB->saturated + sat;
    *extra = (u32)gmax;
    return NICFW_OK;
}

/* ---------------------------------------------------------------------------------------------
 * probes: the products of weight rows with hidden-state rows
 * ------------------------------------------------------------------------------------------- */
#define P_X12        ((i16 *)(WORK + 0x0000))            /* one hidden row, 12 bit */
#define P_CFG        ((u32 *)(WORK + 0x4000))
#define PC_PROBES    0
#define PC_HIDDEN    1
#define PC_XBASE     2

static u32 probe_config(void)
{
    u32 probes = PARAM[NICFW_PC_PROBES], hidden = PARAM[NICFW_PC_HIDDEN], bytes = PARAM[NICFW_PC_W_BYTES], st;

    PB->configured = 0;
    if (probes == 0 || probes > NICFW_MAX_PROBES || hidden == 0 || hidden > NICFW_MAX_HIDDEN) return NICFW_REFUSED_ARG;
    if (PARAM[NICFW_PC_X_BASE] > 255u) return NICFW_REFUSED_ARG;
    if (bytes / hidden < probes) return NICFW_REFUSED_ARG;    /* the weight rows must fit the buffer */
    st = win_set(1, PARAM[NICFW_PC_W_LO], PARAM[NICFW_PC_W_HI], MUL(probes, hidden));
    if (st != NICFW_OK) return st;
    P_CFG[PC_PROBES] = probes; P_CFG[PC_HIDDEN] = hidden; P_CFG[PC_XBASE] = PARAM[NICFW_PC_X_BASE];
    PB->saturated = 0;
    PB->configured = 1;
    return NICFW_OK;
}

static u32 probe_step(u32 rows, u32 stride, u32 *extra)
{
    u32 probes = P_CFG[PC_PROBES], hidden = P_CFG[PC_HIDDEN], r, i, p, st, sat = 0, top = 0;
    const i8 *w;
    const u8 *tap;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (rows == 0 || rows > NICFW_MAX_ROWS) return NICFW_REFUSED_ARG;
    if ((stride & 1u) || stride / 2u < hidden || stride > 4u * NICFW_MAX_HIDDEN) return NICFW_REFUSED_ARG;
    for (r = 0; r < rows; r++) {
        u32 t = PARAM[NICFW_PS_ROWS + r];
        if (t >= NICFW_MAX_STEP_ROWS) return NICFW_REFUSED_ARG;
        if (t > top) { top = t; KEEP(top); }
    }
    st = win_set(0, PARAM[NICFW_PS_TAP_LO], PARAM[NICFW_PS_TAP_HI], MUL(top, stride) + hidden * 2u);
    if (st != NICFW_OK) return st;
    tap = (const u8 *)win_core(0);
    w = (const i8 *)win_core(1);
    for (r = 0; r < rows; r++) {
        const u16 *x = (const u16 *)(tap + MUL(PARAM[NICFW_PS_ROWS + r], stride));
        for (i = 0; i < hidden; i++) P_X12[i] = (i16)dec16(x[i], (i32)P_CFG[PC_XBASE], NICFW_X_MAX_SHIFT, &sat);
        for (p = 0; p < probes; p++) RESULT[MUL(r, probes) + p] = (u32)dot_s16_s8(P_X12, w + MUL(p, hidden), hidden);
    }
    PB->saturated = PB->saturated + sat;
    *extra = sat;
    return NICFW_OK;
}

/* ---------------------------------------------------------------------------------------------
 * watchdog: the non-finite BF16 elements (exponent field all ones: an infinity or a NaN) in rows
 * of a step's buffer
 * ------------------------------------------------------------------------------------------- */
#define W_CFG        ((u32 *)(WORK + 0x0000))
#define WC_ELEMS     0
#define WC_STRIDE    1

static u32 wd_config(u32 elems, u32 stride)
{
    PB->configured = 0;
    if (elems == 0 || elems > NICFW_MAX_WD_ELEMS) return NICFW_REFUSED_ARG;
    /* whole 32-bit words from one row to the next, and no row runs into the next */
    if ((stride & 3u) || stride / 2u < elems || stride > 2u * NICFW_MAX_WD_ELEMS) return NICFW_REFUSED_ARG;
    W_CFG[WC_ELEMS] = elems;
    W_CFG[WC_STRIDE] = stride;
    PB->configured = 1;
    return NICFW_OK;
}

/* a non-finite element: count it, and remember the first one (row as listed, element, bits) */
static void wd_note(u32 r, u32 e, u32 bits, u32 *bad)
{
    if (*bad == 0) {
        RESULT[NICFW_WR_ROW] = r;
        RESULT[NICFW_WR_ELEM] = e;
        RESULT[NICFW_WR_BITS] = bits & 0xffffu;
    }
    *bad = *bad + 1u;
}

static u32 wd_scan(u32 rows, u32 *extra)
{
    u32 elems = W_CFG[WC_ELEMS], stride = W_CFG[WC_STRIDE], r, i, n, st, top = 0, bad = 0;
    const u8 *buf;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (rows == 0 || rows > NICFW_MAX_ROWS) return NICFW_REFUSED_ARG;
    if (PARAM[NICFW_WS_TAP_LO] & 3u) return NICFW_REFUSED_ARG;     /* rows are read a word at a time */
    for (r = 0; r < rows; r++) {
        u32 t = PARAM[NICFW_WS_ROWS + r];
        if (t >= NICFW_MAX_STEP_ROWS) return NICFW_REFUSED_ARG;
        if (t > top) { top = t; KEEP(top); }
    }
    st = win_set(0, PARAM[NICFW_WS_TAP_LO], PARAM[NICFW_WS_TAP_HI], MUL(top, stride) + elems * 2u);
    if (st != NICFW_OK) return st;
    RESULT[NICFW_WR_ROW] = NICFW_WR_NONE;
    RESULT[NICFW_WR_ELEM] = NICFW_WR_NONE;
    RESULT[NICFW_WR_BITS] = 0;
    buf = (const u8 *)win_core(0);
    n = elems >> 1;
    for (r = 0; r < rows; r++) {
        const u32 *p = (const u32 *)(buf + MUL(PARAM[NICFW_WS_ROWS + r], stride));
        for (i = 0; i < n; i++) {
            /* both exponent fields of a word at once: the high element's is all ones exactly when
             * the masked word is at least 0x7F800000 */
            u32 x = p[i], m = x & 0x7F807F80u;
            if (m >= 0x7F800000u || (m & 0x7F80u) == 0x7F80u) {
                u32 hi;
                __asm__("lsr %0, %1, 16" : "=r"(hi) : "r"(x));
                if ((m & 0x7F80u) == 0x7F80u) wd_note(r, i + i, x, &bad);
                if (m >= 0x7F800000u) wd_note(r, i + i + 1u, hi, &bad);
            }
        }
        if (elems & 1u) {
            u32 x = ((const u16 *)p)[elems - 1u];
            if ((x & 0x7F80u) == 0x7F80u) wd_note(r, elems - 1u, x, &bad);
        }
    }
    RESULT[NICFW_WR_BAD] = bad;
    *extra = bad;
    return NICFW_OK;
}

/* ---------------------------------------------------------------------------------------------
 * recorder: one record per launch from the counters of the compute sync manager's signal sets
 * ------------------------------------------------------------------------------------------- */
#define FR_IDLE      0u
#define FR_ACTIVE    1u
#define FR_RESETTING 2u

struct fr_track {
    u32 state, mme, tpc, edma;            /* highest counts of the launch */
    u32 t_start, t_last, t_reset, samples, flags, marks_done;
    u32 marks[NICFW_FR_BUCKETS];
};
#define FR_TRACKS    ((volatile struct fr_track *)(WORK + 0x0000))   /* 16 x 104 bytes */
#define FR_RING      ((volatile u32 *)(WORK + 0x0800))               /* NICFW_FR_RING records */

/* The recorder's only access outside its own memory: one uncached load of a counter of sync
 * manager 3 (config space), at a fixed base plus a set below NICFW_FR_SETS and a fixed slot.
 * The address is formed here and nowhere else; nothing in the image writes a sync object. */
static u32 __attribute__((noinline)) sm3_count(u32 set, u32 slot_off)
{
    u32 v, a;

    if (set >= NICFW_FR_SETS) return 0;
    a = NICFW_FR_SM_BASE + (set << 9) + slot_off;
    __asm__ volatile("ld.di %0, [%1]" : "=r"(v) : "r"(a) : "memory");
    return v & NICFW_FR_COUNT_MASK;
}

static void fr_clear(volatile struct fr_track *t)
{
    u32 k;

    t->state = FR_IDLE; t->mme = 0; t->tpc = 0; t->edma = 0;
    t->t_start = 0; t->t_last = 0; t->t_reset = 0; t->samples = 0; t->flags = 0; t->marks_done = 0;
    for (k = 0; k < NICFW_FR_BUCKETS; k++) t->marks[k] = 0;
}

/* the time from the launch's start to every 64 MME signals it has now passed (0 stays "not yet") */
static void fr_marks(volatile struct fr_track *t, u32 mme, u32 now)
{
    u32 k = t->marks_done;

    while (k < NICFW_FR_BUCKETS && mme >= ((k + 1u) << 6)) {
        u32 d = now - t->t_start;
        if (d == 0) { d = 1; KEEP(d); }
        t->marks[k] = d;
        k++;
    }
    t->marks_done = k;
}

static void fr_commit(u32 set, volatile struct fr_track *t, u32 now)
{
    u32 seq = PB->fr_written + 1u, k;
    volatile u32 *r = FR_RING + (((seq - 1u) & (NICFW_FR_RING - 1u)) << 5);

    r[NICFW_FRR_SEQ] = 0;                 /* the record is being written */
    r[NICFW_FRR_SET] = set;
    r[NICFW_FRR_T_START] = t->t_start;
    r[NICFW_FRR_T_LAST] = t->t_last;
    r[NICFW_FRR_T_RESET] = t->t_reset;
    r[NICFW_FRR_T_DONE] = now;
    r[NICFW_FRR_MME] = t->mme;
    r[NICFW_FRR_TPC] = t->tpc;
    r[NICFW_FRR_EDMA] = t->edma;
    r[NICFW_FRR_SAMPLES] = t->samples;
    r[NICFW_FRR_FLAGS] = t->flags;
    for (k = 0; k < NICFW_FR_BUCKETS; k++) r[NICFW_FRR_BUCKET0 + k] = t->marks[k];
    for (k = NICFW_FRR_BUCKET0 + NICFW_FR_BUCKETS; k < NICFW_FR_REC_WORDS; k++) r[k] = 0;
    r[NICFW_FRR_SEQ] = seq;
    PB->fr_written = seq;
    fr_clear(t);
}

/* One sample of set `set`: the launch's highest counts rise with its counters; the first counter
 * that goes down starts the reset (the scheduler zeroes a set's counters one after another), and
 * the record is written when all three are back at zero. */
static void fr_sample(u32 set)
{
    volatile struct fr_track *t = &FR_TRACKS[set];
    u32 m = sm3_count(set, NICFW_FR_MME_OFF), p = sm3_count(set, NICFW_FR_TPC_OFF), e = sm3_count(set, NICFW_FR_EDMA_OFF);
    u32 now = LR(0x21), bit = 1u << set, zero = (m | p | e) == 0;

    if (t->state == FR_IDLE) {
        if (zero) return;
        fr_clear(t);
        t->state = FR_ACTIVE; t->mme = m; t->tpc = p; t->edma = e;
        t->t_start = now; t->t_last = now; t->t_reset = now; t->samples = 1;
        PB->fr_active = PB->fr_active | bit;
        fr_marks(t, m, now);
        return;
    }
    t->samples = t->samples + 1u;
    if (t->state == FR_ACTIVE) {
        if (m < t->mme || p < t->tpc || e < t->edma) {
            t->t_reset = now;
            PB->fr_active = PB->fr_active & ~bit;
            if (zero) { fr_commit(set, t, now); return; }
            t->flags = t->flags | 1u;
            t->state = FR_RESETTING;
            PB->fr_resetting = PB->fr_resetting | bit;
            return;
        }
        if (m > t->mme || p > t->tpc || e > t->edma) {
            t->mme = m; t->tpc = p; t->edma = e; t->t_last = now;
            fr_marks(t, m, now);
        }
        return;
    }
    if (zero) {
        PB->fr_resetting = PB->fr_resetting & ~bit;
        fr_commit(set, t, now);
    }
}

/* every set with a launch counting or resetting, and one idle set in turn */
static void fr_pass(void)
{
    u32 live = PB->fr_active | PB->fr_resetting, cold = PB->fr_cold, s;

    for (s = 0; s < NICFW_FR_SETS; s++) {
        u32 b = live >> s;
        if ((b & 1u) || s == cold) fr_sample(s);
    }
    PB->fr_cold = (cold + 1u) & (NICFW_FR_SETS - 1u);
    PB->fr_passes = PB->fr_passes + 1u;
}

static u32 fr_start(u32 *extra)
{
    u32 s, k;

    for (s = 0; s < NICFW_FR_SETS; s++) fr_clear(&FR_TRACKS[s]);
    for (k = 0; k < NICFW_FR_RING; k++) FR_RING[k << 5] = 0;
    PB->fr_written = 0; PB->fr_passes = 0; PB->fr_active = 0; PB->fr_resetting = 0; PB->fr_cold = 0;
    PB->configured = 1;
    *extra = NICFW_FR_RING;
    return NICFW_OK;
}

/* copies the records from sequence number `want` on (the oldest kept, if it was overwritten) */
static u32 fr_read(u32 want, u32 *extra)
{
    u32 written = PB->fr_written, first = want, n = 0, i, k;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (first == 0) first = 1;
    if (written > NICFW_FR_RING && first < written - NICFW_FR_RING + 1u) { first = written - NICFW_FR_RING + 1u; KEEP(first); }
    if (first <= written) { n = written - first + 1u; if (n > NICFW_FR_READ_MAX) { n = NICFW_FR_READ_MAX; KEEP(n); } }
    for (i = 0; i < n; i++) {
        volatile u32 *r = FR_RING + (((first + i - 1u) & (NICFW_FR_RING - 1u)) << 5);
        volatile u32 *o = RESULT + NICFW_FR_RES_HEAD + (i << 5);
        for (k = 0; k < NICFW_FR_REC_WORDS; k++) o[k] = r[k];
    }
    RESULT[NICFW_FRS_WRITTEN] = written;
    RESULT[NICFW_FRS_FIRST] = first;
    RESULT[NICFW_FRS_COUNT] = n;
    RESULT[NICFW_FRS_PASSES] = PB->fr_passes;
    *extra = n;
    return NICFW_OK;
}

/* ---------------------------------------------------------------------------------------------
 * patcher: how far hidden-state rows point along the steering directions, the dose rule on
 * those readings, and the control table a projection kernel reads
 * ------------------------------------------------------------------------------------------- */
#define S_X12        ((i16 *)(WORK + 0x0000))            /* one hidden row, 12 bit */
#define S_CFG        ((u32 *)(WORK + 0x4000))
#define SC_LAYERS    0
#define SC_HIDDEN    1
#define SC_XBASE     2
#define SC_TRIGGER   3
#define SC_THR_ON    4
#define SC_THR_OFF   5
#define SC_ALPHA     6
#define SC_RAMP      7
#define SC_HOLD      8
#define SC_LANES     9
#define SC_LIVE      10                                  /* the control table's live slot and epoch */
#define SC_EPOCH     11
#define SC_READS     12
#define SC_READ_THR  13                                  /* NICFW_MAX_STEER_READS words */
#define S_LANE       ((u32 *)(WORK + 0x4100))            /* SL_WORDS words per lane */
#define SL_WORDS     8
#define SL_MODE      0
#define SL_MANUAL    1                                   /* the dose STEER_CTL gave */
#define SL_ALPHA     2                                   /* the lane's dose now */
#define SL_ARMED     3
#define SL_LEFT      4                                   /* hold count of an armed rule */
#define SL_FIRED     5                                   /* since the lane's request began */
#define SL_ROWS      6

/* Every lane's dose into the slot that is not live, then that slot made live: the slot's words
 * reach device memory before the word that names it. */
static void steer_table(void)
{
    u32 *t = (u32 *)win_core(1);
    u32 other = S_CFG[SC_LIVE] ^ 1u, epoch = S_CFG[SC_EPOCH] + 1u, l;
    u32 *slot = t + NICFW_CT_SLOT0 + MUL(other, NICFW_CT_SLOT_WORDS);

    for (l = 0; l < NICFW_MAX_STEER_LANES; l++) slot[NICFW_CTS_ALPHA + l] = S_LANE[l * SL_WORDS + SL_ALPHA];
    slot[NICFW_CTS_SEQ] = epoch;
    dc_flush_inval();
    t[NICFW_CT_EPOCH] = epoch;
    t[NICFW_CT_LIVE] = other;
    dc_flush_inval();
    S_CFG[SC_LIVE] = other;
    S_CFG[SC_EPOCH] = epoch;
}

static u32 steer_dose_ok(i32 a)
{
    i32 top = NICFW_ALPHA_LIMIT, low = -NICFW_ALPHA_LIMIT;

    KEEP(top);
    KEEP(low);
    if (a > top) return 0;
    if (a < low) return 0;
    return 1;
}

static u32 steer_config(void)
{
    u32 layers = PARAM[NICFW_SC_LAYERS], hidden = PARAM[NICFW_SC_HIDDEN], bytes = PARAM[NICFW_SC_BUF_BYTES];
    u32 lanes = PARAM[NICFW_SC_LANES], reads = PARAM[NICFW_SC_READS], i, st;
    i32 on = (i32)PARAM[NICFW_SC_THR_ON], off = (i32)PARAM[NICFW_SC_THR_OFF];
    u32 *t;

    PB->configured = 0;
    if (layers == 0 || layers > NICFW_MAX_STEER_LAYERS || hidden == 0 || hidden > NICFW_MAX_HIDDEN) return NICFW_REFUSED_ARG;
    if (PARAM[NICFW_SC_X_BASE] > 255u || PARAM[NICFW_SC_TRIGGER] >= layers) return NICFW_REFUSED_ARG;
    if (lanes == 0 || lanes > NICFW_MAX_STEER_LANES) return NICFW_REFUSED_ARG;
    if (reads > NICFW_MAX_STEER_READS) return NICFW_REFUSED_ARG;
    if (off > on) return NICFW_REFUSED_ARG;
    if (!steer_dose_ok((i32)PARAM[NICFW_SC_ALPHA]) || PARAM[NICFW_SC_RAMP] > 2u * NICFW_ALPHA_LIMIT) return NICFW_REFUSED_ARG;
    /* the table and the direction rows must fit the buffer; the table starts on a word */
    if (bytes < NICFW_CT_BYTES + MUL(layers + reads, hidden)) return NICFW_REFUSED_ARG;
    if (PARAM[NICFW_SC_BUF_LO] & 3u) return NICFW_REFUSED_ARG;
    st = win_set(1, PARAM[NICFW_SC_BUF_LO], PARAM[NICFW_SC_BUF_HI], NICFW_CT_BYTES + MUL(layers + reads, hidden));
    if (st != NICFW_OK) return st;
    S_CFG[SC_LAYERS] = layers; S_CFG[SC_HIDDEN] = hidden; S_CFG[SC_XBASE] = PARAM[NICFW_SC_X_BASE];
    S_CFG[SC_TRIGGER] = PARAM[NICFW_SC_TRIGGER]; S_CFG[SC_THR_ON] = (u32)on; S_CFG[SC_THR_OFF] = (u32)off;
    S_CFG[SC_ALPHA] = PARAM[NICFW_SC_ALPHA]; S_CFG[SC_RAMP] = PARAM[NICFW_SC_RAMP]; S_CFG[SC_HOLD] = PARAM[NICFW_SC_HOLD];
    S_CFG[SC_LANES] = lanes; S_CFG[SC_READS] = reads;
    for (i = 0; i < reads; i++) S_CFG[SC_READ_THR + i] = PARAM[NICFW_SC_READ_THR + i];
    for (i = 0; i < NICFW_MAX_STEER_LANES * SL_WORDS; i++) S_LANE[i] = 0;
    /* a table of zero doses with slot 0 live, written whole before anything reads it */
    t = (u32 *)win_core(1);
    for (i = 0; i < NICFW_CT_BYTES / 4u; i++) t[i] = 0;
    t[NICFW_CT_MAGIC] = NICFW_CT_MAGIC_WORD;
    t[NICFW_CT_LANES] = lanes;
    dc_flush_inval();
    S_CFG[SC_LIVE] = 0;
    S_CFG[SC_EPOCH] = 0;
    PB->saturated = 0;
    PB->configured = 1;
    return NICFW_OK;
}

/* the mode and dose of one lane, or of every lane */
static u32 steer_ctl(u32 lane, u32 mode, u32 dose, u32 flags, u32 *extra)
{
    u32 lanes = S_CFG[SC_LANES], l, first = lane, last = lane + 1u;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (mode != NICFW_SM_OFF && mode != NICFW_SM_MANUAL && mode != NICFW_SM_AUTO) return NICFW_REFUSED_ARG;
    if (!steer_dose_ok((i32)dose) || flags > NICFW_SF_BEGIN) return NICFW_REFUSED_ARG;
    if (lane == NICFW_LANE_ALL) { first = 0; last = lanes; }
    else if (lane >= lanes) return NICFW_REFUSED_ARG;
    for (l = first; l < last; l++) {
        u32 *s = S_LANE + l * SL_WORDS;
        s[SL_MODE] = mode;
        s[SL_MANUAL] = dose;
        if (flags & NICFW_SF_BEGIN) { s[SL_ARMED] = 0; s[SL_LEFT] = 0; s[SL_FIRED] = 0; s[SL_ROWS] = 0; }
        if (mode == NICFW_SM_MANUAL) s[SL_ALPHA] = dose;
        else if (mode == NICFW_SM_OFF) { s[SL_ALPHA] = 0; s[SL_ARMED] = 0; s[SL_LEFT] = 0; }
        else s[SL_ALPHA] = s[SL_ARMED] ? S_CFG[SC_ALPHA] : 0u;
    }
    steer_table();
    *extra = S_CFG[SC_EPOCH];
    return NICFW_OK;
}

/* one row's product through a lane's rule (mode AUTO), with the thresholds of the direction it
 * was taken against */
static void steer_rule(u32 *s, i32 d, i32 on, i32 off, u32 *fired)
{
    i32 ramp = (i32)S_CFG[SC_RAMP];
    i32 alpha = (i32)s[SL_ALPHA], target = 0;

    KEEP(on);
    KEEP(off);
    if (d > on) {
        s[SL_ARMED] = 1;
        s[SL_LEFT] = S_CFG[SC_HOLD];
        s[SL_FIRED] = s[SL_FIRED] + 1u;
        *fired = *fired + 1u;
    } else if (s[SL_ARMED] && d < off) {
        if (s[SL_LEFT] == NICFW_HOLD_FOREVER) { }
        else if (s[SL_LEFT] != 0) s[SL_LEFT] = s[SL_LEFT] - 1u;
        else s[SL_ARMED] = 0;
    }
    if (s[SL_ARMED]) target = (i32)S_CFG[SC_ALPHA];
    KEEP(target);
    if (ramp == 0) alpha = target;
    else if (alpha < target) { alpha += ramp; if (alpha > target) { alpha = target; KEEP(alpha); } }
    else if (alpha > target) { alpha -= ramp; if (alpha < target) { alpha = target; KEEP(alpha); } }
    s[SL_ALPHA] = (u32)alpha;
}

static u32 steer_step(u32 rows, u32 stride, u32 lane, u32 flags, u32 *extra)
{
    u32 layers = S_CFG[SC_LAYERS], hidden = S_CFG[SC_HIDDEN], r, i, l, st, sat = 0, top = 0, fired = 0;
    u32 read = flags >> NICFW_SF_READ_SHIFT, trigger = S_CFG[SC_TRIGGER];
    i32 on = (i32)S_CFG[SC_THR_ON], off = (i32)S_CFG[SC_THR_OFF];
    u32 *s;
    i32 before;
    const i8 *w;

    if (!PB->configured) return NICFW_REFUSED_STATE;
    if (rows == 0 || rows > NICFW_MAX_ROWS || lane >= S_CFG[SC_LANES]) return NICFW_REFUSED_ARG;
    if ((flags & ((1u << NICFW_SF_READ_SHIFT) - 1u)) > NICFW_SF_RULE || read > S_CFG[SC_READS]) return NICFW_REFUSED_ARG;
    if ((stride & 1u) || stride / 2u < hidden || stride > 4u * NICFW_MAX_HIDDEN) return NICFW_REFUSED_ARG;
    w = (const i8 *)(win_core(1) + NICFW_CT_BYTES);
    if (read != 0) {
        /* a prompt reading: its direction row and threshold in place of the layers' */
        w += MUL(layers + read - 1u, hidden);
        on = (i32)S_CFG[SC_READ_THR + read - 1u];
        off = on;
        trigger = 0;
        layers = 1;
    }
    /* the head and two words per row and layer must fit the result area */
    if (MUL(MUL(rows, layers), NICFW_SR_CELL_WORDS) > NICFW_RESULT_WORDS - NICFW_SR_HEAD) return NICFW_REFUSED_ARG;
    for (r = 0; r < rows; r++) {
        u32 t = PARAM[NICFW_SS_ROWS + r];
        if (t >= NICFW_MAX_STEP_ROWS) return NICFW_REFUSED_ARG;
        if (t > top) { top = t; KEEP(top); }
    }
    for (l = 0; l < layers; l++) {
        const u8 *tap;
        st = win_set(0, PARAM[NICFW_SS_TAPS + l + l], PARAM[NICFW_SS_TAPS + l + l + 1u], MUL(top, stride) + hidden * 2u);
        if (st != NICFW_OK) return st;
        tap = (const u8 *)win_core(0);
        for (r = 0; r < rows; r++) {
            const u16 *x = (const u16 *)(tap + MUL(PARAM[NICFW_SS_ROWS + r], stride));
            volatile u32 *cell = RESULT + NICFW_SR_HEAD + MUL(MUL(r, layers) + l, NICFW_SR_CELL_WORDS);
            u32 lo = 0, hi = 0, lo4, hi28;
            for (i = 0; i < hidden; i++) {
                i32 v = dec16(x[i], (i32)S_CFG[SC_XBASE], NICFW_X_MAX_SHIFT, &sat);
                u32 sq = MUL(v, v), sum = lo + sq;
                S_X12[i] = (i16)v;
                /* the sum of squares in two words: a carry out of the low one is counted in the high one */
                if (sum < lo) hi++;
                lo = sum;
            }
            cell[0] = (u32)dot_s16_s8(S_X12, w + MUL(l, hidden), hidden);
            /* the sum / 16 in one word (at most 8192 values of at most 2047: below 2^35) */
            __asm__("lsr %0, %1, 4" : "=r"(lo4) : "r"(lo));
            __asm__("asl %0, %1, 28" : "=r"(hi28) : "r"(hi));
            cell[1] = hi28 + lo4;
        }
    }
    s = S_LANE + lane * SL_WORDS;
    before = (i32)s[SL_ALPHA];
    if (flags & NICFW_SF_RULE) {
        for (r = 0; r < rows; r++) {
            s[SL_ROWS] = s[SL_ROWS] + 1u;
            if (s[SL_MODE] == NICFW_SM_AUTO)
                steer_rule(s, (i32)RESULT[NICFW_SR_HEAD + MUL(MUL(r, layers) + trigger, NICFW_SR_CELL_WORDS)], on, off, &fired);
        }
    }
    if ((i32)s[SL_ALPHA] != before) steer_table();
    RESULT[NICFW_SR_ALPHA_IN] = (u32)before;
    RESULT[NICFW_SR_ALPHA_OUT] = s[SL_ALPHA];
    RESULT[NICFW_SR_ARMED] = s[SL_ARMED];
    RESULT[NICFW_SR_FIRED] = fired;
    RESULT[NICFW_SR_FIRED_ALL] = s[SL_FIRED];
    RESULT[NICFW_SR_ROWS_ALL] = s[SL_ROWS];
    RESULT[NICFW_SR_EPOCH] = S_CFG[SC_EPOCH];
    RESULT[7] = 0;
    PB->saturated = PB->saturated + sat;
    *extra = sat;
    return NICFW_OK;
}

/* Read-only Direct observer. The owner binds retained, single-assignment HBM views once.
 * Keep a private copy so writes to PARAM cannot redirect a configured reader. */
#define O_CFG ((volatile u32 *)WORK)
static u32 obs_config(u32 mode, u32 layers, u32 rows)
{
    u32 i, lo, hi, end;
    PB->configured = 0;
    if (layers == 0 || layers > NICFW_OBS_LAYERS) return NICFW_REFUSED_ARG;
    if (mode == NICFW_OBS_ROUTES) {
        if (rows != 1) return NICFW_REFUSED_ARG;
    } else if (mode == NICFW_OBS_DENSE) {
        if (rows == 0 || rows > NICFW_OBS_ROWS) return NICFW_REFUSED_ARG;
    } else return NICFW_REFUSED_ARG;

    for (i = 0; i < 2u * layers; i += 2) {
        lo = PARAM[i];
        hi = PARAM[i+1];
        if ((hi & NICFW_WIN_MSB_MASK) != NICFW_WIN_MSB_BITS) return NICFW_REFUSED_ARG;
        if (mode == NICFW_OBS_ROUTES) {
            if ((lo & 3u) || (lo & (NICFW_WIN_SPAN - 1u)) > NICFW_WIN_SPAN - 64u) return NICFW_REFUSED_ARG;
        } else {
            /* Each aligned 32-byte sample fits one window. Successive rows may differ. */
            if (lo & 31u) return NICFW_REFUSED_ARG;
            end = lo + (rows - 1u) * NICFW_OBS_STRIDE;
            KEEP(end); /* force a register result instead of add.f 0 */
            if (end < lo && ((hi + 1u) & NICFW_WIN_MSB_MASK) != NICFW_WIN_MSB_BITS) return NICFW_REFUSED_ARG;
        }
        O_CFG[3+i] = lo;
        O_CFG[4+i] = hi;
    }
    O_CFG[0] = mode;
    O_CFG[1] = layers;
    O_CFG[2] = rows;
    PB->configured = 1;
    return NICFW_OK;
}

static u32 obs_step(u32 rows, u32 first, u32 *extra)
{
    u32 i, j, r, lo, hi, st, p, a, b, peak, word = 0, index = 0;
    u32 mapped = 0, page = 0, mode, layers, n;
    if (!PB->configured) return NICFW_REFUSED_STATE;
    /* Single-row dense runs alternate between rows 0 and 1. Both rows
     * were checked at bind time. A routed projection has no second row. */
    if (rows == 0 || rows > O_CFG[2] || first > 1u ||
        (first && (rows != 1u || O_CFG[2] < 2u))) return NICFW_REFUSED_ARG;
    mode = O_CFG[0];
    layers = O_CFG[1];
    n = mode == NICFW_OBS_ROUTES ? 64u : 2u * NICFW_OBS_CHANNELS;
    /* The first win_set invalidates cache lines that might contain a previous step.
     * Only the checked row is read even when several rows share a mapping. */
    for (i = 0; i < layers; ++i) {
        lo = O_CFG[3+2*i];
        hi = O_CFG[4+2*i];
        if (first) {
            lo += NICFW_OBS_STRIDE;
            if (lo < NICFW_OBS_STRIDE) ++hi;
        }
        for (r = 0; r < rows; ++r) {
            if (mapped != hi || page != lo >> 28) {
                st = win_set(0, lo, hi, n);
                if (st != NICFW_OK) return st;
                mapped = hi;
                page = lo >> 28;
            }
            p = NICFW_WIN0_BASE + (lo & (NICFW_WIN_SPAN - 1u));
            if (mode == NICFW_OBS_ROUTES) {
                /* Two projections of one row. Preserve router order, reject missing
                 * counts and disagreement. Never use a device value as an address. */
                const volatile u32 *q = (const volatile u32 *)p;
                for (j = 0; j < 8; ++j) {
                    a = q[j];
                    b = q[j+8];
                    if ((a >> 8) != 0x100u || a != b) *extra = *extra + 1u;
                    word = (word >> 8) | (a << 24);
                    if ((j & 3u) == 3u) RESULT[index++] = word;
                }
            } else {
                /* BF16 magnitude bits sort unsigned. Inf/NaN survive the maximum.
                 * Two adjacent (layer,row) samples per word, low half first. */
                const volatile u16 *q = (const volatile u16 *)p;
                peak = 0;
                for (j = 0; j < NICFW_OBS_CHANNELS; ++j) {
                    a = q[j] & 0x7fffu;
                    if (a > peak) { peak = a; KEEP(peak); }
                }
                if (index & 1u) RESULT[index >> 1] = word | (peak << 16);
                else word = peak;
                ++index;
                lo += NICFW_OBS_STRIDE;
                if (lo < NICFW_OBS_STRIDE) ++hi;
            }
        }
    }
    if (index & 1u) RESULT[index >> 1] = word;
    return NICFW_OK;
}

/* ---------------------------------------------------------------------------------------------
 * mailbox
 * ------------------------------------------------------------------------------------------- */
static u32 stop(void)
{
    u32 a, b;

    PB->configured = 0;
    a = win_restore(0);
    b = win_restore(1);
    return a != NICFW_OK ? a : b;
}

static void serve(u32 seq)
{
    u32 kind = PB->req_kind, a0 = PB->req_a0, a1 = PB->req_a1, role = PB->role, extra = 0, st, t0 = LR(0x21);

    /* one equality test per kind (a range test would compile to an instruction the checks cannot emulate) */
    if (kind == NICFW_REQ_PING) {
        st = NICFW_OK;
        extra = role;
    } else if (kind == NICFW_REQ_STOP) {
        st = role == NICFW_ROLE_IDLE ? NICFW_REFUSED_ROLE : stop();
    } else if (kind == NICFW_REQ_RADAR_CONFIG) {
        st = role != NICFW_ROLE_RADAR ? NICFW_REFUSED_ROLE : radar_config();
    } else if (kind == NICFW_REQ_RADAR_CHUNK) {
        st = role != NICFW_ROLE_RADAR ? NICFW_REFUSED_ROLE : radar_chunk(a0, a1, &extra);
    } else if (kind == NICFW_REQ_RADAR_SCORE) {
        st = role != NICFW_ROLE_RADAR ? NICFW_REFUSED_ROLE : radar_score(a0, a1, PB->req_a2, &extra);
    } else if (kind == NICFW_REQ_PROBE_CONFIG) {
        st = role != NICFW_ROLE_PROBES ? NICFW_REFUSED_ROLE : probe_config();
    } else if (kind == NICFW_REQ_PROBE_STEP) {
        st = role != NICFW_ROLE_PROBES ? NICFW_REFUSED_ROLE : probe_step(a0, a1, &extra);
    } else if (kind == NICFW_REQ_WD_CONFIG) {
        st = role != NICFW_ROLE_WATCHDOG ? NICFW_REFUSED_ROLE : wd_config(a0, a1);
    } else if (kind == NICFW_REQ_WD_SCAN) {
        st = role != NICFW_ROLE_WATCHDOG ? NICFW_REFUSED_ROLE : wd_scan(a0, &extra);
    } else if (kind == NICFW_REQ_FR_START) {
        st = role != NICFW_ROLE_RECORDER ? NICFW_REFUSED_ROLE : fr_start(&extra);
    } else if (kind == NICFW_REQ_FR_READ) {
        st = role != NICFW_ROLE_RECORDER ? NICFW_REFUSED_ROLE : fr_read(a0, &extra);
    } else if (kind == NICFW_REQ_STEER_CONFIG) {
        st = role != NICFW_ROLE_PATCHER ? NICFW_REFUSED_ROLE : steer_config();
    } else if (kind == NICFW_REQ_STEER_CTL) {
        st = role != NICFW_ROLE_PATCHER ? NICFW_REFUSED_ROLE : steer_ctl(a0, a1, PB->req_a2, PB->req_a3, &extra);
    } else if (kind == NICFW_REQ_STEER_STEP) {
        st = role != NICFW_ROLE_PATCHER ? NICFW_REFUSED_ROLE : steer_step(a0, a1, PB->req_a2, PB->req_a3, &extra);
    } else if (kind == NICFW_REQ_OBS_CONFIG) {
        st = role != NICFW_ROLE_OBSERVER ? NICFW_REFUSED_ROLE : obs_config(a0, a1, PB->req_a2);
    } else if (kind == NICFW_REQ_OBS_STEP) {
        st = role != NICFW_ROLE_OBSERVER ? NICFW_REFUSED_ROLE : obs_step(a0, a1, &extra);
    } else {
        st = NICFW_REFUSED_KIND;
    }
    PB->ack_kind = kind;
    PB->ack_a0 = a0;
    PB->ack_value = kind == NICFW_REQ_PING ? NICFW_VERSION : LR(0x21) - t0;
    PB->ack_extra = extra;
    PB->ack_status = st;
    PB->answered = PB->answered + 1;
    PB->ack_seq = seq;                       /* last: the engine waits for this word */
}

int main(void)
{
    u32 hb = 0, arc;

    PB->state = NICFW_ST_BOOT;
    PB->version = NICFW_VERSION;
    /* TIMER0 free-running: no interrupt, wrap at 2^32 (as the stock image sets it) */
    SR(0, 0x22);                             /* CONTROL0 */
    SR(0xffffffffu, 0x23);                   /* LIMIT0 */
    arc = LR(0x80000114);                    /* ARC_NUM */
    PB->arc_num = arc;
    PB->role = arc == NICFW_ARC_RADAR ? NICFW_ROLE_RADAR
             : arc == NICFW_ARC_PROBES ? NICFW_ROLE_PROBES
             : arc == NICFW_ARC_WATCHDOG ? NICFW_ROLE_WATCHDOG
             : arc == NICFW_ARC_RECORDER ? NICFW_ROLE_RECORDER
             : arc == NICFW_ARC_PATCHER ? NICFW_ROLE_PATCHER
             : arc == NICFW_ARC_OBSERVER ? NICFW_ROLE_OBSERVER
             : NICFW_ROLE_IDLE;
    PB->configured = 0;
    PB->saturated = 0;
    PB->fr_written = 0; PB->fr_passes = 0; PB->fr_active = 0; PB->fr_resetting = 0; PB->fr_cold = 0;
    PB->timer_at_boot = LR(0x21);            /* COUNT0 */
    PB->hs_state = NICFW_HS_NONE;
    /* the spare windows as the runtime left them */
    PB->win_orig_lsb[0] = LR(0x80000160); PB->win_orig_msb[0] = LR(0x80000164); PB->win_orig_ofs[0] = LR(0x80000178);
    PB->win_orig_lsb[1] = LR(0x80000168); PB->win_orig_msb[1] = LR(0x8000016c); PB->win_orig_ofs[1] = LR(0x8000017c);
    PB->win_state[0] = NICFW_WIN_ST_ORIG; PB->win_state[1] = NICFW_WIN_ST_ORIG;
    PB->win_len[0] = 0; PB->win_len[1] = 0; PB->win_sets = 0;
    runtime_handshake();
    PB->caps = NICFW_CAPS;
    PB->state = NICFW_ST_RUN;
    PB->magic = NICFW_MAGIC;                 /* last: the block is valid from here on */

    for (;;) {
        u32 seq;

        hb++;
        PB->heartbeat = hb;
        DCCM_WORDS[1] = hb;                  /* the runtime's engine heartbeat slot */
        PB->timer = LR(0x21);
        PB->canary_seen = DCCM_WORDS[0];     /* read only: the runtime writes 0x10000 at activation */
        if (PB->configured && PB->role == NICFW_ROLE_RECORDER)
            fr_pass();
        seq = PB->req_seq;
        if (seq != PB->ack_seq)
            serve(seq);
    }
    return 0;
}
