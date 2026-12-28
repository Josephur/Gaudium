/* Gaudium NIC-core firmware: the layout the image and the engine share.
 *
 * One image is loaded on every NIC queue-manager ARC core of a Gaudi 2 (the runtime loads one
 * image per engine cluster). A core takes its role from its ARC number: one core summarises and
 * scores the context ("radar"), one runs linear probes on hidden-state rows ("probes"), one looks
 * for non-finite elements in rows of a step's buffer ("watchdog", for the circuit breaker), one
 * records the progress of every launch from the compute sync manager's counters ("recorder", the
 * flight recorder of --flight-recorder-nic), one reads how far hidden-state rows point along
 * steering directions, runs the dose rule on those readings and keeps the control table a
 * projection kernel reads ("patcher", --steer), every other core answers the runtime's start
 * handshake and idles.
 *
 * Everything the engine and a core exchange lives in the core's own data memory (DCCM, 32 KiB):
 * a control block at NICFW_BLOCK_OFF with a one-request mailbox, a parameter area the engine
 * fills before a request, and a result area the core fills before it acknowledges.
 * DCCM word 0 is the runtime's canary (never written by the image); word 1 mirrors the heartbeat.
 *
 * `gaudium/card/src/nic/layout.rs` holds the same numbers; a test there reads this file and fails on
 * any difference.
 */
#ifndef GAUDIUM_NICFW_H
#define GAUDIUM_NICFW_H

#define NICFW_BLOCK_OFF        0x600          /* control block offset inside the DCCM */
#define NICFW_MAGIC            0x43494E47     /* "GNIC", written last during boot */
#define NICFW_VERSION          1              /* interface version: the engine refuses another */

/* What an image can do beyond the first one of its interface version (block word `caps`; an older
 * image leaves the word zero). Each bit is a request parameter that an older image does not read and
 * that asks for nothing new when it is zero, so an engine that knows none of them is served as before. */
#define NICFW_CAP_RADAR_WIDE   1u             /* RADAR_CONFIG reads NICFW_RC_CHUNK_POS */
#define NICFW_CAP_RADAR_PACKED 2u             /* RADAR_CONFIG reads NICFW_RC_PACKED */
#define NICFW_CAPS             3u             /* this image's */

/* state word */
#define NICFW_ST_BOOT          0x00000001
#define NICFW_ST_RUN           0x00000002
#define NICFW_ST_FAULT         0x0000FA17     /* exception or interrupt taken; the core halted itself */

/* roles, by ARC number (the NIC queue-manager cores of a Gaudi 2 are ARC 45..68) */
#define NICFW_ARC_RADAR        45
#define NICFW_ARC_PROBES       46
#define NICFW_ARC_WATCHDOG     68
#define NICFW_ARC_RECORDER     47
#define NICFW_ARC_PATCHER      48
#define NICFW_ARC_OBSERVER     49
#define NICFW_ROLE_IDLE        0
#define NICFW_ROLE_RADAR       1
#define NICFW_ROLE_PROBES      2
#define NICFW_ROLE_WATCHDOG    3
#define NICFW_ROLE_RECORDER    4
#define NICFW_ROLE_PATCHER     5
#define NICFW_ROLE_OBSERVER    6

/* start acknowledgement to the runtime: every engine core writes 1 to the address the runtime
 * left in aux SCRATCHPAD_0, a queue manager's fence register in config space (0xF4xxA2A0). */
#define NICFW_HS_NONE          0
#define NICFW_HS_DONE          1
#define NICFW_HS_REFUSED       2              /* SCRATCHPAD_0 was not such an address: nothing written */
#define NICFW_HS_VALUE         1u
#define NICFW_HS_ADDR_MASK     0xFF00FFFFu
#define NICFW_HS_ADDR_BITS     0xF400A2A0u

/* request kinds */
#define NICFW_REQ_PING         1              /* value = NICFW_VERSION, extra = role */
#define NICFW_REQ_STOP         2              /* put both windows back, forget the configuration */
#define NICFW_REQ_RADAR_CONFIG 16
#define NICFW_REQ_RADAR_CHUNK  17
#define NICFW_REQ_RADAR_SCORE  18
#define NICFW_REQ_PROBE_CONFIG 32
#define NICFW_REQ_PROBE_STEP   33
#define NICFW_REQ_WD_CONFIG    48
#define NICFW_REQ_WD_SCAN      49
#define NICFW_REQ_FR_START     50             /* clear the record and start following the launch counters */
#define NICFW_REQ_FR_READ      52             /* a0 = first record wanted: copies records to the results */
#define NICFW_REQ_STEER_CONFIG 64
#define NICFW_REQ_STEER_CTL    65             /* a0 = lane (or every lane), a1 = mode, a2 = dose, a3 = flags */
#define NICFW_REQ_STEER_STEP   66             /* a0 = rows, a1 = bytes from one row to the next, a2 = lane, a3 = flags */

/* Observer config: a0 = mode, a1 = layers, a2 = maximum rows.
 * PARAM = (lo, hi) pairs in layer order. Step: a0 = actual rows.
 * The only outputs are in this ARC's DCCM. */
#define NICFW_REQ_OBS_CONFIG   80
#define NICFW_REQ_OBS_STEP     81
#define NICFW_OBS_ROUTES       1
#define NICFW_OBS_DENSE        2
#define NICFW_OBS_LAYERS       64
#define NICFW_OBS_ROWS         16
#define NICFW_OBS_STRIDE       10240
#define NICFW_OBS_CHANNELS     16

/* answer status */
#define NICFW_OK               0
#define NICFW_REFUSED_ARG      1              /* an argument outside what the request allows */
#define NICFW_REFUSED_KIND     3              /* unknown request kind */
#define NICFW_REFUSED_STATE    4              /* not configured, or a window is unusable */
#define NICFW_WIN_MISMATCH     5              /* window registers did not read back as written */
#define NICFW_REFUSED_ROLE     6              /* this core does not have the role the request needs */

/* The two spare HBM windows of a core (region 6 = HBM2, region 7 = HBM3), 256 MiB each. The
 * runtime leaves both pointing at its own pool. A window register carries no address-space id
 * and no bypass bit (those are in registers a core cannot write), so the device MMU translates
 * every access with the process's own address space: a core reaches what the process has mapped
 * and nothing else. Window 0 (region 6) is read only; window 1 (region 7) is read and written. */
#define NICFW_WIN0_BASE        0x60000000u
#define NICFW_WIN1_BASE        0x70000000u
#define NICFW_WIN_SPAN         0x10000000u    /* 256 MiB */
#define NICFW_WIN_MSB_MASK     0xFFFFFF00u    /* device addresses the runtime hands out for HBM: */
#define NICFW_WIN_MSB_BITS     0x10016000u    /*   0x10016000_........ .. 0x100160FF_........     */
#define NICFW_WIN_ST_ORIG      0
#define NICFW_WIN_ST_SET       1
#define NICFW_WIN_ST_MISMATCH  3

/* DCCM areas (byte offsets inside the 32 KiB DCCM) */
#define NICFW_PARAM_OFF        0x1000         /* request parameters, written by the engine */
#define NICFW_PARAM_WORDS      384
#define NICFW_RESULT_OFF       0x1600         /* results, written by the core before the ack */
#define NICFW_RESULT_WORDS     1024
#define NICFW_WORK_OFF         0x2600         /* the core's own work memory, to the end of DCCM */
#define NICFW_DCCM_BYTES       0x8000

/* limits */
#define NICFW_MAX_KV_HEADS     8
#define NICFW_MAX_ROW_ELEMS    1024           /* kv heads x head dim of the radar */
#define NICFW_MAX_CHUNKS       1024           /* summaries the radar keeps */
#define NICFW_MAX_PIECES       16             /* memory pieces of one chunk */
#define NICFW_MAX_CHUNK_POS    4096           /* positions summed into one summary */
#define NICFW_DEF_CHUNK_POS    1024           /* the same for a configuration that names no count */
#define NICFW_MAX_GQ           16             /* query heads per kv head */
#define NICFW_MAX_ROWS         32             /* rows of one step a request may name */
#define NICFW_MAX_STEP_ROWS    64             /* rows of the step's own tensor */
#define NICFW_MAX_PROBES       16
#define NICFW_MAX_HIDDEN       8192
#define NICFW_EXP_PAD          8              /* exponent bytes after a summary row */
#define NICFW_MAX_WD_ELEMS     0x80000        /* BF16 elements of one row the watchdog scans */
#define NICFW_MAX_STEER_LAYERS 16             /* layers one patch reads */
#define NICFW_MAX_STEER_READS  4              /* prompt readings beside the layers' directions */
#define NICFW_MAX_STEER_LANES  16             /* lanes with a dose of their own */

/* fixed-point decoding of BF16: an element with exponent field e and 8-bit significand m
 * (hidden one included) becomes m << (e - base) (rounded right shift when e < base);
 * shifts above the cap saturate. */
#define NICFW_ACC_MAX_SHIFT    12             /* summed elements stay below 2^20 */
#define NICFW_STEP_MAX_SHIFT   5              /* steps of packed rows stay below 2^13, code * step below 2^20 */
#define NICFW_X_MAX_SHIFT      3              /* probe inputs stay below 2^11 */
#define NICFW_X_LIMIT          2047           /* 12-bit signed inputs of a dot product */
#define NICFW_S8_LIMIT         127

/* RADAR_CONFIG parameter words */
#define NICFW_RC_SUM_LO        0              /* summary buffer: device address, low and high */
#define NICFW_RC_SUM_HI        1
#define NICFW_RC_SUM_BYTES     2
#define NICFW_RC_NKV           3
#define NICFW_RC_DH            4
#define NICFW_RC_ELEM_BYTES    5              /* 2 = BF16, 1 = one byte decoded through the table */
#define NICFW_RC_CHUNK_CAP     6
#define NICFW_RC_K_BASE        7              /* BF16 exponent base of keys and queries */
#define NICFW_RC_GQ            8
#define NICFW_RC_CHUNK_POS     9              /* positions a summary may hold; 0 = NICFW_DEF_CHUNK_POS */
#define NICFW_RC_PACKED        10             /* 1 = the keys are packed 8-bit rows (below) and the queries BF16 */
#define NICFW_RC_HX            16             /* nkv signed words: exponent of head g's products */
#define NICFW_RC_LUT           32             /* 256 signed words: value of each one-byte code, or the places
                                               * of a packed row's channels */
/* Longer summaries: a configuration for more than NICFW_DEF_CHUNK_POS positions is decoded c bits
 * coarser, c = the smallest number with NICFW_DEF_CHUNK_POS << c positions or more: BF16 elements and
 * steps with the exponent base raised by c and their largest shift lowered by c (the same largest
 * value), one-byte codes with their table value / 2^c, rounded. Every sum of a summary stays below
 * 2^30. Keys and queries alike.
 *
 * Packed rows: a key row is dh signed 8-bit codes and one BF16 step, element = code * step. The codes
 * of a row lie in an order of the engine's: channel i of a row is its byte (i & ~255) + table[i & 255]
 * (NICFW_RC_LUT; dh is at most 256 or a multiple of it, and the places used are below min(dh, 256)).
 * A summary of packed keys holds its values in the codes' order; the queries are put in it. */
/* RADAR_CHUNK: a0 = chunk, a1 = pieces; then 5 words per piece, 7 for packed keys */
#define NICFW_RP_WORDS         5              /* lo, hi, elements, head, first channel (packed: first byte) */
#define NICFW_RP_WORDS_PACKED  7              /* the same, then the address (lo, hi) of the steps of the piece's
                                               * rows, one per row it touches */
/* RADAR_SCORE: a0 = chunks to score, a1 = rows, arg2 = rows of the step's query block */
#define NICFW_RS_Q_LO          0
#define NICFW_RS_Q_HI          1
#define NICFW_RS_ROWS          2              /* a1 row numbers */
/* PROBE_CONFIG parameter words */
#define NICFW_PC_W_LO          0
#define NICFW_PC_W_HI          1
#define NICFW_PC_W_BYTES       2
#define NICFW_PC_PROBES        3
#define NICFW_PC_HIDDEN        4
#define NICFW_PC_X_BASE        5
/* PROBE_STEP: a0 = rows, a1 = bytes from one row to the next */
#define NICFW_PS_TAP_LO        0
#define NICFW_PS_TAP_HI        1
#define NICFW_PS_ROWS          2
/* WD_CONFIG: a0 = BF16 elements of a row, a1 = bytes from one row to the next */
/* WD_SCAN: a0 = rows; parameter words: the buffer (low, high), then a0 row numbers.
 * Results: non-finite elements, the first one's row (as listed), element and bits. */
#define NICFW_WS_TAP_LO        0
#define NICFW_WS_TAP_HI        1
#define NICFW_WS_ROWS          2
#define NICFW_WR_BAD           0
#define NICFW_WR_ROW           1
#define NICFW_WR_ELEM          2
#define NICFW_WR_BITS          3
#define NICFW_WR_NONE          0xFFFFFFFFu    /* row / element words when nothing was found */

/* The patcher (ARC 48). Per layer it holds one steering direction: a row of signed bytes as long
 * as the hidden state. A step names rows of each layer's output; per row and layer the core
 * returns the product of the row (12-bit fixed point, as the probes') with the direction, and
 * the row's sum of squares. The products of one layer (the trigger) drive the dose rule of the
 * lane the rows belong to. Every lane's dose is kept in a small control table in device memory,
 * which a projection kernel reads: h' = h - dose * (h . r) * r.
 *
 * A dose is a signed fixed-point number, NICFW_ALPHA_ONE = 1.0.
 *
 * The rule of a lane in mode AUTO, row by row (d = the trigger layer's product of the row):
 *   d > THR_ON            the rule fires: armed, and the hold count is set to HOLD;
 *   armed and d < THR_OFF the hold count goes down by one; at zero the rule is released
 *                         (HOLD = NICFW_HOLD_FOREVER never counts down);
 *   the dose moves toward ALPHA when armed and toward 0 when not: at once when RAMP is 0,
 *   else by RAMP per row.
 * In mode MANUAL the dose is the one STEER_CTL gave, in mode OFF it is 0.
 *
 * Beside the layers' directions the core holds up to NICFW_MAX_STEER_READS prompt readings: a
 * direction and a threshold each, for a token of the prompt where the trigger layer's own
 * direction does not tell the two sides apart. A step that names one (STEER_STEP a3, bits 8 up:
 * its number + 1) reads its rows against that direction alone, one cell per row from the first
 * buffer address, and its products run the rule with that reading's threshold as THR_ON and
 * THR_OFF. */
#define NICFW_ALPHA_ONE        256
#define NICFW_ALPHA_LIMIT      1024           /* doses lie in -LIMIT .. +LIMIT */
#define NICFW_SM_OFF           0
#define NICFW_SM_MANUAL        1
#define NICFW_SM_AUTO          2
#define NICFW_HOLD_FOREVER     0xFFFFFFFFu
#define NICFW_LANE_ALL         0xFFFFFFFFu    /* STEER_CTL a0: every lane */
#define NICFW_SF_BEGIN         1u             /* STEER_CTL a3: a request begins on the lane (rule state and counts cleared) */
#define NICFW_SF_RULE          1u             /* STEER_STEP a3: the rows drive the lane's rule */
#define NICFW_SF_READ_SHIFT    8              /* STEER_STEP a3: a prompt reading's number + 1, from this bit up */
/* STEER_CONFIG parameter words */
#define NICFW_SC_BUF_LO        0              /* the buffer: the control table, then one direction row per layer, then one per prompt reading */
#define NICFW_SC_BUF_HI        1
#define NICFW_SC_BUF_BYTES     2
#define NICFW_SC_LAYERS        3
#define NICFW_SC_HIDDEN        4
#define NICFW_SC_X_BASE        5
#define NICFW_SC_TRIGGER       6              /* which of the layers (in the order of the rows) drives the rule */
#define NICFW_SC_THR_ON        7              /* signed */
#define NICFW_SC_THR_OFF       8              /* signed, at most THR_ON */
#define NICFW_SC_ALPHA         9              /* signed: the dose of an armed rule */
#define NICFW_SC_RAMP          10             /* dose per row; 0 = at once */
#define NICFW_SC_HOLD          11
#define NICFW_SC_LANES         12
#define NICFW_SC_READS         13             /* prompt readings, 0 .. NICFW_MAX_STEER_READS */
#define NICFW_SC_READ_THR      14             /* signed: one threshold per prompt reading */
/* STEER_STEP parameter words: one buffer address (low, high) per layer, then a0 row numbers */
#define NICFW_SS_TAPS          0
#define NICFW_SS_ROWS          32             /* 2 * NICFW_MAX_STEER_LAYERS */
/* STEER_STEP result words: a head, then per row (as listed) and layer two words */
#define NICFW_SR_ALPHA_IN      0              /* the lane's dose before the rows */
#define NICFW_SR_ALPHA_OUT     1              /* the lane's dose after them */
#define NICFW_SR_ARMED         2
#define NICFW_SR_FIRED         3              /* rows of this request that fired the rule */
#define NICFW_SR_FIRED_ALL     4              /* the same, and the rows the rule saw, since the lane's request began */
#define NICFW_SR_ROWS_ALL      5
#define NICFW_SR_EPOCH         6              /* the control table's epoch after the request */
#define NICFW_SR_HEAD          8
#define NICFW_SR_CELL_WORDS    2              /* the product, then the sum of squares / 16 */
#define NICFW_SR_NORM_SHIFT    4
/* The control table: the first NICFW_CT_BYTES of the buffer, 32-bit words. Two slots; the core
 * fills the slot that is not live, then makes it live with one store. A reader takes the word
 * LIVE, then that slot: it never sees a slot half written. */
#define NICFW_CT_BYTES         256
#define NICFW_CT_MAGIC_WORD    0x52545347     /* "GSTR" */
#define NICFW_CT_LIVE          0              /* word: the live slot, 0 or 1 */
#define NICFW_CT_EPOCH         1              /* word: updates so far; the live slot's SEQ */
#define NICFW_CT_MAGIC         2
#define NICFW_CT_LANES         3
#define NICFW_CT_SLOT0         8              /* word of slot 0; slot 1 follows */
#define NICFW_CT_SLOT_WORDS    24
#define NICFW_CTS_SEQ          0
#define NICFW_CTS_ALPHA        1              /* NICFW_MAX_STEER_LANES signed words: each lane's dose */

/* The recorder (ARC 47). It reads, and only reads, three counters of each of the 16 signal sets
 * of sync manager 3 (config space, uncached): the first MME, TPC and EDMA slot of a set. A set's
 * counters rise while a launch runs on it and go back to zero, one after another, when it ends.
 * One record per launch: when it started, when its counters last rose, when the reset began and
 * ended, the highest counts, and the time at every 64 MME signals. The core keeps the newest
 * NICFW_FR_RING records in its data memory; FR_READ copies up to NICFW_FR_READ_MAX of them. */
#define NICFW_FR_SETS          16
#define NICFW_FR_SM_BASE       0xF4702000u    /* sync manager 3, object 2048: signal set 0 */
#define NICFW_FR_SET_STRIDE    0x200u         /* 128 objects per set */
#define NICFW_FR_MME_OFF       0x000u         /* slot 0 */
#define NICFW_FR_TPC_OFF       0x040u         /* slot 16 */
#define NICFW_FR_EDMA_OFF      0x140u         /* slot 80 */
#define NICFW_FR_COUNT_MASK    0x7FFFu        /* bits 14:0 hold the count */
#define NICFW_FR_BUCKETS       16
#define NICFW_FR_BUCKET_STEP   64             /* MME signals per progress mark */
#define NICFW_FR_REC_WORDS     32
#define NICFW_FR_RING          128            /* records the core keeps */
#define NICFW_FR_READ_MAX      31             /* records one FR_READ copies */
#define NICFW_FR_RES_HEAD      4              /* result words before the first record */
/* record words */
#define NICFW_FRR_SEQ          0              /* 1-based, in the order the launches ended */
#define NICFW_FRR_SET          1
#define NICFW_FRR_T_START      2              /* TIMER0 cycles */
#define NICFW_FRR_T_LAST       3
#define NICFW_FRR_T_RESET      4
#define NICFW_FRR_T_DONE       5
#define NICFW_FRR_MME          6              /* highest counts */
#define NICFW_FRR_TPC          7
#define NICFW_FRR_EDMA         8
#define NICFW_FRR_SAMPLES      9
#define NICFW_FRR_FLAGS        10             /* bit 0: the counters went to zero one after another */
#define NICFW_FRR_BUCKET0      11             /* cycles from the start to 64 * (k + 1) MME signals; 0 = not reached */
/* FR_READ result words */
#define NICFW_FRS_WRITTEN      0              /* records written since FR_START */
#define NICFW_FRS_FIRST        1              /* sequence number of the first record copied */
#define NICFW_FRS_COUNT        2              /* records copied */
#define NICFW_FRS_PASSES       3              /* sampling passes since FR_START */

#ifndef __ASSEMBLER__
#include <stdint.h>
struct nicfw_block {
    uint32_t magic;          /* 0x00 */
    uint32_t version;        /* 0x04 */
    uint32_t state;          /* 0x08 */
    uint32_t heartbeat;      /* 0x0c  loop count */
    uint32_t timer;          /* 0x10  TIMER0 COUNT0, copied right after the heartbeat */
    uint32_t timer_at_boot;  /* 0x14 */
    uint32_t canary_seen;    /* 0x18  DCCM word 0 as last read (the runtime writes 0x10000) */
    uint32_t arc_num;        /* 0x1c  aux ARC_NUM read at boot */
    uint32_t role;           /* 0x20  NICFW_ROLE_* */
    uint32_t configured;     /* 0x24  1 after a CONFIG request succeeded */
    uint32_t f_ecr;          /* 0x28  fault: ECR */
    uint32_t f_eret;         /* 0x2c */
    uint32_t f_efa;          /* 0x30 */
    uint32_t f_erstatus;     /* 0x34 */
    uint32_t f_icause;       /* 0x38 */
    uint32_t answered;       /* 0x3c  requests answered */
    uint32_t req_seq;        /* 0x40  the engine writes kind and arguments first, this word last */
    uint32_t req_kind;       /* 0x44 */
    uint32_t req_a0;         /* 0x48 */
    uint32_t req_a1;         /* 0x4c */
    uint32_t ack_seq;        /* 0x50  the core writes the answer first, this word last */
    uint32_t ack_status;     /* 0x54 */
    uint32_t ack_value;      /* 0x58  TIMER0 cycles the request took */
    uint32_t ack_kind;       /* 0x5c  echo */
    uint32_t ack_a0;         /* 0x60  echo */
    uint32_t hs_addr;        /* 0x64  aux SCRATCHPAD_0 */
    uint32_t hs_cfg_addr;    /* 0x68  aux SCRATCHPAD_1 (not used) */
    uint32_t hs_cfg_size;    /* 0x6c  aux SCRATCHPAD_2 (not used) */
    uint32_t hs_value;       /* 0x70 */
    uint32_t hs_state;       /* 0x74  NICFW_HS_* */
    uint32_t ack_extra;      /* 0x78  second result word */
    uint32_t req_a2;         /* 0x7c */
    uint32_t req_a3;         /* 0x80 */
    uint32_t win_state[2];   /* 0x84  NICFW_WIN_ST_* of window 0, window 1 */
    uint32_t win_msb[2];     /* 0x8c  registers as last read back */
    uint32_t win_lsb[2];     /* 0x94 */
    uint32_t win_ofs[2];     /* 0x9c */
    uint32_t win_base[2];    /* 0xa4  byte offset of the buffer inside the window */
    uint32_t win_len[2];     /* 0xac  usable bytes from win_base */
    uint32_t win_orig_msb[2];/* 0xb4  as found at boot */
    uint32_t win_orig_lsb[2];/* 0xbc */
    uint32_t win_orig_ofs[2];/* 0xc4 */
    uint32_t win_sets;       /* 0xcc  window register writes done */
    uint32_t saturated;      /* 0xd0  elements that hit a fixed-point limit, since the last CONFIG */
    uint32_t fr_written;     /* 0xd4  recorder: records written since FR_START */
    uint32_t fr_passes;      /* 0xd8  recorder: sampling passes since FR_START */
    uint32_t fr_active;      /* 0xdc  recorder: sets with a launch counting (bit per set) */
    uint32_t fr_resetting;   /* 0xe0  recorder: sets whose counters are going back to zero */
    uint32_t fr_cold;        /* 0xe4  recorder: the idle set the next pass also reads */
    uint32_t caps;           /* 0xe8  NICFW_CAP_* */
};
#endif

/* byte offsets for the assembly fault handler */
#define NICFW_O_STATE     0x08
#define NICFW_O_ECR       0x28
#define NICFW_O_ERET      0x2c
#define NICFW_O_EFA       0x30
#define NICFW_O_ERSTATUS  0x34
#define NICFW_O_ICAUSE    0x38

#endif
