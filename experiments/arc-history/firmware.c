/* Built against the validated per-engine startup and DCCM mailbox ABI. */
#include "probe.h"
#ifndef ARC_SHARDED
#include "index.c"
#endif

#ifndef IMAGE_VERSION
#define IMAGE_VERSION HISTORY_VERSION
#endif
typedef uint32_t u32;
#define DCCM_WORDS ((volatile u32 *)0x80000000u)
#define PB ((volatile struct probe_block *)(0x80000000u + PROBE_DCCM_OFF))
#define LR(n) ({ u32 v; __asm__ volatile("lr %0, [" #n "]" : "=r"(v)); v; })

static void runtime_handshake(void) {
    u32 addr = LR(0x80000300);
    PB->hs_addr = addr;
    PB->hs_cfg_addr = LR(0x80000304);
    PB->hs_cfg_size = LR(0x80000308);
    PB->hs_value = PROBE_HS_VALUE;
    if ((addr & PROBE_HS_ADDR_MASK) != PROBE_HS_ADDR_BITS) {
        PB->hs_state = PROBE_HS_REFUSED;
        return;
    }
    __asm__ volatile("st.di %0, [%1]" : : "r"((u32)PROBE_HS_VALUE), "r"(addr) : "memory");
    PB->hs_state = PROBE_HS_DONE;
}

#define LOCAL_AT(type, offset) ((type *)(0x80000000u + (offset)))

int main(void) {
    PB->version = IMAGE_VERSION;
    PB->arc_num = LR(0x80000114);
    runtime_handshake();
    PB->state = PROBE_ST_RUN;
    PB->magic = PROBE_MAGIC;
    u32 heartbeat = 0;
    for (;;) {
        PB->heartbeat = ++heartbeat;
        DCCM_WORDS[1] = heartbeat;
        u32 seq = PB->req_seq;
        if (seq == PB->ack_seq) continue;
        u32 kind = PB->req_kind, n = PB->req_addr;
        #ifdef ARC_SHARDED
        int rc = shard_mailbox(PB->arc_num, kind, PB->req_pad, PB->req_arg2,
                               n, PB->req_arg3);
#else
        int rc = gaudium_history_process(LOCAL_AT(struct history_index, HISTORY_INDEX),
                       kind, PB->req_pad, PB->req_arg2, n, PB->req_arg3,
                       LOCAL_AT(volatile int32_t, HISTORY_INPUT),
                       LOCAL_AT(volatile struct history_reply, HISTORY_OUTPUT));
#endif
        PB->ack_kind = kind;
        PB->ack_addr = n;
        PB->ack_status = rc;
        PB->ack_value = 0;
        PB->answered++;
        PB->ack_seq = seq;
    }
}
