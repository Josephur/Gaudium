/* Gaudium NIC-core firmware start file: vector table, reset code, fault handler, data-cache flush.
 *
 * Auxiliary registers are written by number so the listing shows exactly what is touched
 * (ARCv2 numbering: Synopsys ARCv2 ISA programmer's reference; the same numbers appear in the stock image
 * and in the vendor test start file).
 */
#include "nicfw.h"

#define AUX_STATUS32        0x0a
#define AUX_IC_CTRL         0x11
#define AUX_INT_VECTOR_BASE 0x25
#define AUX_DC_CTRL         0x48
#define AUX_VOLATILE        0x5e
#define AUX_ERET            0x400
#define AUX_ERSTATUS        0x402
#define AUX_ECR             0x403
#define AUX_EFA             0x404
#define AUX_ICAUSE          0x40a

#define BLOCK_BASE          (0x80000000 + NICFW_BLOCK_OFF)

/* ---- vector table: 21 entries, like the stock image (reset + 15 exceptions + 5 interrupts) ---- */
        .section .ivt, "a", @progbits
        .global __ivt
__ivt:
        .word   _start                  /* 0  reset */
        .rept   20
        .word   _trap                   /* 1..15 exceptions, 16..20 interrupts (none is enabled) */
        .endr

/* ---- the image's tag ("ATAG", magic, interface version, ~"ATAG"): the engine reads it from the file before loading ---- */
        .section .fwtag, "a", @progbits
        .global __fwtag
__fwtag:
        .word   0x47415441, NICFW_MAGIC, NICFW_VERSION, ~0x47415441

        .section .text.startup, "ax", @progbits
        .global _start
        .type   _start, @function
        .align  4
_start:
        /* 1. disable alignment checking (STATUS32.AD, bit 19), as the stock image and the vendor test do */
        lr      r5, [AUX_STATUS32]
        bset    r5, r5, 19
        kflag   r5
        /* 2. uncached ("volatile") region = 0xF000_0000-0xFFFF_FFFF (LBU), the stock NIC image's value */
        mov     r5, 0xF0000002
        sr      r5, [AUX_VOLATILE]
        /* 3. vector base = start of our HBM window, where .ivt is linked */
        mov     r5, __ivt
        sr      r5, [AUX_INT_VECTOR_BASE]
        /* 4. caches on, as the vendor start file does: I-cache enable; D-cache invalidate mode off, enable */
        lr      r5, [AUX_IC_CTRL]
        bclr    r5, r5, 0
        sr      r5, [AUX_IC_CTRL]
        lr      r5, [AUX_DC_CTRL]
        bclr    r5, r5, 6
        bclr    r5, r5, 0
        sr      r5, [AUX_DC_CTRL]
        /* 5. stack in DCCM (never in HBM: nothing of ours is ever written back through the D-cache) */
        mov     sp, __stack_top
        mov     fp, 0
        /* 6. zero .bss (DCCM, word aligned by the linker script) */
        mov     r2, __bss_start
        mov     r3, __bss_end
        mov     r4, 0
1:      cmp     r2, r3
        bhs     2f
        st.ab   r4, [r2, 4]
        b       1b
2:      bl      main
        b       _halt

/* Any exception or interrupt: record the cause in the control block, then halt this core.
 * Uses only r0/r1 and absolute DCCM stores, no stack, so it also works after a stack fault. */
        .global _trap
        .type   _trap, @function
        .align  4
_trap:
        mov     r1, BLOCK_BASE
        lr      r0, [AUX_ECR]
        st      r0, [r1, NICFW_O_ECR]
        lr      r0, [AUX_ERET]
        st      r0, [r1, NICFW_O_ERET]
        lr      r0, [AUX_EFA]
        st      r0, [r1, NICFW_O_EFA]
        lr      r0, [AUX_ERSTATUS]
        st      r0, [r1, NICFW_O_ERSTATUS]
        lr      r0, [AUX_ICAUSE]
        st      r0, [r1, NICFW_O_ICAUSE]
        mov     r0, NICFW_ST_FAULT
        st      r0, [r1, NICFW_O_STATE]
        /* fall through */
        .global _halt
        .type   _halt, @function
_halt:
        flag    1
        nop
        nop
        nop
        b       _halt

/* Flush the data cache (every dirty line is written back), wait for the flush to end, then invalidate it.
 * DC_FLSH = aux 0x4b, DC_CTRL = aux 0x48 (bit 8 = flush in progress), DC_IVDC = aux 0x47.  The wait is bounded.
 * Uses r0 and r1 only (caller-saved); a leaf, no stack. */
        .global dc_flush_inval
        .type   dc_flush_inval, @function
        .align  4
dc_flush_inval:
        mov     r0, 1
        sr      r0, [0x4b]
        mov     r1, 0x100000
1:      lr      r0, [0x48]
        and     r0, r0, 0x100
        breq    r0, 0, 2f
        sub     r1, r1, 1
        brne    r1, 0, 1b
2:      mov     r0, 1
        sr      r0, [0x47]
        j       [blink]
