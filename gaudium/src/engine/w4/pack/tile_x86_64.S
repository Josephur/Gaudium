// Packs one tile of 4-bit expert codes and scales (SSE2).
// Linux x86-64 System V ABI, baseline SSE2 (mandatory on x86-64; no CPUID dispatch needed).
// Implements the 16x16 byte transpose and L1-blocked streaming bursts for MXFP4 tile packing
// in one FFI call per tile with zero external library calls and unaligned src/dst support.

.text

// Internal leaf: finishes stages 2..4 of the 16x16 byte transpose on one 8-column half
// already in %xmm0..%xmm7 (after stage-1 punpck{l,h}bw) and writes the 8 resulting 16-byte
// vectors to %rax + {0, 256, 512, 768, 1024, 1280, 1536, 1792}.
// Preconditions: %rax is 16-byte aligned.
// Preserves all GPRs; clobbers %xmm0..%xmm15.
.type .Ltranspose8_finish_store, @function
.Ltranspose8_finish_store:
    // Stage 2: unpack{lo,hi}_epi16 -> b[0..7] in %xmm8..%xmm15.
    movdqa %xmm0, %xmm8
    punpcklwd %xmm1, %xmm8
    movdqa %xmm0, %xmm12
    punpckhwd %xmm1, %xmm12

    movdqa %xmm2, %xmm9
    punpcklwd %xmm3, %xmm9
    movdqa %xmm2, %xmm13
    punpckhwd %xmm3, %xmm13

    movdqa %xmm4, %xmm10
    punpcklwd %xmm5, %xmm10
    movdqa %xmm4, %xmm14
    punpckhwd %xmm5, %xmm14

    movdqa %xmm6, %xmm11
    punpcklwd %xmm7, %xmm11
    movdqa %xmm6, %xmm15
    punpckhwd %xmm7, %xmm15

    // Stage 3: unpack{lo,hi}_epi32 -> c[0..7] in %xmm0..%xmm7.
    movdqa %xmm8, %xmm0
    punpckldq %xmm9, %xmm0
    movdqa %xmm8, %xmm2
    punpckhdq %xmm9, %xmm2

    movdqa %xmm10, %xmm1
    punpckldq %xmm11, %xmm1
    movdqa %xmm10, %xmm3
    punpckhdq %xmm11, %xmm3

    movdqa %xmm12, %xmm4
    punpckldq %xmm13, %xmm4
    movdqa %xmm12, %xmm6
    punpckhdq %xmm13, %xmm6

    movdqa %xmm14, %xmm5
    punpckldq %xmm15, %xmm5
    movdqa %xmm14, %xmm7
    punpckhdq %xmm15, %xmm7

    // Stage 4: unpack{lo,hi}_epi64 -> store 8 rows at 256-byte stride.
    movdqa %xmm0, %xmm8
    punpcklqdq %xmm1, %xmm0
    punpckhqdq %xmm1, %xmm8
    movdqa %xmm0, 0(%rax)
    movdqa %xmm8, 256(%rax)

    movdqa %xmm2, %xmm9
    punpcklqdq %xmm3, %xmm2
    punpckhqdq %xmm3, %xmm9
    movdqa %xmm2, 512(%rax)
    movdqa %xmm9, 768(%rax)

    movdqa %xmm4, %xmm10
    punpcklqdq %xmm5, %xmm4
    punpckhqdq %xmm5, %xmm10
    movdqa %xmm4, 1024(%rax)
    movdqa %xmm10, 1280(%rax)

    movdqa %xmm6, %xmm11
    punpcklqdq %xmm7, %xmm6
    punpckhqdq %xmm7, %xmm11
    movdqa %xmm6, 1536(%rax)
    movdqa %xmm11, 1792(%rax)
    ret
.size .Ltranspose8_finish_store, .-.Ltranspose8_finish_store

// One pair-of-pairs step for interleaved MXFP4 codes:
// reads 4 rows (even0, odd0, even1, odd1) from %r8 with stride %rsi (rb),
// splits/repacks low and high nibbles, runs stage-1 byte unpack, keeps lo_a[i]
// in \dst_reg, and spills lo_a[8+i], hi_a[i], hi_a[8+i] to 64-byte-aligned stack.
// Expects %xmm14 = 16x 0x0F and %xmm15 = 16x 0xF0.
.macro CODE_STAGE1_PAIR dst_reg, off
    movdqu (%r8), %xmm8
    movdqu (%r8, %rsi), %xmm9
    leaq (%r8, %rsi, 2), %r8

    movdqa %xmm8, %xmm10
    pand %xmm14, %xmm10
    movdqa %xmm9, %xmm12
    pand %xmm14, %xmm12
    psllw $4, %xmm12
    por %xmm12, %xmm10              // xmm10 = lo0

    movdqa %xmm8, %xmm11
    psrlw $4, %xmm11
    pand %xmm14, %xmm11
    pand %xmm15, %xmm9
    por %xmm9, %xmm11               // xmm11 = hi0

    movdqu (%r8), %xmm8
    movdqu (%r8, %rsi), %xmm9
    leaq (%r8, %rsi, 2), %r8

    movdqa %xmm8, %xmm12
    pand %xmm14, %xmm12
    movdqa %xmm9, %xmm13
    pand %xmm14, %xmm13
    psllw $4, %xmm13
    por %xmm13, %xmm12              // xmm12 = lo1

    psrlw $4, %xmm8
    pand %xmm14, %xmm8
    pand %xmm15, %xmm9
    por %xmm9, %xmm8                // xmm8 = hi1

    movdqa %xmm10, \dst_reg
    punpcklbw %xmm12, \dst_reg      // lo_a[i]
    punpckhbw %xmm12, %xmm10        // lo_a[8+i]
    movdqa %xmm10, (16384 + \off)(%rsp)

    movdqa %xmm11, %xmm13
    punpcklbw %xmm8, %xmm13         // hi_a[i]
    movdqa %xmm13, (16512 + \off)(%rsp)
    punpckhbw %xmm8, %xmm11         // hi_a[8+i]
    movdqa %xmm11, (16640 + \off)(%rsp)
.endm

// void gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2(
//     const uint8_t *src_tile, size_t rb, uint8_t *dst_tile)
// Processes all full 16-byte column strips (64-byte strips first, then 16-byte strips)
// covering columns 0..(rb & ~15). Leaves any <16 odd tail untouched.
.globl gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2
.type gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2, @function
gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2:
    cmpq $16, %rsi
    jb .Lcodes_ret_early

    pushq %rbp
    movq %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    // 64-byte-aligned stack frame:
    //   0..16383:     col_buf [[u8; 256]; 64]
    //   16384..16511: spill lo_a[8..15]
    //   16512..16639: spill hi_a[0..7]
    //   16640..16767: spill hi_a[8..15]
    // Probe each 4 KiB guard page while descending.
    andq $-64, %rsp
    subq $4096, %rsp
    movq $0, (%rsp)
    subq $4096, %rsp
    movq $0, (%rsp)
    subq $4096, %rsp
    movq $0, (%rsp)
    subq $4096, %rsp
    movq $0, (%rsp)
    subq $384, %rsp

    movq %rsi, %r10
    shlq $5, %r10                   // r10 = 32 * rb (row stride per bh0 += 16)
    xorl %ebx, %ebx                 // rbx = cp0 = 0
    movq %rdx, %r15                 // r15 = dst_cur = dst_tile

.Lcodes_strip_loop:
    movq %rsi, %rax
    subq %rbx, %rax                 // remaining = rb - cp0
    cmpq $16, %rax
    jb .Lcodes_done
    movl $16, %r12d                 // r12 = strip width (16 or 64)
    cmpq $64, %rax
    jb .Lcodes_have_strip
    movl $64, %r12d
.Lcodes_have_strip:
    leaq (%rdi, %rbx), %r9          // r9 = src_tile + cp0 (bh0 = 0)
    xorl %r13d, %r13d               // r13 = bh0 = 0

.Lcodes_bh_loop:
    xorl %r14d, %r14d               // r14 = s = 0

.Lcodes_s_loop:
    // Load nibble masks: xmm14 = 16x 0x0F, xmm15 = 16x 0xF0.
    movl $0x0F0F0F0F, %eax
    movd %eax, %xmm14
    pshufd $0, %xmm14, %xmm14
    movdqa %xmm14, %xmm15
    psllw $4, %xmm15

    leaq (%r9, %r14), %r8           // r8 = src_tile + (2*bh0)*rb + cp0 + s
    CODE_STAGE1_PAIR %xmm0, 0
    CODE_STAGE1_PAIR %xmm1, 16
    CODE_STAGE1_PAIR %xmm2, 32
    CODE_STAGE1_PAIR %xmm3, 48
    CODE_STAGE1_PAIR %xmm4, 64
    CODE_STAGE1_PAIR %xmm5, 80
    CODE_STAGE1_PAIR %xmm6, 96
    CODE_STAGE1_PAIR %xmm7, 112

    // rax = &col_buf[s][bh0] = rsp + (s << 8) + bh0
    movq %r14, %rax
    shlq $8, %rax
    addq %r13, %rax
    addq %rsp, %rax
    call .Ltranspose8_finish_store

    // lo_a[8..15] -> &col_buf[s + 8][bh0]
    movdqa 16384(%rsp), %xmm0
    movdqa 16400(%rsp), %xmm1
    movdqa 16416(%rsp), %xmm2
    movdqa 16432(%rsp), %xmm3
    movdqa 16448(%rsp), %xmm4
    movdqa 16464(%rsp), %xmm5
    movdqa 16480(%rsp), %xmm6
    movdqa 16496(%rsp), %xmm7
    addq $2048, %rax
    call .Ltranspose8_finish_store

    // hi_a[0..7] -> &col_buf[s][128 + bh0]
    movdqa 16512(%rsp), %xmm0
    movdqa 16528(%rsp), %xmm1
    movdqa 16544(%rsp), %xmm2
    movdqa 16560(%rsp), %xmm3
    movdqa 16576(%rsp), %xmm4
    movdqa 16592(%rsp), %xmm5
    movdqa 16608(%rsp), %xmm6
    movdqa 16624(%rsp), %xmm7
    leaq -1920(%rax), %rax
    call .Ltranspose8_finish_store

    // hi_a[8..15] -> &col_buf[s + 8][128 + bh0]
    movdqa 16640(%rsp), %xmm0
    movdqa 16656(%rsp), %xmm1
    movdqa 16672(%rsp), %xmm2
    movdqa 16688(%rsp), %xmm3
    movdqa 16704(%rsp), %xmm4
    movdqa 16720(%rsp), %xmm5
    movdqa 16736(%rsp), %xmm6
    movdqa 16752(%rsp), %xmm7
    addq $2048, %rax
    call .Ltranspose8_finish_store

    addq $16, %r14
    cmpq %r12, %r14
    jb .Lcodes_s_loop

    addq %r10, %r9                  // r9 += 32 * rb
    addq $16, %r13
    cmpq $128, %r13
    jb .Lcodes_bh_loop

    // Stream strip * 256 bytes sequentially from L1-hot col_buf to dst_cur.
    movq %r12, %r11
    shlq $8, %r11                   // r11 = 16384 or 4096 (multiple of 64)
    xorl %ecx, %ecx
.Lcodes_flush:
    movdqa 0(%rsp, %rcx), %xmm0
    movdqa 16(%rsp, %rcx), %xmm1
    movdqa 32(%rsp, %rcx), %xmm2
    movdqa 48(%rsp, %rcx), %xmm3
    movdqu %xmm0, 0(%r15, %rcx)
    movdqu %xmm1, 16(%r15, %rcx)
    movdqu %xmm2, 32(%r15, %rcx)
    movdqu %xmm3, 48(%r15, %rcx)
    addq $64, %rcx
    cmpq %r11, %rcx
    jb .Lcodes_flush

    addq %r11, %r15
    addq %r12, %rbx
    jmp .Lcodes_strip_loop

.Lcodes_done:
    leaq -40(%rbp), %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
.Lcodes_ret_early:
    ret
.size gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2, .-gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2

// One pair step for MXFP4 scales: reads 2 rows from %r8 with stride %rsi (rs),
// runs stage-1 byte unpack, keeps a[i] in \dst_reg and spills a[8+i] to stack.
.macro SCALE_STAGE1_PAIR dst_reg, off
    movdqu (%r8), %xmm8
    movdqu (%r8, %rsi), %xmm9
    leaq (%r8, %rsi, 2), %r8
    movdqa %xmm8, \dst_reg
    punpcklbw %xmm9, \dst_reg
    punpckhbw %xmm9, %xmm8
    movdqa %xmm8, (4096 + \off)(%rsp)
.endm

// void gaudium_w4_pack_mxfp4_tile_scales_sse2(
//     const uint8_t *src_tile, size_t rs, uint8_t *dst_tile)
// Processes all full 16-byte scale strips covering blocks 0..(rs & ~15).
// Leaves any <16 odd tail untouched.
.globl gaudium_w4_pack_mxfp4_tile_scales_sse2
.type gaudium_w4_pack_mxfp4_tile_scales_sse2, @function
gaudium_w4_pack_mxfp4_tile_scales_sse2:
    cmpq $16, %rsi
    jb .Lscales_ret_early

    pushq %rbp
    movq %rsp, %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    // 64-byte-aligned stack frame:
    //   0..4095:    sbuf [[u8; 256]; 16]
    //   4096..4223: spill a[8..15]
    andq $-64, %rsp
    subq $4096, %rsp
    movq $0, (%rsp)
    subq $128, %rsp

    movq %rsi, %r10
    shlq $4, %r10                   // r10 = 16 * rs (row stride per r0 += 16)
    xorl %ebx, %ebx                 // rbx = b0 = 0
    movq %rdx, %r15                 // r15 = dst_cur = dst_tile

.Lscales_strip_loop:
    movq %rsi, %rax
    subq %rbx, %rax                 // remaining = rs - b0
    cmpq $16, %rax
    jb .Lscales_done

    leaq (%rdi, %rbx), %r9          // r9 = src_tile + b0 (r0 = 0)
    xorl %r13d, %r13d               // r13 = r0 = 0

.Lscales_row_loop:
    movq %r9, %r8
    SCALE_STAGE1_PAIR %xmm0, 0
    SCALE_STAGE1_PAIR %xmm1, 16
    SCALE_STAGE1_PAIR %xmm2, 32
    SCALE_STAGE1_PAIR %xmm3, 48
    SCALE_STAGE1_PAIR %xmm4, 64
    SCALE_STAGE1_PAIR %xmm5, 80
    SCALE_STAGE1_PAIR %xmm6, 96
    SCALE_STAGE1_PAIR %xmm7, 112

    // a[0..7] -> &sbuf[0][r0]
    leaq (%rsp, %r13), %rax
    call .Ltranspose8_finish_store

    // a[8..15] -> &sbuf[8][r0]
    movdqa 4096(%rsp), %xmm0
    movdqa 4112(%rsp), %xmm1
    movdqa 4128(%rsp), %xmm2
    movdqa 4144(%rsp), %xmm3
    movdqa 4160(%rsp), %xmm4
    movdqa 4176(%rsp), %xmm5
    movdqa 4192(%rsp), %xmm6
    movdqa 4208(%rsp), %xmm7
    addq $2048, %rax
    call .Ltranspose8_finish_store

    addq %r10, %r9                  // r9 += 16 * rs
    addq $16, %r13
    cmpq $256, %r13
    jb .Lscales_row_loop

    // Stream 4096 bytes sequentially from L1-hot sbuf to dst_cur.
    xorl %ecx, %ecx
.Lscales_flush:
    movdqa 0(%rsp, %rcx), %xmm0
    movdqa 16(%rsp, %rcx), %xmm1
    movdqa 32(%rsp, %rcx), %xmm2
    movdqa 48(%rsp, %rcx), %xmm3
    movdqu %xmm0, 0(%r15, %rcx)
    movdqu %xmm1, 16(%r15, %rcx)
    movdqu %xmm2, 32(%r15, %rcx)
    movdqu %xmm3, 48(%r15, %rcx)
    addq $64, %rcx
    cmpq $4096, %rcx
    jb .Lscales_flush

    addq $4096, %r15
    addq $16, %rbx
    jmp .Lscales_strip_loop

.Lscales_done:
    leaq -40(%rbp), %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
.Lscales_ret_early:
    ret
.size gaudium_w4_pack_mxfp4_tile_scales_sse2, .-gaudium_w4_pack_mxfp4_tile_scales_sse2

.section .note.GNU-stack,"",@progbits
