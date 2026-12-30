// Turns a row of BF16 weights into FP8 codes, 16 at a time (AVX2).
// Linux x86-64 System V. (src, dst, count, scale) in rdi, rsi, rdx, xmm0.
// The caller checks AVX2 and supplies a nonzero multiple of 16 values in disjoint slices.
// No alignment requirement. Only caller-saved registers are used.

.section .rodata
.p2align 2
.Labs:   .long 0x7fffffff
.Linf:   .long 0x7f800000
.Lsmall: .long 0x3c800000
.Lmagic: .long 0x46800000
.Lbias:  .long 0xc407ffff
.Lone:   .long 1
.Lcap:   .long 119
.Lmask:  .long 127

.text
// Eight scaled f32 values to eight codes in dwords. As in e4m3_rne, keep
// the sign even for zeros and NaNs. ymm10 holds the unsigned magnitude.
.macro code v
    vmulps %ymm0, \v, \v
    vpand %ymm1, \v, %ymm10
    vpandn \v, %ymm1, \v
    vpsrld $24, \v, \v
    // Fold the exponent change into the rounding bias before shifting.
    // 0xc407ffff = 0x7ffff - (120 << 23), modulo 2^32. The low retained
    // bit breaks ties. The result below 2^-6 is discarded.
    vpsrld $20, %ymm10, %ymm11
    vpand %ymm6, %ymm11, %ymm11
    vpaddd %ymm5, %ymm10, %ymm12
    vpaddd %ymm11, %ymm12, %ymm12
    vpsrld $20, %ymm12, %ymm12
    vpminud %ymm7, %ymm12, %ymm12
    // The ULP at 2^14 is 2^-9. The low bits of the sum round small values
    // exactly like (a * 512 + 2^23), scaled down by 512.
    vaddps %ymm4, %ymm10, %ymm11
    vpcmpgtd %ymm10, %ymm3, %ymm13
    vblendvps %ymm13, %ymm11, %ymm12, %ymm12
    // Replace NaNs with 0x7f and restore the sign.
    vpcmpgtd %ymm2, %ymm10, %ymm10
    vpor %ymm10, %ymm12, %ymm12
    vpand %ymm8, %ymm12, %ymm12
    vpor %ymm12, \v, \v
.endm
.macro encode name, size
.globl \name
.type \name, @function
\name:
    vbroadcastss %xmm0, %ymm0
    vpbroadcastd .Labs(%rip), %ymm1
    vpbroadcastd .Linf(%rip), %ymm2
    vpbroadcastd .Lsmall(%rip), %ymm3
    vpbroadcastd .Lmagic(%rip), %ymm4
    vpbroadcastd .Lbias(%rip), %ymm5
    vpbroadcastd .Lone(%rip), %ymm6
    vpbroadcastd .Lcap(%rip), %ymm7
    vpbroadcastd .Lmask(%rip), %ymm8
    vpxor %ymm9, %ymm9, %ymm9
    .p2align 4
1:
.if \size==2
    // Interleaving zeros below the words both widens them and puts
    // elements 0..3 and 8..11 in the first vector, ready for vpackusdw.
    vmovdqu (%rdi),%ymm15
    vpunpcklwd %ymm15, %ymm9, %ymm14
    vpunpckhwd %ymm15, %ymm9, %ymm15
.else
    vmovups (%rdi), %ymm14
    vmovups 32(%rdi), %ymm15
.endif
    code %ymm14
    code %ymm15
    vpackusdw %ymm15, %ymm14, %ymm14
.if \size==4
    // Consecutive f32 inputs need the two middle groups exchanged.
    vpermq $0xd8,%ymm14,%ymm14
.endif
    vextracti128 $1,%ymm14,%xmm15
    vpackuswb %xmm15,%xmm14,%xmm14
    vmovdqu %xmm14,(%rsi)
    addq $(16*\size),%rdi
    addq $16,%rsi
    subq $16,%rdx
    jne 1b
    vzeroupper
    ret
.size \name,.-\name
.endm
encode gaudium_fp8_bf16, 2
encode gaudium_fp8_f32, 4
.section .note.GNU-stack,"",@progbits
