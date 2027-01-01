// The matrix products of the host vision tower (AVX2 and FMA).
// Linux x86-64 System V ABI AVX2+FMA 6x16 microkernels for host vision GEMM and attention.
// Callers must verify CPU and OS support for AVX2 and FMA (via `vision::cpu::has_avx2_fma`)
// and enforce `a_pack.len() >= kc * 6`, `b_pack.len() >= kc * 16`, and `c.len() >= 96`.
.text

// void gaudium_host_vit_microkernel_6x16_bf16_avx2_fma(
//     usize kc,                // %rdi
//     const float *a_pack,     // %rsi  ([kc, 6] f32, k-major)
//     const uint16_t *b_pack,  // %rdx  ([kc, 16] bf16, k-major)
//     float *c                 // %rcx  ([6, 16] f32, row-major)
// );
.p2align 4
.globl gaudium_host_vit_microkernel_6x16_bf16_avx2_fma
.type gaudium_host_vit_microkernel_6x16_bf16_avx2_fma, @function
gaudium_host_vit_microkernel_6x16_bf16_avx2_fma:
    testq %rdi, %rdi
    jz .Lbf16_done

    vmovups   0(%rcx), %ymm0
    vmovups  32(%rcx), %ymm1
    vmovups  64(%rcx), %ymm2
    vmovups  96(%rcx), %ymm3
    vmovups 128(%rcx), %ymm4
    vmovups 160(%rcx), %ymm5
    vmovups 192(%rcx), %ymm6
    vmovups 224(%rcx), %ymm7
    vmovups 256(%rcx), %ymm8
    vmovups 288(%rcx), %ymm9
    vmovups 320(%rcx), %ymm10
    vmovups 352(%rcx), %ymm11

.p2align 4
.Lbf16_loop:
    vpmovzxwd  0(%rdx), %ymm12
    vpmovzxwd 16(%rdx), %ymm13
    vpslld $16, %ymm12, %ymm12
    vpslld $16, %ymm13, %ymm13

    vbroadcastss  0(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm0
    vfmadd231ps %ymm13, %ymm14, %ymm1

    vbroadcastss  4(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm2
    vfmadd231ps %ymm13, %ymm15, %ymm3

    vbroadcastss  8(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm4
    vfmadd231ps %ymm13, %ymm14, %ymm5

    vbroadcastss 12(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm6
    vfmadd231ps %ymm13, %ymm15, %ymm7

    vbroadcastss 16(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm8
    vfmadd231ps %ymm13, %ymm14, %ymm9

    vbroadcastss 20(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm10
    vfmadd231ps %ymm13, %ymm15, %ymm11

    addq $24, %rsi
    addq $32, %rdx
    decq %rdi
    jnz .Lbf16_loop

    vmovups %ymm0,    0(%rcx)
    vmovups %ymm1,   32(%rcx)
    vmovups %ymm2,   64(%rcx)
    vmovups %ymm3,   96(%rcx)
    vmovups %ymm4,  128(%rcx)
    vmovups %ymm5,  160(%rcx)
    vmovups %ymm6,  192(%rcx)
    vmovups %ymm7,  224(%rcx)
    vmovups %ymm8,  256(%rcx)
    vmovups %ymm9,  288(%rcx)
    vmovups %ymm10, 320(%rcx)
    vmovups %ymm11, 352(%rcx)

    vzeroupper
.Lbf16_done:
    ret
.size gaudium_host_vit_microkernel_6x16_bf16_avx2_fma, .-gaudium_host_vit_microkernel_6x16_bf16_avx2_fma

// void gaudium_host_vit_microkernel_6x16_f32_avx2_fma(
//     usize kc,             // %rdi
//     const float *a_pack,  // %rsi  ([kc, 6] f32, k-major)
//     const float *b_pack,  // %rdx  ([kc, 16] f32, k-major)
//     float *c              // %rcx  ([6, 16] f32, row-major)
// );
.p2align 4
.globl gaudium_host_vit_microkernel_6x16_f32_avx2_fma
.type gaudium_host_vit_microkernel_6x16_f32_avx2_fma, @function
gaudium_host_vit_microkernel_6x16_f32_avx2_fma:
    testq %rdi, %rdi
    jz .Lf32_done

    vmovups   0(%rcx), %ymm0
    vmovups  32(%rcx), %ymm1
    vmovups  64(%rcx), %ymm2
    vmovups  96(%rcx), %ymm3
    vmovups 128(%rcx), %ymm4
    vmovups 160(%rcx), %ymm5
    vmovups 192(%rcx), %ymm6
    vmovups 224(%rcx), %ymm7
    vmovups 256(%rcx), %ymm8
    vmovups 288(%rcx), %ymm9
    vmovups 320(%rcx), %ymm10
    vmovups 352(%rcx), %ymm11

.p2align 4
.Lf32_loop:
    vmovups  0(%rdx), %ymm12
    vmovups 32(%rdx), %ymm13

    vbroadcastss  0(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm0
    vfmadd231ps %ymm13, %ymm14, %ymm1

    vbroadcastss  4(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm2
    vfmadd231ps %ymm13, %ymm15, %ymm3

    vbroadcastss  8(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm4
    vfmadd231ps %ymm13, %ymm14, %ymm5

    vbroadcastss 12(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm6
    vfmadd231ps %ymm13, %ymm15, %ymm7

    vbroadcastss 16(%rsi), %ymm14
    vfmadd231ps %ymm12, %ymm14, %ymm8
    vfmadd231ps %ymm13, %ymm14, %ymm9

    vbroadcastss 20(%rsi), %ymm15
    vfmadd231ps %ymm12, %ymm15, %ymm10
    vfmadd231ps %ymm13, %ymm15, %ymm11

    addq $24, %rsi
    addq $64, %rdx
    decq %rdi
    jnz .Lf32_loop

    vmovups %ymm0,    0(%rcx)
    vmovups %ymm1,   32(%rcx)
    vmovups %ymm2,   64(%rcx)
    vmovups %ymm3,   96(%rcx)
    vmovups %ymm4,  128(%rcx)
    vmovups %ymm5,  160(%rcx)
    vmovups %ymm6,  192(%rcx)
    vmovups %ymm7,  224(%rcx)
    vmovups %ymm8,  256(%rcx)
    vmovups %ymm9,  288(%rcx)
    vmovups %ymm10, 320(%rcx)
    vmovups %ymm11, 352(%rcx)

    vzeroupper
.Lf32_done:
    ret
.size gaudium_host_vit_microkernel_6x16_f32_avx2_fma, .-gaudium_host_vit_microkernel_6x16_f32_avx2_fma

.section .note.GNU-stack,"",@progbits
