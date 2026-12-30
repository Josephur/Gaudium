// The inner loops of the image resize (AVX2).
// Linux x86-64 System V ABI. The AVX2 passes of `vision::resize` for a native OpenRattle build:
// the sums, rounding and clamping of the intrinsics in resize.rs, instruction for instruction.
// The caller has checked AVX2 and every bound. Only caller-saved registers are used.

.section .rodata
.balign 32
// Four pixels of RGB to word pairs: (pixel 0, pixel 1) of each channel, then (pixel 2, pixel 3).
.Lpairs:
    .byte 0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1
    .byte 6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1, -1, -1, -1, -1
// Four weights to the same pairs: (weight 0, weight 1) four times, then (weight 2, weight 3).
.Lspread:
    .byte 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3
    .byte 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7

.text

// (rows, len, k, taps, precision, out): `taps` rows of `len` bytes lie one behind the other at
// `rows`. Stores the first len / 16 * 16 bytes of clamp((sum of row[j] * k[j] + half) >> precision).
// precision is 1 to 31. Loads nothing behind those bytes of a row and nothing behind k[taps - 1].
.globl gaudium_vision_resize_column_avx2
.type gaudium_vision_resize_column_avx2, @function
gaudium_vision_resize_column_avx2:
    movq %rsi, %r10
    andq $-16, %r10
    jz .Lcolumn_done
    addq %r9, %r10                      // r10: end of the whole blocks of out
    movq %rcx, %r11                     // r11: taps
    vmovd %r8d, %xmm5                   // xmm5: shift
    leal -1(%r8), %ecx
    movl $1, %eax
    shll %cl, %eax
    vmovd %eax, %xmm4
    vpbroadcastd %xmm4, %ymm4           // ymm4: half
.Lcolumn_block:
    vmovdqa %ymm4, %ymm0                // ymm0: sums of bytes 0 to 7
    vmovdqa %ymm4, %ymm1                // ymm1: sums of bytes 8 to 15
    movq %rdi, %r8                      // r8: this block in the next row
    movq %rdx, %rcx                     // rcx: the next weight
    movq %r11, %rax                     // rax: rows left
    cmpq $2, %rax
    jb .Lcolumn_last
.Lcolumn_pair:
    vmovdqu (%r8), %xmm2
    vmovdqu (%r8,%rsi), %xmm3
    vpbroadcastd (%rcx), %ymm6          // (k[j], k[j + 1]) in every pair of words
    vpunpckhbw %xmm3, %xmm2, %xmm7
    vpunpcklbw %xmm3, %xmm2, %xmm2
    vpmovzxbw %xmm2, %ymm2
    vpmovzxbw %xmm7, %ymm7
    vpmaddwd %ymm6, %ymm2, %ymm2
    vpmaddwd %ymm6, %ymm7, %ymm7
    vpaddd %ymm2, %ymm0, %ymm0
    vpaddd %ymm7, %ymm1, %ymm1
    leaq (%r8,%rsi,2), %r8
    addq $4, %rcx
    subq $2, %rax
    cmpq $2, %rax
    jae .Lcolumn_pair
.Lcolumn_last:
    testq %rax, %rax
    jz .Lcolumn_store
    vmovdqu (%r8), %xmm2                // an odd row pairs with itself and the weight 0
    movzwl (%rcx), %eax
    vmovd %eax, %xmm6
    vpbroadcastd %xmm6, %ymm6
    vpunpckhbw %xmm2, %xmm2, %xmm7
    vpunpcklbw %xmm2, %xmm2, %xmm2
    vpmovzxbw %xmm2, %ymm2
    vpmovzxbw %xmm7, %ymm7
    vpmaddwd %ymm6, %ymm2, %ymm2
    vpmaddwd %ymm6, %ymm7, %ymm7
    vpaddd %ymm2, %ymm0, %ymm0
    vpaddd %ymm7, %ymm1, %ymm1
.Lcolumn_store:
    vpsrad %xmm5, %ymm0, %ymm0
    vpsrad %xmm5, %ymm1, %ymm1
    vpackssdw %ymm1, %ymm0, %ymm0
    vpermq $0xd8, %ymm0, %ymm0
    vextracti128 $1, %ymm0, %xmm1
    vpackuswb %xmm1, %xmm0, %xmm0
    vmovdqu %xmm0, (%r9)
    addq $16, %rdi
    addq $16, %r9
    cmpq %r10, %r9
    jb .Lcolumn_block
    vzeroupper
.Lcolumn_done:
    ret
.size gaudium_vision_resize_column_avx2, .-gaudium_vision_resize_column_avx2

// (row, lo, w, each, precision, out, pixels): window x begins at byte lo[x] of `row` and has the
// `each` groups of four int16 weights from w[x * each] on. Stores three bytes a window:
// clamp((sum of pixel * weight + half) >> precision) of each channel. each is not 0, precision is
// 1 to 31. Loads 12 * each + 4 bytes of a window, 8 bytes of a group and 8 bytes of lo[x].
.globl gaudium_vision_resize_row_avx2
.type gaudium_vision_resize_row_avx2, @function
gaudium_vision_resize_row_avx2:
    movq 8(%rsp), %r10                  // r10: windows left
    testq %r10, %r10
    jz .Lrow_done
    movq %rcx, %r11                     // r11: each
    vmovd %r8d, %xmm5                   // xmm5: shift
    leal -1(%r8), %ecx
    movl $1, %eax
    shll %cl, %eax
    vmovd %eax, %xmm4
    vpbroadcastd %xmm4, %xmm4           // xmm4: half
    vmovdqa .Lpairs(%rip), %ymm6
    vmovdqa .Lspread(%rip), %ymm7
.Lrow_window:
    movq (%rsi), %r8
    addq %rdi, %r8                      // r8: the next four pixels of the window
    movq %r11, %rax                     // rax: groups left
    vpxor %xmm0, %xmm0, %xmm0           // ymm0: sums
.Lrow_group:
    vbroadcasti128 (%r8), %ymm1
    vpbroadcastq (%rdx), %ymm2
    vpshufb %ymm6, %ymm1, %ymm1
    vpshufb %ymm7, %ymm2, %ymm2
    vpmaddwd %ymm2, %ymm1, %ymm1
    vpaddd %ymm1, %ymm0, %ymm0
    addq $12, %r8
    addq $8, %rdx
    decq %rax
    jnz .Lrow_group
    vextracti128 $1, %ymm0, %xmm1
    vpaddd %xmm1, %xmm0, %xmm0
    vpaddd %xmm4, %xmm0, %xmm0
    vpsrad %xmm5, %xmm0, %xmm0
    vpackssdw %xmm0, %xmm0, %xmm0
    vpackuswb %xmm0, %xmm0, %xmm0
    vmovd %xmm0, %eax
    movw %ax, (%r9)
    shrl $16, %eax
    movb %al, 2(%r9)
    addq $8, %rsi
    addq $3, %r9
    decq %r10
    jnz .Lrow_window
    vzeroupper
.Lrow_done:
    ret
.size gaudium_vision_resize_row_avx2, .-gaudium_vision_resize_row_avx2

.section .note.GNU-stack,"",@progbits
