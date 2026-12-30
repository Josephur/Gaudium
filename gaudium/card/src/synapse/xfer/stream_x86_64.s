# Copies whole 64-byte lines past the processor's caches. System V AMD64. The caller owns the disjoint source and destination
# ranges, aligns the destination to 64 bytes and copies each short edge.
.text
.p2align 4
.globl gaudium_stream_lines
.type gaudium_stream_lines, @function
gaudium_stream_lines:
    testq %rdx, %rdx
    jz .Ldone
.p2align 4
.Lline:
    prefetchnta 512(%rdi)
    movdqu  0(%rdi), %xmm0
    movdqu 16(%rdi), %xmm1
    movdqu 32(%rdi), %xmm2
    movdqu 48(%rdi), %xmm3
    movntdq %xmm0,  0(%rsi)
    movntdq %xmm1, 16(%rsi)
    movntdq %xmm2, 32(%rsi)
    movntdq %xmm3, 48(%rsi)
    addq $64, %rdi
    addq $64, %rsi
    decq %rdx
    jne .Lline
    sfence
.Ldone:
    ret
.size gaudium_stream_lines, .-gaudium_stream_lines
.section .note.GNU-stack,"",@progbits
