// CRC-32C with the processor's own instruction.
// Linux x86-64 System V ABI. Preserve the caller's RBX across CPUID.
.text
.globl gaudium_prompt_has_sse42
.type gaudium_prompt_has_sse42, @function
gaudium_prompt_has_sse42:
    movq %rbx, %r8
    movl $1, %eax
    cpuid
    movq %r8, %rbx
    shrl $20, %ecx
    andl $1, %ecx
    movl %ecx, %eax
    ret
.size gaudium_prompt_has_sse42, .-gaudium_prompt_has_sse42

// (previous checksum, bytes, length). The caller has checked SSE4.2.
.globl gaudium_prompt_crc32c_sse42
.type gaudium_prompt_crc32c_sse42, @function
gaudium_prompt_crc32c_sse42:
    movl %edi, %eax
    notl %eax
    cmpq $8, %rdx
    jb .Ltail
.Lword:
    crc32q (%rsi), %rax
    addq $8, %rsi
    subq $8, %rdx
    cmpq $8, %rdx
    jae .Lword
.Ltail:
    testq %rdx, %rdx
    jz .Ldone
.Lbyte:
    crc32b (%rsi), %eax
    incq %rsi
    decq %rdx
    jnz .Lbyte
.Ldone:
    notl %eax
    ret
.size gaudium_prompt_crc32c_sse42, .-gaudium_prompt_crc32c_sse42

.section .note.GNU-stack,"",@progbits
