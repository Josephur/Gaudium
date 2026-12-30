// Asks the processor which wide instructions it has.
// Linux x86-64 System V ABI. Raw processor registers for `vision::cpu`, which judges them.
.text

// (leaf, part, four words out): EAX, EBX, ECX and EDX of CPUID. RBX is the caller's.
.globl gaudium_vision_cpuid
.type gaudium_vision_cpuid, @function
gaudium_vision_cpuid:
    movq %rbx, %r8
    movq %rdx, %r9
    movl %edi, %eax
    movl %esi, %ecx
    cpuid
    movl %eax, (%r9)
    movl %ebx, 4(%r9)
    movl %ecx, 8(%r9)
    movl %edx, 12(%r9)
    movq %r8, %rbx
    ret
.size gaudium_vision_cpuid, .-gaudium_vision_cpuid

// XCR0. The caller has seen OSXSAVE in CPUID leaf 1: without it XGETBV faults.
.globl gaudium_vision_xgetbv0
.type gaudium_vision_xgetbv0, @function
gaudium_vision_xgetbv0:
    xorl %ecx, %ecx
    xgetbv
    shlq $32, %rdx
    orq %rdx, %rax
    ret
.size gaudium_vision_xgetbv0, .-gaudium_vision_xgetbv0

.section .note.GNU-stack,"",@progbits
