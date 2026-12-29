/* Async-signal-safe panic park and stop-signal handlers for native OpenRattle.
 *
 * OpenRattle wraps Rust `extern "C" fn` callbacks in an entry trampoline that
 * checks the stack limit (`r15`), reads TLS via `pthread_getspecific`, and
 * maps thread-local storage on foreign threads (`adopt_thread` -> `mmap`).
 * Inside a signal handler--especially on stack overflow (`SIGTRAP`) or on a
 * foreign runtime/driver thread--that trampoline can re-trap or call `mmap`.
 * These leaf handlers execute directly on the signal frame using only raw
 * Linux x86-64 syscalls and atomic memory operations: no libc, no PLT, no
 * TLS, no heap, no locks, and no stack-limit check.
 *
 * struct ParkState offsets (verified at compile time in panic_guard.rs):
 *   0  : int32_t taken        (0 -> 1 on first panic via xchg)
 *   4  : int32_t thread       (tid of first panicking thread)
 *   8  : int32_t own          (1 if si_code > 0 or same-PID sender, else 0)
 *   12 : int32_t hit          (first signal number; written last via xchg)
 *   16 : int32_t bell         (pipe write fd, or -1 before install)
 *   20 : int32_t watcher_tid  (tid of panic-guard watcher thread, or 0)
 *   24 : int32_t leaving_tid  (tid in leave/before_the_end behind a panic, or 0)
 *   28 : int32_t parked_len   (count of parked threads recorded, <= 64)
 *   32 : int32_t parked_tids[64] (tids permanently parked in .Lpark_forever)
 *
 * struct SignalState offsets (verified at compile time in signals.rs):
 *   0  : uint8_t  term_flag    (0 or 1; AtomicBool)
 *   8  : uint64_t stops        (total SIGINT/SIGTERM count; AtomicUsize)
 *   16 : uint64_t from_outside (external SIGINT/SIGTERM count; AtomicUsize)
 *
 * Linux x86-64 syscall numbers and ABI offsets verified by check_process_abi()
 * in tools/rattle/native.
 */
.section .rodata
.Lsecond_panic_msg:
    .ascii "\ngaudium: NOT IN ORDER: a second panic inside the panic guard ends this process\n"
.Lsecond_panic_len = . - .Lsecond_panic_msg

.Lbell_byte:
    .byte 1

.bss
.p2align 3
gaudium_panic_state_ptr:
    .quad 0
gaudium_signal_state_ptr:
    .quad 0

.text
.p2align 4
.globl gaudium_panic_arm
.type gaudium_panic_arm, @function
gaudium_panic_arm:
    endbr64
    xchgq %rdi, gaudium_panic_state_ptr(%rip)
    leaq  gaudium_panic_park(%rip), %rax
    ret
.size gaudium_panic_arm, .-gaudium_panic_arm

.p2align 4
.globl gaudium_signal_arm
.type gaudium_signal_arm, @function
gaudium_signal_arm:
    endbr64
    xchgq %rdi, gaudium_signal_state_ptr(%rip)
    leaq  gaudium_signal_term(%rip), %rax
    ret
.size gaudium_signal_arm, .-gaudium_signal_arm

/* void gaudium_panic_park(int sig, const siginfo_t *info, void *ucontext) */
.p2align 4
.type gaudium_panic_park, @function
gaudium_panic_park:
    endbr64
    /* Never returns; keep incoming args in callee-saved registers. */
    movl  %edi, %r12d               /* signal */
    movq  %rsi, %r13                /* info */

    movl  $186, %eax                /* SYS_gettid */
    syscall
    movl  %eax, %r14d               /* tid */

    movq  gaudium_panic_state_ptr(%rip), %rbx
    testq %rbx, %rbx
    jz    .Lsecond_panic_exit

    /* Second panic inside the guard watcher or exit handler: terminate
     * immediately without looping, locking or allocating.
     */
    movl  20(%rbx), %eax            /* watcher_tid */
    testl %eax, %eax
    jle   .Lcheck_leaving
    cmpl  %eax, %r14d
    je    .Lsecond_panic_exit
.Lcheck_leaving:
    movl  24(%rbx), %eax            /* leaving_tid */
    testl %eax, %eax
    jle   .Lfirst_claim
    cmpl  %eax, %r14d
    je    .Lsecond_panic_exit

.Lfirst_claim:
    movl  $1, %eax
    xchgl %eax, 0(%rbx)             /* taken.swap(1, SeqCst) */
    testl %eax, %eax
    jnz   .Lrecord_parked

    movl  %r14d, 4(%rbx)            /* thread = tid */
    xorl  %r15d, %r15d              /* own = 0 */
    testq %r13, %r13
    jz    .Lstore_own
    movl  8(%r13), %eax             /* info->si_code */
    testl %eax, %eax
    jg    .Lset_own                 /* si_code > 0: kernel fault in this thread */
    movl  $39, %eax                 /* SYS_getpid */
    syscall
    cmpl  16(%r13), %eax            /* info->si_pid == pid? */
    jne   .Lstore_own
.Lset_own:
    movl  $1, %r15d
.Lstore_own:
    movl  %r15d, 8(%rbx)            /* own */
    movl  %r12d, %eax
    xchgl %eax, 12(%rbx)            /* hit.store(signal, SeqCst) */

    movl  16(%rbx), %edi            /* bell fd */
    testl %edi, %edi
    js    .Lrecord_parked
.Lring_bell:
    movl  $1, %eax                  /* SYS_write */
    leaq  .Lbell_byte(%rip), %rsi
    movl  $1, %edx
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lring_bell

.Lrecord_parked:
    movl  $1, %eax
    lock xaddl %eax, 28(%rbx)       /* idx = parked_len.fetch_add(1) */
    cmpl  $64, %eax
    jae   .Lpark_forever
    movl  %r14d, %ecx
    xchgl %ecx, 32(%rbx,%rax,4)     /* parked_tids[idx] = tid (SeqCst) */

.Lpark_forever:
    movl  $34, %eax                 /* SYS_pause */
    syscall
    jmp   .Lpark_forever

.Lsecond_panic_exit:
    subq  $16, %rsp
    movl  $2, 0(%rsp)               /* pollfd.fd = 2 (stderr) */
    movw  $4, 4(%rsp)               /* pollfd.events = POLLOUT */
    movw  $0, 6(%rsp)               /* pollfd.revents = 0 */
    movl  $7, %eax                  /* SYS_poll */
    movq  %rsp, %rdi
    movl  $1, %esi                  /* nfds = 1 */
    movl  $200, %edx                /* timeout_ms = 200 */
    syscall
    cmpq  $1, %rax
    jne   .Lsecond_panic_die
    testw $4, 6(%rsp)               /* revents & POLLOUT */
    jz    .Lsecond_panic_die
    movl  $1, %eax                  /* SYS_write */
    movl  $2, %edi                  /* stderr */
    leaq  .Lsecond_panic_msg(%rip), %rsi
    movl  $.Lsecond_panic_len, %edx
    syscall
.Lsecond_panic_die:
    movl  $231, %eax                /* SYS_exit_group */
    movl  $71, %edi                 /* EXIT_NOT_IN_ORDER */
    syscall
    ud2
.size gaudium_panic_park, .-gaudium_panic_park

/* void gaudium_signal_term(int sig, const siginfo_t *info, void *ucontext) */
.p2align 4
.type gaudium_signal_term, @function
gaudium_signal_term:
    endbr64
    movq  gaudium_signal_state_ptr(%rip), %rcx
    testq %rcx, %rcx
    jz    .Lterm_ret
    testq %rsi, %rsi
    jz    .Lterm_outside
    cmpl  $0, 8(%rsi)               /* si_code */
    jg    .Lterm_outside
    pushq %rcx
    pushq %rsi
    movl  $39, %eax                 /* SYS_getpid */
    syscall
    popq  %rsi
    popq  %rcx
    cmpl  16(%rsi), %eax            /* si_pid == pid? */
    je    .Lterm_mark
.Lterm_outside:
    lock addq $1, 16(%rcx)          /* from_outside += 1 before term_flag */
.Lterm_mark:
    movb  $1, 0(%rcx)               /* term_flag = true */
    lock addq $1, 8(%rcx)           /* stops += 1 */
.Lterm_ret:
    ret
.size gaudium_signal_term, .-gaudium_signal_term
.section .note.GNU-stack,"",@progbits
