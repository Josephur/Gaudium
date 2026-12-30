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
 * Single source of truth for struct layouts and limits:
 * Every struct offset, size, capacity, state code and exit code below is
 * defined once via `.equ`, used by all instructions in this file, and
 * exported via `gaudium_panic_abi()` so `panic_guard::verify_asm_abi()`
 * checks every field against Rust's `offset_of!`/`size_of`/constants before
 * arming any handler. Linux x86-64 syscall numbers and kernel ABI constants
 * are verified by `_Static_assert` in `tools/rattle/native::check_process_abi`.
 */
.file "panic_park_x86_64.S"

/* Linux x86-64 syscall numbers */
.equ .LSYS_write,             1
.equ .LSYS_poll,              7
.equ .LSYS_pause,             34
.equ .LSYS_getpid,            39
.equ .LSYS_gettid,            186
.equ .LSYS_futex,             202
.equ .LSYS_exit_group,        231
.equ .LSYS_waitid,            247

/* Linux x86-64 signal / poll / wait / futex ABI constants */
.equ .LPOLLOUT,               4
.equ .LFUTEX_WAKE_PRIVATE,    129
.equ .LP_ALL,                 0
.equ .LWAITID_LOOK,           0x41000005  /* WNOHANG | WEXITED | WNOWAIT | __WALL */
.equ .LNEG_EINTR,             -4
.equ .LNEG_ECHILD,            -10
.equ .LOFF_SI_CODE,           8
.equ .LOFF_SI_PID,            16
.equ .LOFF_SI_ADDR,           16  /* the same bytes, when the kernel found a fault */

/* struct ParkState layout (align 8) */
.equ .LOFF_TAKEN,             0
.equ .LOFF_THREAD,            4
.equ .LOFF_OWN,               8
.equ .LOFF_HIT,               12
.equ .LOFF_BELL,              16
.equ .LOFF_WATCHER_TID,       20
.equ .LOFF_LEAVING_TID,       24
.equ .LOFF_OPEN_CARDS,        28
.equ .LOFF_SAFE_TO_EXIT,      32
.equ .LOFF_GUARD_FAILED,      36
.equ .LOFF_PARK_SEQ,          40
.equ .LOFF_PARKED_LEN,        44
.equ .LOFF_ACTIVE_PAGES,      48
.equ .LOFF_PARKED_TIDS,       56
.equ .LPARKED_TIDS_CAP,       64
.equ .LOFF_ADDRESS,           (.LOFF_PARKED_TIDS + .LPARKED_TIDS_CAP * 4)
.equ .LOFF_CODE,              (.LOFF_ADDRESS + 8)
.equ .LOFF_LATER,             (.LOFF_ADDRESS + 12)
.equ .LSIZE_PARK_STATE,       (.LOFF_ADDRESS + 16)

/* struct ActiveEntry / ActivePage layout (align 8) */
.equ .LENTRY_TID,             0
.equ .LENTRY_STATE,           4
.equ .LENTRY_WAKE,            8
.equ .LENTRY_REFS,            16
.equ .LSIZE_ACTIVE_ENTRY,     24
.equ .LACTIVE_PAGE_CAP,       64
.equ .LPAGE_NEXT,             0
.equ .LPAGE_ENTRIES,          8
.equ .LSIZE_ACTIVE_PAGE,      (.LPAGE_ENTRIES + .LACTIVE_PAGE_CAP * .LSIZE_ACTIVE_ENTRY)

/* ActiveEntry.state values */
.equ .LSTATE_RUNNING,         0
.equ .LSTATE_DONE,            1
.equ .LSTATE_PARKED,          2

/* struct SignalState layout (align 8) */
.equ .LOFF_SIG_TERM,          0
.equ .LOFF_SIG_STOPS,         8
.equ .LOFF_SIG_OUTSIDE,       16
.equ .LSIZE_SIGNAL_STATE,     24

/* Exit code on disorderly panic / second panic with no card open */
.equ .LEXIT_NOT_IN_ORDER,     71

.section .rodata
.Lsecond_panic_msg:
    .ascii "\ngaudium: NOT IN ORDER: a second panic inside the panic guard ends this process\n"
.Lsecond_panic_len = . - .Lsecond_panic_msg

.Lsecond_panic_hold_msg:
    .ascii "\ngaudium: NOT IN ORDER: a second panic inside the panic guard while a card may be open; holding this process\n"
.Lsecond_panic_hold_len = . - .Lsecond_panic_hold_msg

.Lbell_byte:
    .byte 1

.p2align 3
.Labi_layout:
    .long 36                    /* field_count */
    .long .LOFF_TAKEN
    .long .LOFF_THREAD
    .long .LOFF_OWN
    .long .LOFF_HIT
    .long .LOFF_BELL
    .long .LOFF_WATCHER_TID
    .long .LOFF_LEAVING_TID
    .long .LOFF_OPEN_CARDS
    .long .LOFF_SAFE_TO_EXIT
    .long .LOFF_GUARD_FAILED
    .long .LOFF_PARK_SEQ
    .long .LOFF_PARKED_LEN
    .long .LOFF_ACTIVE_PAGES
    .long .LOFF_PARKED_TIDS
    .long .LPARKED_TIDS_CAP
    .long .LSIZE_PARK_STATE
    .long .LENTRY_TID
    .long .LENTRY_STATE
    .long .LENTRY_WAKE
    .long .LENTRY_REFS
    .long .LSIZE_ACTIVE_ENTRY
    .long .LACTIVE_PAGE_CAP
    .long .LPAGE_NEXT
    .long .LPAGE_ENTRIES
    .long .LSIZE_ACTIVE_PAGE
    .long .LSTATE_RUNNING
    .long .LSTATE_DONE
    .long .LSTATE_PARKED
    .long .LOFF_SIG_TERM
    .long .LOFF_SIG_STOPS
    .long .LOFF_SIG_OUTSIDE
    .long .LSIZE_SIGNAL_STATE
    .long .LEXIT_NOT_IN_ORDER
    .long .LOFF_ADDRESS
    .long .LOFF_CODE
    .long .LOFF_LATER

.bss
.p2align 3
gaudium_panic_state_ptr:
    .quad 0
gaudium_signal_state_ptr:
    .quad 0

.text
.p2align 4
.globl gaudium_panic_abi
.type gaudium_panic_abi, @function
gaudium_panic_abi:
    endbr64
    leaq  .Labi_layout(%rip), %rax
    ret
.size gaudium_panic_abi, .-gaudium_panic_abi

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
    /* Preserve System V callee-saved registers so asynchronous signals delivered
     * to watcher/leaving can return cleanly. 5 pushes + return addr = 48 bytes
     * (16-byte stack aligned). */
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movl  %edi, %r12d               /* signal */
    movq  %rsi, %r13                /* info */

    movl  $.LSYS_gettid, %eax
    syscall
    movl  %eax, %r14d               /* tid */

    movq  gaudium_panic_state_ptr(%rip), %rbx
    testq %rbx, %rbx
    jz    .Lpark_forever            /* unarmed: never terminate while a card may be open */

    /* Only an asynchronous signal sent from OUTSIDE this process (`si_code <= 0`
     * AND `si_pid != getpid()`) returns cleanly instead of parking. Whether first
     * or repeated, and whether delivered to a guard thread, card owner, or newly
     * spawned worker, record the first hit, ring the bell, and return cleanly
     * (with SA_RESTART so blocked reads/ioctls continue). Any signal with
     * `si_code > 0`, NULL info, or sent by our own PID (`raise(SIGILL)`,
     * `raise(SIGTRAP)`, `abort()` / `raise(SIGABRT)`, ...) is treated as a fault and
     * parks the faulting thread forever. */
    testq %r13, %r13
    jz    .Lsync_fault
    movl  .LOFF_SI_CODE(%r13), %eax
    testl %eax, %eax
    jg    .Lsync_fault              /* si_code > 0: genuine fault in this thread */
    movl  $.LSYS_getpid, %eax
    syscall
    cmpl  .LOFF_SI_PID(%r13), %eax
    je    .Lsync_fault              /* in-process raise/abort from our own PID */

.Lasync_signal:
    movl  $1, %eax
    xchgl %eax, .LOFF_TAKEN(%rbx)
    testl %eax, %eax
    jnz   .Lreturn_clean
    movl  %r14d, .LOFF_THREAD(%rbx)
    movl  $0, .LOFF_OWN(%rbx)       /* strictly from outside this process */
    movl  %r12d, %eax
    xchgl %eax, .LOFF_HIT(%rbx)
    movl  .LOFF_BELL(%rbx), %edi
    testl %edi, %edi
    js    .Lreturn_clean
.Lasync_bell:
    movl  $.LSYS_write, %eax
    leaq  .Lbell_byte(%rip), %rsi
    movl  $1, %edx
    syscall
    cmpq  $.LNEG_EINTR, %rax
    je    .Lasync_bell
.Lreturn_clean:
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

.Lsync_fault:
    /* Genuine synchronous fault (si_code > 0, info == NULL, or any of the
     * signals raised by our own PID). Check whether this thread is the guard's
     * watcher or exit thread first. */
    movl  .LOFF_WATCHER_TID(%rbx), %eax
    testl %eax, %eax
    jle   .Lcheck_leaving
    cmpl  %eax, %r14d
    je    .Lguard_fault
.Lcheck_leaving:
    movl  .LOFF_LEAVING_TID(%rbx), %eax
    testl %eax, %eax
    jle   .Lfirst_claim
    cmpl  %eax, %r14d
    jne   .Lfirst_claim

.Lguard_fault:
    /* Genuine second panic inside watch/leave: record failure so leave() never
     * reports EXIT_CODE (70). Exit immediately ONLY when hold_the_process() has
     * already proven no card or child is open (`safe_to_exit == 1`), no card is
     * open now (`open_cards == 0`), AND waitid confirms no child exists. */
    movl  $1, %eax
    xchgl %eax, .LOFF_GUARD_FAILED(%rbx)

    cmpl  $1, .LOFF_SAFE_TO_EXIT(%rbx)
    jne   .Lguard_hold
    cmpl  $0, .LOFF_OPEN_CARDS(%rbx)
    jne   .Lguard_hold

    subq  $144, %rsp                /* 128-byte siginfo_t + 16-byte alignment */
    movl  $.LSYS_waitid, %eax
    xorl  %edi, %edi                /* P_ALL = 0 */
    xorl  %esi, %esi                /* id = 0 */
    movq  %rsp, %rdx                /* &siginfo_t */
    movl  $.LWAITID_LOOK, %r10d     /* WNOHANG | WEXITED | WNOWAIT | __WALL */
    xorl  %r8d, %r8d                /* rusage = NULL */
    syscall
    addq  $144, %rsp
    cmpq  $.LNEG_ECHILD, %rax
    je    .Lsecond_panic_exit

.Lguard_hold:
    /* A card or child may still be open: never terminate the process. Mark
     * term_flag so any still-live card owner can drain and close cleanly,
     * report the hold on stderr (bounded), and park forever. */
    movq  gaudium_signal_state_ptr(%rip), %rcx
    testq %rcx, %rcx
    jz    .Lguard_hold_msg
    movb  $1, .LOFF_SIG_TERM(%rcx)
.Lguard_hold_msg:
    subq  $16, %rsp
    movl  $2, 0(%rsp)
    movw  $.LPOLLOUT, 4(%rsp)
    movw  $0, 6(%rsp)
    movl  $.LSYS_poll, %eax
    movq  %rsp, %rdi
    movl  $1, %esi
    movl  $200, %edx
    syscall
    cmpq  $1, %rax
    jne   .Lguard_hold_park
    testw $.LPOLLOUT, 6(%rsp)
    jz    .Lguard_hold_park
    movl  $.LSYS_write, %eax
    movl  $2, %edi
    leaq  .Lsecond_panic_hold_msg(%rip), %rsi
    movl  $.Lsecond_panic_hold_len, %edx
    syscall
.Lguard_hold_park:
    addq  $16, %rsp
    jmp   .Lpark_forever

.Lfirst_claim:
    movl  $1, %eax
    xchgl %eax, .LOFF_TAKEN(%rbx)   /* taken.swap(1, SeqCst) */
    testl %eax, %eax
    jz    .Lclaim_first
    movl  %r12d, %ecx
    movl  $1, %eax
    shll  %cl, %eax
    lock orl %eax, .LOFF_LATER(%rbx) /* later |= 1 << signal */
    jmp   .Lrecord_parked

.Lclaim_first:
    movl  %r14d, .LOFF_THREAD(%rbx) /* thread = tid */
    xorl  %r15d, %r15d              /* own = 0 */
    testq %r13, %r13
    jz    .Lstore_own
    movq  .LOFF_SI_ADDR(%r13), %rax
    movq  %rax, .LOFF_ADDRESS(%rbx)
    movl  .LOFF_SI_CODE(%r13), %eax /* info->si_code */
    movl  %eax, .LOFF_CODE(%rbx)
    testl %eax, %eax
    jg    .Lset_own                 /* si_code > 0: kernel fault in this thread */
    movl  $.LSYS_getpid, %eax
    syscall
    cmpl  .LOFF_SI_PID(%r13), %eax  /* info->si_pid == pid? */
    jne   .Lstore_own
.Lset_own:
    movl  $1, %r15d
.Lstore_own:
    movl  %r15d, .LOFF_OWN(%rbx)    /* own */
    movl  %r12d, %eax
    xchgl %eax, .LOFF_HIT(%rbx)     /* hit.store(signal, SeqCst) */

    movl  .LOFF_BELL(%rbx), %edi    /* bell fd */
    testl %edi, %edi
    js    .Lrecord_parked
.Lring_bell:
    movl  $.LSYS_write, %eax
    leaq  .Lbell_byte(%rip), %rsi
    movl  $1, %edx
    syscall
    cmpq  $.LNEG_EINTR, %rax
    je    .Lring_bell

.Lrecord_parked:
    /* Record tid in fixed fast array when room remains (for untracked threads). */
    movl  $1, %eax
    lock xaddl %eax, .LOFF_PARKED_LEN(%rbx)
    cmpl  $.LPARKED_TIDS_CAP, %eax
    jae   .Lmark_active_pages
    movl  %r14d, %ecx
    xchgl %ecx, .LOFF_PARKED_TIDS(%rbx,%rax,4)

.Lmark_active_pages:
    /* Walk the unbounded lock-free active_pages slab and mark any tracked
     * ActiveEntry for this tid as STATE_PARKED, waking its ParkTracker futex. */
    movq  .LOFF_ACTIVE_PAGES(%rbx), %r15
.Lpage_loop:
    testq %r15, %r15
    jz    .Lwake_global_park_seq
    leaq  .LPAGE_ENTRIES(%r15), %r12
    movl  $.LACTIVE_PAGE_CAP, %r13d
.Lentry_loop:
    cmpl  %r14d, .LENTRY_TID(%r12)
    jne   .Lnext_entry
    movl  $.LSTATE_RUNNING, %eax
    movl  $.LSTATE_PARKED, %ecx
    lock cmpxchgl %ecx, .LENTRY_STATE(%r12)
    movq  .LENTRY_WAKE(%r12), %rdi
    testq %rdi, %rdi
    jz    .Lnext_entry
    lock addl $1, (%rdi)
    movl  $.LSYS_futex, %eax
    movl  $.LFUTEX_WAKE_PRIVATE, %esi
    movl  $0x7fffffff, %edx
    xorl  %r10d, %r10d
    xorl  %r8d, %r8d
    xorl  %r9d, %r9d
    syscall
.Lnext_entry:
    addq  $.LSIZE_ACTIVE_ENTRY, %r12
    decl  %r13d
    jnz   .Lentry_loop
    movq  .LPAGE_NEXT(%r15), %r15
    jmp   .Lpage_loop

.Lwake_global_park_seq:
    lock addl $1, .LOFF_PARK_SEQ(%rbx)
    leaq  .LOFF_PARK_SEQ(%rbx), %rdi
    movl  $.LSYS_futex, %eax
    movl  $.LFUTEX_WAKE_PRIVATE, %esi
    movl  $0x7fffffff, %edx
    xorl  %r10d, %r10d
    xorl  %r8d, %r8d
    xorl  %r9d, %r9d
    syscall

.Lpark_forever:
    movl  $.LSYS_pause, %eax
    syscall
    jmp   .Lpark_forever

.Lsecond_panic_exit:
    subq  $16, %rsp
    movl  $2, 0(%rsp)               /* pollfd.fd = 2 (stderr) */
    movw  $.LPOLLOUT, 4(%rsp)
    movw  $0, 6(%rsp)
    movl  $.LSYS_poll, %eax
    movq  %rsp, %rdi
    movl  $1, %esi                  /* nfds = 1 */
    movl  $200, %edx                /* timeout_ms = 200 */
    syscall
    cmpq  $1, %rax
    jne   .Lsecond_panic_die
    testw $.LPOLLOUT, 6(%rsp)
    jz    .Lsecond_panic_die
    movl  $.LSYS_write, %eax
    movl  $2, %edi                  /* stderr */
    leaq  .Lsecond_panic_msg(%rip), %rsi
    movl  $.Lsecond_panic_len, %edx
    syscall
.Lsecond_panic_die:
    movl  $.LSYS_exit_group, %eax
    movl  $.LEXIT_NOT_IN_ORDER, %edi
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
    cmpl  $0, .LOFF_SI_CODE(%rsi)
    jg    .Lterm_outside
    pushq %rcx
    pushq %rsi
    movl  $.LSYS_getpid, %eax
    syscall
    popq  %rsi
    popq  %rcx
    cmpl  .LOFF_SI_PID(%rsi), %eax
    je    .Lterm_mark
.Lterm_outside:
    lock addq $1, .LOFF_SIG_OUTSIDE(%rcx) /* from_outside += 1 before term_flag */
.Lterm_mark:
    movb  $1, .LOFF_SIG_TERM(%rcx)        /* term_flag = true */
    lock addq $1, .LOFF_SIG_STOPS(%rcx)   /* stops += 1 */
.Lterm_ret:
    ret
.size gaudium_signal_term, .-gaudium_signal_term
.section .note.GNU-stack,"",@progbits
