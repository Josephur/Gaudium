/* Direct Linux x86-64 clone3 / clone + vfork + pidfd spawn boundary.
 *
 * Replaces glibc pidfd_spawn (which leaks the child pidfd on exec failure in
 * glibc 2.39) while retaining atomic child identity (PID + O_CLOEXEC pidfd),
 * Linux 5.4 compatibility (fallback from clone3+CLONE_CLEAR_SIGHAND to legacy
 * SYS_clone+CLONE_PIDFD when clone3 returns ENOSYS/EINVAL/EPERM), per-thread
 * signal masking, owned stdio source CLOEXEC containment, explicit descriptor
 * grants, PATH search, and zero libc/PLT/TLS/heap activity in the CLONE_VM child.
 *
 * System V AMD64 ABI:
 *   int64_t gaudium_linux_spawn(struct SpawnPlan *plan);
 *
 * Returns:
 *   > 0 : child PID (plan->pidfd holds an O_CLOEXEC pidfd; plan->child_err is
 *         0 on successful execve or positive errno if child setup/exec failed).
 *   < 0 : -errno from rt_sigprocmask, clone3, or clone (no child or pidfd created).
 *
 * struct SpawnPlan offsets (checked in linux.rs and tools/rattle/native):
 *   0   : const char *const *candidates
 *   8   : size_t             candidate_count
 *   16  : const char *const *argv
 *   24  : const char *const *envp
 *   32  : const int32_t     *pass
 *   40  : size_t             pass_len
 *   48  : uint8_t           *stack        (lowest address, 16-byte aligned)
 *   56  : size_t             stack_size   (multiple of 16)
 *   64  : const char        *dev_null
 *   72  : int32_t            stdio[3]     (-1 inherit, -2 /dev/null, >=3 dup2 src)
 *   84  : int32_t            cloexec[3]   (>=0: mark FD_CLOEXEC in child before pass)
 *   96  : uint32_t           flags        (bit 0: PATH search, bit 1: waiter SIGTERM)
 *   100 : int32_t            pidfd        (out, initialized to -1)
 *   104 : int32_t            child_err    (out, initialized to 0)
 *   108 : int32_t            _pad
 */
.text
.p2align 4
.globl gaudium_linux_spawn
.type gaudium_linux_spawn, @function
gaudium_linux_spawn:
    endbr64
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq  $96, %rsp
    movq  %rdi, %r12

    /* Block all blockable signals on this thread while the CLONE_VM child runs. */
    movq  $-1, 64(%rsp)             /* all_signals = ~0ULL */
    movq  $0, 72(%rsp)              /* saved_mask = 0 */
    movl  $14, %eax                 /* SYS_rt_sigprocmask */
    movl  $2, %edi                  /* SIG_SETMASK */
    leaq  64(%rsp), %rsi
    leaq  72(%rsp), %rdx
    movl  $8, %r10d                 /* sigsetsize = 8 */
    syscall
    testq %rax, %rax
    js    .Lreturn

    movq  72(%rsp), %r13            /* child_mask = saved_mask */
    testl $2, 96(%r12)              /* FLAG_WAITER */
    jz    .Lmask_ready
    andq  $~(1 << 14), %r13         /* unblock SIGTERM (signal 15 -> bit 14) */
.Lmask_ready:

    /* Fast path (Linux >= 5.5): clone3 with CLONE_CLEAR_SIGHAND.
     * flags = CLONE_VM (0x100) | CLONE_PIDFD (0x1000) | CLONE_VFORK (0x4000)
     *       | CLONE_CLEAR_SIGHAND (1ULL << 32)
     */
    xorl  %r14d, %r14d              /* 0 = kernel cleared caught handlers */
    movabsq $0x0000000100005100, %rax
    movq  %rax, 0(%rsp)             /* flags */
    leaq  100(%r12), %rax           /* &plan->pidfd */
    movq  %rax, 8(%rsp)             /* pidfd */
    xorl  %eax, %eax
    movq  %rax, 16(%rsp)            /* child_tid = 0 */
    movq  %rax, 24(%rsp)            /* parent_tid = 0 */
    movq  $17, 32(%rsp)             /* exit_signal = SIGCHLD */
    movq  48(%r12), %rax            /* plan->stack */
    movq  %rax, 40(%rsp)            /* stack */
    movq  56(%r12), %rax            /* plan->stack_size */
    movq  %rax, 48(%rsp)            /* stack_size */
    movq  $0, 56(%rsp)              /* tls = 0 */

    movl  $435, %eax                /* SYS_clone3 */
    movq  %rsp, %rdi
    movl  $64, %esi                 /* CLONE_ARGS_SIZE_VER0 */
    syscall
    testq %rax, %rax
    jz    .Lchild
    jns   .Lparent_done

    /* Linux 5.4 (CLONE_CLEAR_SIGHAND -> EINVAL) or environments blocking
     * clone3 (ENOSYS / EPERM): fall back to legacy SYS_clone with CLONE_PIDFD
     * (Linux 5.2+) and clear caught handlers in the child before unmasking.
     */
    cmpq  $-38, %rax                /* -ENOSYS */
    je    .Lclone_fallback
    cmpq  $-22, %rax                /* -EINVAL */
    je    .Lclone_fallback
    cmpq  $-1, %rax                 /* -EPERM */
    jne   .Lparent_done

.Lclone_fallback:
    movl  $-1, 100(%r12)            /* keep plan->pidfd reset before retry */
    movl  $1, %r14d                 /* 1 = child resets caught handlers */
    movl  $56, %eax                 /* SYS_clone */
    /* CLONE_VM (0x100) | CLONE_PIDFD (0x1000) | CLONE_VFORK (0x4000) | SIGCHLD (17) */
    movl  $0x5111, %edi
    movq  48(%r12), %rsi            /* plan->stack */
    addq  56(%r12), %rsi            /* child stack top (x86-64 grows down) */
    leaq  100(%r12), %rdx           /* ptid = &plan->pidfd (CLONE_PIDFD) */
    xorl  %r10d, %r10d              /* ctid = 0 */
    xorl  %r8d, %r8d                /* tls = 0 */
    syscall
    testq %rax, %rax
    jz    .Lchild

.Lparent_done:
    /* Parent path: restore this thread's signal mask unconditionally. */
    movq  %rax, %rbx
    movl  $14, %eax                 /* SYS_rt_sigprocmask */
    movl  $2, %edi                  /* SIG_SETMASK */
    leaq  72(%rsp), %rsi            /* &saved_mask */
    xorl  %edx, %edx                /* oldset = NULL */
    movl  $8, %r10d                 /* sigsetsize = 8 */
    syscall
    movq  %rbx, %rax

.Lreturn:
    addq  $96, %rsp
    popq  %r15
    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

    /* Child path: runs on child_stack with all signals blocked. Only raw Linux
     * syscalls execute here: no libc, no PLT, no TLS, no allocator.
     * Stack layout (80 bytes, 16-byte aligned):
     *   0..32  : kernel_sigaction dfl_act (all zeros = SIG_DFL)
     *   32..40 : child_mask
     *   48..80 : kernel_sigaction old_act (used on SYS_clone fallback)
     */
.Lchild:
    subq  $80, %rsp
    xorl  %eax, %eax
    movq  %rax, 0(%rsp)             /* dfl_act.sa_handler = SIG_DFL */
    movq  %rax, 8(%rsp)             /* dfl_act.sa_flags = 0 */
    movq  %rax, 16(%rsp)            /* dfl_act.sa_restorer = 0 */
    movq  %rax, 24(%rsp)            /* dfl_act.sa_mask = 0 */
    movq  %r13, 32(%rsp)            /* child_mask */

    /* Without CLONE_CLEAR_SIGHAND, reset every caught handler (1..=64) to
     * SIG_DFL while signals remain blocked, preserving SIG_IGN dispositions.
     */
    testl %r14d, %r14d
    jz    .Lsig_fixed
    movl  $1, %ebx
.Lclear_sighand_loop:
    cmpl  $9, %ebx                  /* SIGKILL */
    je    .Lclear_sighand_next
    cmpl  $19, %ebx                 /* SIGSTOP */
    je    .Lclear_sighand_next
    cmpl  $13, %ebx                 /* SIGPIPE (reset unconditionally below) */
    je    .Lclear_sighand_next
    movl  $13, %eax                 /* SYS_rt_sigaction */
    movl  %ebx, %edi
    xorl  %esi, %esi                /* act = NULL (query) */
    leaq  48(%rsp), %rdx            /* oldact */
    movl  $8, %r10d                 /* sigsetsize = 8 */
    syscall
    cmpq  $-22, %rax                /* -EINVAL */
    je    .Lclear_sighand_next
    testq %rax, %rax
    js    .Lchild_err_rax
    movq  48(%rsp), %rax            /* oldact.sa_handler */
    cmpq  $1, %rax                  /* SIG_DFL (0) or SIG_IGN (1) -> keep */
    jbe   .Lclear_sighand_next
    movl  $13, %eax                 /* SYS_rt_sigaction */
    movl  %ebx, %edi
    movq  %rsp, %rsi                /* &dfl_act */
    xorl  %edx, %edx                /* oldact = NULL */
    movl  $8, %r10d                 /* sigsetsize = 8 */
    syscall
    testq %rax, %rax
    js    .Lchild_err_rax
.Lclear_sighand_next:
    incl  %ebx
    cmpl  $64, %ebx
    jbe   .Lclear_sighand_loop

.Lsig_fixed:
    /* Reset SIGPIPE (13) to SIG_DFL even when ignored by the parent. */
    movl  $13, %eax                 /* SYS_rt_sigaction */
    movl  $13, %edi                 /* SIGPIPE */
    movq  %rsp, %rsi
    xorl  %edx, %edx
    movl  $8, %r10d
    syscall
    testq %rax, %rax
    js    .Lchild_err_rax

    /* For queue waiters (FLAG_WAITER), also reset SIGTERM (15) to SIG_DFL. */
    testl $2, 96(%r12)
    jz    .Lstdio_start
    movl  $13, %eax                 /* SYS_rt_sigaction */
    movl  $15, %edi                 /* SIGTERM */
    movq  %rsp, %rsi
    xorl  %edx, %edx
    movl  $8, %r10d
    syscall
    testq %rax, %rax
    js    .Lchild_err_rax

.Lstdio_start:
    xorl  %ebx, %ebx                /* target fd: 0, 1, 2 */
.Lstdio_loop:
    movslq 72(%r12,%rbx,4), %r14
    cmpl  $-1, %r14d
    je    .Lstdio_next
    cmpl  $-2, %r14d
    je    .Lstdio_null
.Lstdio_dup:
    movl  $33, %eax                 /* SYS_dup2 */
    movl  %r14d, %edi               /* src >= 3 */
    movl  %ebx, %esi                /* target 0..2 */
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lstdio_dup
    testq %rax, %rax
    js    .Lchild_err_rax
    jmp   .Lstdio_next

.Lstdio_null:
    xorl  %r15d, %r15d              /* O_RDONLY (0) for stdin */
    testl %ebx, %ebx
    jz    .Lopen_null
    movl  $1, %r15d                 /* O_WRONLY (1) for stdout/stderr */
.Lopen_null:
    movl  $257, %eax                /* SYS_openat */
    movl  $-100, %edi               /* AT_FDCWD */
    movq  64(%r12), %rsi            /* plan->dev_null */
    movl  %r15d, %edx               /* flags (no O_CLOEXEC) */
    xorl  %r10d, %r10d              /* mode = 0 */
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lopen_null
    testq %rax, %rax
    js    .Lchild_err_rax
    cmpl  %ebx, %eax
    je    .Lstdio_next              /* landed directly on target fd */
    movl  %eax, %r14d
.Lnull_dup:
    movl  $33, %eax                 /* SYS_dup2 */
    movl  %r14d, %edi
    movl  %ebx, %esi
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lnull_dup
    testq %rax, %rax
    js    .Lchild_err_rax
    movl  $3, %eax                  /* SYS_close */
    movl  %r14d, %edi
    syscall

.Lstdio_next:
    incl  %ebx
    cmpl  $3, %ebx
    jb    .Lstdio_loop

    /* Mark original owned stdio sources FD_CLOEXEC in the child only so a
     * non-CLOEXEC OwnedFd (e.g. from dup()) cannot survive exec at its source
     * slot. Runs before pass so explicit inherit_fd() grants remain open.
     */
    xorl  %ebx, %ebx
.Lcloexec_loop:
    movl  84(%r12,%rbx,4), %r13d    /* plan->cloexec[i] */
    testl %r13d, %r13d
    js    .Lcloexec_next
.Lcloexec_getfd:
    movl  $72, %eax                 /* SYS_fcntl */
    movl  %r13d, %edi
    movl  $1, %esi                  /* F_GETFD */
    xorl  %edx, %edx
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lcloexec_getfd
    testq %rax, %rax
    js    .Lchild_err_rax
    testq $1, %rax                  /* already FD_CLOEXEC? */
    jnz   .Lcloexec_next
    orq   $1, %rax                  /* set FD_CLOEXEC */
    movq  %rax, %r8
.Lcloexec_setfd:
    movl  $72, %eax                 /* SYS_fcntl */
    movl  %r13d, %edi
    movl  $2, %esi                  /* F_SETFD */
    movq  %r8, %rdx
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lcloexec_setfd
    testq %rax, %rax
    js    .Lchild_err_rax
.Lcloexec_next:
    incl  %ebx
    cmpl  $3, %ebx
    jb    .Lcloexec_loop

    /* Clear FD_CLOEXEC on explicitly granted descriptors in the child only. */
    movq  32(%r12), %r14            /* plan->pass */
    movq  40(%r12), %r15            /* plan->pass_len */
    xorl  %ebx, %ebx
.Lpass_loop:
    cmpq  %r15, %rbx
    jae   .Lpass_done
    movl  (%r14,%rbx,4), %r13d
.Lpass_getfd:
    movl  $72, %eax                 /* SYS_fcntl */
    movl  %r13d, %edi
    movl  $1, %esi                  /* F_GETFD */
    xorl  %edx, %edx
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lpass_getfd
    testq %rax, %rax
    js    .Lchild_err_rax
    testq $1, %rax                  /* FD_CLOEXEC */
    jz    .Lpass_next
    andq  $-2, %rax                 /* clear FD_CLOEXEC */
    movq  %rax, %r8
.Lpass_setfd:
    movl  $72, %eax                 /* SYS_fcntl */
    movl  %r13d, %edi
    movl  $2, %esi                  /* F_SETFD */
    movq  %r8, %rdx
    syscall
    cmpq  $-4, %rax                 /* -EINTR */
    je    .Lpass_setfd
    testq %rax, %rax
    js    .Lchild_err_rax
.Lpass_next:
    incq  %rbx
    jmp   .Lpass_loop
.Lpass_done:

    /* Restore the child's signal mask right before execve. */
    movl  $14, %eax                 /* SYS_rt_sigprocmask */
    movl  $2, %edi                  /* SIG_SETMASK */
    leaq  32(%rsp), %rsi            /* &child_mask */
    xorl  %edx, %edx
    movl  $8, %r10d
    syscall
    testq %rax, %rax
    js    .Lchild_err_rax

    /* Execute the pre-built candidate path list. */
    movq  0(%r12), %r14             /* plan->candidates */
    movq  8(%r12), %r15             /* plan->candidate_count */
    xorl  %ebx, %ebx
    movl  $2, %r13d                 /* default ENOENT */
    movl  96(%r12), %r8d            /* plan->flags */
.Lexec_loop:
    cmpq  %r15, %rbx
    jae   .Lchild_err_r13
    movl  $59, %eax                 /* SYS_execve */
    movq  (%r14,%rbx,8), %rdi
    movq  16(%r12), %rsi            /* plan->argv */
    movq  24(%r12), %rdx            /* plan->envp */
    syscall
    negq  %rax
    testl $1, %r8d                  /* FLAG_SEARCH */
    jz    .Lchild_err_eax
    cmpl  $13, %eax                 /* EACCES */
    je    .Lexec_eacces
    cmpl  $2, %eax                  /* ENOENT */
    je    .Lexec_miss
    cmpl  $20, %eax                 /* ENOTDIR */
    je    .Lexec_miss
    jmp   .Lchild_err_eax

.Lexec_eacces:
    movl  $13, %r13d
    incq  %rbx
    jmp   .Lexec_loop

.Lexec_miss:
    cmpl  $13, %r13d
    je    .Lexec_next
    movl  %eax, %r13d
.Lexec_next:
    incq  %rbx
    jmp   .Lexec_loop

.Lchild_err_rax:
    negq  %rax
.Lchild_err_eax:
    movl  %eax, %r13d
.Lchild_err_r13:
    testl %r13d, %r13d
    jnz   .Lchild_store_err
    movl  $5, %r13d                 /* EIO fallback */
.Lchild_store_err:
    movl  %r13d, 104(%r12)          /* plan->child_err */
    movl  $60, %eax                 /* SYS_exit */
    movl  $127, %edi
    syscall
    ud2
.size gaudium_linux_spawn, .-gaudium_linux_spawn
.section .note.GNU-stack,"",@progbits
