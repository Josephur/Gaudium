/* Ends a native build with a message on a processor it cannot run on. The native OpenRattle executable uses x86-64-v3 instructions everywhere. This check runs before `main`, so before any
 * of that code, and ends the program with a message where SIGILL would end it without one. Only tools/rattle/native links
 * this file, compiled explicitly with -march=x86-64. Direct CPUID and XGETBV queries keep the check independent of the
 * C compiler's __builtin_cpu_supports table. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#ifndef CPUID_QUERY /* a test gives other answers */
static void cpuid_query(uint32_t leaf, uint32_t subleaf,
                        uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                         : "a"(leaf), "c"(subleaf));
}
#define CPUID_QUERY cpuid_query
#endif

#ifndef XGETBV_QUERY /* only called when OSXSAVE is set */
static uint64_t xgetbv_query(uint32_t xcr) {
    uint32_t eax, edx;
    /* Encode xgetbv directly so -march=x86-64 builds without -mxsave. */
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"
                         : "=a"(eax), "=d"(edx)
                         : "c"(xcr));
    return ((uint64_t)edx << 32) | eax;
}
#define XGETBV_QUERY xgetbv_query
#endif

#define NEED(have, feature) ((have) ? "" : " " feature)

/* TODO(rusty-bends-overhaul): no OpenRattle instruction runs on a processor below the level the build names. */
__attribute__((constructor)) static void check_processor(void) {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    uint32_t max_leaf = 0, max_ext = 0;
    uint32_t l1_ecx = 0, l7_ebx = 0, ext1_ecx = 0;

    CPUID_QUERY(0u, 0u, &max_leaf, &ebx, &ecx, &edx);
    if (max_leaf >= 1u) {
        CPUID_QUERY(1u, 0u, &eax, &ebx, &l1_ecx, &edx);
    }
    if (max_leaf >= 7u) {
        CPUID_QUERY(7u, 0u, &eax, &l7_ebx, &ecx, &edx);
    }
    CPUID_QUERY(0x80000000u, 0u, &max_ext, &ebx, &ecx, &edx);
    if (max_ext >= 0x80000001u) {
        CPUID_QUERY(0x80000001u, 0u, &eax, &ebx, &ext1_ecx, &edx);
    }

    int osxsave = (l1_ecx & ((1u << 26) | (1u << 27))) == ((1u << 26) | (1u << 27));
    int avx_state = osxsave && ((XGETBV_QUERY(0u) & 0x6u) == 0x6u);

    char lacks[256];
    /* x86-64-v3 (including x86-64-v2 SSE3), as PROCESSOR_FLAGS in tools/rattle/identity.py. */
    int length = snprintf(
        lacks, sizeof lacks, "%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s",
        NEED(l1_ecx & (1u << 13), "cmpxchg16b"),
        NEED(ext1_ecx & (1u << 0), "lahf_lm"),
        NEED(l1_ecx & (1u << 23), "popcnt"),
        NEED(l1_ecx & (1u << 0), "sse3"),
        NEED(l1_ecx & (1u << 19), "sse4.1"),
        NEED(l1_ecx & (1u << 20), "sse4.2"),
        NEED(l1_ecx & (1u << 9), "ssse3"),
        NEED(l1_ecx & (1u << 28), "avx"),
        NEED(l7_ebx & (1u << 5), "avx2"),
        NEED(l7_ebx & (1u << 3), "bmi"),
        NEED(l7_ebx & (1u << 8), "bmi2"),
        NEED(l1_ecx & (1u << 29), "f16c"),
        NEED(l1_ecx & (1u << 12), "fma"),
        NEED(ext1_ecx & (1u << 5), "lzcnt"),
        NEED(l1_ecx & (1u << 22), "movbe"),
        NEED(osxsave, "osxsave"),
        (!osxsave || avx_state) ? "" : " avx-state");
    if (length == 0) return;

    char msg[512];
    int n = snprintf(
        msg, sizeof msg,
        "gaudium: this build needs an x86-64-v3 processor, and an operating system that saves its AVX state.\n"
        "gaudium: missing here:%s. Nothing was started.\n"
        "gaudium: the Cargo build of the same version runs on any x86-64 processor (docs/releasing.md).\n",
        lacks);
    if (n > 0) {
        size_t count = (size_t)n < sizeof msg ? (size_t)n : sizeof msg - 1;
        if (write(STDERR_FILENO, msg, count) < 0) {}
    }
    _exit(2); /* as for every other refused start */
}
