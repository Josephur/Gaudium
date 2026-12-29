/* The native OpenRattle executable uses x86-64-v3 instructions everywhere. This check runs before `main`, so before any
 * of that code, and ends the program with a message where SIGILL would end it without one. Only tools/rattle/native links
 * this file, with a C compiler that keeps to baseline x86-64. The compiler's query answers "no" for an AVX feature whose
 * state the operating system does not save. */
#include <stdio.h>
#include <unistd.h>

#ifndef SUPPORTS /* a test gives other answers */
#define SUPPORTS(feature) __builtin_cpu_supports(feature)
#endif
#define NEED(feature) (SUPPORTS(feature) ? "" : " " feature)

/* TODO(rusty-bends-overhaul): no OpenRattle instruction runs on a processor below the level the build names. */
__attribute__((constructor)) static void check_processor(void) {
    char lacks[256];
    __builtin_cpu_init();
    /* x86-64-v3, as PROCESSOR_FLAGS in tools/rattle/identity.py. */
    int length = snprintf(lacks, sizeof lacks, "%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s", NEED("cmpxchg16b"), NEED("lahf_lm"),
                          NEED("popcnt"), NEED("sse4.1"), NEED("sse4.2"), NEED("ssse3"), NEED("avx"), NEED("avx2"),
                          NEED("bmi"), NEED("bmi2"), NEED("f16c"), NEED("fma"), NEED("lzcnt"), NEED("movbe"),
                          NEED("osxsave"));
    if (length == 0) return;
    dprintf(STDERR_FILENO,
            "gaudium: this build needs an x86-64-v3 processor, and an operating system that saves its AVX state.\n"
            "gaudium: missing here:%s. Nothing was started.\n"
            "gaudium: the Cargo build of the same version runs on any x86-64 processor (docs/releasing.md).\n", lacks);
    _exit(2); /* as for every other refused start */
}
