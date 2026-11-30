/* The benchmark process passes its already-open accelerator descriptor. The
 * port maps only NIC0's user-mappable DCCM through the driver. All wire offsets
 * are constants in the private mailbox. No engine allocation is shared. */
#include <hlthunk.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/mman.h>
#include <time.h>
#include "index.h"

static volatile uint32_t *open_port(int fd) {
    uint32_t size = 0;
    uint64_t handle = 0;
    if (hlthunk_get_hw_block(fd, UINT64_C(0x1000007FFD410000), &size, &handle) || size < 0x8000)
        return NULL;
    volatile uint32_t *m = mmap(NULL, 0x8000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, handle);
    if (m == MAP_FAILED) return NULL;
    if (m[0x600/4] != 0x50435241 || m[0x604/4] != HISTORY_VERSION ||
        m[0x608/4] != 2 || m[0x61c/4] != 45) {
        munmap((void *)m, 0x8000);
        return NULL;
    }
    return m;
}

static void close_port(volatile uint32_t *m) { munmap((void *)m, 0x8000); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int exchange(volatile uint32_t *m, uint32_t reset, uint32_t epoch,
                    uint32_t begin, const int32_t *ids, uint32_t n,
                    uint32_t want, struct history_reply *out) {
    if (n > HISTORY_BATCH || want > HISTORY_ROWS) return -1;
    volatile uint32_t *pb = m + 0x600/4;
    uint32_t seq = pb[0x50/4] + 1;
    if (pb[0x40/4] != pb[0x50/4]) return -2;
    for (uint32_t i = 0; i < n; ++i) m[HISTORY_INPUT/4 + i] = (uint32_t)ids[i];
    pb[0x44/4] = reset ? HISTORY_RESET : HISTORY_APPEND;
    pb[0x48/4] = n;
    pb[0x4c/4] = epoch;
    pb[0x7c/4] = begin;
    pb[0x80/4] = want;
    atomic_thread_fence(memory_order_seq_cst);
    pb[0x40/4] = seq;
    atomic_thread_fence(memory_order_seq_cst);
    double until = now() + 1.0;
    while (pb[0x50/4] != seq) if (now() >= until) return -3;
    atomic_thread_fence(memory_order_seq_cst);
    if (pb[0x54/4]) return (int)pb[0x54/4];
    const volatile struct history_reply *r = (const volatile void *)(m + HISTORY_OUTPUT/4);
    out->epoch = r->epoch;
    out->end = r->end;
    out->source = r->source;
    out->count = r->count;
    if (out->count > want) return -4;
    for (uint32_t i = 0; i < out->count; ++i) out->ids[i] = r->ids[i];
    return 0;
}

const struct {
    volatile uint32_t *(*open)(int);
    void (*close)(volatile uint32_t *);
    int (*exchange)(volatile uint32_t *, uint32_t, uint32_t, uint32_t,
                    const int32_t *, uint32_t, uint32_t, struct history_reply *);
} gaudium_history_port_v1 = {open_port, close_port, exchange};
