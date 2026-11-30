#define _POSIX_C_SOURCE 200809L
#include <hlthunk.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include "../arc-history/index.h"
#include "wire.h"

struct lane {
    volatile uint32_t *ram;
    uint32_t seq;
    uint64_t commands, searches, examined, hits, selected;
};
struct port { struct lane lanes[LANES]; };

static void close_port(void *handle) {
    struct port *port = handle;
    for (unsigned i = 0; i < LANES; ++i) {
        struct lane *l = &port->lanes[i];
        if (!l->ram) continue;
        fprintf(stderr, "[arc24] lane=%u commands=%" PRIu64 " searches=%" PRIu64
                " examined=%" PRIu64 " hits=%" PRIu64 " selected=%" PRIu64 "\n",
                i, l->commands, l->searches, l->examined, l->hits, l->selected);
        munmap((void *)l->ram, 0x8000);
    }
    free(port);
}

static void *open_port(int fd) {
    struct port *port = calloc(1, sizeof *port);
    if (!port) return NULL;
    for (unsigned i = 0; i < LANES; ++i) {
        uint32_t size = 0;
        uint64_t handle = 0;
        uint64_t addr = UINT64_C(0x1000007FFD410000) + (i/2)*0x80000 + (i%2)*0x20000;
        if (hlthunk_get_hw_block(fd, addr, &size, &handle) || size < 0x8000) goto fail;
        void *ram = mmap(NULL, 0x8000, PROT_READ|PROT_WRITE, MAP_SHARED, fd, handle);
        if (ram == MAP_FAILED) goto fail;
        volatile uint32_t *m = port->lanes[i].ram = ram;
        if (m[0x600/4] != 0x50435241 || m[0x604/4] != ARC24_VERSION ||
            m[0x608/4] != 2 || m[0x61c/4] != ARC24_FIRST + i) goto fail;
    }
    return port;
fail:
    close_port(port);
    return NULL;
}

static double monotonic(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int exchange(void *handle, uint32_t reset, uint32_t epoch, uint32_t begin,
                    const int32_t *ids, uint32_t n, uint32_t want, struct history_reply *out) {
    struct port *port = handle;
    if (n > HISTORY_BATCH || want > HISTORY_ROWS || n > UINT32_MAX - begin) return -1;
    /* Submit to every lane before gathering the first completion. */
    for (unsigned i = 0; i < LANES; ++i) {
        struct lane *l = &port->lanes[i];
        volatile uint32_t *m = l->ram, *pb = m + 0x600/4;
        uint32_t seq = pb[0x50/4];
        if (pb[0x40/4] != seq) return -2;
        for (unsigned j = 0; j < n; ++j) m[HISTORY_INPUT/4+j] = ids[j];
        pb[0x44/4] = reset ? HISTORY_RESET : HISTORY_APPEND;
        pb[0x48/4] = n;
        pb[0x4c/4] = epoch;
        pb[0x7c/4] = begin;
        pb[0x80/4] = want;
        atomic_thread_fence(memory_order_seq_cst);
        pb[0x40/4] = l->seq = seq + 1;
    }
    atomic_thread_fence(memory_order_seq_cst);
    double deadline = monotonic() + 1;
    unsigned best = 0, winner = LANES;
    *out = (struct history_reply){.epoch=epoch, .end=begin+n};
    for (unsigned i = 0; i < LANES; ++i) {
        struct lane *l = &port->lanes[i];
        volatile uint32_t *pb = l->ram + 0x600/4;
        while (pb[0x50/4] != l->seq) if (monotonic() > deadline) return -3;
        atomic_thread_fence(memory_order_seq_cst);
        if (pb[0x54/4]) return (int)pb[0x54/4];
        const volatile struct history_reply *r = (const volatile void *)(l->ram + HISTORY_OUTPUT/4);
        if (r->epoch != epoch || r->end != out->end) return -4;
        ++l->commands;
        if (!want) continue;
        ++l->searches;
        const volatile struct shard_progress *stats = (const volatile void *)(r + 1);
        l->examined += stats->examined;
        unsigned count = r->count;
        if (count > ROWS) return -5;
        if (!count) continue;
        ++l->hits;
        unsigned length = stats->match_length, source = r->source;
        if (length < best || (length == best && source <= out->source)) continue;
        winner = i;
        best = length;
        out->source = source;
        out->count = count < want ? count : want;
        for (unsigned j = 0; j < out->count; ++j) out->ids[j] = r->ids[j];
    }
    if (winner < LANES) ++port->lanes[winner].selected;
    return 0;
}

const struct {
    void *(*open)(int);
    void (*close)(void *);
    int (*exchange)(void *, uint32_t, uint32_t, uint32_t, const int32_t *,
                    uint32_t, uint32_t, struct history_reply *);
} gaudium_history_port_24_v1 = {open_port, close_port, exchange};
