/* Time the native reference across all shards on one host thread. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "shard.c"

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

/* Items 0..roots-1 receive the incremental append, query and reduction time.
 * Seed time is separate. The caller allocates states and supplies output IDs. */
uint64_t time_host(struct shard *states, const int32_t *history, uint32_t prompt,
                   uint32_t roots, uint64_t *elapsed, struct candidate *alternates) {
    if (prompt > INT32_MAX || roots > (uint32_t)INT32_MAX - prompt)
        return UINT64_MAX;
    uint64_t start = now_ns();
    for (uint32_t i = 0; i < LANES; ++i) {
        shard_reset(states+i, 1, i);
        if (!shard_append(states+i, 1, history, prompt)) return UINT64_MAX;
    }
    uint64_t seed_ns = now_ns() - start;
    for (uint32_t step = 0; step < roots; ++step) {
        uint32_t end = prompt + step + 1;
        start = now_ns();
        struct result replies[LANES];
        struct candidate primary = {0}, alternate = {0};
        for (uint32_t i = 0; i < LANES; ++i) {
            if (!shard_append(states+i, 1, history, end)) return UINT64_MAX;
            shard_query(states+i, 1, history, end, &replies[i]);
            struct candidate c = replies[i].primary;
            if (better(c.length, c.source, &primary)) primary = c;
        }
        for (uint32_t i = 0; i < LANES; ++i) {
            struct candidate c = replies[i].first;
            if (primary.length >= 16 && primary.count && c.count && c.ids[0] == primary.ids[0])
                c = replies[i].second;
            if (better(c.length, c.source, &alternate)) alternate = c;
        }
        alternates[step] = alternate;
        elapsed[step] = now_ns() - start;
    }
    return seed_ns;
}
