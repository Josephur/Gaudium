/* Each ARC owns the ends whose last relative position equals its lane modulo 24.
 * All lanes receive confirmed tokens so each can validate its own matches. */
#include "wire.h"
#define ARC_SHARDED
#define IMAGE_VERSION ARC24_VERSION
#include "../arc-history/index.c"

static int shard_mailbox(uint32_t arc, uint32_t kind, uint32_t epoch, uint32_t begin,
                         uint32_t n, uint32_t want) {
    struct history_index *s = (void *)(0x80000000u + HISTORY_INDEX);
    const volatile int32_t *input = (void *)(0x80000000u + HISTORY_INPUT);
    volatile struct history_reply *out = (void *)(0x80000000u + HISTORY_OUTPUT);
    volatile struct shard_progress *stats = (volatile void *)(out + 1);
    _Static_assert(HISTORY_OUTPUT + sizeof(*out) + sizeof(*stats) <= HISTORY_INDEX, "reply capacity");
    if (want > HISTORY_ROWS || arc < ARC24_FIRST || arc >= ARC24_FIRST + LANES) return 1;
    stats->examined = stats->match_length = 0;
    return process_lane(arc - ARC24_FIRST, stats, s, kind, epoch, begin, n,
                        want < ROWS ? want : ROWS, input, out);
}
#include "../arc-history/firmware.c"
