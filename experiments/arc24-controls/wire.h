#ifndef GAUDIUM_ARC24_WIRE_H
#define GAUDIUM_ARC24_WIRE_H
#include <stdint.h>

enum { LANES = 24, ROWS = 16, ARC24_VERSION = 224, ARC24_FIRST = 45 };

/* Immediately follows history_reply. The host reads the first two words.
 * The owner of the next position persists across batches in this request. */
struct shard_progress {
    uint32_t examined, match_length, next_lane;
};
#endif
