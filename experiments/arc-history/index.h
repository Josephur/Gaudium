#ifndef GAUDIUM_HISTORY_INDEX_H
#define GAUDIUM_HISTORY_INDEX_H
#include <stdint.h>

/* Fixed wire format shared by the experiment's loader and the device image. */
enum {
    HISTORY_WINDOW = 2048, HISTORY_BUCKETS = 256, HISTORY_KEY = 4,
    HISTORY_BATCH = 128, HISTORY_ROWS = 32, HISTORY_VERSION = 211,
    HISTORY_RESET = 12, HISTORY_APPEND = 13,
    HISTORY_INPUT = 0x2000, HISTORY_OUTPUT = 0x2200, HISTORY_INDEX = 0x3000
};

struct history_reply {
    uint32_t epoch, end, source, count;
    int32_t ids[HISTORY_ROWS];
};

struct history_index {
    uint32_t epoch, begin, end;
    int32_t ring[HISTORY_WINDOW];
    /* Heads and links are exclusive end positions. Zero means no link. */
    uint32_t head[HISTORY_BUCKETS], previous[HISTORY_WINDOW];
};

int gaudium_history_process(struct history_index *, uint32_t kind, uint32_t epoch,
                           uint32_t begin, uint32_t count, uint32_t want,
                           const volatile int32_t *input, volatile struct history_reply *reply);
#endif
