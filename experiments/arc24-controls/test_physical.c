/* Native differential test of the exact search compiled into the physical image. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "wire.h"
#define ARC_SHARDED
#include "../arc-history/index.c"

struct local_shard {
    struct history_index index;
    struct shard_progress progress;
};
static struct local_shard cores[LANES];
static int32_t transcript[4608];

static void check_candidate(unsigned lane, unsigned end, unsigned offset,
                            const struct history_reply *r) {
    unsigned begin = end > HISTORY_WINDOW ? end - HISTORY_WINDOW : 0;
    unsigned best = 0, source = 0;
    for (unsigned p = begin + HISTORY_KEY; p < end; ++p) {
        if ((p - 1) % LANES != lane || transcript[p] < 0) continue;
        unsigned length = 0;
        while (length < 64 && length < p - begin) {
            int32_t t = transcript[p - length - 1];
            if (t < 0 || t != transcript[end - length - 1]) break;
            ++length;
        }
        if (length >= HISTORY_KEY && length >= best) {
            best = length;
            source = p;
        }
    }
    assert(r->epoch == 7 && r->end == end + offset);
    assert(cores[lane].progress.match_length == best);
    assert(r->source == (best ? source + offset : 0));
    unsigned rows = 0;
    if (best) {
        while (rows < ROWS) {
            int32_t id = transcript[source + rows % (end - source)];
            if (id < 0) break;
            assert(r->ids[rows] == id);
            ++rows;
        }
    }
    assert(r->count == rows);
}

int main(void) {
    for (unsigned i = 0; i < sizeof transcript / sizeof *transcript; ++i)
        transcript[i] = i % 83 == 41 ? -1 : (int32_t)((i / 251 + i % 13) % 9);
    for (unsigned offset = 0; offset <= 173; offset += 173) {
        unsigned end = 0;
        while (end < sizeof transcript / sizeof *transcript) {
            unsigned n = end ? end % HISTORY_BATCH + 1 : 9;
            if (n > sizeof transcript / sizeof *transcript - end)
                n = sizeof transcript / sizeof *transcript - end;
            for (unsigned lane = 0; lane < LANES; ++lane) {
                struct local_shard *s = &cores[lane];
                struct history_reply reply;
                s->progress.match_length = s->progress.examined = 0;
                assert(process_lane(lane, &s->progress, &s->index,
                                    end ? HISTORY_APPEND : HISTORY_RESET, 7, offset + end,
                                    n, ROWS, transcript + end, &reply) == 0);
                check_candidate(lane, end + n, offset, &reply);
            }
            end += n;
        }
    }
    puts("24 physical shard searches agree with exhaustive masked history across eviction and reset");
}
