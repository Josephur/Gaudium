#include "index.h"

_Static_assert(HISTORY_INDEX + sizeof(struct history_index) <= 0x8000, "index exceeds local RAM");
_Static_assert(HISTORY_INPUT + HISTORY_BATCH * sizeof(int32_t) <= HISTORY_OUTPUT, "input overlaps reply");
_Static_assert(HISTORY_OUTPUT + sizeof(struct history_reply) <= HISTORY_INDEX, "reply overlaps index");

/* Positions are absolute within a request. Links descend in insertion order, so
 * the first equal key is the most recent. An overwritten link is never followed. */
static int32_t token(const struct history_index *s, uint32_t pos) {
    return s->ring[pos % HISTORY_WINDOW];
}

static uint32_t bucket(const struct history_index *s, uint32_t end) {
    uint32_t h = 5381;
    for (uint32_t i = HISTORY_KEY; i; --i)
        h = (h * 33) ^ (uint32_t)token(s, end - i);
    return h % HISTORY_BUCKETS;
}

static int equal_text_key(const struct history_index *s, uint32_t a, uint32_t b) {
    for (uint32_t i = 1; i <= HISTORY_KEY; ++i) {
        int32_t t = token(s, a - i);
        if (t < 0 || t != token(s, b - i)) return 0;
    }
    return 1;
}

#ifdef ARC_SHARDED
static int process_lane(uint32_t lane, volatile struct shard_progress *shard,
#else
int gaudium_history_process(
#endif
                           struct history_index *s, uint32_t kind, uint32_t epoch,
                           uint32_t begin, uint32_t count, uint32_t want,
                           const volatile int32_t *input, volatile struct history_reply *reply) {
    if (!epoch || count > HISTORY_BATCH || want > HISTORY_ROWS || count > UINT32_MAX - begin)
        return 1;
    if (kind == HISTORY_RESET) {
        for (unsigned i = 0; i < HISTORY_BUCKETS; ++i) s->head[i] = 0;
        s->epoch = epoch;
        s->begin = s->end = begin;
#ifdef ARC_SHARDED
        shard->next_lane = 0;
#endif
    } else if (kind != HISTORY_APPEND || epoch != s->epoch || begin != s->end) {
        return 4;
    }
    for (uint32_t i = 0; i < count; ++i) {
#ifdef ARC_SHARDED
        uint32_t owner = shard->next_lane;
        shard->next_lane = owner + 1 == LANES ? 0 : owner + 1;
#endif
        uint32_t pos = s->end++;
        s->ring[pos % HISTORY_WINDOW] = input[i];
        if (s->end - s->begin > HISTORY_WINDOW) ++s->begin;
        if (s->end - s->begin >= HISTORY_KEY
#ifdef ARC_SHARDED
            && owner == lane
#endif
        ) {
            uint32_t slot = bucket(s, s->end);
            s->previous[pos % HISTORY_WINDOW] = s->head[slot];
            s->head[slot] = s->end;
        }
    }
    reply->epoch = s->epoch;
    reply->end = s->end;
    reply->source = reply->count = 0;
    if (!want || s->end - s->begin <= HISTORY_KEY) return 0;
#ifdef ARC_SHARDED
    uint32_t best = 0;
    uint32_t q = s->head[bucket(s, s->end)];
#else
    uint32_t q = s->previous[(s->end - 1) % HISTORY_WINDOW];
#endif
    while (q >= s->begin + HISTORY_KEY) {
#ifdef ARC_SHARDED
        if (q == s->end) {
            q = s->previous[(q - 1) % HISTORY_WINDOW];
            continue;
        }
        shard->examined++;
#endif
        if (equal_text_key(s, q, s->end)) {
#ifdef ARC_SHARDED
            uint32_t length = HISTORY_KEY;
            while (length < 64 && length < q - s->begin) {
                int32_t t = token(s, q - length - 1);
                if (t < 0 || t != token(s, s->end - length - 1)) break;
                ++length;
            }
            if (length <= best || token(s, q) < 0) {
                q = s->previous[(q - 1) % HISTORY_WINDOW];
                continue;
            }
            best = length;
            shard->match_length = best;
#endif
            /* Periodic extension is identical to the existing lookup twin. */
            uint32_t p = q;
            reply->source = q;
            for (uint32_t i = 0; i < want; ++i) {
                int32_t t = token(s, p++);
                if (t < 0) break;
                reply->ids[i] = t;
                reply->count = i + 1;
                if (p == s->end) p = q;
            }
#ifndef ARC_SHARDED
            break;
#endif
        }
        q = s->previous[(q - 1) % HISTORY_WINDOW];
    }
    return 0;
}
