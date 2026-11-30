/* Pure token search for one of 24 shards. All buffers belong to the caller.
 * A history is append-only within a request and contains -1 at masked positions. */
#include <stdint.h>
#include <stddef.h>

enum { LANES = 24, SLOTS = 1024, BUCKETS = 128, ROWS = 16, KEY = 4 };
struct shard {
    uint32_t request, lane, end;
    uint32_t heads[BUCKETS], previous[SLOTS];
};
struct candidate {
    uint32_t source, length, count;
    int32_t ids[ROWS];
};
struct result {
    uint32_t request, end, searched, examined;
    struct candidate primary, first, second;
};

size_t shard_bytes(void) { return sizeof(struct shard); }

void shard_reset(struct shard *s, uint32_t request, uint32_t lane) {
    *s = (struct shard){.request = request, .lane = lane};
}

static uint32_t bucket(const int32_t *h, uint32_t end) {
    uint32_t v = 0;
    for (uint32_t i = end - KEY; i < end; ++i)
        v = v * 16777619u ^ (uint32_t)h[i];
    return v % BUCKETS;
}

/* A single position is owned by exactly one shard. Keep 24,576 recent ends.
 * The 31-bit cursor limit leaves room for the next stride and output rows. */
int shard_append(struct shard *s, uint32_t request, const int32_t *h, uint32_t end) {
    if (request != s->request || s->lane >= LANES || end < s->end || end > INT32_MAX)
        return 0;
    uint32_t start = s->end + 1;
    start += (LANES + s->lane - (start - 1) % LANES) % LANES;
    for (uint32_t p = start; p <= end; p += LANES) {
        if (p < KEY) continue;
        uint32_t b = bucket(h, p);
        s->previous[((p - 1) / LANES) % SLOTS] = s->heads[b];
        s->heads[b] = p;
    }
    s->end = end;
    return 1;
}

static int better(uint32_t len, uint32_t pos, const struct candidate *old) {
    return len > old->length || (len == old->length && pos > old->source);
}

static struct candidate candidate_at(const int32_t *h, uint32_t end,
                                     uint32_t pos, uint32_t length) {
    struct candidate c = {.source = pos, .length = length};
    uint32_t i = pos;
    while (c.count < ROWS && h[i] >= 0) {
        c.ids[c.count++] = h[i++];
        if (i == end) i = pos;
    }
    return c;
}

/* The two highest-ranked different first IDs suffice even when the globally
 * selected primary comes from another shard. A masked primary yields zero rows. */
static void rank_alternate(struct result *r, struct candidate c) {
    if (c.count == 0) return;
    if (r->first.count && r->first.ids[0] == c.ids[0]) {
        if (better(c.length, c.source, &r->first)) r->first = c;
        return;
    }
    if (better(c.length, c.source, &r->first)) {
        r->second = r->first;
        r->first = c;
    } else if (better(c.length, c.source, &r->second)) {
        r->second = c;
    }
}

void shard_query(const struct shard *s, uint32_t request, const int32_t *h,
                 uint32_t end, struct result *out) {
    *out = (struct result){.request = request, .end = end};
    if (request != s->request || s->lane >= LANES || end != s->end || end < KEY)
        return;
    for (uint32_t i = end - KEY; i < end; ++i)
        if (h[i] < 0) return;
    out->searched = 1;
    uint32_t p = s->heads[bucket(h, end)];
    while (p >= KEY && end - p < SLOTS * LANES) {
        if (p < end) {
            ++out->examined;
            uint32_t n = 0;
            while (n < 64 && n < p && h[p-1-n] >= 0 && h[p-1-n] == h[end-1-n])
                ++n;
            if (n >= KEY) {
                struct candidate c = candidate_at(h, end, p, n);
                rank_alternate(out, c);
                uint32_t capped = n < 16 ? n : 16;
                if (better(capped, p, &out->primary)) {
                    c.length = capped;
                    out->primary = c;
                }
            }
        }
        p = s->previous[((p - 1) / LANES) % SLOTS];
    }
}
