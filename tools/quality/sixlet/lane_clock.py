"""Bound the time to first prediction for closed FIFO batches using CLI durations."""
from statistics import median

from screen import require


def earliest(events, edges):
    """Each edge requires time[dst] >= time[src] + delay. All times start at zero."""
    result = dict.fromkeys(events, 0)
    for _ in range(len(result)):
        changed = False
        for src, dst, delay in edges:
            new = result[src] + delay
            if new > result[dst]:
                result[dst] = new
                changed = True
        if not changed:
            return result
    raise ValueError("inconsistent lane clocks")


def bounds(order, timings, wall_ms):
    """Use integer half-microseconds for exact rounding intervals."""
    admissions, predictions, completions = [], [], []
    edges = []
    for (last, slot, _), row in zip(order, timings, strict=True):
        first = last - row["generated"] + 1
        start = first - row["prompt"] + 1
        require(1 <= start <= first <= last and slot == row["lane"], "invalid lane interval")
        # The runner admits free slots in order, samples the prediction clock once
        # for the whole step and then timestamps each completed lane separately.
        a, p, c = (start, 0, slot), (first, 1, 0), (last, 2, slot)
        admissions.append(a)
        predictions.append(p)
        completions.append(c)
        for left, right, ms in ((a, p, row["ttft_ms"]), (p, c, row["decode_ms"])):
            duration = 2 * round(ms * 1000)
            edges.extend([(left, right, duration - 1), (right, left, -duration - 1)])
    events = sorted(set(admissions + predictions + completions))
    require(events, "empty lane clocks")
    edges.extend((a, b, 0) for a, b in zip(events, events[1:]))
    lo = earliest(events, edges)
    # Reversing each edge gives the same inequality on time remaining until
    # batch end. The wall clock has one decimal place (half-width 50 us).
    remaining = earliest(events, [(b, a, d) for a, b, d in reversed(edges)])
    finish = 2 * round(wall_ms * 1000) + 100
    hi = {k: finish - remaining[k] for k in events}
    require(all(lo[k] <= hi[k] for k in events), "lane clocks exceed batch wall time")

    def percentiles(values):
        ordered = sorted(values[k] for k in predictions)
        return median(ordered) / 2000, ordered[(95 * len(ordered) - 1) // 100] / 2000

    # Shared timestamps must be counted once per request, even on the same step.
    p50, p95 = zip(percentiles(lo), percentiles(hi), strict=True)
    return dict(batch_first_p50_ms=list(p50), batch_first_p95_ms=list(p95))
