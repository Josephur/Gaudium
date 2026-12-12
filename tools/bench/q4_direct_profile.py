#!/usr/bin/env python3
"""Check and summarize consecutive Qwen4 K=0 decode rows from --profile-steps."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median

FIELDS = ("row program start_tick end_tick span_ticks gap_ticks setup_ns apply_ns "
          "reset_ns encode_ns submit_ns drain_ns check_ns patched credits").split()
CHECKS = ["sob_check_ns", "sob_clear_ns", "mme_check_ns"]
TICKS_PER_MS = 50_000  # HL-225 rank-zero QMAN clock


def interval(start, end):
    ticks = (end - start) % (1 << 64)
    if not (start and end and 0 < ticks < 1 << 63):
        raise ValueError("missing or unordered QMAN markers")
    return ticks


def summarize(stream, expected_rows):
    reader = csv.DictReader(stream, delimiter="\t")
    if reader.fieldnames not in (FIELDS, FIELDS + CHECKS, FIELDS + CHECKS + ["mme_readback_ns"]):
        raise ValueError("unknown Direct-SCAL trace header")
    timings = [name for name in reader.fieldnames if name.endswith("_ns")]

    def records():
        for raw in reader:
            if None in raw or any(v is None or not v.isascii() or not v.isdecimal() for v in raw.values()):
                raise ValueError(f"invalid trace record on line {reader.line_num}")
            values = {k: int(v) for k, v in raw.items()}
            if max(values["start_tick"], values["end_tick"]) >= 1 << 64:
                raise ValueError("QMAN marker exceeds u64")
            yield values

    samples, boundaries = [], []
    last_end = None
    for row, group in groupby(records(), key=lambda p: p["row"]):
        programs = list(group)
        if samples and (row != last_row + 1 or len(programs) != count):
            raise ValueError(f"unexpected row or program count at row {row}")
        last_row, count = row, len(programs)
        if count not in (3, 41):
            raise ValueError(f"unsupported decode schedule at row {row}")
        if last_end is not None:
            boundaries.append(interval(last_end, programs[0]["start_tick"]))
        for i, p in enumerate(programs):
            gap = interval(last_end, p["start_tick"]) if i else 0
            patched = 640 // (count - 1) if i < count - 1 else 0
            if (p["program"] != i or p["patched"] != patched or not p["credits"]
                    or p["span_ticks"] != interval(p["start_tick"], p["end_tick"])
                    or p["gap_ticks"] != gap):
                raise ValueError(f"inconsistent markers or counters at row {row} program {i}")
            if "mme_check_ns" in p and sum(p[k] for k in CHECKS) != p["check_ns"]:
                raise ValueError(f"inconsistent check breakdown at row {row} program {i}")
            # Snapshot acquisition is part of mme_check_ns, never a fourth check.
            if "mme_readback_ns" in p and p["mme_readback_ns"] > p["mme_check_ns"]:
                raise ValueError(f"readback exceeds MME check at row {row} program {i}")
            last_end = p["end_tick"]
        spans = sum(p["span_ticks"] for p in programs)
        gaps = sum(p["gap_ticks"] for p in programs)
        sample = {"span_ms": (spans + gaps) / TICKS_PER_MS, "within_ms": spans / TICKS_PER_MS,
                  "gaps_ms": gaps / TICKS_PER_MS, "credits": sum(p["credits"] for p in programs)}
        for field in timings:
            sample[field[:-3] + "_ms"] = sum(p[field] for p in programs) / 1e6
        samples.append(sample)
    if not samples or len(samples) != expected_rows:
        raise ValueError(f"expected {expected_rows} complete rows, got {len(samples)}")
    result = {"rows": len(samples), "programs": count}
    result.update({key: median(s[key] for s in samples) for key in samples[0]})
    if boundaries:
        result["between_rows_ms"] = median(boundaries) / TICKS_PER_MS
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.traces:
        try:
            with path.open(newline="") as stream:
                result = summarize(stream, args.rows)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(f"{path.name} {error}")
        print(path.name, " ".join(f"{k}={v:.6f}" if k.endswith("_ms") else f"{k}={v:g}"
                                  for k, v in result.items()))
