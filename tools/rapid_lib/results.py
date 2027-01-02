"""Validate the complete event stream before ranking warm stage measurements."""
from functools import lru_cache
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median
import struct

DIGEST = re.compile("[0-9a-f]{96}")
# A candidate the runner rejected and then proved harmless with an exact control.
SKIPPED = ("unused-kernel", "unused-graph", "refused")
# One-sided chance level for the rank test. Two samples that all beat four
# controls give 1/15, the smallest value that sample count can reach.
ALPHA = 0.07


SETTING = re.compile(r"([a-z0-9-]+)=([!-~]+)")
PHASES = {"Prefill": "prefill", "Decode": "decode", "ReplayPrefill": "replay-prefill", "ReplayDecode": "replay-decode"}
# What a replay shows and what it does not. Printed with every replay plan and report.
REPLAY_LIMITS = ("A replay is a screen on one load. Reading a text is not generating it: only the tokens the decode step "
                 "generated count as generated, and each was fed the control's token. Sampling, drafts, stop rules and long "
                 "unbroken generation are not exercised. Qualify a contender by generating from scratch (AGENTS.md §5) "
                 "before you report a result.")
# What quick mode leaves out. Printed wherever a candidate replayed only the windows.
WINDOW_LIMITS = ("Quick mode checks a candidate only in the windows, from the rows the control wrote. A fault that shows only "
                 "outside the windows, or only after a candidate's own rows have built up over the whole context, is not found. "
                 "--full replays the whole context with every candidate.")
# Verdicts that leave a session without a usable screen.
REJECTED = ("FAILED", "PARTIAL", "DUPLICATES", "REPLAY DIVERGED", "REPLAY SAME TOKENS")


def replay_scope(rows, work):
    """Plain words for the size of a replay: what it reads, what it generates and what a candidate covers."""
    from . import plans
    generate, window = (int(x) for x in work.split(":"))
    blocks = rows // plans.BLOCK
    made = blocks * generate
    text = (f"REPLAY  fills {rows:,} positions in {blocks:,} blocks of 4,096: reads {rows - made:,} tokens wide, generates "
            f"{generate} at the end of every block: {made:,} generated one step at a time, {100 * made / rows:.2f}%.")
    if not window:
        return text + " Every candidate fills all of it."
    spans = plans.windows(blocks, window)
    own = sum(b - a for a, b in spans)
    if own == blocks:
        return text + " Quick mode: at this length the windows cover every block."
    return text + (f" Quick mode: the control fills all of it once, each candidate replays {own} of the {blocks:,} blocks "
                   f"in {len(spans)} windows ({100 * own / blocks:.0f}%) and generates {own * generate:,} tokens there.")


def engine_settings(items):
    """What the engine resolved for the session, in the runner's order."""
    found = [SETTING.fullmatch(item) for item in items]
    if not found or not all(found) or len({m[1] for m in found}) != len(found):
        raise ValueError("invalid engine settings")
    return {m[1]: m[2] for m in found}


def arm(fields, samples):
    _, index, name, status, warm, graphs, nodes, moved, binds, timings, signature = fields
    durations = [] if timings in ("", "-") else list(map(int,timings.split(",")))
    counts = list(map(int, (warm, graphs, nodes, moved, binds)))
    if (not DIGEST.fullmatch(signature) or any(t <= 0 for t in durations) or min(counts) < 0
            or int(moved) > int(nodes) or len(durations) > samples):
        raise ValueError("invalid sample or program evidence")
    if status == "ok" and (len(durations) != samples or (int(graphs) == 0 and int(binds) == 0)):
        raise ValueError("missing samples or no program was bound")
    if status == "refused" and (durations or any(counts)):
        raise ValueError("a refused candidate cannot carry measurements")
    return dict(id=name, status=status, warm_us=int(warm), graphs=int(graphs), nodes=int(nodes),
                moved=int(moved), binds=int(binds), ns=durations, signature=signature)


def unstable(left, right):
    return abs(left - right) > max(500, 0.03 * min(left, right))


@lru_cache(maxsize=None)
def orderings(m, n):
    """Count the arrangements of m and n samples by how many pairs are out of order."""
    if m == 0 or n == 0:
        return (1,)
    counts = [0] * (m * n + 1)
    for u, c in enumerate(orderings(m - 1, n)):
        counts[u + n] += c
    for u, c in enumerate(orderings(m, n - 1)):
        counts[u] += c
    return tuple(counts)


def chance(fast, slow):
    """Exact one-sided probability that equal timings would rank `fast` this far below `slow`."""
    above = sum((x > y) + 0.5 * (x == y) for x in fast for y in slow)
    counts = orderings(len(fast), len(slow))
    return sum(counts[:int(above) + 1]) / sum(counts)


def compare(before, candidate, after, share=0.03, floor=500, steady=0.03):
    """Rank a candidate against the control samples on both sides of it.

    A lead or a loss must clear both neighbouring control medians by `share` and
    `floor` ns, and the samples must separate by rank. The rank test does not
    grow stricter with more samples, unlike a rule built on sample ranges.
    Controls that moved apart by more than `steady` cannot support a lead.
    """
    pooled = before + after
    left, right = median(before), median(after)
    drift = abs(left - right) > max(floor, steady * min(left, right))
    current = median(candidate)
    base = min(left, right) if drift else median(pooled)
    gain = all(median(x) - current > max(floor, share * median(x)) for x in (before, after))
    loss = all(current - median(x) > max(floor, share * median(x)) for x in (before, after))
    p = chance(candidate, pooled) if gain else chance(pooled, candidate) if loss else None
    verdict = "tie"
    if gain and not drift and p <= ALPHA:
        verdict = "lead"
    elif loss and p <= ALPHA:
        verdict = "slower"
    return dict(control_ns=base, median_ns=current, saving_pct=100 * (base - current) / base,
                before_ns=left, after_ns=right, drift=drift, chance=p, verdict=verdict)


def compute_pair(before, candidate, after, phase=None):
    if min(*before, *after, *candidate) <= 0:
        return dict(before_ns=median(before), after_ns=median(after), control_ns=median(before + after),
                    median_ns=median(candidate), saving_pct=None, drift=None, verdict=None)
    # Worker compute is far steadier than elapsed time in prefill, so smaller
    # changes are real there. Decode keeps the elapsed thresholds.
    share = 0.005 if phase == "prefill" else 0.03
    pair = compare(before, candidate, after, share=share, steady=max(share, 0.01))
    pair.pop("chance")
    # Report against the pooled controls and the documented 3% drift rule.
    baseline = median(before + after)
    pair.update(control_ns=baseline, saving_pct=100 * (baseline - pair["median_ns"]) / baseline,
                drift=unstable(pair["before_ns"], pair["after_ns"]))
    return pair


def classify(before, candidate, after, phase=None):
    row = dict(candidate)
    if candidate["status"] != "ok":
        return row
    a = before["ns"] + after["ns"]
    b = candidate["ns"]
    row.update(compare(before["ns"], b, after["ns"]), noise_ns=max(a) - min(a) + max(b) - min(b))
    if candidate.get("workers") and candidate["workers"][0]["compute_ns"]:
        # Keep diagnostics outside the verdict. Opposite rank drifts can cancel.
        arms = (before, candidate, after)
        samples = [[w["compute_ns"] for w in arm["workers"]] for arm in arms]
        row["compute_by_rank"] = [compute_pair(*times, phase=phase) for times in zip(*samples, strict=True)]
        total = compute_pair(*([sum(t) for t in zip(*rank_times, strict=True)] for rank_times in samples), phase=phase)
        row.update(compute_ns=total["median_ns"], compute_control_ns=total["control_ns"],
                   compute_saved_pct=total["saving_pct"], compute_pair=total)
    return row


def evaluate(batch):
    controls = batch["arms"][::2]
    if len(batch["arms"]) != 1 + 2 * batch["count"]:
        raise ValueError("missing measurement or trailing control")
    if (any(x["id"] != "control" or x["status"] != "ok" for x in controls)
            or len({x["signature"] for x in controls}) != 1):
        raise ValueError("inconsistent control. Discard this run")
    if batch.get("warmup") and batch["warmup"]["signature"] != controls[0]["signature"]:
        raise ValueError("warm-up and measured control differ")
    seen = {controls[0]["signature"]}
    rows = []
    ids = set()
    for i, trial in enumerate(batch["arms"][1::2]):
        if trial["id"] == "control" or trial["id"] in ids:
            raise ValueError("invalid candidate id or order")
        ids.add(trial["id"])
        if trial["status"] == "ok":
            if trial["signature"] in seen:
                raise ValueError("a duplicate program was counted as distinct")
            seen.add(trial["signature"])
        rows.append(classify(controls[i], trial, controls[i+1], batch["phase"]))
    rows.sort(key=lambda x: (x.get("verdict") != "lead", x["status"]!="ok", x.get("drift",False),
                             -x.get("saving_pct", float("-inf"))))
    good = [x for x in rows if x["status"] == "ok"]
    bad = [x for x in rows if x["status"] != "ok" and not x["status"].startswith("duplicate-")]
    batch["ranking"] = rows
    batch["distinct"] = len(good)
    batch["rejected"] = len(bad)
    batch["unstable"] = sum(x["drift"] for x in good)
    batch["control_ns"] = median(v for a in controls for v in a["ns"])
    batch["winner"] = None
    batch["shortlist"] = []
    batch["duplicates"] = len(rows)-len(good)-len(bad)
    # Stable worker compute fell although elapsed time did not confirm a lead.
    batch["compute_leads"] = [x["id"] for x in good if x["verdict"] != "lead"
                              and x.get("compute_pair", {}).get("verdict") == "lead"]
    if any(x["status"] not in SKIPPED for x in bad):
        batch["verdict"] = "FAILED"
    elif not good and not bad:
        # Nothing was wrong and nothing was measured. Every candidate compiled to a known program.
        batch["verdict"] = "DUPLICATES"
    elif not good:
        batch["verdict"] = "FAILED"
    elif bad:
        batch["verdict"] = "PARTIAL"
    elif batch["unstable"] == len(good):
        batch["verdict"] = "UNSTABLE"
    elif good[0]["verdict"] == "lead":
        leads = [row for row in good if row["verdict"]=="lead"]
        fastest = min(leads, key=lambda row: row["median_ns"])
        # Don't declare a sole winner if another lead's samples overlap the fastest.
        batch["shortlist"] = [row["id"] for row in leads if min(row["ns"]) <= max(fastest["ns"])]
        if len(batch["shortlist"])==1:
            batch["verdict"] = "SCREEN LEADER"
            batch["winner"] = fastest["id"]
        else:
            batch["verdict"] = "SHORTLIST"
    elif all(x["verdict"] == "slower" for x in good):
        batch["verdict"] = "CONTROL"
    else:
        batch["verdict"] = "TIE"


def merged(spans):
    """Stretches of blocks in the order given, with neighbours joined."""
    out = []
    for a, b in spans:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def replay_exact(status):
    """Whether a status says every checked row equalled the control's."""
    return (status in ("ok", "unused-graph", "unused-kernel", "no-program") or status.startswith("duplicate-")
            or "-rank-" in status)


def replay_arm(fields, near, plan, data, depths, part):
    """Check what one arm of a replay says it read, generated and compared.

    `part` is record for the control's fill, twin for the control's own pass through the windows,
    candidate, or anchor for the control's repeat."""
    _, _, name, blocks, positions, checked, wrong, at, want, got, agree, places, wide_ns, steps, step, read, digest = fields
    blocks, positions, checked, wrong, agree, places, wide_ns, steps, step, read = map(
        int, (blocks, positions, checked, wrong, agree, places, wide_ns, steps, step, read))
    differ, apart, furthest, loss, base = near
    spans = {"record": [(0, plan["blocks"])], "twin": plan["spans"][::-1], "candidate": plan["spans"][::-1],
             "anchor": plan["repeats"]}[part]
    wide = plan["block"] - plan["generate"]
    miss = None if at == "-" else dict(position=int(at), control=int(want), got=int(got))
    status = data["status"]
    if (name != data["id"] or not DIGEST.fullmatch(digest)
            or merged((d["first"], d["end"]) for d in depths) != merged(spans)
            or blocks != sum(b - a for a, b in spans)
            or positions != blocks * plan["block"] or checked != blocks * (1 + plan["generate"])
            or steps != blocks * plan["generate"] or not 0 <= wrong <= checked or not 0 <= agree <= places <= blocks
            or min(wide_ns, step, read) < 0 or wide_ns == 0 or (steps == 0) != (step == 0)
            or (wrong == 0) != (miss is None) or (miss and not 0 < miss["position"] <= plan["blocks"] * plan["block"])
            or (wrong != 0) != (status == "wrong-tokens")
            or data["ns"] != [max(1, wide_ns + step)]
            or [sum(d[k] for d in depths) for k in ("wide_ns", "steps", "step_ns")] != [wide_ns, steps, step]
            or any(d["wide_ns"] == 0 or d["steps"] != (d["end"] - d["first"]) * plan["generate"] for d in depths)
            or not all(map(math.isfinite, (apart, furthest, loss, base))) or min(apart, furthest, loss, base) < 0
            or not 0 <= differ <= checked or furthest > apart + 1e-6 or (differ == 0 and apart != 0)
            or (replay_exact(status) and differ) or (status in ("same-tokens", "wrong-tokens") and not differ)
            or (part != "candidate" and (differ or wrong))
            or (places == 0 and (loss or base))):
        raise ValueError("inconsistent replay evidence")
    return dict(blocks=blocks, positions=positions, read=blocks * wide, generated=steps, checked=checked,
                wrong=wrong, first=miss, agree=agree, places=places,
                wide_ns=wide_ns, step_ns=step, read_ns=read, digest=digest, depths=depths,
                differ=differ, apart=apart, furthest=furthest, loss=loss, control_loss=base)


def replay_speed(evidence):
    """Tokens read per second and milliseconds per generated token. One replay, so indicative."""
    return (evidence["read"] / evidence["wide_ns"] * 1e9,
            evidence["step_ns"] / evidence["generated"] / 1e6 if evidence["generated"] else None)


def evaluate_replay(batch):
    """A replay round: the control's replay is the record, every candidate is compared with it,
    and after each candidate the control repeats the windows, or the first blocks of a whole replay."""
    arms, plan = batch["arms"], batch["replay"]
    # With windows the control replays them once before the candidates, in a candidate's order. The whole
    # fill issues its programs in another order, so only this pass shows what the control's program looks
    # like in the windows.
    twins = arms[1:2] if batch.get("twin") else []
    rest = arms[1 + len(twins):]
    if len(rest) != 2 * batch["count"]:
        raise ValueError("missing replay or trailing control")
    record, anchors = arms[0], rest[1::2]
    if (any(x["id"] != "control" or x["status"] != "ok" or "replay" not in x for x in (record, *twins, *anchors))
            or len({x["signature"] for x in anchors}) > 1
            or len({x["replay"]["digest"] for x in (*twins, *anchors)}) > 1):
        raise ValueError("inconsistent control. Discard this run")
    if twins:
        batch["twin_replay"] = twins[0]["replay"]
    seen, rows, ids = {x["signature"] for x in (record, *twins)}, [], set()
    for trial, anchor in zip(rest[0::2], anchors):
        if trial["id"] == "control" or trial["id"] in ids:
            raise ValueError("invalid candidate id or order")
        ids.add(trial["id"])
        row = dict(trial)
        if trial["status"] == "ok":
            if trial["signature"] in seen:
                raise ValueError("a duplicate program was counted as distinct")
            seen.add(trial["signature"])
        evidence = trial.get("replay")
        if evidence:
            # A candidate that fills the whole context is held against the control's fill. One that
            # replays the windows covers the blocks of the control's repeat behind it.
            pair = (anchor if plan["window"] else record)["replay"]
            if trial["status"] != "nonfinite" and (evidence["digest"] == pair["digest"]) != replay_exact(trial["status"]):
                raise ValueError("a replay's verdict does not match its record")
            row["paired"] = pair
            # A replaced kernel may compute differently. Anything else only reorders work and must be exact.
            row["new_arithmetic"] = bool(trial.get("kernels"))
        rows.append(row)
    order = {"ok": 0, "same-tokens": 1, "wrong-tokens": 2}
    rows.sort(key=lambda x: order.get(x["status"], 3))
    good = [x for x in rows if x["status"] == "ok"]
    bad = [x for x in rows if x["status"] != "ok" and not x["status"].startswith("duplicate-")]
    changed = [x for x in bad if x["status"] in ("same-tokens", "wrong-tokens") and x.get("new_arithmetic")]
    faults = [x for x in bad if x not in changed]
    evidence = record["replay"]
    covered = sum(b - a for a, b in plan["spans"])
    batch.update(ranking=rows, distinct=len(good), rejected=len(bad), duplicates=len(rows) - len(good) - len(bad),
                 unstable=0, control_ns=record["ns"][0], winner=None, shortlist=[], compute_leads=[],
                 not_exact=[x["id"] for x in changed],
                 # Never to be read as a generation run.
                 scope="replay", read=evidence["read"], generated=evidence["generated"], checked=evidence["checked"],
                 candidate_blocks=covered, candidate_checked=covered * (1 + plan["generate"]),
                 qualifies_generation=False)
    states = {x["status"] for x in faults}
    if states & {"wrong-tokens", "nonfinite"}:
        batch["verdict"] = "REPLAY DIVERGED"
    elif "same-tokens" in states:
        batch["verdict"] = "REPLAY SAME TOKENS"
    elif states - set(SKIPPED) or (faults and not good and not changed):
        batch["verdict"] = "FAILED"
    elif not good and not bad:
        batch["verdict"] = "DUPLICATES"
    elif faults:
        batch["verdict"] = "PARTIAL"
    elif changed:
        # New arithmetic that is not bit-equal: a measured outcome, neither a fault nor a pass.
        batch["verdict"] = "REPLAY NOT EXACT"
    else:
        batch["verdict"] = "REPLAY EXACT"


def memory(raw):
    names = ["usable", "base", "extra", "spare", "weights", "state", "scratch", "overhead", "arena"]
    m = dict(zip(names, map(int, raw), strict=True))
    if (min(m.values()) < 0 or m["base"] + m["extra"] != m["usable"] - m["spare"]
            or m["arena"] + m["overhead"] != m["usable"] - m["spare"]
            or m["weights"] + m["state"] + m["scratch"] > m["arena"]):
        raise ValueError("inconsistent HBM accounting")
    return m


def add_stage(result, fields):
    _, rank, pid, pci, start, end, uploaded, live = fields
    stages = result["stages"]
    i = len(stages)
    if (int(rank) != i or i >= result["cards"] or len(result["budgets"]) != result["cards"]
            or int(pid) < 1 or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci)
            or any(s["pid"] == int(pid) or s["pci"] == pci for s in stages)
            or int(start) != (stages[-1]["end"] if i else 0)
            or not int(start) < int(end) <= result["blocks"]
            or not 0 < int(uploaded) <= int(live)):
        raise ValueError("invalid, duplicate or out-of-order stage")
    budget = result["budgets"][i]
    if not budget["arena"] <= int(live) <= budget["arena"] + budget["overhead"]:
        raise ValueError("stage HBM usage differs from its budget")
    stages.append(dict(rank=i,pid=int(pid),pci=pci,start=int(start),end=int(end),
                       uploaded=int(uploaded),resident=int(live)))


def worker(result, fields, rank, last, samples):
    if len(fields)==11:
        fields = [*fields, ""]
    _, _, name, index, pid, op, sig, graphs, nodes, moved, binds, raw = fields
    times = [] if raw in ("", "-") else list(map(int,raw.split(",")))
    if (int(index) != rank or rank >= len(result["stages"]) or result["stages"][rank]["pid"] != int(pid)
            or int(op) <= last or not DIGEST.fullmatch(sig) or min([int(graphs),int(nodes),int(moved),int(binds),*times])<0
            or int(moved)>int(nodes) or len(times)>samples):
        raise ValueError("stale or mismatched worker evidence")
    return dict(rank=rank,id=name,pid=int(pid),operation=int(op),signature=sig,graphs=int(graphs),
                nodes=int(nodes),moved=int(moved),binds=int(binds),compute_ns=times)


def check_workers(result, row, workers):
    if (len(workers) != result["cards"] or len({w["operation"] for w in workers}) != 1
            or any(w["id"] != row["id"] or len(w["compute_ns"]) != (0 if result.get("scope") else len(row["ns"])) for w in workers)
            or any(sum(w[key] for w in workers) != row[key] for key in ("graphs","nodes","moved","binds"))
            or (row["status"]=="ok" and any(not (w["graphs"] or w["binds"]) for w in workers))
            or (row["status"]=="refused" and any(w["compute_ns"] for w in workers))
            or hashlib.sha384("".join(w["signature"] for w in workers).encode()).hexdigest() != row["signature"]):
        raise ValueError("missing or inconsistent worker evidence, refusing the entire group")
    row["workers"] = workers
    return workers[0]["operation"]


def parse(log, *, expected=None, interim=False, partial=False):
    """Check the runner's event stream.

    `interim` reads a running session. `partial` reads a session that ended
    without a clean close and keeps the rounds that finished with valid controls.
    """
    if "LIVE_MISSING" in log:
        raise ValueError("missing live evidence. Check the card log")
    result = {"rounds": []}
    current = None
    closed = False
    pending = {}
    workers = []
    last = 0
    order = None
    reason = None
    readout = None
    replayed = None
    near = None
    depths = []
    for line in log.splitlines():
        if not line.startswith("RAPID\t"):
            continue
        f = line.split("\t")[1:]
        if closed:
            raise ValueError("unexpected extra run after drain")
        kind = f[0]
        if kind == "input" and not result["rounds"] and "input" not in result:
            _, tokens, digest, samples, count, context = f
            if not DIGEST.fullmatch(digest) or not 2 <= int(samples) <= 20:
                raise ValueError("invalid input proof")
            result["input"] = dict(tokens=int(tokens), digest=digest, samples=int(samples),
                                   initial_rounds=int(count), context=int(context))
        elif f == ["scope","direct-logits"] and "input" in result and "cards" not in result and "scope" not in result:
            result["scope"] = "direct-logits"
        elif kind == "group" and "input" in result and "memory" not in result and "cards" not in result:
            _, count, blocks = f
            if not 1 <= int(count) <= 8 or int(blocks) < int(count):
                raise ValueError("expected one to eight ranks with complete block coverage")
            result.update(cards=int(count), blocks=int(blocks), budgets=[], stages=[])
        elif kind == "formats" and "input" in result and "formats" not in result and not result["rounds"] and len(f) > 1:
            # What the load resolved, printed by the off-card check and again by the card run.
            result["formats"] = dict(x.split("=", 1) for x in f[1:])
        elif kind == "budget" and "cards" in result and not result["stages"]:
            if int(f[1]) != len(result["budgets"]) or len(result["budgets"]) >= result["cards"]:
                raise ValueError("duplicate or out-of-order memory plan")
            result["budgets"].append(memory(f[2:]))
            result["memory"] = min(result["budgets"],key=lambda m:m["spare"])
        elif kind == "stage" and "cards" in result and "pid" not in result:
            add_stage(result, f)
        elif kind == "memory" and "input" in result and "memory" not in result and "cards" not in result:
            result["memory"] = memory(f[1:])
        elif kind == "loaded" and "memory" in result and "pid" not in result:
            result["pid"], result["uploaded"], result["load_us"] = map(int, f[1:])
            if min(result["pid"], result["uploaded"], result["load_us"]) <= 0:
                raise ValueError("invalid load evidence")
            if "cards" in result:
                stages = result["stages"]
                if (len(stages) != result["cards"] or stages[-1]["end"] != result["blocks"]
                        or any(s["pid"] == result["pid"] for s in stages)
                        or sum(s["uploaded"] for s in stages) != result["uploaded"]):
                    raise ValueError("incomplete load or wrong card set")
        elif kind == "settings" and "pid" in result and "resolved" not in result and not result["rounds"] and current is None:
            result["resolved"] = engine_settings(f[1:])
        elif kind == "note" and "input" in result and len(f) == 3:
            # Facts about the measured path that the reader must see, such as where a lookup table lives.
            result.setdefault("notes", {})[f[1]] = f[2]
        elif kind == "closing" and "input" in result and "closing" not in result and len(f) == 2:
            result["closing"] = f[1]
            if current is not None:
                result["stopped_in_round"] = current["index"]
                current = None
                pending, workers, order, reason, readout, replayed, near, depths = {}, [], None, None, None, None, None, []
        elif kind == "drained" and "closing" in result and not closed and len(f) == 1:
            result["drained"] = True
        elif "closing" in result and kind != "closed":
            raise ValueError(f"unexpected Rapid event {kind!r} after the runner stopped reading rounds")
        elif kind == "round" and "pid" in result and current is None:
            _, number, phase, prefix, rows, count, *pin = f
            # Newer runners append the sample count used for this round.
            per_round = int(pin.pop()) if len(pin) == 2 else result["input"]["samples"]
            # A replay runs once per arm.
            wanted = (1, 1) if phase.startswith("Replay") else (2, 20)
            if (len(pin)!=int("cards" in result)) or (pin and not DIGEST.fullmatch(pin[0])) or not wanted[0] <= per_round <= wanted[1]:
                raise ValueError("invalid round manifest pin or sample count")
            if (int(number) != len(result["rounds"]) + 1 or phase not in PHASES
                    or not 1 <= int(count) <= 64 or int(rows) <= 0 or int(prefix) < 0
                    or int(prefix) + int(rows) > min(result["input"]["tokens"], result["input"]["context"])):
                raise ValueError("unexpected round or workload")
            current = dict(index=int(number), phase=PHASES[phase], prefix=int(prefix), rows=int(rows),
                           count=int(count), arms=[], plan=pin[0] if pin else None, samples=per_round)
            if "resolved" in result:
                # Goes into the identity of this round's captures.
                current["resolved"] = "\t".join(f"{k}={v}" for k, v in result["resolved"].items())
        elif (kind == "control" and current and len(f) == 3 and int(f[1]) == current["index"]
              and not current["arms"] and "warmup" not in current and "baseline" not in current and DIGEST.fullmatch(f[2])):
            # The round measures against a program named by its plan, not the engine's own.
            current["baseline"] = f[2]
        elif (kind == "walk" and current and len(f) > 1 and int(f[1]) == current["index"] and not current["arms"]
              and current["phase"].startswith("replay-") and "replay" not in current):
            # What every arm of this replay reads and generates, and which blocks a candidate covers.
            from . import plans
            if len(f) == 6:
                raise ValueError("this replay ran on an older runner, in tiles of 1,024. Run it again with the current one")
            if len(f) != 8:
                raise ValueError("invalid replay plan")
            blocks, block, generate, window = map(int, f[2:6])
            if (block != plans.BLOCK or blocks < 1 or blocks * block != current["rows"] or current["prefix"]
                    or not 0 <= generate <= 512 or window not in (0, plans.WINDOW)
                    or blocks * block > min(result["input"]["tokens"], result["input"]["context"])):
                raise ValueError("invalid replay plan")
            spans, again = plans.windows(blocks, window), plans.repeats(blocks, window)
            if [f[6], f[7]] != [plans.stretches(spans), plans.stretches(again)]:
                raise ValueError("the runner and this client disagree on the windows of a replay")
            current["replay"] = dict(blocks=blocks, block=block, generate=generate, window=window, spans=spans, repeats=again)
        elif kind == "progress" and current and len(f) == 5 and int(f[1]) == current["index"] and "replay" in current:
            # Where a running replay is. The arm's own lines follow when it has ended.
            continue
        elif (kind == "depth" and current and len(f) == 8 and int(f[1]) == current["index"] and "replay" in current
              and replayed is None):
            # Speed of one arm over one stretch of blocks: between two context depths, or one window.
            values = list(map(int, f[3:]))
            if min(values) < 0 or values[0] >= values[1] or (depths and depths[0]["id"] != f[2]):
                raise ValueError("invalid replay speed evidence")
            depths.append(dict(zip(("first", "end", "wide_ns", "steps", "step_ns"), values), id=f[2]))
        elif (kind == "replay" and current and len(f) == 17 and int(f[1]) == current["index"] and "replay" in current
              and replayed is None):
            replayed = f
        elif (kind == "near" and current and len(f) == 8 and int(f[1]) == current["index"] and replayed is not None
              and near is None and f[2] == replayed[2]):
            # How far the rows that are not bit-equal are from the control's.
            near = (int(f[3]), *map(float, f[4:]))
        elif (kind == "readout" and current and len(f) == 4 and int(f[1]) == current["index"] and readout is None):
            # Time spent fetching every score for the exactness check, outside the timed step.
            times = [] if f[3] in ("", "-") else list(map(int, f[3].split(",")))
            if any(t < 0 for t in times):
                raise ValueError("invalid readout times")
            readout = (f[2], times)
        elif (kind == "skipped" and current and len(f) == 4 and int(f[1]) == current["index"]
              and len(current["arms"]) <= 1 and "skipped" not in result):
            # The runner judged from the round's own control that it would not end inside the lease.
            result["skipped"] = dict(round=current["index"], need_s=int(f[2]), left_s=int(f[3]))
            if current["arms"] and "replay" in current["arms"][0]:
                # The control's fill is a measurement of its own, by depth.
                result["skipped"].update(control=current["arms"][0]["replay"], replay=current["replay"],
                                         candidates=current["count"])
            current = None
            pending, workers, order, reason, readout, replayed, near, depths = {}, [], None, None, None, None, None, []
        elif kind == "warmup" and current and int(f[1]) == current["index"]:
            _, _, elapsed, signature, *warm = f
            if current["arms"] or "warmup" in current or workers or int(elapsed)<=0 or not DIGEST.fullmatch(signature):
                raise ValueError("bad warm-up evidence")
            durations = list(map(int,warm[0].split(","))) if warm else []
            if len(warm)>1 or (warm and (len(durations) not in ((6,9) if current["index"]==1 else (1,)) or min(durations)<=0)):
                raise ValueError("bad warm-up sample count")
            current["warmup"]=dict(elapsed_us=int(elapsed),signature=signature,ns=durations)
        elif kind == "worker" and current and int(f[1]) == current["index"] and "cards" in result:
            workers.append(worker(result, f, len(workers), last, current["samples"]))
        elif kind == "reason" and current and int(f[1]) == current["index"] and len(f) == 4 and reason is None:
            reason = (f[2], f[3][:400])
        elif kind == "order" and current and int(f[1]) == current["index"]:
            _, _, name, matched, total, pin = f
            if order or not DIGEST.fullmatch(pin) or not 0 <= int(matched) <= int(total) or int(total) == 0:
                raise ValueError("bad order proof")
            order = dict(id=name, matched=int(matched), total=int(total), pin=pin)
        elif kind == "kernel" and current and int(f[1]) == current["index"]:
            _, _, name, target, count, pin = f
            if int(count) <= 0 or not DIGEST.fullmatch(pin) or target in pending:
                raise ValueError("bad kernel proof")
            pending[target] = dict(id=name, binds=int(count), pin=pin)
        elif kind == "arm" and current and int(f[1]) == current["index"]:
            data = arm(f, current["samples"])
            if "cards" in result:
                last = check_workers(result, data, workers)
                workers = []
            if reason and (reason[0] != data["id"] or data["status"] == "ok"):
                raise ValueError("a refusal reason does not match its candidate")
            if reason:
                data["reason"], reason = reason[1], None
            if readout:
                if readout[0] != data["id"] or len(readout[1]) != len(data["ns"]):
                    raise ValueError("readout times do not match their arm")
                data["readout_ns"], readout = readout[1], None
            if "replay" in current:
                if ((replayed is None) != (data["status"] == "refused") or (replayed is None) != (near is None)
                        or (depths and depths[0]["id"] != data["id"])):
                    raise ValueError("replay evidence does not match its arm")
                if replayed:
                    steps = [{k: v for k, v in d.items() if k != "id"} for d in depths]
                    done = len(current["arms"])
                    # With windows the control replays them once before the first candidate. Older runners did not.
                    if done == 1 and current["replay"]["window"] and data["id"] == current["arms"][0]["id"]:
                        part, current["twin"] = "twin", True
                    else:
                        done -= 1 if current.get("twin") else 0
                        part = "record" if done == 0 else "candidate" if done % 2 else "anchor"
                    data["replay"] = replay_arm(replayed, near, current["replay"], data, steps, part)
                replayed, near, depths = None, None, []
            elif replayed or near or depths:
                raise ValueError("replay evidence outside a replay")
            if any(k["id"] != data["id"] for k in pending.values()) or sum(k["binds"] for k in pending.values()) != data["binds"]:
                raise ValueError("missing or mismatched kernel evidence")
            if order and (order["id"] != data["id"] or (data["status"] == "ok" and order["matched"] != order["total"])):
                raise ValueError("incomplete order evidence")
            data["orders"], order = order, None
            data["kernels"], pending = pending, {}
            current["arms"].append(data)
        elif kind == "complete" and current and int(f[1]) == current["index"]:
            if pending or order or workers or reason or readout or replayed or near or depths:
                raise ValueError("unmatched kernel evidence")
            if len(f) > 2:
                # Wall time of the whole round, for judging what fits a lease.
                current["elapsed_us"] = int(f[2])
            if current["phase"].startswith("replay-"):
                if "replay" not in current:
                    raise ValueError("a replay round without its plan")
                evaluate_replay(current)
            else:
                evaluate(current)
            result["rounds"].append(current)
            current = None
        elif kind == "waiting" and current is None and "pid" in result:
            continue
        elif kind == "closed" and "pid" in result and current is None:
            closed = True
        else:
            raise ValueError(f"unexpected Rapid event {kind!r}. Check for a second model load or a failed control")
    if interim and not closed and result["rounds"]:
        result["interim"] = True
        result["ok"] = False
        return result
    skipped = result.get("skipped")
    if skipped and closed and not result["rounds"] and not skipped.get("control"):
        raise ValueError(f"round {skipped['round']} did not fit the lease: it needed about {skipped['need_s']} s and "
                         f"{skipped['left_s']} s were left. Nothing was measured. Run it again with more --minutes, fewer candidates or fewer samples")
    # A runner that a stop or an error cut short never finished its session, whatever it printed behind that.
    cut = result.get("closing") in ("stop", "error")
    complete = closed and not cut and (result["rounds"] or skipped) and (len(result["rounds"]) >= result["input"]["initial_rounds"] or skipped)
    if not complete:
        if not partial or not result["rounds"]:
            if cut and not result["rounds"]:
                raise ValueError("session stopped before any round finished. Start a new run when ready")
            raise ValueError("incomplete session. Need input, one model load, all controls, all rounds and a clean close")
        # Each kept round ended with its own exact control. The session as a whole did not.
        result["partial"] = True
        if current is not None:
            result["stopped_in_round"] = current["index"]
    if expected is not None:
        verify(result, expected)
    # A session whose only replay left nothing but the control's fill has no result.
    result["ok"] = (not result.get("partial") and not result.get("not_run") and bool(result["rounds"])
                    and all(b["verdict"] not in REJECTED for b in result["rounds"]))
    return result


def verify(result, expected):
    """Tie observations to exactly the plan shipped by the queue owner."""
    if "cards" in result:
        f = (expected/"session").read_text().split()
        if (len(f)!=8 or f[0]!="rapid2" or int(f[7])!=result["cards"] or int(f[1])!=result["input"]["initial_rounds"]
                or int(f[2])!=result["input"]["samples"] or int(f[5])!=result["input"]["context"]):
            raise ValueError("session group or settings differ from the submitted plan")
    batches = sorted(expected.glob("round-*/plan"))
    if len(batches) < len(result["rounds"]):
        raise ValueError("more rounds ran than this folder holds plans for. Collect the session again before using it")
    if len(batches) > len(result["rounds"]):
        # Submitted, never executed. The rounds that did run keep their own evidence.
        result["not_run"] = [path.parent.name for path in batches[len(result["rounds"]):]]
    for path, batch in zip(batches, result["rounds"]):
        if batch["plan"] and hashlib.sha384(path.read_bytes()).hexdigest() != batch["plan"]:
            raise ValueError("worker manifest differs from the submitted plan")
        wanted = path.with_name("samples")
        if wanted.is_file() and "samples" in batch and int(wanted.read_text()) != batch["samples"]:
            # An older pinned runner ignores the per-round count and uses the session's.
            batch["samples_requested"] = int(wanted.read_text())
        by_id = {x["id"]:x for x in batch["ranking"]}
        records = [line.split("\t") for line in path.read_text().splitlines()]
        served = path.with_name("baseline")
        if served.is_file() != ("baseline" in batch) or (served.is_file() and hashlib.sha384(served.read_bytes()).hexdigest() != batch["baseline"]):
            raise ValueError("the control that ran is not the one this plan names. An older runner ignores a baseline: "
                             "use the installed engine, or plan without --baseline")
        if served.is_file():
            batch["control"] = served.read_text().strip()
        # Lines of an older client name every switch. Their control without a baseline has all of them off.
        named = records[0][6] != "-"
        if named and not served.is_file() and not result.get("scope"):
            batch["switches_off"] = True
        chained_control = not named or (served.is_file() and batch["control"].split("\t")[5] == "1")
        if (batch["phase"] == "prefill" and "cards" in result and not result.get("scope") and batch["rows"] >= 64
                and not chained_control):
            # This control has chaining off. A site that chains expert work in prefill
            # needs the plain chained program as its second yardstick.
            plain = [str(min(batch["rows"], 1024)), "1", "0", "0", "0,0,0,0,0,0", "-", "-", "-"]
            batch["chained"] = next((r[0] for r in records if r[4:] == plain), "")
        if "replay" in batch and any(len(r) != 13 or r[12] != "%(generate)d:%(window)d" % batch["replay"] for r in records):
            raise ValueError("the replay that ran is not the one this plan names")
        # (a replay with windows has the control's own pass through them in front of its first candidate)
        for record, observed in zip(records, batch["arms"][2 if batch.get("twin") else 1::2], strict=True):
            want = dict(zip(record[9].split(","), record[10].split(","), strict=True)) if record[10] != "-" else {}
            if (record[11] if len(record)>11 else "-") != (observed["orders"] or {}).get("pin","-"):
                raise ValueError("wrong scheduler was executed")
            got = {k: v["pin"] for k, v in observed["kernels"].items()}
            if observed["status"] == "unused-kernel":
                missing = sorted(want.keys() - got.keys())
                observed["unconfirmed"] = by_id[observed["id"]]["unconfirmed"] = missing
            if (record[:4] != [observed["id"], batch["phase"], str(batch["prefix"]), str(batch["rows"])]
                    or (got != want and observed["status"] == "ok")
                    or any(pin!=want.get(name) for name,pin in got.items())):
                raise ValueError("program or workload does not match the submitted plan")


def client_digest():
    root=Path(__file__).resolve().parents[1]
    digest=hashlib.sha256()
    for path in [root/"rapid", *sorted((root/"rapid_lib").glob("*.py"))]:
        digest.update(path.name.encode()+b"\0"+path.read_bytes())
    return digest.hexdigest()


# NemoChonk on one card: the engine serves such a load from its wide command area. The runner does not.
WIDE_AREA = ("THE CONTROL IS NOT THE PROGRAM THE ENGINE SERVES BY ITSELF. For one lane on one card with these formats and this context the "
             "engine reads prompts in wider tiles from its wide command area. Rapid ran the common command area with tiles of 1,024 rows: "
             "the engine with GAUDIUM_NEMO_WIDE_COMMANDS=0. A lead here is a lead over that program only.")

# Four-card Flash: Rapid omits the MTP block and runs trunk-only in the 128 MiB common area,
# whereas served four-card Flash always stages MTP on the last rank and chooses its command area at load time.
FLASH_MTP_WIDE_AREA = (
    "RAPID OMITTED THE MTP BLOCK AND RAN TRUNK-ONLY IN THE 128 MIB COMMON COMMAND AREA (1,024-ROW TILES). "
    "Served four-card Flash always keeps the MTP block resident on the last rank (different last-rank memory and placement inputs): "
    "a load with MTP disabled (--draft-model <id>=off) chooses the 128 MiB common area (1,024-row tiles) at load time, whereas "
    "an eligible one-lane load with active built-in MTP and --draft-head fp8 chooses the 224 MiB wide command area at load time "
    "(selecting 1,024-row tiles for unread lengths <=65,536 and 4,096-row tiles above 65,536 within that area; a K=0 request on "
    "that active-MTP load uses the very same plan as K=3, and GAUDIUM_NEMO_WIDE_COMMANDS=0 keeps the common area)."
)


def attach_receipt(result, folder):
    """Reconcile the saved queue result and the worker log when both are present."""
    if not (folder/"meta.json").is_file():
        return
    kept = folder/"partial.json"
    if not result.get("partial") and kept.is_file() and not (folder/"result.json").is_file():
        # The runner closed, the queue's own record did not pass. Same standing as a stopped session.
        result["partial"] = result["unverified"] = True
        result["ok"] = False
    if result.get("partial"):
        # No final receipt exists. Say what the queue log shows about the card.
        if kept.is_file():
            result.setdefault("why", json.loads(kept.read_text()).get("why"))
        log = (folder/"queue.log").read_text() if (folder/"queue.log").is_file() else ""
        result["health"] = ("passed" if "Rapid health passed" in log else "failed" if "Rapid health FAILED" in log
                            else "not checked")
        meta = json.loads((folder/"meta.json").read_text())
        result.update(tag=meta.get("tag"), engine=meta.get("engine"), settings=meta.get("settings", {}))
        return
    if not (folder/"result.json").is_file():
        raise ValueError(f"missing final queue and health result. Check {folder/'queue.log'} before using timings")
    saved = json.loads((folder/"result.json").read_text())
    meta = json.loads((folder/"meta.json").read_text())
    live = json.loads((folder/"out/live.json").read_text())
    stamp = (folder/"out/stamp").read_text().strip()
    log = (folder/"queue.log").read_text()
    if (not stamp or f"Rapid stamp {stamp}" not in log or "Rapid clean grant" not in log or "LIVE_MISSING" in log
            or saved.get("stamp") != stamp or live.get("stamp") != stamp or saved.get("profile") != live
            or saved.get("engine") != meta.get("engine") or saved.get("tag") != meta.get("tag")
            or live.get("source") != "engine" or live.get("owner") != meta.get("owner") or live.get("pid") != result["pid"]
            or any(saved.get(k) != result.get(k) for k in ("input","memory","pid","load_us","uploaded","budgets","stages","cards","blocks"))
            or [r["arms"] for r in saved["rounds"]] != [r["arms"] for r in result["rounds"]] and "cards" in result):
        raise ValueError("saved queue, worker or health evidence differs from the log. Discard this result")
    if "cards" in result:
        workers=live["workers"]
        ids={(w["pid"],w["pci"]) for w in workers}
        if (len(workers)!=result["cards"] or ids!={(s["pid"],s["pci"]) for s in result["stages"]}
                or any(not w["phases"].get("loading") or not ({"prefill","decode"} & w["phases"].keys()) for w in workers)):
            raise ValueError("missing dashboard evidence for one or more cards")
    for key in ("tag","stamp","engine","profile","model","settings"):
        if key in saved:
            result[key]=saved[key]
    result["queue_verified"]=True
    if "client_sha256" in meta:
        result["client_changed"] = meta["client_sha256"] != client_digest()
        result["client_then"] = meta["client_sha256"]
        result["rescored"] = [(now["index"], then.get("verdict"), now.get("verdict"))
                              for then, now in zip(saved["rounds"], result["rounds"]) if then.get("verdict") != now.get("verdict")]


def change(pct):
    return f"{pct:.2f}% saved" if pct>=0 else f"{-pct:.2f}% slower"


def next_step(result):
    """One closing line that matches what the screen found."""
    if any("replay" in b for b in result["rounds"]):
        return "Replay complete. " + replay_summary(result)
    verdicts = [b["verdict"] for b in result["rounds"]]
    prompt = result.get("settings",{}).get("prompt")
    retry = {"a":"with --prompt b","b":"with --prompt a"}.get(prompt,"on a different prompt")
    if any(v in ("SCREEN LEADER","SHORTLIST") for v in verdicts):
        settings = result.get("settings", {})
        model = settings.get("model") or "nano"
        lead_rounds = [b for b in result["rounds"] if b["verdict"] in ("SCREEN LEADER", "SHORTLIST")]
        lead_names = ", ".join(
            f"round {b['index']} ({b['phase']}): {', '.join(b.get('shortlist') or ([b['winner']] if b.get('winner') else []))}"
            for b in lead_rounds
        )
        phase = lead_rounds[0]["phase"] if lead_rounds else "prefill"
        return (
            f"Screen complete. Repeat the contenders in reverse order {retry}, then qualify end to end.\n"
            f"Next steps to main for {lead_names}:\n"
            f"  1. Confirm twice with a fresh control in reversed order (`--repeat 2 {retry if retry.startswith('with ') else ''}`).\n"
            f"  2. Run a long-context screen (`tools/rapid run {phase} --model {model} --replay max`) where applicable.\n"
            "  3. Put the winning kernel/schedule change in a clean worktree, update `.text` pins and `kernels/tpc/direct_sources.txt` "
            "(never lay live `.o` objects over `--kernels` of a finished release), and build a staged binary (`g2r stage <worktree> --quick`).\n"
            "  4. Verify full-model token equality in every format that loads it (FP8 and BF16, without and with drafts), then open an issue and draft PR.\n"
            "  5. Run the full-model `AGENTS.md` §5 ladder (8K, 32K, 64K, 128K, 250K, and model max) in both orders.\n"
            "  6. Run the host and native suite, obtain review, and merge."
        )
    if any(b.get("compute_leads") for b in result["rounds"]):
        return ("Screen complete. No elapsed lead. Repeat the compute leads with more samples "
                "(next ID PHASE --variants FILE --samples 9) before spending more on them.")
    if all(v == "UNSTABLE" for v in verdicts):
        return "Screen complete. Every control pair drifted. Repeat with more samples or on a quieter host."
    return "Screen complete. No candidate beat the control. Keep the control."


def describe_control(line):
    """Plain words for a control line, for plans and reports."""
    f = line.split("\t")
    words = [f"{f[4]}-row tiles" if f[1] == "prefill" else ""]
    words += [name for name, on in zip(("chain", "merge", "time order"), f[5:8]) if on == "1"]
    if f[6] == "-":
        words += [name for name, on in (("no chain", f[5]), ("listed order", f[7])) if on == "0"]
    if len(f) > 12:
        words.append(f"{f[12]} tile(s) in flight")
    if f[6] == "-" and "-" in (f[5], f[7]):
        words.append("the rest as the engine resolved it")
    return ", ".join(w for w in words if w)


def control_note(result, batch):
    """Which program a round measured against. None when an old log does not say."""
    if batch.get("control"):
        return f"Control as served: {describe_control(batch['control'])} (baseline given)."
    if batch.get("baseline"):
        return "Control as served: named by the plan, which is not here (baseline given)."
    if batch.get("switches_off"):
        return "Control: without chain or time order, as the plan of an older client means it."
    # A replay can carry the load's format marker without a separate settings record.
    served_mode = result.get("formats", {}).get("served")
    if served_mode == "flash-mtp-wide-tiles":
        return ("The Rapid control omits MTP and uses the 128 MiB common area. "
                "Four-card serving keeps MTP resident even at K=0. "
                "Within the wide area chosen at load time, the tile width changes "
                "from 1,024 to 4,096 rows above 65,536 unread tokens.")
    if result.get("resolved"):
        # (a NemoChonk load the engine would serve from its wide command area runs here in the common one)
        if served_mode == "wide-tiles":
            return "Control: the engine's program in the common command area, not the one it serves by itself (see above)."
        return "Control: the engine's own program."
    return None


def replay_summary(result):
    """What the replays of a session leave an agent with, and what they do not."""
    replays = [b for b in result["rounds"] if "replay" in b]

    def is_quick(b):
        return bool(b["replay"]["window"] and b["candidate_blocks"] < b["replay"]["blocks"])

    def named(pick, subset=None):
        found = []
        for b in (replays if subset is None else subset):
            ids = [r["id"] for r in b["ranking"] if pick(r)]
            if ids:
                found.append(f"{b['phase'].removeprefix('replay-')} round {b['index']}: {', '.join(ids)}")
        return "; ".join(found)

    quick_rounds = [b for b in replays if is_quick(b)]
    full_rounds = [b for b in replays if not is_quick(b)]
    if quick_rounds and full_rounds:
        parts = []
        exact_full = named(lambda r: r["status"] == "ok", full_rounds)
        exact_quick = named(lambda r: r["status"] == "ok", quick_rounds)
        if exact_full:
            parts.append(f"Exact against the control: {exact_full}.")
        if exact_quick:
            parts.append(f"Exact against the control in the windows: {exact_quick}.")
        text = " ".join(parts) or "Exact against the control: none."
    else:
        quick = bool(quick_rounds)
        text = f"Exact against the control{' in the windows' if quick else ''}: {named(lambda r: r['status'] == 'ok') or 'none'}."
    changed = named(lambda r: r["status"] in ("same-tokens", "wrong-tokens") and r.get("new_arithmetic"))
    if changed:
        text += f" Not exact, new arithmetic: {changed}. Their figures are a first screen. The quality suite decides (AGENTS.md §5)."
    timed = " The timed rounds above stand as they are." if len(replays) < len(result["rounds"]) else ""
    return (f"{text} This is not a generation result and it names no winner: a timed screen ranks candidates. For a contender "
            f"of a timed screen the next step is to generate from scratch with it, without drafts and with them, at the "
            f"ladder lengths (AGENTS.md §5). Without a contender, keep the control.{timed}")


def closeness(got):
    """How far a replay that is not exact is from the control's, in plain figures."""
    checked = got["checked"]
    text = (f"Same token at {100 * (checked - got['wrong']) / checked:.2f}% of {checked:,} checked positions. Scores differ at "
            f"{got['differ']:,} of them. KL from the control at least {got['apart'] / checked:.3g} nats a position on average, "
            f"{got['furthest']:.3g} at the worst (over the control's 32 likeliest tokens).")
    if got["places"]:
        ratio = math.exp((got["loss"] - got["control_loss"]) / got["places"])
        text += f" Perplexity ratio on the text's own next token {ratio:.4f}, at {got['places']:,} places only."
    return text


def stretch(segment, plan):
    """The positions of one stretch of blocks."""
    return f"{segment['first'] * plan['block']:,}-{segment['end'] * plan['block']:,}"


def by_depth(depths, plan, paired=None):
    """Read speed and decode time of every stretch of a replay, shallowest first."""
    base = {(d["first"], d["end"]): d for d in (paired or ())}
    parts = []
    for d in sorted(depths, key=lambda d: d["first"]):
        text = f"{stretch(d, plan)}: {segment_speed(d, plan)}"
        if (d["first"], d["end"]) in base:
            text += f" (control {segment_speed(base[d['first'], d['end']], plan)})"
        parts.append(text)
    return "   ".join(parts)


def display_replay(result, b):
    """One replay round: what was read, what was generated, and where a candidate left the control."""
    plan, control = b["replay"], b["arms"][0]
    own = control["replay"]
    kind = b["phase"].removeprefix("replay-")
    quick = bool(plan["window"]) and b["candidate_blocks"] < plan["blocks"]
    ran = b["distinct"] + len(b.get("not_exact", []))
    print(f"Round {b['index']}  replay, {kind} candidates  {b['verdict']}  {b['count']} submitted, {ran} distinct program(s) replayed")
    print(f"  The control filled {own['positions']:,} positions in {plan['blocks']:,} blocks of 4,096. Read {own['read']:,} tokens wide. "
          f"Generated {own['generated']:,} one step at a time ({plan['generate']} at the end of every block): "
          f"{100 * own['generated'] / own['positions']:.2f}%.")
    print(f"  The engine's choice and a digest of every score were kept at {own['checked']:,} positions: after the rows read "
          "in each block and after every generated token.")
    if quick:
        spans = ", ".join(stretch(dict(first=a, end=z), plan) for a, z in plan["spans"])
        print(f"  Each candidate replayed {b['candidate_blocks']} of the {plan['blocks']:,} blocks ({spans}), deepest first, "
              f"generated {b['candidate_blocks'] * plan['generate']:,} tokens there, each fed the control's token, "
              f"and was compared at {b['candidate_checked']:,} positions. {WINDOW_LIMITS}")
    elif plan["window"]:
        print("  Quick mode, and at this length the windows cover every block: each candidate replayed all of them.")
    else:
        print(f"  Each candidate filled the whole context, generated {own['generated']:,} tokens, each fed the control's token, "
              f"and was compared at {own['checked']:,} positions.")
    print(f"  {REPLAY_LIMITS}")
    against = control_note(result, b)
    read, step = replay_speed(own)
    said = ""
    if own["places"]:
        after = (f"after {plan['generate']} tokens of its own in each block, so a low count is normal" if plan["generate"]
                 else "behind pure text")
        said = (f" Where the text goes on behind a block its choice was the text's token at {own['agree']:,} of "
                f"{own['places']:,} places ({after}; no quality figure).")
    print(f"  {against or 'Control: the engine.'} It read {read:,.0f} tokens/s"
          + (f" and generated at {step:.3f} ms per token." if step is not None else ".") + said)
    if b.get("against_record"):
        display_record_pair(b["against_record"], indent="  ")
    took = f" The round took {b['elapsed_us']/1e6:.0f} s." if b.get("elapsed_us") else ""
    again = "the windows" if plan["window"] else f"the first {plan['repeats'][0][1]} block(s)"
    if b.get("twin_replay"):
        print("  Before the candidates the control replayed the windows once in a candidate's order, with the same answer. "
              "A candidate with the programs of this pass is the control and is not counted.")
    print(f"  After each candidate the control repeated {again} with the same answer.{took}")
    if b["verdict"] == "DUPLICATES":
        print("  Every candidate compiled to the control's program or to one already replayed. Try different ideas.")
    if b["verdict"] == "REPLAY NOT EXACT":
        print("  NOT EXACT is neither a fault nor a pass. A replaced kernel computes differently, and the figures on its row "
              "say how far it is from the control on this text. Run the quality suite before any claim (AGENTS.md §5).")
    if len(own["depths"]) > 1:
        print("  Control by context depth   " + by_depth(own["depths"], plan))
    if plan["window"] and any(r["status"] == "ok" for r in b["ranking"]):
        print("  Quick mode prints no candidate speed. A candidate replays the windows deepest first and the first window of "
              "every arm includes its cold start, so its timing is no comparison (it is kept in result.json). "
              "Rank candidates with a timed screen.")
    # Where a candidate's programs do not all fit beside the load's own they take turns on the card.
    turns = "took-turns" in result.get("notes", {})
    if turns and not plan["window"] and any(r["status"] == "ok" for r in b["ranking"]):
        print("  No candidate speed here. On this load the programs of a candidate did not all fit on the card beside the load's own, "
              "so they took turns there, and a candidate's time includes preparing them again. Rank candidates with a timed screen.")
    for row in b["ranking"]:
        got = row.get("replay")
        if row["status"] == "ok":
            fast, slow = replay_speed(got)
            if plan["window"] or turns:
                # A candidate runs the windows deepest first and the control's repeat shallowest first, and the
                # first window of an arm pays for its cold start. The two are no pair for a speed.
                stats = f"exact at {b['candidate_checked']:,} positions"
            else:
                base, pace = replay_speed(row["paired"])
                stats = f"exact  read {fast:,.0f} tokens/s ({change(100 * (fast - base) / fast)})"
                if slow is not None:
                    stats += f"  {slow:.3f} ms per generated token ({change(100 * (pace - slow) / pace)})"
                stats += "  against the control's fill, one replay each, speeds are indicative"
        elif row["status"] in ("wrong-tokens", "same-tokens") and row.get("new_arithmetic"):
            stats = "NOT EXACT, new arithmetic.  " + closeness(got)
        elif row["status"] == "wrong-tokens":
            miss = got["first"]
            stats = (f"DIVERGED at position {miss['position']:,}: the control chose token {miss['control']}, it chose {miss['got']}. "
                     f"This candidate only reorders work, so this is a fault.  " + closeness(got))
        elif row["status"] == "same-tokens":
            stats = ("same tokens, scores not bit-equal. This candidate only reorders work, so this is a fault.  " + closeness(got))
        elif row["status"].startswith("duplicate-"):
            twin = row["status"].removeprefix("duplicate-")
            stats = f"same program as {'the control' if twin == 'control' else twin}. Its replay proves nothing new"
        else:
            stats = row["status"]
        if row.get("reason"):
            stats += "  " + row["reason"]
        print(f"  {row['id']:<26} {stats}")
        if row.get("orders"):
            order = row["orders"]
            print(f"    Custom order matched {order['matched']}/{order['total']} graph shapes. Moved {row['moved']:,} operations.")
        if row.get("kernels"):
            print("    Replacements bound  " + "  ".join(f"{k} × {v['binds']}" for k, v in row["kernels"].items()))
        if row["status"] == "ok" and len(got["depths"]) > 1 and not plan["window"] and not turns:
            print("    By context depth   " + by_depth(got["depths"], plan, row["paired"]["depths"]))


def segment_speed(segment, plan):
    """Read speed and decode time of one stretch of a replay."""
    blocks = segment["end"] - segment["first"]
    text = f"{blocks * (plan['block'] - plan['generate']) / segment['wide_ns'] * 1e9:,.0f} tok/s"
    if segment["steps"]:
        text += f", {segment['step_ns'] / segment['steps'] / 1e6:.2f} ms/token"
    return text


def display(result):
    notes = result.get("notes", {})
    if result.get("scope"):
        timer = {"serving-step": "The timer covers the step as served. Reading every score for the check is outside it.",
                 "with-scores": "Serving reads every score in its step, so the timer includes that readout.",
                 None: "Elapsed forward time includes the read of every score (an older runner). Do not compare these timings with newer sessions."}.get(notes.get("timer"), f"Timer: {notes.get('timer')}.")
        print(f"Exact final logits only. {timer} Counts describe the programs a replay submitted.")
        if notes.get("control") == "serving":
            print("The control is the program serving runs for this request, from the same builder.")
        elif notes.get("control"):
            print(f"THE CONTROL IS NOT THE SERVED PROGRAM: {notes['control']}. A lead here is not a lead over serving.")
    else:
        # A replay has no separate readout line: its timer never covers one.
        timed = [a for b in result.get("rounds", ()) if "replay" not in b for a in b["arms"] if a.get("ns")]
        if timed and not any("readout_ns" in a for a in timed):
            print("The timer of this session includes the read of every score (an older runner). Do not compare its timings with newer sessions.")
    if result.get("interim"):
        print("Interim results only. Grant and final health checks are still pending.")
    elif result.get("partial"):
        why = {"idle":"the idle window ended","finish":"finish was requested","done":"its planned rounds ended",
               "stop":"a stop, yield or the lease end","error":"a runner error",
               "lease":"the next batch did not fit the lease"}.get(result.get("closing"),"an unrecorded stop")
        cut = f" during round {result['stopped_in_round']}" if result.get("stopped_in_round") else ""
        drained = "The runner reported a clean drain." if result.get("drained") else "No drain record from the runner."
        if result.get("unverified"):
            print("UNVERIFIED SESSION. The runner finished its rounds, but the queue, live or health record did not pass.")
        else:
            print(f"PARTIAL SESSION. The runner ended without a clean close ({why}{cut}). {drained}")
        if result.get("why"):
            print(f"Reason: {result['why']}.")
        print(f"Card health after the run: {result.get('health','not known')}. The rounds below each ended with an exact control. "
              "Use them for diagnosis and repeat a contender before relying on it.")
    else:
        print(f"One model load in {result['load_us']/1e6:.2f}s. Process {result['pid']} drained and closed.")
        if result.get("queue_verified"):
            print(f"Queue and engine records matched for {result['tag']}.")
        elif not result.get("profile"):
            print("Runner log only. Check the queue and device health records before using these timings.")
    if result.get("client_changed"):
        moved = "; ".join(f"round {i} was {then or 'not scored'}, is {now}" for i, then, now in result.get("rescored", []))
        print(f"Rapid changed since this run (client {result.get('client_then', '')[:12]} then, {client_digest()[:12]} now). "
              "This report applies the current scoring rules to the original measurements. "
              + (f"Verdicts that changed: {moved}." if moved else "Every verdict is the same as when it ran."))
    if result.get("settings",{}).get("model") == "qwen4":
        table = {"ram":"The lookup table was in RAM.", None:"This runner timed the lookup table from storage. Speeds are not comparable with serving."}
        print("Qwen4 runs the serving block verifier without a drafter. " + table.get(notes.get("qwen4-table"), f"Lookup table: {notes.get('qwen4-table')}."))
    if "spare-programs" in notes:
        pages = notes["spare-programs"]
        if pages.lstrip("+-").isdigit():
            pages = f"{abs(int(pages)):,} {'fewer' if int(pages) < 0 else 'more'}"
        print(f"Spare programs: this load fills its command memory with spare programs, and the programs of a candidate took "
              f"another number of command pages than the control's ({pages} for the last such candidate). "
              "Every candidate was built with the control's spare programs, so the same programs are compared. "
              "A served build of that order can make a few other spare programs.")
    for key, value in sorted(notes.items()):
        if key not in ("qwen4-table", "timer", "control", "took-turns", "spare-programs"):
            print(f"Note {key}: {value}")
    if any("replay" in b for b in result["rounds"]):
        print(f"Text {result['input']['tokens']:,} tokens, of which a replay reads the positions it fills. "
              f"Context limit of this load {result['input']['context']:,} tokens.")
    else:
        print(f"Prompt {result['input']['tokens']} tokens. Context limit {result['input']['context']} tokens.")
    if result.get("formats"):
        print("Formats of this load, as the engine resolved them: " + ", ".join(f"{k} {v}" for k, v in result["formats"].items()
                                                                               if v not in ("0", "") and k != "served") + ".")
        if result["formats"].get("served") == "wide-tiles":
            print(WIDE_AREA)
        elif result["formats"].get("served") == "flash-mtp-wide-tiles":
            print(FLASH_MTP_WIDE_AREA)
    if result.get("resolved"):
        print("Engine settings: " + ", ".join(f"{k}={v}" for k, v in result["resolved"].items()))
    m = result["memory"]
    if "cards" in result:
        ranks = result["cards"]
        print(f"{ranks} verified {'worker' if ranks == 1 else 'workers'}, {result['blocks']} blocks."
              + (" Memory shown for the card with least space left." if ranks > 1 else ""))
    print(f"HBM {m['base']/2**30:.2f} GiB planned, {m['extra']/2**20:.0f} MiB extra scratch, "
          f"{m['spare']/2**30:.2f} GiB left in the usable budget.")
    if result.get("cards",1)>1:
        print("Rank sums add time on each card. Work can overlap, so compare elapsed time for speed.")
    seen = {}
    for b in result["rounds"]:
        if "replay" in b:
            display_replay(result, b)
            continue
        names = ", ".join(b.get("shortlist",[])) or b["winner"] or ""
        print(f"Round {b['index']}  {b['phase']} {b['rows']} rows after {b['prefix']} tokens  "
              f"{b['verdict']} {names}")
        asked = f" The plan asked for {b['samples_requested']}; this runner uses the session's count." if b.get("samples_requested") else ""
        took = f" The round took {b['elapsed_us']/1e6:.0f} s." if b.get("elapsed_us") else ""
        print(f"{b['distinct']}/{b['count']} distinct exact variants. Typical control {b['control_ns']/1e6:.3f} ms. "
              f"{b.get('samples', result['input']['samples'])} samples per arm.{asked}{took}")
        against = control_note(result, b)
        if against:
            print(f"  {against} Savings are against this program.")
        fetched = [t for a in b["arms"][::2] for t in a.get("readout_ns", ())]
        if fetched:
            print(f"  Reading every score for the check took {median(fetched)/1e6:.3f} ms per sample and is outside the timer.")
        if b["verdict"] == "DUPLICATES":
            print("  Every candidate compiled to a program already measured. Nothing was timed. Try different ideas.")
        if b.get("unstable"):
            print(f"  {b['unstable']} exact trial(s) had unstable controls. Repeat before comparing speeds.")
        if b.get("compute_leads"):
            print("  Compute lead (stable worker compute fell, elapsed time did not confirm): " + ", ".join(b["compute_leads"]))
        chained = next((r for r in b["ranking"] if r["id"] == b.get("chained") and r["status"] == "ok"), None)
        if chained:
            others = [r for r in b["ranking"] if r["status"] == "ok" and r is not chained][:6]
            print(f"  Against {chained['id']} alone ({chained['median_ns']/1e6:.3f} ms, same round, not interleaved, indicative): "
                  + ", ".join(f"{r['id']} {change(100*(chained['median_ns']-r['median_ns'])/chained['median_ns'])}" for r in others))
        elif b.get("chained") == "" and not seen.get("chain hint"):
            seen["chain hint"] = True
            print('  No plain chained candidate here. Where serving chains expert work in prefill, add {"id":"chain","chain":true} '
                  "and read savings against it too.")
        if b.get("warmup"):
            print(f"Unscored warm-up and capture {b['warmup']['elapsed_us']/1e6:.2f}s.")
        controls = b["arms"][::2]
        timed = [a for a in controls if a.get("workers") and a["workers"][0]["compute_ns"]]
        if result.get("cards",1)>1:
            per_card = [median(t for a in controls for t in a["workers"][j]["compute_ns"])/1e6
                        for j in range(result["cards"])]
            slowest = max(range(len(per_card)),key=per_card.__getitem__)
            print("  Control compute by rank (ms)  " + "  ".join(f"{i}={ms:.3f}" for i, ms in enumerate(per_card))
                  + f"  longest on rank {slowest}")
        elif timed:
            # On one card the gap is host work the timer also covers: launch, transport and what the step reads back.
            inside = median(t for a in timed for t in a["workers"][0]["compute_ns"])
            outside = b["control_ns"] - inside
            if outside > 0:
                print(f"  Control worker compute {inside/1e6:.3f} ms. {outside/1e6:.3f} ms ({100*outside/b['control_ns']:.0f}%) "
                      "of the elapsed time is outside the worker. A saving in compute shows smaller in elapsed time.")
        for row in b["ranking"]:
            # A tie is a difference the samples do not establish, whatever its sign.
            verdict = {"slower": "", "tie": "  tie (not significant)"}.get(row.get("verdict"), "  " + row.get("verdict", ""))
            if row["id"] in b.get("compute_leads", ()):
                verdict += "  compute lead"
            stats = (f"{row['median_ns']/1e6:9.3f} ms  paired control {row['control_ns']/1e6:.3f} ms  {change(row['saving_pct'])}{verdict}"
                     if row["status"] == "ok" else row["status"])
            if row["status"].startswith("duplicate-"):
                twin = row["status"].removeprefix("duplicate-")
                stats += f"  same program as {'the control' if twin == 'control' else twin}, not timed"
            if row.get("drift"):
                stats = (f"{row['median_ns']/1e6:9.3f} ms  unstable controls "
                         f"{row['before_ns']/1e6:.3f} -> {row['after_ns']/1e6:.3f} ms. Retry.")
                if row["id"] in b.get("compute_leads", ()):
                    stats += "  compute lead"
            if row.get("unconfirmed"):
                stats += "  no confirmed bind for " + ", ".join(row["unconfirmed"])
            if row.get("reason"):
                stats += "  " + row["reason"]
            if row["status"]=="ok":
                key = b["phase"], b["rows"], b["prefix"], row["signature"]
                if key in seen:
                    stats += f"  same program as {seen[key]}"
                else:
                    seen[key] = f"round {b['index']} {row['id']}"
            print(f"  {row['id']:<26} {stats}")
            if "compute_pair" in row:
                ranks = row["compute_by_rank"]
                def timing(label, pair):
                    if pair["drift"] is None:
                        return f"{label} unavailable"
                    state = "unstable" if pair["drift"] else "stable"
                    return (f"{label} {pair['median_ns']/1e6:.3f} ms ({change(pair['saving_pct'])})"
                            f"  controls {pair['before_ns']/1e6:.3f} -> {pair['after_ns']/1e6:.3f} ms {state}")
                label = "worker compute" if len(ranks) == 1 else "rank sum"
                print("    " + timing(label, row["compute_pair"]))
                if len(ranks) > 1:
                    for rank, pair in enumerate(ranks):
                        print("      " + timing(f"rank {rank}", pair))
            if row.get("orders"):
                order = row["orders"]
                print(f"    Custom order matched {order['matched']}/{order['total']} graph shapes. Moved {row['moved']:,} operations.")
            if row.get("kernels"):
                print("    Replacements bound  "+"  ".join(f"{k} × {v['binds']}" for k,v in row["kernels"].items()))
    skipped = result.get("skipped")
    if skipped:
        print(f"NOT STARTED  round {skipped['round']}: from its own control it needed about {skipped['need_s']} s and "
              f"{skipped['left_s']} s were left in the lease. No candidate of it ran. The session closed cleanly.")
        if skipped.get("control"):
            own, plan = skipped["control"], skipped["replay"]
            read, step = replay_speed(own)
            print(f"  The control's fill of {own['positions']:,} positions stands: {(own['wide_ns'] + own['step_ns']) / 1e9:.0f} s, "
                  f"{read:,.0f} tokens/s read" + (f", {step:.3f} ms per generated token." if step is not None else "."))
            if len(own["depths"]) > 1:
                print("  Control by context depth   " + by_depth(own["depths"], plan))
            print("  Send it again with more --minutes or fewer candidates"
                  + ("." if plan["window"] else ", or without --full where the model has quick mode."))
    if result.get("not_run"):
        why = "The lease could not hold them." if skipped else "Submitted after the runner stopped reading."
        print("NOT RUN  " + ", ".join(result["not_run"]) + f". {why} Send them to a new session.")
    if result.get("interim"):
        return
    rejected=[f"round {b['index']} ({b['verdict']})" for b in result["rounds"] if b["verdict"] in REJECTED]
    drifted=[f"round {c['round']} ({c['verdict']})" for c in result.get("against", ()) if not c["exact"]]
    if result.get("partial"):
        print("Partial session. Exit 1.")
    elif not result["rounds"]:
        print("No candidate ran, so there is no result. Exit 1. The control's fill above is what this session measured.")
    elif rejected:
        print("Incomplete screen in " + ", ".join(rejected) + ". Exit 1. Keep valid comparisons for diagnosis only.")
        if any("replay" in b for b in result["rounds"]):
            print(replay_summary(result))
    elif drifted:
        print("Control differed from reference record in " + ", ".join(drifted) + ". Exit 1.")
        if any("replay" in b for b in result["rounds"]):
            print(replay_summary(result))
    else:
        print(next_step(result))
    print("What this result can and cannot show: tools/rapid scope")


RECORD_MAGIC = b"RAPIDREC"
RECORD_HEADER_BYTES = 28
MAX_RECORD_BYTES = 64 << 20
MAX_RECORD_NEAR = 256


def _safe_exp(x):
    if x < -745.0:
        return 0.0
    return math.exp(min(x, 709.0))


def read_record(source):
    """Parse and validate a RAPIDREC v1 control replay record (bytes or file path)."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"replay record not found: {path}")
        if path.stat().st_size > MAX_RECORD_BYTES:
            raise ValueError("Rapid replay record exceeds 64 MiB")
        raw = path.read_bytes()
    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("Rapid replay record exceeds 64 MiB")
    if len(raw) < RECORD_HEADER_BYTES or raw[:8] != RECORD_MAGIC:
        raise ValueError("not a Rapid replay record (missing RAPIDREC header)")
    version, blocks, generate, near, count = struct.unpack_from("<5I", raw, 8)
    if version != 1:
        raise ValueError(f"unsupported Rapid replay record version {version}")
    from . import plans
    max_blocks = (1 << 20) // plans.BLOCK
    if not (1 <= blocks <= max_blocks) or not (0 <= generate <= 512) or not (1 <= near <= MAX_RECORD_NEAR):
        raise ValueError("Rapid replay record header out of bounds")
    if blocks * (1 + generate) != count:
        raise ValueError("Rapid replay record row count does not match blocks * (1 + generate)")
    expected = RECORD_HEADER_BYTES + count * (20 + 8 * near)
    if len(raw) != expected:
        raise ValueError(f"Rapid replay record size mismatch: expected {expected} bytes, got {len(raw)}")

    off = RECORD_HEADER_BYTES
    picks = list(struct.unpack_from(f"<{count}i", raw, off))
    off += 4 * count
    marks = list(struct.unpack_from(f"<{count}Q", raw, off))
    off += 8 * count
    digest = hashlib.sha384(raw[RECORD_HEADER_BYTES:off]).hexdigest()
    lses = struct.unpack_from(f"<{count}f", raw, off)
    off += 4 * count
    raw_losses = struct.unpack_from(f"<{count}f", raw, off)
    off += 4 * count

    losses = []
    for v in raw_losses:
        if math.isnan(v):
            losses.append(None)
        elif math.isfinite(v):
            losses.append(float(v))
        else:
            raise ValueError("invalid infinite loss in Rapid replay record")

    rows = []
    finite = True
    for r in range(count):
        row_finite = math.isfinite(lses[r])
        padded = False
        seen = set()
        prev_score = None
        top = []
        base_off = off + r * near * 8
        for j in range(near):
            tid, score = struct.unpack_from("<If", raw, base_off + j * 8)
            if tid == 0xFFFFFFFF:
                if not math.isnan(score):
                    raise ValueError("corrupt padding entry in Rapid replay record")
                padded = True
                continue
            if padded:
                raise ValueError("entry after padding in Rapid replay record")
            if tid in seen:
                raise ValueError("duplicate token id in Rapid replay record top list")
            seen.add(tid)
            if not math.isfinite(score):
                row_finite = False
            elif row_finite:
                if prev_score is not None and score > prev_score:
                    raise ValueError("unsorted top scores in Rapid replay record")
                prev_score = score
            top.append((tid, float(score)))
        if row_finite and (not top or picks[r] < 0):
            raise ValueError("empty top list or negative token choice on finite Rapid replay row")
        finite = finite and row_finite
        rows.append(dict(lse=float(lses[r]), top=top, loss=losses[r] if row_finite else None))

    return dict(blocks=blocks, generate=generate, near=near, count=count,
                picks=picks, marks=marks, rows=rows, finite=finite, digest=digest)


def record_row_divergence(base_row, base_near, other_row, other_near):
    """Non-negative Bregman KL lower bound <= D_KL(base || other) in nats from two recorded top-K rows."""
    base_map = dict(base_row["top"])
    other_map = dict(other_row["top"])
    base_exhaustive = len(base_row["top"]) < base_near
    other_exhaustive = len(other_row["top"]) < other_near
    q_tail_log = (other_row["top"][-1][1] - other_row["lse"]) if (not other_exhaustive and other_row["top"]) else None
    p_tail_log = (base_row["top"][-1][1] - base_row["lse"]) if (not base_exhaustive and base_row["top"]) else None

    def bregman(p, lp, q, lq):
        return max(0.0, p * (lp - lq) - p + q)

    total = 0.0
    for tid, s_p in base_row["top"]:
        lp = s_p - base_row["lse"]
        p = _safe_exp(lp)
        if tid in other_map:
            lq = other_map[tid] - other_row["lse"]
            total += bregman(p, lp, _safe_exp(lq), lq)
        else:
            if q_tail_log is None:
                raise ValueError("compared record has a narrower vocabulary than the reference record")
            if lp > q_tail_log:
                total += bregman(p, lp, _safe_exp(q_tail_log), q_tail_log)

    for tid, s_q in other_row["top"]:
        if tid in base_map:
            continue
        if p_tail_log is None:
            raise ValueError("replay records have different vocabulary sizes")
        lq = s_q - other_row["lse"]
        if lq > p_tail_log:
            total += bregman(_safe_exp(p_tail_log), p_tail_log, _safe_exp(lq), lq)

    return max(0.0, total)


def _ladder_ends(blocks):
    from . import plans
    ends = [rows // plans.BLOCK for rows in plans.LADDER if rows // plans.BLOCK < blocks]
    ends.append(blocks)
    return ends


def compare_records(base, other, *, base_meta=None, other_meta=None):
    """Compare `other` against `base` across every checked position of a replay."""
    from . import plans
    if (base["blocks"], base["generate"]) != (other["blocks"], other["generate"]) or base["count"] != other["count"]:
        raise ValueError(
            f"incompatible replay records: reference has {base['blocks']} blocks with generate={base['generate']}, "
            f"compared has {other['blocks']} blocks with generate={other['generate']}"
        )
    if base_meta and other_meta:
        da, db = base_meta.get("input_digest"), other_meta.get("input_digest")
        if da and db and da != db:
            raise ValueError(
                f"sessions ran on different token streams (reference {da[:16]}..., compared {db[:16]}...)"
            )
    if not base["finite"]:
        raise ValueError("reference replay record contains nonfinite scores")

    blocks, generate, checked = base["blocks"], base["generate"], base["count"]
    wide = plans.BLOCK - generate
    positions = blocks * plans.BLOCK
    read_tokens = blocks * wide
    generated = blocks * generate

    if not other["finite"]:
        return dict(
            status="nonfinite", verdict="REPLAY DIVERGED", exact=False,
            blocks=blocks, block=plans.BLOCK, positions=positions, read=read_tokens,
            generated=generated, generate=generate, checked=checked,
            wrong=0, first=None, fed_wrong=0, first_fed=None,
            differ=0, first_differ=None, apart=0.0, furthest=0.0,
            places=0, loss=0.0, control_loss=0.0, perplexity_ratio=None,
            reference_digest=base["digest"], candidate_digest=other["digest"],
            depths=[], reference=base_meta, candidate=other_meta,
        )

    per = 1 + generate
    wrong = fed_wrong = differ = places = 0
    first = first_fed = first_differ = None
    apart = furthest = base_loss = other_loss = 0.0

    ends = _ladder_ends(blocks)
    seg_first = 0
    seg_wrong = seg_differ = 0
    seg_apart = seg_furthest = 0.0
    depths = []

    for block in range(blocks):
        for k in range(per):
            idx = block * per + k
            pos = block * plans.BLOCK + wide + k
            if base["picks"][idx] != other["picks"][idx]:
                wrong += 1
                seg_wrong += 1
                mismatch = dict(position=pos, block=block, check=k,
                                control=base["picks"][idx], got=other["picks"][idx])
                if first is None:
                    first = mismatch
                if k < generate:
                    fed_wrong += 1
                    if first_fed is None:
                        first_fed = mismatch
            if base["marks"][idx] != other["marks"][idx]:
                differ += 1
                seg_differ += 1
                if first_differ is None:
                    first_differ = dict(position=pos, block=block, check=k)
                far = record_row_divergence(base["rows"][idx], base["near"],
                                            other["rows"][idx], other["near"])
                apart += far
                seg_apart += far
                furthest = max(furthest, far)
                seg_furthest = max(seg_furthest, far)
            bl, ol = base["rows"][idx]["loss"], other["rows"][idx]["loss"]
            if bl is not None and ol is not None:
                places += 1
                base_loss += bl
                other_loss += ol
        if (block + 1) in ends:
            depths.append(dict(
                first=seg_first, end=block + 1,
                checked=(block + 1 - seg_first) * per,
                wrong=seg_wrong, differ=seg_differ,
                apart=seg_apart, furthest=seg_furthest,
            ))
            seg_first = block + 1
            seg_wrong = seg_differ = 0
            seg_apart = seg_furthest = 0.0

    if wrong != 0:
        status, verdict = "wrong-tokens", "REPLAY DIVERGED"
    elif differ != 0:
        status, verdict = "same-tokens", "REPLAY SAME TOKENS"
    else:
        status, verdict = "ok", "REPLAY EXACT"

    ppl_ratio = math.exp((other_loss - base_loss) / places) if places else None
    return dict(
        status=status, verdict=verdict, exact=(status == "ok"),
        blocks=blocks, block=plans.BLOCK, positions=positions, read=read_tokens,
        generated=generated, generate=generate, checked=checked,
        wrong=wrong, first=first, fed_wrong=fed_wrong, first_fed=first_fed,
        differ=differ, first_differ=first_differ, apart=apart, furthest=furthest,
        places=places, loss=other_loss, control_loss=base_loss, perplexity_ratio=ppl_ratio,
        reference_digest=base["digest"], candidate_digest=other["digest"],
        depths=depths, reference=base_meta, candidate=other_meta,
    )


def _record_meta(parsed, path, round_index, control_replay):
    meta = dict(path=str(path), round=round_index)
    if parsed is None:
        return meta
    if "input" in parsed:
        meta["input_digest"] = parsed["input"]["digest"]
        meta["input_tokens"] = parsed["input"]["tokens"]
        meta["context"] = parsed["input"]["context"]
    for key in ("tag", "engine", "model", "cards", "formats", "resolved", "queue_verified", "partial"):
        if key in parsed:
            meta[key] = parsed[key]
    if "model" not in meta and parsed.get("settings", {}).get("model"):
        meta["model"] = parsed["settings"]["model"]
    if control_replay:
        read_tok_s, step_ms = replay_speed(control_replay)
        meta["read_tok_s"] = read_tok_s
        meta["step_ms"] = step_ms
    return meta


def _round_control_replay(parsed, round_index):
    if parsed is None:
        return None
    for b in parsed.get("rounds", ()):
        if b["index"] == round_index and "replay" in b and b.get("arms"):
            return b["arms"][0].get("replay")
    skipped = parsed.get("skipped") or {}
    if skipped.get("round") == round_index and skipped.get("control"):
        return skipped["control"]
    return None


def _parse_adjacent_log(log_path):
    if not log_path or not log_path.is_file():
        return None
    plan = log_path.parent.parent / "bundle"
    parsed = parse(log_path.read_text(), expected=plan if plan.is_dir() else None, partial=True)
    if log_path.parent.name == "out":
        attach_receipt(parsed, log_path.parent.parent)
    return parsed


def load_session_records(target, *, round_index=None, locate=None):
    """Load `[(round_no, record, meta), ...]` from a session ID, session folder, runner.log, or .record file."""
    raw_target = str(target)
    path = Path(raw_target)
    if not path.exists() and locate is not None and re.fullmatch(r"rapid-[0-9]{12}-[0-9a-f]{6}", raw_target):
        path = Path(locate(raw_target))
    if not path.exists():
        raise ValueError(f"replay record or session not found: {raw_target}")

    if path.is_file() and (path.suffix == ".record" or path.read_bytes()[:8] == RECORD_MAGIC):
        m = re.fullmatch(r"replay-([0-9]{3})\.record", path.name)
        rno = int(m[1]) if m else 1
        if round_index is not None and m and rno != round_index:
            raise ValueError(f"requested --round {round_index}, but file is {path.name}")
        rec = read_record(path)
        log_candidates = [path.parent / "runner.log", path.parent.parent / "out/runner.log", path.parent.parent / "runner.log"]
        log_path = next((c for c in log_candidates if c.is_file()), None)
        parsed = _parse_adjacent_log(log_path) if m else None
        ctrl = _round_control_replay(parsed, rno)
        if ctrl and ctrl["digest"] != rec["digest"]:
            raise ValueError(f"{path} digest does not match round {rno} control in {log_path}")
        return [(round_index or rno, rec, _record_meta(parsed, path, round_index or rno, ctrl))]

    if path.is_dir():
        if (path / "meta.json").exists() and not (path / "out/runner.log").exists() and not any(path.glob("**/replay-*.record")):
            hint = (f"Run collect {path.name} to fetch what the server has" if (path / "queue.log").exists()
                    else "A preflight has no measurements")
            raise ValueError(f"no replay record in {path}. {hint}")
        log_path = path / "out/runner.log" if (path / "out/runner.log").is_file() else path / "runner.log"
        search_dirs = [path / "out", path / "bundle", path]
    else:
        log_path = path
        search_dirs = [path.parent, path.parent.parent / "out", path.parent.parent / "bundle"]

    parsed = _parse_adjacent_log(log_path)
    found = {}
    for d in search_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("replay-[0-9][0-9][0-9].record")):
            rno = int(f.stem.split("-")[1])
            if rno not in found:
                found[rno] = f

    if not found:
        raise ValueError(f"no replay-NNN.record files found in {path}")
    if round_index is not None:
        if round_index not in found:
            avail = ", ".join(map(str, sorted(found)))
            raise ValueError(f"round {round_index} has no replay record in {path} (available: {avail})")
        selected = [round_index]
    else:
        selected = sorted(found)

    entries = []
    for rno in selected:
        f = found[rno]
        rec = read_record(f)
        ctrl = _round_control_replay(parsed, rno)
        if parsed is not None:
            if ctrl is None:
                raise ValueError(f"{f} has no matching replay control for round {rno} in {log_path}")
            if ctrl["digest"] != rec["digest"]:
                raise ValueError(f"{f} digest does not match round {rno} control in {log_path}")
        entries.append((rno, rec, _record_meta(parsed, f, rno, ctrl)))
    return entries


def _pair_record_entries(ref_entries, cand_entries, *, round_index=None):
    if round_index is not None:
        return [(round_index, ref_entries[0], cand_entries[0])]
    if len(ref_entries) == 1 and len(cand_entries) == 1:
        return [(cand_entries[0][0], ref_entries[0], cand_entries[0])]
    ref_by_round = {r: (r, rec, meta) for r, rec, meta in ref_entries}
    cand_by_round = {r: (r, rec, meta) for r, rec, meta in cand_entries}
    if set(ref_by_round) != set(cand_by_round):
        raise ValueError(
            f"reference has replay round(s) {sorted(ref_by_round)}, compared has {sorted(cand_by_round)}; "
            "pass --round N to select one"
        )
    return [(r, ref_by_round[r], cand_by_round[r]) for r in sorted(cand_by_round)]


def compare_targets(reference, candidate, *, round_index=None, locate=None):
    """Compare two sessions or replay-NNN.record files across one or more replay rounds."""
    ref_entries = load_session_records(reference, round_index=round_index, locate=locate)
    cand_entries = load_session_records(candidate, round_index=round_index, locate=locate)
    pairs = _pair_record_entries(ref_entries, cand_entries, round_index=round_index)
    rounds = []
    for rno, (ref_r, ref_rec, ref_meta), (cand_r, cand_rec, cand_meta) in pairs:
        cmp = compare_records(ref_rec, cand_rec, base_meta=ref_meta, other_meta=cand_meta)
        cmp["round"] = rno
        cmp["reference_round"] = ref_r
        rounds.append(cmp)
    ok = bool(rounds) and all(c["exact"] for c in rounds)
    return dict(ok=ok, exact=ok, rounds=rounds)


def attach_against(result, log_path, against_target, *, locate=None):
    """Attach cross-build reference record comparisons onto each replay round of `result`."""
    replay_batches = [b for b in result.get("rounds", ()) if "replay" in b]
    if not replay_batches:
        raise ValueError("--against requires at least one completed replay round in the session")
    cand_entries = load_session_records(log_path, locate=locate)
    cand_by_round = {r: (r, rec, meta) for r, rec, meta in cand_entries}
    ref_entries = load_session_records(against_target, locate=locate)

    selected_cand = []
    for b in replay_batches:
        if b["index"] not in cand_by_round:
            raise ValueError(f"missing replay-{b['index']:03d}.record for round {b['index']} in {log_path.parent}")
        selected_cand.append(cand_by_round[b["index"]])

    if len(ref_entries) == 1 and len(selected_cand) == 1:
        pairs = [(selected_cand[0][0], ref_entries[0], selected_cand[0])]
    else:
        pairs = _pair_record_entries(ref_entries, selected_cand)

    by_round = {b["index"]: b for b in replay_batches}
    comparisons = []
    for rno, (ref_r, ref_rec, ref_meta), (_, cand_rec, cand_meta) in pairs:
        cmp = compare_records(ref_rec, cand_rec, base_meta=ref_meta, other_meta=cand_meta)
        cmp["round"] = rno
        cmp["reference_round"] = ref_r
        by_round[rno]["against_record"] = cmp
        comparisons.append(cmp)
    result["against"] = comparisons
    result["ok"] = bool(result["ok"] and all(c["exact"] for c in comparisons))


def _describe_record_side(meta):
    if not meta:
        return "record"
    parts = []
    if meta.get("tag"):
        parts.append(meta["tag"])
    elif meta.get("path"):
        parts.append(Path(meta["path"]).name)
    if meta.get("engine"):
        parts.append(f"engine {meta['engine'][:12]}")
    if meta.get("model"):
        cards = meta.get("cards")
        parts.append(f"{meta['model']}" + (f" ({cards} card{'s' if cards != 1 else ''})" if cards else ""))
    if meta.get("formats"):
        fmt = ", ".join(f"{k}={v}" for k, v in meta["formats"].items() if v not in ("0", "") and k != "served")
        if fmt:
            parts.append(fmt)
    return ", ".join(parts) or meta.get("path", "record")


def display_record_pair(cmp, *, indent=""):
    """Format one cross-build control record comparison in plain text."""
    ref_desc = _describe_record_side(cmp.get("reference"))
    if cmp["status"] == "ok":
        print(f"{indent}Against reference ({ref_desc}): EXACT at all {cmp['checked']:,} checked positions "
              f"({cmp['positions']:,} positions, {cmp['blocks']:,} blocks, {cmp['generate']} generated/block).")
        return
    if cmp["status"] == "nonfinite":
        print(f"{indent}Against reference ({ref_desc}): NONFINITE scores in compared record.")
        return
    if cmp["status"] == "same-tokens":
        print(f"{indent}Against reference ({ref_desc}): SAME TOKENS, scores not bit-equal.  " + closeness(cmp))
    else:
        miss = cmp["first"]
        print(f"{indent}Against reference ({ref_desc}): DIVERGED at position {miss['position']:,} "
              f"(block {miss['block']}, check {miss['check']}): reference chose token {miss['control']}, "
              f"compared chose {miss['got']}.  " + closeness(cmp))
    if cmp["fed_wrong"]:
        fed = cmp["first_fed"]
        print(f"{indent}  Generated token trajectory diverged at position {fed['position']:,} "
              f"({cmp['fed_wrong']:,} fed step(s) differed); each control feeds its own choices within generated tails.")
    elif cmp["generate"]:
        print(f"{indent}  Both controls fed identical tokens across all {cmp['generated']:,} generated steps.")
    if cmp["differ"] and len(cmp.get("depths", ())) > 1:
        plan = dict(block=cmp["block"])
        segs = []
        for d in cmp["depths"]:
            segs.append(f"{stretch(d, plan)}: {d['differ']}/{d['checked']} scores differ"
                        + (f", {d['wrong']} wrong" if d["wrong"] else ""))
        print(f"{indent}  Drift by depth   " + "   ".join(segs))


def display_comparison(report):
    """Human-readable output for `tools/rapid compare`."""
    for cmp in report["rounds"]:
        ref_meta = cmp.get("reference") or {}
        cand_meta = cmp.get("candidate") or {}
        print(f"Round {cmp['round']}  control record comparison  {cmp['verdict']}")
        for label, meta in (("Reference", ref_meta), ("Compared ", cand_meta)):
            speed = ""
            if meta.get("read_tok_s") is not None:
                speed = f"  ({meta['read_tok_s']:,.0f} tok/s read"
                if meta.get("step_ms") is not None:
                    speed += f", {meta['step_ms']:.3f} ms/token"
                speed += ", single fill, indicative)"
            print(f"  {label}: {_describe_record_side(meta)}{speed}")
        if ref_meta.get("input_digest") and cand_meta.get("input_digest"):
            print(f"  Verified matching token stream ({ref_meta['input_tokens']:,} tokens, sha384 {ref_meta['input_digest'][:16]}...).")
        else:
            print("  Raw record comparison (no runner.log input-stream digest proof on one or both sides).")
        display_record_pair(cmp, indent="  ")
        print(f"  {REPLAY_LIMITS}")
    if report["ok"]:
        print("Records are bit-exact across all checked positions.")
    else:
        print("Records differ. Exit 1. A replay record comparison is a closeness screen, not a quality verdict; "
              "use tools/quality/quality.py and AGENTS.md §5 ladder runs for new arithmetic.")
