"""Validate the complete event stream before ranking warm stage measurements."""
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path
from statistics import median

DIGEST = re.compile("[0-9a-f]{96}")
# A candidate the runner rejected and then proved harmless with an exact control.
SKIPPED = ("unused-kernel", "unused-graph", "refused")
# One-sided chance level for the rank test. Two samples that all beat four
# controls give 1/15, the smallest value that sample count can reach.
ALPHA = 0.07


SETTING = re.compile(r"([a-z0-9-]+)=([!-~]+)")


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
                pending, workers, order, reason, readout = {}, [], None, None, None
        elif kind == "drained" and "closing" in result and not closed and len(f) == 1:
            result["drained"] = True
        elif "closing" in result and kind != "closed":
            raise ValueError(f"unexpected Rapid event {kind!r} after the runner stopped reading rounds")
        elif kind == "round" and "pid" in result and current is None:
            _, number, phase, prefix, rows, count, *pin = f
            # Newer runners append the sample count used for this round.
            per_round = int(pin.pop()) if len(pin) == 2 else result["input"]["samples"]
            if (len(pin)!=int("cards" in result)) or (pin and not DIGEST.fullmatch(pin[0])) or not 2 <= per_round <= 20:
                raise ValueError("invalid round manifest pin or sample count")
            if (int(number) != len(result["rounds"]) + 1 or phase not in ("Prefill", "Decode")
                    or not 1 <= int(count) <= 64 or int(rows) <= 0 or int(prefix) < 0
                    or int(prefix) + int(rows) > min(result["input"]["tokens"], result["input"]["context"])):
                raise ValueError("unexpected round or workload")
            current = dict(index=int(number), phase=phase.lower(), prefix=int(prefix), rows=int(rows),
                           count=int(count), arms=[], plan=pin[0] if pin else None, samples=per_round)
            if "resolved" in result:
                # Goes into the identity of this round's captures.
                current["resolved"] = "\t".join(f"{k}={v}" for k, v in result["resolved"].items())
        elif (kind == "control" and current and len(f) == 3 and int(f[1]) == current["index"]
              and not current["arms"] and "warmup" not in current and "baseline" not in current and DIGEST.fullmatch(f[2])):
            # The round measures against a program named by its plan, not the engine's own.
            current["baseline"] = f[2]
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
            current = None
            pending, workers, order, reason, readout = {}, [], None, None, None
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
            if any(k["id"] != data["id"] for k in pending.values()) or sum(k["binds"] for k in pending.values()) != data["binds"]:
                raise ValueError("missing or mismatched kernel evidence")
            if order and (order["id"] != data["id"] or (data["status"] == "ok" and order["matched"] != order["total"])):
                raise ValueError("incomplete order evidence")
            data["orders"], order = order, None
            data["kernels"], pending = pending, {}
            current["arms"].append(data)
        elif kind == "complete" and current and int(f[1]) == current["index"]:
            if pending or order or workers or reason or readout:
                raise ValueError("unmatched kernel evidence")
            if len(f) > 2:
                # Wall time of the whole round, for judging what fits a lease.
                current["elapsed_us"] = int(f[2])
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
    if skipped and closed and not result["rounds"]:
        raise ValueError(f"round {skipped['round']} did not fit the lease: it needed about {skipped['need_s']} s and "
                         f"{skipped['left_s']} s were left. Nothing was measured. Run it again with more --minutes, fewer candidates or fewer samples")
    complete = closed and result["rounds"] and (len(result["rounds"]) >= result["input"]["initial_rounds"] or skipped)
    if not complete:
        if not partial or not result["rounds"]:
            raise ValueError("incomplete session. Need input, one model load, all controls, all rounds and a clean close")
        # Each kept round ended with its own exact control. The session as a whole did not.
        result["partial"] = True
        if current is not None:
            result["stopped_in_round"] = current["index"]
    if expected is not None:
        verify(result, expected)
    result["ok"] = (not result.get("partial") and not result.get("not_run")
                    and all(b["verdict"] not in ("FAILED","PARTIAL","DUPLICATES") for b in result["rounds"]))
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
        for record, observed in zip(records, batch["arms"][1::2], strict=True):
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


def change(pct):
    return f"{pct:.2f}% saved" if pct>=0 else f"{-pct:.2f}% slower"


def next_step(result):
    """One closing line that matches what the screen found."""
    verdicts = [b["verdict"] for b in result["rounds"]]
    prompt = result.get("settings",{}).get("prompt")
    retry = {"a":"with --prompt b","b":"with --prompt a"}.get(prompt,"on a different prompt")
    if any(v in ("SCREEN LEADER","SHORTLIST") for v in verdicts):
        return f"Screen complete. Repeat the contenders in reverse order {retry}, then qualify end to end."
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
    if result.get("resolved"):
        return "Control: the engine's own program."
    return None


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
        timed = [a for b in result.get("rounds", ()) for a in b["arms"] if a.get("ns")]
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
        print("Rapid changed since this run. This report applies the current scoring rules to the original measurements.")
    if result.get("settings",{}).get("model") == "qwen4":
        table = {"ram":"The lookup table was in RAM.", None:"This runner timed the lookup table from storage. Speeds are not comparable with serving."}
        print("Qwen4 runs the serving block verifier without a drafter. " + table.get(notes.get("qwen4-table"), f"Lookup table: {notes.get('qwen4-table')}."))
    for key, value in sorted(notes.items()):
        if key not in ("qwen4-table", "timer", "control"):
            print(f"Note {key}: {value}")
    print(f"Prompt {result['input']['tokens']} tokens. Context limit {result['input']['context']} tokens.")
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
            verdict = "" if row.get("verdict") == "slower" else "  " + row.get("verdict", "")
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
    if result.get("not_run"):
        why = "The lease could not hold them." if skipped else "Submitted after the runner stopped reading."
        print("NOT RUN  " + ", ".join(result["not_run"]) + f". {why} Send them to a new session.")
    if result.get("interim"):
        return
    rejected=[f"round {b['index']} ({b['verdict']})" for b in result["rounds"]
              if b["verdict"] in ("FAILED","PARTIAL","DUPLICATES")]
    if result.get("partial"):
        print("Partial session. Exit 1.")
    elif rejected:
        print("Incomplete screen in " + ", ".join(rejected) + ". Exit 1. Keep valid comparisons for diagnosis only.")
    else:
        print(next_step(result))
