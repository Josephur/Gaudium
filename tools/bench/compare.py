#!/usr/bin/env python3
"""Summarise and compare bench records (tools/bench/bench.py, docs/bench.md).

  tools/bench/compare.py results.jsonl                      one table of every configuration
  tools/bench/compare.py base.jsonl new.jsonl               two record sets: each row side by side, with the ratio
  tools/bench/compare.py a.jsonl --by label --base main     one file, configurations told apart by a field

A row is one configuration x prompt x sampling x method: the mean over its repeats. Prefill
(TTFT, prompt tok/s) and decode (tok/s, tok/launch, ms/launch, acceptance) are separate columns;
rows of different prompt types, precisions, contexts or sampling rules are never merged (the
rules of docs/bench.md). Every row says whether all its runs were token-identical to their
reference. Output is a Markdown table (stdout); `--json` writes the rows as JSON instead.
"""

import argparse
import json
import statistics
import sys

# what makes two records the same configuration (besides the record set they come from)
CONFIG = ("model", "precision", "kv_cache_precision", "state_precision", "draft_precision", "drafter", "drafters", "draft_model",
          "draft_k", "n_ctx", "variant", "think", "max_tokens")
# what tells two builds or runs apart: kept apart in a summary, ignored when two record sets are paired
SET_FIELDS = ("label", "server_build")
ROW = ("prompt_type", "prompt_name", "sampling_key", "method")
METRICS = ("context_tokens", "gen_tokens", "prefill_ms", "prefill_tok_s", "ttft_client_ms", "decode_tok_s", "tok_per_launch",
           "ms_per_launch", "acceptance")


def load(path, failed=None):
    """The records of one JSONL file; a failed request's record (no numbers) is counted in `failed[path]`, never averaged."""
    recs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"compare: {path}:{n}: not JSON ({e})")
            if r.get("error"):
                if failed is not None:
                    failed[path] = failed.get(path, 0) + 1
                continue
            s = r.get("sampling", "greedy")
            r["sampling_key"] = "greedy" if s in ("greedy", None) else "T=%g k=%d p=%g min_p=%g seed=%d" % (
                s.get("temperature", 0), s.get("top_k", 0), s.get("top_p", 1), s.get("min_p", 0), s.get("seed", 0))
            r["method"] = r.get("method") or r.get("requested_method") or "default"
            recs.append(r)
    return recs


def config_of(r, fields=CONFIG):
    return tuple((k, json.dumps(r.get(k), sort_keys=True)) for k in fields)


def summarise(recs, keep_sets=False):
    """(config, row) -> mean metrics, run count, identity verdict. keep_sets: the label and build are part of the
    configuration (one record set summarised on its own); off when two sets are paired."""
    fields = CONFIG + (SET_FIELDS if keep_sets else ())
    groups = {}
    for r in recs:
        groups.setdefault((config_of(r, fields), tuple(r.get(k) for k in ROW)), []).append(r)
    out = {}
    for key, rs in groups.items():
        row = {"runs": len(rs)}
        for m in METRICS:
            vals = [r[m] for r in rs if isinstance(r.get(m), (int, float))]
            row[m] = statistics.mean(vals) if vals else None
            if m in ("decode_tok_s", "prefill_ms") and len(vals) > 1:
                row[m + "_sd"] = statistics.stdev(vals)
        row["streams"] = sorted({r["tokens_sha256"] for r in rs if r.get("tokens_sha256")})  # distinct token streams
        verdicts = [(r.get("agreement") or {}) for r in rs]
        is_ref = any(v.get("is_reference") for v in verdicts)
        others = [v for v in verdicts if not v.get("is_reference")]  # a reference row's repeats are checked against it
        if any(v.get("identical") is False for v in others):
            firsts = sorted({v.get("first_divergence") for v in others if v.get("identical") is False}, key=lambda x: (x is None, x))
            verdict = "DIFFERS at %s" % ",".join(str(x) for x in firsts)
        elif others and all(v.get("identical") is True for v in others):
            verdict = "identical"
        elif others:
            verdict = "no reference"
        else:
            verdict = None
        row["identity"] = ("reference" + (f"; repeats {verdict}" if verdict else "")) if is_ref else verdict
        out[key] = row
    return out


def fmt(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"


def config_label(cfg):
    c = {k: json.loads(v) for k, v in cfg}
    parts = [str(c.get("model") or "?"), "w:" + str(c.get("precision") or "?").split(" ")[0], "kv:" + str(c.get("kv_cache_precision") or "?")]
    if c.get("drafter") or c.get("draft_precision"):
        parts.append("drafter:" + str(c.get("drafter") or c.get("draft_precision")))
    if c.get("draft_model"):
        parts.append("draft:" + str(c["draft_model"]) + (" K=" + str(c["draft_k"]) if c.get("draft_k") else ""))
    parts.append("ctx " + str(c.get("n_ctx") or "?"))
    for k in SET_FIELDS:
        if c.get(k):
            parts.append(f"{k}:{c[k]}")
    return " ".join(parts)


def table(summary, title):
    lines = [f"### {title}", ""]
    cfgs = sorted({k[0] for k in summary})
    for cfg in cfgs:
        lines += [f"**{config_label(cfg)}**", "",
                  "| type | prompt | sampling | method | runs | context | gen | prefill ms | prefill tok/s | client TTFT ms "
                  "| decode tok/s | tok/launch | ms/launch | acceptance | identity |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for (c, row), v in sorted(((k[0], k[1]), v) for k, v in summary.items() if k[0] == cfg):
            pt, pn, samp, meth = row
            lines.append(f"| {pt} | {pn} | {samp} | {meth} | {v['runs']} | {fmt(v['context_tokens'], 0)} | {fmt(v['gen_tokens'], 0)} "
                         f"| {fmt(v['prefill_ms'])} | {fmt(v['prefill_tok_s'])} | {fmt(v['ttft_client_ms'])} "
                         f"| {fmt(v['decode_tok_s'], 2)}{' ± ' + fmt(v['decode_tok_s_sd'], 2) if v.get('decode_tok_s_sd') else ''} "
                         f"| {fmt(v['tok_per_launch'], 3)} | {fmt(v['ms_per_launch'], 2)} | {fmt(v['acceptance'], 3)} | {v['identity']} |")
        lines.append("")
    return lines


def same_streams(b, n):
    """Whether the two sets generated the same tokens for the row (by the records' token digests)."""
    if not b.get("streams") or not n.get("streams"):
        return "–"
    return "same" if b["streams"] == n["streams"] else "DIFFER"


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def compare(base, new, base_name, new_name):
    """Rows present in both sets: matched on the row key and on the configuration fields both share."""
    lines = [f"### {new_name} vs {base_name}", "",
             "Ratios are new / base: decode tok/s and prefill tok/s higher is better, prefill ms lower is better.", "",
             "| configuration | type | prompt | sampling | method | prefill ms (base → new) | prefill tok/s ratio "
             "| decode tok/s (base → new) | ratio | tok/launch (base → new) | identity (new) | tokens vs base |",
             "|---|---|---|---|---|---|---:|---|---:|---|---|---|"]
    matched = 0
    for (cfg, row), b in sorted(base.items()):
        n = new.get((cfg, row))
        if n is None:
            continue
        matched += 1
        pt, pn, samp, meth = row
        r_pf = ratio(n["prefill_tok_s"], b["prefill_tok_s"])
        r_dec = ratio(n["decode_tok_s"], b["decode_tok_s"])
        lines.append(f"| {config_label(cfg)} | {pt} | {pn} | {samp} | {meth} | {fmt(b['prefill_ms'])} → {fmt(n['prefill_ms'])} "
                     f"| {fmt(r_pf, 3)} | {fmt(b['decode_tok_s'], 2)} → {fmt(n['decode_tok_s'], 2)} | {fmt(r_dec, 3)} "
                     f"| {fmt(b['tok_per_launch'], 3)} → {fmt(n['tok_per_launch'], 3)} | {n['identity']} | {same_streams(b, n)} |")
    only_b = len([k for k in base if k not in new])
    only_n = len([k for k in new if k not in base])
    lines += ["", f"{matched} rows in both; {only_b} only in {base_name}, {only_n} only in {new_name} "
              "(different configuration, prompt, sampling or method: not compared)."]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="one or two JSONL record files")
    ap.add_argument("--by", help="split one file into record sets by this field (e.g. label)")
    ap.add_argument("--base", help="with --by: the value that is the base of the comparison")
    ap.add_argument("--json", action="store_true", help="print the summary rows as JSON")
    a = ap.parse_args(argv)
    if len(a.files) > 2:
        ap.error("at most two record files")
    sets, failed = [], {}
    if a.by:
        if len(a.files) != 1:
            ap.error("--by takes one file")
        recs = load(a.files[0], failed)
        values = sorted({str(r.get(a.by)) for r in recs})
        if a.base and a.base not in values:
            ap.error(f"--base {a.base!r} is not a value of {a.by}: {values}")
        order = ([a.base] if a.base else []) + [v for v in values if v != a.base]
        sets = [(f"{a.by}={v}", [r for r in recs if str(r.get(a.by)) == v]) for v in order]
    else:
        sets = [(f, load(f, failed)) for f in a.files]
    sums = [(name, summarise(recs, keep_sets=len(sets) == 1)) for name, recs in sets]
    if a.json:
        print(json.dumps([{"set": name, "config": dict((k, json.loads(v)) for k, v in cfg), "row": dict(zip(ROW, row)), **vals}
                          for name, s in sums for (cfg, row), vals in sorted(s.items())], indent=1))
        return 0
    out = []
    for name, s in sums:
        out += table(s, name)
    for path, n in sorted(failed.items()):
        out += [f"{path}: {n} failed request(s) left out (records with an error).", ""]
    if len(sums) >= 2:
        base_name, base = sums[0]
        for name, s in sums[1:]:
            out += compare(base, s, base_name, name) + [""]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
