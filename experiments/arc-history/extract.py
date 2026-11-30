"""Extract one JSON line per request from a Gaudium --verbose --dump-tokens run."""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path


def extract(path, names):
    text = path.read_text()
    requests = re.split(r"\[gaudium\] request \d+: prompt_tokens=\d+ sampling: [^\n]+", text)[1:]
    if len(requests) != len(names):
        raise ValueError(f"{path.name}: {len(requests)} requests, expected {len(names)}")
    for name, log in zip(names, requests):
        def fields(pattern):
            match = re.search(pattern, log)
            if not match:
                raise ValueError(f"{path.name}/{name}: missing {pattern}")
            return match.groups()

        record = {"run": path.stem, "prompt": name}
        values = fields(r"\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| decode: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")
        for field, value, cast in zip(("prompt_tokens", "prefill_ms", "prefill_tps", "decode_tokens", "decode_ms", "decode_tps"),
                                      values, (int, float, float, int, float, float)):
            record[field] = cast(value)
        values = fields(r"\| launches: (\d+) \| tokens/launch: ([\d.]+) \| ms/launch: ([\d.]+) \| drafts accepted: (\d+)/(\d+) \(([\d.]+)%\) \| accept/pos: ([0-9. ]+)")
        for field, value, cast in zip(("launches", "tokens_per_launch", "ms_per_launch", "accepted", "attempted", "accept_pct"),
                                      values, (int, float, float, int, int, float)):
            record[field] = cast(value)
        record["accept_by_position"] = list(map(float, values[-1].split()))
        widths, = fields(r"widths K:launches \{([^}]*)\}")
        record["launches_by_k"] = {k: int(v) for k, v in re.findall(r"(\d+): (\d+)", widths)}
        if sum(record["launches_by_k"].values()) != record["launches"]:
            raise ValueError(f"{path.name}/{name}: inconsistent launch counts")
        history = re.search(r"\[gaudium\] history producer=([^ ]+) queries=(\d+) hits=(\d+) proposed=(\d+) accepted=(\d+) rejected=(\d+)(?: consumed=\d+ matched=\d+)? seed_ms=([\d.]+) query_ms=([\d.]+)", log)
        if history:
            record["history"] = dict(zip(("producer", "queries", "hit_launches", "proposed", "accepted", "rejected", "seed_ms", "query_ms"),
                                         (f(v) for f, v in zip((str, int, int, int, int, int, float, float), history.groups()))))
        tokens, = fields(r"TOKENS: (\[[0-9, ]+\])")
        ids = json.loads(tokens)
        if len(ids) != record["decode_tokens"] + 1:
            raise ValueError(f"{path.name}/{name}: incomplete token dump")
        record["tokens_sha256_i32le"] = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
        identity = re.search(r"IDENTITY vs K=0 \(([^)]+)\): ([^\n]+)", log)
        if identity:
            record["k0"] = identity.group(2)
            if record["k0"] != f"identical, {len(ids)} tokens":
                raise ValueError(f"{path.name}/{name}: {record['k0']}")
        yield record, ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args()
    for row, _ in extract(args.log, args.prompts):
        print(json.dumps(row, separators=(",", ":")))
