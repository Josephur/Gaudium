"""Check both replay tools against the records the engine source really prints.

Every batch record and the answers line are rendered from the format strings
in the Rust source, so a change to the engine's output breaks this test.
"""
import hashlib
from pathlib import Path
import re
import unittest

import lanes
import prefill
import test_lanes

ROOT = Path(__file__).resolve().parents[3]
BATCH_RS = ROOT / "gaudium/src/engine/qwen4/direct/multi/batch.rs"
COMMAND_RS = ROOT / "gaudium/src/engine/direct_owner/command.rs"


def literal(source, start):
    """The first Rust string literal that begins with `start`, unescaped."""
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', source):
        text = m[1].replace('\\"', '"').replace("\\\\", "\\")
        if text.startswith(start):
            return text
    raise AssertionError(f"no format string starting with {start!r}")


def render(fmt, *positional, **named):
    """Format a Rust `format!` string with Python's equivalent conversions."""
    def field(m):
        if m[0] in ("{{", "}}"):
            return m[0]
        return "{" + (m[1] or "") + (f":.{m[3]}f" if m[3] else "") + "}"
    return re.sub(r"\{\{|\}\}|\{([A-Za-z_]\w*)?(:\.(\d+))?\}", field, fmt).format(*positional, **named)


class Records:
    def __init__(self):
        batch = BATCH_RS.read_text(encoding="utf-8")
        command = COMMAND_RS.read_text(encoding="utf-8")
        self.layout = literal(batch, "[q4-batch] layout ready:")
        self.panel = literal(batch, "[q4-batch] T{width} 40-layer")
        self.upload = literal(batch, "[q4-batch] weights uploaded")
        self.lane = literal(batch, "[q4-batch] lane=")
        self.done = literal(batch, "[q4-batch] DONE:")
        self.answer = literal(command, '{{"id":')

    def head(self, lanes_, width, max_ctx, hbm, widths, upload_s=90.0, pages=None):
        out = [render(self.layout, max_ctx // 4096, hbm, hbm - 1.0, 0.25, 0.5, 256.0,
                      lanes=lanes_, t=width, max_ctx=max_ctx)]
        out += [render(self.panel, 1, (pages or {}).get(w, 9999 - w), width=w) for w in widths]
        out.append(render(self.upload, upload_s))
        return out

    def lane_row(self, lane, prompt, generated, ttft, decode):
        prefill_tps = 1000 * prompt / ttft
        decode_tps = 1000 * (generated - 1) / decode if decode else 0.0
        return render(self.lane, prompt, generated, ttft, prefill_tps, decode, decode_tps, lane=lane)

    def total(self, completed, steps, prompt, generated, wall):
        return render(self.done, wall / steps, completed=completed, steps=steps, total_prompt=prompt,
                      total_gen=generated, wall_ms=wall, gen_tps=1000 * generated / wall,
                      tot_tps=1000 * (prompt + generated) / wall)

    def reply(self, key, prompt, ids, eos):
        return render(self.answer, f'"{key}"', ",".join(map(str, ids)),
                      prompt_tokens=prompt, stopped_by_eos="true" if eos else "false")


R = Records()


def command(digest, extra):
    return [f"{digest}  requests.jsonl", "requests.jsonl: OK",
            "--q4-direct-batch --model /models/q4 --kernels /kernels --h6 /h6/coeffs " + extra +
            " --prompts requests.jsonl --out answers.jsonl"]


def lane_run(b):
    """test_lanes.example(b), with every record taken from the engine's formats."""
    order = {2: [(0, 0), (1, 1), (0, 2), (1, 3)], 4: [(3, 3), (2, 2), (0, 0), (1, 1)]}[b]
    steps = {2: 5, 4: 4}[b]
    log = command(test_lanes.DIGEST, f"--lanes {b} --max-ctx 4096 --max-new 4 --seed 8842 "
                  "--temperature 0.7 --top-k 32 --top-p .9")
    log += R.head(b, b, 4096, 66.0, [b], pages={b: 10})
    answers = []
    for slot, index in order:
        q = test_lanes.ROWS[index]
        n, m = len(q["prompt_ids"]), q["max_new"]
        ids = [7, 248046] if not index else [10 + index] * m
        answers.append(R.reply(q["id"], n, ids, index == 0))
        log.append(R.lane_row(slot, n, m, 10.0 * n, 10.0 * (m - 1)))
    log.append(R.total(4, steps, 7, 7, steps * 10.0))
    log.append("\tExit status: 0")
    return "\n".join(log), "\n".join(answers) + "\n"


LENGTHS = [265, 17, 9]
OUTPUTS = [[21, 248046], [1, 2, 3], [248044]]
PROMPTS = "".join(f'{{"id": "{i}", "prompt_ids": {[i] * n}, "max_new": 3}}\n'
                  for i, n in enumerate(LENGTHS)).encode()
DIGEST = hashlib.sha256(PROMPTS).hexdigest()


def prefill_run(widths, extra=""):
    """A greedy single-lane run whose prompts use the widest programs first."""
    log = command(DIGEST, f"--lanes 1 --max-ctx 8192 --max-new 3 --seed 42 --temperature 0 {extra}".strip())
    log += R.head(1, 1, 8192, 67.0, widths)
    answers = []
    steps = 0
    elapsed = 0.0
    for i, (n, ids) in enumerate(zip(LENGTHS, OUTPUTS, strict=True)):
        tiles, left = 0, n
        for w in sorted(widths, reverse=True):
            used, left = divmod(left, w)
            tiles += used
        steps += tiles + len(ids) - 1
        ttft, decode = 10.0 * tiles, 10.0 * (len(ids) - 1)
        elapsed += ttft + decode
        answers.append(R.reply(str(i), n, ids, i != 1))
        log.append(R.lane_row(0, n, len(ids), ttft, decode))
    log.append(R.total(3, steps, sum(LENGTHS), 6, elapsed))
    log.append("\tExit status: 0")
    return "\n".join(log), "\n".join(answers) + "\n"


class EngineFormat(unittest.TestCase):
    maxDiff = None

    def test_lane_records_match_the_synthetic_examples(self):
        # The hand-written fixtures in test_lanes describe the same records.
        for b in (2, 4):
            ours = [x for x in lane_run(b)[0].splitlines() if x.startswith(lanes.BATCH)]
            theirs = [x for x in test_lanes.example(b)[0].splitlines() if x.startswith(lanes.BATCH)]
            self.assertEqual(ours[:2] + ours[3:], theirs)

    def test_lane_counts_from_engine_records(self):
        report = lanes.compare(test_lanes.PROMPTS, [lane_run(2), lane_run(4)])
        self.assertEqual([r["lanes"] for r in report["runs"]], [2, 4])
        self.assertEqual([r["steps"] for r in report["runs"]], [5, 4])

    def test_single_lane_prefill_from_engine_records(self):
        report = prefill.compare(PROMPTS, [prefill_run([1, 8]), prefill_run([1, 8, 128], "--q4-prompt-128")])
        base, wide = report["runs"]
        self.assertEqual(base["prompt_steps"], {8: 36, 1: 3})
        self.assertEqual(wide["prompt_steps"], {128: 2, 8: 4, 1: 3})
        self.assertEqual(base["weights_gib"], 66.0)

    def test_h6_takes_a_value(self):
        log, out = lane_run(4)
        with self.assertRaisesRegex(ValueError, "--h6"):
            lanes.measure(test_lanes.PROMPTS, log.replace("--h6 /h6/coeffs ", "--h6 "), out)

    def test_inconsistent_device_plan(self):
        log, out = lane_run(4)
        for a, b in [("HBM=66.00", "HBM=60.00"), ("max_ctx=4096 (nch=1)", "max_ctx=4096 (nch=2)"),
                     ("kv=0.25", "kv=0.00")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                lanes.measure(test_lanes.PROMPTS, log.replace(a, b), out)

    def test_the_same_log_twice(self):
        run = prefill_run([1, 8])
        with self.assertRaisesRegex(ValueError, "twice"):
            prefill.compare(PROMPTS, [run, run])


if __name__ == "__main__":
    unittest.main()
