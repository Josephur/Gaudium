"""No accelerator, driver, model or saved logs required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import q4_wave_gate as gate


def log(precision="bf16", key="7", candidate=True, kind="timed", latency=10):
    fw = "c604f7051c1fbda8"
    lines = [f"[gaudium] MME firmware X (sha256 {fw}, ABI v1)",
             "[gaudium] MME cores: G2CF_MME_INDIRECT_V1" + ("+V2" if candidate else "") +
             " verified on ARC 31 (caps=0xff) and ARC 32 (caps=0xff)",
             f"[gaudium] qwen4 HBM plan (lanes=1, max_ctx=4096, positions={4096 if key == '0' else 8192}, tile=64, moe=routed,"]
    if precision == "hybrid-moe-fp8":
        lines.append("[gaudium] lm-head: FP8 codes")
    if candidate and key != "0":
        for width in gate.WIDTHS[key].split(","):
            t = int(width) + 1
            lines.append(f"[gaudium] graph Wave MME mode 3, T={t}, {t*640} routed")
    label = ("" if key == "0" else "dflash2 ") + f"K={gate.WIDTHS[key]} {precision.upper()} greedy"
    prompts = gate.PROMPTS if kind == "timed" else [173]
    for i, n in enumerate(prompts):
        if kind == "timed":
            lines.append(f"[gaudium] request {i}: prompt_tokens={n} sampling: greedy")
        lines.append(f"[gaudium] qwen4 ({label}): prompt {n} tok, TTFT 1 ms, decode 3 tok in 3 steps")
        if key != "0":
            widths = "K=7 x3" if key == "7" else "K=1 x1, K=3 x1, K=7 x1"
            lines.append(f"[gaudium] qwen4 dflash2 widths: {widths}")
        if kind == "ppl":
            lines.append("[gaudium] prompt_tokens=16 ids=" + json.dumps([1]*16))
            top = " ".join(f"{k}:1.5" for k in range(20))
            lines.extend(f"[gaudium] qwen4 top20 @{j}: {top}" for j in range(1708))
            lines.append("[gaudium] teacher-forced NLL: 1.0 | PPL: 2.718282 (1708 tokens, top-1 agree: 25.00%)")
            lines.append("TOKENS: " + json.dumps([2]*1708))
        else:
            lines.append("TOKENS: [1, 2, 3, 4]")
        lines.append(f"[gaudium] prefill: {n} tok in 1.0 ms (1 tok/s) | decode: 3 tok in {latency} ms (1 tok/s, 1 ms/step) | eos=true")
        lines.append(f"[gaudium] method: {label} | launches: 3")
    if kind == "profile":
        lines.extend(["[profile] qwen4 request 0 decode launches 5-20 (trace)",
                      "[profile] window 1 ms over 16 launches = 1 ms/launch; 80 device events;"])
    return "\n".join(lines)


def events():
    return "".join(
        f"{100*i+t}.000\t{d}.000\t{engine}\t0\t0\t{name}\n" for i in range(16)
        for t, d, engine, name in [(0, 5, "TPC", "embed"), (1, 4, "TPC", "embed"),
                                    (4, 6, "MME", "A"), (11, 2, "DMA", "copy"), (15, 2, "TPC", "B")])


class Gate(unittest.TestCase):
    def test_full_matrix_and_regression(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            for tag in ("base", "v2"):
                for prec in gate.PRECISIONS:
                    for key in gate.WIDTHS:
                        kinds = ["timed"]
                        if key == "7":
                            kinds.append("profile")
                        if key == "0" and prec == "fp8":
                            kinds.append("ppl")
                        for kind in kinds:
                            p = folder / f"{tag}.{prec}.{key}.{kind}.log"
                            p.write_text(log(prec, key, tag == "v2", kind))
                            if kind == "profile":
                                p.with_suffix(".tsv").write_text(events())
            check = lambda: gate.compare(folder, "base", "v2", "v2")
            self.assertEqual(check(), [])
            p = folder / "v2.bf16.7.timed.log"
            p.write_text(log(latency=12))
            self.assertEqual(check(), ["bf16 K=7 decode", "bf16 K=7 wall"])
            p.write_text(log().replace("1, 2, 3, 4", "1, 2, 3, 7", 1))
            with self.assertRaisesRegex(ValueError, "request 0 differs at position 3"):
                check()

    def test_disallow_fallback_wrong_head_and_wrong_modes(self):
        for old, new in [("c604f7051c1fbda8", "0123456789abcdef"), ("0xff", "0x7f"), ("+V2", ""), ("5120 routed", "5119 routed"),
                         ("mode 3", "mode 2"), ("K=7", "K=1"), ("BF16", "FP8")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                gate.contract(log().replace(old, new), "bf16", "7", True, 6)
        with self.assertRaisesRegex(ValueError, "LM head"):
            gate.contract(log("hybrid-moe-fp8").replace("lm-head", "omitted"), "hybrid-moe-fp8", "7", True, 6)

    def test_compact_image_requires_live_pair_and_positive_recipe_identification(self):
        run = log().replace("c604f7051c1fbda8", "ea2502fe92eb28de").replace("0xff", "0x1ff")
        with self.assertRaisesRegex(ValueError, "compact"):
            gate.contract(run, "bf16", "7", True, 6)
        run = run.replace("5120 routed", "5120 routed, resident=true, compact=true")
        self.assertEqual(gate.contract(run, "bf16", "7", True, 6), "ea2502fe92eb28de")
        with self.assertRaisesRegex(ValueError, "pair"):
            gate.contract(run.replace("0x1ff", "0xff", 1), "bf16", "7", True, 6)

    def test_traffic_weights_each_actual_cycle(self):
        _, row = gate.timed(log(key="137"), "137", "bf16")
        total = sum(gate.TRAFFIC["bf16"][w] for w in (1, 3, 7))/1e9
        self.assertAlmostEqual(row["est_GB/cycle"], total/3)
        self.assertAlmostEqual(row["est_GB/s"], total*100)
        self.assertAlmostEqual(row["est_peak_pct"], total*100/24.5)

    def test_warm_mode_checks_first_pass_but_times_second(self):
        cold = log(latency=12)
        hot = log()
        for i in range(6):
            hot = hot.replace(f"request {i}:", f"request {i+6}:")
        pair = cold+"\n"+hot
        self.assertEqual(gate.timed(pair, "7", warm=True), gate.timed(log(), "7"))
        with self.assertRaisesRegex(ValueError, "repeat request"):
            gate.timed(pair.replace("1, 2, 3, 4", "1, 2, 3, 7", 1), "7", warm=True)
        with self.assertRaises(ValueError):
            gate.timed(cold, "7", warm=True)
        cold = log(key="137")
        hot = cold.replace("K=1 x1, K=3 x1", "K=1 x0, K=3 x2")
        for i in range(6):
            hot = hot.replace(f"request {i}:", f"request {i+6}:")
        with self.assertRaisesRegex(ValueError, "every advertised width"):
            gate.timed(cold+"\n"+hot, "137", warm=True)

    def test_bad_timing_and_partial_ids(self):
        for old, new in [("3 tok in 10", "3 tok in 0"), ("[1, 2, 3, 4]", "[1, 2, 3]"),
                         ("x3", "x2"), ("request 1:", "request 0:"), ("eos=true", "eos=false")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                gate.timed(log().replace(old, new, 1), "7")

    def test_must_run_every_width_and_agree_on_step_counts(self):
        skipped = log(key="137").replace("K=1 x1, K=3 x1", "K=1 x0, K=3 x2")
        with self.assertRaisesRegex(ValueError, "not every advertised width"):
            gate.timed(skipped, "137")
        with self.assertRaisesRegex(ValueError, "summaries disagree"):
            gate.timed(log().replace("3 tok in 3 steps", "4 tok in 3 steps", 1), "7")

    def test_profile_unions_and_trace_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"trace.tsv"
            p.write_text(events())
            values = gate.profile(p, log(kind="profile"))
            self.assertEqual(values, dict(span=.017, MME=.006, TPC=.007, union=.012, idle=.003))
            p.write_text("0.000\t2000.000\tDMA\t0\t0\tcopy\n" + events())
            self.assertEqual(gate.profile(p, log(kind="profile").replace("80 device", "81 device"))["idle"], 0)
            p.write_text(events().split("\n", 1)[1])
            with self.assertRaises(ValueError):
                gate.profile(p, log(kind="profile"))

    def test_forced_scores_reject_missing_and_nonfinite_logits(self):
        text = log("fp8", "0", kind="ppl")
        for old, new in [("top20 @0", "top20 @1"), ("0:1.5", "0:NaN"), ("1708 tokens", "1707 tokens")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                gate.forced(text.replace(old, new, 1))
        with self.assertRaises(ValueError):
            gate.identity([1, 2], [1], "length")


if __name__ == "__main__":
    unittest.main()
