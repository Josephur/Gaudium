"""Small synthetic CLI logs for the offline Qwen4 Direct-SCAL comparison."""

import unittest

from q4_direct_pair import PROMPTS, compare, trial


def log(first=50, second=50, reader="Compact", plan="Windowed"):
    caps = "0x1ff" if reader == "Compact" else "0x3ff"
    text = [f"MME 31/32 G2M1 ABI 1 caps={caps} heartbeats advancing",
            f"[gaudium] Direct-SCAL reader={reader} schedule={plan}",
            "[gaudium] Qwen4-35B-A3B BF16 Direct-SCAL ready in 8.123s, no libSynapse.so"]
    if reader == "Compact":
        text.append("[gaudium] Direct-SCAL using parallel MME readback")
    for parity in ("even", "odd", "shared"):
        for group in ([2] if parity == "shared" else [0, 1]):
            lengths = [2, 3] if plan == "TpcTrains" and group != 2 else []
            text.append(f"[gaudium] Direct-SCAL plan parity={parity} group={group} fused_chains=0 "
                        f"tpc_train_lengths={lengths} independent_pairs=0 window_increments=[75] "
                        "command_pages=75 counters=[6, 48]")
    text.append("[gaudium] Direct-SCAL prepared both parities, 26 kernels, 375 command pages, 1.0s")
    for i, length in enumerate(PROMPTS * 2):
        ms = second if i >= len(PROMPTS) else first
        if i % len(PROMPTS) == 0:
            ms = 5000
        text.extend([f"[gaudium] request {i}: prompt_tokens={length} sampling: greedy",
                     "[gaudium] Direct-SCAL per decode row: sequence 9.1000 ms, summed submit-to-drain "
                     "9.0000 ms, doorbells 0.00150 ms, 3 programs, 640 routed WDs per ARC",
                     "TOKENS: [20, 31, 248046]",
                     f"[gaudium] prefill: {length} tok in 10 ms (1 tok/s) | "
                     f"decode: 2 tok in {ms} ms (1 tok/s, 1 ms/step) | eos=true",
                     "[gaudium] method: K=0 BF16 Direct-SCAL greedy | launches: 2 | "
                     "tokens/launch: 1.000 | ms/launch: 1.0"])
    return "\n".join(text)


def token_log():
    template = log(reader="G2r1Reports", plan="Token").replace("0x3ff", "0x7ff")
    lines = template.replace("schedule=Token", "schedule=Token streamed=false").splitlines()
    header = lines[:3] + ["[gaudium] Direct-SCAL token setup: 12 CPUs, completion spin true"]
    plans = []
    for group, start, nodes, increments in [(0, 0, 1500, 50), (2, 2, 67, 1), (3, 0, 1567, 53)]:
        end = 2 if group == 0 else 3
        header.append(f"[gaudium] Direct-SCAL groups {start}..{end}: nodes={nodes} windows=1 increments={increments}")
        for parity in (["shared"] if group == 2 else ["even", "odd"]):
            counters = [0, 0] if group == 2 else [0, 528]
            plans.append(f"[gaudium] Direct-SCAL plan parity={parity} group={group} fused_chains=0 "
                         f"tpc_train_lengths=[37, 15] independent_pairs=0 window_increments=[{increments}] "
                         f"command_pages=75 counters={counters}")
    return "\n".join(header + plans + lines[8:]).replace("3 programs", "1 programs")


class TokenPlan(unittest.TestCase):
    def test_resident_bytes_include_both_program_parities(self):
        text = token_log().replace("26 kernels,", "26 kernels, 70396500992 HBM bytes, SRAM 20485632 hot + "
                                   "28871168 scratch,") + "\n[gaudium] HBM plan by part: 65.61 GiB in 1024 buffers"
        result = compare([text] * 4)
        self.assertEqual(result["plans"]["B"]["memory"]["plan_gib"], 65.61)
        self.assertEqual(result["plans"]["B"]["memory"]["decoder_hbm_bytes"], 70396500992)
        with self.assertRaisesRegex(ValueError, "resident memory"):
            trial(text.replace("65.61 GiB", "56.61 GiB"))
        with self.assertRaisesRegex(ValueError, "changed resident plans"):
            compare([text, text, text.replace("20485632 hot", "20483584 hot"), text])

    def test_full_order_freezes_cpu_and_both_token_parities(self):
        t = token_log()
        result = compare([t] * 8)
        self.assertEqual(result["ids_checked"], 288)
        self.assertEqual(result["second_pass"]["pairs"], 20)
        self.assertEqual(result["controls"]["A"], dict(caps="0x7ff", streamed=False, cpus=12, spin=True))
        self.assertEqual(result["plans"]["B"]["token"]["window_increments"], [53])
        for old, new in [("1 programs", "3 programs"), ("0x7ff", "0x3ff"), ("group=3", "group=2"),
                         ("[37, 15]", "[65, 15]"), ("[0, 528]", "[0, 0]"), ("[0, 0]", "[0, 1]"),
                         ("increments=53", "increments=50"), ("1567", "1500"), ("streamed=false", "streamed=true"),
                         ("G2r1Reports", "G2r1Parallel"), ("[0, 528]", "[0, 504]")]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                trial(t.replace(old, new, 1))
        for marker in ["saved private prefill", "captured Qwen4 BF16 readout rows", "shutdown error"]:
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                trial(t + "\n" + marker)
        for old, new in [("spin true", "spin false"), ("12 CPUs", "11 CPUs")]:
            b = t.replace(old, new)
            with self.assertRaisesRegex(ValueError, "setup changed"):
                compare([t, b, b, t])
        with self.assertRaisesRegex(ValueError, "differs at position"):
            compare([t] * 7 + [t.replace("[20, 31,", "[21, 31,")])

    def test_streamed_and_serial_use_identical_multi_window_graphs(self):
        for plan in ("Windowed", "TpcTrains"):
            old = log(reader="G2r1Reports", plan=plan)
            new = old.replace("0x3ff", "0x7ff").replace(f"schedule={plan}", f"schedule={plan} streamed=false")
            paced = new.replace("streamed=false", "streamed=true")
            result = compare([new, paced, paced, new, paced, new, new, paced])
            self.assertTrue(result["controls"]["B"]["streamed"])
            self.assertFalse(result["controls"]["A"]["streamed"])
            self.assertIsNone(trial(old).controls["streamed"])
            with self.assertRaisesRegex(ValueError, "changed policy"):
                compare([new, paced, paced, new, paced, new, new, new])
            with self.assertRaisesRegex(ValueError, "capabilities changed"):
                compare([old, paced, paced, old])
            with self.assertRaisesRegex(ValueError, "capabilities disagree"):
                trial(paced.replace("0x7ff", "0x3ff"))


class Pair(unittest.TestCase):
    def test_cold_and_warm_totals(self):
        a = log()
        b1 = log(90, 30, "G2r1Reports", "TpcTrains")
        b2 = log(90, 20, "G2r1Reports", "TpcTrains")
        result = compare([a, b1, b2, a])
        self.assertEqual(result["ids_checked"], 144)
        self.assertEqual(result["plans"]["B"]["bodies"][1]["tpc_train_lengths"], [2, 3])
        self.assertEqual(result["plans"]["A"]["resident_pages"], 375)
        warm, both = result["second_pass"], result["both_passes"]
        self.assertEqual((warm["pairs"], both["pairs"]), (10, 20))
        self.assertEqual((warm["decode_wins"], both["decode_wins"]), (10, 10))
        self.assertEqual(warm["A"]["ms_step"], 25)
        self.assertEqual(warm["B"]["drain_ms"], 9)
        self.assertEqual(warm["A"]["doorbell_us"], 1.5)
        self.assertEqual(warm["A"]["decode"], 40)
        self.assertEqual(warm["A"]["wall"], 50)
        self.assertAlmostEqual(warm["decode_aggregate_gain_pct"], 100)
        self.assertAlmostEqual(warm["wall_aggregate_gain_pct"], 100 * (60/35 - 1))
        self.assertAlmostEqual(both["decode_aggregate_gain_pct"], 100 * (200/230 - 1))

    def test_checks_even_warmup_ids_and_both_policies(self):
        a = log()
        for other in (a.replace("20, 31", "21, 31"), a.replace("Windowed", "Fused"),
                      a.replace("parallel", "serial"), a.replace("20, 31", "22, 31", 1)):
            with self.subTest(change=other[:100]), self.assertRaises(ValueError):
                compare([a, other, a, a])

    def test_requires_matching_plans_and_valid_parities(self):
        a = log()
        for old, new in [("parity=even", "parity=odd"), ("window_increments=[75]", "window_increments=[128]"),
                         ("[6, 48]", "[6, 24]"), ("fused_chains=0", "fused_chains=1"),
                         ("375 command", "374 command")]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                trial(a.replace(old, new, 1))
        b = a.replace("[6, 48]", "[8, 24]", 4)
        with self.assertRaisesRegex(ValueError, "same schedule"):
            compare([a, b, b, a])
        with self.assertRaisesRegex(ValueError, "changed resident plans"):
            compare([a, b, a, a])
        with self.assertRaisesRegex(ValueError, "head changed"):
            compare([a, b.replace("[6, 48]", "[8, 24]"), b.replace("[6, 48]", "[8, 24]"), a])

    def test_invalid_controls(self):
        a = log()
        for before, after in [("1.000", "1.500"), ("launches: 2", "launches: 3"),
                              ("640 routed", "638 routed"), ("9.0000 ms", "3000.0000 ms"),
                              ("248046", "248320"), ("0x1ff", "0x3ff"), ("greedy", "sampled"),
                              ("prompt_tokens=36", "prompt_tokens=37"), ("in 50 ms", "in 0 ms"), ("Windowed", "Other"),
                              ("no libSynapse.so", "libSynapse.so"), ("eos=true", "eos=false")]:
            with self.subTest(change=after), self.assertRaises(ValueError):
                trial(a.replace(before, after, 1))
        for marker in ("[profile]", "teacher-forced", "sample-check:", "private state bytes",
                       "GENERATE FAIL", "TOKENS: []"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                trial(a + "\n" + marker)
