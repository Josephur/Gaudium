"""Offline only. Never construct a connection."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mixed_itl as itl

NS = 1_000_000


def fixture(case, job=1, base=0, cancel=False, lag=1):
    req = case["req"]
    n = 4 if cancel else req["max_tokens"]
    head = dict(id=f"chatcmpl-gaudium-{job}", model=req["model"], object="chat.completion.chunk", created=1)
    def frame(delta, finish=None, **fields):
        return dict(head, choices=[dict(index=0, delta=delta, finish_reason=finish)], **fields)
    frames = [frame({"role": "assistant", "content": ""}), frame({}, prompt_progress=dict(cache=0))]
    times = [base+1, base+2]
    for k in range(1, n+1):
        t = dict(prompt_n=case["n"], cache_n=0, predicted_n=k, launches=k-1, draft_n=0,
               draft_n_accepted=0, predicted_ms=(k-1)*1.5)
        frames.append(frame(dict(content="a"), timings=t))
        times.append(base+(1+k*lag)*NS)
    g = dict(method="0", engine_method="q4-direct-batch", prefill_ms=1, queued_ms=2,
           ttft_ms=3, steps=n-1, decode_loop_ms=n-1, tokens=[64]*n,
           sampling=dict(temperature=0, seed=None, greedy=True, top_p=1, top_k=0, min_p=0))
    u = dict(prompt_tokens=case["n"], completion_tokens=n, total_tokens=case["n"]+n)
    frames.append(frame({}, "cancelled" if cancel else "length", timings=t.copy(), usage=u, gaudium=g))
    times.append(times[-1]+1)
    wire = dict(start_ns=base, headers_ns=base, data_ns=times, done_ns=times[-1]+2, end_ns=times[-1]+3)
    if cancel:
        wire["cancel"] = dict(id=head["id"], after=3, status=200, result=dict(ok=True))
    return frames, wire


def capture(root, lag=1):
    p = itl.make_plan("q4", short_new=8, long_new=4, rounds=2, cancel=True)
    itl.write(root/"plan.json", p)
    counter = 0
    def emit(key, label, base, cancel=False):
        nonlocal counter
        counter += 1
        c = p["cases"][key]
        es, w = fixture(c, counter, base, cancel, lag)
        itl.write(root/(label+".request.json"), c["req"])
        itl.write(root/(label+".wire.json"), w)
        (root/(label+".sse")).write_text("".join("data: "+json.dumps(e)+"\n\n" for e in es)+"data: [DONE]\n\n")
        return itl.measure(key, c, es, w, cancel)
    refs = {key:emit(key, "ref-"+key, 0) for key in p["cases"]}
    itl.write(root/"serial.json", dict(version=itl.VERSION, source="serial", rows=refs))
    for k, w in enumerate(p["waves"]):
        slots = []
        start = (k+1)*100*NS
        gated = w["inject_at"] > 0
        for i, key in enumerate(w["cases"]):
            r = emit(key, f'{w["label"]}-{i:02d}', start+(5*lag*NS if gated and i >= 7 else 0),
                   w["purpose"] == "cancel" and i == 0)
            if i < 8:
                slots.append(dict(id=i, job=r["job"], is_processing=True, model="q4", precision="bf16",
                                  kv_cache="bf16", loaded=True, speculative=False, prompt_tokens=r["prompt"],
                                  state="prefill" if i == 7 else "decode"))
        sampled = start+(6 if gated else 3)*lag*NS
        itl.write(root/(w["label"]+".slots.json"), [dict(slots=slots, start_ns=sampled, end_ns=sampled+100)])


class TestMixedITL(unittest.TestCase):
    def setUp(self):
        self.plan = itl.make_plan("q4", short_new=8)
        self.case = self.plan["cases"]["s0"]
        guard = patch("http.client.HTTPConnection", side_effect=AssertionError("network forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_schedule_and_loopback(self):
        kinds = [(w["kind"], len(w["cases"])) for w in self.plan["waves"]]
        self.assertEqual(kinds, [("control", 8), ("mixed", 8), ("mixed", 8), ("control", 8),
                                ("control", 12), ("mixed", 12)])
        self.assertTrue(all(not c["req"]["cache_prompt"] for c in self.plan["cases"].values()))
        for base in ("https://localhost:8", "http://example.com:4", "http://user@localhost:7"):
            with self.assertRaises(ValueError):
                itl.address(base)
        with patch("sys.stdout", io.StringIO()):
            self.assertEqual(itl.cli(["--dry-run", "--long-tokens", "8000", "--cancel"]), 0)

    def test_exact_request_and_schedule(self):
        # Pin the request text and lengths checked with the offline Qwen4 tokenizer.
        hashes = {3500: "f1ab5989d9020159948d9981fa88b629f48a6a98a9c56e49e0816bc2d1af49a7",
                  8000: "92fb718122dfdeca9879a35c37de393647524b16acd3e462c0e2f51b12d227f8"}
        for length, expected in hashes.items():
            p = itl.make_plan("alias", long_tokens=length, cancel=True)
            itl.verify_plan(p)
            self.assertEqual(itl.digest(p["cases"]), expected)
            self.assertEqual(p["cases"]["long"]["n"], length)
            for bad in (lambda x: x["cases"]["s0"]["req"].update(seed=999),
                        lambda x: x["waves"][0]["cases"].reverse(),
                        lambda x: x["waves"].pop(),
                        lambda x: x["waves"][0].update(label="../outside")):
                changed = copy.deepcopy(p)
                bad(changed)
                with self.assertRaises(ValueError):
                    itl.verify_plan(changed)

    def test_separate_event_and_token_clocks(self):
        e, w = fixture(self.case)
        e[2]["choices"][0]["delta"] = {}
        r = itl.measure("s0", self.case, e, w)
        self.assertEqual((r["first_content_ms"], r["first_token_ms"], r["queued_ms"]), (3, 2, 2))
        self.assertEqual(r["client_token_ms"], dict(n=7, p50=1, p95=1, max=1))
        self.assertEqual(r["server_token_ms"]["max"], 1.5)
        self.assertEqual((r["content_gap_ms"]["n"], r["sse_gap_ms"]["n"]), (6, 10))
        self.assertEqual(itl.stats(range(1, 21)), dict(n=20, p50=10, p95=19, max=20))

    def test_pooled_p95_is_not_a_percentile_of_streams(self):
        def measured(n, lag):
            case = copy.deepcopy(self.case)
            case["req"]["max_tokens"] = n
            return itl.measure("s0", case, *fixture(case, lag=lag))
        pooled = itl.summarize([measured(20, 1), measured(2, 100)])
        self.assertEqual(pooled["client_token_ms"], dict(n=20, p50=1, p95=1, max=100))
        self.assertEqual(pooled["max_gap_by_request_ms"]["p95"], 100)

    def test_no_interpolation_or_final_usage_arrival(self):
        e, w = fixture(self.case)
        for i in (9, 4):  # No final token event. Counter jumps from 2 to 4.
            del e[i]
            del w["data_ns"][i]
        e.insert(4, e[3])
        w["data_ns"].insert(4, w["data_ns"][3]+50)
        r = itl.measure("s0", self.case, e, w)
        self.assertEqual(r["token_itl_ms"], [1, None, None, None, 1, 1, None])
        self.assertEqual((r["combined_frames"], r["duplicate_counters"]), (1, 1))
        self.assertEqual((r["unobserved_tokens"], r["token_gaps_missing"]), (3, 4))

    def test_detect_full_span_stall(self):
        row = dict(token_ns=[NS, 2*NS, 102*NS])
        r = itl.overlaps([row], dict(start_ns=4*NS, token_ns=[98*NS], queued_ms=6))
        self.assertEqual(r["touching_ms"]["max"], 100)
        self.assertEqual(r["enclosed_ms"]["n"], 0)
        self.assertEqual(r["wait_first_token_ms"], 94)

    def test_slot_samples_match_actual_jobs_and_request_lifetimes(self):
        rows = [dict(job=100+i, model="test", prompt=3500 if i == 7 else 47,
                     start_ns=0, headers_ns=1, done_ns=100) for i in range(12)]
        slots = [dict(id=i, job=row["job"], is_processing=True, model="test", precision="bf16",
                      kv_cache="bf16", loaded=True, speculative=False, prompt_tokens=row["prompt"],
                      state="prefill" if i == 7 else "decode") for i, row in enumerate(rows[:8])]
        shot = dict(start_ns=10, end_ns=11, slots=slots)

        def proof(*shots):
            return itl.slot_proof(shots, copy.deepcopy(rows), "mixed")

        full = proof(shot)
        self.assertTrue(full["original_eight_observed_together"] and full["full_during_all_responses"])
        swapped = copy.deepcopy(shot)
        swapped["slots"][0]["job"] = rows[8]["job"]
        proof_with_extra = proof(swapped)
        self.assertEqual(proof_with_extra["peak_slots"], 8)
        self.assertFalse(proof_with_extra["original_eight_observed_together"])
        self.assertEqual(proof_with_extra["shorts_decoding_during_long_prefill"], 6)
        self.assertEqual(proof_with_extra["overflow_jobs_observed"], 1)
        for fields in (dict(job=101), dict(id=1), dict(id=True), dict(job=999),
                       dict(kv_cache="unverified"), dict(reused_tokens=1), dict(speculative=True)):
            bad = copy.deepcopy(shot)
            bad["slots"][0].update(fields)
            with self.assertRaises(ValueError):
                proof(bad)
        with self.assertRaises(ValueError):
            proof(dict(shot, start_ns=110, end_ns=120))
        shifted = copy.deepcopy(shot)
        shifted.update(start_ns=20, end_ns=21)
        shifted["slots"][0]["job"], shifted["slots"][1]["job"] = 101, 100
        with self.assertRaises(ValueError):
            proof(shot, shifted)

    def test_cancellation_ack_and_prefix(self):
        es, wire = fixture(self.case, cancel=True)
        cancelled = itl.measure("s0", self.case, es, wire, True)
        ref = itl.measure("s0", self.case, *fixture(self.case))
        itl.same(ref, cancelled, prefix=True)
        cancelled["ids"][1] += 1
        with self.assertRaises(ValueError):
            itl.same(ref, cancelled, prefix=True)
        wire["cancel"]["result"]["ok"] = False
        with self.assertRaises(ValueError):
            itl.measure("s0", self.case, es, wire, True)
        wire["cancel"].update(result=dict(ok=True), after=4)
        with self.assertRaises(ValueError):
            itl.measure("s0", self.case, es, wire, True)

    def test_reject_corrupt_data(self):
        for mutate in (lambda e, w:e[1]["prompt_progress"].update(cache=1),
                       lambda e, w:e[2]["timings"].update(cache_n=1),
                       lambda e, w:e[-1]["timings"].update(cache_n=1),
                       lambda e, w:e[4]["timings"].update(predicted_n=1),
                       lambda e, w:e[-1]["gaudium"].update(method="df-a"),
                       lambda e, w:e[-1]["choices"][0].update(finish_reason="stop"),
                       lambda e, w:w["data_ns"].reverse(),
                       lambda e, w:w["data_ns"].pop()):
            es, wire = fixture(self.case)
            mutate(es, wire)
            with self.assertRaises(ValueError):
                itl.measure("s0", self.case, es, wire)

    def test_complete_captures_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.mkdir()
            b.mkdir()
            capture(a)
            capture(b, 2)
            one, two = itl.replay(a), itl.replay(b)
            self.assertEqual(one[0]["identity_checked"], 5+4*8+2*12+2*8)
            self.assertEqual(one[0]["warnings"], [])
            self.assertEqual(one[0]["groups"]["b8-mixed"]["requests"], 14)
            self.assertEqual(one[0]["waves"]["over-mixed"]["overflow"]["requests"], 4)
            self.assertTrue(one[0]["waves"]["over-mixed"]["slots"]["full_during_all_responses"])
            self.assertEqual(one[0]["waves"]["over-mixed"]["slots"]["overflow_jobs_observed"], 0)
            self.assertEqual(one[0]["wave_requests"], 72)
            cancelled = one[0]["cancellation"]
            self.assertEqual(cancelled["cancelled_slot"], 0)
            self.assertEqual(cancelled["reused_by"], "recovery-00")
            self.assertEqual(cancelled["exact_prefix_tokens"], 4)
            self.assertEqual(cancelled["other_responses_open"], 7)
            self.assertEqual(cancelled["exact_recovery_requests"], 8)
            self.assertEqual(one[0]["waves"]["r1-mixed"]["slots"]["shorts_decoding_during_long_prefill"], 7)
            delta = itl.compare(one, two)["delta_ms"]["b8-mixed"]["client_token_ms"]
            self.assertEqual(delta, dict(p50=1, p95=1, max=1))
            path = b/"over-mixed-11.sse"
            path.write_text(path.read_text().replace('"tokens": [64', '"tokens": [65'))
            with self.assertRaisesRegex(ValueError, "ids mismatch"):
                itl.replay(b)

    def test_missing_proof_and_changed_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture(root)
            itl.write(root / "over-mixed.slots.json", [])
            itl.write(root / "recovery.slots.json", [])
            result = itl.replay(root)[0]
            self.assertIsNone(result["waves"]["over-mixed"]["slots"])
            self.assertIsNone(result["cancellation"]["reused_by"])
            self.assertTrue(any("reuse" in w for w in result["warnings"]))
            self.assertTrue(any("overlapping HTTP responses" in w for w in result["warnings"]))
            request = root / "r1-mixed-00.request.json"
            itl.write(request, dict(itl.read(request), cache_prompt=0))
            with self.assertRaisesRegex(ValueError, "request changed"):
                itl.replay(root)

    def test_external_references(self):
        good = {k:itl.measure(k, c, *fixture(c)) for k, c in self.plan["cases"].items()}
        refs = dict(version=itl.VERSION, source="serial", rows=good)
        itl.refs_ok(self.plan, refs)
        for key, val in (("settings", "changed"), ("prompt", 42), ("ids", []), ("finish", "stop")):
            bad = copy.deepcopy(refs)
            bad["rows"]["long"][key] = val
            with self.assertRaises(ValueError):
                itl.refs_ok(self.plan, bad)


if __name__ == "__main__":
    unittest.main()
