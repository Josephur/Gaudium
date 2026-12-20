"""Exercise the DFusion HTTP check without a device or network."""

import contextlib
from email.message import Message
import io
import json
import re
import threading
from types import SimpleNamespace
import unittest
import urllib.error

from check_dfusion import check, streamed_result


class DFusionCheck(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="demo", max_tokens=64, effort=None, image=True,
                                    wait_steps=0, require_proposals=False, retrieval=None,
                                    compare_k0=False, pairs=0, records=False, apis=False)
        self.requests = []
        self.teacher = False
        self.change = None
        self.bad_count = False

    def call(self, path, body=None):
        if path == "/gaudium/dfusion":
            self.assertIsNone(body)
            state = dict(steps=len(self.requests), buffer=0, dropped=0,
                         active_rank=0, teacher_only=self.teacher,
                         backend="seed", trials=0, goals=[dict(category="code")], error=None)
            return dict(enabled=True, model="demo", state=state)
        self.assertEqual(path, "/v1/chat/completions")
        self.requests.append(body)
        ids = [11, 99 if self.change == len(self.requests) else 22]
        n = 0 if self.teacher or "gaudium_method" in body else 2
        return dict(gaudium=dict(tokens=ids), choices=[dict(index=0, message=dict(content="x"))],
                    usage=dict(prompt_tokens=3, completion_tokens=2, total_tokens=5),
                    timings=dict(draft_n=n, draft_n_accepted=3 if self.bad_count else n, cache_n=0,
                                 predicted_ms=102 if body.get("gaudium_dfusion") else 100))

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check(self.call, self.args)

    def test_exact_with_image_and_explicit_effort(self):
        self.args.require_proposals = True
        self.args.effort = "low"
        self.args.wait_steps = 1
        self.run_check()
        self.assertEqual(len(self.requests), 12)
        for i in range(0, 12, 3):
            target, bypass, enabled = self.requests[i:i + 3]
            self.assertEqual(target["gaudium_method"], "0")
            self.assertFalse(bypass["gaudium_dfusion"])
            self.assertTrue(enabled["gaudium_dfusion"])
            self.assertEqual(target["messages"], enabled["messages"])
            self.assertEqual(target["seed"], enabled["seed"])
            self.assertEqual(enabled["reasoning_effort"], "low")
        self.assertEqual(self.requests[2]["gaudium_dfusion_category"], "code")
        self.assertNotIn("gaudium_dfusion_category", self.requests[5])
        self.assertGreater(self.requests[5]["temperature"], 0)
        self.assertIsInstance(self.requests[8]["messages"][0]["content"], list)
        self.assertEqual(self.requests[2], self.requests[-1])

    def test_token_mismatch_fails_even_if_text_matches(self):
        self.change = 6
        with self.assertRaisesRegex(ValueError, "prose enabled.*index 1"):
            self.run_check()

    def test_passive_progress_cannot_hide_dropped_training_examples(self):
        self.args.wait_steps = 1
        self.args.pairs = 2
        def serve(path, body=None):
            reply = self.call(path, body)
            if body is None:
                reply["state"]["dropped"] = 9 + (64 if self.requests else 0)
            return reply
        with contextlib.redirect_stdout(io.StringIO()) as log:
            check(serve, self.args)
        self.assertIn("64 dropped during check", log.getvalue())
        self.requests.clear()
        self.args.require_no_drops = True
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "dropped 64"):
            check(serve, self.args)

    def test_record_schema_checks_sampling_without_labelling_the_image_as_json(self):
        self.args.records = True
        def serve(path, body=None):
            reply = self.call(path, body)
            if not body:
                reply["state"]["goals"] = [dict(category="json")]
            return reply

        with contextlib.redirect_stdout(io.StringIO()):
            check(serve, self.args)
        self.assertEqual(len(self.requests), 12)
        first, sampled, image, after = self.requests[2::3]
        self.assertIn("501", first["messages"][0]["content"])
        self.assertEqual(first["gaudium_dfusion_category"], "json")
        self.assertEqual(sampled["gaudium_dfusion_category"], "json")
        self.assertEqual(first["temperature"], 0)
        self.assertGreater(sampled["temperature"], 0)
        self.assertNotIn("gaudium_dfusion_category", image)
        self.assertEqual(first, after)

    def test_alternating_latency_excludes_warmup_and_compares_every_token(self):
        self.args.image = False
        self.args.pairs = 2
        with contextlib.redirect_stdout(io.StringIO()) as log:
            check(self.call, self.args)
        self.assertEqual(len(self.requests), 14)
        self.assertEqual([r.get("gaudium_dfusion") for r in self.requests[:7]],
                         [None, False, True, False, True, True, False])
        self.assertIn("code decode over 2 pairs", log.getvalue())
        self.assertIn("median change +2.00%", log.getvalue())
        self.requests.clear()
        self.change = 14
        with self.assertRaisesRegex(ValueError, "prose bypass diverged"):
            self.run_check()

    def test_paired_latency_requires_cold_prefixes(self):
        self.args.pairs = 1
        def cached(path, body=None):
            reply = self.call(path, body)
            if body:
                reply["timings"]["cache_n"] = 1
            return reply
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "cached"):
            check(cached, self.args)

    def test_target_only_counts_and_proposal_requirement(self):
        self.teacher = True
        self.args.image = False
        self.run_check()
        self.args.require_proposals = True
        with self.assertRaisesRegex(ValueError, "no proposals"):
            self.run_check()
        self.bad_count = True
        with self.assertRaisesRegex(ValueError, "invalid proposal counts"):
            self.run_check()

    def test_wrong_model_stops_before_sending_requests(self):
        self.args.model = "other"
        with self.assertRaisesRegex(ValueError, "belongs to demo"):
            self.run_check()
        self.assertFalse(self.requests)

    def test_retrieval_checks_total_length_and_codes_without_claiming_unmeasured_parity(self):
        self.args.retrieval = 8192
        self.args.image = True
        def serve(path, body=None):
            if body is None:
                return self.call(path)
            image, message = body["messages"][0]["content"]
            self.assertEqual(image["type"], "image_url")
            text = message["text"]
            words = text.split()
            n = 100 + len(words)
            if path == "/gaudium/count_tokens":
                return dict(n_prompt_tokens=n, fits=True, max_tokens=64)
            self.assertEqual(n, self.args.retrieval)
            reply = self.call(path, body)
            found = re.findall(r"vault code is (\d+)\.", text)
            self.assertEqual(len(set(found)), 3)
            reply["choices"][0]["message"]["content"] = " ".join(found)
            reply["usage"].update(prompt_tokens=n, total_tokens=n + 2)
            reply["timings"]["cache_n"] = 0
            return reply

        with contextlib.redirect_stdout(io.StringIO()) as log:
            check(serve, self.args)
        self.assertNotIn("IDs matched", log.getvalue())
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(self.requests[-1]["gaudium_dfusion"])
        self.args.compare_k0 = True
        with contextlib.redirect_stdout(io.StringIO()) as log:
            check(serve, self.args)
        self.assertIn("IDs matched", log.getvalue())
        self.assertEqual(self.requests[1]["gaudium_method"], "0")
        self.assertEqual(self.requests[2]["messages"], self.requests[1]["messages"])

        def wrong_order(path, body=None):
            reply = serve(path, body)
            if "choices" in reply:
                msg = reply["choices"][0]["message"]
                msg["content"] = " ".join(reversed(msg["content"].split()))
            return reply

        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "in order"):
            check(wrong_order, self.args)


class ParallelTeachers(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="demo", max_tokens=32, clients=4, effort=None, wait_steps=1)
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(self.args.clients, timeout=5)
        self.calls = []
        self.trained = {"code": 2, "prose": 5}
        self.source = "assistant"
        self.teacher = True
        self.fault = None

    def call(self, path, body=None):
        if path == "/gaudium/dfusion":
            goals = [dict(category=key, trained=n) for key, n in self.trained.items()]
            state = dict(backend="seed", teacher_only=self.teacher, steps=sum(self.trained.values()),
                         phase="learning", source=self.source, modes="passive", active_rank=0,
                         error=None, goals=goals, buffer=0, dropped=0)
            return dict(model="demo", enabled=True, state=state)
        self.assertEqual(path, "/v1/chat/completions")
        self.barrier.wait()
        enabled = body.get("gaudium_dfusion")
        i = body["seed"] - 8120
        ids = [i] * (i + 2)
        if self.fault == "token" and enabled is False:
            ids[1] = 23
        with self.lock:
            self.calls.append(body)
            if enabled:
                key = body["gaudium_dfusion_category"]
                self.trained["prose" if self.fault == "category" else key] += len(ids) - 1
            elif self.fault == "privacy" and enabled is False:
                self.trained["code"] += len(ids) - 1
        return dict(gaudium=dict(tokens=ids), choices=[dict(index=0)],
                    usage=dict(prompt_tokens=8, completion_tokens=len(ids), total_tokens=8 + len(ids)),
                    timings=dict(draft_n=0, draft_n_accepted=0))

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check(self.call, self.args)

    def test_concurrent_opt_ins_count_each_reply_without_its_anchor(self):
        self.run_check()
        self.assertEqual(self.trained, {"code": 6, "prose": 11})
        for i in range(self.args.clients):
            calls = [q for q in self.calls if q["seed"] == 8120 + i]
            self.assertEqual(calls[0]["gaudium_method"], "0")
            self.assertEqual([q["gaudium_dfusion"] for q in calls[1:]], [i % 2 == 0, i % 2 == 1])
            self.assertEqual(len({q["temperature"] for q in calls}), 1)
            self.assertEqual(sum("gaudium_dfusion_category" in q for q in calls), 1)
        self.assertEqual({q["temperature"] for q in self.calls}, {0, 0.65})

    def test_catches_lost_isolation_and_wrong_ids(self):
        for fault, msg in [("privacy", "more than"), ("category", "wrong category"),
                           ("token", "diverged")]:
            self.fault = fault
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, msg):
                self.run_check()

    def test_progress_requires_an_isolated_teacher_and_assistant_only_permission(self):
        self.teacher = False
        with self.assertRaisesRegex(ValueError, "parallel Direct teacher"):
            self.run_check()
        self.teacher = True
        self.source = "both"
        with self.assertRaisesRegex(ValueError, "assistant-only"):
            self.run_check()
        self.assertFalse(self.calls)


class StreamingControls(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="demo", max_tokens=32, apis=True, wait_steps=1,
                                    require_proposals=False)
        self.state = dict(backend="seed", teacher_only=False, steps=0,
                          active_rank=0, error=None, goals=[dict(category="code")],
                          buffer=0, dropped=0, modes="idle", source="assistant", read_only=False, lock="open")
        self.queries = []
        self.invalid = 0
        self.wrong_ids = False
        self.train_on_bypass = False
        self.wrong_status = False

    def call(self, path, body=None):
        if not body:
            self.assertEqual(path, "/gaudium/dfusion")
            return dict(model="demo", enabled=True, state=self.state.copy())
        mode = body.get("gaudium_dfusion", "target")
        if mode is None or body.get("gaudium_dfusion_category") == "unknown category" or (
                mode is False and "gaudium_dfusion_category" in body):
            self.invalid += 1
            raise urllib.error.HTTPError(path, 500 if self.wrong_status else 400, "bad",
                                         {}, io.BytesIO(b"invalid DFusion request"))
        self.queries.append((path, body))
        if (mode is True and self.state["source"] == "assistant") or (
                mode is False and self.train_on_bypass):
            self.state["steps"] += 1
        ids = [1, 3] if self.wrong_ids and mode is False else [1, 2]
        return dict(gaudium=dict(tokens=ids), timings=dict(draft_n=0, draft_n_accepted=0))

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check(self.call, self.args)

    def test_each_generation_api_has_an_independent_control_and_two_streams(self):
        self.run_check()
        self.assertEqual((len(self.queries), self.invalid, self.state["steps"]), (15, 15, 5))
        paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses",
                 "/v1/completions", "/completion"]
        for i, path in enumerate(paths):
            calls = self.queries[i * 3:i * 3 + 3]
            self.assertEqual([p for p, _ in calls], [path] * 3)
            base, off, on = [b for _, b in calls]
            self.assertEqual([b["stream"] for _, b in calls], [False, True, True])
            self.assertEqual(base["gaudium_method"], "0")
            self.assertFalse(off["gaudium_dfusion"])
            self.assertNotIn("gaudium_dfusion_category", off)
            self.assertTrue(on["gaudium_dfusion"])
            self.assertEqual(on["gaudium_dfusion_category"], "code")
            key = {"/v1/responses": "max_output_tokens", "/completion": "n_predict"}
            self.assertEqual(on[key.get(path, "max_tokens")], 32)
        self.assertFalse(self.queries[6][1]["store"])

    def test_catches_bypass_capture_and_wrong_ids(self):
        self.train_on_bypass = True
        with self.assertRaisesRegex(ValueError, "unexpectedly contributed"):
            self.run_check()
        self.train_on_bypass = False
        self.wrong_ids = True
        with self.assertRaisesRegex(ValueError, "bypass diverged.*index 1"):
            self.run_check()

    def test_streaming_checks_count_only_new_drops(self):
        self.args.require_no_drops = True
        self.state["dropped"] = 23
        self.run_check()
        self.queries.clear()
        def serve(path, body=None):
            if body and body.get("gaudium_dfusion") is True:
                self.state["dropped"] += 1
            return self.call(path, body)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "dropped 5"):
            check(serve, self.args)

    def test_progress_needs_consent_and_synthetic_mode_still_allows_parity(self):
        self.state["source"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "progress checks"):
            self.run_check()
        self.assertFalse(self.queries)
        self.args.wait_steps = 0
        self.wrong_status = True
        with self.assertRaisesRegex(ValueError, "HTTP 500"):
            self.run_check()
        self.wrong_status = False
        self.run_check()
        self.assertEqual(self.state["steps"], 0)

    def test_stream_telemetry_must_occur_once_and_errors_cannot_hide_behind_it(self):
        def stream(*events):
            raw = b"event: message\n" + b"".join(
                b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            body = io.BytesIO(raw + b"data: [DONE]\n\n")
            body.headers = Message()
            body.headers["Content-Type"] = "text/event-stream; charset=utf-8"
            return body

        result = dict(gaudium=dict(tokens=[1, 2]))
        self.assertEqual(streamed_result(stream({}, result)), result)
        self.assertEqual(streamed_result(stream(dict(response=result))), result)
        for events in [({},), (result, result), (result, dict(type="response.failed"))]:
            with self.assertRaises(ValueError):
                streamed_result(stream(*events))
