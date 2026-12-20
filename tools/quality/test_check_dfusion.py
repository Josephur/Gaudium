"""Exercise the DFusion HTTP check without a device or network."""

import contextlib
import io
import re
from types import SimpleNamespace
import unittest

from check_dfusion import check


class DFusionCheck(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="demo", max_tokens=64, effort=None, image=True,
                                    wait_steps=0, require_proposals=False, retrieval=None,
                                    compare_k0=False, pairs=0, records=False)
        self.requests = []
        self.teacher = False
        self.change = None
        self.bad_count = False

    def call(self, path, body=None):
        if path == "/gaudium/dfusion":
            self.assertIsNone(body)
            state = dict(steps=len(self.requests), active_rank=0, teacher_only=self.teacher,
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
