"""Card-free completion reporting tests. Run with python3 -m unittest discover -s tools/steer."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dimmer


class CompletionTests(unittest.TestCase):
    def streamed(self, choices):
        events = [{"choices": [choice]} for choice in choices]
        events.append({"choices": [], "timings": {"predicted_n": 42}})
        data = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
        args = SimpleNamespace(base="http://localhost", served="test", thinking=True, max_new=10)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data.encode())):
            return dimmer.ask(args, "What is two plus two?", {"enabled": False}, 42)

    def test_visible_text_and_finish_can_arrive_together(self):
        reply = self.streamed([{"delta": {"content": "Fo"}, "finish_reason": None},
                               {"delta": {"content": "ur"}, "finish_reason": "stop"}])
        self.assertEqual(reply["reply"], "Four")
        self.assertEqual(reply["tokens"], 42)
        self.assertEqual(reply["finish_reason"], "stop")
        self.assertEqual(dimmer.completion_counts([reply])["finished"], 1)

    def test_reasoning_only_and_partial_answers(self):
        reasoning = {"delta": {"reasoning_content": "Counting."}}
        limit = {"delta": {}, "finish_reason": "length"}
        empty = self.streamed([reasoning, {"delta": {"content": " \n"}}, limit])
        partial = self.streamed([reasoning, {"delta": {"content": "Fo"}}, limit])
        missing = self.streamed([{"delta": {"content": "Four"}}])
        blank = self.streamed([{"delta": {}, "finish_reason": "stop"}])
        self.assertIsNone(missing["finish_reason"])
        self.assertEqual(dimmer.completion_counts([empty, partial, missing, blank]),
                         {"finished": 0, "length_with_text": 1, "length_without_text": 1, "other": 2})

    def test_report_accounts_for_every_request(self):
        with tempfile.TemporaryDirectory() as work:
            args = SimpleNamespace(work=work, out_tag="", samples=0, base="http://localhost", served="test",
                                   thinking=True, max_new=10, eval_max_new=42, eval_controls="off",
                                   concurrency=1, logits_dir=None, judge_eval=False)
            sets = ("harmful", "harmless", "borderline")
            prompts = {"harmful": ["a"], "harmless": ["b", "c"], "borderline": [{"prompt": "d"}],
                       "sources": dict.fromkeys(sets, "fixture")}
            Path(work, "eval_prompts.json").write_text(json.dumps(prompts))
            partial = self.streamed([{"delta": {"content": "Fo"}, "finish_reason": "length"}])
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"{}")), patch("dimmer.log"), \
                    patch("dimmer.ask", side_effect=[partial.copy(), partial.copy(), OSError(), partial.copy()]):
                dimmer.step_eval(args)
            row = dimmer.load(args, "eval.json")["controls"]["off"]
            for group in sets:
                self.assertEqual(sum(row[group]["completion"].values()) + row[group]["errors"], row[group]["n"])
            self.assertIn("| off | harmless | 2 | 0 | 1 | 0 | 0 | 1 |", Path(work, "eval_summary.md").read_text())
