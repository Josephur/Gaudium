"""Card-free tests of the check at a model's longest prompt."""
import argparse
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from direct_prefill import KEYS, fixture
from max_context import SUFFIX, judge, loaded, longest, run, summary

FORMATS = dict(drafter="DSpine", weights="FP8", cache="BF16 keys, FP8 values", head="FP8", draft_format="FP8")
LINE = "[gaudium] Direct DSpine: FP8 weights, K/V: BF16 keys, FP8 values, output layer: FP8, drafter: FP8\n"
MATRIX = "[gaudium]       W_lm8                           1212.50 MiB  x1\n[gaudium]       ds_W_lm      2425.00 MiB  x1\n"


def row(drafts, head="FP8", ids=range(160), **more):
    return dict(dict(model="q38", build="abc", context=262144, reply=160, request="r", formats=dict(FORMATS, head=head),
                     drafts=drafts, prompt=261856, expected_prompt=261856, cached=0, ids=list(ids),
                     hits=dict.fromkeys(KEYS, True), drafted=90 * drafts, accepted=40 * drafts), **more)


class TestMaxContext(unittest.TestCase):
    def test_prompt_reply_and_reserve_fill_the_context(self):
        self.assertEqual([longest(n, 160) for n in (262144, 40960)], [261856, 40672])
        for context, reply in ((288, 160), (4096, 0)):
            with self.assertRaises(ValueError):
                longest(context, reply)

    def test_the_log_must_name_the_wanted_formats(self):
        log = LINE + MATRIX + "[gaudium] HBM plan by part: 48.98 GiB in 5406 buffers\n"
        found = loaded(log + log, FORMATS)
        self.assertEqual((found["plan_gib"], found["matrix_mib"]), (48.98, {"W_lm8": 1212.5}))
        routed = "[gaudium] Direct DFlash2: FP8 weights (from FP8 on disk), K/V: BF16, output layer: BF16, drafter: BF16\n"
        wanted = dict(drafter="DFlash2", weights="FP8", cache="BF16", head="BF16", draft_format="BF16")
        self.assertEqual(loaded(routed, wanted)["cache"], "BF16")
        bf16 = LINE.replace("layer: FP8", "layer: BF16")
        for text in ("", bf16, LINE + bf16, LINE.replace(", drafter: FP8", ""), LINE + MATRIX.replace("W_lm8 ", "W_lm  ")):
            with self.assertRaises(ValueError):
                loaded(text, FORMATS)

    def test_the_prompt_ends_with_its_question(self):
        prompt = fixture(8192, lambda _: 8192, SUFFIX)
        self.assertTrue(prompt.endswith(SUFFIX))
        self.assertTrue(all(prompt.count(code) == 1 for code in KEYS.values()))

    def test_a_reply_is_read_with_its_codes(self):
        reply = dict(timings=dict(prompt_n=9, cache_n=0, prompt_per_second=1.0, predicted_per_token_ms=2.0, draft_n=7, draft_n_accepted=3),
                     gaudium=dict(tokens=[1, 2]), choices=[dict(message=dict(content="594238, 731964, 1286157"))])
        got = summary(reply, 9, True)
        self.assertEqual((got["ids"], got["drafted"], list(got["hits"].values())), ([1, 2], 7, [True, True, False]))

    def ask(self, tokens, drafted, text=" ".join(KEYS.values())):
        """One run against a server that answers with so many tokens, and drafts so many when it may."""
        asked = []

        def server(_, path, body):
            if path == "/gaudium/count_tokens":
                return dict(n_prompt_tokens=8192 - 288)
            asked.append(body)
            return dict(timings=dict(prompt_n=8192 - 288, cache_n=0, prompt_per_second=1.0, predicted_per_token_ms=1.0,
                                     draft_n=0 if "gaudium_draft_tokens" in body else drafted, draft_n_accepted=0),
                        gaudium=dict(tokens=list(range(tokens))), choices=[dict(message=dict(content=text))])
        with tempfile.TemporaryDirectory() as folder, mock.patch("max_context.read_json", server), redirect_stdout(io.StringIO()):
            log, out = Path(folder, "log"), Path(folder, "rows")
            log.write_text(LINE)
            try:
                run(argparse.Namespace(server="", model="m", context=8192, reply=160, log=log, output=out, build="b", **FORMATS))
            finally:
                self.rows = [json.loads(line) for line in out.read_text().splitlines()]
        return asked

    def test_a_run_asks_twice_and_stops_when_it_is_partial(self):
        plain, drafted = self.ask(160, 30)
        self.assertEqual(plain.pop("gaudium_draft_tokens"), "off")
        self.assertEqual(plain, drafted)
        self.assertEqual((plain["max_tokens"], plain["cache_prompt"], plain["temperature"], plain["ignore_eos"]), (160, False, 0, True))
        self.assertTrue(judge(self.rows)[1])
        for (tokens, drafts), kept in {(159, 30): 1, (160, 0): 2}.items():
            with self.assertRaises(SystemExit):
                self.ask(tokens, drafts)
            self.assertEqual(len(self.rows), kept)
        self.ask(160, 30, "no codes")   # a finished run, which the verdict fails
        self.assertFalse(judge(self.rows)[1])

    def test_equal_pairs_pass_and_two_heads_may_part(self):
        other = [*range(50), 7, *range(51, 160)]
        lines, good = judge([row(False), row(True), row(False, "BF16", other), row(True, "BF16", other)])
        self.assertTrue(good, lines)
        self.assertIn("part at token 50", lines[-1])

    def test_every_fault_fails(self):
        other = [*range(159), 7]
        for bad in (dict(ids=other), dict(ids=list(range(159))), dict(drafted=0), dict(cached=4096), dict(prompt=261855),
                    dict(prompt=249988, expected_prompt=249988), dict(request="s"), dict(hits=dict(dict.fromkeys(KEYS, True), Fern=False))):
            lines, good = judge([row(False), row(True, **bad)])
            self.assertFalse(good, bad)
            self.assertTrue(lines[0].startswith("FAIL"), lines)
        self.assertFalse(judge([row(False, drafted=8), row(True)])[1])
        self.assertFalse(judge([row(True)])[1])
        self.assertFalse(judge([])[1])

    def test_one_head_beside_two_drafter_formats_gives_one_reply(self):
        def pair(ids):
            rows = [copy.deepcopy(row(d, ids=ids)) for d in (False, True)]
            for r in rows:
                r["formats"]["draft_format"] = "BF16"
            return rows
        self.assertTrue(judge([row(False), row(True), *pair(range(160))])[1])
        self.assertFalse(judge([row(False), row(True), *pair([*range(159), 7])])[1])


if __name__ == "__main__":
    unittest.main()
