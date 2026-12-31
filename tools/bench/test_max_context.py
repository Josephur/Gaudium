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

import max_context
from direct_prefill import KEYS, fixture
from max_context import SUFFIX, evidence, judge, live_faults, log_faults, longest, run

PLAN = json.loads(Path(__file__).with_name("qwen3_head_max.json").read_text())
BUILD = "9b32747d4fa3d5c420106bf42b1100cd1c8880b2"
SERVER = "http://127.0.0.1:8206"
CODES = "594238, 731964, 286157\nThe keeper found a map."


def said(load, **desc):
    """What a server says of a load, in the words of a real one."""
    readout = "FP8 readout (--lm-head fp8), BF16 embedding" if load["head"] == "FP8" else "BF16 embedding and readout"
    return dict(state="ready", mock=False, resident=load["model"], model=load["model"], n_ctx=load["context"], startup_s=30.1,
                build=f"gaudium-rust 0.0.3 ({BUILD[:12]}, OpenRattle, unproved link)", context_budget=dict(slots=1),
                model_desc=dict(dict(checkpoint=load["checkpoint"],
                                     precision=dict(weights=f"FP8 matrices, {readout}", kv=load["cache"], state="F32", drafter=load["draft_format"]),
                                     drafter=dict(kind=load["drafter"].lower(), checkpoint=load["draft_checkpoint"])), **desc))


def log(load):
    name = "W_lm8                           1212.50" if load["head"] == "FP8" else "W_lm                            2425.00"
    return (f"[server] listening on http://127.0.0.1:8206/ (models: {load['model']}, lazy=false, idle_park=300s, ui=none)\n"
            f"[gaudium] Direct {load['drafter']}: FP8 weights, K/V: {load['cache']}, output layer: {load['head']}, drafter: {load['draft_format']}\n"
            f"[gaudium] HBM plan by part: 48.98 GiB in 5406 buffers\n[gaudium]       {name} MiB  x1\n"
            "[gaudium]       ds_W_lm                         2425.00 MiB  x1\n")


def answer(load, drafts, ids=range(160), text=CODES, **timings):
    ids = list(ids)
    cache = "BF16 K/V" if load["cache"] == "BF16" else load["cache"]
    kind, short = load["drafter"].lower(), "ds-ap" if load["drafter"] == "DSpine" else "df7p"
    return dict(
        timings=dict(dict(prompt_n=longest(load["context"], 160), cache_n=0, predicted_n=len(ids), draft_n=90 * drafts, draft_n_accepted=40 * drafts), **timings),
        gaudium=dict(tokens=ids, method=short if drafts else "0", engine_method=f"{kind + ' K=15,7' if drafts else 'K=0'} Direct FP8 ({cache})"),
        choices=[dict(message=dict(content=text))])


def row(name, drafts, **more):
    load = PLAN["loads"][name]
    a = answer(load, drafts, **more)
    return dict(load=name, drafts=drafts, request="r", server=SERVER, log=evidence(log(load)), live=dict(before=said(load), after=said(load)),
                timings=a["timings"], gaudium=a["gaudium"], text=a["choices"][0]["message"]["content"])


def rows(*models):
    return [row(name, drafts) for name, load in PLAN["loads"].items() if not models or load["model"] in models for drafts in (False, True)]


NAME = "q38-fp8-dspine-fp8"
LOAD = PLAN["loads"][NAME]


class TestMaxContext(unittest.TestCase):
    def verdict(self, some, models=("q38",)):
        lines, good = judge(some, PLAN, BUILD, models)
        self.assertEqual(good, not any(line.startswith("FAIL") for line in lines), lines)
        return lines, good

    def test_prompt_reply_and_reserve_fill_the_context(self):
        self.assertEqual([longest(n, 160) for n in (262144, 40960)], [261856, 40672])
        for context, reply in ((288, 160), (4096, 0)):
            with self.assertRaises(ValueError):
                longest(context, reply)

    def test_the_prompt_ends_with_its_question(self):
        prompt = fixture(8192, lambda _: 8192, SUFFIX)
        self.assertTrue(prompt.endswith(SUFFIX))
        self.assertTrue(all(prompt.count(code) == 1 for code in KEYS.values()))

    def test_the_whole_plan_passes_and_nothing_less(self):
        everything = rows()
        self.assertEqual(len(everything), 16)
        self.assertTrue(self.verdict(everything, None)[1])
        for i in range(len(everything)):
            self.assertFalse(self.verdict(everything[:i] + everything[i + 1:], None)[1])
        self.assertFalse(self.verdict([], None)[1])
        self.assertTrue(self.verdict(rows("q38"))[1])
        self.assertFalse(self.verdict(rows("q38"), ("q38", "q99"))[1])
        self.assertFalse(self.verdict(rows("q38") + rows("q36"))[1])
        self.assertFalse(self.verdict(rows("q38") + rows("q38")[:1])[1])

    def test_the_published_rows_pass(self):
        published = Path(__file__).parents[2] / "docs/measurements/qwen3-head-max/rows.jsonl"
        lines, good = judge([json.loads(line) for line in published.read_text().splitlines()], PLAN, BUILD)
        self.assertTrue(good, lines)

    def test_an_output_layer_alone_is_unpaired(self):
        lines, good = self.verdict([row(NAME, False), row(NAME, True)])
        self.assertFalse(good)
        self.assertIn(f"FAIL {NAME} against the other output layer: unpaired", lines)

    def test_the_server_must_name_the_planned_load(self):
        self.assertEqual(live_faults(said(LOAD), LOAD, BUILD), [])
        other = said(PLAN["loads"]["q38-bf16-dspine-fp8"])
        self.assertEqual(len(live_faults(other, LOAD, BUILD)), 1)   # a server with the other output layer
        for change in (dict(resident="x"), dict(model="x"), dict(n_ctx=131072), dict(mock=True), dict(state="loading"), dict(build="gaudium-rust 0.0.3"),
                       dict(build="gaudium-rust 0.0.3 (cb870265b1ad)"), dict(context_budget=dict(slots=2)), dict(model_desc=None)):
            self.assertTrue(live_faults(dict(said(LOAD), **change), LOAD, BUILD), change)
        for change in (dict(checkpoint="Qwen3.8-27B"), dict(drafter=dict(kind="dflash2", checkpoint=LOAD["draft_checkpoint"])),
                       dict(drafter=dict(kind="dspine", checkpoint="x")), dict(precision=dict(said(LOAD)["model_desc"]["precision"], kv="BF16")),
                       dict(precision=dict(said(LOAD)["model_desc"]["precision"], drafter="BF16"))):
            self.assertEqual(len(live_faults(said(LOAD, **change), LOAD, BUILD)), 1, change)

    def test_the_log_must_show_the_load_its_matrix_and_its_server(self):
        good = log(LOAD)
        self.assertEqual(log_faults(evidence(good + good), LOAD, SERVER), [])
        without = "\n".join(line for line in good.splitlines() if " W_lm8" not in line)
        other = log(PLAN["loads"]["q38-bf16-dspine-fp8"])
        for text in ("", without, other, good + other, good.replace("8206", "8207"), good.replace("models: q38", "models: q36"),
                     good.replace(", drafter: FP8", ""), good.replace("W_lm8 ", "W_lm  ")):
            self.assertTrue(log_faults(evidence(text), LOAD, SERVER), text)

    def test_judge_reads_the_saved_evidence_again(self):
        def spoiled(change):
            some = copy.deepcopy(rows("q38"))
            change(next(r for r in some if r["load"] == NAME and r["drafts"]))
            return self.verdict(some)[1]
        bf16 = PLAN["loads"]["q38-bf16-dspine-fp8"]
        self.assertTrue(spoiled(lambda r: None))
        self.assertFalse(spoiled(lambda r: r["live"].update(before=said(bf16), after=said(bf16))))
        self.assertFalse(spoiled(lambda r: r["live"]["after"].update(startup_s=9)))
        self.assertFalse(spoiled(lambda r: r.update(log=evidence(log(bf16)))))
        self.assertFalse(spoiled(lambda r: r.update(server="http://127.0.0.1:8090")))
        self.assertFalse(spoiled(lambda r: r.update(request="s")))
        self.assertFalse(judge(rows("q38"), PLAN, "c" * 40, ("q38",))[1])

    def test_the_codes_stand_on_the_first_line_in_order(self):
        def passes(text):
            return self.verdict([row(r["load"], r["drafts"], text=text) for r in rows("q38")])[1]
        for text in (CODES, "\n594238 731964 286157", "594238, 731964, 286157", "594238,731964,286157."):
            self.assertTrue(passes(text), text)
        for text in ("000000 000000 000000\nIn the story, the keeper found 286157, 594238 and 731964.", "731964, 594238, 286157\n",
                     "594238, 731964\n286157", "594238, 731964, 286157, 111111", "The codes are not 594238, 731964, 286157.", "594238, 731964, not 286157",
                     "594238731964286157", "-594238, 731964, 286157", "1594238, 731964, 286157", "", None):
            self.assertFalse(passes(text), text)

    def test_a_faulty_reply_fails(self):
        def spoiled(drafts, **change):
            return self.verdict([row(r["load"], r["drafts"], **(change if r["load"] == NAME and r["drafts"] == drafts else {})) for r in rows("q38")])[1]
        other = [*range(159), 7]
        for change in (dict(ids=other), dict(ids=range(159)), dict(draft_n=0), dict(cache_n=4096), dict(prompt_n=261855), dict(predicted_n=161)):
            self.assertFalse(spoiled(True, **change), change)
        self.assertFalse(spoiled(False, draft_n=8))
        for drafts, method, ran in ((True, "0", "K=0 Direct FP8 (BF16 keys, FP8 values)"), (True, "df7p", "dflash2 K=7 Direct FP8 (BF16 keys, FP8 values)"),
                                    (True, "ds-ap", "dspine K=15,7 Direct FP8 (BF16 K/V)"), (False, "ds-ap", "dspine K=15,7 Direct FP8 (BF16 keys, FP8 values)")):
            some = rows("q38")
            next(r for r in some if r["load"] == NAME and r["drafts"] == drafts)["gaudium"].update(method=method, engine_method=ran)
            self.assertFalse(self.verdict(some)[1], ran)

    def test_two_output_layers_may_part_and_two_drafter_formats_may_not(self):
        other = [*range(50), 7, *range(51, 160)]

        def with_other(names, models):
            return self.verdict([row(r["load"], r["drafts"], ids=other if r["load"] in names else range(160)) for r in rows(*models)], models)
        lines, good = with_other(["q38-bf16-dspine-fp8"], ("q38",))
        self.assertTrue(good, lines)
        self.assertTrue(any("part at token 50" in line for line in lines))
        self.assertTrue(with_other(["q3b-bf16-dspine-fp8", "q3b-bf16-dspine-bf16"], ("q3b",))[1])
        self.assertFalse(with_other(["q3b-bf16-dspine-fp8"], ("q3b",))[1])

    def test_every_comparison_needs_the_same_prompt(self):
        """The same replies to two prompts prove nothing, between output layers and between formats of a drafter."""
        for names in (("q3b-bf16-dspine-fp8", "q3b-fp8-dspine-fp8"), ("q3b-bf16-dspine-fp8", "q3b-bf16-dspine-bf16")):
            some = rows("q3b")
            for r in some:
                if r["load"] in names:
                    r["request"] = "s"
            lines, good = self.verdict(some, ("q3b",))
            self.assertFalse(good)
            self.assertEqual(sum("the prompts differ" in line for line in lines), 2, lines)

    def ask(self, server_load=LOAD, **more):
        """One run of the FP8 load against a server that has `server_load`."""
        asked = []

        def server(_, path, body):
            if path == "/gaudium/count_tokens":
                return dict(n_prompt_tokens=8192 - 288)
            asked.append(body)
            return answer(small, "gaudium_draft_tokens" not in body, **more)
        small = dict(LOAD, context=8192)
        plan = dict(PLAN, loads={NAME: small})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(max_context, "read_json", server), redirect_stdout(io.StringIO()), \
                mock.patch.object(max_context, "live", lambda _: said(dict(server_load, context=8192))):
            text, out = Path(folder, "log"), Path(folder, "rows")
            text.write_text(log(LOAD))
            try:
                run(argparse.Namespace(server=SERVER, load=NAME, log=text, output=out, build=BUILD), plan)
            finally:
                self.rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
        return asked

    def test_a_run_asks_twice_and_stops_when_it_is_not_as_planned(self):
        plain, drafted = self.ask()
        self.assertEqual(plain.pop("gaudium_draft_tokens"), "off")
        self.assertEqual(plain, drafted)
        self.assertEqual((plain["max_tokens"], plain["cache_prompt"], plain["temperature"], plain["ignore_eos"]), (160, False, 0, True))
        for change, kept in ((dict(ids=range(159)), 1), (dict(draft_n=0), 2)):
            with self.assertRaises(SystemExit):
                self.ask(**change)
            self.assertEqual(len(self.rows), kept)
        self.ask(text="no codes")   # a finished run, which the verdict fails
        self.assertEqual(len(self.rows), 2)
        with self.assertRaises(SystemExit):   # the FP8 log beside a server with a BF16 output layer
            self.ask(PLAN["loads"]["q38-bf16-dspine-fp8"])
        self.assertEqual(self.rows, [])


if __name__ == "__main__":
    unittest.main()
