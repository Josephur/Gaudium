"""Tests of mixer_costs.py on made-up records (run from the repository root: python3 -m unittest)."""

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mixer_costs as mc  # noqa: E402

KINDS = {"index": (4, 2000.0), "scan+select": (16, 60000.0), "gather+attention": (16, 76000.0), "recurrent": (4, 14000.0)}
ROLES = {"scan+select": {"scan": [10000.0, 50000.0], "select": [9000.0, 45000.0]},
         "gather+attention": {"gather": [20000.0, 60000.0], "attention": [5000.0, 30000.0]},
         "recurrent": {"recurrent": [6000.0, 13000.0], "matrix": [500.0, 7000.0]},
         "index": {"index": [1000.0, 2000.0]}}


def records(stage=2, marked=False, scale=1.0, kinds=None, **head):
    """Two equal sequences and their tile."""
    seqs, total = [], 0.0
    for at in range(2):
        out = {}
        for n, (count, wall) in (kinds or KINDS).items():
            out[n] = {"programs": count, "wall_us": wall * scale, "longest_us": wall * scale / count}
            if marked:
                out[n].update(traced=count, whole_lists=0, refused=0, unresolved=0, span_us=wall, idle_us=0.0, roles=copy.deepcopy(ROLES.get(n, {})))
        wall = sum(k["wall_us"] for k in out.values()) + 500.0
        total += wall
        seqs.append({"v": 1, "lane": 0, "pos": 126976, "rows": 4096, "at": at, "marked": marked, "before_experts": 27 + at, "wall_us": wall, "kinds": out})
    tile = {"v": 1, "lane": 0, "pos": 126976, "rows": 4096, "valid": 4096, "ctx": 131072, "marked": marked, "sequences": 2,
            "wall_us": total + 101000.0, "setup_us": 300.0, "sequences_us": total, "experts_us": 100000.0, "between_us": 100.0}
    tile.update(head)
    return stage, seqs, tile


def log(*tiles):
    out = ["some other line"]
    for stage, seqs, tile in tiles:
        out += [f"[MIXER sequence stage {stage}] {json.dumps(s)}" for s in seqs]
        out.append(f"[MIXER tile stage {stage}] {json.dumps(tile)}")
    return out


class Parsing(unittest.TestCase):
    def test_parts_are_disjoint_and_add_up_to_the_wall(self):
        t, = mc.tiles(log(records()))
        p = t.parts()
        self.assertEqual(p["programs"]["scan+select"], 120000.0)
        self.assertEqual((p["submission"], p["unassigned"]), (1000.0, 600.0))
        self.assertAlmostEqual(sum(p["programs"].values()) + sum(v for n, v in p.items() if n != "programs"), t.wall)

    def test_stages_may_interleave(self):
        a, b = log(records(stage=0)), log(records(stage=1))
        mixed = [line for pair in zip(a, b) for line in pair]
        self.assertEqual([t.stage for t in mc.tiles(mixed)], [0, 1])

    def refused(self, lines, text):
        with self.assertRaisesRegex(mc.Refused, text):
            mc.tiles(lines)

    def test_incomplete_or_foreign_records_are_refused(self):
        whole = log(records())
        self.refused(whole[:1] + whole[2:], "lacks records")
        self.refused(whole[:-1], "end inside a tile")
        self.refused(whole + [whole[1][:60]], "no|Expect|Unterm|delim")
        self.refused(["[MIXER sequen"], "cut mixer record")
        self.refused([whole[1].replace('"v": 1', '"v": 2')], "version 2")
        self.refused(log(records(pos=0)), "mixes two tiles")

    def test_a_wall_that_does_not_reconcile_is_refused(self):
        _, _, tile = records()
        self.refused(log(records(wall_us=tile["wall_us"] * 1.1)), "unassigned")
        self.refused(log(records(wall_us=tile["wall_us"] * 0.9)), "unassigned")
        self.refused(log(records(sequences_us=tile["sequences_us"] + 5.0)), "add up")


    def test_only_the_tiles_asked_for_must_reconcile(self):
        bad = records(wall_us=1e6)
        lines = log(bad, records())
        self.refused(lines, "unassigned")
        for s in bad[1]:
            s["pos"] = 0
        bad[2]["pos"] = 0
        self.assertEqual(len(mc.tiles(log(bad, records()), at={126976})), 1)

    def test_a_marked_tile_may_spend_time_between_its_programs(self):
        for marked in (True, False):
            stage, seqs, tile = records(marked=marked)
            for s in seqs:
                s["wall_us"] += 50000.0
            tile["sequences_us"] += 100000.0
            tile["wall_us"] += 100000.0
            if marked:
                self.assertEqual(len(mc.tiles(log((stage, seqs, tile)))), 1)
            else:
                self.refused(log((stage, seqs, tile)), "submission")


    def test_a_marked_tile_cannot_hold_more_program_time_than_sequence_time(self):
        stage, seqs, tile = records(marked=True)
        seqs[0]["kinds"]["recurrent"]["wall_us"] += 50000.0
        self.refused(log((stage, seqs, tile)), "submission")

    def test_an_empty_wall_or_a_missing_field_is_refused(self):
        for wall in (0.0, -1.0, float("nan")):
            self.refused(log(records(wall_us=wall)), "a wall time of")
        stage, seqs, tile = records()
        del tile["setup_us"]
        self.refused(log((stage, seqs, tile)), "setup_us")
        stage, seqs, tile = records()
        del seqs[0]["before_experts"]
        self.refused(log((stage, seqs, tile)), "before_experts")


class Pricing(unittest.TestCase):
    def rows(self, walls, queues=()):
        return mc.price(mc.tiles(log(*walls)), mc.tiles(log(*queues)))

    def test_walls_are_medians_and_bounds_come_from_the_marked_run(self):
        row, = self.rows([records(), records(scale=1.01), records(scale=1.02)], [records(marked=True, scale=1.03)])
        self.assertAlmostEqual(row["programs_us"]["scan+select"]["wall_us"], 121200.0)
        self.assertEqual(row["repeats"], 3)
        self.assertEqual(row["bounds_us"]["scan"], (20000.0, 100000.0))
        self.assertEqual(row["bounds_us"]["gather"], (40000.0, 120000.0))
        stages, stage, order, unknown = mc.ranking([row])[(0, 126976, 4096, 4096, 131072)]
        self.assertEqual((stages, stage, [p for p, _ in order], unknown), ([2], 2, ["gather", "scan", "select", "recurrent"], []))
        text = mc.report([row])
        self.assertIn("(valid 4096)", text[0])
        self.assertIn("n=3, marked n=1", text[0])
        self.assertIn("exposed on the slowest stage (2 of [2] seen)", text[-1])
        self.assertNotIn("unknown", text[-1])

    def test_repeated_marked_runs_widen_the_bounds(self):
        other = records(marked=True)
        for s in other[1]:
            s["kinds"]["scan+select"]["roles"]["scan"] = [9000.0, 55000.0]
        row, = self.rows([records()], [records(marked=True), other])
        self.assertEqual(row["bounds_us"]["scan"], (18000.0, 110000.0))

    def test_what_was_not_seen_is_unknown_and_what_does_not_run_says_so(self):
        row, = self.rows([records()])
        self.assertEqual(row["bounds_us"]["scan"], "no marked run")
        for why, text in (("refused", "room"), ("whole_lists", "whole lists"), ("unresolved", "out of sight")):
            bad = records(marked=True)
            bad[1][1]["kinds"]["scan+select"][why] = 1
            row, = self.rows([records()], [bad])
            self.assertIn(text, row["bounds_us"]["select"])
            self.assertIsInstance(row["bounds_us"]["gather"], tuple)
        short = {n: k for n, k in KINDS.items() if n != "scan+select"}
        row, = self.rows([records(kinds=short)], [records(marked=True, kinds=short)])
        self.assertIsNone(row["bounds_us"]["scan"])
        dark = {**KINDS, "unlabelled": (1, 10.0)}
        row, = self.rows([records(kinds=dark)], [records(marked=True, kinds=dark)])
        self.assertEqual(row["bounds_us"]["scan"], "a program has no role")

    def test_a_role_or_count_left_out_of_one_sequence_is_unknown(self):
        bad = records(marked=True)
        del bad[1][1]["kinds"]["scan+select"]["roles"]["scan"]
        row, = self.rows([records()], [bad])
        self.assertIn("no scan time", row["bounds_us"]["scan"])
        self.assertIsInstance(row["bounds_us"]["select"], tuple)
        self.assertTrue(mc.report([row])[-1].endswith("; unknown: scan"))
        for field, text in (("roles", "no select time"), ("refused", "without trace counts"), ("traced", "without trace counts")):
            bad = records(marked=True)
            del bad[1][0]["kinds"]["scan+select"][field]
            row, = self.rows([records()], [bad])
            self.assertIn(text, row["bounds_us"]["select"])

    def test_a_control_without_program_time_gives_no_bound(self):
        none = {**KINDS, "recurrent": (4, 0.0)}
        row, = self.rows([records(kinds=none)], [records(marked=True, kinds=none)])
        self.assertIn("no wall time", row["bounds_us"]["recurrent"])

    def test_marks_that_change_the_time_or_programs_leave_no_bound(self):
        row, = self.rows([records()], [records(marked=True, scale=1.06)])
        self.assertIn("+6.0%", row["bounds_us"]["scan"])
        other = {**KINDS, "recurrent": (5, 14000.0)}
        row, = self.rows([records()], [records(marked=True, kinds=other)])
        self.assertEqual(row["bounds_us"]["recurrent"], "the runs hold other programs")

    def test_controls_must_be_unmarked_equal_and_there(self):
        for walls, queues, text in (
            ([records(marked=True)], [], "in a control log"),
            ([records()], [records(stage=3, marked=True)], "without a control"),
            ([records(), records(kinds={**KINDS, "copy": (1, 1.0)})], [], "different programs"),
        ):
            with self.assertRaisesRegex(mc.Refused, text):
                self.rows(walls, queues)

    def test_the_command_reads_files_and_fails_on_a_missing_tile(self):
        with tempfile.TemporaryDirectory() as d:
            walls, queues, out = (os.path.join(d, n) for n in ("walls.log", "queues.log", "out.json"))
            for path, r in ((walls, records()), (queues, records(marked=True))):
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(log(r)) + "\n")
            text, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(text), contextlib.redirect_stderr(err):
                self.assertEqual(mc.main(["--walls", walls, "--queues", queues, "--at", "126976", "--json", out]), 0)
                self.assertEqual(mc.main(["--walls", walls, "--at", "0"]), 1)
            self.assertIn("part scan", text.getvalue())
            self.assertIn("no mixer records of these tiles", err.getvalue())
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)[0]["bounds_us"]["scan"], [20000.0, 100000.0])

    def run_main(self, walls, queues, *args):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, tiles in enumerate([*walls, *queues]):
                paths.append(os.path.join(d, f"{i}.log"))
                with open(paths[-1], "w", encoding="utf-8") as f:
                    f.write("\n".join(log(*tiles)) + "\n")
            argv = ["--walls", *paths[:len(walls)], *(["--queues", *paths[len(walls):]] if queues else []), *args]
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return mc.main(argv), err.getvalue()

    def test_stages_demands_every_stage_equally_often_in_every_log(self):
        def run(stages, marked=False):
            return [records(stage=s, marked=marked) for s in stages]

        whole, marked, args = run(range(4)), run(range(4), True), ("--stages", "4", "--at", "126976")
        self.assertEqual(self.run_main([whole, whole], [marked], *args), (0, ""))
        for walls, queues, text in (
            ([run([0, 1, 2])], [marked], "tile 126976"),
            ([run([0, 1, 2, 3, 3])], [marked], "equally often"),
            ([run([0, 1, 2, 4])], [marked], "equally often"),
            # Two logs that only add up to whole runs.
            ([run([0, 1, 2]), run([0, 1, 2, 3, 3])], [marked], "equally often"),
            ([whole], [run([0, 1, 2], True)], "marked tile 126976"),
            ([whole], [run([0, 1, 2], True) + run([3])], "equally often"),
            ([whole], [whole], "no marked tile starts at [126976]"),
        ):
            code, err = self.run_main(walls, queues, *args)
            self.assertEqual(code, 1)
            self.assertIn(text, err)
        # Without the option a part of the stages is allowed, and the report names them.
        self.assertEqual(self.run_main([run([0, 1, 2])], [], "--at", "126976")[0], 0)

    def test_wrong_options_are_refused(self):
        for args, text in ((("--at", "32K"), "--at 32K"), (("--at", "0,"), "--at 0,"), (("--at", ""), "--at"), (("--stages", "0"), "--stages 0")):
            code, err = self.run_main([[records()]], [], *args)
            self.assertEqual(code, 1)
            self.assertIn(f"refused: {text}", err)


if __name__ == "__main__":
    unittest.main()
