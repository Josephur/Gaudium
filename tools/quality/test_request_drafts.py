"""Offline request-check regressions for speculative previews."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api_check"))
import request_features as rf
sys.path.pop(0)


def reply(widths, kept=0):
    events = []
    for n in widths:
        events.append({"gaudium_ghost": {"draft": {"width": n, "tokens": [" a"] * n}}})
        events.append({"gaudium_ghost": {"settle": {"solid": kept, "faded": n - kept}}})
    return SimpleNamespace(events=events, ids=[1, 2, 3],
                           timings=dict(draft_n=sum(widths), draft_n_accepted=len(widths) * kept))


class DraftChecks(unittest.TestCase):
    def test_three_fully_rejected_previews_are_visible(self):
        def chat(prompt, **fields):
            return reply([7, 7, 7]) if fields.get("gaudium_ghost") else reply([])

        rf.ghosts(SimpleNamespace(chat=chat, drafter=True))

    def test_settlement_accounts_for_every_piece(self):
        r = reply([7])
        r.events[1]["gaudium_ghost"]["settle"]["faded"] = 6
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r)
        r.events.pop()
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r)

    def test_missing_attempts_or_accepted_pieces_fail(self):
        r = reply([7])
        r.timings["draft_n_accepted"] = 1
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r)
        r.events.clear()
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r)

    def test_a_plain_lane_is_distinct_from_a_rejection(self):
        self.assertEqual(rf.preview_counts(reply([])), (0, 0))
        self.assertEqual(rf.preview_counts(reply([7, 7, 7])), (21, 0))

    def test_a_truncated_preview_still_has_to_cover_accepted_drafts(self):
        r = reply([4], 4)
        r.events[0]["gaudium_ghost"]["draft"]["width"] = 7
        r.timings.update(draft_n=7, draft_n_accepted=5)
        self.assertEqual(rf.preview_counts(r, lanes=True), (4, 4))
        r.timings["draft_n_accepted"] = 6
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r, lanes=True)

    def test_lanes_cannot_turn_a_rejected_piece_solid(self):
        r = reply([7], 1)
        r.timings["draft_n_accepted"] = 0
        with self.assertRaises(rf.Broken):
            rf.preview_counts(r, lanes=True)

    def test_settle_and_preview_can_share_a_chunk(self):
        r = reply([3, 3], 2)
        r.events[1]["gaudium_ghost"].update(r.events.pop(2)["gaudium_ghost"])
        self.assertEqual(rf.preview_counts(r), (6, 4))

    def test_all_rejected_lanes_pass_but_silence_leaks_and_wrong_ids_fail(self):
        def group(fault):
            def chat(prompt, **fields):
                asked = fields.get("gaudium_ghost")
                visible = asked and fault != "silent"
                r = reply([7, 7, 7] if visible or fault == "leak" else [])
                r.g = {"method": "df7p" if fault == "method" else fields.get("gaudium_method", "df7p")}
                if fields.get("gaudium_method") == "0" and fault == "ids":
                    r.ids = [4]
                return r

            with contextlib.redirect_stdout(io.StringIO()):
                return rf.lane_ghosts(SimpleNamespace(chat=chat, slots=4, seen=[], drafter=True, methods=["0", "df7p"]))

        self.assertEqual(group(None), "4/4 requests showed drafts")
        for fault in ("silent", "leak", "ids", "method"):
            with self.subTest(fault=fault), self.assertRaises(rf.Broken):
                group(fault)
