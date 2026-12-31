"""Offline tests of the phase check, with the timing of a run whose dashboard missed every decode."""
import unittest

from live_phases import check

PID = 41
NEED = ["loading", "prefill", "decode"]
# Measured on a card: seconds of each phase's start in a run of five replies, and the dashboard's looks.
PHASES = [(0.0, "loading", 0), (35.55, "prefill", 1), (36.11, "decode", 1), (37.26, "prefill", 2),
          (38.36, "decode", 2), (39.53, "prefill", 3), (39.68, "decode", 3), (40.93, "prefill", 4),
          (72.19, "decode", 4), (73.86, "prefill", 5), (74.27, "decode", 5), (76.09, "idle", 5)]
LOOKS = [30.0, 33.0] + [38.034 + 3.003 * i for i in range(13)]


def record_at(t, published):
    """What the engine's file holds at t: rewritten at each phase and every second within it."""
    history, record = {}, None
    for i, (start, phase, seq) in enumerate(PHASES):
        end = PHASES[i + 1][0] if i + 1 < len(PHASES) else float("inf")
        at = start
        while at < end and at <= t:
            record = dict(source="engine", pid=PID, ts=1000 + at, phase=phase, request_seq=seq)
            if published and history:
                record["published"] = {k: dict(v) for k, v in history.items()}
            history[phase] = dict(ts=1000 + at, request_seq=seq, gen_tokens=0)
            at += 1
    return record


def run(looks, published=True):
    return [(1000 + t, record_at(t, published)) for t in looks]


class LivePhases(unittest.TestCase):
    def test_looks_alone_miss_every_decode_of_the_measured_run(self):
        self.assertEqual(check(run(LOOKS, published=False), PID, 1000, NEED)[1], ["decode"])

    def test_published_phases_show_them(self):
        seen, missing = check(run(LOOKS), PID, 1000, NEED)
        self.assertEqual((seen["loading"], seen["prefill"], seen["decode"], missing), ("look", "look", "published", []))

    def test_a_run_without_a_reply_still_fails(self):
        self.assertEqual(check(run([30.0, 33.0, 36.0]), PID, 1000, NEED)[1], ["decode"])

    def test_the_last_reply_needs_a_look_after_it(self):
        self.assertEqual(check(run([33.0, 35.9]), PID, 1000, NEED)[1], ["decode"])
        self.assertEqual(check(run([33.0, 35.9, 38.0]), PID, 1000, NEED)[1], [])

    def test_stale_foreign_and_earlier_records_do_not_count(self):
        good = run(LOOKS)
        stale = [(at + 6, r) for at, r in good]
        other = [(at, dict(r, pid=PID + 1)) for at, r in good]
        client = [(at, dict(r, source="client")) for at, r in good]
        for looks in (stale, other, client):
            self.assertEqual(check(looks, PID, 1000, NEED), ({}, NEED))
        # the decodes ended before this job started
        self.assertEqual(check(run([79.0]), PID, 1076.05, ["decode"])[1], ["decode"])

    def test_an_entry_newer_than_its_record_does_not_count(self):
        at, r = run([38.034])[0]
        r["published"]["decode"]["ts"] = r["ts"] + 1
        self.assertEqual(check([(at, r)], PID, 1000, NEED)[1], ["decode"])


if __name__ == "__main__":
    unittest.main()
