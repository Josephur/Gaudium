"""Offline tests for the NIC stream acceptance check."""
import json
import unittest

from check_stream import inspect, parse


class CheckStream(unittest.TestCase):
    def setUp(self):
        self.payload = dict(job=12, radar=dict(step=0, n=3, heat="ABQK", top=[[1, 20], [2, 10]],
                                               chunk_tokens=32, core_us=200, to=2, **{"from": 0}),
                            probes=[dict(step=0, core_us=65, v=[[1, 2], [2, 1]], **{"from": 0})])
        self.final = dict(gaudium=dict(tokens=[1, 2, 3], method="ds-ap"),
                          timings=dict(predicted_n=3, draft_n=7, draft_n_accepted=1))

    def check(self, *items, expected=("radar", "probes")):
        events = [dict(gaudium_insight=item) for item in items] + [self.final]
        wire = [b": keep-alive\n"] + [b"data: " + json.dumps(e).encode() for e in events]
        return inspect(parse(wire + [b"data: [DONE]"]), set(expected), 2, True)

    def test_counts_readouts_and_requires_real_data(self):
        ids, report = self.check(self.payload)
        self.assertEqual(ids, [1, 2, 3])
        self.assertEqual((report["max_chunks"], report["probe_tokens"]), (3, 2))
        self.assertEqual(ids, self.check(expected=())[0])
        for item in ({}, dict(job=1), dict(job=1, unavailable="no step")):
            with self.assertRaises((KeyError, ValueError)):
                self.check(item)
        with self.assertRaises(ValueError):
            self.check(self.payload, expected=())

    def test_rejects_bad_frames(self):
        for patch in [dict(n=2), dict(core_us=0), dict(heat="AAAA", top=[]), dict(to=4)]:
            bad = dict(self.payload, radar={**self.payload["radar"], **patch})
            with self.assertRaises(ValueError):
                self.check(bad)
        with self.assertRaises(ValueError):
            self.check(self.payload, self.payload)
        with self.assertRaises(ValueError):
            self.check(self.payload, dict(job=123))
        self.payload["probes"][0]["v"] = [[1, 2], [float("nan"), 3]]
        with self.assertRaises(ValueError):
            self.check(self.payload)

    def test_rejects_inactive_drafter_and_broken_streams(self):
        self.final["timings"]["draft_n"] = 0
        with self.assertRaises(ValueError):
            self.check(self.payload)
        for wire in ([], [b'data: {"error": {}}'], [b'data: [DONE]']):
            with self.assertRaises(ValueError):
                parse(wire)


if __name__ == "__main__":
    unittest.main()
