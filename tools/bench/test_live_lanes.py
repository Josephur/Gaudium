"""Offline tests for the client interval and engine record comparison."""
import unittest

from live_lanes import check, interval


def client(name, start, end):
    summary = dict(started_s=start, first_s=start + 1, last_s=end - 1, ended_s=end)
    return interval(summary, [start + .1, dict(id=name, created=1000 + start)])


def sample(pid, t, count):
    return dict(source="engine", pid=pid, ts=1000 + t, phase="decode", requests_running=count)


class LiveLanes(unittest.TestCase):
    def test_overlap_partial_release_and_reuse(self):
        clients = [client("a", 0, 60), client("b", 10, 20), client("c", 30, 50)]
        rows = [sample(1, t, n) for t, n in [(4, 1), (14, 2), (25, 1), (36, 2), (55, 1)]]
        self.assertEqual(check(rows, clients, [1], [1, 2]), ({1: {1, 2}}, []))
        rows[2]["requests_running"] = 2
        self.assertIn("expected 1, got 2", check(rows, clients, [1], [1, 2])[1][0])

    def test_every_worker_and_every_stable_sample_must_match(self):
        clients = [client(str(i), 0, 30) for i in range(8)]
        rows = [sample(1, 10, 8), sample(1, 15, 2), sample(2, 10, 8), sample(3, 1, 8)]
        rows[2]["source"] = "proxy"
        seen, errors = check(rows, clients, [1, 2, 3], [8])
        self.assertEqual(seen, {1: {8}, 2: set(), 3: set()})
        self.assertEqual(len(errors), 3)
        self.assertIn("expected 8, got 2", errors[0])

    def test_uncertain_admission_and_rounding_cannot_establish_coverage(self):
        clients = [client("a", 0, 20), client("b", 10, 30)]
        rows = [sample(1, 10, 1), sample(1, 12, 2), sample(1, 19, 1)]
        seen, errors = check(rows, clients, [1], [1, 2])
        self.assertEqual(seen[1], set())
        self.assertTrue(errors)

    def test_duplicate_requests_cannot_inflate_concurrency(self):
        a = client("a", 0, 20)
        with self.assertRaises(ValueError):
            check([sample(1, 5, 2)], [a, a], [1], [2])
