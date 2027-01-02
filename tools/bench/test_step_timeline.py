import json
import unittest

import step_timeline as trace


def source(name, rank, rows):
    base = dict(v=1, source=name, rank=rank)
    for i, (event, ns) in enumerate(rows):
        yield dict(base, i=i, event=event, ns=ns, seq=1, a=4096, b=1)
    yield dict(base, records=len(rows), dropped=0, build="test")


def records():
    yield from source("scheduler", 0, [("dispatch", 10), ("complete", 150)])
    for rank, t in enumerate([20, 78]):
        yield from source("worker", rank, [
            ("begin", 1), ("queue", 15), ("receive", t), ("compute", t+2), ("send", t+50), ("sent", t+60)
        ])
        yield from source("session", rank, [("decode_hit", t+4), ("return", t+46)])


def joined(data, expected=1):
    return trace.join([trace.PREFIX + json.dumps(e) for e in data], 2, [(4096, expected)])


class TestTimeline(unittest.TestCase):
    def test_sender_returns_during_receive(self):
        result = joined(records())
        row = result["steps"][0]
        self.assertEqual(row["ranks"][0]["send_ns"], 10)
        self.assertEqual(row["cuts_ns"]["tx0"], 8)
        self.assertEqual(row["cuts_ns"]["gap0"], 0)
        self.assertEqual(row["cuts_ns"]["program1"], 42)
        self.assertEqual(sum(row["cuts_ns"].values()), 140)
        self.assertEqual(result["requests"][0]["between_ns"], 0)

    def test_any_rank_preparing_excludes_the_step_from_hit_mean(self):
        data = list(records())
        self.assertEqual(joined(data)["requests"][0]["hit_mean_ms"]["program1"], 42e-6)
        next(r for r in data if r.get("event") == "decode_hit")["event"] = "decode_miss"
        report = joined(data)
        self.assertEqual(report["requests"][0]["prepared_steps"], [1])
        self.assertIsNone(report["requests"][0]["hit_mean_ms"])
        self.assertEqual([r["prepared"] for r in report["steps"][0]["ranks"]], [True, False])

    def test_incomplete_or_invalid_records_refused(self):
        for i, field, value in [(0, "v", 2), (0, "seq", 2), (1, "ns", 5), (2, "dropped", 1),
                                (3, "i", 4), (5, "event", "send"), (10, "ns", 2), (10, "event", "draft")]:
            with self.subTest(i=i, field=field):
                data = list(records())
                data[i][field] = value
                with self.assertRaises(ValueError):
                    joined(data)
        with self.assertRaises(ValueError):
            joined(list(records())[:-1])
        with self.assertRaises(ValueError):
            joined(records(), 2)

    def test_repeated_sequence_across_requests(self):
        data = list(records())
        result = data[:3] + [dict(r, ns=r["ns"]+200) if "ns" in r else r for r in data[:3]]
        for source_name in ("worker", "session"):
            for rank in (0, 1):
                group = [r for r in data if (r["source"], r["rank"]) == (source_name, rank) and "ns" in r]
                result.extend(group)
                result.extend(dict(r, i=i+len(group), ns=r["ns"]+200) for i, r in enumerate(group))
                result.append(dict(v=1, source=source_name, rank=rank, records=len(group)*2, dropped=0, build="test"))

        def parse(rows):
            return trace.join((trace.PREFIX + json.dumps(r) for r in rows), 2, [(4096, 1), (4096, 1)])

        self.assertEqual([(r["request"], r["seq"]) for r in parse(result)["steps"]], [(0, 1), (1, 1)])
        for index in (2, 5, 6, 12):
            with self.subTest(index=index), self.assertRaises(ValueError):
                parse(result[:index] + result[index+1:])
        result[12]["event"] = "queue"
        with self.assertRaises(ValueError):
            parse(result)

    def test_generation_draft_excludes_prompt(self):
        data = list(records())
        all_rows = []
        for role, rank in (("scheduler", 0), ("worker", 0), ("worker", 1), ("session", 0), ("session", 1)):
            group = [r for r in data if (r["source"], r["rank"]) == (role, rank) and "ns" in r]
            draft = role == "session" and rank == 1
            local = list(source(role, rank, [("draft", 2), ("return", 3)]))[:-1] if draft else []
            local.extend(group)
            if draft:
                local.extend(list(source(role, rank, [("draft", 155), ("return", 182)]))[:-1])
            local.extend(dict(r, ns=r["ns"]+200, seq=2) for r in group if r["event"] != "begin")
            all_rows.extend(dict(r, i=i) for i, r in enumerate(local))
            all_rows.append(dict(v=1, source=role, rank=rank, records=len(local), dropped=0, build="test"))
        req = joined(all_rows, 2)["requests"][0]
        self.assertEqual((req["between_ns"], req["draft_ns"], req["other_between_ns"]), (60, 27, 33))
        self.assertEqual(req["drafts"][0]["before_seq"], 2)
        next(r for r in all_rows if r.get("ns") == 182)["ns"] = 211
        with self.assertRaises(ValueError):
            joined(all_rows, 2)
