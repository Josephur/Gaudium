"""Offline parser and comparison tests. No sockets or model required."""
import copy
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mixed_sampling as m


def events(req, ids=None, answer="010", finish="length"):
    ids = ids or [15, 16, 15]
    n = len(ids)
    sample = {key: req[key] for key in ("temperature", "top_k", "top_p", "min_p", "seed")}
    sample["greedy"] = req["temperature"] == 0
    if sample["greedy"]:
        sample["seed"] = None
    g = dict(method="0", engine_method="q4-direct-batch", tokens=ids, sampling=sample,
             ttft_ms=2, decode_loop_ms=3, queued_ms=4, steps=n-1)
    t = dict(predicted_n=n, prompt_n=38, cache_n=0, launches=n-1, draft_n=0, draft_n_accepted=0)
    u = dict(prompt_tokens=38, completion_tokens=n, total_tokens=38+n)
    head = dict(id="chatcmpl-gaudium-123", model=req["model"], object="chat.completion.chunk",
                created=5555)
    def entry(i):
        return dict(bytes=[i+33], token=chr(i+33), logprob=0.0)
    lp = dict(content=[dict(entry(i), top_logprobs=[entry(i)]) for i in ids], refusal=None)
    first = dict(index=0, delta=dict(content=answer), finish_reason=None)
    if req.get("logprobs"):
        first["logprobs"] = lp
    return [dict(head, choices=[first], timings=t), dict(head, timings=t, gaudium=g, usage=u,
            choices=[dict(index=0, delta={}, finish_reason=finish)])]


def wire(rows):
    return io.BytesIO(b": ping\n\n" + b"".join(
        b"data: " + json.dumps(r).encode() + b"\n\n" for r in rows) + b"data: [DONE]\n\n")


class MixedTests(unittest.TestCase):
    def setUp(self):
        self.req = dict(m.cases("test")["penalty"], max_tokens=3)
        self.es = events(self.req)

    def test_schedule_and_loopback(self):
        cases = m.cases("test")
        self.assertEqual(set(cases), set(m.PROMPTS))
        self.assertEqual(len(cases), 8)
        self.assertEqual({r["seed"] for r in cases.values()}, {m.SEED})
        self.assertEqual({r["top_k"] for r in cases.values()}, {0, 32, 128, 129})
        self.assertEqual(m.address("http://localhost:80"), ("127.0.0.1", 80))
        for url in ("http://example.com:80", "https://localhost:443", "http://0.0.0.0:80",
                    "http://127.0.0.1:80/user"):
            with self.assertRaises(ValueError):
                m.address(url)

    def test_stream(self):
        capture = io.BytesIO()
        rows = m.stream(wire(self.es), capture)
        self.assertEqual(capture.getvalue(), wire(self.es).getvalue())
        self.assertEqual(m.analyze("penalty", self.req, rows)["ids"], [15, 16, 15])
        raw = wire(self.es).getvalue()
        for malformed in (raw.split(b"[DONE]")[0], raw + raw, b'data: {"error":123}\n',
                          b'data: {"id":"a","id":"b"}\n', b'data: {"n":NaN}\n'):
            with self.assertRaises(ValueError):
                m.stream(io.BytesIO(malformed))

    def test_bad_stream_metadata(self):
        for mutate in (
            lambda es: es[0].update(id="chatcmpl-gaudium-124"),
            lambda es: es[0].update(model="wrong"),
            lambda es: es[0]["choices"][0].update(index=1),
            lambda es: es[-1]["gaudium"].update(tokens=[15, 248044, 15]),
            lambda es: es[-1]["gaudium"].update(tokens=[16, 16, 15]),
            lambda es: es[-1]["gaudium"].update(ignored=["min_p"]),
            lambda es: es[-1]["gaudium"]["sampling"].update(top_k=7),
            lambda es: es[-1]["timings"].update(cache_n=1),
            lambda es: es[-1]["choices"][0].update(finish_reason="cancelled"),
            lambda es: es[0]["choices"][0]["logprobs"]["content"].pop(),
            lambda es: es[0]["choices"][0]["logprobs"]["content"][0].update(logprob=-9999),
            lambda es: es[0]["choices"][0]["logprobs"]["content"][0].update(top_logprobs=[]),
        ):
            es = copy.deepcopy(self.es)
            mutate(es)
            with self.assertRaises(ValueError):
                m.analyze("penalty", self.req, es)

    def test_cross_run_comparison_and_distinct_ids(self):
        ref = m.analyze("penalty", self.req, self.es)
        other = dict(self.req, model="other")
        row = m.analyze("penalty", other, events(other))
        m.same(ref, row)
        for name in ("settings", "finish", "content", "case", "prompt"):
            with self.assertRaises(ValueError):
                m.same(ref, dict(row, **{name: "bad"}))
        for name in ("ids", "logprobs"):
            changed = copy.deepcopy(row)
            if name == "ids":
                changed["ids"][1] = 15
            else:
                changed["logprobs"][1]["top_logprobs"][0]["logprob"] = -1e-7
            with self.assertRaisesRegex(ValueError, name + " mismatch at index 1"):
                m.same(ref, changed)
        run = m.TestRun(SimpleNamespace(base="http://localhost:9", model="m"))
        run.used.add(row["id"])
        with self.assertRaisesRegex(ValueError, "reused"):
            run.record("duplicate", row)

    def test_cancel_prefix(self):
        req = dict(self.req, max_tokens=4)
        ref = m.analyze("penalty", req, events(req, [15, 16, 15, 15], "0100"))
        short = events(req, finish="cancelled")
        row = m.analyze("penalty", req, short, cancelled=True)
        m.same(ref, row, prefix=True)
        with self.assertRaises(ValueError):
            m.same(ref, row)
        with self.assertRaises(ValueError):
            m.same(ref, dict(row, ids=[16, 16, 15]), prefix=True)
        with self.assertRaises(ValueError):
            m.analyze("penalty", req, short)

    def test_forced_grammar(self):
        req = dict(m.cases("test")["grammar"], max_tokens=3)
        m.analyze("grammar", req, events(req, answer='{"count":4,"key":"pine"}'))
        for wrong in ('{"count":4.0,"key":"pine"}', '{"count":4,"key":"elm"}',
                      '{"count":4,"count":4,"key":"pine"}', '{} trailing'):
            with self.assertRaises(ValueError):
                m.analyze("grammar", req, events(req, answer=wrong))

    def test_min_p_ties(self):
        req = dict(m.cases("test")["min1"], logprobs=True, top_logprobs=2)
        top = [dict(token=t, bytes=list(t.encode()), logprob=-.6931471805599453) for t in "01"]
        entry = dict(top[0], top_logprobs=top)
        m.validate_lp(req, [entry], [15])
        top[1]["logprob"] = -2.
        with self.assertRaisesRegex(ValueError, "min_p"):
            m.validate_lp(req, [entry], [15])

    def test_actual_overlap(self):
        rows = {str(i): dict(model="m", job=19+i, prompt=i+30) for i in range(8)}
        view = [dict(id=7-i, job=19+i, state="prefill", is_processing=True, loaded=True,
                     prompt_tokens=i+30, model="m", precision="bf16", kv_cache="bf16",
                     speculative=False) for i in range(8)]
        m.slots_ok(view, rows)
        self.assertEqual(rows["0"]["lane"], 7)
        for subset in (view[:7], view[:-1]+view[:1], view[:-1]+[dict(view[-1], job=99)]):
            with self.assertRaises(ValueError):
                m.slots_ok(subset, rows)

    def test_sampler_error_must_name_parameter(self):
        run = m.TestRun(SimpleNamespace(base="http://localhost:9", model="m", out=m.Path(".")))
        with patch.object(m, "write"), patch.object(run, "query") as query:
            def probe():
                return run.probe("bad", {"min_p": 1.2}, "min_p", (400, 503))
            query.return_value = (503, {"error": {"message": "bad min_p"}})
            self.assertEqual(probe()["status"], 503)
            for result in ((200, {}), (503, {"error": {"message": "bad prompt"}})):
                query.return_value = result
                with self.assertRaises(ValueError):
                    probe()



class SimulatedServer:
    """Transport in memory. Each group blocks until all eight jobs are observed."""
    def __init__(self):
        self.names = {q["messages"][0]["content"]: key for key, q in m.cases("m").items()}
        self.lock = m.threading.Lock()
        self.slots = []
        self.ready = m.threading.Event()
        self.next_id = 0
        self.cancelled = set()

    def connection(self, *args, **kw):
        server = self

        class MockConnection:
            def request(self, method, path, body=None, headers=None):
                self.path = path
                self.req = None if body is None else m.parse(body)

            def getresponse(self):
                if self.path == "/slots":
                    with server.lock:
                        data = server.slots.copy()
                        if len(data) == 8:
                            server.slots.clear()
                            server.ready.set()
                            server.ready = m.threading.Event()
                    return server.reply(200, data)
                if self.path == m.CHAT + "/control":
                    server.cancelled.add(self.req["id"])
                    return server.reply(200, {"ok": True})
                assert self.path == m.CHAT
                if not self.req["stream"]:
                    if self.req["min_p"] > 1:
                        return server.reply(503, {"error": {"message": "bad min_p"}})
                    for k, msg in (("top_logprobs", "top_logprobs"), ("logit_bias", "logit_bias"),
                                   ("response_format", "pattern"), ("presence_penalty", "presence_penalty")):
                        if k in self.req:
                            return server.reply(400, {"error": {"message": msg}})
                    return server.reply(400, {"error": {"message": self.req["gaudium_method"]}})
                key = server.names[self.req["messages"][0]["content"]]
                wave = m.threading.current_thread() is not m.threading.main_thread()
                with server.lock:
                    server.next_id += 1
                    job = server.next_id
                    if wave:
                        server.slots.append(dict(id=len(server.slots), job=job, state="prefill",
                            loaded=True, model="m", is_processing=True, speculative=False,
                            prompt_tokens=m.PROMPTS[key], precision="bf16", kv_cache="bf16"))
                        ready = server.ready
                if wave:
                    assert ready.wait(5)
                return server.generate(self.req, key, job, wave)

            def close(self):
                pass

        return MockConnection()

    @staticmethod
    def reply(status, value):
        response = io.BytesIO(json.dumps(value).encode())
        response.status = status
        return response

    def generate(self, req, key, job, wave):
        rid = f"chatcmpl-gaudium-{job}"
        # 25 successful requests before the first wave, including all controls.
        cancelled = wave and 33 < job <= 41 and key == m.CANCEL
        n = 3 if cancelled else req["max_tokens"]
        ids = [15] * n
        penalty = key == "penalty"
        ban = req.get("logit_bias", {}).get("15") == -100
        if penalty:
            ids = [16 if ban or i else 15 for i in range(n)]
        answer = '{"key":"pine","count":4}' if key == "grammar" else "".join(str(x-15) for x in ids)
        es = events(req, ids, answer, "cancelled" if cancelled else "length")
        for e in es:
            e["id"] = rid
            e["timings"]["prompt_n"] = m.PROMPTS[key]
        es[-1]["usage"].update(prompt_tokens=m.PROMPTS[key], total_tokens=m.PROMPTS[key]+n)
        entries = es[0]["choices"][0].get("logprobs", {}).get("content", [])
        for i, item in enumerate(entries):
            if penalty and not ban and i == 1:
                p = .9 if min(req[k] for k in ("frequency_penalty", "presence_penalty",
                                                "repetition_penalty")) == 2 else .8
            elif key == "open" and req["top_p"] == 1 and req["top_k"] != 1:
                p = {0: .55, 32: .85, 128: .75, 129: .75}[req["top_k"]]
            else:
                continue
            item["logprob"] = m.math.log(p)
            alt = 16 if ids[i] == 15 else 15
            item["top_logprobs"][0]["logprob"] = item["logprob"]
            item["top_logprobs"].append(dict(token=str(alt-15), bytes=[alt+33],
                                              logprob=m.math.log(1-p)))
        out = wire(es)
        out.getheader = lambda k, default: "text/event-stream"
        out.status = 200
        return out


class Integration(unittest.TestCase):
    def test_serial_export_and_second_alias(self):
        server = SimulatedServer()
        exports = {}

        def keep(path, data):
            exports[path.name] = copy.deepcopy(data)

        def in_memory(path, mode, **kw):
            return io.BytesIO() if "b" in mode else io.StringIO()

        args = SimpleNamespace(base="http://localhost:7", out=m.Path("."), timeout=5,
                               serial_only=True, model="single", reference=None)
        with patch.object(m.http.client, "HTTPConnection", server.connection), \
                patch.object(m.Path, "open", in_memory), patch.object(m, "write", keep), \
                patch("builtins.print"):
            status = m.TestRun(args).run()
        self.assertEqual(status, 0, exports["summary.json"]["errors"])
        self.assertEqual(exports["summary.json"]["waves"], {})
        refs = exports["serial.json"]
        args.reference = m.Path("serial.json")
        args.model = "batch"
        args.serial_only = False
        candidate = m.TestRun(args)
        rows = {name: dict(row, model="batch", id="chatcmpl-gaudium-99") for name, row in refs["rows"].items()}
        with patch.object(m.Path, "read_bytes", return_value=json.dumps(refs).encode()), \
                patch("builtins.print"):
            candidate.compare_file(rows)
            self.assertEqual(candidate.errors, [])
            rows["k129"]["settings"] = "bad"
            candidate.compare_file(rows)
            self.assertEqual(candidate.errors[0][0], "reference/k129")
        self.assertEqual(candidate.summary["reference"]["model"], "single")

    def test_no_socket_schedule(self):
        server = SimulatedServer()
        state = {}
        def keep(path, data):
            state[path.name] = data
        def in_memory(path, mode, **kw):
            return io.BytesIO() if "b" in mode else io.StringIO()
        args = SimpleNamespace(base="http://localhost:7", out=m.Path("."), timeout=5,
                               serial_only=False, model="m", reference=None)
        with patch.object(m.http.client, "HTTPConnection", server.connection), \
                patch.object(m.Path, "open", in_memory), patch.object(m, "write", keep), \
                patch("builtins.print"):
            status = m.TestRun(args).run()
        summary = state["summary.json"]
        self.assertEqual(status, 0, summary["errors"])
        self.assertEqual(len(state["serial.json"]["rows"]), 8)
        self.assertEqual(summary["checked_request_ids"], 49)
        self.assertEqual(summary["invalid_min_p"]["status"], 503)
        self.assertEqual(set(summary["waves"]), {"mixed", "cancel", "recovery"})
        self.assertEqual(len(server.cancelled), 1)
        self.assertEqual(summary["waves"]["cancel"]["requests"][m.CANCEL]["finish"], "cancelled")


if __name__ == "__main__":
    unittest.main()
