"""No sockets. Exercise the loopback client against synthetic HTTP replies and replay its files."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lookup_http as h

HOST = MODEL = None


class Response(io.BytesIO):
    def __init__(self, data, status=200):
        self.status = status
        if isinstance(data, list):
            raw = "".join("data: " + json.dumps(e) + "\n\n" for e in data) + "data: [DONE]\n\n"
        else:
            raw = json.dumps(data)
        super().__init__(raw.encode())

    def getheader(self, name, default):
        return "text/event-stream"


class Server:
    def __init__(self, tok, selected="df-ap", external=False):
        self.tok = tok
        self.selected = selected
        self.alias = "sample"
        self.selectable = [selected] + ([] if external else ["0"])
        self.suite = h.cases(tok, self.alias)
        self.jobs = self.ledgers = 0
        self.cancelled = []

    def request(self, method, path, payload, headers):
        req = json.loads(payload) if payload else None
        if method == "GET" and path == "/gaudium/engine":
            view = dict(id=self.alias, state="ready", resident=True, precision="bf16", n_ctx=4096,
                        speculative=True, sampled=self.selected, selectable=self.selectable, private="omit")
            self.response = Response(dict(available=True, mock=False, resident=self.alias, models=[view]))
        elif method == "POST" and path == h.CHAT + "/control":
            self.cancelled.append(req["id"])
            self.response = Response(dict(ok=True))
        elif method == "POST" and path == h.CHAT:
            self.response = self.reply(req)
        else:
            raise AssertionError("unexpected request")

    def getresponse(self):
        return self.response

    def close(self):
        pass

    def reply(self, req):
        key, = [k for k, c in self.suite.items() if h.signature(req) == h.signature(c["req"])]
        method = req.get("gaudium_method", "0" if key in h.FALLBACK else self.selected)
        if method != "0" and method not in self.selectable:
            error = dict(type="invalid_request_error", message=f"method '{method}' is not available for this request")
            return Response(dict(error=error), 400)
        self.jobs += 1
        if key == "ledger" and method != "0":
            self.ledgers += 1
        cancel = key == "ledger" and self.ledgers == 2 and method != "0"
        token = 68 if key == "penalty" else 66 if key == "seed-b" else 64
        ids = [token]*5 if cancel else [token]*8 + [248046]
        prompt, n = self.suite[key]["n"], len(ids)
        steps = n-1 if method == "0" else 2
        accepted, drafted = n-1-steps, 0 if method == "0" else steps*int(h.WIDTH[method][-1])
        sampling = dict(greedy=False, **{k: req[k] for k in ("temperature", "seed", "top_k", "top_p", "min_p")})
        g = dict(method=method, steps=steps, tokens=ids, sampling=sampling, ttft_ms=5, decode_loop_ms=20,
                 decode_tok_s=100, queued_ms=1)
        if method == "0":
            g["engine_method"] = f'K=0 BF16 Direct-SCAL host T={req["temperature"]:.2f}'
        else:
            g["engine_method"] = f'dflash2+lookup K={h.WIDTH[method]} BF16 Direct-SCAL sampled'
            g["spec"] = dict(steps=steps, drafted=drafted, accepted=accepted)
        t = dict(prompt_n=prompt, cache_n=0, predicted_n=n, draft_n=drafted, draft_n_accepted=accepted,
                 launches=steps)
        u = dict(prompt_tokens=prompt, completion_tokens=n, total_tokens=prompt+n)
        base = dict(id=f"chatcmpl-gaudium-{self.jobs}", created=5, object="chat.completion.chunk", model=req["model"])
        choice = dict(index=0, finish_reason=None, delta=dict(content=self.tok("parse", ids=ids)["content"]))
        if req.get("logprobs"):
            entries = []
            for x in ids:
                word = self.tok("decode", ids=[x])
                lp = dict(logprob=0., token=word, bytes=list(word.encode()))
                entries.append(dict(lp, top_logprobs=[lp]))
            choice["logprobs"] = dict(content=entries)
        final = dict(index=0, finish_reason="cancelled" if cancel else "stop", delta={})
        return Response([dict(base, choices=[choice], timings=t.copy()),
                         dict(base, choices=[final], gaudium=g, timings=t, usage=u)])


class Protocol(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(h.address("http://localhost:42"), ("127.0.0.1", 42))
        self.assertEqual(h.address("http://[::1]:42/"), ("::1", 42))
        for url in ("http://example.com:80", "http://localhost", "http://user@localhost:80",
                    "https://localhost:80", "http://localhost:80/path", "http://localhost:80?x",
                    "http://[::1%1]:42", "http://localhost:0", "http://localhost:123#x"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                h.address(url)

    def test_bad_frames(self):
        for raw in (b"data: {}\n", b"data: [DONE]\n", b"event: bad\n", b'data: {"error":{}}\n',
                    b'data: {"x":1,"x":2}\n', b"data: {}\ndata: [DONE]\ndata: {}\n"):
            with self.assertRaises(ValueError):
                h.stream(io.BytesIO(raw))


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if HOST is None:
            raise unittest.SkipTest("pass --host and --model for Qwen4 integration")
        tok = h.host(HOST, MODEL)
        cls.tok = staticmethod(tok.__enter__())
        cls.addClassCleanup(tok.__exit__, None, None, None)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        guard = patch("socket.create_connection", side_effect=AssertionError("network forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def run_fake(self, root, selected="df-ap", ref=None, serial=False):
        server = Server(self.tok, selected, external=bool(ref))
        args = argparse.Namespace(out=root, alias=server.alias, base="http://localhost:42", timeout=2,
                                  dry_run=False, rescore=None, serial_only=serial, skip_cancel=False, reference=ref)
        with patch.object(h.http.client, "HTTPConnection", return_value=server):
            result = h.run_cli(args, self.tok)
        if not serial:
            self.assertEqual(len(server.cancelled), 1)
            self.assertNotIn("private", h.load(root / "resident.json"))
            self.assertEqual(h.load(root / "cancel.wire.json")["cancel"]["id"], server.cancelled[0])
        return result

    def replay(self, root, ref=None):
        with patch.object(h.http.client, "HTTPConnection", side_effect=AssertionError("offline replay")):
            return h.run_cli(argparse.Namespace(rescore=root, reference=ref), self.tok)

    def test_routes_and_replay(self):
        for selected in h.WIDTH:
            root = self.root / selected
            result = self.run_fake(root, selected)
            self.assertEqual(result, self.replay(root))
            self.assertTrue(result["lossless"])
            self.assertEqual((result["pairs"], result["speculative_pairs"]), (11, 9))
            self.assertEqual(result["tests"]["penalty"]["method"], "0")
            self.assertEqual(result["tests"]["logs"]["logprob_rows"], 9)
            self.assertEqual(result["tests"]["forks"]["method"], selected)
            self.assertFalse(result["tests"]["ledger"]["task_content"])
            self.assertEqual(result["cancel"]["prefix_tokens"], 5)
            self.assertIsNone(result["lookup_hits"])
            for method, evidence in result["pinned"].items():
                self.assertEqual(evidence["outcome"], "exercised" if method == selected else "rejected")

    def test_independent_raw_controls(self):
        ref, root = self.root / "reference", self.root / "candidate"
        self.assertIsNone(self.run_fake(ref, serial=True)["lossless"])
        result = self.run_fake(root, ref=ref)
        self.assertEqual(result, self.replay(root, ref))
        self.assertTrue(result["external"])
        with self.assertRaises(ValueError):
            self.replay(root)
        path = ref / "ref-warm.request.json"
        path.write_text(json.dumps(dict(h.load(path), seed=0)))
        with self.assertRaisesRegex(ValueError, "archived request"):
            self.replay(root, ref)

    def test_archive_mutations(self):
        root = self.root / "complete"
        self.run_fake(root)
        for name, mutate in (
            ("candidate-ledger", lambda e: e[-1]["gaudium"].update(engine_method="dflash2")),
            ("candidate-ledger", lambda e: e[-1]["gaudium"].update(method="0")),
            ("candidate-ledger", lambda e: e[-1]["gaudium"]["sampling"].update(seed=0)),
            ("candidate-ledger", lambda e: e[-1]["gaudium"].update(ignored=["temperature"])),
            ("candidate-ledger", lambda e: e[-1]["gaudium"]["tokens"].__setitem__(1, 248044)),
            ("candidate-ledger", lambda e: e[-1]["gaudium"].update(steps=0)),
            ("candidate-ledger", lambda e: e[-1]["timings"].update(cache_n=1)),
            ("candidate-ledger", lambda e: e[-1]["usage"].update(completion_tokens=8)),
            ("candidate-ledger", lambda e: e[-1]["choices"][0].update(finish_reason="length")),
            ("candidate-ledger", lambda e: e[0]["choices"][0]["delta"].update(content="wrong")),
            ("candidate-ledger", lambda e: e[0].update(id="chatcmpl-gaudium-55")),
            ("candidate-logs", lambda e: e[0]["choices"][0]["logprobs"]["content"].pop()),
            ("candidate-logs", lambda e: e[0]["choices"][0]["logprobs"]["content"][0].update(token="x", bytes=[120])),
            ("candidate-logs", lambda e: e[0]["choices"][0]["logprobs"]["content"][0].update(logprob=-2.0)),
            ("cancel", lambda e: e[-1]["choices"][0].update(finish_reason="stop")),
            ("recovery", lambda e: e[-1]["gaudium"]["tokens"].__setitem__(-1, 248044)),
        ):
            path = root / f"{name}.sse"
            previous = path.read_bytes()
            events = h.stream(io.BytesIO(previous))
            mutate(events)
            with self.subTest(name=name, mutate=mutate), self.assertRaises(ValueError):
                path.write_bytes(Response(events).read())
                self.replay(root)
            path.write_bytes(previous)
        for file, change in (("cancel.wire.json", lambda x: x["cancel"].update(ok=False)),
                             ("cancel.wire.json", lambda x: x["cancel"].update(after=2)),
                             ("pin-df3p.wire.json", lambda x: x["error"].update(message="unrelated error")),
                             ("candidate-logs.request.json", lambda x: x.update(logprobs=1)),
                             ("resident.json", lambda x: x.update(precision="unknown"))):
            path = root / file
            previous = path.read_bytes()
            data = h.load(path)
            change(data)
            path.write_text(json.dumps(data))
            with self.subTest(file=file), self.assertRaises(ValueError):
                self.replay(root)
            path.write_bytes(previous)

    def test_cancellation_and_logprobs_are_compared(self):
        ref = dict(signature="same", ids=[1, 2, 3], content="ab", reasoning="", finish="stop", logprobs=[1])
        with self.assertRaisesRegex(ValueError, "logprobs mismatch"):
            h.equivalent(ref, dict(ref, logprobs=[2]))
        with self.assertRaisesRegex(ValueError, "ids mismatch"):
            h.equivalent(ref, dict(ref, ids=[1, 5], finish="cancelled"), prefix=True)
        with self.assertRaises(ValueError):
            h.equivalent(ref, dict(ref, finish="cancelled"), prefix=True)

    def test_failure_is_recorded(self):
        root = self.root / "error"
        args = ["--host", str(HOST), "--model", str(MODEL), "--alias", "sample",
                "--base", "http://localhost:42", "--out", str(root)]
        with patch.object(h.http.client, "HTTPConnection") as connection, contextlib.redirect_stderr(io.StringIO()):
            connection.return_value.getresponse.return_value = Response({"error": {"message": "busy"}}, 503)
            self.assertEqual(h.main(args), 1)
        self.assertIn("HTTP 503", h.load(root / "failure.json")["error"])
        self.assertFalse((root / "summary.json").exists())
        self.assertEqual(h.load(root / "ref-warm.wire.json")["status"], 503)
        with self.assertRaises(ValueError):
            self.replay(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args, rest = parser.parse_known_args()
    HOST, MODEL = args.host, args.model
    unittest.main(argv=[sys.argv[0], *rest])
