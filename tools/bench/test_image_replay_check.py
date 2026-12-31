"""Offline tests of the image replay check against a scripted engine: what it accepts, and each fault it must catch."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import image_replay_check as check

# One picture per (format, prompt, size, seed), like the engine. FAULT names one thing that goes wrong.
ENGINE = r'''#!/usr/bin/env python3
import array, base64, hashlib, http.server, json, os, signal, struct, sys, threading, time, zlib
sys.path.insert(0, os.environ["CHECK_DIR"])
FAULT = os.environ.get("FAULT", "")
replay = os.environ["GAUDIUM_IMAGE_REPLAY"] == "1"
args, opts = sys.argv[1:], {}
for flag, value in zip(args[1::2], args[2::2]):
    opts.setdefault(flag, []).append(value)
def say(text):
    print(text, file=sys.stderr, flush=True)
def digest(*key):
    return hashlib.sha256(repr(key).encode()).digest()
def png(size, *key):
    w, h = map(int, size.split("x"))
    raw = b"".join(b"\0" + (digest(*key, size) * (3 * w // 32 + 1))[:3 * w] for _ in range(h))
    chunk = lambda k, v: struct.pack(">I", len(v)) + k + v + struct.pack(">I", zlib.crc32(k + v))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
def live(phase):
    if os.environ.get("GAUDI_LIVE_DIR") and FAULT != "silent":
        path = os.path.join(os.environ["GAUDI_LIVE_DIR"], f"engine.{os.getpid()}.json")
        open(path + ".new", "w").write(json.dumps({"source": "engine", "pid": os.getpid(), "phase": phase}))
        os.replace(path + ".new", path)
        time.sleep(.25)
def opened(lanes):
    live("loading"); live("decode")
    say("[gaudium] HBM before the open: 95.25 GiB free for a 35.20 GiB plan (waited 0 ms)")
    say(f"image flow lanes={lanes} matrix_attention={str(lanes == 1).lower()} replay={str(lanes == 1 and replay).lower()}")
def programs(n):
    say(f"image replay programs={n} command_pages={n * 9} capacity_fallback={str(FAULT == 'fallback' and n > 0).lower()}")
if args[0] == "--generate-image":
    args = args[1:]
    size, precision = opts["--size"][0], opts["--precision"][0]
    if FAULT == "crash":
        sys.exit("no card")
    opened(1)
    programs(12 if replay and FAULT != "idle" else 0)
    precision_loaded = "fp8" if FAULT == "format" else precision
    say(f"image timing precision={precision_loaded} native_fp8=false load_us=9 condition_us=2 step_us=[5, 3, 3] capture_us=1 vae_png_us=4 wall_us=20")
    w, h = map(int, size.split("x"))
    latent = array.array("f", [i % 7 for i in range(w * h // 4)])
    if replay and FAULT == "latent":
        latent[3] += 1
    if FAULT == "nan":
        latent[3] = float("nan")
    open(opts["--image-latents"][0], "wb").write(latent.tobytes())
    open(opts["--output"][0], "wb").write(png(size, precision, replay and FAULT == "png"))
    sys.exit("Error: device close unconfirmed" if FAULT == "close" else 0)
formats = dict(v.split("=") for v in opts["--precision"])
count = int(opts["--parallel"][0].split("=")[1])
lock, turn = threading.Lock(), threading.Lock()
state = {"loaded": None, "slots": 0, "renders": 0, "group": []}
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/slots":
            self.reply([{}] * state["slots"])
        elif self.path == "/v1/models":
            self.reply({"data": [dict(id=k, precision=v, parallel=count, loaded=state["loaded"] == k) for k, v in formats.items()]})
        else:
            self.reply({"status": "ok"})
    def event(self, text):
        data = f"data: {text}\n\n".encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data)); self.wfile.flush()
    def gone(self):
        self.connection.setblocking(False)
        try:
            return self.connection.recv(1) == b""
        except BlockingIOError:
            return False
        finally:
            self.connection.setblocking(True)
    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/models/unload":
            state["loaded"] = None
            return self.reply({"success": True})
        if self.path.endswith("edits"):
            q = {"edit": hashlib.sha256(data).hexdigest()}
            for part in data.split(b"--gaudium-image-check")[1:-1]:
                head, value = part.split(b"\r\n\r\n", 1)
                name = head.split(b'name="')[1].split(b'"')[0].decode()
                if name != "image[]": q[name] = value[:-2].decode()
        else:
            q = json.loads(data)
        # Requests that wait for the turn at the same time run as one group.
        if count > 1:
            with lock: state["group"].append(self)
        turn.acquire()
        mine = self in state["group"] or count == 1
        if count > 1 and mine:
            group = list(state["group"]); state["group"].clear()
            self.server.members = threading.Barrier(len(group)) if len(group) > 1 else None
            state["users"] = len(group)
        if count > 1 and FAULT != "serial" and state["users"] > 1: turn.release()
        try:
            self.render(q)
        finally:
            if count == 1 or FAULT == "serial" or state["users"] <= 1:
                turn.release()
    def render(self, q):
        if FAULT == "quits" and state["renders"] == 2:
            os._exit(0)
        with lock:
            if state["loaded"] != q["model"]:
                opened(count); state["loaded"] = q["model"]
            state["slots"] += 1; state["renders"] += 1
        self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        kept = 12 if count == 1 else 0
        try:
            for i in range(1, 9):
                time.sleep(.05)
                if self.gone():
                    raise BrokenPipeError
                if not (FAULT == "lost-step" and i == 4):
                    self.event(json.dumps({"type": "image.progress", "step": i, "steps": 8}))
        except OSError:
            if kept: programs(kept)
            with lock:
                state["slots"] -= 1
                if count == 1 and FAULT != "stays": state["loaded"] = None
            self.close_connection = True
            return
        if count == 1: programs(kept if FAULT != "idle" else 0)
        stale = state["renders"] if FAULT == "stale" else 0
        mixed = state["users"] if FAULT == "mixed" and count > 1 else 0
        picture = png(q["size"], formats[q["model"]], q["seed"], q["prompt"], q.get("edit"), stale, mixed)
        self.event(json.dumps({"data": [{"b64_json": base64.b64encode(picture).decode()}]}))
        self.event("[DONE]"); self.wfile.write(b"0\r\n\r\n")
        with lock: state["slots"] -= 1
server = http.server.ThreadingHTTPServer(("127.0.0.1", int(opts["--port"][0])), Handler)
server.daemon_threads = True
def close(*_):
    if FAULT == "close":
        say("Error: device close unconfirmed")
    os._exit(1 if FAULT == "close" else 0)
signal.signal(signal.SIGTERM, close)
server.serve_forever()
'''


class ImageReplayCheck(unittest.TestCase):
    def run_check(self, mode, *extra, fault="", live=None):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        engine = root / "engine"
        engine.write_text(ENGINE)
        engine.chmod(0o755)
        (root / "input.png").write_bytes(b"picture")
        env = {"FAULT": fault, "GAUDI_LIVE_DIR": live or "", "CHECK_DIR": str(Path(check.__file__).parent)}
        said = io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = check.main([mode, "--engine", str(engine), "--kernels", "k", "--out", str(root / "out"),
                               "--live-dir", live or "", *[x.replace("ROOT", str(root)) for x in extra]])
        self.root = root
        return code, json.loads((root / "out/results.json").read_text())

    def pair(self, *extra, **kw):
        return self.run_check("pair", "--model", "m", "--precision", "bf16", "--size", "32x48", *extra, **kw)

    def serve(self, *extra, **kw):
        return self.run_check("serve", "--models", "full=m:bf16", "--models", "compact=m:fp8", "--size", "32x32",
                              "--other-size", "32x48", "--image", "ROOT/input.png", *extra, **kw)

    def lanes(self, **kw):
        return self.run_check("lanes", "--models", "full=m:bf16", "--size", "32x32", "--other-size", "32x48", **kw)

    def test_pair_accepts_equal_arms_and_keeps_the_numbers(self):
        for order in ("off,on", "on,off"):
            code, r = self.pair("--steps", "3", "--order", order, "--after", "true")
            self.assertEqual((code, r["ok"]), (0, True), r)
            self.assertEqual(r["on"]["replay"], {"programs": 12, "command_pages": 108, "capacity_fallback": False})
            self.assertEqual(r["off"]["replay"]["programs"], 0)
            self.assertEqual(r["on"]["timing"]["step_us"], [5, 3, 3])
            self.assertEqual(r["on"]["plan_gib"], 35.2)

    def test_pair_catches_every_fault(self):
        for fault, why in {"latent": "final latents differ", "png": "PNGs differ", "nan": "NaN", "idle": "replay did not run",
                           "fallback": "replay did not run", "format": "loaded as fp8", "crash": "render ended with exit 1"}.items():
            with self.subTest(fault):
                code, r = self.pair(fault=fault)
                self.assertEqual((code, r["ok"]), (1, False))
                self.assertIn(why, r["failure"])

    def test_pair_options_that_must_hold(self):
        self.assertIn("asked for 40", self.pair("--steps", "40")[1]["failure"])
        self.assertIn("the card is not free", self.pair("--after", "false")[1]["failure"])
        self.assertIn("not with the expected PNG", self.pair("--expect", "ROOT/input.png")[1]["failure"])
        with tempfile.TemporaryDirectory() as live:
            code, r = self.pair(live=live)
            self.assertEqual((code, r["on"]["phases"]), (0, ["decode", "loading"]), r)
            code, r = self.pair(live=live, fault="silent")
            self.assertIn("LIVE_MISSING", r["failure"])
            self.assertIn("timing", r["on"])

    def test_serve_accepts_a_sound_engine(self):
        code, r = self.serve()
        self.assertEqual(code, 0, r)
        self.assertEqual(len(r["pictures"]), 9)
        self.assertEqual([(x["exit"], x["ok"]) for x in r["shutdowns"]], [(0, True)])
        self.assertEqual(r["pictures"]["first-alias-again"]["opens"], 4)
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual((r["edits"], r["compared_with_command"]), (True, []))
        self.assertEqual(r["not_compared_with_command"], ["edit", "second", "square", "wide"])

    def test_serve_catches_every_fault(self):
        for fault, why in {"stale": "square-again: the same picture", "idle": "replay did not run",
                           "fallback": "replay did not run", "lost-step": "progress arrived as"}.items():
            with self.subTest(fault):
                code, r = self.serve(fault=fault)
                self.assertEqual(code, 1)
                self.assertIn(why, r["failure"])

    def test_serve_compares_with_the_command(self):
        code, r = self.serve("--expect", "square=ROOT/input.png")
        self.assertEqual(code, 1)
        self.assertIn("replay-off command", r["failure"])

    def test_lanes_accept_shared_groups_and_catch_mixed_ones(self):
        code, r = self.lanes()
        self.assertEqual(code, 0, r)
        self.assertEqual(r["opens_after_cancelled_group"], 1)
        code, r = self.lanes(fault="mixed")
        self.assertEqual(code, 1)
        self.assertIn("the same picture as alone", r["failure"])
        code, r = self.lanes(fault="serial")
        self.assertIn("ran as one group", r["failure"])

    def test_the_built_in_edit_input_is_a_sound_picture(self):
        self.assertEqual(check.png_size(check.red_square()), (256, 256))
        self.assertEqual(self.pair("--image", "red-square")[0], 0)
        self.assertEqual((self.root / "out/red-square.png").read_bytes(), check.red_square())

    def test_a_failed_shutdown_fails_every_mode(self):
        # Every picture is right and complete here. Only the last device close goes wrong.
        for run, last in ((self.pair, None), (self.serve, "first-alias-again"), (self.lanes, "other-after-reload")):
            with self.subTest(run.__name__):
                code, r = run(fault="close")
                self.assertEqual((code, r["ok"], r["shutdowns"][-1]["ok"], r["shutdowns"][-1]["exit"]), (1, False, False, 1))
                self.assertIn("shutdown: engine exit 1", r["failure"])
                self.assertIn("device close unconfirmed", r["failure"])
                if last:
                    self.assertTrue(all(r["checks"].values()))
                    self.assertIn(last, r["pictures"])
        code, r = self.serve("--after", "false")
        self.assertEqual((code, r["shutdowns"][0]["exit"], r["shutdowns"][0]["after_exit"]), (1, 0, 1))
        self.assertIn("the card is not free", r["failure"])

    def test_a_failed_shutdown_does_not_hide_the_first_failure(self):
        code, r = self.serve("--expect", "square=ROOT/input.png", fault="close")
        self.assertEqual(code, 1)
        self.assertRegex(r["failure"], "(?s)replay-off command; then shutdown: engine exit 1")

    def test_an_engine_that_ends_early_fails_even_with_exit_0(self):
        code, r = self.serve(fault="quits")
        self.assertEqual(code, 1)
        self.assertIn("ended before it was asked to", r["failure"])

    def test_a_stop_waits_for_the_drain(self):
        stop = check.Stop()
        stop.draining = True
        stop.signal()
        stop.draining = False
        self.assertRaises(check.Failed, stop.check)
        self.assertRaises(check.Failed, stop.signal)

    def test_damaged_pictures_are_refused(self):
        self.assertEqual(self.pair()[0], 0)
        good = (self.root / "out/on/image.png").read_bytes()
        self.assertEqual(check.png_size(good), (32, 48))
        for bad in (good[:-20], good[:60] + bytes([good[60] ^ 1]) + good[61:], b"x" + good):
            with self.assertRaises(check.Failed):
                check.png_size(bad)


if __name__ == "__main__":
    unittest.main()
