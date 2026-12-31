"""Offline tests of the image replay check against a scripted engine: what it accepts, and each fault it must catch."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zlib

import image_replay_check as check

# One picture per (format, prompt, size, seed), like the engine. FAULT names one thing that goes wrong.
ENGINE = f"#!{sys.executable}" + r'''
import array, base64, hashlib, http.server, json, os, queue, signal, struct, sys, threading, time, zlib
sys.path.insert(0, os.environ["CHECK_DIR"])
FAULT = os.environ.get("FAULT", "")
replay = os.environ["GAUDIUM_IMAGE_REPLAY"] == "1"
args, opts = sys.argv[1:], {}
for flag, value in zip(args[1::2], args[2::2]):
    opts.setdefault(flag, []).append(value)
def say(text):
    print(text, file=sys.stderr, flush=True)
# Per-request lines are written behind the requests, in their order, and may be lost.
behind = queue.Queue()
def write_behind():
    while True:
        text = behind.get()
        if FAULT == "slow-log":
            time.sleep(.3)
            half = len(text) // 2 + 20
            sys.stderr.write(text[:half]); sys.stderr.flush(); time.sleep(.1); text = text[half:]
        say(text)
def tell(text):
    if FAULT.startswith("lost-") and text.startswith("image " + FAULT[5:]) and " ended=client" not in text:
        return
    behind.put(text) if args[0] == "--serve" else say(text)
threading.Thread(target=write_behind, daemon=True).start()
def digest(*key):
    return hashlib.sha256(repr(key).encode()).digest()
def png(size, *key):
    w, h = map(int, size.split("x"))
    raw = b"".join(b"\0" + b"\xff\0\0" * w for _ in range(h)) if FAULT == "red" else b"".join(b"\0" + (digest(*key, size) * (3 * w // 32 + 1))[:3 * w] for _ in range(h))
    chunk = lambda k, v: struct.pack(">I", len(v)) + k + v + struct.pack(">I", zlib.crc32(k + v))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
def live(phase):
    state["live"][phase] = {"ts": time.time() - (3600 if FAULT == "old-times" else 0)}
    if os.environ.get("GAUDI_LIVE_DIR") and FAULT != "silent" and not (FAULT == "blind-reload" and state["opens"] > 1):
        path = os.path.join(os.environ["GAUDI_LIVE_DIR"], f"engine.{os.getpid()}.json")
        # Between requests a record says idle, and names the phases that were.
        record = {"source": "engine", "pid": os.getpid(), "ts": state["live"][phase]["ts"], "phase": "idle" if args[0] == "--serve" else phase}
        if args[0] == "--serve" and FAULT != "no-history": record["published"] = state["live"]
        open(path + ".new", "w").write(json.dumps(record))
        os.replace(path + ".new", path)
        time.sleep(.25)
state = {"loaded": None, "slots": {}, "renders": 0, "waiting": [], "live": {}, "opens": 0}
def opened(lanes, precision):
    state["opens"] += 1; state["live"] = {}
    if FAULT == "format": precision = "fp8"
    live("loading"); live("decode")
    say("[gaudium] HBM before the open: 95.25 GiB free for a 35.20 GiB plan (waited 0 ms)")
    matrix = lanes == 1 and FAULT != "f32" and not (FAULT == "attention" and replay)
    say(f"image flow precision={precision} native_fp8={native()} lanes={lanes} matrix_attention={str(matrix).lower()} replay={str(lanes == 1 and (replay or FAULT == 'control-replays')).lower()}")
def native():
    return str(FAULT == "native" or FAULT == "native-on" and replay).lower()
def programs(n, steps, partial=False):
    if FAULT == "idle": n = 0
    # Two more lookups per step than programs, so the first step has hits of its own.
    hits = 0 if n == 0 or FAULT == "no-hits" else (n + 2) * steps - n
    late = int(FAULT == "missed" and n > 0)
    # All repeats in the first step: the total is right, and no later step replayed.
    full = [] if hits == 0 or FAULT == "first-step" else list(range(2, steps + 1))
    if FAULT == "one-step": full = full[:-1]
    # As many as there should be, but the partial step after them stands in for the first.
    if (FAULT == "stand-in" or partial) and full: full = full[1:] + [steps + 1]
    unkept = int(FAULT == "unkept" and n > 0)
    tell(f"image replay programs={n} command_pages={n * 9} hits={hits} replayed_steps={json.dumps(full, separators=(",", ":"))} late={late} unkept={unkept} capacity_fallback={str(FAULT in ('fallback', 'unkept') and n > 0).lower()}")
if args[0] == "--generate-image":
    args = args[1:]
    size, precision = opts["--size"][0], opts["--precision"][0]
    if FAULT == "crash":
        sys.exit("no card")
    opened(1, precision)
    steps = 3 if FAULT == "few-steps" else int(opts.get("--steps", ["3"])[0])
    programs(12 if replay else 0, steps)
    precision_loaded = "fp8" if FAULT == "format" else precision
    say(f"image timing precision={precision_loaded} native_fp8={native()} load_us=9 condition_us=2 step_us={[5] + [3] * (steps - 1)} capture_us=1 vae_png_us=4 wall_us=20")
    w, h = map(int, size.split("x"))
    edit = hashlib.sha256(open(opts["--image"][0], "rb").read()).hexdigest() if "--image" in opts else None
    latent = array.array("f", [i % 7 for i in range(w * h // 4)])
    if replay and FAULT == "latent":
        latent[3] += 1
    if FAULT == "nan":
        latent[3] = float("nan")
    open(opts["--image-latents"][0], "wb").write(latent.tobytes())
    open(opts["--output"][0], "wb").write(png(size, precision, int(opts["--seed"][0]), opts["--prompt"][0], edit, int(replay and FAULT == "png"), 0))
    sys.exit("Error: device close unconfirmed" if FAULT in ("close", "stale-close") else 0)
OWN_END = {"own-error": "error", "own-stop": "stopped", "own-shutdown": "shutdown", "own-complete": "complete"}
formats = dict(v.split("=") for v in opts["--precision"])
count = int(opts["--parallel"][0].split("=")[1])
lock, turn = threading.Lock(), threading.Lock()
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/slots":
            self.reply(list(state["slots"].values()))
        elif self.path == "/v1/models":
            self.reply({"data": [dict(id=k, precision=v, native_fp8=FAULT == "native", pair_qkv=FAULT == "paired", pair_mlp=False, parallel=count, loaded=state["loaded"] == k) for k, v in formats.items()]})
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
            q = {}
            for part in data.split(b"--gaudium-image-check")[1:-1]:
                head, value = part.split(b"\r\n\r\n", 1)
                name = head.split(b'name="')[1].split(b'"')[0].decode()
                if name == "image[]": q["edit"] = hashlib.sha256(value[:-2]).hexdigest()
                else: q[name] = value[:-2].decode()
        else:
            q = json.loads(data)
        # Requests that wait for the turn at the same time run as one group. The first of them takes it.
        self.go, alone = threading.Event(), count == 1 or FAULT == "serial"
        with lock:
            drives = alone or not state["waiting"]
            if not alone: state["waiting"].append(self)
        if drives:
            turn.acquire()
            with lock:
                members = [self] if alone else list(state["waiting"])
                if not alone: state["waiting"].clear()
            group = {"size": len(members), "left": len(members), "pictures": 0}
            for m in members:
                m.group = group; m.go.set()
        self.go.wait()
        try:
            self.render(q)
        finally:
            with lock:
                self.group["left"] -= 1
                last = self.group["left"] == 0
            if last:
                if count > 1:
                    lost = self.group["size"] - self.group["pictures"]
                    tell(f"image group requests={self.group['size']} pictures={self.group['pictures']} cancelled={0 if FAULT == 'group-error' else lost} failed={str(FAULT == 'group-error' and lost > 0).lower()}")
                turn.release()
    def render(self, q):
        if FAULT == "quits" and state["renders"] == 2:
            os._exit(0)
        with lock:
            if state["loaded"] != q["model"]:
                opened(count, formats[q["model"]]); state["loaded"] = q["model"]
            state["renders"] += 1
            run = f"run{state['renders']}"
            state["slots"][run] = {"run": run, "model": q["model"]}
        self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def ended(how, done):
            seed = 9999 if FAULT == "other-request" and how == "client-cancelled" else q["seed"]
            if not (FAULT == "no-ending" and how == "client-cancelled"):
                tell(f"image request run={'run0' if FAULT == 'other-run' and how == 'client-cancelled' else run} model={json.dumps(q['model'])} size={q['size']} seed={seed} steps={done}/{steps} ended={how}")
        # Requests that the check cancels. Here the server may end them for reasons of its own.
        doomed, how = int(q["seed"]) in (9, 11, 12, 13), "client-cancelled"
        kept, steps = 12 if count == 1 else 0, 4 if FAULT == "short" else int(q["steps"])
        try:
            for i in range(1, steps + 1):
                if doomed and FAULT in OWN_END and i == 4:
                    # The client leaves meanwhile, but that is not why this request ends.
                    time.sleep(.16); how = OWN_END[FAULT]
                    raise BrokenPipeError
                time.sleep(.05)
                if self.gone() and not (doomed and FAULT in OWN_END):
                    raise BrokenPipeError
                if FAULT == "drops" and i == 3 and int(q["seed"]) == 9:
                    # The third event and the end of the response in one piece.
                    text = json.dumps({"type": "image.progress", "step": i, "steps": steps})
                    data = f"data: {text}\n\n".encode()
                    self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data)); how = "error"; raise BrokenPipeError
                if not (FAULT == "lost-step" and i == 4):
                    self.event(json.dumps({"type": "image.progress", "step": i, "steps": steps}))
        except OSError:
            if kept and FAULT != "silent-cancel": programs(kept, 8 if FAULT == "runs-on" else i if FAULT == "late-stop" else i - 1, FAULT == "partial")
            ended(how, i - 1)
            with lock:
                del state["slots"][run]
                if count == 1: state["loaded"] = None
            self.close_connection = True
            return
        if count == 1: programs(kept, steps)
        stale = state["renders"] if FAULT in ("stale", "stale-close") else 0
        mixed = self.group["size"] if FAULT == "mixed" else 0
        picture = png(q["size"], formats[q["model"]], int(q["seed"]), q["prompt"], q.get("edit"), stale, mixed)
        with lock: self.group["pictures"] += 1
        ended("complete", steps)
        self.event(json.dumps({"data": [{"b64_json": base64.b64encode(picture).decode()}] * (2 if FAULT == "two-pictures" else 1)}))
        self.event("[DONE]"); self.wfile.write(b"0\r\n\r\n")
        with lock: del state["slots"][run]
server = http.server.ThreadingHTTPServer(("127.0.0.1", int(opts["--port"][0])), Handler)
server.daemon_threads = True
def close(*_):
    if FAULT in ("close", "stale-close"):
        say("Error: device close unconfirmed")
    os._exit(1 if FAULT in ("close", "stale-close") else 0)
signal.signal(signal.SIGTERM, close)
server.serve_forever()
'''

# The functions between the first line that may launch an engine and the last one that drains it.
START = ("pair", "files_of_build", "Engine.__init__", "Server.__init__", "Engine.__enter__", "Engine.__exit__", "Engine.finish",
         "Engine.known", "Engine.look", "Server.start_up")


class ImageReplayCheck(unittest.TestCase):
    def run_check(self, mode, *extra, fault="", live=None, engine_text=ENGINE, kernel=b"kernel", name=None):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        engine = root / "engine"
        engine.write_text(engine_text)
        engine.chmod(0o755)
        (root / "kernels").mkdir()
        (root / "kernels/one.o").write_bytes(kernel)
        (root / "input.png").write_bytes(b"picture")
        env = {"FAULT": fault, "GAUDI_LIVE_DIR": live or "", "CHECK_DIR": str(Path(check.__file__).parent)}
        said = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(check, "LATE_LINE_S", 3), contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = check.main([mode, "--engine", name or str(engine), "--kernels", str(root / "kernels"), "--out", str(root / "out"),
                               "--live-dir", live or "", *[x.replace("ROOT", str(root)) for x in extra]])
        self.root = root
        return code, json.loads((root / "out/results.json").read_text())

    def pair(self, *extra, **kw):
        return self.run_check("pair", "--model", "m", "--precision", "bf16", "--size", "32x48", *extra, **kw)

    def serve(self, *extra, **kw):
        return self.run_check("serve", "--models", "full=m:bf16", "--models", "compact=m:fp8", "--size", "32x32",
                              "--other-size", "32x48", "--image", "ROOT/input.png", *extra, **kw)

    def lanes(self, *extra, **kw):
        return self.run_check("lanes", "--models", "full=m:bf16", "--size", "32x32", "--other-size", "32x48", *extra, **kw)

    def test_pair_accepts_equal_arms_and_keeps_the_numbers(self):
        for order in ("off,on", "on,off"):
            code, r = self.pair("--steps", "3", "--order", order, "--after", "true")
            self.assertEqual((code, r["ok"], r["exact"]), (0, True, True), r)
            self.assertEqual(r["on"]["replay"], {"programs": 12, "command_pages": 108, "hits": 30, "replayed_steps": [2, 3], "late": 0, "unkept": 0, "capacity_fallback": False})
            self.assertFalse(any(r["off"]["replay"].values()))
            self.assertEqual(r["on"]["timing"]["step_us"], [5, 3, 3])
            self.assertEqual(r["on"]["plan_gib"], 35.2)

    def test_pair_catches_every_fault(self):
        for fault, why in {"latent": "final latents differ", "png": "PNGs differ", "nan": "NaN", "idle": "replay did not run",
                           "no-hits": "replay did not run", "missed": "later steps prepared programs", "red": "one flat colour",
                           "first-step": "not every later step", "one-step": "not every later step", "stand-in": "not every later step", "attention": "differ in more than replay",
                           "control-replays": "off loaded with lanes=1 replay=true",
                           "fallback": "ran out of command pages", "unkept": "ran out of command pages",
                           "format": "loaded as fp8", "crash": "render ended with exit 1"}.items():
            with self.subTest(fault):
                code, r = self.pair(fault=fault)
                self.assertEqual((code, r["ok"]), (1, False))
                self.assertIn(why, r["failure"])
                # A path that does not qualify still says whether the pictures agreed.
                self.assertEqual(r.get("exact", False), fault in ("idle", "no-hits", "missed", "first-step", "one-step", "stand-in", "attention", "control-replays", "fallback", "unkept", "format"))

    def test_a_render_with_replay_off_may_not_replay(self):
        clean = {"programs": 0, "command_pages": 0, "hits": 0, "replayed_steps": [], "late": 0, "unkept": 0, "capacity_fallback": False}
        check.check_path(clean, False, 8)
        for key in clean:
            self.assertRaises(check.Failed, check.check_path, dict(clean, **{key: 1}), False, 8)

    def test_pair_options_that_must_hold(self):
        self.assertIn("asked for 40", self.pair("--steps", "40", fault="few-steps")[1]["failure"])
        self.assertIn("the card is not free", self.pair("--after", "false")[1]["failure"])
        self.assertIn("not with the expected PNG", self.pair("--expect", "ROOT/input.png")[1]["failure"])
        with tempfile.TemporaryDirectory() as live:
            code, r = self.pair(live=live)
            self.assertEqual((code, len(r["on"]["openers"])), (0, 1), r)
            code, r = self.pair(live=live, fault="silent")
            self.assertIn("LIVE_MISSING", r["failure"])
            self.assertIn("timing", r["on"])

    def test_serve_accepts_a_sound_engine(self):
        code, r = self.serve()
        self.assertEqual(code, 0, r)
        self.assertEqual(len(r["pictures"]), 10)
        self.assertEqual([(x["exit"], x["ok"]) for x in r["shutdowns"]], [(0, True)])
        self.assertEqual(r["pictures"]["first-alias-again"]["opens"], 4)
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual((r["edits"], r["compares"], r["compared_with_command"]), (True, "PNG", []))
        self.assertEqual(r["not_compared_with_command"], ["edit", "second", "square", "wide"])
        self.assertEqual([f[0] for f in r["flow"]], ["bf16", "bf16", "fp8", "bf16"])
        self.assertEqual([e["ended"] for e in r["requests"]].count("complete"), 9)
        self.assertEqual(r["pictures"]["cancelled"]["end"]["ended"], "client-cancelled")

    def test_serve_catches_every_fault(self):
        for fault, why in {"stale": "square-again: the same picture", "idle": "replay did not run", "missed": "later steps prepared programs",
                           "unkept": "ran out of command pages", "lost-step": "progress arrived as", "red": "one flat colour",
                           "short": "progress counts 4 steps, asked for 8", "silent-cancel": "0 replay lines", "first-step": "not every later step",
                           "drops": "ended as error, not by its client", "two-pictures": "received 2", "runs-on": "cancelled while it replayed",
                           "late-stop": "cancelled while it replayed", "partial": "cancelled while it replayed",
                           "format": "every load of an alias", "lost-replay": "0 replay lines",
                           "lost-request": "the requests ended as"}.items():
            with self.subTest(fault):
                code, r = self.serve(fault=fault)
                self.assertEqual(code, 1)
                self.assertIn(why, r["failure"])

    def saved_pair(self, *options, fault="", change=None):
        """A passed pair run of the first serve request. `change` may damage what it left behind."""
        code, r = self.pair("--size", "32x32", "--steps", "8", *options, fault=fault)
        self.assertEqual(code, 0, r)
        folder = self.root / "out"
        if change:
            change(folder)
        return folder

    def refused(self, folder, why, name="square", **kw):
        code, r = self.serve("--expect", f"{name}={folder}", **kw)
        self.assertEqual((code, r["ok"]), (1, False))
        self.assertIn(why, r["failure"])

    def test_serve_refuses_a_reference_of_another_request(self):
        for options, why in ((("--precision", "fp8"), "different precision"), (("--size", "32x48"), "different size"), (("--seed", "1"), "different seed"),
                             (("--steps", "40"), "different steps"), (("--image", "red-square"), "different prompt, images"), (("--model", "n"), "different model")):
            with self.subTest(why):
                self.refused(self.saved_pair(*options), why)

    def test_serve_refuses_a_reference_of_another_load(self):
        for fault, why in (("f32", "'matrix_attention': 'false'}, this alias as"), ("native", "'native_fp8': 'true'")):
            with self.subTest(fault):
                self.refused(self.saved_pair(fault=fault), why)
        # The other way round: the references are ordinary, and one alias is loaded in another way.
        self.refused(self.saved_pair(), "this alias as {'precision': 'bf16', 'native_fp8': 'false', 'matrix_attention': 'false'}", fault="f32")
        self.refused(self.saved_pair("--precision", "fp8"), "this alias as {'precision': 'fp8', 'native_fp8': 'true'", name="second", fault="native")

    def test_native_and_converted_fp8_are_no_pair(self):
        code, r = self.pair("--precision", "fp8", fault="native-on")
        self.assertEqual((code, r["exact"]), (1, True))
        self.assertIn("differ in more than replay", r["failure"])
        self.assertIn("'native_fp8': 'true'", r["failure"])

    def test_serve_judges_the_files_of_a_reference_again(self):
        def swap(name, old, new, stored=lambda r: None):
            def change(folder):
                path = folder / name
                data = path.read_bytes()
                self.assertIn(old, data)
                path.write_bytes(data.replace(old, new))
                r = json.loads((folder / "results.json").read_text())
                stored(r)
                (folder / "results.json").write_text(json.dumps(r))
            return change

        def flow(r):
            r["off"]["flow"][0][4] = "true"

        def hits(r):
            r["off"]["replay"]["hits"] = 5

        def not_ok(folder):
            r = json.loads((folder / "results.json").read_text())
            (folder / "results.json").write_text(json.dumps(dict(r, ok=False)))

        def other_latent(folder):
            path = folder / "off/latent.f32"
            data = path.read_bytes()
            path.write_bytes(data[:-4] + struct.pack("<f", struct.unpack("<f", data[-4:])[0] + 1))

        def other_picture(folder):
            (folder / "off/image.png").write_bytes(self.picture_of(b"\0" + b"\1\2\3" * 31 + b"\4\5\6", 32, 1))
        for change, why in ((swap("off/engine.log", b"replay=false", b"replay=true"), "different flow"),
                            (swap("off/engine.log", b"replay=false", b"replay=true", flow), "proves nothing: off loaded with lanes=1 replay=true"),
                            (swap("off/engine.log", b"hits=0", b"hits=5", hits), "proves nothing: replay ran although off"),
                            (other_latent, "different latent"), (other_picture, "PNG is"), (not_ok, "no passed pair run")):
            with self.subTest(why):
                self.refused(self.saved_pair(change=change), why)

    def test_only_the_server_can_say_that_a_client_cancelled(self):
        # Third event, then the server ends the stream 160 ms later for a reason of its own. The client has left by then.
        for fault, why in {"own-error": "ended as error", "own-stop": "ended as stopped", "own-shutdown": "ended as shutdown",
                           "own-complete": "ended as complete", "no-ending": "0 terminal lines", "other-request": "0 terminal lines",
                           "other-run": "is not one of those that were active"}.items():
            with self.subTest(fault):
                code, r = self.serve(fault=fault)
                self.assertEqual(code, 1)
                self.assertIn(why, r["failure"])
                self.assertNotIn("other-grid-after-cancel", r["pictures"])

    def test_serve_agrees_with_real_pair_runs(self):
        folders = {}
        for name, options in {"square": ["--size", "32x32"], "wide": ["--size", "32x48", "--seed", "7"],
                              "edit": ["--size", "32x32", "--image", "red-square"], "second": ["--size", "32x32", "--precision", "fp8"]}.items():
            code, r = self.pair("--steps", "8", *options)
            self.assertEqual(code, 0, r)
            folders[name] = self.root / "out"
        code, r = self.serve("--image", "red-square", *[x for k, v in folders.items() for x in ("--expect", f"{k}={v}")])
        self.assertEqual((code, r["compared_with_command"], r["not_compared_with_command"]), (0, ["edit", "second", "square", "wide"], []), r)

    def test_two_runs_after_each_other_on_one_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])
        for _ in range(2):
            code, r = self.lanes("--port", port)
            self.assertEqual(code, 0, r)

    def test_lanes_accept_a_sound_engine(self):
        code, r = self.lanes()
        self.assertEqual(code, 0, r)
        self.assertEqual(r["opens_after_cancelled_group"], 1)
        self.assertEqual([(e["name"][2], e["ended"]) for e in r["cancelled"]], [(13, "client-cancelled"), (11, "client-cancelled"), (12, "client-cancelled")])
        self.assertEqual(len(r["requests"]), 11)
        self.assertEqual(r["groups"]["both lanes of a group were cancelled"], [[1, 1, 0, False], [2, 0, 2, False]])
        self.assertEqual(r["groups"]["one of two lanes was cancelled"], [[1, 1, 0, False], [2, 1, 1, False]])

    def test_late_and_torn_lines_are_awaited(self):
        for run in (self.serve, self.lanes):
            with self.subTest(run.__name__):
                code, r = run(fault="slow-log")
                self.assertEqual(code, 0, r)

    def test_lanes_catch_every_fault(self):
        for fault, why in {"mixed": "the same picture as alone", "own-error": "ended as error", "no-ending": "0 terminal lines", "paired": "the server lists",
                           "lost-group": "two requests ran as one group", "lost-request": "the requests ended as", "serial": "two requests alternate", "group-error": "one of two lanes was cancelled",
                           "format": "has the format asked for", "short": "asked for 8", "two-pictures": "received 2"}.items():
            with self.subTest(fault):
                code, r = self.lanes(fault=fault)
                self.assertEqual(code, 1)
                self.assertIn(why, r["failure"])

    def test_the_built_in_edit_input_is_a_sound_picture(self):
        self.assertEqual(check.png_size(check.red_square()), (256, 256))
        self.assertEqual(self.pair("--image", "red-square")[0], 0)
        self.assertEqual((self.root / "out/red-square.png").read_bytes(), check.red_square())

    def test_a_server_is_judged_by_the_phases_its_record_keeps(self):
        with tempfile.TemporaryDirectory() as live:
            for run in (self.serve, self.lanes):
                with self.subTest(run.__name__):
                    code, r = run(live=live)
                    self.assertEqual((code, r["dashboard_checked"]), (0, True), r)
                    opens = {"serve": 4, "lanes": 2}[run.__name__]
                    self.assertEqual(len(r["openers"]), opens)
                    self.assertTrue(all(min(o["loading"], o["decode"]) >= o["since"] for o in r["openers"]))
                    # A server that reloads shows every open anew. What it showed of the first does not count for the second.
                    for fault, n in {"no-history": 1, "blind-reload": 2, "old-times": 1}.items():
                        code, r = run(live=live, fault=fault)
                        self.assertEqual(code, 1, fault)
                        self.assertIn(f"LIVE_MISSING: open {n} ", r["failure"])
                        self.assertEqual(len(r["pictures"]), {"serve": 10, "lanes": 8}[run.__name__])

    def test_a_record_that_an_earlier_process_left_does_not_count(self):
        start = subprocess.Popen
        for age, missing in ((3600, True), (0, False)):
            with tempfile.TemporaryDirectory() as live:
                def popen(*a, **kw):
                    child = start(*a, **kw)
                    old = {"ts": time.time() + 5 - 5 * (age == 0) - age}
                    (Path(live) / f"job.{child.pid}.json").write_text(json.dumps(
                        {"source": "engine", "pid": child.pid, "phase": "decode", **old, "published": {"loading": old, "decode": old}}))
                    return child
                for run in (self.pair, self.serve):
                    with self.subTest(age=age, run=run.__name__), mock.patch.object(check.subprocess, "Popen", popen):
                        code, r = run(live=live, fault="silent")
                        # A command opens the card as it starts. A server does so for a request, which comes after this record.
                        self.assertEqual(code, int(missing or run == self.serve), r)
                        if code:
                            self.assertIn("LIVE_MISSING: open 1 ", r["failure"])

    def test_serve_refuses_a_reference_of_another_build(self):
        # The numbers of all these loads are the same. Only the program or its kernels are not.
        other = ENGINE + "# another build\n"
        for kw in ({"engine_text": other}, {"kernel": b"other"}):
            with self.subTest(kw=list(kw)):
                self.refused(self.saved_pair(), "was made by another build", **kw)
                self.assertFalse((self.root / "out/engine.log").exists())

        def stored(arms, **new):
            def change(folder):
                r = json.loads((folder / "results.json").read_text())
                for arm in arms:
                    r[arm]["build"].update(new)
                (folder / "results.json").write_text(json.dumps(r))
            return change
        both = ("off", "on")
        # The same file on disk, but another program ran, as behind a launcher.
        self.refused(self.saved_pair(change=stored(both, running_sha256="0" * 64)), "square: the reference is of another build")
        self.refused(self.saved_pair(change=stored(both, running_sha256=None)), "a build is not known")
        self.refused(self.saved_pair(change=stored(both, kernels_sha256=None)), "a build is not known")
        self.refused(self.saved_pair(change=stored(["on"], engine_sha256="0" * 64)), "the arms ran different builds")

    def test_results_name_the_build_that_ran(self):
        python = check.sha(Path(os.path.realpath(sys.executable)).read_bytes())
        launcher = f"#!/bin/sh\nexec {sys.executable} \"$(dirname \"$0\")/real\" \"$@\"\n"
        folder = self.saved_pair()
        first = json.loads((folder / "results.json").read_text())
        self.assertEqual(first["off"]["build"], first["on"]["build"])
        self.assertEqual(first["off"]["build"]["engine_sha256"], check.sha(ENGINE.encode()))
        code, r = self.serve("--expect", f"square={folder}")
        self.assertEqual((code, r["build"], r["references"]["square"]["build"]), (0, first["off"]["build"], first["off"]["build"]))
        # What a launcher starts in its own place is what counts as running.
        with tempfile.TemporaryDirectory() as home:
            (Path(home) / "real").write_text(ENGINE)
            path = Path(home) / "launch"
            path.write_text(launcher)
            path.chmod(0o755)
            code, r = self.serve(name=str(path))
            self.assertEqual((code, r["build"]["running_sha256"]), (0, python), r)
            self.assertEqual(r["build"]["engine_sha256"], check.sha(launcher.encode()))

    def test_a_build_that_changes_during_the_run_fails(self):
        for name in ("engine", "kernels/one.o"):
            with self.subTest(name):
                code, r = self.pair("--after", f"sh -c 'echo \"#\" >> ROOT/{name}'")
                self.assertEqual(code, 1)
                self.assertIn("changed during the run", r["failure"])

    def test_a_bare_name_is_the_program_on_the_path(self):
        with tempfile.TemporaryDirectory() as here, tempfile.TemporaryDirectory() as there, contextlib.chdir(here):
            for folder, text in ((here, "#!/bin/sh\nexit 9\n"), (there, ENGINE)):
                (Path(folder) / "gaudium").write_text(text)
                (Path(folder) / "gaudium").chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": there + os.pathsep + os.environ["PATH"]}):
                for run in (self.pair, self.serve):
                    code, r = run(name="gaudium")
                    self.assertEqual((code, r["engine"]), (0, f"{there}/gaudium"), r)
                    self.assertEqual((r.get("off") or r)["build"]["engine_sha256"], check.sha(ENGINE.encode()))
                self.assertEqual(self.pair(name="./gaudium")[1]["engine"], f"{os.getcwd()}/gaudium")
            # Not on the path: the file in the working directory is no answer.
            code, r = self.pair(name="gaudium")
            self.assertEqual((code, r["failure"]), (1, "Failed: there is no program gaudium"))

    def signalled(self, run, at, number=signal.SIGTERM):
        """One run that gets a signal when it first comes to `at`, a line of the check. Without `at`, the lines it comes to."""
        children, lines, start = [], [], subprocess.Popen

        def popen(*a, **kw):
            children.append(start(*a, **kw))
            if at == "launched":
                os.kill(os.getpid(), number)
            return children[-1]

        def trace(frame, event, _):
            code = frame.f_code
            if code.co_filename != check.__file__ or code.co_qualname not in START or signal.getsignal(number) in (signal.SIG_DFL, signal.default_int_handler):
                return None
            if event == "line" and (code.co_qualname, frame.f_lineno) not in lines:
                lines.append((code.co_qualname, frame.f_lineno))
                if lines[-1] == at:
                    os.kill(os.getpid(), number)
            return trace
        try:
            with mock.patch.object(check.subprocess, "Popen", popen):
                sys.settrace(trace)
                try:
                    code, r = run()
                finally:
                    sys.settrace(None)
            left = [c.pid for c in children if c.poll() is None]
        finally:
            for c in children:
                if c.poll() is None:
                    c.kill()
                c.wait()
        if at:
            self.assertEqual(left, [], f"{at}: an engine outlived the run")
            self.assertEqual((code, len(r.get("shutdowns", []))), (1, len(children)), (at, r))
            self.assertIn(f"stopped by {signal.Signals(number).name}", r["failure"], at)
        return lines

    def every_line(self, run, part):
        lines = self.signalled(run, None)
        self.assertGreater(len(lines), 30)
        for at in lines[part::4]:
            self.signalled(run, at)

    def test_a_signal_at_any_line_of_a_pair_leaves_no_engine_1(self):
        self.every_line(self.pair, 0)

    def test_a_signal_at_any_line_of_a_pair_leaves_no_engine_2(self):
        self.every_line(self.pair, 1)

    def test_a_signal_at_any_line_of_a_pair_leaves_no_engine_3(self):
        self.every_line(self.pair, 2)

    def test_a_signal_at_any_line_of_a_pair_leaves_no_engine_4(self):
        self.every_line(self.pair, 3)

    def test_a_signal_while_a_server_starts_leaves_no_engine(self):
        lines = [x for x in self.signalled(self.serve, None) if x[0] in ("Engine.__init__", "Server.__init__", "Engine.__enter__", "Server.start_up")]
        self.assertGreater(len(lines), 15)
        for at in lines:
            self.signalled(self.serve, at)

    def test_a_signal_in_the_launch_itself_leaves_no_engine(self):
        for run in (self.pair, self.serve, self.lanes):
            for number in (signal.SIGTERM, signal.SIGINT):
                with self.subTest(run=run.__name__, number=number):
                    self.signalled(run, "launched", number)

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
        code, r = self.serve(fault="stale-close")
        self.assertEqual(code, 1)
        self.assertRegex(r["failure"], "(?s)square-again: the same picture as before; then shutdown: engine exit 1")

    def quits(self, arrange):
        """A server that ends with exit 0 in its third request. `arrange` sets what the check sees as it begins to drain.
        Returns the results and what kept `arrange` from doing so. The real drain runs either way."""
        children, broken, start, leave = [], [], subprocess.Popen, check.Engine.__exit__

        def popen(*a, **kw):
            children.append(start(*a, **kw))
            return children[-1]

        def drain(engine, *why):
            try:
                arrange(engine.child)
            except Exception as error:
                broken.append(error)
            return leave(engine, *why)
        with mock.patch.object(check.subprocess, "Popen", popen), mock.patch.object(check.Engine, "__exit__", drain):
            code, r = self.serve(fault="quits")
        self.assertEqual((code, r["ok"], len(children), len(r["shutdowns"])), (1, False, 1, 1), r)
        # The process is really gone and collected.
        self.assertEqual((children[0].returncode, r["shutdowns"][0]["exit"]), (0, 0))
        self.assertRaises(ChildProcessError, os.waitpid, children[0].pid, os.WNOHANG)
        return r, broken

    @staticmethod
    def ended(seconds):
        """Collect the process first. The kernel tells when it has ended, and one that still serves is not waited for longer."""
        def arrange(child):
            process = os.pidfd_open(child.pid)
            try:
                if not select.select([process], [], [], seconds)[0]:
                    raise TimeoutError("the engine still runs")
            finally:
                os.close(process)
            child.wait()
        return arrange

    @staticmethod
    def running_once(looks):
        """Let the first look find a process, whatever the kernel says by then."""
        def arrange(child):
            real = child.poll

            def poll():
                looks.append(None if not looks else real())
                return looks[-1]
            child.poll = poll
        return arrange

    def test_an_engine_that_ends_early_fails_even_with_exit_0(self):
        # The process can be collected by the time the check drains it.
        r, broken = self.quits(self.ended(30))
        self.assertEqual(broken, [])
        # The first error stays the first.
        self.assertRegex(r["failure"], "^(Failed: )+stream failed: .*; then shutdown: the engine ended before it was asked to")
        self.assertFalse(r["shutdowns"][0]["ok"])
        self.assertEqual(list(r["pictures"]), ["square", "other-grid"])

    def test_an_engine_whose_socket_closes_before_it_ends_fails_as_well(self):
        # The kernel closes the connection first, so the first look still finds a process.
        looks = []
        r, broken = self.quits(self.running_once(looks))
        self.assertEqual((broken, looks[0], looks[-1]), ([], None, 0))
        self.assertRegex(r["failure"], "^Failed: stream failed: ")
        self.assertNotIn("shutdown", r["failure"])
        self.assertEqual(list(r["pictures"]), ["square", "other-grid"])

    def test_a_failure_before_an_engine_ends_early_still_drains_it(self):
        # The check refuses the first picture, so the server never comes to the request in which it ends.
        for arrange, late in ((self.ended(0), [TimeoutError]), (self.running_once([]), [])):
            with self.subTest(late=late), mock.patch.object(check, "png_size", side_effect=check.Failed("the first picture is refused")):
                r, broken = self.quits(arrange)
                self.assertEqual([type(x) for x in broken], late)
                self.assertEqual((r["failure"], r["pictures"]), ("Failed: the first picture is refused", {}))
                # It was still there to be asked, and ended because of that.
                self.assertTrue(r["shutdowns"][0]["ok"])

    def test_a_signal_only_leaves_a_note(self):
        before = signal.getsignal(signal.SIGTERM)
        with check.Stop() as stop:
            stop.check()
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)
            self.assertRaisesRegex(check.Stopped, "SIGTERM", stop.check)
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)
        # A shell lets its background jobs ignore the interrupt key.
        with mock.patch.object(signal, "getsignal", return_value=signal.SIG_IGN), check.Stop() as stop:
            self.assertEqual(stop.before, {})

    @staticmethod
    def picture_of(raw, width=32, height=48):
        """A PNG of these rows, each with its filter byte."""
        good = check.red_square()
        part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        return good[:8] + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(raw)) + part(b"IEND", b"")

    def test_the_lines_are_those_of_the_engine(self):
        """The scripted engine writes its own lines. These come from the Rust sources, where unit tests pin them."""
        engine = Path(__file__).resolve().parents[2] / "gaudium/src"

        def lines(file, start, **values):
            text = (engine / file).read_text().replace('\\"', "\x01")
            found = [x.replace("\x01", '"') for x in re.findall(f'"([^"\n]*{start}[^"\n]*)"', text)]
            self.assertTrue(found, start)
            return [re.sub(r"{(\w*)[^}]*}", lambda m: values.pop(m[1], None) or next(rest), x) for x in found for rest in [iter(values.pop("rest", ()))]]
        replay = lines("engine/qwen_image/direct_flow/replay.rs", "image replay programs=0")
        self.assertEqual([check.replay_line(x + "\n")["replayed_steps"] for x in replay], [[], [2, 4]])
        groups = lines("engine/qwen_image/direct/lanes.rs", "image group requests=\\d")
        self.assertTrue(all(check.GROUP.fullmatch(x) for x in groups), groups)
        [end] = lines("server/images/lanes.rs", "image request run=", why="shutdown")
        self.assertEqual(check.ENDING.findall(end), [("r", '"quick"', "256x256", "5", "3", "8", "shutdown")])
        [flow] = lines("engine/qwen_image/direct_flow.rs", "image flow precision=", rest=["fp8", "false", "1", "true", "true"])
        self.assertEqual(check.FLOW.findall(flow), [("fp8", "false", "1", "true", "true")])
        [plan] = lines("engine/direct_hbm.rs", "HBM before the open", rest=["95.25", "35.20", "0"])
        self.assertEqual(check.plan(plan), {"free_gib": 95.25, "plan_gib": 35.2})

    def test_damaged_pictures_are_refused(self):
        self.assertEqual(self.pair()[0], 0)
        good = (self.root / "out/on/image.png").read_bytes()
        flat = [b"\0" + bytes(colour) * 32 for colour in ((255, 0, 0), (7, 7, 7), (1, 2, 3))]
        for row in flat:
            with self.assertRaisesRegex(check.Failed, "one flat colour"):
                check.png_size(self.picture_of(row * 48))
        self.assertEqual(check.png_size(self.picture_of(flat[0] * 47 + flat[1])), (32, 48))
        with self.assertRaisesRegex(check.Failed, "filtered rows"):
            check.png_size(self.picture_of(b"\1" + flat[0][1:] + flat[0] * 47))
        self.assertEqual(check.png_size(good), (32, 48))
        for bad in (good[:-20], good[:60] + bytes([good[60] ^ 1]) + good[61:], b"x" + good):
            with self.assertRaises(check.Failed):
                check.png_size(bad)


if __name__ == "__main__":
    unittest.main()
