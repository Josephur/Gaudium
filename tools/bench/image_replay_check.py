#!/usr/bin/env python3
"""Check that Qwen-Image program replay changes no picture: matched renders, serving, cancellation and lanes

Run under one exclusive card grant. Each mode starts and drains its own engine
processes and writes results.json with every measurement and check.

  pair   one CLI render with GAUDIUM_IMAGE_REPLAY=0 and one with 1. The final
         latents and the PNG must match byte for byte.
  serve  one lane, two aliases. Streaming, a second grid, a repeat, a
         cancellation followed by another grid, an edit and an alias round trip.
  lanes  one alias with several lanes. Pictures of a shared group against the
         same requests alone, a cancelled neighbour, a cancelled group, a reload.

Exact pictures prove nothing when the wrong path ran, so every mode also reads
the engine's own lines: how many programs a render kept, whether it ran out of
command pages, the loaded formats, the memory plan and the number of opens.
"""
import argparse
import array
import base64
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

APPLE = "A bright red apple on a white table, studio photograph."
RECOLOR = "Change the red square to a blue square. Keep the white background."
REPLAY = re.compile(r"^image replay programs=(\d+) command_pages=(\d+) capacity_fallback=(true|false)$", re.M)
FLOW = re.compile(r"^image flow lanes=(\d+) matrix_attention=(true|false) replay=(true|false)$", re.M)
PLAN = re.compile(r"HBM before the open: ([\d.]+) GiB free for a ([\d.]+) GiB plan")
TIMING = re.compile(r"^image timing (.*)$", re.M)


class Failed(Exception):
    """A check that did not hold."""


def need(condition, why):
    if not condition:
        raise Failed(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def png_size(data):
    """Width and height of a complete 8-bit RGB PNG that is not one flat colour."""
    need(data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG")
    at, body, size = 8, b"", None
    while at < len(data):
        need(at + 12 <= len(data), "cut PNG")
        n, kind = struct.unpack(">I4s", data[at:at + 8])
        part = data[at + 8:at + 8 + n]
        need(len(data) >= at + 12 + n and zlib.crc32(kind + part) == int.from_bytes(data[at + 8 + n:at + 12 + n], "big"),
             f"damaged PNG chunk {kind}")
        if kind == b"IHDR":
            w, h, depth, colour = struct.unpack(">IIBB", part[:10])
            need((depth, colour) == (8, 2), f"PNG has depth {depth} and colour type {colour}")
            size = w, h
        elif kind == b"IDAT":
            body += part
        at += 12 + n
    need(size and kind == b"IEND", "PNG has no header or end")
    raw = zlib.decompress(body)
    need(len(raw) == size[1] * (1 + 3 * size[0]), "PNG has the wrong number of pixels")
    need(len(set(raw[1:1 + 3 * size[0]])) > 1 or len(set(raw)) > 2, "PNG is one flat colour")
    return size


def red_square():
    """The built-in edit input: a red square on a white 256x256 field."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    white, red = b"\xff\xff\xff", bytes((220, 30, 30))
    blank, middle = b"\0" + white * 256, b"\0" + white * 48 + red * 160 + white * 48
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(blank * 48 + middle * 160 + blank * 48)) + chunk(b"IEND", b""))


def edit_input(args, name):
    if name != "red-square":
        return Path(name)
    path = args.out / "red-square.png"
    path.write_bytes(red_square())
    return path


def latent_stats(data, width, height):
    need(len(data) == width * height, f"{len(data)} latent bytes for {width}x{height}")
    x = array.array("f", data)
    if sys.byteorder == "big":
        x.byteswap()
    need(all(map(math.isfinite, x)), "latent holds NaN or infinity")
    mean = math.fsum(x) / len(x)
    deviation = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / len(x))
    need(deviation > 0, "latent is constant")
    return {"mean": mean, "std": deviation}


def replay_line(log):
    """The one replay line of a render: programs kept, their command pages, and whether pages ran out."""
    found = REPLAY.findall(log)
    need(len(found) == 1, f"{len(found)} replay lines for one render")
    programs, pages, fallback = found[0]
    return {"programs": int(programs), "command_pages": int(pages), "capacity_fallback": fallback == "true"}


def check_path(replay, on):
    """A render that fell back is still right, but it does not qualify replay."""
    if on:
        need(replay["programs"] > 0 and not replay["capacity_fallback"], f"replay did not run to the end: {replay}")
    else:
        need(replay == {"programs": 0, "command_pages": 0, "capacity_fallback": False}, f"replay ran although off: {replay}")


def timing(log):
    found = TIMING.findall(log)
    need(len(found) == 1, f"{len(found)} timing lines")
    fields = dict(re.findall(r"(\w+)=(\[[^]]*\]|\S+)", found[0]))
    return {k: json.loads(v) if v[0] in "[0123456789" else v for k, v in fields.items()}


def plan(log):
    found = PLAN.findall(log)
    need(len(found) == 1, f"{len(found)} memory plans")
    return {"free_gib": float(found[0][0]), "plan_gib": float(found[0][1])}


class Stop:
    """SIGTERM ends the run, but never while an engine drains."""

    def __init__(self):
        self.draining = self.asked = False

    def signal(self, *_):
        self.asked = True
        self.check()

    def check(self):
        if self.asked and not self.draining:
            raise Failed("stopped by a signal")


class Engine:
    """One engine process. Leaving the block asks it to drain and waits. It is never killed.

    How it ended counts as much as its pictures: the engine returns the result of its
    last device close as its exit status, so any other end fails the run.
    """

    done = False  # ended by itself after a complete render, not by a request to stop

    def __init__(self, args, log, command, replay):
        self.args, self.path, self.phases = args, log, set()
        env = dict(os.environ, GAUDIUM_IMAGE_REPLAY="1" if replay else "0")
        self.start = time.monotonic()
        with log.open("wb") as out:
            # GAUDIUM_H6 may name an open file that the caller handed down.
            self.child = subprocess.Popen([args.engine, *command], stdout=out, stderr=subprocess.STDOUT, env=env, close_fds=False)

    def __enter__(self):
        return self

    def __exit__(self, kind, earlier, _):
        self.args.stop.draining = True
        wrong = []
        try:
            if self.child.poll() is None:
                self.child.terminate()
            elif not self.done:
                wrong.append("the engine ended before it was asked to")
            while self.child.poll() is None:
                self.look()
                time.sleep(.1)
            if self.child.returncode != 0:
                wrong.append(f"engine exit {self.child.returncode}: {self.log()[-1500:]}")
            if self.args.after:
                after = subprocess.run(shlex.split(self.args.after)).returncode
                if after:
                    wrong.append(f"the card is not free: {self.args.after} exit {after}")
        finally:
            self.args.stop.draining = False
        self.args.results.setdefault("shutdowns", []).append(
            {"log": str(self.path.relative_to(self.args.out)), "exit": self.child.returncode, "after_exit": after if self.args.after else None,
             "unloading_seen": "unloading" in self.phases, "ok": not wrong})
        if wrong:
            why = "shutdown: " + "; ".join(wrong)
            # Keep the first failure and the one of the shutdown.
            raise Failed(f"{type(earlier).__name__}: {earlier}; then {why}" if earlier else why) from earlier
        self.args.stop.check()

    def log(self, start=0):
        return self.path.read_bytes()[start:].decode(errors="replace")

    def look(self):
        """Note which phases the engine reports to the dashboard."""
        for path in Path(self.args.live_dir).glob(f"*.{self.child.pid}.json") if self.args.live_dir else ():
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if record.get("source") == "engine" and record.get("pid") == self.child.pid:
                self.phases.add(record.get("phase"))

    def check_phases(self):
        if self.args.live_dir:
            need({"loading", "decode"} <= self.phases, f"LIVE_MISSING: the dashboard saw only {sorted(map(str, self.phases))}")
        return sorted(map(str, self.phases))

    def finish(self):
        while self.child.poll() is None:
            self.look()
            time.sleep(.1)
        self.done = True
        need(self.child.returncode == 0, f"render ended with exit {self.child.returncode}")
        return time.monotonic() - self.start


def grid(size):
    width, height = map(int, size.split("x"))
    return width, height


def pair(args):
    arms, engines, shape = {}, [], grid(args.size)
    for name in args.order.split(","):
        on = {"off": False, "on": True}[name]
        out = args.out / name
        out.mkdir()
        command = ["--generate-image", "--model", args.model, "--kernels", args.kernels, "--precision", args.precision,
                   "--size", args.size, "--seed", str(args.seed), "--prompt", args.prompt or (RECOLOR if args.image else APPLE),
                   "--output", str(out / "image.png"), "--image-latents", str(out / "latent.f32")]
        for image in args.image:
            command += ["--image", str(edit_input(args, image))]
        if args.steps:
            command += ["--steps", str(args.steps)]
        with Engine(args, out / "engine.log", command, on) as engine:
            seconds = engine.finish()
        log = engine.log()
        times, latent, png = timing(log), (out / "latent.f32").read_bytes(), (out / "image.png").read_bytes()
        arm = {"process_s": round(seconds, 3), **plan(log), "flow": FLOW.findall(log), "replay": replay_line(log), "timing": times,
               "latent": {"sha256": sha(latent), **latent_stats(latent, *shape)}, "png_sha256": sha(png),
               "phases": sorted(map(str, engine.phases))}
        arms[name] = args.results[name] = arm
        engines.append(engine)
        need(times["precision"] == args.precision, f"loaded as {times['precision']}, asked for {args.precision}")
        need(png_size(png) == shape, f"PNG is {png_size(png)}")
        need(not args.steps or len(times["step_us"]) == args.steps, f"{len(times['step_us'])} steps, asked for {args.steps}")
        check_path(arm["replay"], on)
        steps = times["step_us"]
        print(f"{name}: load {times['load_us'] / 1e6:.2f} s, first step {steps[0] / 1e3:.0f} ms, later "
              f"{sum(steps[1:]) / max(1, len(steps) - 1) / 1e3:.0f} ms, {len(steps)} steps, VAE and PNG {times['vae_png_us'] / 1e6:.2f} s, "
              f"render {times['wall_us'] / 1e6:.2f} s, plan {arm['plan_gib']} GiB, {arm['replay']}", flush=True)
    off, on = arms["off"], arms["on"]
    need(off["latent"]["sha256"] == on["latent"]["sha256"], "final latents differ")
    need(off["png_sha256"] == on["png_sha256"], "PNGs differ")
    need(off["plan_gib"] == on["plan_gib"], "memory plans differ")
    need(len(off["timing"]["step_us"]) == len(on["timing"]["step_us"]), "step counts differ")
    if args.expect:
        need(off["png_sha256"] == sha(Path(args.expect).read_bytes()), "both arms agree, but not with the expected PNG")
    for engine in engines:
        engine.check_phases()
    print(f"exact: latent {off['latent']['sha256'][:16]}, PNG {off['png_sha256'][:16]}")


class Stream:
    """One streamed picture request on its own thread, with the arrival time of each event."""

    def __init__(self, server, body, image=None):
        self.steps, self.data, self.error, self.total = [], [], None, None
        self.arrived = queue.Queue()
        self.size, self.server = grid(body["size"]), server
        body = dict(body, stream=True)
        path, kind, payload = "/v1/images/generations", "application/json", json.dumps(body).encode()
        if image is not None:
            mark = "gaudium-image-check"
            fields = [(k, None, (v if isinstance(v, str) else json.dumps(v)).encode()) for k, v in body.items()]
            fields.append(("image[]", "input.png", image))
            payload = b"".join(
                f'--{mark}\r\nContent-Disposition: form-data; name="{k}"{f"; filename={chr(34)}{f}{chr(34)}" if f else ""}\r\n\r\n'.encode()
                + v + b"\r\n" for k, f, v in fields) + f"--{mark}--\r\n".encode()
            path, kind = "/v1/images/edits", f"multipart/form-data; boundary={mark}"
        self.connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=900)
        self.connection.request("POST", path, payload, {"Content-Type": kind})
        self.socket = self.connection.sock
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            response = self.connection.getresponse()
            if response.status != 200:
                raise Failed(f"HTTP {response.status}: {response.read(500)!r}")
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                text = line[6:].strip().decode()
                event = {"done": True} if text == "[DONE]" else json.loads(text)
                if event.get("type") == "image.progress":
                    need(not self.data, "progress after the result")
                    self.total = event["steps"]
                    self.steps.append((event["step"], time.monotonic()))
                else:
                    self.data.append(event)
                self.arrived.put(event)
        except Exception as why:  # reported by the reader of this request
            self.error = why
        self.arrived.put(None)

    def after(self, count):
        """Wait for `count` progress events."""
        while len(self.steps) < count:
            need(self.arrived.get(timeout=900) is not None, f"stream ended after {len(self.steps)} steps: {self.error} {self.data}")

    def leave(self):
        self.socket.shutdown(socket.SHUT_RDWR)
        self.thread.join(60)
        need(not self.data, "a cancelled request received a result")

    def png(self):
        self.thread.join(900)
        need(not self.thread.is_alive() and self.error is None, f"stream failed: {self.error}")
        need([i for i, _ in self.steps] == list(range(1, (self.total or 0) + 1)) and self.steps,
             f"progress arrived as {[i for i, _ in self.steps]} of {self.total}")
        need(len(self.data) == 2 and self.data[1] == {"done": True} and "data" in self.data[0], f"stream ended with {str(self.data)[:300]}")
        data = base64.b64decode(self.data[0]["data"][0]["b64_json"], validate=True)
        need(png_size(data) == self.size, f"PNG is {png_size(data)}, asked for {self.size}")
        return data

    def step_ms(self):
        at = [t for _, t in self.steps]
        return [round((b - a) * 1e3, 1) for a, b in zip(at, at[1:])]


class Server(Engine):
    def __init__(self, args, aliases, lanes):
        with socket.socket() as s:
            s.bind(("127.0.0.1", args.port))
            self.port = s.getsockname()[1]
        command = ["--serve", "--host", "127.0.0.1", "--port", str(self.port), "--kernels", args.kernels, "--idle-park", "0"]
        for name, (path, precision) in aliases.items():
            command += ["--model", f"{name}={path}", "--precision", f"{name}={precision}", "--parallel", f"{name}={lanes}"]
        super().__init__(args, args.out / "engine.log", command, True)

    def call(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        try:
            c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def wait(self, what, ready, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            need(self.child.poll() is None, f"engine exit {self.child.returncode}: {self.log()[-1500:]}")
            self.look()
            try:
                if ready():
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(.1)
        raise Failed(f"no {what} after {seconds} s: {self.log()[-800:]}")

    def start_up(self):
        self.wait("answer", lambda: self.call("GET", "/health")[0] == 200, 120)

    def models(self):
        return {m["id"]: m for m in self.call("GET", "/v1/models")[1]["data"]}

    def loaded(self):
        return [k for k, m in self.models().items() if m["loaded"]]

    def quiet(self):
        """Wait until no request holds a slot."""
        self.wait("free slots", lambda: self.call("GET", "/slots")[1] == [], 180)

    def opens(self):
        return len(PLAN.findall(self.log()))

    def picture(self, body, image=None):
        """One request on a single lane, with the replay line it left in the log."""
        start = self.path.stat().st_size
        began = time.monotonic()
        stream = Stream(self, body, image)
        while stream.thread.is_alive():
            self.look()
            stream.thread.join(.2)
        png = stream.png()
        self.quiet()
        return png, {"wall_s": round(time.monotonic() - began, 3), "step_ms": stream.step_ms(), "png_sha256": sha(png),
                     "opens": self.opens(), "replay": replay_line(self.log(start))}


def body(model, size, seed, prompt=APPLE, steps=8):
    return {"model": model, "prompt": prompt, "size": size, "seed": seed, "steps": steps}


class Record:
    """Named checks, kept in the results whether they hold or not. The first failure stops the run."""

    def __init__(self, results):
        self.pictures, self.checks = results.setdefault("pictures", {}), results.setdefault("checks", {})

    def check(self, name, condition):
        self.checks[name] = bool(condition)
        print(("pass  " if condition else "FAIL  ") + name, flush=True)
        need(condition, name)


def serve(args):
    names = list(args.models)
    need(len(names) == 2, "serve takes two --models")
    first, second = names
    reference = {k: Path(v).read_bytes() for k, v in args.expect}
    # Say what a pass does not cover.
    wanted = {"square", "wide", "second"} | ({"edit"} if args.image else set())
    args.results.update(edits=bool(args.image), compared_with_command=sorted(wanted & set(reference)),
                        not_compared_with_command=sorted(wanted - set(reference)))
    need(set(reference) <= wanted, "--expect edit needs --image")
    note = Record(args.results)

    with Server(args, args.models, 1) as server:
        server.start_up()

        def picture(label, request, image=None, like=None, expect=None):
            png, facts = server.picture(request, image)
            note.pictures[label] = facts
            (args.out / f"{label}.png").write_bytes(png)
            check_path(facts["replay"], True)
            if like is not None:
                note.check(f"{label}: the same picture as before", png == like)
            if expect in reference:
                note.check(f"{label}: the picture of the replay-off command", png == reference[expect])
            return png

        square, wide = body(first, args.size, 42), body(first, args.other_size, 7)
        a = picture("square", square, expect="square")
        listed = server.models()
        args.results["models"] = listed
        note.check("both aliases report their format and one lane",
                   all(listed[k]["precision"] == args.models[k][1] and listed[k]["parallel"] == 1 for k in names))
        b = picture("other-grid", wide, expect="wide")
        picture("square-again", square, like=a)
        note.check("three grids in one load", server.opens() == 1 and server.loaded() == [first])

        gone = Stream(server, body(first, args.size, 9))
        gone.after(3)
        gone.leave()
        server.quiet()
        server.wait("unload after the cancellation", lambda: server.loaded() == [], 180)
        # The cancelled render holds its programs until it releases them, and says how many there were.
        note.check("cancelled while programs were kept", int(REPLAY.findall(server.log())[-1][0]) > 0)
        picture("other-grid-after-cancel", wide, like=b)
        note.check("a cancellation opens the card again once", server.opens() == 2 and server.loaded() == [first])

        if args.image:
            data = edit_input(args, args.image).read_bytes()
            edit = body(first, args.size, 42, RECOLOR)
            c = picture("edit", edit, data, expect="edit")
            picture("square-after-edit", square, like=a)
            picture("edit-again", edit, data, like=c)

        d = picture("second-alias", body(second, args.size, 42), expect="second")
        note.check("the second alias has the card alone", server.loaded() == [second] and server.opens() == 3)
        note.check("two formats, two pictures", d != a or args.models[first][1] == args.models[second][1])
        picture("first-alias-again", square, like=a)
        note.check("the first alias is back", server.loaded() == [first] and server.opens() == 4)
        note.check("one lane replays in every load", FLOW.findall(server.log()) == [("1", "true", "true")] * 4)
        args.results["phases"] = server.check_phases()


def lanes(args):
    need(len(args.models) == 1 and args.lanes >= 2, "lanes takes one --models and at least two --lanes")
    [name] = args.models
    note = Record(args.results)
    small, other = body(name, args.size, 42), body(name, args.other_size, 7)

    with Server(args, args.models, args.lanes) as server:
        server.start_up()

        def finish(label, stream, like=None):
            png = stream.png()
            note.pictures[label] = {"step_ms": stream.step_ms(), "png_sha256": sha(png)}
            (args.out / f"{label}.png").write_bytes(png)
            if like is not None:
                note.check(f"{label}: the same picture as alone", png == like)
            return png

        def behind(primer, *requests):
            """Requests that arrive while another one has the turn wait together and start as one group."""
            head = Stream(server, primer)
            server.wait("running request", lambda: len(server.call("GET", "/slots")[1]) == 1, 60)
            return head, [Stream(server, r) for r in requests]

        def shared(streams):
            """Steps of each request arrive between steps of the other only when one group runs them."""
            order = sorted((t, i) for i, s in enumerate(streams) for _, t in s.steps)
            return sum(x[1] != y[1] for x, y in zip(order, order[1:])) > 2

        head, both = behind(small, small, other)
        a = finish("small-alone", head)
        finish("small-in-group", both[0], a)
        b = finish("other-in-group", both[1])
        note.check("two requests ran as one group", shared(both))
        server.quiet()

        head, both = behind(other, small, other)
        finish("other-alone", head, b)
        both[1].after(2)
        both[1].leave()
        finish("small-beside-a-cancelled-lane", both[0], a)
        server.quiet()
        note.check("a cancelled lane keeps the load", server.opens() == 1 and server.loaded() == [name])

        gone = Stream(server, other)
        gone.after(2)
        gone.leave()
        server.quiet()
        finish("small-after-a-cancelled-group", Stream(server, small), a)
        server.quiet()
        args.results["opens_after_cancelled_group"] = server.opens()

        opens = server.opens()
        note.check("unload", server.call("POST", "/models/unload", {})[0] == 200 and server.loaded() == [])
        finish("other-after-reload", Stream(server, other), b)
        server.quiet()
        note.check("a new worker loads again", server.opens() == opens + 1 and server.loaded() == [name])
        args.results["models"] = server.models()
        log = server.log()
        note.check("several lanes never replay",
                   not REPLAY.search(log) and FLOW.findall(log) == [(str(args.lanes), "false", "false")] * (opens + 1))
        args.results["phases"] = server.check_phases()


def alias(text):
    name, _, rest = text.partition("=")
    path, _, precision = rest.rpartition(":")
    if not name or not path or precision not in ("bf16", "fp8"):
        raise argparse.ArgumentTypeError("expected ALIAS=PIPELINE:bf16 or ALIAS=PIPELINE:fp8")
    return name, (path, precision)


def reference(text):
    name, _, path = text.partition("=")
    if name not in ("square", "wide", "edit", "second") or not path:
        raise argparse.ArgumentTypeError("expected square, wide, edit or second=FILE.png")
    return name, path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for run in (pair, serve, lanes):
        s = sub.add_parser(run.__name__)
        s.set_defaults(run=run)
        s.add_argument("--engine", required=True, help="the gaudium program")
        s.add_argument("--kernels", required=True, help="its kernel directory")
        s.add_argument("--out", type=Path, required=True, help="a new directory for pictures, logs and results.json")
        s.add_argument("--after", default="", help="command after each engine exit that fails until the card is free")
        s.add_argument("--live-dir", default=os.environ.get("GAUDI_LIVE_DIR", ""), help="dashboard records, checked when given")
        s.add_argument("--size", default="256x256" if run is lanes else "512x512")
        if run is pair:
            s.add_argument("--model", required=True, help="pipeline directory")
            s.add_argument("--precision", choices=("bf16", "fp8"), required=True)
            s.add_argument("--steps", type=int, help="default: the schedule of the checkpoint")
            s.add_argument("--seed", type=int, default=42)
            s.add_argument("--prompt")
            s.add_argument("--image", action="append", default=[], help="reference picture or red-square, makes it an edit")
            s.add_argument("--order", choices=("off,on", "on,off"), default="off,on")
            s.add_argument("--expect", help="PNG of an earlier build that both arms must reproduce")
        else:
            s.add_argument("--models", type=alias, action="append", required=True, metavar="ALIAS=PIPELINE:FORMAT")
            s.add_argument("--port", type=int, default=0)
            s.add_argument("--other-size", default="256x320" if run is lanes else "512x768")
        if run is serve:
            s.add_argument("--image", help="reference picture or red-square for the edits, which also need GAUDIUM_H6")
            s.add_argument("--expect", type=reference, action="append", default=[], metavar="NAME=PNG",
                           help="replay-off PNG of the same request")
        if run is lanes:
            s.add_argument("--lanes", type=int, default=2)
    args = p.parse_args(argv)
    if args.mode != "pair":
        args.models = dict(args.models)
    args.out.mkdir(parents=True)
    args.results = {"mode": args.mode, "size": args.size, "ok": False}

    args.stop = Stop()
    previous = signal.signal(signal.SIGTERM, args.stop.signal)
    try:
        args.run(args)
        args.results["ok"] = True
        for item in args.results.get("not_compared_with_command", ()):
            print(f"note  no replay-off PNG was given for {item}")
        if args.results.get("edits") is False:
            print("note  edits were not checked")
    except (Failed, OSError, subprocess.CalledProcessError, queue.Empty, http.client.HTTPException) as why:
        args.results["failure"] = f"{type(why).__name__}: {why}"
        print(f"FAILED {args.results['failure']}", file=sys.stderr)
    finally:
        signal.signal(signal.SIGTERM, previous)
        (args.out / "results.json").write_text(json.dumps(args.results, indent=1) + "\n")
    return 0 if args.results["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
