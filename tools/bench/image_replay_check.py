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
the engine's own lines: how often a render ran a kept program again, whether it
ran out of command pages, the format, origin and attention of every load, which
requests shared a group, how each request ended, the memory plan and the number
of opens. Two pictures are compared only when one build made both: the same
running program and the same kernels.

SIGTERM or SIGINT ends a run between two steps of the check. The engine that
runs then is asked to drain, and results.json says how it ended.

Only pair sees final latents. A server returns pictures alone, so serve and
lanes compare PNGs.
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
import shutil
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
REPLAY = re.compile(r"^image replay programs=(\d+) command_pages=(\d+) hits=(\d+) replayed_steps=\[([\d,]*)\] late=(\d+) unkept=(\d+) capacity_fallback=(true|false)$", re.M)
FLOW = re.compile(r"^image flow precision=(\w+) native_fp8=(true|false) lanes=(\d+) matrix_attention=(true|false) replay=(true|false)$", re.M)
GROUP = re.compile(r"^image group requests=(\d+) pictures=(\d+) cancelled=(\d+) failed=(true|false)$", re.M)
ENDING = re.compile(r'^image request run=(\S+) model=("(?:[^"\\]|\\.)*") size=(\d+x\d+) seed=(\d+) steps=(\d+)/(\d+) ended=([a-z-]+)$', re.M)
PLAN = re.compile(r"HBM before the open: ([\d.]+) GiB free for a ([\d.]+) GiB plan")
TIMING = re.compile(r"^image timing (.*)$", re.M)


class Failed(Exception):
    """A check that did not hold."""


class Late(Failed):
    """Something did not come in time. The caller may know better what that means."""


class Stopped(Failed):
    """A signal asked for the end of the run."""


def need(condition, why):
    if not condition:
        raise Failed(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def png_size(data):
    """Width and height of a complete 8-bit RGB PNG whose pixels are not all the same."""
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
    row = 1 + 3 * size[0]
    need(len(raw) == size[1] * row, "PNG has the wrong number of pixels")
    need(not any(raw[::row]), "PNG has filtered rows, which this engine never writes")
    need(any(raw[at + 1:at + row] != raw[1:4] * size[0] for at in range(0, len(raw), row)), "PNG is one flat colour")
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
    """The one replay line of a render, from the part of the log that belongs to it."""
    found = REPLAY.findall(log)
    need(len(found) == 1, f"{len(found)} replay lines for one render")
    programs, pages, hits, steps, late, unkept, fallback = found[0]
    return {"programs": int(programs), "command_pages": int(pages), "hits": int(hits), "replayed_steps": [int(i) for i in steps.split(",") if i],
            "late": int(late), "unkept": int(unkept), "capacity_fallback": fallback == "true"}


def check_path(replay, on, steps):
    """The render replayed all of its steps but the first, or none. A fallback still paints the right picture,
    but it does not qualify replay on that grid."""
    if not on:
        need(not any(replay.values()), f"replay ran although off: {replay}")
        return
    kept, hits, full = replay["programs"], replay["hits"], replay["replayed_steps"]
    need(kept > 0 and hits > 0, f"replay did not run: {replay}")
    need(not replay["unkept"] and not replay["capacity_fallback"], f"replay ran out of command pages: {replay}")
    # The first step prepares the programs. The engine names a later step only when it used every one of them and finished.
    # A count cannot tell, neither of hits, which the first step has too, nor of steps, where one could stand in for another.
    need(not replay["late"], f"later steps prepared programs: {replay} over {steps} steps")
    need(full == list(range(2, steps + 1)) and hits >= kept * len(full), f"not every later step used every program: {replay} over {steps} steps")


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
    """The signals that end a run. They only leave a note, so none can come between the launch
    of an engine and the code that drains it. Every loop that waits looks at the note."""

    def __init__(self):
        self.asked = None
        self.before = {}

    def __enter__(self):
        for number in (signal.SIGTERM, signal.SIGINT):
            # A caller that ignores a signal, as a shell does for its background jobs, keeps it so.
            if signal.getsignal(number) != signal.SIG_IGN:
                self.before[number] = signal.signal(number, self.note)
        return self

    def __exit__(self, *_):
        for number, handler in self.before.items():
            signal.signal(number, handler)

    def note(self, number, _):
        self.asked = self.asked or signal.Signals(number).name

    def check(self):
        if self.asked:
            raise Stopped(f"stopped by {self.asked}")


def program(name):
    """The file that the system runs for this name, by the same search."""
    found = shutil.which(name)
    need(found, f"there is no program {name}")
    return os.path.abspath(found)


def files_of_build(engine, kernels):
    """The program file and the kernels, each as one digest."""
    folder = Path(kernels)
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    need(names, f"no kernels in {kernels}")
    return {"engine_sha256": sha(Path(engine).read_bytes()),
            "kernels_sha256": sha("".join(f"{sha((folder / n).read_bytes())}  {n}\n" for n in names).encode())}


def same_build(one, other, why):
    need(all(b and all(b.get(k) for k in ("engine_sha256", "kernels_sha256", "running_sha256")) for b in (one, other)),
         f"{why}: a build is not known, {one} and {other}")
    need(one == other, f"{why}: {one} and {other}")


class Engine:
    """One engine process. Leaving the block asks it to drain and waits. It is never killed.

    How it ended counts as much as its pictures: the engine returns the result of its
    last device close as its exit status, so any other end fails the run.
    """

    done = False  # ended by itself after a complete render, not by a request to stop

    def __init__(self, args, log, command, replay):
        self.args, self.path, self.image = args, log, None
        # When the dashboard last showed each phase of this process, and what it showed for each time the card was opened.
        self.shown, self.openers = {}, []
        args.stop.check()
        self.build = files_of_build(args.engine, args.kernels)
        env = dict(os.environ, GAUDIUM_IMAGE_REPLAY="1" if replay else "0")
        # Paired lanes are another check, and a marked step never replays.
        for name in ("GAUDIUM_IMAGE_PAIR_QKV", "GAUDIUM_IMAGE_PAIR_MLP", "GAUDIUM_DIRECT_STEP_PROF"):
            env.pop(name, None)
        self.start, self.since = time.monotonic(), wall()
        with log.open("wb") as out:
            # GAUDIUM_H6 may name an open file that the caller handed down.
            self.child = subprocess.Popen([args.engine, *command], stdout=out, stderr=subprocess.STDOUT, env=env, close_fds=False)

    def __enter__(self):
        return self

    def __exit__(self, kind, earlier, _):
        wrong, after = [], None
        if self.child.poll() is None:
            self.child.terminate()
        elif not self.done:
            wrong.append("the engine ended before it was asked to")
        while self.child.poll() is None:
            self.look()
            time.sleep(.1)
        if self.child.returncode != 0:
            wrong.append(f"engine exit {self.child.returncode}: {self.log()[-1500:]}")
        try:
            if self.args.after:
                after = subprocess.run(shlex.split(self.args.after)).returncode
                if after:
                    wrong.append(f"the card is not free: {self.args.after} exit {after}")
            now = files_of_build(self.args.engine, self.args.kernels)
            if any(self.build[k] != v for k, v in now.items()):
                wrong.append("the program or its kernels changed during the run")
        except (OSError, Failed) as why:
            wrong.append(f"{type(why).__name__}: {why}")
        self.args.results.setdefault("shutdowns", []).append(
            {"log": str(self.path.relative_to(self.args.out)), "exit": self.child.returncode, "after_exit": after,
             "unloading_seen": "unloading" in self.shown, "ok": not wrong})
        if wrong:
            why = "shutdown: " + "; ".join(wrong)
            # Keep the first failure and the one of the shutdown.
            raise Failed(f"{type(earlier).__name__}: {earlier}; then {why}" if earlier else why) from earlier
        self.args.stop.check()

    def log(self, start=0):
        """The complete lines since `start`. The engine writes behind the requests, so the last one may still be coming."""
        data = self.path.read_bytes()[start:]
        return data[:data.rfind(b"\n") + 1].decode(errors="replace")

    def look(self):
        """Note which program this process runs and which phases it reports to the dashboard."""
        try:
            # The file itself, whatever its name points to by now. A launcher may start the engine in its own place.
            with open(f"/proc/{self.child.pid}/exe", "rb") as file:
                image = os.fstat(file.fileno())[:3]
                if image != self.image:
                    self.build["running_sha256"], self.image = sha(file.read()), image
        except OSError:
            pass  # it has just ended
        for path in Path(self.args.live_dir).glob(f"*.{self.child.pid}.json") if self.args.live_dir else ():
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict) or record.get("source") != "engine" or record.get("pid") != self.child.pid:
                continue
            # A short phase may pass between two looks. The record keeps the last time of each.
            seen = {k: v.get("ts") for k, v in (record.get("published") or {}).items()} | {record.get("phase"): record.get("ts")}
            for phase, ts in seen.items():
                # A record that another process with this number left behind is older than this one.
                if isinstance(ts, (int, float)) and self.since <= ts <= time.time() + 1:
                    self.shown[phase] = max(ts, self.shown.get(phase, ts))

    def known(self):
        """Look, and end the run at once when a later comparison could not name the build."""
        self.look()
        need("running_sha256" in self.build or self.child.poll() is not None, "the running program cannot be read")

    def opened(self, since):
        """Note what the dashboard showed of the card open that began after `since`. It is judged when the numbers are safe."""
        self.look()
        self.openers.append({"since": since, **{k: self.shown.get(k) for k in ("loading", "decode")}})

    def check_phases(self, opens):
        """Every time the card was opened, the dashboard saw that very open load and render."""
        if self.args.live_dir:
            need(len(self.openers) == opens, f"LIVE_MISSING: {len(self.openers)} of {opens} card opens were looked at")
            for n, o in enumerate(self.openers, 1):
                need(all(o[k] and o[k] >= o["since"] for k in ("loading", "decode")), f"LIVE_MISSING: open {n} of the card was not shown, only {o}")
        return self.openers

    def finish(self):
        while self.child.poll() is None:
            self.args.stop.check()
            self.known()
            time.sleep(.1)
        self.done = True
        self.opened(self.since)
        need(self.child.returncode == 0, f"render ended with exit {self.child.returncode}")
        return time.monotonic() - self.start


def wall():
    """The time now as the dashboard writes it, never later."""
    return math.floor(time.time() * 1000 - 1) / 1000


def grid(size):
    width, height = map(int, size.split("x"))
    return width, height


def origin(flow):
    """What decides the numbers of a load apart from replay: format, whether the file or the loader made it, attention."""
    precision, native, _, matrix, _ = flow
    return {"precision": precision, "native_fp8": native, "matrix_attention": matrix}


def read_arm(folder, shape):
    """Everything one arm left behind. The same reading serves a fresh run and a saved one."""
    log = (folder / "engine.log").read_text(errors="replace")
    latent, png = (folder / "latent.f32").read_bytes(), (folder / "image.png").read_bytes()
    need(png_size(png) == shape, f"PNG is {png_size(png)}")
    return {**plan(log), "flow": [list(f) for f in FLOW.findall(log)], "replay": replay_line(log), "timing": timing(log),
            "latent": {"sha256": sha(latent), **latent_stats(latent, *shape)}, "png_sha256": sha(png)}


def judge_pair(results, arms, steps):
    """Whether these two arms prove that replay changes nothing. Returns the one origin of both loads."""
    off, on = arms["off"], arms["on"]
    # The pictures first: a fallback or a missed program must not hide whether they agree.
    need(off["latent"]["sha256"] == on["latent"]["sha256"], "final latents differ")
    need(off["png_sha256"] == on["png_sha256"], "PNGs differ")
    results["exact"] = True
    count = len(off["timing"]["step_us"])
    need(count == len(on["timing"]["step_us"]) and count == (steps or count), f"{count} steps, asked for {steps}")
    results["request"]["steps"] = count
    for name, arm in arms.items():
        need(len(arm["flow"]) == 1, f"{name} loaded {len(arm['flow'])} times")
        [flow] = arm["flow"]
        need(flow[2] == "1" and flow[4] == str(name == "on").lower(), f"{name} loaded with lanes={flow[2]} replay={flow[4]}")
        need((arm["timing"]["precision"], arm["timing"]["native_fp8"]) == (flow[0], flow[1]), f"{name} reports two formats: {arm['timing']} and {flow}")
        need(flow[0] == results["request"]["precision"], f"loaded as {flow[0]}, asked for {results['request']['precision']}")
        check_path(arm["replay"], name == "on", count)
    same_build(off["build"], on["build"], "the arms ran different builds")
    first, second = (origin(arms[k]["flow"][0]) for k in ("off", "on"))
    need(first == second, f"the arms differ in more than replay: {first} and {second}")
    need(off["plan_gib"] == on["plan_gib"], "memory plans differ")
    return first


def pair(args):
    arms, engines = {}, []
    prompt = args.prompt or (RECOLOR if args.image else APPLE)
    images = [edit_input(args, image) for image in args.image]
    args.results["request"] = request_key(args.model, args.precision, args.size, args.seed, prompt, [i.read_bytes() for i in images])
    for name in args.order.split(","):
        out = args.out / name
        out.mkdir()
        command = ["--generate-image", "--model", args.model, "--kernels", args.kernels, "--precision", args.precision,
                   "--size", args.size, "--seed", str(args.seed), "--prompt", prompt,
                   "--output", str(out / "image.png"), "--image-latents", str(out / "latent.f32")]
        for image in images:
            command += ["--image", str(image)]
        if args.steps:
            command += ["--steps", str(args.steps)]
        with Engine(args, out / "engine.log", command, name == "on") as engine:
            seconds = engine.finish()
        arm = arms[name] = args.results[name] = {"process_s": round(seconds, 3), "openers": engine.openers, "build": engine.build,
                                                 **read_arm(out, grid(args.size))}
        engines.append(engine)
        times, steps = arm["timing"], arm["timing"]["step_us"]
        print(f"{name}: load {times['load_us'] / 1e6:.2f} s, first step {steps[0] / 1e3:.0f} ms, later "
              f"{sum(steps[1:]) / max(1, len(steps) - 1) / 1e3:.0f} ms, {len(steps)} steps, VAE and PNG {times['vae_png_us'] / 1e6:.2f} s, "
              f"render {times['wall_us'] / 1e6:.2f} s, plan {arm['plan_gib']} GiB, {arm['replay']}", flush=True)
    args.results["origin"] = judge_pair(args.results, arms, args.steps)
    off = arms["off"]
    print(f"exact: latent {off['latent']['sha256'][:16]}, PNG {off['png_sha256'][:16]}, {args.results['origin']}", flush=True)
    if args.expect:
        # A picture alone does not say which build made it.
        args.results["expected_png"] = {"sha256": sha(Path(args.expect).read_bytes()), "build": "unknown"}
        need(off["png_sha256"] == sha(Path(args.expect).read_bytes()), "both arms agree, but not with the expected PNG")
    for engine in engines:
        engine.check_phases(1)


def request_key(model, precision, size, seed, prompt, images):
    """What must agree before two pictures may be compared, apart from the number of steps."""
    return {"model": str(Path(model).resolve()), "precision": precision, "size": size, "seed": seed, "prompt": prompt,
            "images": [sha(i) for i in images]}


def paired_png(folder, wanted):
    """The replay-off picture of a passed pair run of exactly this request, the origin of its loads and its build.

    The arms are read and judged again, so a file that changed or a control that replayed is found here.
    """
    results = json.loads((folder / "results.json").read_text())
    need(results.get("mode") == "pair" and results.get("ok") is True, f"{folder} is no passed pair run")
    differ = [k for k in wanted if results["request"].get(k) != wanted[k]]
    need(not differ, f"{folder} made another request, different {', '.join(differ)}")
    arms = {name: read_arm(folder / name, grid(wanted["size"])) for name in ("off", "on")}
    for name, arm in arms.items():
        changed = [k for k in arm if results[name].get(k) != json.loads(json.dumps(arm[k]))]
        need(not changed, f"{folder}/{name} has other files than its results, different {', '.join(changed)}")
        arm["build"] = results[name].get("build")
    try:
        found = judge_pair({"request": dict(wanted)}, arms, wanted["steps"])
    except Failed as why:
        raise Failed(f"{folder} proves nothing: {why}") from why
    return (folder / "off/image.png").read_bytes(), found, arms["off"]["build"]


LATE_LINE_S = 30


class Stream:
    """One streamed picture request on its own thread, with the arrival time of each event."""

    def __init__(self, server, body, image=None):
        self.steps, self.data, self.error, self.asked = [], [], None, body["steps"]
        self.arrived = queue.Queue()
        self.size, self.server = grid(body["size"]), server
        # What the server's terminal line says about a request, and how it should end.
        self.name, self.want = (body["model"], body["size"], body["seed"]), "complete"
        server.streams.append(self)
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
                    need(event["steps"] == self.asked, f"progress counts {event['steps']} steps, asked for {self.asked}")
                    self.steps.append((event["step"], time.monotonic()))
                else:
                    self.data.append(event)
                self.arrived.put(event)
        except Exception as why:  # reported by the reader of this request
            self.error = why
        self.arrived.put(None)

    def after(self, count):
        """Wait for `count` progress events."""
        end = time.monotonic() + 900
        while len(self.steps) < count:
            self.server.args.stop.check()
            need(time.monotonic() < end, f"no step {count} after 900 s")
            try:
                event = self.arrived.get(timeout=.2)
            except queue.Empty:
                continue
            need(event is not None, f"stream ended after {len(self.steps)} steps: {self.error} {self.data}")

    def leave(self):
        """Close the connection. Whether that ended the request is for the server to say, see Server.cancelled."""
        self.runs = {s["run"] for s in self.server.call("GET", "/slots")[1] if s["model"] == self.name[0]}
        self.socket.shutdown(socket.SHUT_RDWR)
        self.thread.join(60)
        need(not self.thread.is_alive() and not self.data and len(self.steps) < self.asked, "the request was over before it was cancelled")
        self.want = "client-cancelled"

    def png(self):
        end = time.monotonic() + 900
        while self.thread.is_alive() and time.monotonic() < end:
            self.server.args.stop.check()
            self.server.look()
            self.thread.join(.2)
        need(not self.thread.is_alive() and self.error is None, f"stream failed: {self.error}")
        need([i for i, _ in self.steps] == list(range(1, self.asked + 1)),
             f"progress arrived as {[i for i, _ in self.steps]} of {self.asked}")
        need(len(self.data) == 2 and self.data[1] == {"done": True} and "data" in self.data[0], f"stream ended with {str(self.data)[:300]}")
        need(len(self.data[0]["data"]) == 1, f"asked for one picture, received {len(self.data[0]['data'])}")
        data = base64.b64decode(self.data[0]["data"][0]["b64_json"], validate=True)
        need(png_size(data) == self.size, f"PNG is {png_size(data)}, asked for {self.size}")
        return data

    def step_ms(self):
        at = [t for _, t in self.steps]
        return [round((b - a) * 1e3, 1) for a, b in zip(at, at[1:])]


class Server(Engine):
    def __init__(self, args, aliases, lanes):
        with socket.socket() as s:
            # The port may have just served another run.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", args.port))
            self.port = s.getsockname()[1]
        command = ["--serve", "--host", "127.0.0.1", "--port", str(self.port), "--kernels", args.kernels, "--idle-park", "0"]
        for name, (path, precision) in aliases.items():
            command += ["--model", f"{name}={path}", "--precision", f"{name}={precision}", "--parallel", f"{name}={lanes}"]
        self.streams = []
        super().__init__(args, args.out / "engine.log", command, True)

    def call(self, method, path, body=None):
        # Only the unload does work before it answers.
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600 if method == "POST" else 30)
        try:
            c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def wait(self, what, ready, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.args.stop.check()
            need(self.child.poll() is None, f"engine exit {self.child.returncode}: {self.log()[-1500:]}")
            self.look()
            try:
                if ready():
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(.1)
        raise Late(f"no {what} after {seconds} s: {self.log()[-800:]}")

    def start_up(self):
        self.wait("answer", lambda: self.call("GET", "/health")[0] == 200, 120)
        self.known()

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
        start, opens, since = self.path.stat().st_size, self.opens(), wall()
        began = time.monotonic()
        stream = Stream(self, body, image)
        png = stream.png()
        self.quiet()
        if self.opens() > opens:
            self.opened(since)
        return png, {"wall_s": round(time.monotonic() - began, 3), "step_ms": stream.step_ms(), "png_sha256": sha(png),
                     "opens": self.opens(), "replay": self.replay(start)}

    def replay(self, start):
        self.lines(REPLAY, start, 1)
        return replay_line(self.log(start))

    def lines(self, pattern, start, count):
        """The engine's lines of this kind since `start`. They may follow the reply, so wait for `count` of them.

        A line that never comes, or that the engine left out, makes the check of the caller fail.
        """
        try:
            self.wait("engine line", lambda: len(pattern.findall(self.log(start))) >= count, LATE_LINE_S)
        except Late:
            pass
        return pattern.findall(self.log(start))

    def endings(self):
        """How the owner of the card finished each request, one line for each."""
        return [{"run": run, "name": (json.loads(model), size, int(seed)), "steps": int(steps), "of": int(total), "ended": how}
                for run, model, size, seed, steps, total, how in ENDING.findall(self.log())]

    def cancelled(self, stream):
        """The server's own word that it stopped this very request because its client left.

        The client cannot know: a stream that broke off by itself looks the same from there.
        """
        def mine():
            return [e for e in self.endings() if e["name"] == stream.name]
        need(sum(s.name == stream.name for s in self.streams) == 1, "a request to cancel needs a size and seed of its own")
        try:
            self.wait("end of the cancelled request", mine, LATE_LINE_S)
        except Late:
            pass
        found = mine()
        need(len(found) == 1, f"{len(found)} terminal lines for the cancelled request {stream.name}")
        [end] = found
        need(end["ended"] == "client-cancelled", f"the cancelled request ended as {end['ended']}, not by its client")
        need(end["run"] in stream.runs, f"run {end['run']} is not one of those that were active: {sorted(stream.runs)}")
        need(len(stream.steps) <= end["steps"] < end["of"] == stream.asked, f"cancelled after {end['steps']} of {end['of']} steps, seen {len(stream.steps)}")
        return end

    def check_endings(self):
        """Every request of the run has one terminal line, its own, and ended as planned."""
        self.lines(ENDING, 0, len(self.streams))
        ends = self.endings()
        need(len({e["run"] for e in ends}) == len(ends), "a run ended twice")
        need(sorted((e["name"], e["ended"]) for e in ends) == sorted((s.name, s.want) for s in self.streams),
             f"the requests ended as {[(e['name'], e['ended']) for e in ends]}")
        need(all(e["of"] == 8 and (e["ended"] != "complete" or e["steps"] == 8) for e in ends), f"unexpected step counts in {ends}")
        return ends

    def at(self):
        """The end of the log, to read later only what one request left there."""
        return self.path.stat().st_size

    def check_formats(self, aliases, lanes):
        """The loaded format is the one asked for, in the list of models and in the lines of every load."""
        listed = self.models()
        need(all((listed[k]["precision"], listed[k]["parallel"], listed[k]["pair_qkv"], listed[k]["pair_mlp"]) == (want, lanes, False, False)
                 for k, (_, want) in aliases.items()),
             f"the server lists {listed}")
        return {k: (want, str(listed[k]["native_fp8"]).lower(), str(lanes)) + (("true", "true") if lanes == 1 else ("false", "false"))
                for k, (_, want) in aliases.items()}


def body(model, size, seed, prompt=APPLE, steps=8):
    return {"model": model, "prompt": prompt, "size": size, "seed": seed, "steps": steps}


class Record:
    """Named checks, kept in the results whether they hold or not. The first failure ends the run."""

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
    image = edit_input(args, args.image).read_bytes() if args.image else None
    asked = {"square": body(first, args.size, 42), "wide": body(first, args.other_size, 7), "second": body(second, args.size, 42)}
    if image:
        asked["edit"] = body(first, args.size, 42, RECOLOR)
    given = dict(args.expect)
    need(set(given) <= set(asked), "--expect edit needs --image")
    reference, made = {}, {}
    for name, folder in given.items():
        r = asked[name]
        path, precision = args.models[r["model"]]
        reference[name], load, build = paired_png(Path(folder), dict(request_key(path, precision, r["size"], r["seed"], r["prompt"],
                                                                    [image] if name == "edit" else []), steps=r["steps"]))
        made[name] = {"origin": load, "build": build}
        # Before the card opens. The running program is compared below.
        files = files_of_build(args.engine, args.kernels)
        need(files == {k: (build or {}).get(k) for k in files}, f"{folder} was made by another build: {build}, this one is {files}")
    args.results["references"] = made
    # Say what a pass does not cover.
    args.results.update(compares="PNG", edits=bool(image), compared_with_command=sorted(reference),
                        not_compared_with_command=sorted(set(asked) - set(reference)))
    note = Record(args.results)

    with Server(args, args.models, 1) as server:
        args.results["build"] = server.build
        server.start_up()

        loads = server.check_formats(args.models, 1)

        def picture(label, request, image=None, like=None, expect=None):
            png, facts = server.picture(request, image)
            note.pictures[label] = facts
            (args.out / f"{label}.png").write_bytes(png)
            check_path(facts["replay"], True, request["steps"])
            if like is not None:
                note.check(f"{label}: the same picture as before", png == like)
            if expect in reference:
                here, there = origin(FLOW.findall(server.log())[-1]), made[expect]["origin"]
                need(there == here, f"{label}: the reference was loaded as {there}, this alias as {here}")
                same_build(made[expect]["build"], server.build, f"{label}: the reference is of another build")
                note.check(f"{label}: the picture of the replay-off command", png == reference[expect])
            return png

        square, wide = asked["square"], asked["wide"]
        a = picture("square", square, expect="square")
        b = picture("other-grid", wide, expect="wide")
        picture("square-again", square, like=a)
        note.check("two grids and a repeat in one load", server.opens() == 1 and server.loaded() == [first])

        start = server.at()
        gone = Stream(server, body(first, args.size, 9))
        gone.after(3)
        gone.leave()
        server.quiet()
        server.wait("unload after the cancellation", lambda: server.loaded() == [], 180)
        end, replay = server.cancelled(gone), server.replay(start)
        note.pictures["cancelled"] = {"steps_seen": len(gone.steps), "end": end, "replay": replay}
        # All finished steps but the first were replayed. The engine counts none that was stopped before it had its latent.
        note.check("cancelled while it replayed", replay["programs"] > 0 and end["steps"] >= 3 and replay["replayed_steps"] == list(range(2, end["steps"] + 1))
                   and not (replay["late"] or replay["unkept"] or replay["capacity_fallback"]))
        picture("other-grid-after-cancel", wide, like=b)
        note.check("a cancellation opens the card again once", server.opens() == 2 and server.loaded() == [first])

        if image:
            c = picture("edit", asked["edit"], image, expect="edit")
            picture("square-after-edit", square, like=a)
            picture("edit-again", asked["edit"], image, like=c)

        d = picture("second-alias", asked["second"], expect="second")
        note.check("the second alias has the card alone", server.loaded() == [second] and server.opens() == 3)
        note.check("two formats, two pictures", d != a or args.models[first][1] == args.models[second][1])
        picture("first-alias-again", square, like=a)
        note.check("the first alias is back", server.loaded() == [first] and server.opens() == 4)
        log = server.log()
        args.results.update(models=server.models(), flow=FLOW.findall(log), plans=PLAN.findall(log), openers=server.check_phases(server.opens()))
        args.results["requests"] = server.check_endings()
        note.check("every load of an alias has its format, origin and attention, and replays", args.results["flow"] == [loads[k] for k in (first, first, second, first)])


def lanes(args):
    need(len(args.models) == 1 and args.lanes >= 2, "lanes takes one --models and at least two --lanes")
    [name] = args.models
    note = Record(args.results)
    args.results["compares"] = "PNG"
    small, other = body(name, args.size, 42), body(name, args.other_size, 7)

    with Server(args, args.models, args.lanes) as server:
        args.results["build"] = server.build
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

        def groups(label, start, *want):
            """The groups that ended since `start`, as (requests, pictures, cancelled). None may have failed."""
            server.quiet()
            seen = [(*map(int, g[:3]), g[3] == "true") for g in server.lines(GROUP, start, len(want))]
            args.results.setdefault("groups", {})[label] = seen
            note.check(label, seen == [(*w, False) for w in want])

        loads = server.check_formats(args.models, args.lanes)
        start, since = server.at(), wall()
        head, both = behind(small, small, other)
        a = finish("small-alone", head)
        server.opened(since)
        finish("small-in-group", both[0], a)
        b = finish("other-in-group", both[1])
        note.check("steps of the two requests alternate", shared(both))
        groups("two requests ran as one group", start, (1, 1, 0), (2, 2, 0))

        start = server.at()
        # A cancelled request has a seed of its own, so that its terminal line cannot be another one's.
        head, both = behind(other, small, body(name, args.other_size, 13))
        finish("other-alone", head, b)
        both[1].after(2)
        both[1].leave()
        args.results["cancelled"] = [server.cancelled(both[1])]
        finish("small-beside-a-cancelled-lane", both[0], a)
        groups("one of two lanes was cancelled", start, (1, 1, 0), (2, 1, 1))
        note.check("a cancelled lane keeps the load", server.opens() == 1 and server.loaded() == [name])

        start = server.at()
        head, both = behind(small, body(name, args.size, 11), body(name, args.other_size, 12))
        finish("small-before-a-cancelled-group", head, a)
        for stream in both:
            stream.after(2)
        for stream in both:
            stream.leave()
        args.results["cancelled"] += [server.cancelled(stream) for stream in both]
        groups("both lanes of a group were cancelled", start, (1, 1, 0), (2, 0, 2))
        start, since, before = server.at(), wall(), server.opens()
        finish("small-after-a-cancelled-group", Stream(server, small), a)
        if server.opens() > before:
            server.opened(since)
        groups("a new group runs after it", start, (1, 1, 0))
        opens = args.results["opens_after_cancelled_group"] = server.opens()

        note.check("unload", server.call("POST", "/models/unload", {})[0] == 200 and server.loaded() == [])
        since = wall()
        finish("other-after-reload", Stream(server, other), b)
        server.quiet()
        server.opened(since)
        note.check("a new worker loads again", server.opens() == opens + 1 and server.loaded() == [name])
        log = server.log()
        args.results.update(models=server.models(), flow=FLOW.findall(log), plans=PLAN.findall(log), openers=server.check_phases(server.opens()))
        args.results["requests"] = server.check_endings()
        note.check("no other group ran", len(server.lines(GROUP, 0, 8)) == 8)
        note.check("every load has the format asked for, and several lanes never replay",
                   args.results["flow"] == [loads[name]] * (opens + 1) and not REPLAY.search(log))


def alias(text):
    name, _, rest = text.partition("=")
    path, _, precision = rest.rpartition(":")
    if not name or not path or precision not in ("bf16", "fp8"):
        raise argparse.ArgumentTypeError("expected ALIAS=PIPELINE:bf16 or ALIAS=PIPELINE:fp8")
    return name, (path, precision)


def reference(text):
    name, _, path = text.partition("=")
    if name not in ("square", "wide", "edit", "second") or not path:
        raise argparse.ArgumentTypeError("expected square, wide, edit or second=the --out of a pair run")
    return name, path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for run in (pair, serve, lanes):
        s = sub.add_parser(run.__name__)
        s.set_defaults(run=run)
        s.add_argument("--engine", required=True, help="the gaudium program, a path or a name on PATH")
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
            s.add_argument("--expect", type=reference, action="append", default=[], metavar="NAME=DIR",
                           help="the --out of a passed pair run of the same request: square, wide, edit or second")
        if run is lanes:
            s.add_argument("--lanes", type=int, default=2)
    args = p.parse_args(argv)
    if args.mode != "pair":
        args.models = dict(args.models)
    args.out.mkdir(parents=True)
    args.results = {"mode": args.mode, "size": args.size, "ok": False, "dashboard_checked": bool(args.live_dir)}

    with Stop() as args.stop:
        try:
            args.engine = args.results["engine"] = program(args.engine)
            args.run(args)
            args.stop.check()
            args.results["ok"] = True
            for item in args.results.get("not_compared_with_command", ()):
                print(f"note  no pair run was given for {item}")
            if args.results.get("edits") is False:
                print("note  edits were not checked")
        except Exception as why:  # whatever ended the run, its engine has drained and the numbers so far are kept
            args.results["failure"] = f"{type(why).__name__}: {why}"
            print(f"FAILED {args.results['failure']}", file=sys.stderr)
        # The record is written before a signal can end this process.
        (args.out / "results.json").write_text(json.dumps(args.results, indent=1) + "\n")
    return 0 if args.results["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
