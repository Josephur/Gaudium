#!/usr/bin/env python3
"""Stress test of card sharing (docs/card-sharing.md): several agents and a chat server share one
fake device through the real card-queue tool.

  tools/card_share_stress.py --tool <queue tool> --gaudium <binary> --model-dir <checkpoint dir>
                             [--minutes 5] [--agents 5] [--seed 1] [--keep] [--json <file>]

No card is touched: the device is a file that a job or the mock engine holds open, and the queue
works in a temporary state directory. What runs at once:

- agents, each queueing jobs one after another: normal and express ones, jobs that crash or kill
  themselves, jobs whose `run` wrapper is killed while they hold the device, waiters that are killed
  in the queue (the wrapper alone, or the wrapper and its waiter), manual `lock` holders that never
  unlock;
- the owner's chats against a server started with --card-queue and --mock-engine: bursts, streamed
  and whole replies, clients that go away while they wait;
- the server killed or stopped while it holds the card, loads or waits for it, and started again;
- a monitor that looks at who holds the device (/proc) and at the queue.

Passes when nothing ever overlapped on the device, the queue never stood still with work waiting and
the device free, and every job and chat that was not killed on purpose finished. Uses SIGKILL on its
own processes only; never run it against a real card's queue.
"""

import argparse
import http.client
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

JOB = """
import os, sys, time
dev, secs, how, rec, me = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
def holders():
    out = []
    for p in os.listdir('/proc'):
        if p.isdigit() and int(p) != os.getpid():
            try:
                if any(os.readlink(f'/proc/{p}/fd/{f}') == dev for f in os.listdir(f'/proc/{p}/fd')): out.append(p)
            except OSError: pass
    return out
def note(what):
    with open(rec, 'a') as f: f.write(f'{time.monotonic():.3f} {me} {os.getpid()} {what}\\n')
fd = os.open(dev, os.O_RDONLY)
note('open')
h = holders()
if h: note('OVERLAP at open with ' + ','.join(h))
time.sleep(secs)
h = holders()
if h: note('OVERLAP at close with ' + ','.join(h))
if how == 'selfkill':
    note('close'); os.kill(os.getpid(), 9)
note('close')
os.close(fd)
sys.exit(1 if how == 'crash' else 0)
"""


def holders_of(dev):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            for f in os.listdir(f"/proc/{p}/fd"):
                if os.readlink(f"/proc/{p}/fd/{f}") == dev:
                    out.append(int(p))
                    break
        except OSError:
            pass
    return out


def children_of(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{t}/children") as f:
                out += [int(x) for x in f.read().split()]
    except OSError:
        pass
    return out


def kill(pid, sig=signal.SIGKILL):
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def keyvals(path):
    try:
        with open(path) as f:
            return dict(l.rstrip("\n").split("=", 1) for l in f if "=" in l)
    except OSError:
        return None


class Stress:
    def __init__(self, a):
        self.a = a
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="card-share-stress."))
        self.dir = f"{self.tmp}/lock"
        os.makedirs(f"{self.dir}/bin")
        os.makedirs(f"{self.dir}/queue")
        self.tool = f"{self.dir}/bin/gaudi-card"
        shutil.copy(a.tool, self.tool)
        os.chmod(self.tool, 0o755)
        self.dev = f"{self.tmp}/accel0"
        open(self.dev, "w").close()
        self.rec = f"{self.tmp}/jobs.log"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GAUDI_CARD", "GAUDIUM_"))}
        self.env.update(
            GAUDI_CARDLOCK_DIR=self.dir,
            GAUDI_CARD_DEVICE=self.dev,
            GAUDI_CARD_CONTROL="scan",
            GAUDI_CARD_RELEASE_S="20",
            GAUDI_CARD_BEAT_S="2",
            GAUDI_CARD_BEAT_STALE_S="60",
            GAUDI_CARD_TICKET_STALE_S="20",
            GAUDI_CARD_NO_HBM_REPORT="1",
            GAUDIUM_CARD_CONTROL=f"scan:{self.dev}",
            GAUDIUM_MOCK_DEVICE=f"{self.dev},{a.load_s}",
        )
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.stop = threading.Event()
        self.mu = threading.Lock()
        self.faults, self.events = [], []
        self.jobs, self.chats = [], []
        self.downs = []  # [from, until, stopped] of each time the server was killed or stopped
        self.children = []  # the jobs' processes
        self.server = None
        self.t0 = time.monotonic()

    def now(self):
        return time.monotonic() - self.t0

    def event(self, text):
        with self.mu:
            self.events.append((round(self.now(), 1), text))
        if self.a.verbose:
            print(f"[{self.now():7.1f}] {text}", flush=True)

    def fault(self, text):
        with self.mu:
            self.faults.append((round(self.now(), 1), text))
        print(f"[{self.now():7.1f}] FAULT {text}", flush=True)

    # -- the server ------------------------------------------------------------------------------
    def start_server(self):
        log = open(f"{self.tmp}/server.log", "a")
        ui = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
        self.server = subprocess.Popen(
            [self.a.gaudium, "--serve", "--host", "127.0.0.1", "--port", str(self.port), "--ui-dir", ui,
             "--model", f"m={self.a.model_dir}", "--mock-engine", "--mock-speed", "150", "--lazy",
             "--card-queue", self.tool, "--card-queue-dir", self.dir, "--card-owner", "server/stress",
             "--idle-yield", "4", "--card-fair-wait", "20", "--card-fair-pause", "1", "--idle-release", "30"],
            env=self.env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        log.close()
        for _ in range(200):
            try:
                self.request("GET", "/gaudium/engine", None, 5)
                return
            except OSError:
                time.sleep(0.1)
        self.fault("the server did not start")

    def request(self, method, path, body, timeout):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def engine(self):
        try:
            return json.loads(self.request("GET", "/gaudium/engine", None, 5)[1])
        except (OSError, ValueError):
            return {}

    def chat(self, n, stream, give_up):
        body = {"model": "m", "stream": stream, "max_tokens": 40, "messages": [{"role": "user", "content": f"hello {n}"}]}
        t = self.now()
        rec = {"n": n, "t": t, "stream": stream, "give_up": give_up is not None, "ok": False, "err": "", "cut": False}
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=give_up or self.a.chat_limit)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            data = b""
            while True:
                part = r.read1(65536)
                if not part:
                    break
                data += part
                if self.now() - t > (give_up or self.a.chat_limit):
                    raise TimeoutError("took too long")
            # (a stream that fails after its headers sends an error event, and [DONE], under status 200)
            failed = any(l.startswith(b'data: {"error"') for l in data.split(b"\n"))
            rec["ok"] = r.status == 200 and (b"[DONE]" in data and not failed if stream else b"choices" in data)
            if not rec["ok"]:
                rec["err"] = f"{r.status} {data[:200]!r}"
                rec["cut"] = r.status == 200 and not failed  # the answer broke off (an error event is an answer)
        except (OSError, http.client.HTTPException) as e:
            rec["err"] = f"{type(e).__name__} {e}"
            rec["cut"] = True
        finally:
            c.close()
        rec["s"] = round(self.now() - t, 2)
        with self.mu:
            self.chats.append(rec)
        # a killed server breaks its connections (an error it answered with is its own); a server
        # that stops may also refuse
        rec["killed"] = any((rec["cut"] or stop) and a < t + rec["s"] + 1 and t - 1 < b for a, b, stop in self.downs)
        if rec["ok"] and give_up is None and rec["s"] > self.a.chat_limit:
            self.fault(f"chat {n} took {rec['s']} s")
        if not rec["ok"] and give_up is None and not rec["killed"]:
            self.fault(f"chat {n} failed after {rec['s']} s: {rec['err']}")

    def owner(self):
        rng = random.Random(self.a.seed * 1000 + 99)
        n = 0
        while not self.stop.is_set():
            threads = []
            for _ in range(rng.choice([1, 1, 1, 2, 3])):
                n += 1
                give_up = rng.uniform(0.3, 4) if rng.random() < 0.25 else None
                th = threading.Thread(target=self.chat, args=(n, rng.random() < 0.6, give_up))
                th.start()
                threads.append(th)
            for th in threads:
                th.join()
            self.stop.wait(rng.choice([0.5, 2, 6, 15]))

    def server_killer(self):
        rng = random.Random(self.a.seed * 1000 + 77)
        want = ["held", "queued", "opening"]
        k = 0
        while not self.stop.wait(rng.uniform(20, 40)):
            target = want[k % len(want)]
            t = time.monotonic()
            state = None
            while not self.stop.is_set() and time.monotonic() - t < 60:
                state = (self.engine().get("card_queue") or {}).get("member")
                if state == target:
                    break
                time.sleep(0.05)
            if state != target or self.stop.is_set():
                continue
            down = [self.now(), float("inf"), k // len(want) % 2 == 1]
            self.downs.append(down)
            # every other round of the three states is an ordinary stop
            if down[2]:
                self.event(f"SIGTERM server while {state}")
                self.server.terminate()
                try:
                    self.server.wait(30)
                except subprocess.TimeoutExpired:
                    self.fault("the server did not stop within 30 s")
                    kill(self.server.pid)
                self.server.wait()
                time.sleep(1)
                if any(f"pid={self.server.pid}\n" in t for t in self.tickets()):
                    self.fault("a ticket of the stopped server is left in the queue")
            else:
                self.event(f"SIGKILL server while {state}")
                kill(self.server.pid)
                self.server.wait()
            k += 1
            time.sleep(rng.choice([0.2, 2]))
            self.start_server()
            down[1] = self.now()

    def tickets(self):
        out = []
        for name in os.listdir(f"{self.dir}/queue"):
            try:
                with open(f"{self.dir}/queue/{name}") as f:
                    out.append(f.read())
            except OSError:
                pass
        return out

    # -- the agents ------------------------------------------------------------------------------
    def agent(self, i):
        rng = random.Random(self.a.seed * 1000 + i)
        n = 0
        while not self.stop.is_set():
            n += 1
            how = rng.choices(
                ["ok", "express", "crash", "selfkill", "kill_wrapper", "kill_waiting", "kill_waiting_tree", "kill_queued_run", "manual"],
                [10, 4, 2, 2, 2, 1, 1, 1, 1])[0]
            self.job(f"agent{i}", n, how, rng)
            self.stop.wait(rng.choice([0, 0.5, 3]))

    def job(self, agent, n, how, rng):
        owner, name = f"{agent}/j{n}", f"{agent}/j{n}"
        secs = rng.uniform(0.3, 3)
        t = self.now()
        rec = {"agent": agent, "n": n, "how": how, "t": t}
        if how == "manual":  # takes a one-minute lease, works, and dies without unlocking (no heartbeat: the whole lease is kept)
            p = subprocess.Popen([self.tool, "lock", "--owner", owner, "--lease", "1", "--note", how], env=self.env,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.children.append(p)
            rec["rc"] = p.wait()
            if rec["rc"] == 0:
                subprocess.run([sys.executable, "-c", JOB, self.dev, str(secs), "ok", self.rec, name])
            rec["wait_s"] = self.granted_after(name, t)
            self.finish_job(rec, expect=rec["rc"] == 0 and rec["wait_s"] is not None)
            return
        args = [self.tool, "run", "--owner", owner, "--lease", "1" if how != "express" else "2", "--note", how]
        if how == "express":
            args.append("--express")
        inner = how if how in ("crash", "selfkill") else "ok"
        if how == "kill_wrapper":
            secs += 2
        p = subprocess.Popen(args + ["--", sys.executable, "-c", JOB, self.dev, str(secs), inner, self.rec, name], env=self.env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(p)
        if how.startswith("kill_waiting") or how == "kill_queued_run":
            time.sleep(rng.uniform(0.5, 6))
            if not self.opened(name):
                kids = children_of(p.pid)
                if how == "kill_waiting":  # the waiter alone
                    victims = kids
                elif how == "kill_waiting_tree":
                    victims = [p.pid] + kids
                else:  # the wrapper alone: its waiter goes on and takes a lock with nobody behind it
                    victims = [p.pid]
                rec["killed"] = any([kill(v) for v in victims])
        if how == "kill_wrapper":
            while p.poll() is None and not self.opened(name):
                time.sleep(0.05)
            time.sleep(0.2)
            rec["killed"] = p.poll() is None and kill(p.pid)
        rec["rc"] = p.wait()
        rec["wait_s"] = self.granted_after(name, t)
        # a job that was to be killed and was not (it ran first) ends well like any other
        want = {"crash": 1, "selfkill": 137}.get(how, 0)
        self.finish_job(rec, expect=rec.get("killed") or (rec["rc"] == want and rec["wait_s"] is not None))

    def granted_after(self, name, t):
        o = self.opened(name)
        return None if o is None else round(o - self.t0 - t, 1)

    def finish_job(self, rec, expect):
        rec["s"] = round(self.now() - rec["t"], 1)
        if self.stop.is_set() and self.now() > self.end_by:
            rec["late"] = True
        with self.mu:
            self.jobs.append(rec)
        if not expect:
            self.fault(f"job {rec['agent']}/j{rec['n']} ({rec['how']}) ended with {rec['rc']}, waited {rec['wait_s']}")

    def opened(self, name):
        try:
            with open(self.rec) as f:
                for l in f:
                    w = l.split()
                    if len(w) >= 4 and w[1] == name and w[3] == "open":
                        return float(w[0])
        except OSError:
            pass
        return None

    # -- the monitor -----------------------------------------------------------------------------
    def monitor(self):
        idle_since = None
        scans = 0
        while not self.mon_stop.is_set():
            h = holders_of(self.dev)
            scans += 1
            if len(h) > 1:
                h2 = holders_of(self.dev)  # both still there: not the moment between an exit and a start
                both = sorted(set(h) & set(h2))
                if len(both) > 1:
                    self.fault(f"two processes hold the device: {both}")
            try:
                waiting = os.listdir(f"{self.dir}/queue")
            except OSError:
                waiting = []
            if waiting and not os.path.exists(f"{self.dir}/holder") and not h:
                idle_since = idle_since or self.now()
                # a stale ticket is dropped after 20 s, so a longer pause means nobody will take the card
                if self.now() - idle_since > 40:
                    self.fault(f"the queue stands still: {waiting}")
                    idle_since = None
            else:
                idle_since = None
            time.sleep(0.02)
        self.scans = scans

    # -- the run ---------------------------------------------------------------------------------
    def run(self):
        self.mon_stop = threading.Event()
        self.end_by = float("inf")
        self.start_server()
        mon = threading.Thread(target=self.monitor)
        mon.start()
        work = [threading.Thread(target=self.agent, args=(i,), daemon=True) for i in range(self.a.agents)]
        work += [threading.Thread(target=f, daemon=True) for f in (self.owner, self.server_killer)]
        for w in work:
            w.start()
        self.stop.wait(self.a.minutes * 60)
        self.stop.set()
        self.event("no new work; draining")
        t = self.now()
        for w in work:
            w.join(max(1, self.a.drain_s - (self.now() - t)))
        if any(w.is_alive() for w in work):
            self.fault(f"work still waits {self.a.drain_s} s after the last job was queued")
            for p in self.children:
                if p.poll() is None:
                    for c in children_of(p.pid):
                        kill(c)
                    kill(p.pid)
            for w in work:
                w.join(30)
        # everything left over (killed holders, the idle server) lets go of the card by itself
        while self.now() - t < self.a.drain_s + 120:
            try:
                # (subprocess.run kills the tool when the time is up)
                subprocess.run([self.tool, "status"], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=min(60, max(1, self.a.drain_s + 120 - (self.now() - t))))
            except subprocess.TimeoutExpired:
                self.fault("the queue tool's status did not return")
                break
            if not os.path.exists(f"{self.dir}/holder") and not os.listdir(f"{self.dir}/queue"):
                break
            time.sleep(2)
        else:
            self.fault(f"the queue did not empty: holder {keyvals(self.dir + '/holder')}, tickets {os.listdir(self.dir + '/queue')}")
        # one last chat: the server comes back for it
        self.chat(0, False, None)
        self.mon_stop.set()
        mon.join()
        self.server.send_signal(signal.SIGTERM)
        try:
            self.server.wait(30)
        except subprocess.TimeoutExpired:
            self.fault("the server did not stop on SIGTERM")
            kill(self.server.pid)
            self.server.wait()
        time.sleep(1)
        if os.listdir(f"{self.dir}/queue"):
            self.fault(f"the stopped server left a ticket: {os.listdir(self.dir + '/queue')}")
        h = keyvals(f"{self.dir}/holder")
        if h:
            self.fault(f"the stopped server left a holder record: {h}")
        return self.report()

    def report(self):
        try:
            with open(self.rec) as f:
                lines = f.read().splitlines()
        except OSError:
            lines = []
        for l in lines:
            if "OVERLAP" in l:
                self.fault(f"a job saw another holder: {l}")
        try:
            with open(f"{self.dir}/log") as f:
                log = f.read().splitlines()
        except OSError:
            log = []
        print(f"\n{self.a.minutes:g} min, {self.a.agents} agents, seed {self.a.seed}; "
              f"{self.scans} device scans; {len(self.downs)} server kills and stops")
        print("  agent     jobs  killed  on card  mean wait  max wait (s; killed jobs left out)")
        per = {}
        for a in sorted({j["agent"] for j in self.jobs}):
            js = [j for j in self.jobs if j["agent"] == a]
            w = [j["wait_s"] for j in js if j.get("wait_s") is not None]
            per[a] = {"jobs": len(js), "killed": sum(1 for j in js if j.get("killed")), "ran": len(w),
                      "mean_wait_s": round(sum(w) / len(w), 1) if w else None, "max_wait_s": max(w) if w else None}
            p = per[a]
            if w and max(w) > self.a.wait_limit:
                self.fault(f"{a} waited {max(w)} s for the card")
            print(f"  {a:8}  {p['jobs']:4}  {p['killed']:6}  {p['ran']:7}  {p['mean_wait_s'] or 0:9.1f}  {p['max_wait_s'] or 0:8.1f}")
            if p["ran"] == 0:
                self.fault(f"{a} never got the card")
        full = [c for c in self.chats if c["ok"]]
        s = sorted(c["s"] for c in full)
        chats = {"asked": len(self.chats), "answered": len(full),
                 "server_killed": sum(1 for c in self.chats if c["killed"] and not c["give_up"]),
                 "gave_up": sum(1 for c in self.chats if c["give_up"] and not c["ok"]),
                 "median_s": s[len(s) // 2] if s else None, "max_s": s[-1] if s else None}
        print(f"  chats: {chats}")
        kinds = {}
        for l in log:
            for k in ("LOCK", "UNLOCK", "BREAK", "DROP", "HOLD", "STUCK", "UNLOCKED-OPEN", "LEFT", "written again"):
                if f" {k} " in l:
                    kinds[k] = kinds.get(k, 0) + 1
        print(f"  queue log: {kinds}")
        hows = {}
        for j in self.jobs:
            hows[j["how"]] = hows.get(j["how"], 0) + 1
        print(f"  job kinds: {hows}")
        if kinds.get("STUCK"):
            self.fault("the card was marked STUCK")
        ok = not self.faults
        print(f"  {'PASS' if ok else 'FAIL'}: {len(self.faults)} faults")
        if self.a.json:
            with open(self.a.json, "w") as f:
                json.dump({"ok": ok, "faults": self.faults, "events": self.events, "agents": per, "chats": chats,
                           "queue_log": kinds, "job_kinds": hows, "minutes": self.a.minutes, "seed": self.a.seed}, f, indent=1)
        if ok and not self.a.keep:
            shutil.rmtree(self.tmp, ignore_errors=True)
        else:
            print(f"  kept: {self.tmp} (server.log, jobs.log, lock/log)")
        return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tool", required=True, help="the card-queue tool to test (copied into the temporary state directory)")
    p.add_argument("--gaudium", required=True)
    p.add_argument("--model-dir", required=True, help="a checkpoint directory (config.json and tokenizer.json are read)")
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--agents", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--load-s", type=float, default=1.5, help="seconds the mock engine's load takes")
    p.add_argument("--chat-limit", type=float, default=240, help="a chat that takes longer is a fault")
    p.add_argument("--wait-limit", type=float, default=240, help="a job that waits longer for the card is a fault (starved)")
    p.add_argument("--drain-s", type=float, default=240, help="how long queued work may take once no new work comes")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json")
    a = p.parse_args()
    a.gaudium = os.path.abspath(a.gaudium)
    return Stress(a).run()


if __name__ == "__main__":
    sys.exit(main())
