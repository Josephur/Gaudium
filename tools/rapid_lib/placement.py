"""One bounded, line-oriented Direct planner session per offline preparation."""
from contextlib import contextmanager
import os
import re
import signal
import socket
import subprocess
import time

# gaudium/rattle/planner/src/protocol.rs. Two comma-separated permutations of
# 0..8191 and the fixed words fit in 82 KiB.
OPERATIONS = 8192
EDGES = 65536
REPLY = 82 << 10
TIMEOUT = 10
# How long a silent connection is trusted before asking whether the program still runs.
SILENCE = 0.05
# How much of a rejected reply an error repeats.
SHOWN = 200


@contextmanager
def connect(program):
    # A socket pair lets both the write and the reply have a timeout, even if
    # the program stops reading. No waiting for EOF between captured graphs.
    client, child = socket.socketpair()
    with client, child:
        try:
            # Its own session, so that whatever it starts can be ended with it.
            proc = subprocess.Popen([program], stdin=child, stdout=child, start_new_session=True)
        except OSError as exc:
            raise ValueError(f"cannot start Direct planner: {exc}") from exc
        peer = Peer(proc, client)
        try:
            child.close()
            yield peer
            peer.finish()
        finally:
            peer.close()


def shown(data):
    return f"{bytes(data[:SHOWN])!r}" + (f"... ({len(data)} bytes)" if len(data) > SHOWN else "")


class Peer:
    """The program and our end of its connection. Every wait has a deadline."""

    def __init__(self, proc, client):
        self.proc = proc
        self.client = client

    def status(self, deadline=0):
        """The program's exit status, or None if it still runs at the deadline.

        This leaves the program unreaped. Its number, which names its process group,
        cannot pass to a stranger before close() has signalled the group.
        """
        while True:
            end = os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if end is not None:
                return end.si_status if end.si_code == os.CLD_EXITED else -end.si_status
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.001)

    def step(self, call, deadline):
        """One send or receive. A descendant that keeps the connection open cannot hide the program's exit."""
        ended = None
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise ValueError("Direct planner timed out")
            self.client.settimeout(min(left, SILENCE))
            try:
                return call()
            except TimeoutError:
                # Once it has ended, one more turn takes what it wrote before that.
                if ended is not None:
                    raise ValueError(f"Direct planner exited with status {ended} "
                                     "but another process holds its connection") from None
                ended = self.status()

    def exchange(self, request):
        deadline = time.monotonic() + TIMEOUT
        rest = memoryview(request)
        reply = bytearray()
        try:
            while rest:
                rest = rest[self.step(lambda: self.client.send(rest), deadline):]
            while len(reply) < REPLY:
                chunk = self.step(lambda: self.client.recv(REPLY - len(reply)), deadline)
                if not chunk:
                    break
                reply.extend(chunk)
                if b"\n" in chunk:
                    return bytes(reply)
            else:
                raise ValueError(f"oversized Direct planner reply: {shown(reply)}")
        except ConnectionError:
            pass  # It closed the connection with a part of the request unread.
        ended = self.status(min(deadline, time.monotonic() + 1))
        cause = "" if ended is None else f". It exited with status {ended}"
        raise ValueError(f"incomplete Direct planner reply: {shown(reply)}{cause}")

    def finish(self):
        """Take the end of the output and a clean exit, or refuse the whole session."""
        deadline = time.monotonic() + TIMEOUT
        try:
            self.client.shutdown(socket.SHUT_WR)
            extra = bytearray(self.step(lambda: self.client.recv(REPLY), deadline))
            if extra:
                # Collect the rest of the first extra line up to EOF or a short bound so
                # split writes (such as print('extra')) are reported whole without stalling.
                more_deadline = min(deadline, time.monotonic() + 0.5)
                while b"\n" not in extra and len(extra) < REPLY:
                    try:
                        chunk = self.step(
                            lambda: self.client.recv(REPLY - len(extra)),
                            more_deadline,
                        )
                    except (OSError, ValueError):
                        break
                    if not chunk:
                        break
                    extra.extend(chunk)
                raise ValueError(f"extra Direct planner output: {shown(extra)}")
            ended = self.status(deadline)
        except OSError as exc:
            raise ValueError(f"Direct planner failed: {exc}") from exc
        if ended is None:
            raise ValueError("Direct planner timed out")
        if ended:
            raise ValueError(f"Direct planner exited with status {ended}")

    def close(self):
        """End the program and everything left in its process group."""
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            pass  # finish() saw the exit of every accepted session, so an error is already on its way.


def place(peer, nodes, order, at):
    """Return the refused operation, or None for the exact requested order and its inverse.

    An answer names the order but not the dependencies, so it may belong to another
    graph. The caller has to hold it to the edges of this one.
    """
    # mapping only reads predecessors. Neutral priority fields also keep Python's
    # arbitrary-size byte counts out of the unsigned word protocol.
    words = ["place", str(len(nodes))]
    for node in nodes:
        after = node["after"]
        words.extend(("0", "0", str(len(after))))
        words.extend(map(str, after))
    words.append(str(len(order)))
    words.extend(map(str, order))
    try:
        answer = peer.exchange((" ".join(words) + "\n").encode())
    except OSError as exc:
        raise ValueError(f"Direct planner failed: {exc}") from exc
    prefix = ("place order " + ",".join(map(str, order))).encode()
    if answer == prefix + (" at " + ",".join(map(str, at)) + "\n").encode():
        return None
    if answer.startswith(prefix):
        refusal = re.fullmatch(rb" refused: invalid issue at ([0-9]{1,4}), source ([0-9]{1,4})\n",
                               answer[len(prefix):])
        if refusal:
            index, source = map(int, refusal.groups())
            if index < len(order) and order[index] == source:
                return source
    raise ValueError(f"unexpected Direct planner reply: {shown(answer)}")
