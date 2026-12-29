"""One bounded, line-oriented Direct planner session per offline preparation."""
from contextlib import contextmanager
import re
import socket
import subprocess
import time

# gaudium/rattle/planner/src/protocol.rs. Two comma-separated permutations of
# 0..8191 and the fixed words fit in 82 KiB.
OPERATIONS = 8192
EDGES = 65536
REPLY = 82 << 10
TIMEOUT = 10


@contextmanager
def connect(program):
    # A socket pair lets both the write and the reply have a timeout, even if
    # the program stops reading. No waiting for EOF between captured graphs.
    client, child = socket.socketpair()
    with client, child:
        try:
            proc = subprocess.Popen([program], stdin=child, stdout=child)
        except OSError as exc:
            raise ValueError(f"cannot start Direct planner: {exc}") from exc
        child.close()
        try:
            yield client
            finish(client, proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def finish(client, proc):
    try:
        client.settimeout(TIMEOUT)
        client.shutdown(socket.SHUT_WR)
        if client.recv(1):
            raise ValueError("extra Direct planner output")
        if proc.wait(timeout=TIMEOUT):
            raise ValueError(f"Direct planner exited with status {proc.returncode}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Direct planner failed: {exc}") from exc


def exchange(client, request):
    deadline = time.monotonic() + TIMEOUT
    client.settimeout(TIMEOUT)
    client.sendall(request)
    reply = bytearray()
    while len(reply) < REPLY:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Direct planner timed out")
        client.settimeout(left)
        chunk = client.recv(REPLY - len(reply))
        if not chunk:
            raise ValueError("incomplete Direct planner reply")
        reply.extend(chunk)
        if b"\n" in chunk:
            return bytes(reply)
    raise ValueError("oversized Direct planner reply")


def place(client, nodes, order, at):
    """Return the refused operation, or None for the exact requested order and its inverse."""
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
        answer = exchange(client, (" ".join(words) + "\n").encode())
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
    raise ValueError("unexpected Direct planner reply")
