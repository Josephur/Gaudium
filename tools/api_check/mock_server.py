"""Starting and stopping card-free `gaudium --serve --mock-engine` servers for the client checks.

The server reads only the model directory's config.json, tokenizer and chat template; it is stopped
with SIGTERM (it drains and exits on its own).
"""

import signal
import socket
import subprocess
import time
import urllib.request


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(binary, model_dir, model_id, port, extra, log):
    cmd = [binary, "--serve", "--mock-engine", "--mock-speed", "2000", "--host", "127.0.0.1",
           "--port", str(port), "--model", f"{model_id}={model_dir}", "--idle-park", "0",
           "--cache-ram", "0"] + extra
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"the server exited early ({proc.returncode}); see {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(0.3)
    stop(proc)
    raise SystemExit(f"the server did not answer /health in 60 s; see {log.name}")


def stop(proc):
    # SIGTERM only: the server drains and exits on its own
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(f"  note: server {proc.pid} did not exit 30 s after SIGTERM; left running")
