#!/usr/bin/env python3
"""Does a weight format get the same work done as BF16? Paired task scores of two loads of one model.

    tools/quality/bar.py run   --base <url> --model <id> --data <dir> --out <replies.jsonl> [--clients 16] [--sets gsm8k,...]
                               [--fields '{"gaudium_method":"0"}'] [--seconds 600]
    tools/quality/bar.py grade <replies.jsonl> --data <dir> --out <grades.json>
    tools/quality/bar.py compare <BF16 grades.json> <other grades.json> ...
    tools/quality/bar.py same  <replies.jsonl> <other replies.jsonl>

`run` asks a server (temperature 0, thinking off unless --thinking, no prompt reuse) and appends every reply to the file; a
second start goes on where the first one stopped. `--fields` adds to every request, say to ask one load with a drafter for
undrafted replies too; with {"gaudium_return_tokens": true} the file keeps the token ids, and `same` compares them. `--seconds`
asks nothing new after that time and exits with 3 when questions are left, so that a long set can be split over short card
jobs. `grade` needs no server and no card. `compare` gives the share of the BF16
score that a format keeps, with the 95 % interval of the paired difference. The bar is 99 % of the BF16 score, and a set
decides it only where the whole interval lies on one side. The sets made here repeat a few templates, so that one borderline
template counts several times: "published sets" (gsm8k, humaneval, mbpp: independent questions) is the row that decides.

Sets: gsm8k (the 1,319 test questions), humaneval (164), mbpp (427, the hand-checked ones): files of the publishers in
--data, not kept here: gsm8k.jsonl, humaneval.jsonl, mbpp.json. gsm8kmore (asked only when named): questions of the training
part of GSM8K in the same form, in gsm8kmore.jsonl, for a comparison that the 1,910 others leave open. Made here from
fixed seeds: math, json, tool (tasks.py, --draws of each) and needle (a passkey in a long record, 48 depths).
--every 10 asks a tenth of all, enough to compare replies (`same`) but not scores.

Generated programs run in a sandbox: own user, process, mount and network name spaces, an empty root with /usr read-only,
no network, limits on time, memory, files and processes. Where the kernel refuses one, `grade` stops.
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks  # noqa: E402
from quality import needle_prompt, needle_text  # noqa: E402

SETS = ("gsm8k", "gsm8kmore", "humaneval", "mbpp", "math", "json", "tool", "needle")
CODE = " Return only the code in one Markdown code block, without tests or examples."


def questions(data, sets, draws, needle_chars, needles=48, every=1):
    """[(name, prompt, tools, how to grade it)], the same for every run of the same arguments."""
    out = []
    read = lambda name: open(os.path.join(data, name), encoding="utf-8")
    for name in ("gsm8k", "gsm8kmore"):
        if name not in sets:
            continue
        with read(f"{name}.jsonl") as f:
            for i, line in enumerate(f):
                q = json.loads(line)
                out.append((f"{name}-{i}", q["question"] + "\n\nWork step by step and be brief. End with a last line of the form ANSWER=<number>.", None,
                            ("number", q["answer"].rsplit("####", 1)[1].strip())))
    if "humaneval" in sets:
        with read("humaneval.jsonl") as f:
            for line in f:
                q = json.loads(line)
                out.append((f"humaneval-{q['task_id'].split('/')[1]}", f"Complete this Python function.{CODE}\n\n```python\n{q['prompt'].rstrip()}\n```", None,
                            ("program", (q["prompt"], f"{q['test']}\ncheck({q['entry_point']})\n"))))
    if "mbpp" in sets:
        with read("mbpp.json") as f:
            for q in json.load(f):
                checks = "\n".join(q["test_list"])
                out.append((f"mbpp-{q['task_id']}", f"{q['prompt']}{CODE}\n\nThe code has to pass these tests:\n\n```python\n{checks}\n```", None,
                            ("program", ("", "\n".join(q["test_imports"]) + "\n" + checks + "\n"))))
    for kind, seed, make in (("math", 11, tasks.math_tasks), ("json", 12, tasks.json_tasks), ("tool", 13, tasks.tool_tasks)):
        for draw in range(draws if kind in sets else 0):
            out += [(f"{name}.{draw}", ask, tools, how) for name, ask, how, tools in make(random.Random(seed + 100 * draw))]
    if "needle" in sets:
        for i in range(needles):
            key = random.Random(9000 + i).randint(100000, 999999)
            out.append((f"needle-{i}", needle_prompt(needle_text(needle_chars, (i + 0.5) / needles, key, 7000 + i)), None, ("digits", str(key))))
    return out[::every]


# ------------------------------------------------------------------------------------------ asking
def post_chat(base, body, timeout=1800):
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask(a, q):
    name, prompt, tools, _ = q
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": a.max_tokens, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": a.thinking, "current_date": a.date}} | ({"tools": tools} if tools else {}) | a.fields
    got = post_chat(a.base, body)
    c = got["choices"][0]
    m, ids = c["message"], (got.get("gaudium") or {}).get("tokens")
    return {"name": name, "content": m.get("content") or "", "calls": [x["function"] for x in m.get("tool_calls") or []], "finish": c.get("finish_reason"),
            "tokens": got["usage"]["completion_tokens"], "prompt_tokens": got["usage"]["prompt_tokens"]} | ({"ids": ids} if ids else {})


def run(a):
    todo = questions(a.data, a.sets, a.draws, a.needle_chars, a.needles, a.every)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {json.loads(line)["name"] for line in f}
    todo = [q for q in todo if q[0] not in done]
    lock, t0, n, tokens, failed, left = threading.Lock(), time.monotonic(), 0, 0, 0, 0
    with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.clients) as pool:
        def one(q):
            nonlocal n, tokens, failed, left
            if a.seconds and time.monotonic() - t0 > a.seconds:
                with lock:
                    left += 1
                return
            try:
                got = ask(a, q)
            except Exception as e:   # noqa: BLE001 - left out of the file, so the next start asks again
                with lock:
                    failed += 1
                    print(f"bar: {q[0]}: {str(e)[:200]}", flush=True)
                return
            with lock:
                f.write(json.dumps(got) + "\n")
                f.flush()
                n, tokens = n + 1, tokens + got["tokens"]
                if n % 100 == 0 or n == len(todo):
                    s = time.monotonic() - t0
                    print(f"bar: {n}/{len(todo)} replies, {tokens} tokens, {tokens / s:.1f} tok/s over all requests, {s:.0f} s", flush=True)
        list(pool.map(one, todo))
    if failed:
        raise SystemExit(f"bar: {failed} requests without a reply")
    if left:
        print(f"bar: {left} questions left, start again with the same --out", flush=True)
        raise SystemExit(3)


# ------------------------------------------------------------------------------------------ grading
ROOT = r"""
set -e
mount -t tmpfs -o size=64m tmpfs /mnt; cd /mnt
mkdir usr proc tmp dev old
mount --rbind /usr usr; mount -o remount,bind,ro usr
for l in bin lib lib64 sbin; do [ ! -e /$l ] || ln -s usr/$l $l; done
mount -t proc proc proc; : > dev/null
cat > tmp/program.py
pivot_root . old; cd /; umount -l /old
ulimit -t 20 -v 4194304 -f 16384 -u 256 -n 64
exec env -i PATH=/usr/bin /usr/bin/python3 -I /tmp/program.py
"""


def sandboxed(program, seconds=30):
    """The exit code and the output of a program. No network, no files of this machine but /usr."""
    cmd = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "--kill-child", "--net", "--ipc", "--uts", "bash", "-c", ROOT]
    try:
        p = subprocess.run(cmd, input=program, capture_output=True, text=True, errors="replace", timeout=seconds, env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}, cwd="/")
    except subprocess.TimeoutExpired:
        return None, ""
    return p.returncode, p.stdout


def check_sandbox():
    code = """import os, socket
assert set(os.listdir('/')) <= {'usr', 'proc', 'tmp', 'dev', 'old', 'bin', 'lib', 'lib64', 'sbin'} and not os.listdir('/old'), os.listdir('/')
try:
    socket.create_connection(('1.1.1.1', 53), 2)
except OSError:
    pass
else:
    raise SystemExit('network')
try:
    open('/usr/bar-was-here', 'w')
except OSError:
    print('CLOSED')
"""
    got = sandboxed(code)
    if got != (0, "CLOSED\n"):
        raise SystemExit(f"bar: no sandbox on this machine: {got}")


def code_of(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S)
    return max(blocks, key=len) if blocks else text


def number(text):
    try:
        return float(re.sub(r"[,$€%\s]", "", text).rstrip("."))
    except ValueError:
        return None


def good(how, got):
    kind, want = how
    if kind == "number":
        found = re.findall(r"ANSWER\s*[=:]\s*\**\s*([-$€\d.,]+)", got["content"])
        value = number(found[-1]) if found else None
        return value is not None and abs(value - number(want)) < 1e-6
    if kind == "program":
        before, tests = want
        # (the end mark is random: a program that stops early or prints it by chance does not pass)
        mark = f"{random.getrandbits(64):x}"
        return sandboxed(f"{before}\n    pass\n" * bool(before) + f"\n{code_of(got['content'])}\n\n{tests}\nprint('\\n{mark}')\n")[1].endswith(mark + "\n")
    if kind == "digits":
        return re.sub(r"\D", "", got["content"]) == want
    if kind == "tool" and got["calls"]:
        name, args = want
        if len(got["calls"]) != 1 or got["calls"][0]["name"] != name:
            return False
        try:
            sent = json.loads(got["calls"][0]["arguments"])
        except (TypeError, ValueError):
            return False
        return isinstance(sent, dict) and sent.keys() == args.keys() and all(tasks.same(sent[k], v) for k, v in args.items())
    return tasks.passed(kind, want, got["content"])


def grade(a):
    check_sandbox()
    how = {q[0]: q[3] for q in questions(a.data, a.sets, a.draws, a.needle_chars, a.needles, a.every)}
    with open(a.replies, encoding="utf-8") as f:
        got = {r["name"]: r for r in map(json.loads, f)}
    if strange := got.keys() - how.keys():
        raise SystemExit(f"bar: {len(strange)} replies to unknown questions, like {sorted(strange)[0]}")
    names = [n for n in how if n in got]
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 4)) as pool:
        ok = dict(zip(names, pool.map(lambda n: good(how[n], got[n]), names)))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"passed": ok, "cut": [n for n in names if got[n]["finish"] == "length"], "tokens": sum(got[n]["tokens"] for n in names)}, f, indent=0)
    for s, k in by_set(ok).items():
        print(f"{s:10} {sum(ok[n] for n in k):5}/{len(k)}")


def by_set(names):
    out = {}
    for n in names:
        out.setdefault(n.split("-")[0], []).append(n)
    return out


# ------------------------------------------------------------------------------------------ comparing
def paired(base, other):
    """(score of base, score of other, difference, half of the 95 % interval, lost, gained) over the same questions.
    The variance is that of the paired differences, with one question more lost and one more gained: no difference at all
    in n questions still leaves about 2.8/n open."""
    n = len(base)
    lost, gained = (sum(x == was and y != was for x, y in zip(base, other)) for was in (True, False))
    d = (gained - lost) / n
    spread = 1.96 * math.sqrt(max(0.0, (lost + gained + 2) / n - d * d) / n)
    return sum(base) / n, sum(other) / n, d, spread, lost, gained


def verdict(score, d, spread, keep=0.99):
    """Of the bar "at least `keep` of the BF16 score"."""
    room = (1 - keep) * score
    return "passed" if d - spread >= -room else "below the bar" if d + spread < -room else "no difference shown" if abs(d) <= spread else "worse, the bar not decided"


PUBLISHED = ("gsm8k", "gsm8kmore", "humaneval", "mbpp")


def compare(a):
    grades = []
    for path in [a.base, *a.others]:
        with open(path, encoding="utf-8") as f:
            grades.append(json.load(f)["passed"])
    base = grades[0]
    for path, other in zip(a.others, grades[1:]):
        if base.keys() != other.keys():
            raise SystemExit(f"bar: {path} has other questions than {a.base}")
        print(f"{os.path.basename(path)} against {os.path.basename(a.base)}")
        print("| Set | Questions | BF16 | This | Lost | Gained | Share of BF16 | 95 % interval | |\n|---|---|---|---|---|---|---|---|---|")
        sets = by_set(base)
        published = [n for name in PUBLISHED for n in sets.get(name, [])]
        for name, k in [*sets.items(), ("published sets", published), ("all", list(base))]:
            if not k:
                continue
            b, o, d, s, lost, gained = paired([base[n] for n in k], [other[n] for n in k])
            share = f"{100 * o / b:.2f} % | {100 * (b + d - s) / b:.2f} to {100 * (b + d + s) / b:.2f} %" if b else "- | -"
            print(f"| {name} | {len(k)} | {100 * b:.2f} % | {100 * o:.2f} % | {lost} | {gained} | {share} | {verdict(b, d, s)} |")


def same(a):
    """Whether two loads gave the same replies to the questions both were asked: for a drafter, lanes or a kept prompt."""
    both = []
    for path in (a.base, a.other):
        with open(path, encoding="utf-8") as f:
            both.append({r["name"]: r for r in map(json.loads, f)})
    names = [n for n in both[0] if n in both[1]]
    # (token ids, where both files have them, also hold the thinking)
    seen = lambda r, ids: [r["content"], r["calls"], r["finish"], r["tokens"], r["ids"] if ids else None]
    other = [n for n in names if len({json.dumps(seen(b[n], all("ids" in c[n] for c in both))) for b in both}) > 1]
    print(f"{len(names) - len(other)} of {len(names)} replies are the same" + (f", others: {' '.join(other[:20])}" if other else ""))
    if other:
        x, y = (r[other[0]] for r in both)
        kind = "ids" if "ids" in x and "ids" in y and x["ids"] != y["ids"] else "content"
        at = next((i for i, (p, q) in enumerate(zip(x[kind], y[kind])) if p != q), min(len(x[kind]), len(y[kind])))
        print(f"{other[0]}: {'token' if kind == 'ids' else 'character'} {at} is the first that differs\n  {x[kind][max(0, at - 8):at + 24]!r}\n  {y[kind][max(0, at - 8):at + 24]!r}")
    if other or not names:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "grade"):
        c = s.add_parser(name)
        c.add_argument("--data", required=True)
        c.add_argument("--out", required=True)
        c.add_argument("--sets", type=lambda x: x.split(","), default=[x for x in SETS if x != "gsm8kmore"])
        c.add_argument("--draws", type=int, default=8)
        c.add_argument("--needle-chars", type=int, default=30000)
        c.add_argument("--needles", type=int, default=48, help="passkeys, at as many depths")
        c.add_argument("--every", type=int, default=1, help="only every n-th question of the sets")
        if name == "grade":
            c.add_argument("replies")
        else:
            c.add_argument("--base", required=True)
            c.add_argument("--model", required=True)
            c.add_argument("--clients", type=int, default=16)
            c.add_argument("--max-tokens", type=int, default=1024)
            c.add_argument("--thinking", action="store_true")
            c.add_argument("--fields", type=json.loads, default={}, help="a JSON object that goes into every request")
            c.add_argument("--seconds", type=float, default=0, help="ask nothing new after this time; exit 3 when questions are left")
            c.add_argument("--date", default="2026-12-24", help="the day a template may write into its prompt: the same one for every format")
    c = s.add_parser("compare")
    c.add_argument("base")
    c.add_argument("others", nargs="+")
    c = s.add_parser("same")
    c.add_argument("base")
    c.add_argument("other")
    a = p.parse_args()
    if bad := set(getattr(a, "sets", [])) - set(SETS):
        raise SystemExit(f"bar: no set named {', '.join(sorted(bad))}")
    {"run": run, "grade": grade, "compare": compare, "same": same}[a.cmd](a)


if __name__ == "__main__":
    main()
