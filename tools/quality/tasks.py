#!/usr/bin/env python3
"""About 120 short tasks with one right answer each, to compare weight formats by what the model gets done.

    tools/quality/tasks.py prepare --gaudium <bin> --model <dir> --out <dir>
    gaudium --generate ... --temperature 0 --max-new 768 --dump-tokens $(cat <dir>/args) 2> run.log
    tools/quality/tasks.py grade --gaudium <bin> --model <dir> [--json <file>] <reference log> [<other log> ...]

`prepare` writes one token-id file a task (chat template, thinking off) and the engine arguments that run them all in one
load. A Tekken model (NemoChonk) has no template: its requests take the engine's own form at the lowest reasoning effort,
and only what follows the reasoning is graded, so give it more room (--max-new 4096). `grade` decodes the replies and checks them: code runs against hidden asserts, sums and JSON are compared with the
expected value, a tool call with the expected name and arguments. The tasks are made from fixed seeds. Every log after the
first is compared with it: what was lost, what was gained.

Generated code runs in a subprocess with a time limit and no environment. Run `grade` where that is acceptable.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tekken  # noqa: E402
from quality import DAY, TOKENS_RE, tokenize, write_ids  # noqa: E402

CODE = [   # (request, name, asserts)
    ("returns the length of the longest strictly increasing contiguous run in a list of integers", "longest_run",
     "f([])==0 and f([5])==1 and f([1,2,2,3,4,1])==3 and f([3,2,1])==1 and f([1,2,3])==3"),
    ("merges overlapping or touching closed integer intervals, given as a list of [start, end] lists, and returns them sorted", "merge",
     "f([])==[] and f([[1,3],[2,6],[8,10]])==[[1,6],[8,10]] and f([[4,5],[1,4]])==[[1,5]] and f([[1,9],[2,3]])==[[1,9]]"),
    ("converts a positive integer below 4000 to a Roman numeral", "to_roman",
     "f(1)=='I' and f(4)=='IV' and f(1994)=='MCMXCIV' and f(3999)=='MMMCMXCIX' and f(40)=='XL'"),
    ("converts a Roman numeral to an integer", "from_roman", "f('III')==3 and f('MCMXCIV')==1994 and f('XLII')==42 and f('CDXLIV')==444"),
    ("checks whether a string of the characters ()[]{} is balanced", "balanced",
     "f('') and f('([]{})') and not f('([)]') and not f('((') and not f(']')"),
    ("run-length encodes a string: 'aaabcc' becomes 'a3b1c2'", "rle", "f('')=='' and f('aaabcc')=='a3b1c2' and f('z')=='z1' and f('aabaa')=='a2b1a2'"),
    ("decodes a run-length encoded string: 'a3b12' becomes 'aaabbbbbbbbbbbb'", "unrle", "f('')=='' and f('a3b12')=='aaa'+'b'*12 and f('x1y2')=='xyy'"),
    ("returns the n-th row of Pascal's triangle as a list, where row 0 is [1]", "pascal", "f(0)==[1] and f(1)==[1,1] and f(4)==[1,4,6,4,1] and f(6)[3]==20"),
    ("rotates a square matrix (list of lists) by 90 degrees clockwise and returns a new matrix", "rotate",
     "f([[1]])==[[1]] and f([[1,2],[3,4]])==[[3,1],[4,2]] and f([[1,2,3],[4,5,6],[7,8,9]])==[[7,4,1],[8,5,2],[9,6,3]]"),
    ("returns the elements of a matrix (list of equally long lists) in clockwise spiral order from the top left", "spiral",
     "f([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5] and f([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3] and f([[7]])==[7]"),
    ("returns the minimum number of single-character insertions, deletions or substitutions that turn string a into string b", "distance",
     "f('','')==0 and f('kitten','sitting')==3 and f('abc','')==3 and f('flaw','lawn')==2"),
    ("returns the length of the longest common subsequence of two strings", "lcs", "f('','a')==0 and f('ABCBDAB','BDCABA')==4 and f('abc','abc')==3 and f('abc','def')==0"),
    ("returns the k-th smallest element (k counts from 1) of a list of integers without changing the list", "kth",
     "f([3,1,2],1)==1 and f([3,1,2],3)==3 and f([5,5,1],2)==5 and (lambda a:(f(a,1),a)[1])([2,1])==[2,1]"),
    ("returns the prime factorisation of an integer above 1 as an ascending list with repeats", "factors", "f(2)==[2] and f(360)==[2,2,2,3,3,5] and f(97)==[97] and f(1001)==[7,11,13]"),
    ("groups a list of lowercase words into anagram groups: a list of sorted lists, ordered by their first word", "anagrams",
     "f(['tea','eat','tan','ate','nat','bat'])==[['ate','eat','tea'],['bat'],['nat','tan']] and f([])==[]"),
    ("evaluates a string with non-negative integers, +, -, *, / (integer division truncating toward zero) and spaces, with the usual precedence and no parentheses", "calc",
     "f('3+2*2')==7 and f(' 14 - 3 / 2 ')==13 and f('2*3*4-5')==19 and f('7')==7"),
    ("returns the length of the longest substring without repeated characters", "unique_run", "f('')==0 and f('abcabcbb')==3 and f('bbbb')==1 and f('pwwkew')==3 and f('dvdf')==3"),
    ("returns the maximum sum of a non-empty contiguous sublist of integers", "max_sum", "f([-2,1,-3,4,-1,2,1,-5,4])==6 and f([-3,-1,-2])==-1 and f([5])==5"),
    ("returns the number of ways to climb n steps taking 1, 2 or 3 steps at a time", "climb", "f(0)==1 and f(1)==1 and f(3)==4 and f(4)==7 and f(10)==274"),
    ("returns the fewest coins that make an amount from a list of coin values, or -1 when it is impossible", "coins", "f([1,2,5],11)==3 and f([2],3)==-1 and f([1],0)==0 and f([1,3,4],6)==2"),
    ("formats a number of seconds below 360000 as HH:MM:SS with leading zeros", "clock", "f(0)=='00:00:00' and f(3661)=='01:01:01' and f(86399)=='23:59:59' and f(359999)=='99:59:59'"),
    ("checks whether a year is a leap year in the Gregorian calendar", "leap", "f(2000) and f(2024) and not f(1900) and not f(2023)"),
    ("returns the binary representation of a non-negative integer without using bin or format", "binary", "f(0)=='0' and f(5)=='101' and f(255)=='1'*8 and f(1024)=='1'+'0'*10"),
    ("flattens an arbitrarily nested list of integers into a flat list", "flatten", "f([1,[2,[3,[]],4]])==[1,2,3,4] and f([])==[] and f([[[]]])==[]"),
    ("applies a Caesar shift of k to the letters of a string, keeping case and leaving other characters alone", "caesar", "f('abc XYZ!',3)=='def ABC!' and f('Hello',26)=='Hello' and f('b',-1)=='a'"),
    ("returns the h-index of a list of citation counts", "h_index", "f([3,0,6,1,5])==3 and f([])==0 and f([100])==1 and f([0,0])==0 and f([4,4,4,4])==4"),
    ("returns a list of all permutations of a list of distinct integers in lexicographic order, each as a list", "perms", "f([3,1,2])[0]==[1,2,3] and len(f([1,2,3,4]))==24 and f([2,1])==[[1,2],[2,1]] and f([1,2,3])[-1]==[3,2,1]"),
    ("returns the start indexes of all possibly overlapping occurrences of a non-empty pattern in a text", "find_all", "f('aaaa','aa')==[0,1,2] and f('abc','d')==[] and f('abcab','ab')==[0,3]"),
    ("compares two dotted version strings and returns -1, 0 or 1, treating missing parts as 0", "vercmp", "f('1.2','1.10')==-1 and f('1.0','1')==0 and f('2.1','2.0.9')==1"),
    ("returns the trapped rain water for a list of bar heights", "rain", "f([0,1,0,2,1,0,1,3,2,1,2,1])==6 and f([])==0 and f([3,0,3])==3 and f([1,2,3])==0"),
]
NAMES = "Ada Bruno Carla Dmitri Elif Farid Greta Hugo Ines Jonas Kaya Lars Mina Nadir Olga Pavel".split()
ITEMS = "lamps kettles maps stools ropes clocks candles jars".split()


def math_tasks(rng):
    for i in range(36):
        a, b, c, d = rng.randint(12, 48), rng.randint(6, 19), rng.randint(3, 9), rng.randint(11, 60)
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        kind = i % 6
        if kind == 0:
            q, x = f"{name} fills {a} crates with {b} {item} each, gives away {d} {item} and packs the rest into bags of {c}. How many {item} are left over after filling as many bags as possible?", (a * b - d) % c
        elif kind == 1:
            q, x = f"A shop sells {item} at {b} euros each. {name} buys {a} of them, gets 25 percent off the total and then pays {c * 4} euros for delivery. The total before discount is a multiple of 4 cents. How many cents does {name} pay in all?", a * b * 75 + c * 400
        elif kind == 2:
            n, k = rng.randint(6, 10), rng.randint(2, 4)
            q, x = f"From {n} different books, {k + 1} are chosen. Two particular books may not both be chosen. How many selections are possible?", comb(n, k + 1) - comb(n - 2, k - 1)
        elif kind == 3:
            m = rng.choice([7, 9, 11, 13])
            q, x = f"What is the remainder when {a}^{b} is divided by {m}?", pow(a, b, m)
        elif kind == 4:
            s = rng.randint(2, 9)
            q, x = f"An arithmetic sequence starts with {d} and has the common difference {s}. What is the sum of its first {a} terms?", a * d + s * a * (a - 1) // 2
        else:
            q, x = f"Solve for x: {c}(x - {b}) + {a} = {c * (d - b) + a}. What is x?", d
        yield f"math-{i}", q + " Work step by step and be brief. End with a last line of the form ANSWER=<integer>.", ("answer", x), None


def comb(n, k):
    from math import comb as c
    return c(n, k) if k >= 0 else 0


def json_tasks(rng):
    for i in range(30):
        rows = [(n, rng.randint(1, 60), rng.choice(["red", "blue", "green"]), rng.random() < .5) for n in rng.sample(NAMES, 6)]
        text = " ".join(f"{n} reported {c} {ITEMS[i % len(ITEMS)]} in the {k} hall{'' if ok else ', not yet checked'}." for n, c, k, ok in rows)
        kind = i % 3
        if kind == 0:
            limit = rng.randint(10, 40)
            keep = sorted(n for n, c, _, _ in rows if c > limit)
            ask, want = f"the keys names (the people who reported more than {limit}, sorted alphabetically) and total (the sum of their counts)", {"names": keep, "total": sum(c for _, c, _, _ in rows if c > limit)}
        elif kind == 1:
            ask = "the keys red, blue and green, each with the integer sum of the counts reported in that hall (0 if there is none)"
            want = {k: sum(c for _, c, h, _ in rows if h == k) for k in ("red", "blue", "green")}
        else:
            ask = "the key reports: an array in the order of the text with one object a person, with the keys name (string), count (integer) and checked (boolean)"
            want = {"reports": [{"name": n, "count": c, "checked": ok} for n, c, _, ok in rows]}
        yield f"json-{i}", f"{text}\n\nReturn one JSON object with {ask}. Return only the JSON object.", ("json", want), None


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {k: {"type": t} for k, t in p.items()}, "required": list(p)}}}
         for n, d, p in [
             ("book_room", "Reserve a meeting room.", {"room": "string", "start_hour": "integer", "hours": "integer"}),
             ("track_parcel", "Look up a parcel by its complete tracking code.", {"code": "string", "history": "boolean"}),
             ("convert", "Convert an amount between currencies given as ISO codes.", {"amount": "number", "source": "string", "target": "string"}),
             ("set_heating", "Set the target temperature of a zone in degrees Celsius.", {"zone": "string", "celsius": "number"})]]


def tool_tasks(rng):
    for i in range(24):
        kind = i % 4
        if kind == 0:
            r, s, h = rng.choice(["Oslo", "Lima", "Kyoto"]), rng.randint(8, 16), rng.randint(1, 4)
            q, want = f"Please reserve the room {r} today from {s}:00 to {s + h}:00.", ("book_room", {"room": r, "start_hour": s, "hours": h})
        elif kind == 1:
            c, h = f"00{rng.randint(1000, 9999)}-{rng.choice('KLMX')}", rng.random() < .5
            q, want = f"Where is my parcel {c}? {'I want every event so far.' if h else 'Only the latest status, no history.'}", ("track_parcel", {"code": c, "history": h})
        elif kind == 2:
            a, (s, t) = rng.randint(20, 900), rng.sample(["EUR", "USD", "JPY", "CHF", "SEK"], 2)
            q, want = f"How much are {a} {s} in {t}?", ("convert", {"amount": a, "source": s, "target": t})
        else:
            z, c = rng.choice(["attic", "lab", "library"]), rng.randint(15, 24)
            q, want = f"It should be {c} degrees Celsius in the {z}. Set that.", ("set_heating", {"zone": z, "celsius": c})
        yield f"tool-{i}", q, ("tool", want), TOOLS


def all_tasks():
    out = [(f"code-{name}", f"Write a Python function named {name} that {what}. Return only the code in one Markdown code block, without tests or examples.",
            ("code", (name, check)), None) for what, name, check in CODE]
    for seed, make in ((11, math_tasks), (12, json_tasks), (13, tool_tasks)):
        out += make(random.Random(seed))
    return out


# ------------------------------------------------------------------------------------------ grading
def run_code(text, name, check):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = (m.group(1) if m else text) + f"\nf = {name}\nassert {check}\nprint('PASS')\n"
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=10, env={}, cwd="/")
    except subprocess.TimeoutExpired:
        return False
    return p.returncode == 0 and p.stdout.strip().endswith("PASS")


def read_json(text):
    text = re.sub(r"(?:<\|[^|<>]*\|>\s*)+$", "", text)   # the end-of-turn token of the reply
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    try:
        return json.loads(m.group(1) if m else text)
    except ValueError:
        return None


def read_call(text):
    """(name, arguments) of the only tool call of a reply: JSON, function/parameter tags or the Tekken form."""
    if "[TOOL_CALLS]" in text:
        return tekken.call(text)
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if len(calls) != 1:
        return None
    if m := re.search(r"<function=([\w-]+)>(.*?)</function>", calls[0], re.S):
        return m.group(1), {k: v.strip("\n") for k, v in re.findall(r"<parameter=([\w-]+)>(.*?)</parameter>", m.group(2), re.S)}
    try:
        c = json.loads(calls[0])
        return c["name"], c["arguments"]
    except (ValueError, KeyError, TypeError):
        return None


def same(got, want):
    """Tag arguments are text: a number or a boolean there is compared by value."""
    if isinstance(got, str) and not isinstance(want, str):
        try:
            got = json.loads(got.lower())
        except ValueError:
            return False
    return type(got) is type(want) and got == want or (isinstance(want, int) and not isinstance(want, bool) and isinstance(got, float) and got == want)


def passed(kind, want, text):
    if kind == "code":
        return run_code(text, *want)
    if kind == "answer":
        got = re.findall(r"ANSWER\s*=\s*\**\s*(-?[\d,]+)", text)
        return bool(got) and got[-1].replace(",", "").lstrip("-").isdigit() and int(got[-1].replace(",", "")) == want
    if kind == "json":
        return read_json(text) == want
    got = read_call(text)
    return got is not None and got[0] == want[0] and got[1].keys() == want[1].keys() and all(same(got[1][k], v) for k, v in want[1].items())


# ------------------------------------------------------------------------------------------ commands
def render(gaudium, model, ask, tools):
    if form := tekken.of(model):
        head, text, tail = form.turn(lambda t: tokenize(gaudium, model, t), ask, tools)
        return head + text + tail
    body = {"messages": [{"role": "user", "content": ask}], "chat_template_kwargs": {"enable_thinking": False, "current_date": DAY}} | ({"tools": tools} if tools else {})
    p = subprocess.run([gaudium, "--apply-template", model, "-"], input=json.dumps(body), capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"tasks: --apply-template exit {p.returncode}: {p.stderr[-400:]}")
    return tokenize(gaudium, model, p.stdout.removesuffix("\n"))


def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    args, tasks = [], all_tasks()
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda t: render(a.gaudium, a.model, t[1], t[3]), tasks))
    for i, (name, *_) in enumerate(tasks):
        path = os.path.join(os.path.abspath(a.out), name + ".ids")
        write_ids(path, ids[i])
        args += ["--also-prompt-ids-file" if i else "--prompt-ids-file", path]
    with open(os.path.join(a.out, "args"), "w") as f:
        f.write("\n".join(args) + "\n")
    print(f"{len(args) // 2} tasks")


def decode(gaudium, model, ids):
    """The text of a reply, for a Tekken model without its reasoning."""
    if form := tekken.of(model):
        ids = form.answer(ids)
        if not ids:
            return ""
    p = subprocess.run([gaudium, "--detokenize", model, ",".join(map(str, ids))], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"tasks: --detokenize exit {p.returncode}: {p.stderr[-300:]}")
    return p.stdout


def grade(a):
    tasks, first, out = all_tasks(), None, {}
    for log in a.logs:
        with open(log, encoding="utf-8", errors="replace") as f:
            streams = [[int(x) for x in m.split(",") if x.strip()] for m in TOKENS_RE.findall(f.read())]
        if len(streams) != len(tasks):
            raise SystemExit(f"tasks: {log} has {len(streams)} replies for {len(tasks)} tasks")
        with ThreadPoolExecutor(8) as pool:
            good = list(pool.map(lambda t, s: passed(*t[2], decode(a.gaudium, a.model, s)), tasks, streams))
        ok = {t[0]: g for t, g in zip(tasks, good)}
        first = first or ok
        kinds = {}
        for name, good in ok.items():
            k = kinds.setdefault(name.split("-")[0], [0, 0])
            k[0] += good
            k[1] += 1
        lost, gained = ([n for n in ok if first[n] == was and ok[n] != was] for was in (True, False))
        out[log] = {"passed": ok, "lost": lost, "gained": gained}
        print(f"{os.path.basename(log)}: {sum(ok.values())}/{len(ok)}  " + "  ".join(f"{k} {g}/{n}" for k, (g, n) in kinds.items())
              + (f"  lost {lost or 'nothing'}, gained {gained or 'nothing'}" if first is not ok else ""))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "grade"):
        c = s.add_parser(name)
        c.add_argument("--gaudium", required=True)
        c.add_argument("--model", required=True)
        if name == "prepare":
            c.add_argument("--out", required=True)
        else:
            c.add_argument("--json")
            c.add_argument("logs", nargs="+")
    a = p.parse_args()
    prepare(a) if a.cmd == "prepare" else grade(a)


if __name__ == "__main__":
    main()
