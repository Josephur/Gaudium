#!/usr/bin/env python3
"""Does a reply depend on how its rows were read? Checks a running server, bit for bit.

    block_exact.py --port 8090 [--model NAME] [--text FILE] [--at 0,w530,8100,32700] [--rows 160] [--drafted 400]
                   [--json OUT] [--against OUT_OF_ANOTHER_LOAD]

The reply of a request without a drafter is made one row per step. The prompt followed by the first
rows of that reply is then sent as a prompt of its own, so the same rows are read in prompt tiles.
The tokens that follow, and the log-probabilities of the 20 likeliest at each place, must equal
those of the reply exactly. The same is asked of a drafted reply (tokens only), of a prompt resumed
behind a kept one, and of two requests at once. Every prompt is cold unless it says otherwise.
`--against` takes what `--json` wrote on another load, say one with fewer lanes or other tiles, and
compares the undrafted replies.

`--at` names the lengths of the text in front of the reply (0: a short question). Take one just
below 32,768 for a model that reads part of its cache in place. `w530` asks for 530 tokens of two words
in turns: every row of a routed model then needs the same few experts. A reply may end before `--rows`: places
at or behind its end cannot be compared, are left out and counted in the output. Exits with 1 on any difference.
Standard library only. The server needs `--serve` with a Direct model.
"""
import argparse, json, sys, threading, time, urllib.error, urllib.request

CUTS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 63, 64, 65, 96, 100, 127, 128, 129)
AFTER = 24  # tokens compared behind a cut
QUESTION = "Write a Python function that merges two sorted lists, then explain how it works."
# Texts a drafter guesses well and badly, so that steps of every width end at every place of a group.
TOPICS = (
    "Write a Rust function that parses a list of key=value pairs, with tests.",
    "Give me a JSON array of ten made-up books with title, author, year and three tags each. Only JSON.",
    "Tell a short story about a lighthouse keeper who finds a letter in a bottle.",
    "A train leaves at 9:40 and travels 312 km at 78 km/h. When does it arrive? Show every step.",
    "Explain how a B-tree stays balanced when keys are inserted, with an example.",
    "Translate into German, French and Spanish: The harbour was quiet, and nobody had seen the ship.",
)
FILLER = "Entry {0}: the keeper of station {1} wrote down {2} ships, a wind from the {3} and {4} degrees.\n"


class Server:
    def __init__(self, port, model):
        self.base = f"http://127.0.0.1:{port}"
        self.model = model or json.load(urllib.request.urlopen(self.base + "/v1/models", timeout=30))["data"][0]["id"]

    def post(self, path, body):
        data = json.dumps({"model": self.model, **body}).encode()
        request = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(request, timeout=1200))
        except urllib.error.HTTPError as e:
            sys.exit(f"{path}: {e.code} {e.read()[:400]!r}")

    def ids(self, text):
        return self.post("/tokenize", {"content": text, "parse_special": True})["tokens"]

    def chat_ids(self, text):
        # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
        body = {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"current_date": "2026-12-24"}}
        return self.ids(self.post("/apply-template", body)["prompt"])

    def reply(self, prompt, n, drafted=False, keep=False):
        """Tokens, what their places scored (nothing for a drafted reply), the method and the timings."""
        body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "cache_prompt": keep, "gaudium_return_tokens": True}
        r = self.post("/v1/completions", body | ({} if drafted else {"gaudium_method": "0", "logprobs": 20}))
        scores = None if drafted else r["choices"][0]["logprobs"]
        return r["gaudium"]["tokens"], list(zip(scores["token_logprobs"], scores["top_logprobs"])) if scores else [], r["gaudium"], r["timings"]


def text_of(server, name, length):
    """`length` tokens of the text file, or of numbered lines when there is none."""
    if name:
        text = open(name, encoding="utf-8").read()
    else:
        winds = ("north", "east", "south", "west")
        text = "".join(FILLER.format(i, i * 7919 % 997, i * 31 % 53, winds[i * i % 4], i * 17 % 41) for i in range(length // 16))
    ids = server.ids(text[: 12 * length])
    if len(ids) < length:
        sys.exit(f"the text has {len(ids)} tokens, {length} are asked for")
    return ids[:length]


def together(jobs):
    out = [None] * len(jobs)
    threads = [threading.Thread(target=lambda i=i, job=job: out.__setitem__(i, job())) for i, job in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if None in out:
        sys.exit("a request failed")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--model", help="served name (default: the first one)")
    p.add_argument("--text", help="text for the long prompts (default: numbered lines)")
    p.add_argument("--at", default="0,w530,8100,32700", help="prompt lengths, 0: a short question, w530: 530 tokens of two words in turns")
    p.add_argument("--rows", type=int, default=160, help="rows of the reply that are read again")
    p.add_argument("--drafted", type=int, default=0, metavar="N", help="also replies of N tokens to six short questions, drafted and not")
    p.add_argument("--json", help="write every comparison and every undrafted reply here")
    p.add_argument("--against", help="such a file of another load: its undrafted replies must be the same")
    a = p.parse_args()
    server, report, replies, bad = Server(a.port, a.model), [], {}, 0
    other = json.load(open(a.against))["replies"] if a.against else {}
    if a.rows < CUTS[0] + AFTER:
        p.error("--rows is too small")
    server.reply(server.chat_ids("Say hello."), 8)

    def compare(kind, at, cut, want, got, asked):
        """`got` starts at token `cut` of `want`. It must be as long as `asked` and the end of `want` allow."""
        nonlocal bad
        n = min(asked, len(want[0]) - cut)
        tokens = got[0] == want[0][cut : cut + n]
        off = [i for i, (x, y) in enumerate(zip(want[1][cut : cut + n], got[1])) if x != y]
        far = max([abs(x[0] - y[0]) for x, y in zip(want[1][cut : cut + n], got[1]) if None not in (x[0], y[0])], default=0.0)
        # (a drafted reply has no scores, any other has one per token)
        scored = not (want[1] and got[1]) or len(got[1]) == len(want[1][cut : cut + n])
        same = n > 0 and tokens and scored and not off
        bad += not same
        report.append({"kind": kind, "prompt": at, "cut": cut, "same": same, "tokens": tokens, "first": off[0] if off else None, "largest": far})
        return same

    def across(name, reply):
        """Keeps an undrafted reply, and compares it with that of the other load."""
        replies[name] = json.loads(json.dumps(reply[:2]))
        if name in other:
            tell("another load", name, [compare("another load", name, 0, other[name], replies[name], len(other[name][0]))])

    def tell(kind, at, results, more=""):
        rows = [r for r in report if (r["kind"], r["prompt"]) == (kind, at)]
        worst = max((r["largest"] for r in rows), default=0.0)
        print(f"{'NOTHING COMPARED' if not results else 'SAME ' if all(results) else 'DIFFERENT'} {server.model}, prompt of {at}: {kind}: {len(results) - sum(results)} of "
              f"{len(results)} differ, largest log-probability difference {worst:.6f}{more}", flush=True)

    for asked in a.at.split(","):
        words, length = asked.startswith("w"), int(asked.removeprefix("w"))
        prompt = server.ids("one two " * length)[:length] if words else text_of(server, a.text, length) if length else server.chat_ids(QUESTION)
        at, began = len(prompt), time.time()
        want = server.reply(prompt, a.rows + AFTER)
        across(str(at), want)
        t = want[3]
        print(f"{server.model}, prompt of {at}: read at {t['prompt_per_second']:.0f} tok/s ({t['prompt_ms']:.0f} ms), one row per step at "
              f"{t['predicted_per_second']:.1f} tok/s ({t['predicted_ms'] / max(t['predicted_n'] - 1, 1):.2f} ms a step)", flush=True)
        # (a long prompt is read again for every cut, so it gets fewer)
        planned = [c for c in CUTS if c <= a.rows][:: 1 if at < 16_384 else 5]
        cuts, ends = [c for c in planned if c < len(want[0])], len(want[0])
        left = lambda some, all_: f" ({all_ - some} places left out, the reply ends after {ends} tokens)" if some < all_ else ""
        tell("tiles against one row per step", at, [compare("tiles against one row per step", at, c, want, server.reply(prompt + want[0][:c], AFTER), AFTER) for c in cuts],
             left(len(cuts), len(planned)))
        again = server.reply(prompt, a.rows + AFTER)
        tell("the same request again", at, [compare("the same request again", at, 0, want, again, a.rows + AFTER)])
        # (asking for log-probabilities would turn the drafter off, so only the tokens are compared)
        drafted = server.reply(prompt, a.rows + AFTER, drafted=True)
        if drafted[2]["method"] != "0":
            tell("drafted", at, [compare("drafted", at, 0, want, drafted, a.rows + AFTER)], f" ({drafted[2]['method']}, {drafted[3]['predicted_per_second']:.1f} tok/s)")
        kept, reused = [], []
        behind = [c for c in (37, 64, 101) if c <= a.rows]
        for c in behind:
            if c < ends:
                server.reply(prompt + want[0][: c - 30], 4, keep=True)
                got = server.reply(prompt + want[0][:c], AFTER, keep=True)
                kept.append(compare("behind a kept prompt", at, c, want, got, AFTER))
                reused.append(got[3].get("cache_n") or 0)
        tell("behind a kept prompt", at, kept, f" (positions reused: {', '.join(map(str, reused))}){left(len(kept), len(behind))}")
        second = min(33, ends - 1)
        pair = together([lambda: server.reply(prompt, a.rows + AFTER), lambda: server.reply(prompt + want[0][:second], AFTER)])
        tell("two at once", at, [compare("two at once", at, c, want, g, n) for c, g, n in zip((0, second), pair, (a.rows + AFTER, AFTER))])
        print(f"  {time.time() - began:.0f} s", flush=True)
    for topic in TOPICS if a.drafted else ():
        prompt = server.chat_ids(topic)
        want = server.reply(prompt, a.drafted)
        across(topic, want)
        drafted = server.reply(prompt, a.drafted, drafted=True)
        if drafted[2]["method"] == "0":
            continue  # (a load without a drafter)
        steps = drafted[3].get("launches") or a.drafted
        same = compare("drafted", topic, 0, (want[0], []), drafted, a.drafted)
        first = next((i for i, (x, y) in enumerate(zip(want[0], drafted[0])) if x != y), min(len(want[0]), len(drafted[0])))
        print(f"{'SAME ' if same else 'DIFFERENT'} {server.model}, drafted: {topic[:40]}...: {len(drafted[0])} tokens, {len(drafted[0]) / steps:.2f} a step"
              f"{'' if same else f', first difference at token {first}'}", flush=True)
    if a.json:
        json.dump({"comparisons": report, "replies": replies}, open(a.json, "w"))
    print(f"{len(report)} comparisons, {bad} differ", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
