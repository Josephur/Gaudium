#!/usr/bin/env python3
"""Quality suite: how far a precision variant (FP8 weights, FP8 K/V cache) moves from the BF16 reference (docs/quality.md).

    tools/quality/quality.py --models <dir> --kernels <dir> [--h6 <file>] [--gaudium <bin>] [--full] [--out <dir>]

Every variant of tools/quality/variants.json runs the same inputs at K = 0 (greedy, non-speculative), three engine
processes each, one after another:

  gen     the agreement prompt (its greedy stream) and the needle prompts (a passkey hidden in a long synthetic text,
          at a few context lengths; the answer must contain it)
  ppl     the committed texts (tools/quality/data/, one document) teacher-forced after a short prefix: perplexity and
          top-1 accuracy
  agree   the reference's greedy stream of the agreement prompt teacher-forced: top-1 agreement with the reference (the
          positions where the variant's own greedy choice differs) and its mean NLL (the reference scores its own stream,
          so the difference is how much less likely the variant finds the reference's tokens)

A config with "one_load" runs the three in one process per variant, at the needles' context. Its "framed" texts run in
the same process: each is teacher-forced as the model's reply to a request in its chat template, and scored on the
pooled perplexity ratio and on how often the variant's own greedy token is the reference's.

A variant's optional "gaudium" and "kernels" keys name the binary it runs and that build's kernels (default --gaudium and
--kernels), so two builds can be compared on the same inputs (e.g. main against a branch, same arguments). The first variant is the reference. The scores go to stdout as a Markdown table and to <out>/score.json; the exit status
is 1 when a variant is outside the bars of variants.json (perplexity ratio, agreement, every needle found) or a process
failed. Direct engines compile no Synapse recipes; pass --h6 <file> (or set GAUDIUM_H6) for the coefficient file,
or --dry-run to print the commands and leave --out as it is.

--long-needles <lengths> runs another check instead: one fresh prompt per context length (tokens, or max, max/2, max/4 of
the model's own limit) with a labelled passkey at each of --depths, all asked for at once. The final answer and the
reasoning before it are scored apart, label by label. Each length is an engine process of its own; <out>/long-needles.json
collects them over several calls.

--long-score <lengths> scores the variants after long prompts: the first tokens of --long-text are the prompt, and what is
scored is the text after them and then an exact quote from the middle of the prompt. The bars hold for each length by itself.
Without "one_load" that is a check of its own, an engine process per length. With it they join the variant's one process.

--long-rows <lengths> compares the full logits rows behind long prompts, on enough real text to tell a loss from chance:
--rows-tokens tokens of prose and of code at every length, one engine process per variant. The text is what the model is
asked to continue, in its own chat template (--rows-frame text: plain text behind the begin token), and what is scored is the
text that follows. The reference is checked first, also behind 1,000 tokens, and no variant is scored where it predicts a
text badly itself. Two rules: at most 2.5 nats a token, because a small model (Gemma 4 E4B) reads the default prose at 2.0 in
its template and at 3.1 without template and begin token; and at most 0.3 more than behind the 1,000 tokens, because more of
the same text should help a model, so a worse score means that the long prompt itself is not read. The report has the perplexity ratio, its standard error between the
prompts (tokens of one prompt err together), the KL and the share of equal top tokens, against the reference and for every
--rows-pairs <a>:<b> of two variants (tools/quality/rows.py). A ratio over the bar by less than chance explains is unsettled:
score more prompts. With "kl_mean_max" among the bars of the config, the one-sided 95 % bounds of both the NLL change and the
KL have to clear their bars. The rows need disk space for tokens x vocabulary x 2 bytes a variant, for two variants at a time
(more with --rows-pairs), and are removed unless --keep-rows
(only those of the run itself: rows that an earlier run kept in --out are refused, not replaced).

This opens the card: run it under the card lock of your site, with nothing else holding the device, by hand.
"""

import argparse
import datetime
import filecmp
import hashlib
import json
import math
import os
import random
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tekken  # noqa: E402

DATA = os.path.join(HERE, "data")
# The day every request names: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day.
DAY = "2026-12-24"

NLL_RE = re.compile(r"teacher-forced NLL: ([\d.]+) \| PPL: ([\d.]+) \((\d+) tokens, top-1 agree: ([\d.]+)%\)")
FORCED_RE = re.compile(r"teacher-forced (\d+) positions: (\d+) disagree with greedy K=0")
TOKENS_RE = re.compile(r"^TOKENS: \[(.*)\]$", re.M)
PREFILL_RE = re.compile(r"\[gaudium\] prefill: (\d+) tok in")
FORK_RE = re.compile(r"^FORK @(\d+): engine (\d+) ", re.M)
IDS_RE = re.compile(r"^ids=\[(.*)\]$", re.M)

GEN_RE = re.compile(r"\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| decode: (\d+) tok in [\d.]+ ms "
                    r"\(([\d.]+) tok/s, ([\d.]+) ms/step\) \| eos=(\w+)")
HBM_RE = re.compile(r"HBM plan by part: ([\d.]+) GiB")

PREFIX_TOKENS = 16
QUOTE_LEAD = "\n\nThe passage quoted above reads, word for word:\n\n"
QUOTE_DEPTH = 0.4       # where the quote of a long score starts, as a share of the prompt
CTX_RESERVE = 128       # positions the engine keeps free after the reply (core/budget.rs)
FRAME_TOKENS = 256      # room for the chat template and the tokenizer's joins between separately counted pieces
LABELS = "ALPHA BRAVO CHARLIE DELTA ECHO FOXTROT GOLF HOTEL INDIA JULIET KILO LIMA".split()

# ------------------------------------------------------------------------------------------ inputs
WORDS = ("amber basalt cedar delta ember fjord garnet harbor indigo juniper kestrel lagoon meadow nickel orchard pebble "
         "quarry russet sable tundra umber valley willow xenon yarrow zephyr").split()
VERBS = "counted carried painted measured traded sorted mended weighed planted gathered".split()
NOUNS = "barrels lanterns ropes baskets bells crates nets saddles kettles ladders".split()


def haystack_sentence(rng):
    # numbers everywhere, so the passkey is not the only number in the text (decoys)
    return (f"In the {rng.choice(WORDS)} district the {rng.choice(WORDS)} guild {rng.choice(VERBS)} "
            f"{rng.randint(2, 9999)} {rng.choice(NOUNS)} on day {rng.randint(1, 365)}.")


def needle_text(n_chars, depth, passkey, seed):
    """A synthetic text of about n_chars characters with the passkey sentence at `depth` (0..1) of it."""
    rng = random.Random(seed)
    parts, size = [], 0
    while size < n_chars:
        s = haystack_sentence(rng)
        parts.append(s)
        size += len(s) + 1
    at = int(len(parts) * depth)
    parts.insert(at, f"Remember this: the passkey is {passkey}. The passkey is {passkey}.")
    return " ".join(parts)


def needle_prompt(body):
    return ("Below is a long record of a market town. Somewhere in it is a passkey.\n\n" + body +
            "\n\nWhat is the passkey stated in the record above? Answer with the number only.")


def tokenize(gaudium, model_dir, text):
    p = subprocess.run([gaudium, "--tokenize", model_dir, text], capture_output=True, text=True, timeout=600)
    m = IDS_RE.search(p.stdout)
    if p.returncode != 0 or not m:
        raise SystemExit(f"quality: --tokenize failed ({p.returncode}): {p.stderr.strip()[-300:]}")
    ids = [int(x) for x in m.group(1).split(",") if x.strip()]
    form = tekken.of(model_dir)
    return form.check_data(ids) if form else ids


def text_start(gaudium, model_dir):
    """The tokens a text starts with: the begin token of a tokenizer that has one and does not say it adds none.
    `--tokenize` leaves it out, and a model trained with it does not read a text without it."""
    if form := tekken.of(model_dir):
        return [form.id("<s>")]
    try:
        with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
            tc = json.load(f)
    except FileNotFoundError:
        return []
    bos = tc.get("bos_token")
    bos = bos.get("content") if isinstance(bos, dict) else bos
    if not bos or tc.get("add_bos_token") is False:
        return []
    ids = tokenize(gaudium, model_dir, bos)
    if len(ids) != 1:
        raise SystemExit(f"quality: the begin token {bos!r} is {len(ids)} tokens")
    return ids


def render_text(gaudium, model_dir, ask):
    """A conversation of one user message in the checkpoint's template, up to where the reply starts, thinking off."""
    body = json.dumps({"messages": [{"role": "user", "content": ask}], "chat_template_kwargs": {"enable_thinking": False, "current_date": DAY}})
    p = subprocess.run([gaudium, "--apply-template", model_dir, "-"], input=body, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"quality: --apply-template exit {p.returncode}: {p.stderr[-400:]}")
    return p.stdout.removesuffix("\n")


def render_request(gaudium, model_dir, ask):
    """Its token ids."""
    if form := tekken.of(model_dir):
        head, text, tail = form.turn(lambda t: tokenize(gaudium, model_dir, t), ask)
        return head + text + tail
    return tokenize(gaudium, model_dir, render_text(gaudium, model_dir, ask))


def write_ids(path, ids):
    with open(path, "w") as f:
        f.write(",".join(str(i) for i in ids) + "\n")


def contains(seq, sub):
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1)) if sub else False


def read_config(path):
    """A variants file. Its framed texts may be a file beside it, which several models share."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if isinstance(cfg.get("framed"), str):
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), cfg["framed"]), encoding="utf-8") as f:
            cfg["framed"] = json.load(f)
    if "framed_bars" in cfg:    # this model's own bars for the shared texts
        cfg["framed"]["bars"] = cfg["framed_bars"]
    return cfg


def text_config(model_dir):
    """The text model's configuration: `config.json`, else the `params.json` of a Mistral checkpoint."""
    path = os.path.join(model_dir, "config.json")
    if not os.path.exists(path):
        path = os.path.join(model_dir, "params.json")
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    return c.get("text_config") or c


def position_limit(model_dir):
    """The most positions the model's configuration allows, None where it names no limit."""
    try:
        tc = text_config(model_dir)
    except FileNotFoundError:
        return None
    return tc.get("max_position_embeddings") or tc.get("model_max_length")


def context_for(need, limit):
    """The context to ask the engine for: `need` positions in steps of 4,096, never over the limit."""
    if limit and need > limit:
        raise SystemExit(f"quality: {need} positions are needed, prompt, reply and reserve together; the limit is {limit}")
    ctx = math.ceil(need / 4096) * 4096
    return min(ctx, limit) if limit else ctx


def long_length(spec, limit):
    """A context length: tokens, or `max` / `max/<n>` of the model's limit."""
    m = re.fullmatch(r"max(?:/(\d+))?", spec.strip())
    n = limit // int(m.group(1) or 1) if m else int(spec)
    if not 0 < n <= limit:
        raise SystemExit(f"quality: context length {spec} is outside 1..{limit}, the model's limit")
    return n


def counted_haystack(count, n_tokens, seed):
    """Haystack sentences of at most n_tokens tokens in all, as close as one count per piece gets, and their token count.
    `count(text)` is the model's tokenizer; it is called on pieces a command line can hold."""
    rng = random.Random(seed)
    piece = 1000
    per = count(" ".join(haystack_sentence(rng) for _ in range(piece))) / piece
    out, total = [], 0
    with ThreadPoolExecutor(8) as pool:
        while (room := int((n_tokens - total) / per)) > 0:
            pieces = [[haystack_sentence(rng) for _ in range(min(piece, room - i))] for i in range(0, room, piece)]
            for p, n in zip(pieces, pool.map(lambda p: count(" " + " ".join(p)), pieces)):
                if total + n > n_tokens:
                    p = p[:max(0, int((n_tokens - total) * len(p) / n) - 2)]
                    n = count(" " + " ".join(p)) if p else 0
                    if total + n > n_tokens:
                        return out, total
                    return out + p, total + n
                out += p
                total += n
    return out, total


def long_score_ids(ids, lead, prompt, positions):
    """(prompt, scored tokens, first quoted position): the text after the prompt, then a third of the positions quoted from
    QUOTE_DEPTH of it. A model that lost the far part of the prompt cannot quote it, but may still continue the text."""
    quote = positions // 3
    own = positions - quote - len(lead)
    if own <= 0 or int(prompt * QUOTE_DEPTH) + quote > prompt:
        raise SystemExit(f"quality: {positions} positions after {prompt} prompt tokens leave no room for text and quote")
    if len(ids) < prompt + own:
        raise SystemExit(f"quality: --long-text has {len(ids)} tokens, {prompt + own} are needed")
    at = int(prompt * QUOTE_DEPTH)
    return ids[:prompt], ids[prompt:prompt + own] + lead + ids[at:at + quote], own + len(lead)


def needle_sentence(label, key):
    return f"Remember this: the passkey labelled {label} is {key}."


def long_prompt(sentences, needles):
    parts, last = [], 0
    for n in needles:
        at = int(len(sentences) * n["depth"])
        parts += sentences[last:at] + [needle_sentence(n["label"], n["passkey"])]
        last = at
    parts += sentences[last:]
    labels = ", ".join(n["label"] for n in needles)
    return (f"Below is a long record of a market town. It contains {len(needles)} labelled passkeys.\n\n" + " ".join(parts) +
            f"\n\nWhat are the passkeys labelled {labels} in the record above? Answer with one line per label, "
            "in the form LABEL: number, and nothing else.")


def split_reply(text, marker, eos):
    """(reasoning, final answer) of a printed reply. A reply cut off before the marker has no final answer."""
    if marker in text:
        cut = text.rindex(marker)
        return text[:cut], text[cut + len(marker):]
    return ("", text) if eos else (text, "")


def label_found(text, label, key):
    """The last number given for `label` in `text` is its passkey."""
    got = re.findall(rf"\b{label}\b[^0-9A-Z]{{0,40}}(\d+)", text)
    return bool(got) and got[-1] == str(key)


# ------------------------------------------------------------------------------------------ runner
STOP_WAIT_S = 300   # how long an engine may take to drain and exit after SIGTERM


def stop_engine(proc):
    """SIGTERM, so the engine drains what it queued on the card before it exits (AGENTS.md section 8). False when it is
    still running after STOP_WAIT_S: it is left running, and the caller must start nothing else on the card."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            return False
    return True


class Suite:
    def __init__(self, a, cfg):
        self.a, self.cfg = a, cfg
        self.model_dir = os.path.join(a.models, cfg["model"])
        self.common = ["--model", self.model_dir]
        if a.h6:
            self.common += ["--h6", a.h6]
        if a.cache_dir:
            self.common += ["--cache-dir", a.cache_dir]
        # the context of the ppl and agree processes ("scoring_ctx" of the config, for an engine that needs more)
        self.short_ctx = str(cfg.get("scoring_ctx", 4096))
        # a model that always reasons first needs room for its answer behind that
        self.gen_tokens = a.gen_tokens or cfg.get("gen_tokens", 256)
        self.limit = a.max_context or position_limit(self.model_dir)
        self.inp = os.path.join(a.out, "inputs")
        os.makedirs(self.inp, exist_ok=True)

    def prepare(self):
        """Token-id files of the texts and the needle prompts (host only: the model's tokenizer, no card)."""
        a, cfg = self.a, self.cfg
        prep = {"texts": [], "needles": []}
        # the texts as one document (one engine process scores them all): each one's first ppl_tokens tokens
        ids, names = [], []
        for name in cfg["texts"]:
            with open(os.path.join(DATA, name), encoding="utf-8") as f:
                part = tokenize(a.gaudium, self.model_dir, f.read() + "\n\n")
            ids += part[:a.ppl_tokens]
            names.append(name)
        pre, rest = os.path.join(self.inp, "texts.prefix.ids"), os.path.join(self.inp, "texts.rest.ids")
        write_ids(pre, text_start(a.gaudium, self.model_dir) + ids[:PREFIX_TOKENS])
        write_ids(rest, ids[PREFIX_TOKENS:])
        prep["texts"].append({"name": "+".join(names), "prefix": pre, "rest": rest, "scored": len(ids) - PREFIX_TOKENS})
        prep["framed"] = [self.framed_text(t) for t in cfg.get("framed", {}).get("texts", [])]
        # the chars per token of this tokenizer on the haystack, measured on a sample
        sample = needle_text(20000, 0.5, 11111, 0)
        cpt = len(sample) / max(1, len(tokenize(a.gaudium, self.model_dir, sample)))
        lengths = cfg["needle_tokens_full"] if a.full else cfg["needle_tokens"]
        rng = random.Random(1234)
        for n in lengths:
            for depth in (0.1, 0.5, 0.9):
                key = rng.randint(10000, 99999)
                body = needle_text(int(n * cpt), depth, key, seed=n * 10 + int(depth * 10))
                path = os.path.join(self.inp, f"needle-{n}-{int(depth * 100)}.txt")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(needle_prompt(body))
                # the passkey as the tokenizer writes it after a space and alone (digits may be split either way)
                forms = [tokenize(a.gaudium, self.model_dir, s) for s in (str(key), f" {key}")]
                prep["needles"].append({"tokens": n, "depth": depth, "passkey": key, "path": path, "forms": forms})
        agree = os.path.join(self.inp, "agree.txt")
        with open(agree, "w", encoding="utf-8") as f:
            f.write(cfg["agreement_prompt"])
        prep["agree"] = agree
        prep["max_ctx"] = context_for(max(lengths) + FRAME_TOKENS + self.gen_tokens + CTX_RESERVE, self.limit)
        with open(os.path.join(self.inp, "prepared.json"), "w") as f:
            json.dump(prep, f, indent=1)
        return prep

    def framed_text(self, t):
        """A text as the reply to a request: the id files of the request and of the text's first tokens. An entry names
        a file and the request it answers, or the two id files."""
        if "ids" in t:
            ids = []
            for key in ("prompt_ids", "ids"):
                with open(t[key], encoding="utf-8") as f:
                    ids.append([int(x) for x in f.read().replace(",", " ").split()])
        else:
            path = os.path.join(DATA, t["file"].replace("{models}", self.a.models))
            with open(path, "rb") as f:
                raw = f.read()
            if t.get("sha256", (got := hashlib.sha256(raw).hexdigest())) != got:
                raise SystemExit(f"quality: {path} is not the text the config was written for (sha256 {got})")
            ids = [render_request(self.a.gaudium, self.model_dir, t["ask"]), tokenize(self.a.gaudium, self.model_dir, raw.decode("utf-8"))]
        reply = ids[1][:t["tokens"]]
        if len(reply) < t["tokens"]:
            raise SystemExit(f"quality: the framed text {t['name']} has {len(reply)} tokens, not {t['tokens']}")
        out = {"name": t["name"], "known": t.get("known", False), "scored": len(reply), "ids": reply}
        for part, v in (("prefix", ids[0]), ("rest", reply)):
            out[part] = os.path.join(self.inp, f"framed.{t['name']}.{part}.ids")
            write_ids(out[part], v)
        return out

    def run(self, cmd, name):
        log = os.path.join(self.a.out, name + ".log")
        print("  $ " + " ".join(shlex.quote(c.replace(self.a.out, self.a.shown_out)) for c in cmd), flush=True)
        if self.a.dry_run:
            return 0, ""
        t0 = time.monotonic()
        with open(log, "w", encoding="utf-8") as err, open(os.path.join(self.a.out, name + ".out"), "w", encoding="utf-8") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=err)
            try:
                rc = p.wait(timeout=self.a.timeout)
            except subprocess.TimeoutExpired:
                # never SIGKILL an engine that may have launches queued (AGENTS.md section 8): SIGTERM, wait for it
                rc = "timeout"
                if not stop_engine(p):
                    raise SystemExit(f"quality: {cmd[0]} (pid {p.pid}) did not exit {STOP_WAIT_S} s after SIGTERM; it is "
                                     "left running (stop it by hand, never with SIGKILL); stopping here")
            except BaseException:
                # cancelled (Ctrl-C, or SIGTERM to the suite): the engine drains and exits before the suite does
                print(f"quality: cancelled; stopping {cmd[0]} (pid {p.pid}) with SIGTERM and waiting for it", file=sys.stderr)
                if not stop_engine(p):
                    print(f"quality: pid {p.pid} did not exit {STOP_WAIT_S} s after SIGTERM; it is left running: stop it by "
                          "hand, never with SIGKILL", file=sys.stderr)
                raise
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        print(f"  exit {rc} after {time.monotonic() - t0:.0f} s", flush=True)
        return rc, text

    def engine(self, variant, extra):
        args = [x.replace("{models}", self.a.models) for x in variant["args"]]
        # a variant may name its own binary and kernels: two builds of the engine compared on the same inputs
        return [variant.get("gaudium", self.a.gaudium), "--generate", "--kernels", variant.get("kernels", self.a.kernels)] + self.common + args + extra + self.a.extra

    def long_needles(self, v, length, depths, reply, window):
        """One fresh prompt that fills `length` positions up to the reply reserve, with a passkey at every depth."""
        seed = length
        rng = random.Random(seed)
        keys = rng.sample(range(10000, 100000), len(depths))
        needles = [{"label": lab, "depth": d, "passkey": k} for lab, d, k in zip(LABELS, sorted(depths), keys)]
        count = lambda t: len(tokenize(self.a.gaudium, self.model_dir, t))  # noqa: E731
        fixed = count(long_prompt([], needles)) + FRAME_TOKENS
        room = length - reply - CTX_RESERVE - fixed
        if room <= 0:
            raise SystemExit(f"quality: {length} positions leave no room for a haystack beside {reply} reply tokens")
        sentences, total = counted_haystack(count, room, seed)
        path = os.path.join(self.inp, f"long-{length}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(long_prompt(sentences, needles))
        name = f"{v['name']}-long-{length}"
        rc, log = self.run(self.engine(v, ["--chat", "--verbose", "--max-new", str(reply), "--max-ctx", str(length),
                                           "--prompt-file", path]), name)
        res = {"variant": v["name"], "context": length, "reply_reserve": reply, "haystack_tokens": total, "exit": rc,
               "needles": needles}
        if self.a.dry_run:
            return res
        # the suite's largest child: the engine, with the checkpoint pages it mapped
        res["host_peak_rss_gib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        if m := HBM_RE.search(log):
            res["hbm_plan_gib"] = float(m.group(1))
        m = GEN_RE.search(log)
        eos = bool(m) and m.group(7) == "true"
        if m:
            res.update(input_tokens=int(m.group(1)), prefill_s=float(m.group(2)) / 1e3, prefill_tok_s=float(m.group(3)),
                       reply_tokens=int(m.group(4)) + 1, decode_tok_s=float(m.group(5)), decode_ms_step=float(m.group(6)),
                       finished=eos)
        with open(os.path.join(self.a.out, name + ".out"), encoding="utf-8", errors="replace") as f:
            reasoning, final = split_reply(f.read(), self.cfg.get("final_marker", "</think>"), eos)
        for n in needles:
            # by the share of the haystack after the needle: is it inside the last sliding window?
            n["tokens_from_end"] = int(total * (1 - n["depth"]))
            n["in_last_window"] = bool(window) and n["tokens_from_end"] < window
            n["final"] = label_found(final, n["label"], n["passkey"])
            n["reasoning"] = str(n["passkey"]) in reasoning
        return res

    def found(self, needle, reply):
        """The passkey stands in the reply. One that a Tekken model only names in its reasoning does not count."""
        form = tekken.of(self.model_dir)
        return any(contains(form.answer(reply) if form else reply, f) for f in needle["forms"])

    def one_load(self, v, prep, ref_stream):
        """The three parts in one engine process: the free prompts, then the agreement prompt and the texts forced."""
        res = {"variant": v["name"], "failures": [], "ppl": []}
        needles, long = prep["needles"], prep.get("long", [])
        texts = prep["texts"] + prep["framed"] + long
        ref = "@0"      # the reference scores the stream it has just written
        if ref_stream is not None:
            ref = os.path.join(self.inp, "reference-stream.ids")
            write_ids(ref, ref_stream)
        cmd = ["--chat", "--no-think", "--max-new", str(self.gen_tokens), "--dump-tokens", "--max-ctx", str(prep["max_ctx"]),
               "--prompt-file", prep["agree"]] + [x for t in texts for x in ("--also-prompt-ids-file", t["prefix"])]
        cmd += [x for f in [n["path"] for n in needles] + [prep["agree"]] for x in ("--also-prompt-file", f)]
        # the engine's order of requests: the first, the token-ID ones, the text ones
        cmd += [x for f in ["-"] + [t["rest"] for t in texts] + ["-"] * len(needles) + [ref] for x in ("--force-tokens-file", f)]
        rc, log = self.run(self.engine(v, cmd), f"{v['name']}-all")
        if self.a.dry_run:
            return res
        streams = [[int(x) for x in m.split(",") if x.strip()] for m in TOKENS_RE.findall(log)]
        # the engine's own greedy tokens where they are not the forced ones, forced request by forced request
        forks = [{int(at): int(tok) for at, tok in FORK_RE.findall(part)} for part in re.split(FORCED_RE.pattern, log)[3::3]]
        forced = [(int(n), int(d)) for n, d in FORCED_RE.findall(log)]
        nll = [(float(a), float(b), int(n), float(t)) for a, b, n, t in NLL_RE.findall(log)]
        want = [t["scored"] for t in texts] + [len(ref_stream if ref_stream is not None else streams[0] if streams else [])]
        if rc != 0 or len(streams) != 1 + len(needles) + len(want) or [f[0] for f in forced] != want or [n[2] for n in nll] != want:
            # a score counts only from a complete run
            res["failures"].append(f"exit {rc}, {len(streams)} streams, {[n[2] for n in nll]} of {want} tokens scored")
            return res
        res["stream"] = streams[0]
        res["needles"] = [{"tokens": n["tokens"], "depth": n["depth"], "found": self.found(n, s)}
                          for n, s in zip(needles, streams[1 + len(texts):])]
        res["agree"] = {"positions": want[-1], "disagree": forced[-1][1], "agreement": 1 - forced[-1][1] / max(1, want[-1]), "nll": nll[-1][0]}
        res["ppl"] = [{"text": t["name"], "nll": a, "ppl": b, "tokens": n, "top1": top / 100}
                      for t, (a, b, n, top) in zip(prep["texts"], nll)]
        first = len(prep["texts"])
        res["framed"] = [{"text": t["name"], "known": t["known"], "nll": n[0], "tokens": n[2], "forks": f}
                         for t, n, f in zip(prep["framed"], nll[first:], forks[first:])]
        first += len(prep["framed"])
        res["ppl"] += [self.long_part(x, n, f) for x, n, f in zip(long, nll[first:], forks[first:])]
        return res

    def long_text(self, need):
        """The first `need` tokens of --long-text or a few more, counted in pieces a command line can hold."""
        with open(self.a.long_text, encoding="utf-8") as f:
            text = f.read()
        ids, at = [], 0
        while at < len(text) and len(ids) < need:
            end = text.rfind("\n", at, at + 30000) + 1 or at + 30000
            ids += tokenize(self.a.gaudium, self.model_dir, text[at:end])
            at = end
        return ids

    def long_inputs(self):
        """The prompts of --long-score and the tokens forced after each."""
        lengths = sorted(int(x) for x in self.a.long_score.split(","))
        lead = tokenize(self.a.gaudium, self.model_dir, QUOTE_LEAD)
        ids = self.long_text(lengths[-1] + self.a.long_positions)
        inputs = []
        for n in lengths:
            prefix, forced, quote_at = long_score_ids(ids, lead, n, self.a.long_positions)
            paths = [os.path.join(self.inp, f"long-score-{n}.{part}.ids") for part in ("prefix", "rest")]
            for path, part in zip(paths, (prefix, forced)):
                write_ids(path, part)
            inputs.append({"prompt": n, "prefix": paths[0], "rest": paths[1], "forced": forced, "scored": len(forced), "quote_at": quote_at,
                           "max_ctx": context_for(n + len(forced) + CTX_RESERVE, self.limit)})
        return inputs

    def long_part(self, x, nll, forks):
        """The score of long prompt `x`: `nll` is (NLL, perplexity, tokens, top-1 %)."""
        want, at = x["scored"], x["quote_at"]
        return {"text": f"{x['prompt']} tokens", "nll": nll[0], "ppl": nll[1], "tokens": want, "top1": nll[3] / 100,
                "quote": sum(i not in forks for i in range(at, want)) / (want - at),
                "choices": [forks.get(i, tok) for i, tok in enumerate(x["forced"])]}

    def long_score(self, v, inputs):
        """`v` after each long prompt of `inputs`: one read of the prompt gives the NLL and every greedy choice."""
        res = {"variant": v["name"], "failures": [], "ppl": []}
        for x in inputs:
            name = f"{x['prompt']} tokens"
            rc, log = self.run(self.engine(v, ["--prompt-ids-file", x["prefix"], "--force-tokens-file", x["rest"], "--max-new",
                                               str(len(x["forced"])), "--no-eos", "--max-ctx", str(x["max_ctx"])]),
                               f"{v['name']}-long-score-{x['prompt']}")
            m, f = NLL_RE.search(log), FORCED_RE.search(log)
            forks = {int(at): int(tok) for at, tok in FORK_RE.findall(log)}
            want = len(x["forced"])
            if self.a.dry_run:
                continue
            if not (m and f and rc == 0 and int(m.group(3)) == int(f.group(1)) == want and len(forks) == int(f.group(2))):
                res["failures"].append(f"long score {name}: exit {rc}, no complete score of {want} positions")
                continue
            res["ppl"].append(self.long_part(x, (float(m.group(1)), float(m.group(2)), want, float(m.group(4))), forks))
        return res

    def variant(self, v, prep, ref_stream):
        if self.cfg.get("one_load"):
            return self.one_load(v, prep, ref_stream)
        res = {"variant": v["name"], "failures": []}
        # gen: the agreement prompt, then every needle prompt
        gen = ["--chat", "--no-think", "--max-new", str(self.gen_tokens), "--dump-tokens", "--max-ctx", str(prep["max_ctx"]),
               "--prompt-file", prep["agree"]] + [x for n in prep["needles"] for x in ("--also-prompt-file", n["path"])]
        rc, log = self.run(self.engine(v, gen), f"{v['name']}-gen")
        streams = [[int(x) for x in m.split(",") if x.strip()] for m in TOKENS_RE.findall(log)]
        if rc != 0 or (not self.a.dry_run and len(streams) != 1 + len(prep["needles"])):
            res["failures"].append(f"gen: exit {rc}, {len(streams)} streams for {1 + len(prep['needles'])} prompts")
        if streams:
            res["stream"] = streams[0]
            res["needles"] = []
            for n, s in zip(prep["needles"], streams[1:]):
                res["needles"].append({"tokens": n["tokens"], "depth": n["depth"], "found": self.found(n, s)})
        # ppl: each text teacher-forced after its prefix
        res["ppl"] = []
        for t in prep["texts"]:
            rc, log = self.run(self.engine(v, ["--prompt-ids-file", t["prefix"], "--force-tokens-file", t["rest"],
                                               "--max-new", str(t["scored"]), "--no-eos", "--max-ctx", self.short_ctx]),
                               f"{v['name']}-ppl")
            m = NLL_RE.search(log)
            if self.a.dry_run:
                pass
            elif m and rc == 0 and int(m.group(3)) == t["scored"]:
                res["ppl"].append({"text": t["name"], "nll": float(m.group(1)), "ppl": float(m.group(2)), "tokens": int(m.group(3)),
                                   "top1": float(m.group(4)) / 100})
            else:
                # a score counts only from a complete run: a timed-out or failed one may report an easy prefix
                res["failures"].append(f"ppl {t['name']}: exit {rc}, "
                                       + (f"{m.group(3)} of {t['scored']} tokens scored" if m else "no NLL line"))
        # agree: the reference's greedy stream teacher-forced (the reference scores its own stream too)
        stream = ref_stream if ref_stream is not None else res.get("stream")
        if stream or self.a.dry_run:
            path = os.path.join(self.inp, "reference-stream.ids")
            write_ids(path, stream or [0])
            rc, log = self.run(self.engine(v, ["--chat", "--no-think", "--prompt-file", prep["agree"], "--force-tokens-file", path,
                                               "--max-new", str(len(stream or [0])), "--no-eos", "--max-ctx", self.short_ctx]),
                               f"{v['name']}-agree")
            m, f = NLL_RE.search(log), FORCED_RE.search(log)
            want = len(stream or [0])
            if self.a.dry_run:
                pass
            elif m and f and rc == 0 and int(f.group(1)) == want and int(m.group(3)) == want:
                res["agree"] = {"positions": int(f.group(1)), "disagree": int(f.group(2)),
                                "agreement": 1 - int(f.group(2)) / max(1, int(f.group(1))), "nll": float(m.group(1))}
            else:
                res["failures"].append(f"agree: exit {rc}, " + (f"{f.group(1)} of {want} positions forced, {m.group(3)} scored"
                                                                if m and f else "no teacher-forced report"))
        return res


def framed_scores(ref, r, bars):
    """The framed texts of a variant against the reference's: a row's cells, and what misses `bars`. Texts a variant was
    scored on before ("known") are reported one by one and stay out of the pooled numbers."""
    row, fails, pool = {}, [], [0, 0.0, 0]
    for p, q in zip(ref["framed"], r["framed"]):
        n = p["tokens"]
        # each side's greedy token is the forced one except at its forks
        same = n - sum(p["forks"].get(i) != q["forks"].get(i) for i in p["forks"].keys() | q["forks"].keys())
        name = p["text"] + (" (known)" if p["known"] else "")
        row[f"framed ratio {name}"], row[f"same greedy token {name}"] = math.exp(q["nll"] - p["nll"]), same / n
        if not p["known"]:
            pool = [pool[0] + n, pool[1] + n * (q["nll"] - p["nll"]), pool[2] + same]
    if pool[0]:
        ratio, agree = math.exp(pool[1] / pool[0]), pool[2] / pool[0]
        row["framed ratio, pooled"], row["same greedy token, pooled"] = ratio, agree
        if ratio > bars["ppl_ratio_max"]:
            fails.append(f"pooled perplexity of the framed texts is {ratio:.4f} x the reference's (bar {bars['ppl_ratio_max']})")
        if agree < bars["agreement_min"]:
            fails.append(f"the reference's greedy token on {agree:.3f} of the framed positions (bar {bars['agreement_min']})")
    return row, fails


def score(results, bars, framed_bars=None):
    ref = results[0]
    rows, bad = [], []
    ref_ppl = {p["text"]: p for p in ref.get("ppl", [])}
    for r in results:
        row = {"variant": r["variant"], "failures": list(r["failures"])}
        for p in r.get("ppl", []):
            base = ref_ppl.get(p["text"])
            row[f"ppl {p['text']}"] = p["ppl"]
            row[f"top1 {p['text']}"] = p["top1"]
            if "quote" in p:
                row[f"quote {p['text']}"] = p["quote"]
            if "choices" in p and base and r is not ref:
                same = sum(x == y for x, y in zip(p["choices"], base["choices"])) / len(base["choices"])
                row[f"agreement {p['text']}"] = same
                if same < bars["agreement_min"]:
                    row["failures"].append(f"top-1 agreement after {p['text']} is {same:.3f} < {bars['agreement_min']}")
            elif "choices" in p and r is not ref:
                row["failures"].append(f"no reference to compare {p['text']} with")
            if base and r is not ref:
                ratio = p["ppl"] / base["ppl"]
                row[f"ppl ratio {p['text']}"] = ratio
                if ratio > bars["ppl_ratio_max"]:
                    row["failures"].append(f"perplexity of {p['text']} is {ratio:.4f} x the reference's (bar {bars['ppl_ratio_max']})")
        if r.get("agree"):
            row["agreement"] = r["agree"]["agreement"]
            row["nll on the reference stream"] = r["agree"]["nll"]
            if ref.get("agree"):
                row["nll delta"] = r["agree"]["nll"] - ref["agree"]["nll"]
            if r is not ref and r["agree"]["agreement"] < bars["agreement_min"]:
                row["failures"].append(f"top-1 agreement {r['agree']['agreement']:.3f} < {bars['agreement_min']}")
        if r is not ref and ref.get("framed") and r.get("framed"):
            cells, fails = framed_scores(ref, r, framed_bars)
            row.update(cells)
            row["failures"] += fails
        if r.get("needles") is not None:
            found = sum(n["found"] for n in r["needles"])
            row["needles"] = f"{found}/{len(r['needles'])}"
            if bars.get("needles_all") and found < len(r["needles"]):
                miss = [f"{n['tokens']}@{int(n['depth'] * 100)}%" for n in r["needles"] if not n["found"]]
                row["failures"].append("needles missed: " + ", ".join(miss))
        if row["failures"]:
            bad.append(r["variant"])
        rows.append(row)
    return rows, bad


def table(rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in ("variant", "failures") and k not in cols:
                cols.append(k)
    out = ["| variant | " + " | ".join(cols) + " | verdict |", "|---|" + "---:|" * len(cols) + "---|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("–" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        out.append(f"| {r['variant']} | " + " | ".join(cells) + " | " + ("pass" if not r["failures"] else "FAIL") + " |")
    return "\n".join(out)


def long_table(results):
    depths = sorted({n["depth"] for r in results for n in r["needles"]})
    cols = ["variant", "context", "input", "reply (reserve)", "finished", "final", "reasoning"] + [f"{d * 100:g}%" for d in depths] + [
        "prefill s", "prefill tok/s", "decode tok/s", "HBM GiB", "host RSS GiB"]
    out = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
    show = lambda x, f="{}": "–" if x is None else f.format(x)  # noqa: E731
    for r in results:
        ns = {n["depth"]: n for n in r["needles"]}
        cells = [r["variant"], r["context"], show(r.get("input_tokens")), f"{show(r.get('reply_tokens'))} ({r['reply_reserve']})",
                 show(r.get("finished"))]
        cells += [f"{sum(bool(n.get(k)) for n in ns.values())}/{len(ns)}" for k in ("final", "reasoning")]
        # per depth: found in the final answer / in the reasoning; * inside the last sliding window
        for d in depths:
            n = ns.get(d)
            cells.append("–" if n is None else "/".join("yes" if n.get(k) else "no" for k in ("final", "reasoning"))
                         + ("*" if n.get("in_last_window") else ""))
        cells += [show(r.get("prefill_s"), "{:.1f}"), show(r.get("prefill_tok_s"), "{:.1f}"), show(r.get("decode_tok_s"), "{:.2f}"),
                  show(r.get("hbm_plan_gib"), "{:.2f}"), show(r.get("host_peak_rss_gib"), "{:.1f}")]
        out.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(out)


def run_long(a, cfg, variants):
    suite = Suite(a, cfg)
    tc = text_config(suite.model_dir)
    limit = a.max_context or tc["max_position_embeddings"]
    depths = [float(d) / 100 for d in a.depths.split(",")]
    if len(depths) > len(LABELS) or any(not 0 <= d <= 1 for d in depths):
        raise SystemExit(f"quality: --depths takes up to {len(LABELS)} percentages")
    store = os.path.join(a.out, "long-needles.json")
    results = []
    if os.path.exists(store):
        with open(store) as f:
            results = json.load(f)
    ok = True
    for length in sorted(long_length(x, limit) for x in a.long_needles.split(",")):
        for v in variants:
            print(f"\n== {v['name']}, {length} positions (model limit {limit})", flush=True)
            r = suite.long_needles(v, length, depths, a.reply_tokens, tc.get("sliding_window") or 0)
            ok &= r["exit"] == 0 and (a.dry_run or all(n["final"] for n in r["needles"]))
            if a.dry_run:
                continue
            results = [x for x in results if (x["variant"], x["context"]) != (v["name"], length)] + [r]
            results.sort(key=lambda x: (x["context"], x["variant"]))
            with open(store, "w") as f:
                json.dump(results, f, indent=1)
            print("\n" + long_table(results), flush=True)
    return 0 if ok else 1


def run_long_score(a, cfg, variants):
    suite = Suite(a, cfg)
    inputs = suite.long_inputs()
    results = []
    for v in variants:
        print(f"\n== {v['name']}", flush=True)
        results.append(suite.long_score(v, inputs))
    if a.dry_run:
        return 1 if any(r["failures"] for r in results) else 0
    rows, bad = score(results, cfg["bars"])
    with open(os.path.join(a.out, "long-score.json"), "w") as f:
        json.dump({"results": results, "rows": rows}, f, indent=1)
    print("\n" + table(rows))
    for row in rows:
        for why in row["failures"]:
            print(f"FAIL {row['variant']}: {why}")
    return 1 if bad else 0


def without_repeats(text, least=60):
    """`text` without the paragraphs of `least` characters or more that stood in it before: a model copies those from its
    prompt, whatever its arithmetic."""
    seen, out = set(), []
    for p in re.split(r"\n\s*\n", text):
        key = " ".join(p.split())
        if len(key) < least or key not in seen:
            out.append(p)
        seen.add(key)
    return "\n\n".join(out)


def real_texts(spec):
    """Name -> text: `spec` is name=file,..., or empty for what comes with this Python: its language
    reference and the descriptions in its modules, and the sources of its larger packages."""
    if spec:
        out = {}
        for item in spec.split(","):
            name, _, path = item.partition("=")
            with open(path, encoding="utf-8") as f:
                out[name] = f.read()
        return out
    import ast
    import pydoc_data.topics as docs
    lib = os.path.dirname(os.__file__)
    code, prose = [], [docs.topics[k] for k in sorted(docs.topics)]
    for package in ("asyncio", "email", "unittest", "http", "logging", "multiprocessing", "concurrent"):
        for at, dirs, files in sorted(os.walk(os.path.join(lib, package))):
            dirs[:] = [d for d in dirs if d not in ("test", "tests", "__pycache__")]
            for name in sorted(f for f in files if f.endswith(".py")):
                with open(os.path.join(at, name), encoding="utf-8") as f:
                    code.append(f.read())
    for name in sorted(f for f in os.listdir(lib) if f.endswith(".py")):
        with open(os.path.join(lib, name), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        told = (ast.get_docstring(n) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)))
        prose += [x for x in told if x and len(x) > 200]
    return {"prose": "\n\n".join(prose), "code": "\n\n".join(code)}


ROWS_NEAR = 1000        # the short prompt that shows how well the reference knows a text
# Nats a token: more is no text the reference can follow. Gemma 4 E4B, a small model, reads the default prose at 2.0 behind a
# short prompt in its template and at 3.1 without template and begin token; 31B without them was at 2.9 to 3.5.
ROWS_MOST_NLL = 2.5
ROWS_WORSE = 0.3        # nats a token a longer prompt of the same text may cost the reference
ROWS_PROMPTS = 8        # fewer prompts of a text and length say nothing about their spread
ROWS_ASK = "Continue the text below exactly where it stops. Reply with nothing but the text that follows.\n\n"


def rows_frame(a, model_dir):
    """The tokens before and after the text of a prompt."""
    if a.rows_frame == "bare":
        return [], []
    if a.rows_frame == "text":
        return text_start(a.gaudium, model_dir), []
    if form := tekken.of(model_dir):
        head, ask, tail = form.turn(lambda t: tokenize(a.gaudium, model_dir, t), ROWS_ASK)
        return head + ask, tail
    mark = "@@THE-TEXT-GOES-HERE@@"
    text = render_text(a.gaudium, model_dir, ROWS_ASK + mark)
    if text.count(mark) != 1:
        raise SystemExit("quality: the chat template does not hold the user message once; use --rows-frame text")
    return tuple(tokenize(a.gaudium, model_dir, x) if x else [] for x in text.split(mark))


def rows_unfit(nll):
    """Why the reference's own NLL, (text, prompt length) -> nats a token, rules the comparison out: one line a case."""
    out = []
    for (name, n), x in sorted(nll.items()):
        near = nll[name, min(m for t, m in nll if t == name)]
        if not x <= ROWS_MOST_NLL:
            out.append(f"{name} behind {n} tokens: {x:.2f} nats a token, over {ROWS_MOST_NLL}")
        elif x > near + ROWS_WORSE:
            out.append(f"{name} behind {n} tokens: {x:.2f} nats a token, {x - near:.2f} worse than behind a short prompt")
    return out


def rows_windows(have, length, tokens, window):
    """Where the stretches of one text begin, (start, scored) each: prompts of `length` tokens spread over a text of `have`
    tokens so that no token is scored twice, `tokens` in all and at most `window` behind one prompt."""
    count = -(-tokens // window)
    if count < ROWS_PROMPTS:
        raise SystemExit(f"quality: --rows-tokens {tokens} in windows of {window} are {count} prompts a text and length; {ROWS_PROMPTS} are the least")
    last = have - length - window
    if last < (count - 1) * window:
        raise SystemExit(f"quality: {have} tokens of text hold no {count} stretches of {window} behind {length}; name longer files with --rows-texts")
    return [(i * last // max(count - 1, 1), min(window, tokens - i * window)) for i in range(count)]


def rows_bounded(s, ppl_bar, kl_bar):
    """The verdict of a config with a KL bar: both means have to clear their bars with the one-sided 95 % bound between
    prompts, and one that is over its bar with that bound fails."""
    free = s["blocks"] - 1
    t = 1.645 + 1.52 / free + 1.7 / free ** 2      # Student's t, from 4 blocks on
    parts = [("delta NLL", s["delta_nll"], t * s["delta_nll_stderr"], math.log(ppl_bar)), ("KL", s["kl_mean"], t * s["kl_stderr"], kl_bar)]
    told = "; ".join(f"{name} {mean:+.4f}, 95 % bound {mean + off:+.4f}, bar {bar:.4f}" for name, mean, off, bar in parts)
    if any(mean - off > bar for _, mean, off, bar in parts):
        return "FAIL", told
    return "pass" if all(mean + off <= bar for _, mean, off, bar in parts) else "unsettled (score more prompts)", told


def rows_mismatch(printed, stored, counts):
    """Why the stored rows are not those the engine scored, or None. `printed`: its NLL lines, a prompt each, which it takes
    from its own rows; `stored`: the same from the file. Rounding FP32 rows to BF16 moves a token by a tenth of a nat or less."""
    if [int(n) for _, _, n, _ in printed] != counts:
        return f"the engine reports {[int(n) for _, _, n, _ in printed]} scored tokens, {counts} were asked for"
    for i, ((nll, *_), mine, n) in enumerate(zip(printed, stored, counts)):
        if not abs(float(nll) - mine) <= 0.01 + 0.3 / n ** 0.5:
            return f"prompt {i}: {float(nll):.4f} nats a token from the engine, {mine:.4f} from its stored rows"
    return None


def rows_verdict(s, bar):
    """`s` is a summary of rows.py: over the bar only by what chance explains is neither a pass nor a failure."""
    if s["ppl_ratio"] <= bar:
        return "pass"
    free = s["blocks"] - 1
    chance = (1.96 + 2.37 / free + 2.8 / free ** 2) * s["delta_nll_stderr"]     # Student's t, 95 %, from 4 blocks on
    if s["delta_nll"] - chance > math.log(bar):
        return "FAIL"
    # the error falls with the root of the tokens
    need = (chance / max(s["delta_nll"] - math.log(bar), 1e-4)) ** 2 * s["positions"]
    return f"unsettled (about {need:,.0f} tokens would tell)" if need < 1e6 else "unsettled (at the bar)"


def run_long_rows(a, cfg, variants):
    import rows
    suite, bar, kl_bar = Suite(a, cfg), cfg["bars"]["ppl_ratio_max"], cfg["bars"].get("kl_mean_max")
    lengths = sorted({int(x) for x in a.long_rows.split(",")} | {ROWS_NEAR})
    head, tail = rows_frame(a, suite.model_dir)
    pairs = [tuple(p.split(":")) for p in a.rows_pairs.split(",")] if a.rows_pairs else []
    names = [v["name"] for v in variants]
    if len(set(names)) != len(names):
        raise SystemExit("quality: --long-rows needs distinct variant names for its row files")
    for i, v in enumerate(variants):
        if "repeat_of" in v and (i != 1 or v["repeat_of"] != names[0]):
            raise SystemExit(f"quality: put {v['name']} immediately after its reference {v['repeat_of']} at the start of --variants")
    if any(len(p) != 2 or not set(p) <= set(names) for p in pairs):
        raise SystemExit(f"quality: --rows-pairs takes <variant>:<variant> of {names}")
    parts = []
    for name, text in real_texts(a.rows_texts).items():
        text = without_repeats(text)
        # (a token is seldom longer than eight characters: the text ends before the windows would)
        ids, at, most = [], 0, 3 * (lengths[-1] + a.rows_tokens + a.rows_window)
        while at < len(text) and len(ids) < most:
            ids, at = ids + tokenize(a.gaudium, suite.model_dir, text[at:at + 60000]), at + 60000
        print(f"quality: {name}: {len(ids)} tokens, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}")
        for n in lengths:
            for i, (start, scored) in enumerate(rows_windows(len(ids), n, a.rows_tokens, a.rows_window)):
                part = {"name": f"{name}-{n}", "text": name, "length": n, "forced": ids[start + n:start + n + scored]}
                for key, v in (("prefix", head + ids[start:start + n] + tail), ("rest", part["forced"])):
                    part[key] = os.path.join(suite.inp, f"rows-{name}-{n}-{i}.{key}.ids")
                    write_ids(part[key], v)
                parts.append(part)
    forced = [t for p in parts for t in p["forced"]]
    prompt = [i for i, p in enumerate(parts) for _ in p["forced"]]
    counts = [len(p["forced"]) for p in parts]
    tc = text_config(suite.model_dir)
    vocab = tc["vocab_size"]
    # the reference's rows and those of --rows-pairs stay to the end, any other variant's go once they are compared
    stay = set(names) if a.keep_rows else {names[0]} | {n for p in pairs for n in p}
    files = len(stay) + any(n not in stay for n in names)
    need, free = files * len(forced) * vocab * 2, shutil.disk_usage(a.out).free
    print(f"quality: {len(forced)} tokens behind {len(parts)} prompts, {len(variants)} variant(s); rows of {need / 2**30:.1f} GiB, {files} file(s) at a time")
    if need > 0.8 * free and not a.dry_run:
        raise SystemExit(f"quality: the rows need {need / 2**30:.0f} GiB; {free / 2**30:.0f} GiB are free in {a.out}")
    ctx = context_for(len(head) + lengths[-1] + len(tail) + a.rows_window + CTX_RESERVE, suite.limit)
    cmd = [x for i, p in enumerate(parts) for x in ("--also-prompt-ids-file" if i else "--prompt-ids-file", p["prefix"])]
    cmd += [x for p in parts for x in ("--force-tokens-file", p["rest"])] + ["--max-new", str(a.rows_window), "--max-ctx", str(ctx)]
    path = {n: os.path.join(a.out, n + ".rows") for n in names}
    out, bad, failed, made = {}, False, set(), []
    if not a.dry_run and (old := sorted(filter(os.path.exists, path.values()))):
        raise SystemExit(f"quality: the rows of an earlier run are in the way: {', '.join(old)}; take another --out, or remove them")

    def by_prompt(nll):
        return [float(x) for x in rows.np.bincount(prompt, weights=nll) / rows.np.bincount(prompt)]

    def untrue(name, printed, stored):
        """The rows of a variant count only if they give the NLL that the engine took from its own rows."""
        why = rows_mismatch(printed, stored, counts)
        if why:
            print(f"FAIL {name}: {why}")
            failed.add(name)
        else:
            out.setdefault("largest_nll_gap_of_stored_rows", {})[name] = max(abs(float(p[0]) - x) for p, x in zip(printed, stored))
        return why

    def told(one, other, printed=None):
        r = rows.compare(rows.rows(path[one], wide), rows.rows(path[other], wide), forced)
        if printed is not None and untrue(other, printed, by_prompt(r["nll_b"])):
            return {}
        at = rows.np.array(prompt)
        cut = lambda of: rows.summary({k: v[of[at]] for k, v in r.items()}, 0.25, at[of[at]])
        groups = {}
        for key in ("name", "text"):
            for p in parts:
                groups.setdefault(p[key], rows.np.array([q[key] == p[key] for q in parts]))
        got = {n: cut(of) for n, of in (groups | {"all": rows.np.ones(len(parts), bool)}).items()}
        out[f"{one}:{other}"] = got
        print(f"\n{other} against {one}\n\n" + rows.table(got), flush=True)
        return got

    try:
        for v in variants:
            print(f"\n== {v['name']}", flush=True)
            made.append(path[v["name"]])
            rc, log = suite.run(suite.engine(v, cmd + ["--score-rows", path[v["name"]]]), f"{v['name']}-rows")
            if a.dry_run:
                continue
            size = os.path.getsize(path[v["name"]]) if os.path.exists(path[v["name"]]) else 0
            if rc != 0 or not size or size % (len(forced) * 2):
                print(f"FAIL {v['name']}: exit {rc}, {size} bytes of rows for {len(forced)} tokens")
                failed.add(v["name"])
                if v is variants[0] or "repeat_of" in v:
                    return 1
                if v["name"] not in stay and os.path.exists(path[v["name"]]):
                    os.remove(path[v["name"]])
                continue
            width = size // (len(forced) * 2)
            if v is not variants[0] and width != wide:
                print(f"FAIL {v['name']}: {width} logits per row against {wide} in the reference")
                return 1
            wide = width
            if "repeat_of" in v:
                # Stream the two files. A single changed logit can disappear in rounded averages.
                same = filecmp.cmp(path[names[0]], path[v["name"]], shallow=False)
                out["repeat_exact"] = same
                if not same:
                    print(f"FAIL {v['name']}: stored logits differ from {names[0]}, stopping before comparisons")
                    return 1
            if wide < (tc.get("unpadded_vocab_size") or vocab):
                print(f"FAIL {v['name']}: rows of {wide} logits, the vocabulary has {vocab}: no KL can be taken from a part of it")
                failed.add(v["name"])
                return 1
            printed = NLL_RE.findall(log)
            if v is variants[0]:
                each = by_prompt(rows.nll(rows.rows(path[v["name"]], wide), forced))
                if untrue(v["name"], printed, each):
                    return 1
                known = {}
                for p, x in zip(parts, each):
                    known.setdefault((p["text"], p["length"]), []).append((x, len(p["forced"])))
                for (name, n), xs in known.items():
                    known[name, n] = sum(x * k for x, k in xs) / sum(k for _, k in xs)
                    print(f"{v['name']}: {name} behind {n} tokens: {known[name, n]:.3f} nats a token; by prompt " + " ".join(f"{x:.2f}" for x, _ in xs))
                out["reference_nll"] = {f"{name}-{n}": x for (name, n), x in known.items()}
                unfit = rows_unfit(known)
                if unfit:
                    print("REFUSED: the reference itself does not follow these texts, so they cannot judge a variant (begin token, template, text?)\n  " + "\n  ".join(unfit))
                    return 1
            if v is not variants[0]:
                for part, s in told(names[0], v["name"], printed).items():
                    verdict, why = rows_bounded(s, bar, kl_bar) if kl_bar else (rows_verdict(s, bar), f"perplexity ratio {s['ppl_ratio']:.4f} (bar {bar})")
                    bad |= verdict != "pass"
                    print(f"{verdict}: {v['name']}, {part}: {why}")
                if "repeat_of" in v and (bad or failed):
                    return 1
                if v["name"] not in stay:
                    os.remove(path[v["name"]])
        for one, other in pairs:
            if not a.dry_run and not {one, other} & failed:
                told(one, other)
    finally:
        if not a.keep_rows:
            for f in filter(os.path.exists, made):
                os.remove(f)
        if out:
            with open(os.path.join(a.out, "long-rows.json"), "w") as f:
                json.dump(out, f, indent=1)
    return 1 if bad or failed else 0


def main(argv=None):
    """Runs the suite; a dry run writes its inputs to a folder that is gone behind it, never to --out."""
    a, ap = parse(argv)
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        return suite_main(a, ap)
    with tempfile.TemporaryDirectory(prefix="quality-dry-") as there:
        a.shown_out, a.out = a.out, there
        return suite_main(a, ap)


def parse(argv):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--models", required=True)
    ap.add_argument("--kernels", default=os.environ.get("GAUDIUM_KERNELS"))
    ap.add_argument("--h6", help="Direct H6 coefficient file (or GAUDIUM_H6)")
    ap.add_argument("--cache-dir", help="optional scratch directory for Direct edited weight views")
    ap.add_argument("--gaudium", default="gaudium")
    ap.add_argument("--config", default=os.path.join(HERE, "variants.json"))
    ap.add_argument("--variants", help="comma-separated variant names (default: all of the mode; the first is the reference)")
    ap.add_argument("--full", action="store_true", help="the full variants and needle lengths too")
    ap.add_argument("--ppl-tokens", type=int, default=1024, help="tokens scored per text (default 1024)")
    ap.add_argument("--gen-tokens", type=int, help="greedy tokens of the agreement and needle prompts (default: the config's gen_tokens, else 256)")
    ap.add_argument("--out", help="output directory (default: quality-out/<UTC time>)")
    ap.add_argument("--build-cache", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=float, default=2400, help="seconds per engine process (default 2400)")
    ap.add_argument("--long-needles", metavar="LENGTHS", help="context lengths of the labelled-passkey check, e.g. max/4,max/2,max")
    ap.add_argument("--depths", default="1,10,25,50,75,90,99", help="needle depths in percent (default 1,10,25,50,75,90,99)")
    ap.add_argument("--reply-tokens", type=int, default=8192, help="reply reserve of a long-needle prompt (default 8192)")
    ap.add_argument("--max-context", type=int, help="the engine's context limit when it is below the model's")
    ap.add_argument("--long-score", metavar="TOKENS", help="prompt lengths in tokens to score the variants after, e.g. 30000,128000")
    ap.add_argument("--long-text", metavar="FILE", help="text file the prompts of --long-score are taken from")
    ap.add_argument("--long-positions", type=int, default=1200, help="tokens scored after each prompt of --long-score (default 1200)")
    ap.add_argument("--long-rows", metavar="TOKENS", help="prompt lengths in tokens to compare the full logits rows after, e.g. 30000,100000")
    ap.add_argument("--rows-tokens", type=int, default=6400, help="tokens scored per text and length of --long-rows (default 6400)")
    ap.add_argument("--rows-window", type=int, default=800, help="tokens scored after one prompt of --long-rows (default 800)")
    ap.add_argument("--rows-frame", choices=("chat", "text", "bare"), default="chat",
                    help="prompts of --long-rows: the text to continue in the checkpoint's chat template (default), plain text behind "
                         "the begin token, or bare text, which a model that knows a begin token must be refused with")
    ap.add_argument("--rows-texts", metavar="NAME=FILE,...", help="the texts of --long-rows (default: the documentation and sources of this Python)")
    ap.add_argument("--rows-pairs", metavar="A:B,...", help="variants of --long-rows to compare with each other, B against A")
    ap.add_argument("--keep-rows", action="store_true", help="leave the rows of --long-rows in --out")
    a = ap.parse_args(argv)
    a.extra = extra
    if a.build_cache:
        ap.error("--build-cache has been retired: Direct engines compile no Synapse recipes. "
                 "Use --dry-run to inspect commands, --fp8-pack for offline FP8 matrix caching, "
                 "or run live scoring with --h6 <file> / GAUDIUM_H6")
    if not a.kernels:
        ap.error("--kernels (or GAUDIUM_KERNELS) is needed")
    a.models = os.path.abspath(a.models)
    a.out = os.path.abspath(a.out or os.path.join("quality-out", datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    a.shown_out = a.out
    return a, ap


def suite_main(a, ap):
    cfg = read_config(a.config)
    variants = [v for v in cfg["variants"] if a.full or not v.get("full")]
    if a.variants:
        want = a.variants.split(",")
        by = {v["name"]: v for v in cfg["variants"]}
        if any(w not in by for w in want):
            ap.error(f"unknown variant in {want}; known: {sorted(by)}")
        variants = [by[w] for w in want]
    if a.long_needles:
        return run_long(a, cfg, variants)
    if a.long_rows:
        if min(a.rows_tokens, a.rows_window) < 2:
            ap.error("--rows-tokens and --rows-window are at least 2")
        return run_long_rows(a, cfg, variants)
    if a.long_score and not a.long_text:
        ap.error("--long-score needs --long-text")
    if a.long_score and not cfg.get("one_load"):
        return run_long_score(a, cfg, variants)
    suite = Suite(a, cfg)
    prep = suite.prepare()
    if a.long_score:
        prep["long"] = suite.long_inputs()
        prep["max_ctx"] = max([prep["max_ctx"]] + [x["max_ctx"] for x in prep["long"]])
    print(f"quality: {len(variants)} variant(s) of {cfg['model']}, reference {variants[0]['name']}; "
          f"{len(prep['texts'])} texts, {len(prep['framed'])} framed, {len(prep['needles'])} needles up to {max(n['tokens'] for n in prep['needles'])} tokens; out {a.shown_out}")
    results, ref_stream = [], None
    for v in variants:
        print(f"\n== {v['name']}", flush=True)
        r = suite.variant(v, prep, ref_stream)
        if ref_stream is None:
            ref_stream = r.get("stream")
        results.append(r)
    if a.dry_run:
        return 0 if all(not r["failures"] for r in results) else 1
    rows, bad = score(results, cfg["bars"], cfg.get("framed", {}).get("bars"))
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump({"model": cfg["model"], "reference": variants[0]["name"], "bars": cfg["bars"], "rows": rows,
                   "raw": [{k: v for k, v in r.items() if k != "stream"} for r in results]}, f, indent=1)
    print("\n" + table(rows))
    for r in rows:
        for f in r["failures"]:
            print(f"FAIL {r['variant']}: {f}")
    return 1 if bad else 0


def cancel_on_sigterm(*_):
    """SIGTERM to the suite cancels it like Ctrl-C, so a running engine is drained before the suite exits."""
    raise KeyboardInterrupt("SIGTERM")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel_on_sigterm)
    sys.exit(main())
