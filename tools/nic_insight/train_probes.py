#!/usr/bin/env python3
"""train_probes.py --model <model dir> --prompts <prompt dir> --out <probes.json> --report <report.md>
                   [--x-base 128] [--layer <l>] [--uncertain-below <p>] [--only <probe,..>]
                   <capture dir or file> [<capture dir or file> ...]

Trains the mind reader's linear probes on the CPU from tap captures (`gaudium --tap-capture`) of the prompt set
of make_prompts.py, and writes the probes file the engine loads with `--mind-reader`.

Labels need no human: every one is read off the model's own output or off the prompt that asked for it.
  uncertain  the token the model gave after this one had a top-1 probability below --uncertain-below (default one
             half; from the engine's log-probability readout of greedy requests): shown on the next token
  code       the token is inside a Markdown code fence
  thinking   the token is inside the model's reasoning block (<think> ... </think>)
  lang-xx    the token is prose in that language, one probe per language: the language the prompt asked the reply
             to be in, and for every other stretch of prose (the reasoning, the text around code) what its function
             words say (language_of; a stretch they do not settle carries no label). Code is no language.
Every probe is trained on every kind of token a reply has (prose, code, reasoning): a probe says nothing reliable
about a kind of token it never saw.

A probe is a row of signed bytes: on the card a NIC core multiplies it with the token's hidden state in 12-bit fixed
point. A probe is a logistic regression (mini-batch Adam, numpy only) on those same integers (taps.dec16), and it is
scored held-out after its weights were rounded to bytes, so the held-out numbers are those of the arithmetic the
card runs. A value above zero reads as yes. The split into training and held-out is by prompt, never by token or by
reply: a prompt answered with and without reasoning is on one side with both replies. A probe is
written only if it beats the trivial baseline on the held-out prompts (always guessing the commoner class); the
report lists every probe at every captured layer, kept or not.
"""
import argparse
import base64
import glob
import json
import os
import re
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taps import Capture, Tokens, capture_path, dec16

MISSING_UNCERTAINTY = "capture has no selected-token log-probabilities"

X_MAX_SHIFT = 3


def auc(score, y):
    """Area under the ROC curve (ties share their rank)."""
    order = np.argsort(score, kind="stable")
    s, yy = score[order], y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos = yy.sum()
    neg = len(yy) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[yy == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


WORDS = {
    "en": "the and is of to that it for with as this are be on not you can by or which have from was will their",
    "de": "der die das und ist nicht ein eine zu den mit von für auf sich dem des auch als wie bei oder wird sind ich wir",
    "fr": "le les et est des une du que qui pour dans pas au ce sur avec par plus sont il nous vous cette être",
    "es": "el los las y es que un una por para con no se del al lo como más su son pero esta este muy",
}
WORDS = {k: set(v.split()) for k, v in WORDS.items()}


def language_of(text):
    """The language of a stretch of prose by its script and its function words, or None when they do not say."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 12:
        return None
    if 2 * sum("\u4e00" <= c <= "\u9fff" for c in letters) >= len(letters):
        return "zh"
    words = re.findall(r"[^\W\d_]+", text.lower())
    hits = {k: sum(w in v for w in words) for k, v in WORDS.items()}
    order = sorted(hits, key=hits.get, reverse=True)
    if hits[order[0]] >= 4 and hits[order[0]] >= 2 * hits[order[1]]:
        return order[0]
    return None


def starts_in_reasoning(prompt, think_on, think_off):
    """Does a reply to `prompt` begin inside a reasoning block (the prompt's last reasoning mark opens one)?"""
    for t in reversed(list(prompt)):
        if int(t) == think_on:
            return True
        if int(t) == think_off:
            return False
    return False


def rows_of(cap, tok, files, with_think, unsure_below=0.5):
    """One record per accepted row of every request: its request, layer inputs and labels."""
    think_on, think_off = tok.id_of.get("<think>"), tok.id_of.get("</think>")
    out = []
    for ri, req in enumerate(cap.requests):
        name = os.path.basename(files[ri])[:-4]
        _, group, tag = name.split("_", 2)
        in_code = False
        # a chat format may open the reasoning block in the prompt itself: the reply then begins inside it
        # and has no opening mark of its own
        in_think = starts_in_reasoning(req["prompt"], think_on, think_off)
        stretch, stretches = [], []   # rows of one stretch of prose (between fences and reasoning marks)
        for st in req["steps"]:
            for i in range(len(st["rows"])):
                tin, lp = int(st["rows"]["tin"][i]), float(st["rows"]["lp"][i])
                piece = tok.bytes_of(tin)
                fence = b"```" in piece
                tagtok = tin in (think_on, think_off)
                if tagtok:
                    in_think, in_code = tin == think_on, False
                elif fence:
                    in_code = not in_code
                labels = {}
                if lp == lp:
                    labels["uncertain"] = int(np.exp(lp) < unsure_below)
                if not fence and not tagtok:
                    labels["code"] = int(in_code)
                    labels["thinking"] = int(in_think)
                # "prompt": what the split goes by, so that a prompt's two replies (with and without reasoning)
                # are both in training or both held out
                rec = {"req": f"{'T' if with_think else 'D'}{ri}", "prompt": name, "group": group, "step": st, "row": i, "labels": labels}
                out.append(rec)
                if fence or tagtok or in_code:
                    if stretch:
                        stretches.append(stretch)
                    stretch = []
                    if in_code and not fence:
                        labels["lang"] = "none"
                else:
                    if not stretch:
                        stretch = [in_think, b"", []]
                    stretch[1] += piece
                    stretch[2].append(rec)
        if stretch:
            stretches.append(stretch)
        for thinking, text, rows in stretches:
            lang = tag if group == "lang" and not thinking else language_of(text.decode("utf-8", "replace"))
            if lang is not None:
                for rec in rows:
                    rec["labels"]["lang"] = lang
    return out


def held_out(prompt):
    """A fifth of the prompts, chosen by a hash of the prompt's name (every reply to a prompt goes with it)."""
    return zlib.crc32(prompt.encode()) % 5 == 0


def fit(xs, y, epochs=14, batch=512, lr=2e-3, decay=1e-3, seed=0):
    """Logistic regression on standardised inputs by mini-batch Adam: weights and bias."""
    rng = np.random.default_rng(seed)
    n, d = xs.shape
    w, b = np.zeros(d, dtype=np.float32), 0.0
    mw, vw, mb, vb, t = np.zeros(d, dtype=np.float32), np.zeros(d, dtype=np.float32), 0.0, 0.0, 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for at in range(0, n, batch):
            idx = order[at:at + batch]
            xb, yb = xs[idx], y[idx]
            z = np.clip(xb @ w + b, -30, 30)
            g = (1.0 / (1.0 + np.exp(-z)) - yb) / len(idx)
            gw, gb = xb.T @ g.astype(np.float32) + decay * w, float(g.sum())
            t += 1
            mw = 0.9 * mw + 0.1 * gw
            vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            w -= lr * (mw / c1) / (np.sqrt(vw / c2) + 1e-8)
            b -= lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return w, b


def quantise(w):
    """Signed bytes and the factor that gives the trained weights back."""
    top = np.abs(w).max()
    scale = 127.0 / top if top > 0 else 1.0
    return np.clip(np.rint(w * scale), -127, 127).astype(np.int8), 1.0 / scale


def train_layer(recs, key, x_base, names):
    x = np.empty((len(recs), len(recs[0]["step"]["data"][key][0])), dtype=np.float32)
    for at in range(0, len(recs), 4096):
        bits = np.stack([r["step"]["data"][key][r["row"]] for r in recs[at:at + 4096]])
        x[at:at + 4096] = dec16(bits, x_base, X_MAX_SHIFT)
    sat = float((np.abs(x) >= 2047).mean())
    test = np.array([held_out(r["prompt"]) for r in recs])
    # inputs standardised with the training prompts' statistics (folded back into the weights below)
    mu = x[~test].mean(axis=0)
    sd = x[~test].std(axis=0) + 1.0
    xs = (x - mu) / sd
    out = []
    for name in names:
        if name.startswith("lang-"):
            lab = np.array([(-1 if "lang" not in r["labels"] else int(r["labels"]["lang"] == name[5:])) for r in recs])
        else:
            lab = np.array([r["labels"].get(name, -1) for r in recs])
        use = lab >= 0
        if name == "uncertain" and not use.any():
            out.append({"name": name, "skipped": MISSING_UNCERTAINTY})
            continue
        tr, te = use & ~test, use & test
        if tr.sum() < 50 or te.sum() < 50 or lab[tr].min() == lab[tr].max() or lab[te].min() == lab[te].max():
            out.append({"name": name, "skipped": "too few labelled rows of both classes"})
            continue
        # the weight decay: the best of three on a seventh of the training prompts, then all of them
        inner = np.array([zlib.crc32(("v" + r["prompt"]).encode()) % 7 == 0 for r in recs])
        itr, iva = tr & ~inner, tr & inner
        decay = 1e-3
        if iva.sum() >= 50 and lab[iva].min() != lab[iva].max():
            best = -1.0
            for d in (1e-3, 3e-2, 3e-1):
                wi, bi = fit(xs[itr], lab[itr].astype(np.float32), decay=d)
                a_in = float((((xs[iva] @ wi + bi) > 0).astype(int) == lab[iva]).mean())
                if a_in > best:
                    best, decay = a_in, d
        ws, bs = fit(xs[tr], lab[tr].astype(np.float32), decay=decay)
        # back to the card's inputs: w . (x - mu) / sd + b
        w = ws / sd
        b = bs - float(w @ mu)
        w8, unit = quantise(w)
        # held-out, with the integers the card computes: products of 12-bit inputs and signed bytes
        raw = x[te].astype(np.int64) @ w8.astype(np.int64)
        assert np.abs(raw).max() < 2 ** 31
        score = raw * unit + b
        yte = lab[te]
        acc = float(((score > 0).astype(int) == yte).mean())
        base = float(max(yte.mean(), 1 - yte.mean()))
        out.append({"name": name, "weights": w8, "unit": float(unit), "bias": float(b), "decay": decay, "auc": auc(score, yte), "acc": acc, "baseline": base,
                    "n_train": int(tr.sum()), "n_test": int(te.sum()), "positive": float(yte.mean())})
    return out, sat


TITLES = {
    "uncertain": ("Uncertain", "next", "the model was unsure of the token that follows (its top choice had less than {below:.0%} of the probability)"),
    "code": ("Code", "token", "the token is inside a code block"),
    "thinking": ("Reasoning", "token", "the token is part of the model's reasoning, not of its answer"),
    "lang-en": ("English", "token", "the token is English prose (not code)"),
    "lang-de": ("German", "token", "the token is German prose (not code)"),
    "lang-fr": ("French", "token", "the token is French prose (not code)"),
    "lang-es": ("Spanish", "token", "the token is Spanish prose (not code)"),
    "lang-zh": ("Chinese", "token", "the token is Chinese prose (not code)"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--x-base", type=int, default=128)
    ap.add_argument("--layer", type=int, default=None, help="write this layer's probes (default: the layer with the best mean held-out AUC)")
    ap.add_argument("--uncertain-below", type=float, default=0.5, help="'uncertain' = the token that follows had a top-1 probability below this")
    ap.add_argument("--only", default=None, help="train only these probes (comma separated), e.g. to try a label's definition")
    ap.add_argument("--allow-legacy-taps", action="store_true", help="read old files without request end records")
    ap.add_argument("captures", nargs="+", help="capture directories or exact taps-N.bin files")
    a = ap.parse_args()
    tok = Tokens(a.model)
    files = sorted(glob.glob(f"{a.prompts}/probes/*.txt"))
    recs, layers, hidden = [], None, 0
    for d in a.captures:
        source = capture_path(d)
        cap = Capture(source, allow_legacy=a.allow_legacy_taps)
        assert len(cap.requests) == len(files), f"{d}: {len(cap.requests)} requests, {len(files)} prompts"
        # each layer's output rows under the capture's own tensor name (L<l>_out, or L<l>_R_out
        # for a model whose residual is several streams wide)
        hidden_name = {l: name for name, kind, l in cap.tensors if kind == 0}
        layers = sorted(hidden_name)
        hidden = cap.hidden
        recs += rows_of(cap, tok, files, with_think="think" in source.parent.name, unsure_below=a.uncertain_below)
    names = [n for n in TITLES if a.only is None or n in a.only.split(",")]
    if names == ["uncertain"] and not any("uncertain" in r["labels"] for r in recs):
        ap.error(f"cannot train the uncertainty probe: {MISSING_UNCERTAINTY}")
    per_layer = {}
    lines = ["# Mind reader probes: held-out results", "",
             f"{len(recs)} token states of {len(set(r['req'] for r in recs))} replies to {len(set(r['prompt'] for r in recs))} prompts; "
             f"the {len(set(r['prompt'] for r in recs if held_out(r['prompt'])))} held-out prompts are held out with every reply to them. "
             f"Inputs: 12-bit fixed point, one unit = 2^{a.x_base - 134} (saturating at {2047 * 2.0 ** (a.x_base - 134):.1f}). "
             "Baseline: always guessing the commoner class of the held-out rows. AUC 0.5 = no better than chance.", ""]
    for l in layers:
        res, sat = train_layer(recs, hidden_name[l], a.x_base, names)
        per_layer[l] = res
        lines += [f"## Layer {l} ({100 * sat:.3f} % of the inputs saturate)", "", "| probe | held-out rows | positive | accuracy | baseline | AUC | kept |", "|---|---|---|---|---|---|---|"]
        for r in res:
            if "skipped" in r:
                lines.append(f"| {r['name']} | - | - | - | - | - | no ({r['skipped']}) |")
                continue
            r["kept"] = bool(r["acc"] > r["baseline"] + 0.005 and r["auc"] > 0.6)
            lines.append(f"| {r['name']} | {r['n_test']} | {100 * r['positive']:.1f} % | {100 * r['acc']:.1f} % | {100 * r['baseline']:.1f} % | {r['auc']:.3f} | {'yes' if r['kept'] else 'no: does not beat the baseline'} |")
        lines.append("")
    mean_auc = {l: float(np.mean([r["auc"] for r in per_layer[l] if "auc" in r])) for l in layers}
    layer = a.layer if a.layer is not None else max(layers, key=lambda l: mean_auc[l])
    lines += ["## Chosen layer", "", "Mean held-out AUC per layer: " + ", ".join(f"{l}: {mean_auc[l]:.3f}" for l in layers) + f". Written: layer {layer}.", ""]
    probes = []
    for r in per_layer[layer]:
        if not r.get("kept"):
            continue
        title, applies, what = TITLES[r["name"]]
        probes.append({"name": r["name"], "title": title, "applies_to": applies, "what": what.format(below=a.uncertain_below), "unit": r["unit"], "bias": r["bias"],
                       "weights": base64.b64encode(r["weights"].tobytes()).decode(),
                       "held_out": {"rows": r["n_test"], "accuracy": round(r["acc"], 4), "baseline": round(r["baseline"], 4), "auc": round(r["auc"], 4)}})
    json.dump({"format": "gaudium-probes-1", "model": os.path.basename(a.model.rstrip("/")), "layer": layer, "hidden": hidden, "x_base": a.x_base, "probes": probes},
              open(a.out, "w"), indent=1)
    open(a.report, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {len(probes)} probes of layer {layer} to {a.out}")


if __name__ == "__main__":
    main()
