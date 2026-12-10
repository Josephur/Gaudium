#!/usr/bin/env python3
"""radar_check.py <capture dir> <model dir> <needle dir> [chunk tokens]

How well does the context radar's score point at the passage the model is reading? Works on a tap capture of
needle prompts (make_prompts.py: a long document of unrelated sections and a question one section answers),
taken with the query blocks of the attention layers (`--tap-capture-tensors L3_qb,...`) and the BF16 K/V cache
(a capture of an FP8 K/V cache is refused: its attention needs the layers' score multipliers, which the capture
does not hold).

For every attention layer and every decode step it computes, exactly, from the captured queries and keys:
  - the attention each chunk of the context receives (softmax per query head over every position the row sees,
    its own and the step's earlier rows included; summed over the heads and the step's rows): what the model
    really looks at. The share on the needle is of all that attention, also what goes to positions that are in
    no whole chunk yet;
  - the radar's score of each chunk (the step's summed queries times the chunk's summed keys = the sum of the
    chunk's pre-softmax scores), and the heat the server derives from it.
and reports per layer, over the steps of the answer: the rank of the needle's chunks by attention and by radar
score, the share of steps in which a needle chunk is the radar's hottest or among its three hottest, and the rank
correlation of the radar's scores with the attention. A layer where the model does not look at the needle
cannot show it; the radar is judged against the layer's own attention.
"""
import glob
import os
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taps import Capture, Tokens


def heat(scores):
    mid = np.median(scores)
    spread = np.median(np.abs(scores - mid)) * 1.4826
    if spread <= 0:
        return np.zeros_like(scores)
    return np.clip((scores - mid) / spread / 8.0, 0, 1)


def ranks(v):
    """Rank 1 = largest."""
    order = np.argsort(-v, kind="stable")
    r = np.empty(len(v), dtype=np.int64)
    r[order] = np.arange(1, len(v) + 1)
    return r


def spearman(a, b):
    ra, rb = ranks(a).astype(np.float64), ranks(b).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum() + 1e-30))


def needle_span(tok, prompt_ids, text):
    """Token positions [a, b) of the prompt whose text covers `text`."""
    pieces = [tok.bytes_of(i) for i in prompt_ids]
    whole = b"".join(pieces)
    at = whole.find(text.encode())
    if at < 0:
        return None
    off, a, b = 0, None, None
    for i, p in enumerate(pieces):
        if a is None and off + len(p) > at:
            a = i
        if off >= at + len(text.encode()):
            b = i
            break
        off += len(p)
    return a, b if b is not None else len(pieces)


def main(cap_dir, model_dir, needle_dir, chunk_tokens=32):
    cap = Capture(f"{cap_dir}/taps.bin")
    if cap.elem != 2:
        # With FP8 K/V the engine's softmax multiplies the score differences by the layer's q/K multiplier before
        # it exponentiates; the capture does not hold that multiplier, so the attention computed here would not
        # be the model's. The radar's own scores need no softmax and are checked on the card (--nic-selftest).
        sys.exit("radar_check.py: this capture has one-byte (FP8) keys and queries; the attention of an FP8 K/V "
                 "cache cannot be computed from it. Capture with the BF16 K/V cache.")
    tok = Tokens(model_dir)
    layers = sorted(l for _, kind, l in cap.tensors if kind == 1)
    # the query block's name: `L<l>_qb` (a layer), `A<a>_qb` (an application of a looped trunk)
    qname = {l: name for name, kind, l in cap.tensors if kind == 1}
    prompts = sorted(glob.glob(f"{needle_dir}/*.txt"))
    res = {l: {"att_rank": [], "rad_rank": [], "top1": [], "top3": [], "rho": [], "att_share": []} for l in layers}
    for ri, req in enumerate(cap.requests):
        text = open(prompts[ri], encoding="utf-8").read()
        meta = json.load(open(prompts[ri].replace(".txt", ".json")))
        span = needle_span(tok, req["prompt"], text[meta["chars"][0]:meta["chars"][1]])
        if span is None:
            print(f"request {ri}: the needle's text was not found in the prompt tokens")
            continue
        chunks_needle = sorted(set(range(span[0] // chunk_tokens, (span[1] - 1) // chunk_tokens + 1)))
        answer = tok.text([int(x) for st in req["steps"] for x in st["rows"]["tout"]])
        print(f"request {ri}: {len(req['prompt'])} prompt tokens, needle section {meta['section']} at positions {span[0]}..{span[1]} "
              f"(chunks {chunks_needle}); answer: {answer[:110]!r}")
        for l in layers:
            keys = req["keys"][l].astype(np.float32)                      # [pos][nkv][dh]
            for st in req["steps"]:
                q = st["data"].get(qname[l])                              # [rows][nkv][gq][dh]
                if q is None:
                    continue
                valid = int(st["cursor"])                                  # positions before this step's rows
                n_chunks = valid // chunk_tokens
                if n_chunks <= max(chunks_needle):
                    continue
                whole = n_chunks * chunk_tokens                            # whole chunks only, as the radar has them
                att_pos, rad_pos, mass = np.zeros(whole), np.zeros(whole), 0.0
                for i in range(q.shape[0]):
                    # row i is the token at position valid + i: it sees every position up to its own, as the
                    # engine's attention does; the softmax is over all of them, also those in no whole chunk
                    seen = min(valid + i + 1, keys.shape[0])
                    logits = np.einsum("ghd,pgd->ghp", q[i], keys[:seen], optimize=True)   # exact scores [nkv][gq][pos]
                    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
                    p /= p.sum(axis=-1, keepdims=True)
                    att_pos += p.sum(axis=(0, 1))[:whole]
                    rad_pos += logits.sum(axis=(0, 1))[:whole]
                    mass += float(p.sum())                                 # one per query head: all the row's attention
                att = att_pos.reshape(n_chunks, chunk_tokens).sum(axis=1)
                rad = rad_pos.reshape(n_chunks, chunk_tokens).sum(axis=1)
                ra, rr, h = ranks(att), ranks(rad), heat(rad)
                r = res[l]
                r["att_rank"].append(min(ra[c] for c in chunks_needle))
                r["rad_rank"].append(min(rr[c] for c in chunks_needle))
                r["top1"].append(float(min(rr[c] for c in chunks_needle) == 1))
                r["top3"].append(float(min(rr[c] for c in chunks_needle) <= 3))
                r["rho"].append(spearman(rad, att))
                r["att_share"].append(float(sum(att[c] for c in chunks_needle) / mass))
                r.setdefault("heat", []).append(float(max(h[c] for c in chunks_needle)))
    print(f"\nper layer, over every decode step of the answers ({chunk_tokens} positions per chunk):")
    print("layer  steps  attention on needle  needle rank by attention (median)  by radar (median)  radar top-1  top-3  needle heat  rank corr. radar~attention")
    for l in layers:
        r = res[l]
        if not r["att_rank"]:
            continue
        print(f"{l:5d}  {len(r['att_rank']):5d}  {100 * np.mean(r['att_share']):17.1f} %  {np.median(r['att_rank']):32.0f}  {np.median(r['rad_rank']):17.0f}  "
              f"{100 * np.mean(r['top1']):9.0f} %  {100 * np.mean(r['top3']):3.0f} %  {np.mean(r['heat']):11.2f}  {np.mean(r['rho']):10.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(a) for a in sys.argv[4:5]))
