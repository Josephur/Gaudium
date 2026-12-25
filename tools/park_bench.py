"""Replay multi-turn chats against a Gaudium server and record what the client saw.

Each chat asks three questions about a document. Between two turns of one chat other chats
run, so the lane holds another conversation when a chat comes back: the workloads measure how
the start of a returning prompt is recovered (still on the card, copied back on the card by
prefix parking, restored from host memory, or prefilled again).

Workloads (``--profiles``):
  two-paced     two independent chats alternating, a pause before every request
  six-shared    six chats in three pairs; a pair shares its document; back to back
  six-distinct  six independent chats, round robin, back to back
  long-control  one chat over a long document alternating with a short one, paced
  vision-paced  two chats, each about its own image, alternating, paced

Run it once against a cold single-lane K=0 server with ``--cold`` to record the reference, then
against every server to compare with ``--reference``: the reference's replies are the
assistant turns of every history, and each reply's token ids are compared with the
reference's. One JSON line per request goes to ``--out`` (which is never overwritten), and
``--csv`` gets one row per request.
"""
import argparse
import base64
import csv
import json
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen

# name: (chats, documents shared in pairs, pause before each request in ms, records per document)
PROFILES = {
    "two-paced": (2, False, 600, (24, 40)),
    "six-shared": (6, True, 0, (24, 40, 62)),
    "six-distinct": (6, False, 0, (24, 40, 62, 24, 40, 62)),
    "long-control": (2, False, 600, (480, 24)),
    "vision-paced": (2, False, 600, (12, 12)),
}
QUESTIONS = (
    "Summarize the reported problem and give a next step for ticket",
    "Which component and site does the log name for ticket",
    "Draft a short handoff to the next technician for ticket",
)
IMAGE_QUESTIONS = (
    "Describe the picture in one sentence.",
    "Which colors and shapes does the picture show?",
    "Is the picture a photograph or a drawing? Answer briefly.",
)


def document(epoch, profile, chat):
    chats, shared, _, sizes = PROFILES[profile]
    book = chat // 2 if shared else chat
    seed = 1000 * epoch + 100 * list(PROFILES).index(profile) + book
    rng = random.Random(seed)
    lines = [f"Maintenance log {seed}. Use the following inspection records as evidence."]
    for i in range(sizes[book % len(sizes)]):
        part = rng.choice(["inlet valve", "belt tensioner", "coolant pump", "pressure relay"])
        site = rng.choice(["North yard", "East depot", "Hill station", "Lake facility"])
        fault = rng.choice(["slow response", "intermittent vibration", "temperature drift", "uneven wear"])
        lines.append(
            f"Ticket {i+1}: {site}, {part}. Technician recorded {fault} after "
            f"{rng.randrange(30, 400)} operating hours. Reinspect during the next service window."
        )
    return [{"role": "system", "content": "\n".join(lines)}]


def user_turn(profile, chat, turn, images):
    if profile == "vision-paced":
        if turn == 0:
            data = base64.b64encode(images[chat % len(images)].read_bytes()).decode()
            return {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                    {"type": "text", "text": IMAGE_QUESTIONS[0]},
                ],
            }
        return {"role": "user", "content": IMAGE_QUESTIONS[turn]}
    return {"role": "user", "content": f"{QUESTIONS[turn]} {2 + chat + turn}. Answer briefly."}


def generate(base, model, messages, cache, max_tokens):
    body = dict(
        model=model,
        messages=messages,
        stream=True,
        max_tokens=max_tokens,
        temperature=0,
        seed=4242,
        cache_prompt=cache,
        gaudium_return_tokens=True,
        # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
        chat_template_kwargs={"enable_thinking": False, "current_date": "2026-12-24"},
    )
    req = Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic_ns()
    first = None
    output = []
    final = None
    with urlopen(req, timeout=1800) as stream:
        for line in stream:
            s = line.decode().strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            event = json.loads(s[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    if first is None:
                        first = time.monotonic_ns()
                    output.append(delta)
            if "usage" in event:
                final = event
    end = time.monotonic_ns()
    if final is None or first is None or not final["gaudium"]["tokens"]:
        raise RuntimeError("missing final usage, visible delta or token ids")
    return dict(
        ttft_ms=(first - start) / 1e6,
        e2e_ms=(end - start) / 1e6,
        content="".join(output),
        response=final,
    )


CSV_FIELDS = [
    "arm", "id", "epoch", "profile", "chat", "turn", "kind", "prompt_tokens", "completion_tokens",
    "client_ttft_ms", "client_e2e_ms", "server_ttft_ms", "queued_ms", "prefill_ms", "prefill_tok_s",
    "decode_tok_s", "cache_n", "tier", "host_restore_ms", "host_restore_bytes", "host_save_ms",
    "host_save_bytes", "park_restored", "park_restore_ms", "park_restore_bytes",
    "park_restore_tokens", "park_skipped_tiles", "parked", "park_ms", "park_bytes", "park_copy",
    "park_submit_ms", "park_wait_ms", "draft_n", "draft_accepted", "exact",
]


def row(arm, rec):
    r = rec["response"]
    g = r["gaudium"]
    t = r.get("timings", {})
    pfx = g.get("prefix", {})
    host = pfx.get("host", {})
    park = pfx.get("park", {})
    return dict(
        arm=arm, id=rec["id"], epoch=rec["epoch"], profile=rec["profile"], chat=rec["chat"],
        turn=rec["turn"], kind="fresh" if rec["turn"] == 0 else "resumed",
        prompt_tokens=r["usage"]["prompt_tokens"], completion_tokens=r["usage"]["completion_tokens"],
        client_ttft_ms=round(rec["ttft_ms"], 3), client_e2e_ms=round(rec["e2e_ms"], 3),
        server_ttft_ms=g.get("ttft_ms"), queued_ms=g.get("queued_ms"), prefill_ms=g.get("prefill_ms"),
        prefill_tok_s=t.get("prompt_per_second"), decode_tok_s=g.get("decode_tok_s"),
        cache_n=t.get("cache_n", 0), tier=pfx.get("tier", ""),
        host_restore_ms=host.get("restore_ms", 0), host_restore_bytes=host.get("restore_bytes", 0),
        host_save_ms=host.get("save_ms", 0), host_save_bytes=host.get("save_bytes", 0),
        park_restored=int(bool(park.get("restored"))), park_restore_ms=park.get("restore_ms", 0),
        park_restore_bytes=park.get("restore_bytes", 0), park_restore_tokens=park.get("restore_tokens", 0),
        park_skipped_tiles=park.get("restore_skipped_tiles", 0), parked=int(bool(park.get("parked"))),
        park_ms=park.get("park_ms", 0), park_bytes=park.get("park_bytes", 0),
        park_copy=park.get("copy", ""), park_submit_ms=park.get("submit_ms", 0),
        park_wait_ms=park.get("wait_ms", 0), draft_n=t.get("draft_n", 0),
        draft_accepted=t.get("draft_n_accepted", 0), exact=rec.get("exact", ""),
    )


def run(args):
    ref = {}
    if args.reference:
        with args.reference.open() as fp:
            ref = {r["id"]: r for r in map(json.loads, fp)}
    images = sorted(args.images.glob("*.png")) if args.images else []
    cache = not args.cold
    with args.out.open("x") as out, args.csv.open("x", newline="") as cf:
        table = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
        table.writeheader()
        # model load, tokenizer and first-use recipes before anything is measured
        for _ in range(2):
            generate(args.base, args.model, [{"role": "user", "content": "List three common colors."}], False, 16)
        mismatches = 0
        for epoch in range(args.epoch_offset - args.warm_epochs, args.epoch_offset + args.epochs):
            warm = epoch < args.epoch_offset
            for profile in args.profiles:
                chats, _, pause_ms, _ = PROFILES[profile]
                if profile == "vision-paced" and not images:
                    raise SystemExit("vision-paced needs --images <dir of .png>")
                histories = [document(epoch, profile, c) for c in range(chats)]
                if profile == "vision-paced":
                    histories = [[] for _ in range(chats)]
                for turn in range(3):
                    for chat in range(chats):
                        if pause_ms:
                            time.sleep(pause_ms / 1000)
                        ident = f"{epoch}/{profile}/{chat}/{turn}"
                        histories[chat].append(user_turn(profile, chat, turn, images))
                        if ident in ref and histories[chat] != ref[ident]["messages"]:
                            raise ValueError(f"history differs from the reference for {ident}")
                        reply = generate(args.base, args.model, histories[chat], cache, args.max_tokens)
                        rec = dict(id=ident, epoch=epoch, profile=profile, chat=chat, turn=turn,
                                   warm=warm, messages=list(histories[chat]), **reply)
                        if ident in ref:
                            rec["exact"] = (reply["response"]["gaudium"]["tokens"]
                                            == ref[ident]["response"]["gaudium"]["tokens"])
                            mismatches += not rec["exact"]
                        canonical = ref[ident]["content"] if ident in ref else reply["content"]
                        histories[chat].append({"role": "assistant", "content": canonical})
                        if not warm:
                            print(json.dumps(rec), file=out, flush=True)
                            table.writerow(row(args.arm, rec))
                            cf.flush()
                print(epoch, profile, "warm-up" if warm else "", flush=True)
        print("token mismatches against the reference:", mismatches if ref else "no reference", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--model", default="Qwen3.8-27B")
    p.add_argument("--arm", required=True, help="label of this server in the CSV")
    p.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--warm-epochs", type=int, default=1, help="epochs run first and not recorded")
    p.add_argument("--epoch-offset", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--cold", action="store_true", help="cache_prompt off: every prompt is prefilled whole")
    p.add_argument("--reference", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    run(p.parse_args())
