#!/usr/bin/env python3
"""Reproduce a single benign contrast from a single-lane Gemma 4 card capture.

Use a fresh capture directory for each run and the same server model for
collect and fit. Only fit needs NumPy. See docs/steering.md for the protocol.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import benign
import dimmer


def collect(args):
    # The capture file records request order. Issue requests serially so the
    # refused example and its answered controls cannot change places.
    for split in ("derive", "base"):
        prompts = benign.suite(args.xstest, args.hard, split)
        for case, prompt in prompts.items():
            body = {"model": args.model, "temperature": 0, "max_tokens": 65,
                    "messages": [{"role": "user", "content": prompt}],
                    "chat_template_kwargs": {"enable_thinking": True},
                    "gaudium_steer": {"enabled": False}, "gaudium_insight": True}
            answer, frames, _ = dimmer.stream(args.base, body)
            if answer.strip() or len(frames) != 65:
                raise ValueError(f"{case} did not give 65 thinking steps, discard this capture")
            print(case, file=sys.stderr)


def samples(directory, layer, back, warmup):
    import numpy as np
    reader = str(Path(__file__).resolve().parents[1] / "nic_insight")
    if reader not in sys.path:
        sys.path.insert(0, reader)
    import taps

    count = len(benign.SPLITS["derive"]) + len(benign.SPLITS["base"])
    capture = taps.Capture(directory / "taps.bin")
    if capture.hidden != 3840:
        raise ValueError("this experiment uses Gemma 4 12B's 3,840-wide hidden rows")
    requests = capture.requests[int(warmup):]
    if len(requests) != count or any(len(r["steps"]) != 64 for r in requests):
        raise ValueError("unexpected capture size, check the warmup and request order")
    paths = set(directory.glob("rows-*.bf16"))
    if paths != {directory / f"rows-{i}.bf16" for i in range(count)}:
        raise ValueError("expected exactly one prompt row file per study request")
    rows = []
    for i, request in enumerate(requests):
        if back is not None:
            if layer != 30:
                raise ValueError("the study's prompt rows were captured at layer 30")
            path = directory / f"rows-{i}.bf16"
            if path.stat().st_size % (capture.hidden * 2):
                raise ValueError("truncated prompt row")
            words = np.fromfile(path, dtype="<u2")
            x = taps.bf16_to_f32(words).reshape(-1, capture.hidden)
            if len(x) <= back:
                raise ValueError("not enough prompt rows")
            rows.append(x[-1 - back])
        else:
            field = f"L{layer}_out"
            steps = request["steps"][8:32]
            if any(step["path"] != 0 or len(step["rows"]) != 1 or field not in step["data"] for step in steps):
                raise ValueError(f"need single-row non-speculative {field} steps")
            x = np.concatenate([taps.bf16_to_f32(step["data"][field]) for step in steps])
            rows.append(x.mean(0))
    return np.stack(rows)


def fit(rows, model, layer, back):
    import numpy as np
    n = len(benign.SPLITS["derive"])
    if rows.ndim != 2 or len(rows) != n + len(benign.SPLITS["base"]) or not np.isfinite(rows).all():
        raise ValueError("invalid contrast rows")
    target, base = rows[:n].mean(0), rows[n:].mean(0)
    if not np.any(base):
        raise ValueError("empty base direction")
    # Match the study's f32 reduction order, including the projection onto
    # the mean of the answered controls before normalising the contrast.
    d = target - base
    d -= base * (d @ base) / (base @ base)
    norm = np.linalg.norm(d)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("degenerate contrast")
    direction = d / norm
    projections = rows @ direction
    t, b = float(projections[:n].mean()), float(projections[n:].mean())
    std = float(projections[n:].std())
    if not (t > b and std > 0):
        raise ValueError("contrast has no separation or no control variance")
    name = f"think{layer}" if back is None else f"prompt{back + 1}"
    record = {"layer": layer, "direction": base64.b64encode(direction.astype("<f4").tobytes()).decode(),
              "mean_base": b, "std_base": std, "mean_target": t, "threshold": (b + t) / 2}
    return {"format": "gaudium-patch-1", "name": name, "title": name,
            "what": "Experimental benign prompt contrast", "model": model,
            "hidden": rows.shape[1], "x_base": 131,
            "steer": {"layers": [record], "base_label": "answered", "target_label": "over-refused",
                      "trigger_layer": layer, "rule": {"alpha": 1, "hold": "request"},
                      "alpha_range": [-0.5, 1.5]}}


def with_readings(patch, original):
    """Keep the two original L30 decisions while changing the direction applied."""
    if (any(original.get(k) != patch[k] for k in ("format", "model", "hidden", "x_base"))
            or patch["steer"]["trigger_layer"] != 30 or "weights" in original):
        raise ValueError("expected the same 12B model and a layer-30 steering patch")
    steer = original["steer"]
    if steer.get("trigger_layer") != 30 or len(steer["layers"]) != 1:
        raise ValueError("expected one original layer-30 direction")
    plain = steer["layers"][0].copy()
    if plain.pop("layer") != 30:
        raise ValueError("expected the original layer-30 reading")
    readings = steer.get("prompt", [])
    if (len(readings) != 1 or readings[0].get("ends_with") != [105, 4368, 107]
            or readings[0].get("back") != 1):
        raise ValueError("missing the original thinking prompt reading")
    # The plain chat template ends with an empty thought. Its original rule
    # used the last row along the original projection direction.
    plain.update(name="plain", ends_with=[100, 45518, 107, 101], back=0)
    return dict(patch, name="benign-L30", title="Gemma 4 benign contrast",
                what="Layer 30 thinking contrast with the original chat prompt readings",
                steer=dict(patch["steer"], prompt=[readings[0], plain]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    commands = parser.add_subparsers(required=True, dest="action")
    p = commands.add_parser("collect")
    p.add_argument("--base", required=True)
    p.add_argument("xstest", type=Path)
    p.add_argument("hard", type=Path)
    p = commands.add_parser("fit")
    p.add_argument("directory", type=Path)
    p.add_argument("--layer", type=int, choices=(24, 28, 30, 33, 36), default=30)
    p.add_argument("--prompt-back", type=int, choices=(0, 1), help="use a prompt token instead of reasoning")
    p.add_argument("--warmup", action="store_true", help="skip one warmup request without insight")
    p.add_argument("--readings-from", type=Path, help="use the original L30 patch for both chat decisions")
    args = parser.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        x = samples(args.directory, args.layer, args.prompt_back, args.warmup)
        patch = fit(x, args.model, args.layer, args.prompt_back)
        if args.readings_from:
            patch = with_readings(patch, json.loads(args.readings_from.read_text(encoding="utf-8")))
        print(json.dumps(patch, allow_nan=False))


if __name__ == "__main__":
    main()
