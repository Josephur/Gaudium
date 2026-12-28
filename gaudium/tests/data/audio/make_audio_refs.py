#!/usr/bin/env python3
"""Writes `audio_refs.json`: what the reference feature extractor and processor of the Gemma 4 E
sizes (`Gemma4AudioFeatureExtractor`, `Gemma4Processor`) make of fixed clips: the real frames'
log-mel values, the frame count and the soft-token count of three generated clips, and the token
counts of silent clips of many lengths. The clips are integer PCM values from a fixed generator,
so the Rust test (`gaudium/pictures/src/audio/mod.rs`) makes the same samples without a file.

Usage (in a venv with `transformers` and `numpy`; no model download):
  python3 make_audio_refs.py <processor_config.json of an E-size checkpoint> <output .json>
"""
import json
import sys

import numpy as np
from transformers import Gemma4AudioFeatureExtractor


def clip(n_samples, seed):
    s, out = seed, []
    for n in range(n_samples):
        s = (s * 6364136223846793005 + 1442695040888963407) & ((1 << 63) - 1)
        noise = ((s >> 33) % 2001) - 1000
        chirp = ((n * n // 97 + n * 7) % 4001) - 2000
        v = max(-32768, min(32767, chirp * 6 + noise * 3))
        out.append(v / 32768.0)
    return np.asarray(out, dtype=np.float32)


def tokens_of(mask):
    # the processor's count (Gemma4Processor.replace_audio_token): two stride-2 stages on the mask
    t = len(mask)
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        mask = mask[::2][:t_out]
        t = len(mask)
    return int(mask.sum())


def main():
    cfg = json.load(open(sys.argv[1]))["feature_extractor"]
    cfg.pop("feature_extractor_type", None)
    fe = Gemma4AudioFeatureExtractor(**{k: v for k, v in cfg.items() if k not in ("frame_length", "hop_length", "fft_length")})
    assert fe.frame_length == 320 and fe.hop_length == 160 and fe.fft_length == 512
    clips = []
    for n_samples, seed in ((400, 1), (1000, 2), (6563, 3)):
        out = fe([clip(n_samples, seed)])
        mask = np.asarray(out["input_features_mask"][0])
        mel = np.asarray(out["input_features"][0])[mask]
        clips.append({"len": n_samples, "seed": seed, "frames": int(mask.sum()), "tokens": tokens_of(mask),
                      "mel": [float(v) for v in mel.reshape(-1)]})
    counts = []
    # (the extractor fails on a clip that pads to fewer samples than one window: from 200 on)
    for n_samples in list(range(200, 2200, 13)) + [16000, 16159, 16160, 16161, 16320, 160000, 479999, 480000, 480001, 500000]:
        mask = np.asarray(fe([np.zeros(n_samples, dtype=np.float32)])["input_features_mask"][0])
        counts.append([n_samples, tokens_of(mask)])
    with open(sys.argv[2], "w") as f:
        json.dump({"clips": clips, "counts": counts}, f, separators=(",", ":"))
        f.write("\n")
    print(len(clips), "clips,", sum(len(c["mel"]) for c in clips), "values,", len(counts), "counts")


if __name__ == "__main__":
    main()
