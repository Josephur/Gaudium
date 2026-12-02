#!/usr/bin/env python3
"""Writes the reference audio soft tokens of a Gemma 4 E-size checkpoint for a WAV clip: the model's
own feature extractor, audio tower and audio embedder (transformers, CPU, BF16, as the checkpoint
runs them), the clip's real frames alone. The engine's rows (`gaudium --generate --audio <wav>
--dump-audio-emb <file>`) are compared with `compare_audio_emb.py`.

Only the audio tower's and the embedder's weights are read (about 0.6 GB); no card is touched.

Usage (CPU only: TORCH_DEVICE_BACKEND_AUTOLOAD=0 HABANA_VISIBLE_DEVICES= in the environment):
  python3 make_encoder_refs.py <model dir> <clip.wav> <first sample> <samples> <out.bf16>
Writes `<out.bf16>` (tokens x decoder width, raw little-endian BF16) and prints the token count.
"""
import json
import os
import struct
import sys
import wave

import numpy as np
import torch
from safetensors import safe_open
from transformers import Gemma4AudioFeatureExtractor
from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4MultimodalEmbedder


def read_wav(path, first, count):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, "16-bit mono WAV"
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return x[first:first + count], rate


def main():
    model_dir, wav, first, count, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    proc = json.load(open(os.path.join(model_dir, "processor_config.json")))
    samples, rate = read_wav(wav, first, count)
    assert rate == 16000, "a 16 kHz clip"
    fe = Gemma4AudioFeatureExtractor(**{k: v for k, v in proc["feature_extractor"].items() if k != "feature_extractor_type"})
    f = fe([samples], sampling_rate=16000, return_tensors="np", return_attention_mask=True)
    feats = f["input_features"][0]
    mask = f["input_features_mask"][0].astype(bool)
    frames = int(mask.sum())
    feats = feats[:frames]

    torch.set_default_dtype(torch.bfloat16)
    acfg = Gemma4AudioConfig(**{k: v for k, v in cfg["audio_config"].items() if k not in ("architectures",)})
    tcfg = Gemma4TextConfig(**cfg["text_config"])
    tower = Gemma4AudioModel(acfg).eval()
    embed = Gemma4MultimodalEmbedder(acfg, tcfg).eval()
    torch.set_default_dtype(torch.float32)
    want = {}
    for name in sorted(os.listdir(model_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, name), "pt") as st:
            for k in st.keys():
                if k.startswith("model.audio_tower.") or k.startswith("model.embed_audio."):
                    want[k] = st.get_tensor(k)
    sd_t = {k[len("model.audio_tower."):]: v for k, v in want.items() if k.startswith("model.audio_tower.")}
    sd_e = {k[len("model.embed_audio."):]: v for k, v in want.items() if k.startswith("model.embed_audio.")}
    missing, unexpected = tower.load_state_dict(sd_t, strict=False)
    assert not unexpected, unexpected
    assert all("inv_timescales" in m for m in missing), missing
    missing, unexpected = embed.load_state_dict(sd_e, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    tower.to(torch.bfloat16)
    embed.to(torch.bfloat16)
    with torch.no_grad():
        x = torch.from_numpy(feats).to(torch.bfloat16)[None]
        m = torch.ones(1, frames, dtype=torch.bool)
        o = tower(x, m, return_dict=True)
        rows = embed(inputs_embeds=o.last_hidden_state)[0]
        keep = o.attention_mask[0] if o.attention_mask is not None else torch.ones(rows.shape[0], dtype=torch.bool)
        rows = rows[keep]
    b = rows.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
    open(out, "wb").write(b)
    print(json.dumps({"frames": frames, "tokens": int(rows.shape[0]), "width": int(rows.shape[1]), "out": out}))


if __name__ == "__main__":
    main()
