"""Reference soft tokens of the raw-sample audio form (Gemma 4 12B): frames of the clip in BF16, the
weightless RMS norm and the embedder's projection, each rounded to BF16 where the model rounds.

  python3 make_raw_refs.py <model dir> <clip.wav, 16 kHz mono 16-bit> <first sample> <samples> <out.bf16>

Writes tokens x width, raw little-endian BF16.
"""
import glob, json, struct, sys, wave

import numpy as np

NAME = "model.embed_audio.embedding_projection.weight"


def projection(model):
    for path in sorted(glob.glob(model + "/*.safetensors")):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            entry = json.loads(f.read(n)).get(NAME)
            if entry:
                a, b = entry["data_offsets"]
                f.seek(8 + n + a)
                raw = np.frombuffer(f.read(b - a), dtype="<u2")
                return (raw.astype(np.uint32) << 16).view(np.float32).reshape(entry["shape"])
    sys.exit(f"{model} has no {NAME}")


def bf16(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16).view(np.float32)


def main():
    model, clip, first, count, out = sys.argv[1:]
    w = projection(model).astype(np.float64)
    width = w.shape[1]
    f = wave.open(clip)
    assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
    x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    x = x[int(first) : int(first) + int(count)]
    rows = -(-len(x) // width)
    x = bf16(np.pad(x, (0, rows * width - len(x))).reshape(rows, width)).astype(np.float64)
    normed = bf16((x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)).astype(np.float32))
    y = bf16((normed.astype(np.float64) @ w.T).astype(np.float32))
    (y.view(np.uint32) >> 16).astype("<u2").tofile(out)
    print(json.dumps({"tokens": rows, "width": w.shape[0], "out": out}))


if __name__ == "__main__":
    main()
