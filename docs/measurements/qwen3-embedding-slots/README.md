# Qwen3-VL-Embedding-8B: 1 slot against 16

Card check of #1213: the embedding model `Qwen3-VL-Embedding-8B-Q8_0.gguf` (8,048,294,592 bytes) with `--parallel 1` and
`--parallel 16`, in BF16 and in FP8. **Slots change no vector, and 16 clients get about twice the texts a second.**

One card, native build of commit f3f465406f2b5016ee534a7e1a2e72c8abb6afa8, `--embed-batch 1024`, K/V and output layer in
BF16, no vision. The file stores Q8_0. The card format was named each time: `--precision bf16`, or `--precision fp8` with an
activation-scale table (`--fp8-act`). Every load reported the slots, the context and the format it was asked for.

## Speed

One text of 48 tokens a request, 160 requests, five rounds a load. Each cell has the medians of two loads.

| Weights | Clients | 1 slot, texts/s | 16 slots, texts/s | Gain | 1 slot, ms a request | 16 slots, ms a request |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 82.2, 81.6 | 83.3, 81.9 | none | 12.1, 12.2 | 11.9, 12.1 |
| | 4 | 86.8, 86.7 | 190.0, 185.1 | 2.2x | 46.0, 46.1 | 21.1, 21.2 |
| | 16 | 86.2, 85.1 | 185.3, 184.5 | 2.2x | 185.0, 186.9 | 90.2, 91.0 |
| FP8 | 1 | 97.1, 100.8 | 93.2, 100.5 | none | 10.2, 9.8 | 10.6, 9.9 |
| | 4 | 105.4, 107.2 | 185.8, 192.8 | 1.8x | 37.9, 37.2 | 21.0, 20.4 |
| | 16 | 104.8, 105.1 | 201.9, 203.7 | 1.9x | 152.5, 152.0 | 83.2, 83.0 |

Both sides had 65,536 tokens a slot. The loads ran 1, 16, 16, 1 slots on the same card, with a load of 16 x 4,096 in the
middle. The second load of each kind (`-b`) **only measured speed**. It compared no vectors.
Other jobs and a few builds ran on the host: its load was 35 to 70 on 160 threads.

With one slot every request is read by itself. With 16, up to 16 requests share a read, which is where the gain is from.

## Vectors

48 texts of 1 to 1,100 tokens in each pooling (last, mean, cls), and long texts. "Equal" means every bit.

| Load, slots x tokens | Weights | Texts equal to 1 x 65,536 | Long texts equal to 1 x 65,536 | Vectors compared within the load |
|---|---|---:|---|---:|
| 1 x 65,536 | BF16, FP8 | (reference) | (reference) | 1,351 each, all equal |
| 16 x 65,536 | BF16, FP8 | 144 of 144 each | 4,096, 8,192, 32,768 and 65,536 | 1,351 each, all equal |
| 16 x 4,096 | BF16, FP8 | 144 of 144 each | 4,096 | 1,348 each, all equal |

Within a load each text was read alone, twice, with all others in one request, in four shuffled orders and from 16 clients at
once. Then 16 clients mixed the poolings and one to three texts a request, with refused and abandoned requests between
them. Order, neighbours, other clients' options and their failures changed nothing.

BF16 and FP8 are different arithmetic, so their vectors differ from each other. Their quality against a 32-bit reference was
measured in #1205: mean cosine 0.99962 in BF16 and 0.99448 in FP8.

## The end of a slot

Four more loads, 1 x 4,096 and 16 x 4,096 in both formats. Each one read a text of 4,096 tokens and then refused 4,097 with

```json
{"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 4097, "n_ctx": 4096}
```

and the message that belongs to it. In each load 16 of 16 requests with the token id -1 were refused
with HTTP 400, `invalid_request_error` and the sentence that names this id. All four gave the bits of the
1 x 65,536 load of their format for the 38 texts up to 300 tokens (last pooling) and for the text of 4,096.

## Memory

| Tokens a slot | Weights | Weights, GB | K/V, GB | Scratch, GB | Card memory used, MiB | Host peak of the worker, GiB |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | BF16 | 15.141 | 0.604 | 2.231 | 17,953 | 8.8 |
| | FP8 | 8.657 | 0.604 | 2.441 | 11,974 | 8.4 to 8.8 |
| 65,536 | BF16 | 15.405 | 9.664 | 4.257 | 28,790 | 9.1 |
| | FP8 | 8.922 | 9.664 | 4.467 | 22,811 | 8.7 to 9.1 |

1 slot and 16 slots of the same length use the same card memory. An embedding text leaves nothing behind, so the requests take
turns in one K/V area. Only the length of a slot costs memory.

## Health

All 14 loads stopped by themselves on request with exit code 0 and drained. No fault line of either card in the kernel log, and
none in the engine logs.

## Repeat it

[slots/](slots) and [slot-end/](slot-end) hold the records as they were written: what the server said it loaded, every
check, the SHA-256 of every vector and all speeds. The records in `slots/` are from an
earlier version of the checker, which counted any HTTP 400 as a refusal and kept no error. For refusals only `slot-end/`,
made with the final version, is evidence. For another server of this file and format:

```bash
python3 tools/quality/check_embeddings.py --url $URL --slots 16 --precision bf16 --clients 16 \
  --long 4096 --same-as docs/measurements/qwen3-embedding-slots/slots/bf16-1x64k-a.json --rate
```

FP8 vectors also depend on the scale table, so an FP8 comparison needs the same one on both sides.

**Not covered:** contexts over 65,536 tokens, HBM traffic, images (#783), and slot counts other than 1 and 16 here
(#1205 ran 3). BF16 with 16 clients read 159.3 texts/s with 4,096 tokens a slot, against 185 with 65,536. That is one load, not
a comparison of slots, and its cause was not looked into.
