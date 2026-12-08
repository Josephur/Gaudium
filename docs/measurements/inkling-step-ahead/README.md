# Enqueue-ahead `K = 0` for Inkling 2 greedy steps

Refs #289. The Inkling 2 plain (non-speculative, non-lane) decode loop was a host round
trip per token. It now takes the same enqueue-ahead loop as Qwen and Gemma 4
(`verified/step_ahead.bend`, unchanged): the next step is queued while the current one runs
and reads its token on the card through parity bindings (`ids`/`tokens` swapped, a second
cursor `cursor_b`). The speculative/MTP loop stays single-flight — pipelining it would
need acceptance prediction, not pipelining — and sampled requests keep the plain loop in
this slice.

One accounting difference from the other engines: prefix reuse records a row as written
when its step launches (`reuse.will_write` at launch, not at collection), because a step
queued behind the end of an answer still writes its row while its token is dropped.

## Card measurements

One HL-225, driver 1.24.2, `--generate` (one process per arm), `--k0-pipeline 0` (plain)
against `--k0-pipeline 1` (ahead) in the same binary, Inkling 2 Mini, BF16 weights and KV,
context 16,384. 255 generated tokens after a 54-token chat prompt, two rounds per arm;
the rounds of a cell agree to 0.1 %.

| Case | Plain loop | Enqueue-ahead | Gain |
|---|---:|---:|---:|
| 255 tokens, 54-token prompt | 87.8 tok/s (11.39 ms/step) | 90.9 tok/s (11.00 ms/step) | **+3.5 %** |
| 255 tokens across the 4,096-row bucket (3,916-token prompt) | 87.4 tok/s (11.44 ms/step) | 90.8 tok/s (11.02 ms/step) | **+3.9 %** |
| 154-token answer ending at EOS | 87.7 tok/s (11.40 ms/step) | 90.2 tok/s (11.09 ms/step) | **+2.8 %** |

The saving is 0.31 to 0.42 ms per step. The EOS answer already includes the drain of the
step queued behind its last token. Prefill is unchanged (54-token prompt: about 524 ms
both arms; the 3,916-token prompt: about 116 tok/s both arms).

## Token identity

Greedy ahead against the plain loop of the same binary (`--dump-tokens`, exact match of
every generated id): the 255-token case above; the bucket-crossing case (two recipe
buckets in flight); a 154-token answer ending at EOS; a 63-token short answer. All equal.

## Reproduce

```sh
gaudium --generate --chat --model <models>/Inkling-2-Mini \
  --kernels <kernels> --cache-dir <recipe-cache> --max-ctx 16384 --k0-pipeline <0|1> \
  --prompt-file prompt.txt --max-new 256 --dump-tokens
```
