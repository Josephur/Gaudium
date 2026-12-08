# Enqueue-ahead `K = 0` for Gemma 4 greedy steps

Refs #289. The Gemma 4 serial (non-speculative, non-lane) decode loop was a host round trip
per token. It now takes the same enqueue-ahead loop as Qwen (`verified/step_ahead.bend`,
unchanged): the next step is queued while the current one runs and reads its token on the
card through parity bindings (`ids`/`tokens` swapped, a second cursor `cursor_b`). Sampled
requests still sample on the host and keep the plain loop.

## Card measurements

One HL-225, driver 1.24.2, `--generate` (one process per arm), `--k0-pipeline 0` (plain)
against `--k0-pipeline 1` (ahead) in the same binary, context 16,384, BF16 weights and KV.
256 generated tokens after a 38-token templated prompt, medians of three rounds (E4B) /
two rounds (31B); the rounds of a cell agree to 0.1 %.

| Model | Plain loop | Enqueue-ahead | Gain |
|---|---:|---:|---:|
| Gemma 4 E4B | 152.7 tok/s (6.55 ms/step) | 158.8 tok/s (6.30 ms/step) | **+4.0 %** |
| Gemma 4 31B | 32.38 tok/s (30.89 ms/step) | 32.70 tok/s (30.59 ms/step) | **+1.0 %** |

The saving is 0.25 to 0.30 ms per step on both sizes: the host round trip the baseline
(#332) measured at 0.51 ms median gap on this family, of which the enqueue-ahead loop hides
about half. A 3,935-token prompt decoding 255 tokens across the 4,096-row bucket boundary
gains the same (+4.3 %: 152.0 to 158.6 tok/s); a bucket compiled on first use is excluded
from decode time in both loops.

End of answer: a 23-token answer that ends at EOS takes 152.7 ms (plain) against 153.6 ms
(ahead) of decode time — the step queued behind the EOS step is drained, and at this length
the drain is inside round noise (under 1 ms, not a full 6.6 ms step, because the drain waits
only for the remainder of a step that was launched one token earlier).

## Token identity

Greedy ahead against the plain loop of the same binary (`--dump-tokens`, exact match of
every generated id):

- 256 tokens after a 38-token templated prompt (E4B);
- a 23-token answer ending at EOS, then the same request again (E4B);
- 255 tokens after an 11,735-token prompt, and 255 tokens (`--no-eos`) after a 3,935-token
  prompt, crossing the 4,096-row recipe bucket with two buckets in flight (E4B);
- an image prompt (`number.png`, `--chat`): the same four decode tokens and EOS (E4B).

Prefill is unchanged, so TTFT is the plain loop's (38-token prompt: 11.5 ms both arms;
3,935-token prompt: about 13,735 tok/s both arms).

## Reproduce

```sh
gaudium --generate --model <models>/gemma-4-E4B-it \
  --kernels <kernels> --cache-dir <recipe-cache> --max-ctx 16384 --k0-pipeline <0|1> \
  --prompt-file gemma_prompt.txt --max-new 256 --dump-tokens
```
