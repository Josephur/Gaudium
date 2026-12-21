# Independent K=0 sampling on Qwen4 Direct

This experiment used a separate batch worker. The 0.0.3 integration retains the release worker protocol for DFusion.

An identical prompt, seed and sampling configuration must produce the same
tokens regardless of lane number, neighboring requests or the order of
admission. The old batch worker mixed the physical lane into its random
seed. Its local distribution also differed from the single-request picker
and it dropped settings such as minimum probability.

## Execution and accounting

The Qwen4 Direct batch CLI and HTTP worker now use the same picker as the
one-request target. Each request has its own random cursor. Prefill reads
a prediction only from its last real row. A plain greedy request reads
just its token. Plain temperature draws run on worker CPU threads. The
request owner processes grammar, history penalties, logit bias, forced
tokens, log probabilities and diagnostic checks from a complete row of
248,320 BF16 logits when needed. A row consumes 496,640 bytes.

The private worker protocol is `Q4BATCH3`. Start both ends with the same
binary. For owner-selected draws the host checks the unmodified argmax,
updates only the matching picker and checks the emitted token against the
one it accepted. A request-level rejection releases that lane. A broken
protocol terminates the session. Completion accounts for the token IDs
already delivered. Decode launch counts exclude prompt work.

## Single-card check

Qwen4-35B-A3B Direct, BF16 dense, experts, head and KV, FP32 recurrent
state, K=0, 4,096 positions, no prefix cache. A one-request K=0 worker
provided serial references. The eight-lane worker ran serial controls
and three concurrent waves. The same 64-bit seed applied on every lane.
The suite included greedy, full-vocabulary sampling, top-k 32, 128 and
129, minimum probability, bias, repetition, presence and frequency
penalties, strict JSON schema and top log probabilities. The schema
intentionally disagreed with the prompt.

All eight reference cases matched by token and requested log
probabilities. The suite checked 49 distinct successful or cancelled
request IDs. It compared the cancelled prefix with the serial control,
checked the other lanes through completion, then reused the released
lane for a different request. The out-of-range minimum probability
probe returned an explicit HTTP 503 error before any tokens. That
status reflects engine-level rejection.

| Concurrent wave | Peak occupied lanes | Output tokens | Client wall (s) | Aggregate output tokens/s |
|---|---:|---:|---:|---:|
| Mixed | 8 | 137 | 1.981 | 69.16 |
| One cancellation | 8 | 125 | 1.985 | 62.98 |
| Refill | 8 | 137 | 1.967 | 69.66 |

These are whole-wave client rates including prompt work and streaming.
The short, heterogeneous requests test isolation. The planned HBM was
68.39 GiB including weights (65.28 GiB), KV (0.81 GiB), recurrent buffers
(1.66 GiB), scratch (310.7 MiB) and other storage. Peak host RSS was
1,221,108 KiB. The client did not measure physical memory transactions
or engine active time.

## Batch alias admission

A long or multi-lane Direct Qwen4 alias now checks the effective
lane count and per-lane context at registration and again when
opening its worker. The worker receives the same dimensions used to
plan HBM. A mismatched plan, non-BF16 selection, drafter, media,
expert cache, PLE override, prefill snapshot or unsupported scheduling
option fails admission. Independent lanes cannot use the token-only
prefix store. The alias disables those slots and releases the associated
reservation. Other aliases keep their own settings.

The same eight-lane test ran with these checks and the standalone
batch shutdown guard. All 49 response IDs passed. Replaying the raw
streams confirmed that the eight controls, mixed wave and recovered
wave matched the original single-lane tokens, requested log probabilities,
visible text, reasoning and stop reasons. The shortened stream matched
its reference prefix, its seven neighbors matched their complete
references and a new request reused the cancelled slot.

| Wave | Output tokens | Client tokens/s | Median first prediction at client (ms) | Input tokens per lane-second | Decode tokens per lane-second | ms per decode token |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 137 | 70.15 | 704.7 | 53.64 | 43.95 | 22.76 |
| One cancellation | 125 | 64.13 | 712.9 | 53.48 | 44.50 | 22.47 |
| Refill | 137 | 69.66 | 726.2 | 53.44 | 42.61 | 23.47 |

The client times its first event reporting a prediction. Per-lane
rates divide token counts by summed engine times. The first output
belongs to prefill and each decode step commits one token. Planned
HBM stayed at 68.39 GiB. Peak host RSS was 1,221,636 KiB. All six
ECC readings were zero before and after the run. The small differences
between the two tests do not establish a speed change.

## Reproduce

Run the parser tests offline first. For the live check use a loopback
HTTP server on the intended port, with the same model alias and settings
in each run. Use an empty output path for each invocation. Run the
single-request control and the eight-lane worker in succession, fully
draining and closing the first worker before loading the second.

```bash
check=tools/quality/sixlet/mixed_sampling.py
python3 -B tools/quality/sixlet/test_mixed_sampling.py
python3 -B "$check" --dry-run
# Single-lane K=0 alias
python3 -B "$check" --base "$base" --model "$alias" --serial-only --out "$work/serial"
# Eight-lane K=0 alias, after switching servers
python3 -B "$check" --base "$base" --model "$alias" --reference "$work/serial" --out "$work/batch"
```

Keep the raw streams and generated records outside the source tree.
