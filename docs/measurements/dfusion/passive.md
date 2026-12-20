# Direct DFusion passive learning

All eight profiles matched the target on code and prose. The largest
median increase in reply time was 0.45% on Qwen3.8 FP8 with DSpine for
prose. The largest increase in any one pair was 1.03% on Muse Glimmer
with its assistant. No examples were dropped in these completed runs.
The first FP8 seed run exposed a queue problem, described below.

This test measures the cost of collecting verified replies and training a
candidate while the user waits. Each profile starts with a new checkpoint.
The target and any supplied drafter are frozen. The evaluation interval is
long enough that no trial, promotion or rollback should happen during timing.

## Repeat the check

Use the [Direct setup](../../dfusion.md#start-and-resume) with one lane,
4,096 positions, BF16 KV and readout, `--no-vision` and `--prefix-cache 0`.
Use a different file per target, weight precision and proposal source. Add
the following flags. The open lock and short idle delay are for testing.

```sh
cases=docs/measurements/dfusion
args=(
  --dfusion-file "$RUN/test.dfusion" --dfusion-lock open
  --dfusion-modes passive --dfusion-source assistant
  --dfusion-threshold code=90%,prose=25% --dfusion-interval 8192
  --dfusion-overhead 1% --dfusion-idle-after 1s
  --dfusion-prompts "$cases/direct-practice.tsv" --dfusion-eval "$cases/direct-exam.tsv"
)
```

Pass `"${args[@]}"` to the server. The server must be private and have no
other traffic. Use a base URL without `/v1`. Add `--effort low` to the
timing command for Muse Glimmer.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --pairs 8 --max-tokens 192 \
  --wait-steps 30 --require-no-drops
```

Each task starts with one K=0 reference and one untimed bypass and enabled
pair. The following eight pairs alternate which request runs first. The
client compares every token with K=0. Code asks for a Rust function and
uses greedy decoding. Prose asks for a short story with temperature 0.6,
top-k 30, top-p 0.92, min-p 0.07 and seed 91234. The server gets an explicit
category on each enabled request.

Bypass keeps the native drafter when present. A cold seed has no active
head, so both sides use K=0. The measurement excludes startup, evaluation,
autonomous lessons and the effect of deploying a different proposal head.

## Latency

Wall time includes the HTTP round trip and reading the reply. Each percentage
is the median of eight changes within pairs, computed as
`100 × (enabled time / bypass time − 1)`. The range covers all eight wall
changes. Small negative values can arise from timing noise.

| Profile | Task | Bypass ms | Passive ms | Wall change | Wall range | Decode change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 DSpine | code | 477.38 | 477.60 | +0.06% | +0.01% to +0.09% | +0.06% |
| Qwen3.8 BF16 DSpine | prose | 2,747.35 | 2,755.65 | +0.30% | -1.58% to +0.33% | +0.31% |
| Qwen3.8 BF16 seed | code | 4,626.39 | 4,626.66 | 0.00% | -0.04% to +0.09% | +0.01% |
| Qwen3.8 BF16 seed | prose | 4,666.16 | 4,666.29 | +0.01% | -0.01% to +0.02% | +0.01% |
| Qwen3.8 FP8 DSpine | code | 327.30 | 327.52 | +0.06% | +0.02% to +0.08% | +0.07% |
| Qwen3.8 FP8 DSpine | prose | 1,572.98 | 1,580.16 | +0.45% | +0.10% to +0.50% | +0.46% |
| Qwen3.8 FP8 seed | code | 2,881.38 | 2,881.26 | -0.01% | -0.05% to +0.02% | -0.01% |
| Qwen3.8 FP8 seed | prose | 2,921.21 | 2,921.24 | 0.00% | -0.02% to +0.05% | 0.00% |
| Qwen4 BF16 DFlash2 | code | 628.74 | 629.48 | +0.13% | +0.01% to +0.26% | +0.14% |
| Qwen4 BF16 DFlash2 | prose | 1,388.54 | 1,387.99 | -0.02% | -0.57% to +0.31% | 0.00% |
| Qwen4 BF16 seed | code | 1,348.32 | 1,348.64 | +0.02% | -0.09% to +0.07% | +0.02% |
| Qwen4 BF16 seed | prose | 1,468.51 | 1,468.58 | -0.02% | -0.14% to +0.15% | -0.03% |
| Muse Glimmer BF16 DFlash2 | code | 1,636.90 | 1,638.40 | +0.07% | -0.19% to +0.57% | +0.08% |
| Muse Glimmer BF16 DFlash2 | prose | 4,500.34 | 4,522.86 | +0.14% | -0.21% to +1.03% | +0.14% |
| Muse Glimmer BF16 seed | code | 5,604.99 | 5,605.00 | 0.00% | -0.01% to +0.01% | 0.00% |
| Muse Glimmer BF16 seed | prose | 5,618.26 | 5,618.25 | 0.00% | -0.01% to +0.01% | 0.00% |

## Throughput and acceptance

The paired columns show bypass first, then passive. Each entry is a
median over the eight measured runs for its column. Prefill includes the
first generated ID. Decode throughput counts the remaining 191 tokens.
End-to-end throughput counts all 192. Prefill, accepted length (AL) and
proposal counts refer to the passive run. AL includes the target's guaranteed
token. The proposal counts exclude it.

| Profile | Task | Input tokens | Prefill ms | Prefill tok/s | Decode tok/s | End-to-end tok/s | ms/step | AL | Accepted / proposed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 DSpine | code | 38 | 35.89 | 1,059 | 433.37 / 433.13 | 402.20 / 402.01 | 29.38 / 29.40 | 12.733 | 176 / 217 |
| Qwen3.8 BF16 DSpine | prose | 37 | 36.02 | 1,027 | 70.47 / 70.25 | 69.89 / 69.67 | 28.53 / 28.62 | 2.011 | 96 / 697 |
| Qwen3.8 BF16 seed | code | 38 | 35.43 | 1,072 | 41.61 / 41.61 | 41.50 / 41.50 | 24.03 / 24.03 | 1.000 | 0 / 0 |
| Qwen3.8 BF16 seed | prose | 37 | 35.54 | 1,041 | 41.25 / 41.25 | 41.15 / 41.15 | 24.24 / 24.24 | 1.000 | 0 / 0 |
| Qwen3.8 FP8 DSpine | code | 38 | 26.64 | 1,426 | 636.73 / 636.27 | 586.63 / 586.22 | 20.00 / 20.01 | 12.733 | 176 / 217 |
| Qwen3.8 FP8 DSpine | prose | 37 | 26.75 | 1,383 | 123.59 / 123.02 | 122.06 / 121.51 | 18.85 / 18.93 | 2.329 | 109 / 590 |
| Qwen3.8 FP8 seed | code | 38 | 26.09 | 1,456 | 66.91 / 66.91 | 66.63 / 66.64 | 14.95 / 14.94 | 1.000 | 0 / 0 |
| Qwen3.8 FP8 seed | prose | 37 | 26.21 | 1,411 | 65.99 / 65.99 | 65.73 / 65.73 | 15.15 / 15.15 | 1.000 | 0 / 0 |
| Qwen4 BF16 DFlash2 | code | 49 | 53.68 | 913 | 332.67 / 332.28 | 305.37 / 305.02 | 11.72 / 11.73 | 3.898 | 142 / 225 |
| Qwen4 BF16 DFlash2 | prose | 48 | 54.00 | 889 | 143.25 / 143.30 | 138.27 / 138.33 | 10.26 / 10.25 | 1.469 | 61 / 214 |
| Qwen4 BF16 seed | code | 49 | 52.23 | 938 | 147.46 / 147.42 | 142.40 / 142.37 | 6.78 / 6.78 | 1.000 | 0 / 0 |
| Qwen4 BF16 seed | prose | 48 | 52.40 | 916 | 134.97 / 134.95 | 130.75 / 130.74 | 7.41 / 7.41 | 1.000 | 0 / 0 |
| Muse Glimmer BF16 DFlash2 | code | 178 | 179.09 | 994 | 131.12 / 130.99 | 117.30 / 117.19 | 44.14 / 44.19 | 5.788 | 159 / 495 |
| Muse Glimmer BF16 DFlash2 | prose | 177 | 178.98 | 989 | 44.21 / 43.98 | 42.66 / 42.45 | 45.00 / 45.24 | 1.990 | 95 / 1440 |
| Muse Glimmer BF16 seed | code | 178 | 177.76 | 1,001 | 35.20 / 35.20 | 34.26 / 34.26 | 28.41 / 28.41 | 1.000 | 0 / 0 |
| Muse Glimmer BF16 seed | prose | 177 | 177.64 | 996 | 35.11 / 35.11 | 34.17 / 34.17 | 28.48 / 28.48 | 1.000 | 0 / 0 |

## Request controls and training

After the timed pairs, switch to `idle` mode and wait for the queue to drain.
Run the control check without a reasoning override.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --apis --max-tokens 32 \
  --wait-steps 40 --require-no-drops
```

Each API gets an independent target-only reference, a streamed opt-out and
a streamed opt-in. Chat Completions, Messages, Responses, Completions and
native completion all check the generated IDs, including tokens in reasoning
channels. The client also exercises invalid categories, contradictory
controls and non-boolean opt-ins. The BF16 DSpine run used the same protocol
in the test harness before the public command was added.

The first count includes warm-up and timed enabled requests. The second
includes the five additional enabled API replies. Both native drafters can
sample just a fraction of verified blocks. An unsampled block does not
increment the queue's drop counter. A label outside a DSpine shortlist
counts as an example. The HBM column is the startup plan for the entire
profile including reservations.

| Profile | After pairs | After API checks | API examples | HBM GiB |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 DSpine | 1,583 | 1,732 | 149 | 57.05 |
| Qwen3.8 BF16 seed | 3,438 | 3,593 | 155 | 52.33 |
| Qwen3.8 FP8 DSpine | 1,574 | 1,726 | 152 | 34.38 |
| Qwen3.8 FP8 seed | 3,438 | 3,593 | 155 | 29.84 |
| Qwen4 BF16 DFlash2 | 2,685 | 2,826 | 141 | 79.43 |
| Qwen4 BF16 seed | 3,438 | 3,593 | 155 | 78.28 |
| Muse Glimmer BF16 DFlash2 | 3,035 | 3,187 | 152 | 72.13 |
| Muse Glimmer BF16 seed | 3,438 | 3,593 | 155 | 67.01 |

### Rechecking collection after a fix

The initial Qwen3.8 FP8 seed test preserved every reply but collected
3,246 of 3,438 expected training examples. The drop counter accounted
for the missing 192. Notifications could wake the learner while the
producer was still handing off a reply. Grouping wake-ups for those
replies kept all 3,438 examples on a fresh run. The five streaming API
checks added 155, bringing the total to 3,593. The table uses the rerun.

On both the Qwen4 and Qwen3.8 FP8 seeds, a separate request entered the
queue while learning was paused. We enabled idle learning with one request
running and one waiting. Each waiting reply matched all 48 IDs of its
opt-out control. Neither changed any training, drop or label counters.

## Limits

Timing and token counts are observations on one Gaudi 2 (tier A).
The HTTP results do not include physical HBM byte counters, engine overlap
or stall attribution. Eight pairs per task cannot establish a worst-case
overhead for arbitrary prompts, contexts, concurrency or hardware.
