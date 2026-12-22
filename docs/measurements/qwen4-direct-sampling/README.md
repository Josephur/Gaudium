# Sampled DFlash2 on the Direct Qwen4 server

See the [one-stream 0.0.3 comparison](single-stream.md) for the integrated greedy Direct benchmark. The sampled results below use a different baseline.

The Qwen4-35B-A3B worker now uses the same target sampler for each
committed row of a DFlash2 block as for a one-row request. Across 100
matched requests, median paired decode throughput improved
44.3% and client throughput improved
27.7%. All 6,432 output IDs matched K=0.
Total elapsed time through the final streaming event went from
60.63 to 44.81 seconds. The improvement depends on how
often a proposal matches the sampled token.

## How it works

The device verifies the candidate rows together. The parent samples
each valid target row in order at its original token position. It stops
when a choice differs from the next candidate, the output limit is
reached, the request is cancelled or an end token is chosen. No
rejected suffix consumes a draw. A sample can extend the accepted
prefix beyond the greedy match, or shorten it.

When those choices differ from the device's greedy IDs, the worker
updates the committed IDs, acceptance index and next cursor before
the drafter resumes. The parent checks its choices against the block
it receives back. Penalties, grammar, forced tokens, log probabilities
and explicit K=0 requests still use one-row target picks. The
standalone greedy CLI, Wave, and Qwen3.8 are unchanged.

## Measured speed

One Gaudi 2 HL-225, one lane, 4,096 positions. Both arms used the
same loaded Qwen4-35B-A3B alias with BF16 target, experts, readout,
KV and DFlash2, FP32 recurrent state, eight-row draft blocks, the
Reports MME image, Observer NIC profile and SDK `6181e1fd`. The
worker reserved 72.27 GiB in both arms. Both use the 32-row prompt path
from `0ac5f736`. That isolates sampling from changes to prefill.

| Group | Pairs | K=0 tok/s | DFlash2 tok/s | Paired decode change | Paired client change | Faster at client |
|---|---:|---:|---:|---:|---:|---:|
| Five prompts at three settings | 60 | 134.29 | 273.05 | +102.9% | +41.0% | 60 |
| Length boundaries | 24 | 127.70 | 144.89 | +13.7% | +2.5% | 12 |
| Four additional prompts | 16 | 126.36 | 160.66 | +25.8% | +23.5% | 14 |
| All | 100 | 133.04 | 184.55 | +44.3% | +27.7% | 86 |

Medians across replies follow. Decode excludes the first token. Wall
includes the first token and prefill. Client covers the loopback HTTP
request through the last response event. AL includes the new target
token and clips the last block to the output limit. Estimated bandwidth
counts logical dense, draft and routed weight bytes divided by elapsed
decode time, relative to 2,450 GB/s. Physical bandwidth and compute
engine busy intervals were unavailable.

| Method | TTFT ms | Prefill tok/s | Decode tok/s | Wall tok/s | Client tok/s | ms/step | AL | Est. GB/s (% peak) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K=0 | 59.77 | 754 | 133.04 | 119.47 | 119.32 | 7.52 | 1.00 | 885 (36.1%) |
| DFlash2 | 61.19 | 732 | 184.55 | 150.26 | 149.95 | 11.70 | 2.09 | 896 (36.6%) |

Mean milliseconds per reply after the first token follow. The last
column includes time outside submissions, such as transferring target
rows and running the sampler in the parent. The first draft belongs to
the prompt phase. Counters cover 2,764 verification steps and
3,568 accepted proposals out of 7,028.

| Method | Target | Drafter | Outside submissions | Total |
|---|---:|---:|---:|---:|
| K=0 | 421.10 | 0.00 | 64.93 | 486.03 |
| DFlash2 | 237.45 | 27.23 | 60.96 | 325.64 |

## Method and controls

Each of two fresh servers received two warmup pairs followed by two
passes over 25 settings. We reversed the prompt order between passes
and between servers and alternated which method ran first. Each pair
shared its sampling parameters, prompt, seed, and reply budget.
Streaming enabled token IDs, progress and per-token timings. These
measurements exclude model loading. Prompt caching, reasoning,
previews, Radar and Mind Reader were disabled during timing.
Observatory recorded the routed experts on every decode step.

* Five prompts covered a TSV parser, a proof about odd numbers, a
  JSON array of planets, a short story and summarizing records. Each
  used 72 tokens at each of three temperature, top-k, top-p settings
  (1, 0, 1), (0.65, 32, 0.9) and (0.25, 5, 0.99). Seeds started at
  12731 and increased by one per setting.
* Six fixed-length prompts used 33, 47, 64, 65, 128 and 512 tokens,
  temperature 0.76, top-k 32, top-p 0.93, seed 45 plus prompt length
  and a 24-token reply.
* Four additional prompts asked for a hiking plan, a poem, a
  probability calculation and a SQL query. They used temperatures
  0.8, 1, 0.6 and 0.55, seeds 8379 to 8382, top-k 40, top-p 0.95
  and a 96-token budget.

A separate 90-response functional run included 31 seeded verification
cases and two penalty controls. All 1,464 verified output positions
matched their one-row references. The checks covered 1,235 routing
samples, 556 Radar maps, 8,960 probe values, 502 previews and
cancellation recovery. Server teardown left the reset counter unchanged.

[Exact top-64 selection and full-row fallback](top64.md) covers the paired
kernel objects the served worker now uses for eligible sampled rows, and
their measurements.
