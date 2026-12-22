# Exact sampled verification with 64 candidates

These results describe a separate worker experiment. The integrated 0.0.3 worker uses its original full-row protocol.

No decode path ever used this readout, and its code (`engine/qwen4/direct/shortlist.rs`, the
`direct_shortlist` TPC kernels and their simulator case) was removed afterwards (#459). Integrating
it means restoring those files from the history and measuring the integrated worker on the card.

Qwen4-35B-A3B Direct reads 496,640 bytes for one BF16 vocabulary row.
The two-stage TPC path reads 768 bytes for the 64 candidates and their
metadata. The worker then sends at most 396 bytes of candidate data
over its local socket. These sizes exclude control frames. An ambiguous
draw also reads the original full row.

## Exactness boundary

The first stage partitions each row into 24 chunks. Each chunk returns its
64 best IDs, a bound on every omitted logit and a flag for any nonfinite
value, including one below the cutoff. The second stage merges the lists
and the bounds. The host reconstructs the original block and reduction
order. Threshold search, vocabulary order, absolute IDs, position, RNG
seed and draw logic agree with the full-row sampler.

For a draw to use the compact list, its support must fit entirely in the
list. A tie at the boundary can include more than 64 tokens. When the
first search cannot exclude the tail, the request owner asks for the
same live row before the worker can advance the model. Ambiguous signed
zeros at the maximum, extreme scores near the finite search sentinel
and unsupported parameters also use the full-row path. Malformed frames
and nonfinite rows fail closed.

The path covers sampled Direct K=0 and DFlash2 with a positive top-k
through 64. Unbounded or larger top-k, log probabilities, grammar,
penalty history, diagnostic draws and forced tokens keep their original
full vocabulary. The two kernel objects are authenticated as a pair.
An old kernel directory missing both objects continues to serve full
rows. A partial or modified pair fails authentication.

## Paired card screen

One Gaudi 2, one HTTP request at a time, native BF16 target, head and
KV, FP32 recurrent state, 4,096 allocated positions and the same DFlash2
checkpoint. A diagnostic build alternated full and compact selection
within the same loaded worker. It ran a forward and reverse pass plus
boundary and warmup checks in both K=0 and adaptive K=1,3,7 modes.

All 126 pairs matched on 7,332 output IDs per arm, including the
termination behavior and number of steps. There were 24 additional
full-row reads for tied or truncated support. The table uses the 40
eligible timed pairs per mode, top-k 5, 32 or 40, prompts of 33–512
tokens and 2,496 output IDs per arm per mode. Decode counts exclude the
first token. Rates use summed work and times. Client wall time runs
through the final streaming event.

| Target | Selection | Decode tokens/s | ms/step | Tokens/step | Median TTFT (ms) | Prefill tokens/s | Engine end-to-end tokens/s | Client tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 | Full | 182.76 | 12.239 | 2.237 | 52.50 | 1,059 | 144.20 | 144.01 |
| DFlash2 | Compact | 203.28 | 11.004 | 2.237 | 52.60 | 1,045 | 155.93 | 155.71 |
| K=0 in the same worker | Full | 132.61 | 7.541 | 1.000 | 51.39 | 1,065 | 111.58 | 111.47 |
| K=0 in the same worker | Compact | 136.51 | 7.325 | 1.000 | 51.43 | 1,060 | 114.19 | 114.07 |

DFlash2 accepted 1,358 of 2,694 proposals in 1,098 cycles on both arms.
Compact selection won 32 of the 40 eligible pairs with a median paired
decode improvement of 13.2%. Ten additional ineligible timed pairs in
each mode used full rows on both arms. Their median paired ratios were
1.0006 and 1.0003. The K=0 numbers here describe requests routed through
a loaded DFlash2 worker and cannot be compared to standalone CLI runs.

The worker reported 79.43 GiB planned HBM including 0.15 MiB of shortlist
scratch. Peak host RSS was 2,249,204 KiB. The transfer sizes above come
from the buffer layouts. Physical HBM traffic and active-engine samples
were unavailable for these requests.

## Host checks

The host tests cover all 65,536 BF16 encodings, extreme finite values,
ties, support boundaries, invalid device and socket data, request gates
and both authenticated kernels at one, two, four and eight rows. The TPC
simulator checks both stages against a CPU reference. In a separate
release-mode differential test against the original sampler, 100,000
full draws matched bit for bit. Across 50,000 input rows, compact
selection matched in 22,140 cases, requested a full row in 24,906 and
reported nonfinite input in 2,954. This deliberately adversarial mix
includes unsupported top-k values and is unsuitable for estimating the
fallback rate in production.

A separate run used the release build with no diagnostic switching.
Both K=0 and DFlash2 matched the original K=0 replies on 61 controls
and 3,570 IDs each, including body and text hashes and stop reasons.
DFlash2 step counts also matched both original DFlash2 controls. Across
50 timed cases including ineligible requests, the paired median decode
gain was 8.3% against the first original run and 3.6% against the second.
The new aggregate client rate was 145.82 tokens/s, between the originals
at 135.90 and 155.72. Workload and run order matter. The same-worker
comparison above best isolates the eligible path.
