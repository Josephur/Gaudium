# Exact sampled verification with 64 candidates

The served Qwen4 Direct worker uses this path for sampled K=0 and DFlash2
requests ([served result](#served-worker)). The paired card screen further
down is the separate worker experiment that first measured it.

## Served worker

One Gaudi 2, one HTTP request at a time, native BF16 target, head and KV,
FP32 recurrent state, 4,096 positions, one lane, the token plan and the same
DFlash2 checkpoint. The same build served three fresh server loads in turn:
with both shortlist kernels, without them (every host-sampled row read in
full), and with them again. Each load ran the paired sampled screen: 25 timed
settings twice, boundary, penalty and grammar controls, and a cancelled
request followed by a recovery request. Each pair ran K=0 and DFlash2 with
the same seed.

All 122 requests returned the same IDs, text and stop reason on all three
loads, and DFlash2 matched K=0 in every pair. Step counts and acceptance were
identical (1,798 of 3,504 drafts in 1,368 steps).

| Load | Target | Decode tokens/s | ms/step | Median TTFT (ms) | Prefill tokens/s | Client tokens/s |
|---|---|---:|---:|---:|---:|---:|
| Shortlist | DFlash2 | 200.35 | 11.551 | 49.69 | 875 | 151.24 |
| Full rows | DFlash2 | 169.76 | 13.633 | 49.81 | 874 | 130.68 |
| Shortlist again | DFlash2 | 207.78 | 11.139 | 49.51 | 876 | 155.76 |
| Shortlist | K=0 | 135.68 | 7.370 | 48.39 | 898 | 122.41 |
| Full rows | K=0 | 128.32 | 7.793 | 48.39 | 894 | 113.81 |
| Shortlist again | K=0 | 137.31 | 7.283 | 48.24 | 898 | 124.63 |

Decode rates sum work and time over the 50 timed pairs. TTFT, prefill and
client rates are medians. On the 40 eligible timed pairs (top-k 5, 32 or 40),
the median paired DFlash2 decode ratio was 1.132 against full rows for both
shortlist loads; K=0 gained 3.3% and 3.9%. The 10 ineligible timed pairs
(top-k 0) moved by under 0.6%.

The final `timings` of each reply count the rows: `shortlist_rows` were drawn
from the 64 candidates, `full_rows` were read in full. On each shortlist load
the 88 eligible requests drew 5,224 rows from the shortlist and read 40 in
full after an ambiguous draw. The 34 ineligible requests (top-k 0 or above
64, penalties, grammar) read all their 1,876 rows in full. Without the
kernels, all 7,140 rows were read in full. The plan held 79.43 GiB of HBM
including 0.15 MiB of shortlist scratch. Peak host RSS was 2.27 GB with the
shortlist and 2.25 GB without it. Physical HBM traffic and engine activity
were not sampled.

The alias without a drafter runs the standalone K=0 worker, which uses the
same exchange with a one-row shortlist. Two fresh loads of that alias, with
and without the kernels, served the same 35 sampled cases twice each. All 70
replies had the same IDs. With the kernels, 2,704 rows came from the
shortlist and 1,156 rows of ineligible requests were read in full; the
eligible requests needed no full-row fallback. On the 40 eligible timed
requests, the median paired decode ratio was 1.032; on the 10 ineligible
ones it was 0.986, the spread between two loads. Summed timed decode went
from 149.72 to 153.53 tokens/s. The plan held 65.61 GiB of HBM including
0.02 MiB of shortlist scratch.

## What is read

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

## Paired card screen (separate worker)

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
