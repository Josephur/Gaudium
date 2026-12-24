# Qwen4 Direct batch qualification

See [batch capacity and latency](capacity.md) for the 8, 16, 32 and 64-lane runs.

## Sparse attention over multiple KV chunks

The pinned score kernel processes 1,024 block keys per index point and four tokens per block. A one-point grid covered only the first 4,096 positions. The selector could then read scores that the current query had never produced. Each lane now dispatches one point per KV chunk, packed into at most 24 boxes. The last box can be partial. The query itself still has two KV groups, independent of how many chunks the cache holds. Only the K and V writes use the chunk derived from the cursor.

The host tests cover every context multiple from 4,096 through 1,048,576. They check the index grid and reject invalid strides, cursor aliases and scalar words. Both state parities also bind the real two-lane graph for three, 33 and 65 chunks. The context limit in the contract does not imply enough device memory for every configuration.

### Initial card screen

Single HL-225, Qwen4-35B-A3B Direct, BF16 weights, head and KV, FP32 recurrent state, greedy K=0, one active lane in a two-row program. Each request starts with fresh state and exactly 8,192 prompt tokens, with a 32-token reply budget in a 12,288-token allocation. Each prompt asks for a different five-digit key among distractors. The matching key starts at position 782, 4,053 or 7,321. No prefix hits.

| Measurement | Original score grid | Corrected grid and compact query |
|---|---:|---:|
| Correct number as the sole numeric answer | 2/3 | 3/3 |
| Correct number alone or in one Markdown wrapper | 1/3 | 3/3 |
| Bare digits only | 1/3 | 0/3 |
| Median time to first token | 69.62 s | 69.52 s |
| Median prefill rate | 117.7 tok/s | 117.8 tok/s |
| Mean complete step | 8.50 ms | 8.49 ms |
| Planned model and scratch | 66.59 GiB | 66.59 GiB |
| Peak host RSS | 1,213,436 KiB | 1,232,836 KiB |

The control used the original numerical path with device ownership and live reporting repaired. The corrected build also stops at the chat terminator. It returned each key in bold and stopped after eight tokens. Two control replies exhausted their 32-token budgets, and the third continued two tokens past the chat terminator. These different reply lengths make the short decode and wall rates unsuitable for a performance claim. This screen checks correctness. It does not qualify longer contexts or measure physical HBM traffic.

## One active lane with consecutive prompt rows

The original single-request batch path reserved a second lane and advanced
one input token per submission. With `--q4-direct-batch --lanes 1`, the
new path binds a one-row decode program and prompt programs to one set of
weights and persistent state. It selects the widest complete tile still
needed, then uses smaller tiles for the remainder. The usual widths are
64, 8 and 1. A tighter budget can select 32 in place of 64 or omit a
width. A step advances the state parity once and passes the final real
row as the next replay slot. Only that row can predict the next token.
Two or more lanes retain their independent cursors.

A wide prompt also has to fit the runtime's completion window. Memory
alone admitted a 64-row panel at the native context, but its single
indexer product needed 256 descriptor tiles. Preparation failed before
generation. With the standard BF16 descriptor geometry, the product
plus its outgoing signal must stay below 128 increments. The planner
screens this before allocation. With one product per layer and a
4,096-token context granularity, 64
rows fit through 507,904 positions, and 32 rows through 1,032,192.
Eight rows fit this check at 1,048,576 positions. The striped
indexer described below also admits larger steps at this capacity.
The memory check still applies independently.

Every width must have the same persistent layout and packed weight
catalog. The peak workspace is the maximum across widths. The grouped
expert staging uses the actual 64 slots of eight rows per list. Unused
graph views never receive device addresses. At 8,192 input tokens this
reduced the plan from 78.43 to 70.91 GiB, with all 24 output IDs unchanged.

### Card results

One HL-225, Qwen4-35B-A3B Direct, BF16 dense, routed, output and cache
tensors, FP32 recurrence, greedy K=0, AL 1, no drafter. The control is
the corrected score grid above with one active lane in a two-row
program. Three fresh prompts at each length put the key near 10%, 50%
and 90%. Each had 32 reply positions reserved, rounded up to a multiple
of 4,096 for allocation. No prefix cache. TTFT and input rate are medians.
Decode excludes the first output per request and combines the remaining
rows. Wall rate divides all output IDs by the whole generation loop,
including prefill and excluding model load. The short answers make these
decode figures sensitive to a single slow step.

| Input | Program | TTFT (s) | Input tok/s | Decode tok/s | Decode ms/step | Wall output tok/s | Plan (GiB) | Peak RSS (KiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | Control | 69.517 | 117.8 | 67.84 | 14.741 | 0.115 | 66.59 | 1,232,836 |
| 8,192 | Packed | 7.120 | 1,150.5 | 78.78 | 12.694 | 1.100 | 70.91 | 1,336,656 |
| 32,768 | Control | 290.266 | 112.9 | 71.58 | 13.971 | 0.023 | 67.70 | 1,252,156 |
| 32,768 | Packed | 27.800 | 1,178.7 | 120.71 | 8.284 | 0.240 | 71.55 | 1,363,520 |
| 131,072 | Packed | 116.182 | 1,128.2 | 120.18 | 8.321 | 0.052 | 74.12 | 1,464,444 |
| 262,144 | Packed | 247.474 | 1,059.3 | 43.85 | 22.806 | 0.024 | 77.53 | 1,600,184 |

All twelve packed requests retrieved the correct key and stopped at the
terminator. Bare digit counts were 0/3, 2/3, 3/3 and 3/3, respectively.
The other four responses used one Markdown wrapper. At 8,192 and 32,768,
all 44 output IDs matched the corrected control. The two longest runs
are retrieval screens without paired controls. All three 262,144-token
requests used a 266,240-token allocation and emitted five digits and EOS.
Their decode times were 83, 77 and 182 ms. Separately, the eight short
coding, math, JSON and tool cases matched all 348 IDs of the single-row
BF16 target. Both scored 5/8 strict and 6/8 for content. The two missing
answers were a math case and a tool call. One more answer failed formatting.

### Full vocabulary comparison

A diagnostic build read the complete BF16 output plane after each prompt
submission. The 1,723 input IDs comprised a 16-token prefix and all but
the final target ID of a fixed 1,708-token continuation. The program
consumed 26 panels of 64 rows, seven of eight and three of one. We checked
the submitted token IDs against the original ID sequence, aligned row 15 with
the first target and checked a digest of every saved row before scoring.

All 1,708 rows matched the teacher-forced single-token Direct K=0 run,
including all 424,130,560 BF16 logits. Both arms had mean NLL 1.293488868
nats per token, perplexity 3.645483 and 1,176 correct top predictions.
The perplexity ratio was 1.0 and both KL directions were zero. The
diagnostic downloads are excluded from the timing table.

### Where the time went

A separate instrumented 8,192 run reproduced the 24 output IDs. Prompt
steps 32 through 127, excluding one instrumented queue trace at step 120,
gave a median 54.076 ms per 64 rows. Input work took 1.780 ms, the runtime
52.292 ms including 50.757 ms to drain, and output work under 0.001 ms.
Medians are independent. Count 3 MiB for each of the 9,934 active routed
descriptors and count each distinct byte of other weights once
(4,638,015,488 bytes). This gives 35.89 GB per step, or 664 GB/s
(27.1% of 2,450). The separate operand census below counts repeated
views as well.

Across both sequential sections at step 120, queue timestamps covered
51.314 ms. Of that, 1.294 ms had neither queue, 1.481 ms MME alone,
7.216 ms TPC alone and 41.323 ms both. Queue intervals include waits.
Physical engine utilization and HBM transaction counters were unavailable.

## Optional 128-row prompt steps

Use `--q4-direct-batch --lanes 1 --q4-prompt-128` and the matching
`direct_rows_place_gaudi2.o` object. This is a greedy BF16 target
path for Qwen4-35B-A3B. It runs 128 consecutive real positions, commits
the FP32 GDN and convolution state at the exact final position, then
uses eight-row and single-row replay steps for the tail. It never adds
padding tokens to the state. Decode remains one row per step.
Other lane counts refuse the option.

A panel partitions 40 layers into four synchronous programs. Each
layer routes 1,024 assignments. With up to 256 distinct experts, at
most 352 slots of eight rows are needed. Six lists of 64 slots cover
the bound. The simulator checked seven routing patterns including
the maximum and rejected invalid IDs at both ends. The on-card tests
used the authenticated object. A direct join of all 128 embedding
writers exceeded the dependency bound in the first experiment.
Four writers per chain now leave a maximum of 32 predecessors at
the join. A first attempt to retain a 64-row replay panel alongside
the 128-row panel exhausted command pages at 135,168 positions. The
opt-in configuration keeps only the two smaller replay widths.

### Fresh retrieval

The configuration and three key depths match the 64-row measurements
above. Each request has 32 reply positions. Time to first token (TTFT)
and input throughput are medians. The last two columns give the
full planned footprint and maximum host resident set for the 128-row
run. Context capacity is rounded up to the next 4,096 positions.

| Input | Capacity | 64-row TTFT (s) | 128-row TTFT (s) | Input tok/s | HBM (GiB) | RSS (KiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 12,288 | 7.120 | 5.345 | 1,532.6 | 77.20 | 1,366,436 |
| 32,768 | 36,864 | 27.800 | 22.055 | 1,485.7 | 77.92 | 1,387,200 |
| 131,072 | 135,168 | 116.182 | 91.196 | 1,437.2 | 80.78 | 1,486,448 |
| 262,144 | 266,240 | 247.474 | 197.923 | 1,324.5 | 84.60 | 1,627,180 |

| Input | Weights (GiB) | KV (GiB) | State (GiB) | Scratch (MiB) | Decode ms/token | Decode tok/s | Output tok/s with prefill |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 65.28 | 0.27 | 0.86 | 8,259.6 | 6.990 | 143.06 | 1.4829 |
| 32,768 | 65.31 | 0.81 | 0.86 | 8,414.3 | 11.904 | 84.00 | 0.3009 |
| 131,072 | 65.40 | 2.98 | 0.86 | 9,033.0 | 8.009 | 124.87 | 0.0658 |
| 262,144 | 65.53 | 5.87 | 0.86 | 9,858.0 | 12.728 | 78.57 | 0.0303 |

The footprint includes additional layout and runtime allocations.
Decoding excludes the first token of each reply. Only 15 to 21 tokens
per length follow the first tokens, so these rates do not establish
a decode speedup. All 12 requests retrieved the correct key, including
four with Markdown emphasis. All 80 output IDs and stop conditions matched
the 64-row control. All 348 IDs on the eight short tasks also matched
the one-row control, including its existing math and tool-call errors.
The same teacher-forced test as above reproduced all 424,130,560 BF16
logits exactly with 13 full 128-row panels followed by seven eight-row
panels and three single rows. Perplexity ratio was 1, with zero KL and
zero change in mean negative log likelihood.

### Timing breakdown

A separate trace at 8,192 tokens matched all 24 output IDs. The median
over 176 prompt steps was 82.284 ms per 128 rows. Input preparation
took 2.386 ms and runtime submission and completion 79.913 ms, including
78.911 ms waiting for completion. Setup took 0.488 ms, checking 0.224 ms
and gaps 0.222 ms. Medians are independent. The 15,635 active routed
descriptors at 3 MiB apiece plus 4,638,015,488 distinct bytes of other
weights give 53.82 GB per step, 654.1 GB/s or 26.7% of nominal bandwidth.

One traced step covered 647 dispatches across the four sections.
The 79.767 ms span comprised 1.128 ms with neither queue covered,
1.337 ms MME only, 10.887 ms TPC only and 66.416 ms with both.
Intervals attributable solely to the routed expert work spanned
32.160 ms. A further 9.999 ms mixed expert and other operations.
Queue timestamps include waits. Physical HBM transactions and engine
active cycles were unavailable.

### Repeated matrix operands

At 12,288 positions the two traces above can also be compared by summing
the byte lengths of all bound matrix B views, including repeated use of
the same storage. Both state parities gave the same counts. The first
column of byte totals covers non-routed weights in BF16-output products
and paired reductions. The second covers B views in FP32-output products,
including attention inputs. The total adds the active routing estimate
from the corresponding trace.

| Rows | Weight views (bytes) | FP32 product B views (bytes) | Total (GB/step) | GB/s | Share of 2,450 GB/s |
|---:|---:|---:|---:|---:|---:|
| 64 | 7,668,400,128 | 2,859,991,040 | 41.78 | 772.6 | 31.5% |
| 128 | 15,336,800,256 | 5,767,168,000 | 70.29 | 854.2 | 34.9% |

These are logical operand rates. They omit A and C, TPC reads and writes,
cache effects and any internal rereads of a bound view. Neither accounting
method measures the physical HBM transaction rate.

## Reusing scratch between prompt sections

The single-lane batch owner runs one program at a time. The one-row and
eight-row programs can gather keys and values into their working space.
This removes a persistent reservation sized for 64 rows. The 128-row
program can also release local buffers at the end of each ten-layer
section. A tensor crossing a section boundary keeps its backing storage
through its last consumer. Views of one allocation share the union of
their lifetimes. Host inputs and outputs stay live for the whole step.
The request reset still clears IDs and state when there is no persistent
gather region.

The 36,864-position Qwen4-35B-A3B Direct run used the same BF16 weights,
head and KV, FP32 recurrent state, greedy decoding and one lane as above.
The full plan fell from 77.92 to **69.44 GiB**. Scratch fell from 8,414.3
to 2,451.2 MiB. The rest of the saving comes from dropping the fixed
gather reservation. The layout still used 65.31 GiB of weights, 0.81 GiB
of KV and 0.86 GiB of state. Peak host RSS was 1,388,272 KiB.

Three fresh 32,768-token prompts with a 32-token reply budget retrieved
all three keys and matched all 20 output IDs and stop flags. Median time
to first token was 21.859 s versus 22.055 s above. Aggregate prefill was
1,495.7 tok/s. The 17 subsequent decode steps averaged 8.48 ms, or
117.9 tok/s, with one emitted token per step. Including prefill, output
averaged 0.304 tok/s. These short replies establish recall and footprint.

Two passes over 20 shorter held-out prompts in that process matched
the single-row reference on all 1,904 generated IDs and stop flags,
including existing errors. Median first token was 220.7 ms. Aggregate
rates were 832.0 input tok/s, 136.5 decode tok/s (7.32 ms/step) and
78.8 output tok/s including prefill. These are per-request timings,
excluding model load. The run did not measure physical HBM traffic.

## 256 committed prompt rows

Select `--q4-prompt-256` on the single-lane Qwen4 Direct batch path.
It requires the separately authenticated 256-row grouping program and
a capacity of at most 49,152 positions. The 128-row and 256-row options
are mutually exclusive. Complete 256-row steps commit recurrent state.
The remaining real inputs run in groups of eight or one. The first
replay step starts immediately after the last committed position.

The router assigns 2,048 entries. With D distinct experts, at most
D + floor((2,048 − D) / 8) output slots are needed. The maximum is 480
at D = 256. Eight lists of 64 slots hold both projections in each
layer. The program runs ten consecutive sections of four layers. Each
section finishes before the owner can reuse its workspace.

### Fresh prompts and held-out responses

Single HL-225, Qwen4-35B-A3B, BF16 target, head and KV, FP32 recurrent
state, one lane, greedy, no speculation or prefix hits. Each input
length uses three fresh retrievals with a 32-token reply budget.
The 8,192-token control used the earlier 128-row layout. Both 32,768
runs used section-local allocation and identical request bytes,
including the following held-out cases.

| Input | Rows | Capacity | Median first token (s) | Aggregate input tok/s | Decode ms/step | Decode tok/s | Output tok/s with prefill | Plan (GiB) | RSS (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 128 | 12,288 | 5.345 | 1,532.3 | 6.99 | 143.1 | 1.483 | 77.20 | 1,366,436 |
| 8,192 | 256 | 12,288 | 4.714 | 1,740.0 | 10.10 | 99.0 | 1.674 | 68.15 | 1,405,312 |
| 32,768 | 128 | 36,864 | 21.859 | 1,495.7 | 8.48 | 117.9 | 0.304 | 69.44 | 1,388,272 |
| 32,768 | 256 | 36,864 | 18.765 | 1,722.4 | 7.25 | 137.9 | 0.350 | 68.75 | 1,445,716 |

All six retrievals returned the correct key and matched all 44 IDs
and stops. Only 21 and 17 decode steps follow the first tokens.
The 256-row run at 36,864 reserved 65.31 GiB for weights, 0.81 GiB
for KV, 0.86 GiB for recurrent state and 1,744.2 MiB for scratch,
with 3,277 command pages free before reset preparation.

The identical 32K jobs continued with two passes through 20 short
tasks. All 1,904 IDs and stop flags matched the single-row reference.
These responses include the same mistakes as the reference.

| Rows | Median first token (ms) | Input tok/s | Decode ms/step | Decode tok/s | Output tok/s with prefill |
|---:|---:|---:|---:|---:|---:|
| 128 | 220.7 | 832.0 | 7.32 | 136.5 | 78.8 |
| 256 | 208.8 | 895.9 | 7.02 | 142.5 | 83.4 |

All decode steps emit one token. Rates use summed request times
excluding weight upload. The prefill improvement at 32K was 15.2%.
The short decode measurements do not establish a sustained gain.
Physical HBM traffic was unavailable.

A separate forced-input check at 36,864 positions reproduced every
BF16 logit across 1,708 scored rows and 248,320 vocabulary entries.
Perplexity ratio was 1, KL and mean negative log likelihood change
were zero. The check uses a short input in a larger allocation.

### No next-token product in wide steps

A step of 128 rows and more predicts no token. Its graph ends after the
last layer's cache writes, so it has no vocabulary product, argmax or
final mixer, and layer 39 runs neither its block search, its attention
product nor its experts. Every state write and the five residuals the
drafter reads stay, as a host test checks. The prompt's last row always
goes to a narrower step: a prompt of exactly 512 tokens takes one 256-row
step and reads the rest in replay steps.

On the resident single-lane server a second thread also reads the
embedding rows of the next step while the card runs the current one.

Single HL-225, Qwen4-35B-A3B, BF16 weights, head and KV, FP32 recurrent
state, DFlash2, resident server with one lane of 262,144 positions, prompt
steps of 256, 64 and 32 rows, greedy, 2026-12-23. No prompt row came from
the prefix cache.

| Prompt | Before (tok/s) | New (tok/s) |
|---:|---:|---:|
| 8,050 | 1,951 (older build) | 2,112 |
| 29,538 | 1,970 / 1,968 | 2,163 / 2,178 / 2,178 |
| 29,538, no drafting | not measured | 2,194 |
| 117,382 | 1,937 (older build) | 2,160 |

The replies at all three lengths and to four short prompts match the stored
ones, and at 29,538 tokens the drafted reply equals the undrafted one. All
three planted keys were found at 8K and at 32K tokens (depths 1, 50 and 99 %).
The command pages of the 256-row step fell from 6,288 to 5,890.

A second load switched the read-ahead on and off in turn. Its build had the
same prompt steps, and a faster recurrence kernel that was switched off:

| Prompt | Read-ahead off (tok/s) | Read-ahead on (tok/s) |
|---:|---:|---:|
| 8,050 | 2,112 / 2,121 | 2,105 / 2,165 |
| 17,439 to 17,484 | 2,117 / 2,113 | 2,176 / 2,177 |
| 29,538 | 2,120 / 2,112 / 2,109 | 2,163 / 2,179 / 2,174 |

The programs of a 256-row step at position 25,600 took 115.8 ms, against
125.3 ms before. No engine worked for 4.5 ms of it. At 8,050 tokens the
read-ahead shows no clear gain: the host was busy, with a load of 70 to 124.

In that load all ten 100-token replies to the 8,050 and 29,538-token prompts
matched main's. Drafted and undrafted replies matched in seven chats, three
of them about images, and on two prompts of 6,903 and 24,776 tokens, where all
three planted codes were found. A second request reused 8,000 kept positions
with the same reply.

The plan was 87.50 GiB: weights 67.95, KV 5.78, state 8.01 (7.14 of it prefix
cache), scratch 5.56, other 0.19. 95.25 GiB were free before the load. The
device process peaked at 3.3 GiB of host memory. HBM traffic was not measured.

### Block recurrence

(This form is gone. Its result depended on the size of the steps. The recurrence of
`docs/qwen4-direct-prefill-gdn.md` replaced it, and `GAUDIUM_Q4_DIRECT_BLOCK_GDN` with it.)

The prompt numbers above were taken with the row form of the
DeltaNet recurrence. A load whose 32- and 64-row steps commit their state
(`GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1`) now runs the block form in every prompt
step of 32 rows and more, and `GAUDIUM_Q4_DIRECT_BLOCK_GDN=0` goes back to the
row form. The block form reads and writes the state once per four rows and
spreads the 32 heads over 64 half-head points. On the TPC simulator the
busiest core needs 580,000 cycles for 256 rows instead of 878,000
(`sim_check direct_gdn_block`, also for partly filled tiles).

**Its FP32 sums run in another order.** Wide steps lose the bit-exact match
with the single-row reference, and a greedy reply can differ from the row
form's. A reply must still not depend on what the prefix cache holds. So the
same prompt rows go to steps of 32 and more in every pass, in the same groups
of four: behind an image the prompt always returns to a multiple of 64 rows
first. A host test covers lengths, step widths, image positions and resume
points, and `sim_check direct_gdn_block_replay` the replay of earlier rows.

One card load of each form, 2026-12-23: BF16 weights, head and KV, DFlash2,
one lane of 262,144 positions, greedy, prompt steps of 512, 64 and 32 rows. The
host was busy, with a load of 62 to 90.

| Prompt tokens | Row form (tok/s) | Block form (tok/s) | Gain |
|---:|---:|---:|---:|
| 8,050 | 2,470 / 2,480 / 2,483 | 2,669 / 2,675 / 2,675 | 7.9 % |
| 29,538 | 2,564 / 2,566 / 2,565 | 2,770 / 2,770 / 2,772 | 8.0 % |

Full FP8 weights, one load of the block form on the same day and with the same
other settings. The row form was not loaded again, its numbers are the ones in
[precision.md](../qwen4-direct-token/precision.md):

| Prompt tokens | Row form (tok/s) | Block form (tok/s) | Gain |
|---:|---:|---:|---:|
| 8,050 | 2,567 / 2,572 / 2,571 | 2,771 / 2,735 / 2,773 | 7.8 % |
| 29,538 | 2,641 / 2,644 / 2,644 | 2,846 / 2,858 / 2,858 | 8.1 % |

That load found 3 of 3 keys at 30,281 and 30,346 tokens. A text prompt, its
follow-up turn and an image prompt each gave one greedy reply, resumed, cold
and at K=0. Its HBM plan is 56.13 GiB. FP8 perplexity with the block form is
not measured.

Three keys planted at depths of 1, 50 and 99 % of a log, the same prompts for
both forms:

| Prompt tokens | Row form | Block form |
|---:|---:|---:|
| 8,049, 8,085 and 8,113 | 3 of 3 each | 3 of 3 each |
| 30,281 and 30,346 | 3 of 3 each | 3 of 3 each |
| 125,210 | not measured | 3 of 3 |

On a 24,776-token prompt with three planted codes and an unplanned fourth line
about a "secret code", the block form lists the fourth and leaves out one
planted code. The row form named all three in an earlier load. K=0 agrees with
drafting in both.

BF16 perplexity over whole prompts, scored in steps of up to 64 rows. Those give
the same log-probabilities as 512-row steps (checked on four prompts, below):

| Framing | Positions | Row form | Block form | Ratio |
|---|---:|---:|---:|---:|
| Text as a user message | 7,187 | 79.14 | 76.70 | 0.969 |
| Assistant turn | 7,204 | 5.1526 | 5.1534 | 1.0002 |
| Raw text, no template | 7,164 | 4.8867 | 4.8948 | 1.0017 |

**A reply does not depend on what the prefix cache holds.** In another load,
eight prompts of 704 to 7,874 tokens, four of them with an image, were each
read seven ways: cold, at K=0, on from kept rows and again after another
prompt. Each prompt gave one reply, with the same log-probabilities resumed and
cold. So did two follow-up turns of a text chat and of an image chat. Cold reads
of four prompts were also the same with steps of up to 512 and up to 64 rows.

The BF16 HBM plan is the same for both forms, 87.49 GiB, and the host process
peaked at 2.9 GB.

#### Acceptance rule for a change of this kind

A change that only reorders the FP32 sums of the recurrence is accepted when
both hold:

1. Its largest error against an FP64 recurrence, over inputs captured from
   real layers with partly and fully filled tiles, is no larger than the row
   form's largest.
2. Its perplexity ratio against the same reference as the row form is at
   most 1.01.

**Agreement of the top token is not a criterion.** BF16 rounding alone moves
it that far (below). Score a document as the assistant turn or as raw text,
not as a user message, and name the framing beside each number.

Relative error against FP64 on the TPC simulator, inputs of layers 0 and 20,
last tile with 129, 190 and 253 real rows:

| Layer | Row form | Block form |
|---:|---:|---:|
| 0 | 6.8e-8 to 2.9e-6 | 5.6e-8 to 4.9e-7 |
| 20 | 1.3e-7 to 2.2e-7 | 1.3e-7 to 6.3e-7 |

The largest error is 6.3e-7 for the block form and 2.9e-6 for the row form.
At layer 20 alone the block form's largest error is the higher one.

On the card, 7,188 tokens in user framing with 6,289 positions scored gave a
perplexity of 76.20 with the block form and 79.09 with the row form, a ratio
of 0.963. The top token was the same at 84.4% of the positions.

The CPU reference shows how much of that is BF16 rounding. It ran 1,024
tokens of the same text in the same framing, and each row compares the first
512 positions of two runs that should agree:

| Arithmetic | What differs between the runs | Same top token | Mean NLL change |
|---|---|---:|---:|
| BF16, FP32 sums | nothing | 100% | 0 |
| BF16, FP32 sums | the tokens after position 512 | 84.2% | -0.030 |
| BF16, FP32 sums | the length, 512 or 1,024 | 85.4% | +0.037 |
| BF16, FP64 sums | the tokens after position 512, or the length | 100% | 0 |
| FP32 throughout | the tokens after position 512, or the length | 100% | 0.0000 |
| BF16 (FP64 sums) or FP32 throughout | the arithmetic | 88.5% | -0.036 |

The prefix is causal: with FP64 sums it is bit-identical. With FP32 sums the
number of tokens sent to an expert changes the last bit of its product, and
BF16 rounding carries that through the layers. Use FP64 sums, rounded to BF16
where the model rounds, for a CPU reference. A mean over 512 positions still
moves by about 0.03, so score several thousand positions before applying the
1.01 bound.

### Row kernels on all 24 cores

A kernel runs on as many TPC cores as its launch has boxes, and it is done when
the busiest core is. The row kernels of the wide prompt steps were cut into
powers of two, so 512 rows went to 16 cores and eight had nothing to do. They
are now cut into up to 24 boxes, the last one smaller: 22 rows a core instead
of 32. This covers the hyper-connection, indexer and softmax kernels, the
router and shared-expert activation, the preparation of the recurrence and the
expert gather, activation and combine. The kernels are the same and so are the
values. Steps of 64 rows and fewer keep their split. So does the indexer's K/V
gather, which HBM limits.

One card load of each form, 2026-12-23: DFlash2, one lane of 262,144 positions,
greedy, block recurrence, prompt steps of 512, 64 and 32 rows. The host had a
load of 30 in the FP8 load and of 65 to 94 in the others. The numbers before are
the ones of the section above, and for FP8 experts only the ones in
[precision.md](../qwen4-direct-token/precision.md) with the row form of the
recurrence, so that gain includes both changes.

| Weights | Prompt tokens | Before (tok/s) | 24 cores (tok/s) | Gain |
|---|---:|---:|---:|---:|
| FP8 | 8,050 | 2,771 / 2,735 / 2,773 | 3,083 / 3,095 | 11.5 % |
| FP8 | 29,538 | 2,846 / 2,858 / 2,858 | 3,195 / 3,217 | 12.2 % |
| BF16 | 8,050 | 2,669 / 2,675 / 2,675 | 2,796 | 4.5 % |
| BF16 | 29,538 | 2,770 / 2,770 / 2,772 | 2,920 / 2,920 | 5.4 % |
| FP8 experts only | 8,050 | 2,443 / 2,448 / 2,450 | 2,926 / 2,932 | 19.6 %, both changes |
| FP8 experts only | 29,538 | 2,511 / 2,512 / 2,513 | 3,036 / 3,042 | 21.0 %, both changes |

FP8 gains more because its expert combine was also cut across the hidden values,
so four boxes read the same positions and weights of every row. Now it is cut by
rows only, as in BF16. On the TPC simulator its busiest core needs 83 instead of
185 us a layer.

An FP8 step of 512 rows takes 147 to 158 ms below position 65,536, 173 ms behind
it and 185 ms at 128,512. In a trace of the step at position 6,144 the device
programs took 153.5 ms. Before both changes it was 189.2 ms. The time that groups of
kernels add to the step, in ms:

| Kernels | Row form, 16 cores | Block form, 24 cores |
|---|---:|---:|
| Recurrence and hyper-connections around it | 53.1 | 37.1 |
| Last expert product, combine, hyper-connection norm | 23.3 | 10.1 |
| First expert products and their activation | 23.3 | 21.1 |
| Router, shared expert, grouping, expert gather | 14.8 | 13.7 |
| Indexer score, choice, K/V gather | 21.7 | 21.3 |
| Attention products, softmax, output | 21.2 | 20.0 |

**Replies did not change.** Every greedy reply above has the token hash it had
before, in FP8 and in BF16. FP8 experts only had no earlier reply with the block
recurrence to compare with. For the 8,050-token prompt, steps of 512 rows and
steps of 64 rows, which keep the old split, gave the same reply and the same 24
log-probabilities in both FP8 forms. In BF16 that comparison and a second
8,050-token run are not measured, the job ran out of its time. Three keys at
depths of 1, 50 and 99 % of a 129,372-token log were all found in FP8, read at
3,026 tok/s.

The HBM plans did not change: 56.13 GiB in FP8, 57.37 with FP8 experts only and
87.49 in BF16, with 95.25 GiB free before each load. The largest context loaded was
262,144 positions. Loading peaked at 33.0 GB of host memory in FP8 and 2.7 GB in
BF16. HBM traffic was not measured.

### Expert slots of 64 rows in wide steps

A wide step collects the rows of each expert into slots, and every slot reads
its expert's matrices once. The slots of steps above 64 rows now hold 64 rows
instead of 32, so 512 rows need at most 316 slots in five lists, not 376 in six.
The step at position 6,144 of the 8,050-token prompt used 187 slots a layer
instead of 238. The height and the number of slots in a list are values of the
pass (`SlotShape` in `engine/direct_experts.rs`), separate from its rows. Steps
of 64 rows and fewer keep slots of eight.

One card load of each form, 2026-12-23, with the setup of the section above. The
numbers before are the ones of that section.

| Weights | Prompt tokens | 32 rows a slot (tok/s) | 64 rows a slot (tok/s) | Gain |
|---|---:|---:|---:|---:|
| FP8 | 8,050 | 3,083 / 3,095 | 3,115 / 3,121 | 0.9 % |
| FP8 | 29,538 | 3,195 / 3,217 | 3,211 / 3,244 | 0.7 % |
| BF16 | 8,050 | 2,796 | 2,871 / 2,873 | 2.7 % |
| BF16 | 29,538 | 2,920 / 2,920 | 3,002 / 3,003 | 2.8 % |
| FP8 experts only | 8,050 | 2,926 / 2,932 | 2,946 / 2,952 | 0.7 % |
| FP8 experts only | 29,538 | 3,036 / 3,042 | 3,064 / 3,064 | 0.8 % |

A list of 64-row slots costs more than one of 32-row slots, which is why FP8 gains
so little. In the FP8 trace the first product and its activation took 128, 118,
127, 103, 33 and 32 us a list before and take 184, 132, 142, 34 and 32 now: 524
instead of 541 us a layer. The activation sets this time. A core takes three slots
of a list, so the busiest one can now get 192 rows instead of 96, and on the TPC
simulator the kernel needs 990 cycles a row. The second product takes 30 to 42 us
a list in both. The device programs of the step took 151.8 ms instead of 153.5.

Every greedy reply has the token hash it had with 32 rows a slot. For FP8, steps of
512 and of 64 rows gave the same reply and the same 24 log-probabilities for the
8,050-token prompt, and all three keys at depths of 1, 50 and 99 % of a 129,372-token
log were found, read at 3,049 tok/s. In the other two
forms those two checks are not measured.

The HBM plans did not change (56.13 GiB in FP8, 57.37 with FP8 experts only, 87.49
in BF16, with 95.25 free before each load). Dropping one list frees 351 command
pages in the 512-row program. The largest context loaded was 262,144 positions.
Loading peaked at 32.9 GB of host memory in FP8 and 2.8 GB in BF16. HBM traffic was
not measured.

### Several rows in flight in wide steps

A row of the DeltaNet prep, gate and post kernels, of the expert activation, of the
FP8 expert combine and of the hyper-connection combine is a chain of vector
operations that need each other's results. The old loops took one row at a time,
so the vector unit mostly waited. Steps above 64 rows now launch builds that keep
two or four rows (or chunks of a row) in flight (`WIDE_BUILDS` in
`wide_prompt.rs`; the BF16 DeltaNet post build also serves steps of 64 rows). Each
element goes through the same operations in the same order.

Time of the busiest core on the TPC simulator, for its share of 512 rows:

| Kernel | One row at a time (us) | Several (us) |
|---|---:|---:|
| DeltaNet prep | 198 | 85 |
| DeltaNet gate | 110 | 32 |
| DeltaNet post, FP8 / BF16 | 140 / 137 | 59 / 51 |
| Expert activation, three full slots, FP8 / BF16 | 105 / 79 | 48 / 36 |
| FP8 expert combine | 82 | 31 |
| Hyper-connection combine, FP8 / BF16 | 45 / 43 | 38 / 36 |

The FP8 combine skips the experts whose weight is zero. A row with such a weight
takes the old loop (44.9 us before, 46.6 now). The mix kernel and the shared
expert's activation gain nothing from this and stay as they are.

The outputs were compared bit by bit on the simulator in 52 cases with two random
seeds each: every finite BF16 value, FP32 values with zeros, denormals and the
largest magnitudes, slots with 0, 1, 63 and 64 rows, and slots of eight rows. None
differs.

One card load of each form, 2026-12-23, with the setup of the section above. The
numbers before are the ones of that section.

| Weights | Prompt tokens | Before (tok/s) | Now (tok/s) | Gain |
|---|---:|---:|---:|---:|
| FP8 | 8,050 | 3,115 / 3,121 | 3,427 / 3,434 | 10.0 % |
| FP8 | 29,538 | 3,211 / 3,244 | 3,560 / 3,598 | 10.9 % |
| BF16 | 8,050 | 2,871 / 2,873 | 3,080 / 3,086 | 7.3 % |
| BF16 | 29,538 | 3,002 / 3,003 | 3,237 / 3,240 | 7.9 % |
| FP8 experts only | 8,050 | 2,946 / 2,952 | 3,231 / 3,235 | 9.6 % |
| FP8 experts only | 29,538 | 3,064 / 3,064 | 3,380 / 3,381 | 10.3 % |

The device programs of the FP8 step at position 6,144 took 136.1 ms instead of
151.8. The recurrent layers gave 8.2 ms of that, the expert activation 5.3, and the
FP8 combine with the connection behind it 2.1. An MME was active for 105.9 ms, a
TPC for 128.2, and neither for 2.7.

Every greedy reply has the token hash it had before. In each form, steps of 512 and
of 64 rows gave the same reply and the same 24 log-probabilities for the 8,050-token
prompt. In FP8, all three keys at depths of 1, 50 and 99 % of a 129,372-token log
were found, read at 3,364 tok/s (3,049 before). Decode runs the same kernels as
before; the second 8,050-token request replied at 223 tok/s in FP8 in both builds.

The HBM plans did not change (56.13 GiB in FP8, 57.37 with FP8 experts only, 87.49
in BF16, with 95.25 free before each load), nor did the largest context loaded
(262,144 positions). The two 512-row programs take 64 command pages more each in
FP8 (8,627 and 5,051), 32 more in BF16 and 16 more with FP8 experts only. Loading
peaked at 33.7 GB of host memory in FP8, 32.4 with FP8 experts only and 2.7 in BF16.
Not measured: HBM traffic, and retrieval in the other two forms.

## Long single-lane prompts with the standard SDK

When a replay step would exceed the completion window, split the
indexer into row panels of whole 16-position groups (64 query rows
each), with at most 64 descriptor tiles per panel. Each panel reads
the same block keys and stores a distinct range of the FP32 result. Each product reduces all 128 channels. At 1,048,576
positions each of the four products in a 64-token step takes 64 tiles.
The runtime can place each product in its own completion window. Four
synchronous sections bound the live scratch space. This applies to the
standalone single-lane batch owner. The serving and drafter programs
keep their existing layouts.

### HL-225 measurements

These Qwen4-35B-A3B Direct runs reserved 1,048,576 positions. Both used
BF16 weights, head and KV with FP32 recurrent state. They decoded
greedily with one emitted token per step and allowed 32 reply tokens.
The eight-row control used ordered scratch reuse in the SDK. The
64-row experiment used the published SDK and section-local storage.
This compares complete configurations. It cannot isolate the cost of
a single matrix operation.

| Input | Rows | First token (s) | Input tok/s | Decode ms/step | Decode tok/s | Output tok/s including prefill | Peak host RSS (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 8 | 16.925 | 483.8 | 12.94 | 77.25 | 0.470 | 2,316,896 |
| 8,192 | 64 | 8.774 | 934.6 | 19.00 | 52.62 | 0.899 | 2,438,360 |
| 1,048,544 | 8 | 2,755.321 | 380.6 | 27.44 | 36.44 | 0.0022 | 2,319,456 |
| 1,048,544 | 64 | 1,389.110 | 754.8 | 30.64 | 32.64 | 0.0043 | 2,442,668 |

First-token time is the median across three fresh requests at 8,192
and a single request at full length. Throughput uses the summed request
times, excluding model load. All 24 output IDs and stop flags matched
at 8,192, with correct retrieval at all three depths. The full-length
request placed the key at position 104,811. Both runs returned the
exact key and stopped after the same six IDs. This is one depth.
Five subsequent decode steps are too few to estimate sustained decode.

The 64-row plan used 92.55 GiB against 90.94 GiB for the control.
Weights, KV and state accounted for 66.27, 23.12 and 0.86 GiB in both.
Scratch rose from 357.7 to 2,283.7 MiB. The two state parities of the
three programs left 807 command pages before reset preparation.
Physical HBM transactions were unavailable. The device tests preceded
the restriction of striped products to the standalone replay layout.
Host tests check each stripe, address, state parity and section boundary.
The landed version builds the stripes with the shared row-panel
splitter that other long indexer products use. At 1,048,576 positions
it yields the same four 64-row products and four drained sections as
the measured build. It has not been repeated on the card since.
