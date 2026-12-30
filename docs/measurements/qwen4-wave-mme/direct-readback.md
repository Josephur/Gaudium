# Parallel MME readback in Qwen4 Direct-SCAL

Reading both MME control blocks concurrently saved 0.84 ms per token on
one HL-225. All 20 timed pairs favored the helper. Across two independent
leases, aggregate end-to-end throughput rose by 6.4% and 5.5%. This applies
to the experimental BF16 `--q4-direct` CLI. [Compact Wave MME](compact.md)
remains the faster server backend.

## Execution contract

The [grouped decoder](direct-groups.md) drains 28 windows per row. On
each Compact window the host reads two independent 128-byte control
blocks. Serial acquisition alone took 2.21 ms per row. Both results must
be fresh and pass the same configuration, progress and fault checks
before the session continues.

With [SDK 7819b95](https://github.com/Josephur/G2CFirm-SDK/tree/7819b9578e797f264ce8bee33904e406dbc74a77)
the owning thread starts one helper on the idle Compact session. The
owner reads the first ARC and joins the helper's reply for the second.
The helper sleeps between requests. The owner keeps all submissions,
checks, reset and shutdown. If startup lacks two available CPUs or cannot
start the helper, the decoder verifies that the session can still select
serial readback. An unhealthy session or a failed read stops execution.

Both ARCs still require G2M1 ABI 1, caps `0x1ff` and the same
[Compact image](direct-groups.md#what-changed). The two programs of
20 layers each use 14 and 13 windows. The shared stock head uses one.
All programs together use 3,340 increments per row including the reset.
Each ARC reports 640 routed patches. There are no new device allocations.
The 65.583 GiB HBM reservation and 48 MiB SRAM partition are unchanged.
Hot weights take 20,485,632 bytes, activation storage 29,845,760 bytes
and 256 bytes remain free.

## Paired measurements

Tier A, December 12, 2026, 12:12–12:19 PM EST. One card, 12 CPUs
available, Qwen4-35B-A3B, B=1, greedy K=0, AL=1, no drafter. The dense
weights, experts, prediction head and KV use BF16. Recurrence uses FP32.
PLE uses host storage on NVMe. Context is 4,096 with 128 reserved.

A diagnostic build of the grouped decoder used the same new SDK for
both arms. It selected `set_parallel_mme_readback(false)` for A and
`true` for B between drained requests. Each lease used a fresh session,
one model upload, and four fresh prefills per [prompt](mme-v2.md#method)
in the indicated order. The second lease used two extra warm-ups to
reverse the order. The five timed prompts after warm-up ran with chat
formatting, thinking disabled and a cap of 128 new tokens. Neither timing
arm used tracing, forced tokens or logit copies.

| Order | Readback | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak share |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| ABBA | Serial | 63.20 | 33.30 | 15.83 | 1,759.1 | 65.95 | 436 | 17.81% |
| ABBA | Parallel | 66.78 | 35.86 | 14.97 | 1,667.6 | 69.55 | 461 | 18.82% |
| BAAB | Serial | 63.23 | 33.97 | 15.82 | 1,759.4 | 65.90 | 437 | 17.82% |
| BAAB | Parallel | 66.73 | 35.85 | 14.99 | 1,667.5 | 69.55 | 461 | 18.80% |

Each cell is the median of ten requests. Wall rate includes prefill
and the first token, excluding model load. Effective bandwidth is
6.904 logical GB per decode step times decode throughput, including SRAM
hits. Peak is 2,450 GB/s. Physical HBM traffic was unmeasured.

Summing tokens and elapsed time before dividing gives 33.36 to 35.49
wall tokens/s for ABBA and 33.62 to 35.47 for BAAB. The first serial
run had more variation, from 58.65 to 63.28 decode tokens/s. In reverse
order, serial ranged from 63.20 to 63.25 and parallel from 66.68 to 66.77.
Across both leases all 6,532 IDs, including warm-ups and traced requests,
matched the corresponding unmodified grouped decoder output.

## Separate timing traces

Each session ended with two additional JSON requests in opposite modes.
Each used `--profile-steps` for decode rows 0 through 15. Values below
are median milliseconds per row. Host intervals overlap device markers.
The readback interval is inside the MME check, itself part of the total
checks. Independent medians need not add up.

| Metric | ABBA serial | ABBA parallel | BAAB serial | BAAB parallel |
|:--|--:|--:|--:|--:|
| Rank-zero marker span | 15.143 | 14.330 | 15.149 | 14.335 |
| Between programs | 0.518 | 0.461 | 0.523 | 0.461 |
| Between traced rows | 0.865 | 0.829 | 0.862 | 0.831 |
| MME setup | 0.624 | 0.620 | 0.620 | 0.620 |
| Submit to drain | 12.444 | 12.443 | 12.452 | 12.448 |
| All host completion checks | 2.518 | 1.675 | 2.522 | 1.679 |
| MME checks | 2.215 | 1.372 | 2.218 | 1.375 |
| Readback within MME checks | 2.210 | 1.367 | 2.213 | 1.369 |

The time saved was almost entirely in acquiring the two snapshots.
The gaps include host work. These markers cannot distinguish MME or
TPC activity from engine idle time. The [prior device measurements](direct-groups.md#how-to-interpret-the-traces)
give the Synapse activity breakdown and Direct-SCAL queue coverage.

The release appends `mme_readback_ns` to the TSV. The [offline reader](../../../tools/bench/q4_direct_profile.py)
checks containment and accepts both earlier layouts. Use different
output paths for each trace.

```bash
python3 tools/bench/q4_direct_profile.py --rows 16 serial.tsv parallel.tsv
```

## Release binary checks

The release enables the helper once during initialization. The diagnostic
request switch is absent. A fresh six-prompt pass reached 65.61 decode
and 34.21 wall tokens/s, 15.24 ms per step, 1,805.6 ms TTFT and
64.2 prefill tokens/s. Effective bandwidth was 453 GB/s (18.49% of peak).
Individual timed requests ranged from 61.04 to 66.71 decode tokens/s.
With tiled prompt state restored separately, the medians were 63.37
decode and 53.99 wall tokens/s, 15.78 ms per step, 365.8 ms TTFT and
438 GB/s (17.86%). These separate process runs include more timing
variation than the within-session comparison. Their rates are medians
over the five prompts after warm-up.

### Four fresh sessions

We compared the installed grouped release
[cdc70224](https://github.com/Josephur/Gaudium/commit/cdc7022482f368e77c5bcda996f8e74a91ed994c)
against the new release binary. Each of four independent leases loaded
the model once and ran the six prompts twice. Both arms used the same
firmware, kernels and options. Neither used profiling or restored state.
The table uses second-pass medians after the warm-up prompt. Each
combined row covers ten requests. Load time is outside request timing.

| Session in order | Load s | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Serial 1 | 41.922 | 63.24 | 33.96 | 15.81 | 1,761.0 | 65.9 | 437 | 17.82% |
| Parallel 1 | 63.311 | 66.69 | 35.81 | 15.00 | 1,669.9 | 69.5 | 460 | 18.79% |
| Parallel 2 | 50.856 | 66.72 | 35.88 | 14.99 | 1,665.9 | 69.6 | 461 | 18.80% |
| Serial 2 | 50.366 | 63.24 | 33.98 | 15.81 | 1,759.6 | 65.9 | 437 | 17.82% |
| Serial combined | — | 63.24 | 33.97 | 15.81 | 1,760.3 | 65.9 | 437 | 17.82% |
| Parallel combined | — | 66.70 | 35.84 | 14.99 | 1,667.9 | 69.55 | 460 | 18.80% |

Across the second passes, dividing the total tokens by total elapsed
time gives a 5.42% decode gain and a 5.45% wall gain. Parallel
decode was faster in 10 of 10 prompt pairs. Including the timed prompts
from both passes, the gains were 4.05% and 4.73%, with 19 of 20 pairs
faster in decode. All 5,840 generated IDs matched, including the eight
warm-ups. Loading varied between sessions. For short one-shot jobs,
loading can outweigh the decode gain.

### One-CPU fallback

We limited the release process to one CPU and ran the same 173-token
JSON input with a 128-token completion. It reported that two CPUs were
required, selected serial reads, and matched the unrestricted release
and the previous decoder on all 128 output IDs. Both release runs
produced 48 valid program records over 16 traced rows, with 3,340
increments per row. The separate medians below are in ms per row.

| Release trace | Marker span | Program gaps | Submit to drain | All checks | MME checks | MME readback |
|:--|--:|--:|--:|--:|--:|--:|
| Previous grouped decoder | 15.139 | 0.518 | 12.445 | 2.515 | 2.212 | Unavailable |
| One CPU | 15.142 | 0.523 | 12.442 | 2.520 | 2.215 | 2.210 |
| Unrestricted | 14.430 | 0.471 | 12.444 | 1.775 | 1.471 | 1.466 |

### Full-vocabulary regression

The [prose and code check](direct-decode.md#full-vocabulary-comparison)
repeated the 16-token prefill and 1,708 forced positions. Every
248,320-element BF16 vocabulary hash, all top-20 records and all 532
forks matched Synapse. Both scored NLL 1.293489, PPL 3.645483 and
top-1 accuracy 68.85%. The PPL ratio was 1.000000. Matching logits
imply zero KL under the same normalization on these rows.

## Why fresh prompt completions can differ

[The original comparison](direct-decode.md#what-matched)
uses a 64-row tiled Synapse prefill. Direct-SCAL processes one prompt
token at a time. The two prompt schedules produced different completions
on five of six timing prompts and one of seven targeted checks. The
last difference was Markdown emphasis around the correct passkey.

We tested the effect of that schedule independently. Synapse received
only the first prompt token for prefill, then consumed the remaining
prompt IDs through K=0 decode. After that, it chose all its own output
tokens. The Direct-SCAL process handled each full prompt normally.
Neither process imported state. The diagnostic driver used the same
release Rust library, changed the request split in the CLI and batched
the 13 prompts to amortize model loading. The Synapse side ignored stop
IDs while feeding chat separators. For comparison we retained output
through the first end token or 128 generated tokens.

The 13 inputs contained 12,324 tokens. With the same one-row order,
all 894 greedy output IDs matched. All three passkeys were correct at
3,792, 3,805 and 3,780 prompt tokens. A separate run with the original
tiled Synapse state restored in Direct-SCAL matched the other reference
on all 897 output IDs. Only compare outputs within one prompt schedule.

In a separate scoring pass we replayed these 894 completion IDs. The
reference scored 13,205 rows including the 12,311 forced prompt IDs
after the first token of each prompt. Direct-SCAL scored 894 rows after
its own prefill. All 894 aligned SHA-256 digests of the full BF16
vocabulary matched, covering 221,998,080 logits. All 17,880 top-20
entries agreed. Neither engine disagreed with any supplied completion
ID. This test compares the actual distribution after independent
prompt processing at the same row granularity. It makes no claim of
bit identity with tiled prefill.

The diagnostic driver only split CLI request inputs for the two
backends. It used the unmodified engine library. We checked the original
per-request prompt IDs, token streams, argmax and digest positions for
both runs. We also ran the following check with the standard CLI on
the 36-token warm-up prompt. All 90 completion rows matched after
skipping the 35 prompt rows on the reference. The host confirmed all
90 Direct-SCAL argmax results.

### Reproduce the score comparison

Use the [same device environment](direct-decode.md#reproduce-the-paired-check)
and a private directory. A fresh `--q4-direct` run with
`--dump-prompt-ids --dump-tokens` gives the prompt and completion IDs.
Save the numeric lists without brackets in four comma-separated files.
Use the complete chat prompt, including its template, and at least two
prompt tokens.

| File | IDs |
|:--|:--|
| `prompt.ids` | All prompt tokens |
| `first.ids` | First prompt token only |
| `completion.ids` | All generated tokens, including a final stop ID when present |
| `remaining.ids` | Prompt tokens after the first, followed by `completion.ids` |

In the following commands, `N` counts the completion tokens and `M`
counts the IDs in `remaining.ids`. Each process must finish successfully
including teardown. Keep stdout separate from the measurement log.

```bash
set -eu
umask 077
args=(--model "$MODEL" --kernels "$KERNELS" --precision bf16 --max-ctx 4096
      --temperature 0 --no-eos --dump-prompt-ids --dump-tokens --sample-check --verbose)
gaudi-card run --owner dev/q4-reference --lease 30 --wait 600 -- \
  "$GAUDIUM" --no-comm-layer --busy-wait 50000 --mme-firmware "$IMAGE" \
  --generate "${args[@]}" --prefill tile=64 --ple-tier nvme \
  --prompt-ids-file first.ids --force-tokens-file remaining.ids --max-new "$M" 2>syn.log
gaudi-card run --owner dev/q4-direct --lease 30 --wait 600 -- \
  env SCAL_CFG_OVERRIDE_PATH="$MME_SRAM_PATCH" HABANA_SCAL_BIN_PATH="$FW_DIR" \
  "$GAUDIUM" --generate --q4-direct "$H6" "${args[@]}" \
  --prompt-ids-file prompt.ids --force-tokens-file completion.ids --max-new "$N" 2>direct.log
python3 tools/quality/check_direct.py --completion-rows "$N" syn.log direct.log
```

The [offline check](../../../tools/quality/check_direct.py) verifies that the
concatenated inputs and outputs match. It aligns row zero of the Direct-SCAL
completion with Synapse row `M - N`, checks every digest in order, and
rejects any disagreement with greedy prediction in the completion.
The reference scores additional prompt tokens. Its whole-run NLL does
not describe the same sample as the Direct-SCAL NLL.

## Compact Wave MME regression check

The release also ran the [Compact Wave MME](compact.md) path on the
same card. This path uses Synapse and the BF16 DFlash2 drafter. We used
the same six prompts twice per precision with B=1, context 4,096, prefill
tile 64, greedy decoding, BF16 KV, FP32 recurrent state and NVMe PLE.
Hybrid uses BF16 dense weights, FP8 experts and an FP8 head. FP8 uses
per-channel FP8 dense and expert weights with a BF16 head.

Each prompt ran K=0, fixed K=1, 3 and 7, and adaptive K=1,3,7.
All 144 speculative streams matched the same-run K=0 controls and
the archived precision-matched V1 K=0 and Compact K=7 outputs. This
covers 17,512 generated IDs, including warm-ups. The adaptive policy
used all three widths in each pass.

These are CLI medians for the adaptive arm on the last five prompts
of the second pass. AL counts decoded tokens per cycle. The bandwidth
estimate uses the [active bytes per width](../../../tools/bench/q4_direct_pair.py).
The readback helper runs only in Direct-SCAL.

| Weights | Decode tok/s | Wall tok/s | ms/cycle | AL | TTFT ms | Prefill tok/s | Plan GiB | Est. GB/cycle | Est. GB/s | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | 223.00 | 175.56 | 11.167 | 2.490 | 123.3 | 978.2 | 68.15 | 14.311 | 1,278 | 52.16% |
| Hybrid | 239.08 | 182.36 | 10.737 | 2.646 | 123.5 | 971.5 | 37.80 | 10.065 | 937 | 38.26% |
| FP8 | 236.85 | 181.23 | 10.515 | 2.490 | 123.4 | 973.0 | 36.96 | 8.736 | 831 | 33.91% |
