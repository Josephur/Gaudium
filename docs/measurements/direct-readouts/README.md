# Direct decode with Radar and Mind Reader

With both readouts active, processing a committed block's probes alongside
the next decode step improved median decode throughput by 24.4% for Qwen4
BF16, 18.3% for Qwen3.8 FP8 and 13.5% for Qwen3.8 BF16. All 72 matched
requests improved. With readouts disabled the median paired change was
under 0.02% for each model. This measures the effect of the scheduling
change within Direct. The small prompt set favors repetitive completions.

## Measurements

A single Gaudi 2 HL-225 served one streaming request at a time with a
4,096-token context, one worker, the Observer NIC image, H6 and
G2CFirm-SDK `6181e1fd`. The serial baseline is `e6460a15`. The Qwen4
candidate is `f2969af5` and the Qwen3.8 candidate is `a038bfc3`.

- [Qwen4-35B-A3B](../qwen4-direct-dflash2/README.md) used BF16 dense,
  expert and head weights, BF16 DFlash2 with block size 8 and the Reports
  MME image. It allocated 72.27 GiB.
- [Qwen3.8-27B](../qwen38-direct/README.md) used DSpine with block size
  16 and stock MME. The FP8 run used FP8 dense weights and FP8 drafter
  layers and draft readout. The BF16 run used BF16 for all three.
  Both used a BF16 target head. The plans allocated 34.74 and 57.42 GiB
  respectively.
- All three used BF16 KV and FP32 recurrent state. Scheduling added no
  HBM allocation. K=0 is the same engine with speculation disabled.

Each cell is a median over replies. Decode counts 79 tokens after the
first. Wall counts all 80 and includes first-token time. Client includes
loopback HTTP and streaming to the final result. All exclude model load.
Prefill is input tokens per second using the reported prompt time.
Emitted per step includes the target token. Bandwidth estimates divide
logical matrix input bytes by decode time, relative to 2,450 GB/s.
For Qwen4 the estimate counts the experts actually selected. For Qwen3.8
it assumes one short draft readout per speculative step, including the
first step where some draft work is already in prefill. Physical bus
traffic and time with all compute engines idle were unavailable.

| Model | Readouts | Delivery | Decode tok/s | Wall tok/s | Client tok/s | ms/step | Emitted/step | TTFT ms | Prefill tok/s | Est. GB/s | % peak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 BF16 | On | Serial | 208.65 | 141.82 | 141.56 | 14.81 | 3.04 | 207.52 | 918 | 751 | 30.7% |
| Qwen4 BF16 | On | Overlap | 259.61 | 163.38 | 163.01 | 11.93 | 3.04 | 207.89 | 915 | 949 | 38.7% |
| Qwen4 BF16 | Off | Serial | 280.13 | 170.31 | 169.94 | 11.06 | 3.04 | 207.74 | 917 | 1018 | 41.5% |
| Qwen4 BF16 | Off | Overlap | 280.21 | 170.24 | 169.87 | 11.07 | 3.04 | 207.80 | 918 | 1017 | 41.5% |
| Qwen4 BF16 | K=0, on | Serial | 118.34 | 89.63 | 81.25 | 8.45 | 1.00 | 205.06 | 932 | 787 | 32.1% |
| Qwen4 BF16 | K=0, on | Overlap | 134.68 | 101.20 | 94.63 | 7.43 | 1.00 | 204.74 | 932 | 896 | 36.6% |
| Qwen3.8 FP8 | On | Serial | 238.06 | 191.59 | 191.19 | 24.62 | 5.86 | 67.95 | 3098 | 1198 | 48.9% |
| Qwen3.8 FP8 | On | Overlap | 281.64 | 218.41 | 217.90 | 20.79 | 5.86 | 67.91 | 3097 | 1419 | 57.9% |
| Qwen3.8 FP8 | Off | Serial | 314.78 | 237.88 | 236.73 | 18.62 | 5.86 | 67.90 | 3098 | 1584 | 64.7% |
| Qwen3.8 FP8 | Off | Overlap | 314.75 | 237.86 | 236.66 | 18.62 | 5.86 | 67.90 | 3098 | 1584 | 64.7% |
| Qwen3.8 FP8 | K=0, on | Serial | 63.83 | 61.28 | 60.14 | 15.67 | 1.00 | 67.61 | 3120 | 1719 | 70.2% |
| Qwen3.8 FP8 | K=0, on | Overlap | 66.63 | 63.84 | 62.61 | 15.01 | 1.00 | 67.62 | 3118 | 1795 | 73.3% |
| Qwen3.8 BF16 | On | Serial | 197.89 | 156.63 | 156.35 | 35.91 | 7.18 | 82.77 | 2511 | 1557 | 63.6% |
| Qwen3.8 BF16 | On | Overlap | 224.63 | 172.77 | 172.44 | 31.52 | 7.18 | 82.78 | 2512 | 1774 | 72.4% |
| Qwen3.8 BF16 | Off | Serial | 250.94 | 187.77 | 187.02 | 28.48 | 7.18 | 82.75 | 2512 | 1964 | 80.1% |
| Qwen3.8 BF16 | Off | Overlap | 250.98 | 187.81 | 187.06 | 28.48 | 7.18 | 82.75 | 2512 | 1964 | 80.2% |
| Qwen3.8 BF16 | K=0, on | Serial | 39.73 | 38.65 | 38.09 | 25.17 | 1.00 | 82.36 | 2528 | 2037 | 83.1% |
| Qwen3.8 BF16 | K=0, on | Overlap | 40.84 | 39.67 | 39.07 | 24.48 | 1.00 | 82.33 | 2527 | 2094 | 85.5% |

## Where the time went

Before overlap, returning each block required both the query against
the live key cache and the probes on the committed hidden rows. The
query still finishes before any later step can touch the cache. Probes
can now read a private copy while the compute owner runs one successor.
The next proposal waits for the parent's acknowledgment of the preceding
block. Cancellation can discard one fully drained result.

Median recorded step time outside target and draft submissions, summed
per reply, fell from 110.2 to 35.2 ms on Qwen4, 84.4 to 33.1 ms on FP8
Qwen3.8 and 83.5 to 34.5 ms on BF16 Qwen3.8. Median target submission
time changed by less than 0.04 ms per reply on each model. The probes
themselves took slightly longer when run concurrently. The savings
came from reducing how long the model waited for them.

## Matched checks

Run serial, overlap, overlap, serial with a new process for each arm.
Use the chat endpoint with temperature zero, seed 431307, 80 requested
tokens, streaming, token IDs, per-token timings, progress enabled and
prompt caching disabled. Use six synthetic prompts. Each line of input
is `Record i: the blue train carried n crates.` followed by a newline,
with `i` starting at zero and `n = 17*i + 3`. Append the corresponding
instruction directly after the last newline.

| Lines | Instruction |
|---:|---|
| 12 | Summarize the first eight records in numbered sentences. |
| 6 | Return a JSON array containing record, number of crates and train color for each record. Output only JSON. |
| 8 | Write a small Python function to parse one such string and return a dictionary. Explain each line with an example. |
| 19 | Continue these records for 16 more lines, with the same style and numbering. |
| 25 | Write a detailed analysis of this dataset for a high school math class. Work out the mean and range, showing all calculations. |
| 9 | Give me a numbered list of twenty sensible questions you can ask about this data. |

For each prompt, warm up with K=0 and both readouts on, speculation
with both off, then speculation with both on. Enable draft previews on
active speculative requests. Repeat the speculative pair in forward
then reverse prompt order. Alternate which setting goes first by prompt
and pass. Score 24 replies per speculative setting and build. The 12
K=0 controls per build come from the initial sweep. One interrupted FP8
process was excluded in full and repeated.

For each active arm, the 24 scored Qwen4 replies accepted 1,296 of
2,096 drafts in 600 steps. Qwen3.8 FP8 accepted 1,580 of 3,268 in
316 steps, and BF16 accepted 1,612 of 3,268 in 284 steps. Each build
matched its own K=0 reference. Including warmups, each model and precision
matched across builds on 6,720 generated token positions, all 3,792 probe
rows, Radar values, draft previews and committed counts. The Qwen4 check
included 2,748 expert-route samples. Qwen3.8 compared 1,896 FP8 and
1,800 BF16 activation summaries. No device resets occurred.

## Overlapping Radar scoring

Only the summary update needs live keys. Once that finishes, the NIC
can score a private query against the summary and then read the hidden
rows. Both copies fit side by side in the existing workspace at these
widths. Their reads can proceed during one successor step. A size check
keeps the sequential path for larger combined inputs. Image, model,
context, sampling settings, precision and memory are unchanged.

This second experiment used the six prompts above. The control ran the
probes alongside decode and scored Radar first (`0ac5f736`). The candidate
overlapped both readouts. Each build ran twice. We paired the runs by
prompt, pass and position, using saved controls collected before the
candidate runs. Independent runs with both features off help bound timing
drift. Percentages are medians of the paired changes in throughput.
The last two columns sum step time outside target and draft submissions
over each reply, then take the median.

| Model | Faster replies | Decode gain | Client gain | Decode change with both off | Control ms | Both overlapped ms |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 BF16 | 24/24 | +4.77% | +2.82% | +0.01% | 35.25 | 21.67 |
| Qwen3.8 FP8 | 24/24 | +6.95% | +5.15% | +0.00% | 33.10 | 14.83 |
| Qwen3.8 BF16 | 24/24 | +5.05% | +3.77% | -0.01% | 34.48 | 17.95 |

The table below includes the K=0 warmup controls and uses the same
units and logical traffic estimates as the first experiment.

| Model | Readouts | Overlap | Decode tok/s | Wall tok/s | Client tok/s | ms/step | Emitted/step | TTFT ms | Prefill tok/s | Est. GB/s | % peak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 BF16 | On | Probes | 259.78 | 163.40 | 163.06 | 11.93 | 3.04 | 207.90 | 915 | 949 | 38.8% |
| Qwen4 BF16 | On | Both | 272.21 | 167.85 | 167.49 | 11.37 | 3.04 | 207.81 | 916 | 996 | 40.6% |
| Qwen4 BF16 | Off | Probes | 280.02 | 170.14 | 169.78 | 11.07 | 3.04 | 207.94 | 916 | 1018 | 41.5% |
| Qwen4 BF16 | Off | Both | 280.10 | 170.16 | 169.79 | 11.07 | 3.04 | 207.88 | 916 | 1018 | 41.5% |
| Qwen4 BF16 | K=0, on | Probes | 134.67 | 101.23 | 94.68 | 7.43 | 1.00 | 204.72 | 932 | 896 | 36.6% |
| Qwen4 BF16 | K=0, on | Both | 138.50 | 101.84 | 94.94 | 7.22 | 1.00 | 205.33 | 928 | 921 | 37.6% |
| Qwen3.8 FP8 | On | Probes | 281.64 | 218.41 | 217.90 | 20.79 | 5.86 | 67.91 | 3097 | 1419 | 57.9% |
| Qwen3.8 FP8 | On | Both | 301.31 | 229.86 | 229.26 | 19.45 | 5.86 | 67.91 | 3097 | 1517 | 61.9% |
| Qwen3.8 FP8 | Off | Probes | 314.75 | 237.86 | 236.66 | 18.62 | 5.86 | 67.90 | 3098 | 1584 | 64.7% |
| Qwen3.8 FP8 | Off | Both | 314.66 | 237.91 | 236.68 | 18.62 | 5.86 | 67.88 | 3099 | 1584 | 64.7% |
| Qwen3.8 FP8 | K=0, on | Probes | 66.63 | 63.84 | 62.61 | 15.01 | 1.00 | 67.62 | 3118 | 1795 | 73.3% |
| Qwen3.8 FP8 | K=0, on | Both | 68.40 | 65.43 | 64.24 | 14.62 | 1.00 | 67.63 | 3121 | 1842 | 75.2% |
| Qwen3.8 BF16 | On | Probes | 224.63 | 172.77 | 172.44 | 31.52 | 7.18 | 82.78 | 2512 | 1774 | 72.4% |
| Qwen3.8 BF16 | On | Both | 235.98 | 179.28 | 178.90 | 30.21 | 7.18 | 82.79 | 2512 | 1851 | 75.5% |
| Qwen3.8 BF16 | Off | Probes | 250.98 | 187.81 | 187.06 | 28.48 | 7.18 | 82.75 | 2512 | 1964 | 80.2% |
| Qwen3.8 BF16 | Off | Both | 250.88 | 187.76 | 187.03 | 28.49 | 7.18 | 82.76 | 2512 | 1963 | 80.1% |
| Qwen3.8 BF16 | K=0, on | Probes | 40.84 | 39.67 | 39.07 | 24.48 | 1.00 | 82.33 | 2527 | 2094 | 85.5% |
| Qwen3.8 BF16 | K=0, on | Both | 41.47 | 40.26 | 39.68 | 24.12 | 1.00 | 82.36 | 2527 | 2126 | 86.8% |

The two builds agreed on the 6,720 generated IDs per model and precision
including warmups, all Radar scores, probe values, draft previews and
committed counts. Active speculative step and acceptance totals matched
the first experiment. All owners closed with unchanged reset counters.
