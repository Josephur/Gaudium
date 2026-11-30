# Qwen3.8-27B launch progress on one Gaudi 2

The 16,384-token prompt spent 2.422 s to first token. The recorder saw about 2,085 launches before decode. In each capture, over 1.24 s fell inside clean, disjoint signal intervals of one repeated launch shape. During generation the long prompt took 21.27–21.28 ms per step, against 18.39 ms on short text. The median gap between observed decode signals was about 0.32–0.33 ms on both. The extra time appeared inside the launches.

## Method

Card measurements (tier A), single HL-225, driver/runtime 1.24.2, staged engine eab2431. The measurement branch used the same binary and kernels for every request. Engine binary SHA-256 was `4164d7106d416142d6eabda5426fadba7df46c66c3b5e668488389f7a34e5889`. Four fresh processes ran in off/on/on/off order, after a separate control populated the recipe cache. Each process ran short text, long text and one image in that order, batch one, full prefill, no prefix reuse. Engine TTFT starts at prefill and ends at the first token. It excludes model startup and request reset. Generation excludes that first token.

Use Qwen3.8-27B-FP8 with per-channel FP8 matrices, BF16 KV, F32 recurrent state, standard FP8 greedy verify and DSpine-b16 (FP8 layers and readout, draft vocabulary 98,304). Set maximum context to 20,480, generation limit 128, seed 2026, temperature 0 and fixed draft K=7. Use a 512-row prefill tile, wavefront enabled. Feed the 39-token code continuation, 16,384-token prose continuation and “Describe the colored shapes in this image.” with its 1,200-patch image. Input file SHA-256 prefixes in that order (text IDs, text IDs, image prompt and PNG) are `5e5cb4319e69`, `5968d3fc6901`, `c451d0efeca9` and `87ea079a9cf7`.

The stock control ran with communication off, a 16 MiB recipe ring and the 20 MiB firmware pool setting. For treatment, use the previously validated v8 diagnostic image (SHA-256 `20582add5009c0963febcffa0720b7b74a7d853cbcaaa8cded500c2585971b81`) and its existing mailbox reader (SHA-256 `19ab3ee9456cf0e71cad7cbb64b9b586a0f00d0aa48f01a0aa5ef132f5a6ffcc`), host polling disabled. **One of 24 NIC ARC cores** recorded. The other cores do not accept the recorder command in this image. The host reader spent 119.0 and 118.8 ms respectively over two 20.7 s recording sessions. Each session copied all 2,333 records, with zero reported ring overwrites. This comparison measures the combined image and reader treatment.

## Request times and identity

Ranges give the two observations in each mode. Time deltas compare arithmetic means of the engine-reported decode durations. Individual observations include host enqueue, wait and read-back time. [Request CSV](requests.csv)

| Request | Engine TTFT off / on (ms) | Prefill off / on (tok/s) | Decode off / on (tok/s) | Mean decode time change |
|---|---|---|---|---:|
| Short text | 24.4–24.5 / 24.4 | 1594.9–1596.8 / 1596.9–1597.7 | 300.22–300.29 / 300.22–300.25 | +0.012% |
| Long text | 2421.8 / 2421.8–2422.0 | 6765.1 / 6764.7–6765.3 | 161.34–161.35 / 161.33–161.36 | −0.006% |
| Image + text (311 tokens) | 99.8–100.1 / 99.6–99.8 | 3108.3–3117.5 / 3114.7–3123.8 | 143.92–143.94 / 143.91–143.92 | +0.024% |

Direct array equality held across all four processes for all 128, 128 and 62 generated token IDs respectively, including the first token. The image response identified the red square and blue circle. The identity reference was fixed-K recorder-off. Two repeats per condition resolve large effects only. Startup, K=0 identity and network latency are outside this comparison.

![TTFT and generation step time in each of four processes for short text, long text and vision](matched-runs.svg)

## Where the device made progress

Each sampled signal set contributes the first MME, TPC and EDMA slot. A checkpoint records every 64 MME increments. Grimoire's Gaudi 2 register evidence gives a 15-bit sync-object value (vendor register definition, tier B, summarized in g2-opt-manual 86166452, tier D). Counters mark progress. Engine busy time and instruction stalls require separate evidence. Intel documents operation timelines and utilization in its low-level profiler. [Intel profiling workflow](https://docs.habana.ai/en/latest/Profiling/Profiling_Workflow.html)

The reader timestamps request markers on the host monotonic clock and aligns them with the firmware start marker and measured 976 MHz timer. Assign the contiguous runs of records with at least 16 MME checkpoints to decode and compare with the engine's launch count. Earlier records in the request window can include setup and transitions. A request boundary can shift by a record across captures. The pre-decode window and the engine's TTFT have different endpoints. See the per-capture counts, medians and interval unions. [Progress CSV](progress.csv)

- **Long prefill.** Clean records ending with (MME,TPC,EDMA) = (126,256,215) occurred 1,153 and 1,141 times. Their disjoint observed spans totaled 1,257.5 and 1,244.1 ms respectively. The union across all pre-decode records measured 2,315.2 and 2,315.1 ms in windows of 2,425.2 and 2,425.0 ms. The median gap following a clean record was 0.039 ms. The class counts establish progress by all three classes within the same launches. The recorder cannot establish their concurrent execution or attribute this shape to an individual graph node.
- **Generation.** Short and long text emitted 5.522 and 3.432 tokens per launch. Clean records typically reached the same final counts of (1193,1536,273). Short-text median time to 1,024 MME signals was 15.634 / 15.629 ms across captures. Long-text time was 16.959 / 16.956 ms. From that checkpoint to the last observed change took another 2.303 / 2.305 ms for short text and 3.843 / 3.842 ms for long text. Both earlier progress and the tail contributed to the longer step. Host wait overlaps device work. These two prompts differ in content as well as length.
- **Vision and the next optimization.** Both captures saw 24 decode-shaped launches for 23 reported generation steps. Both engine logs independently measured **18.3 ms draining one already-enqueued step after EOS**. Test a device-side early exit for work whose preceding verified step has committed EOS. Measure time to serve the next queued request alongside token identity and ordinary nonterminal throughput. The 18.3 ms occurs after the user's last token. Any throughput gain remains to be measured.

The progress CSV excludes reset-flagged records from median durations and final counts. Its gap is the signed next-start minus previous-last-change time following an unflagged record. Its union includes flagged records, where a sampled counter decrease can extend the apparent last-change time into reset. No recorded intervals overlapped in the request windows. Unsampled slots can still be active in a reported gap.
