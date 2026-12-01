# Collecting speculative results before the next launch

The experimental switch `GAUDIUM_SPEC_DEFER=1` makes the dense Qwen host loop collect the pending step before it can submit another. Once a verified step yields EOS, the existing token loop stops. With the switch off, the normal device-drafter pipeline can enqueue the next step while its predecessor runs. The host learns of EOS when it collects the result. A launch already accepted by the runtime runs to completion. The normal stop path waits on the compute stream and discards its unused tokens. Device teardown drains the streams. The single-flight treatment changes only the submission decision. Both arms use the existing event, parity buffers, token acceptance, budget, cancellation and drain paths.

Gaudium's event and synchronization calls are the boundary used in this experiment. The Gaudi Grimoire tier-B Synapse stream implementation and Intel's documented blocking stream synchronization agree with this interpretation. [Intel stream synchronization example](https://docs.habana.ai/en/latest/API_Reference_Guides/HCCL_APIs/Using_HCCL.html)

## Measured queued requests

**Keep the pipeline as the default.** Deferral brought the queued successor its first visible content 8.76 ms sooner after the 56-token text answer and 17.10 ms sooner after the 22-token image caption. After the 384-token story the successor waited 96.98 ms longer. These are differences between observed medians.

Two independent off/on/on/off series each began from a parked service. Each mode contributed 24 measured pairs per workload (six in each of four processes), 144 pairs overall. All 144 successors arrived during their predecessor’s answer. Each cell gives **pipeline → deferred**. Timing cells show median (sample p95), and rate cells show median (sample p05). With 24 repeats the nearest-rank tails are the second largest and second smallest observations. They describe repeatability on these prompts.

| Metric | Text EOS | Vision EOS | Long generation, length cap |
|---|---:|---:|---:|
| Successor client TTFT, ms | 440.55 (440.94) → 431.78 (433.50) | 123.47 (123.83) → 106.37 (107.12) | 3,683.41 (3,683.88) → 3,780.39 (3,788.34) |
| Successor server queue, ms | 414.26 (414.61) → 405.55 (407.26) | 96.69 (96.92) → 79.59 (80.28) | 3,657.14 (3,657.65) → 3,754.14 (3,762.05) |
| Prior visible answer, ms | 422.18 (422.87) → 432.09 (433.83) | 175.63 (178.98) → 177.10 (180.62) | 3,684.02 (3,684.48) → 3,781.02 (3,788.88) |
| Prior HTTP response, ms | 441.08 (441.47) → 432.32 (434.04) | 194.59 (197.95) → 177.35 (180.91) | 3,684.32 (3,684.76) → 3,781.28 (3,789.24) |
| Prior decode, tok/s | 139.00 (138.83) → 135.61 (135.03) | 268.84 (267.83) → 263.58 (260.94) | 104.73 (104.71) → 102.02 (101.81) |
| Prior post-answer drain, ms | 18.70 (18.70) → 0.00 (0.00) | 18.70 (18.70) → 0.00 (0.00) | 0.00 (0.00) → 0.00 (0.00) |
| Both requests completed, req/min | 172.48 (172.30) → 173.49 (172.82) | 266.67 (264.72) → 274.45 (272.56) | 30.46 (30.46) → 29.70 (29.64) |

The pipeline spent a median 18.7 ms draining after both EOS answers. With deferral this fell to 0.0 ms at the 0.1 ms diagnostic resolution. The cost of losing overlap appeared before the last token. Median decode duration increased by 9.93 ms across 21 steps for text, 1.56 ms across four steps for vision, and 97.00 ms across 195 steps for the long control. The long control had zero post-answer drain in both modes. The 64-token successor also reached its length limit in every pair. It used the same process-wide scheduling mode as the prior answer.

Pooling both completed requests over measured pair windows gave 172.45 → 173.34 req/min for text, 266.06 → 273.83 for vision and 30.46 → 29.69 for the long control. These are two-request bursts, excluding warm-ups and gaps between bursts. Continuous saturation and mixed production traffic were outside this workload.

Token arrays matched exactly for all four distinct prompts across both schedules and the separate greedy K=0 references, including EOS. The comparison covered 288 timed responses, 48 warm-up responses and 12 reference responses. A pilot used a longer vision instruction whose completion hit the cap. It was excluded before the first matched block.

![Queued successor timing and completed requests per minute](eos-queue.svg)

![Prior answer duration, decode rate, drain and successor wait](eos-cost.svg)

Repeat zero denotes warm-up or the separate K=0 reference. [Per-request CSV](per-request.csv) · [Timed pairs](pairs.csv) · [Medians and tails](summary.csv)

## Reproduction

Start a single-lane Qwen server for each of four independent processes in pipeline, deferred, deferred, pipeline order. Use the same binary, kernels, recipe cache, greedy sampling, DSpine-b16 at fixed K=7 and 4,096 context positions. The server used full-vocabulary FP8 drafter layers and readout, FP8 target/verify, BF16 KV and F32 recurrent state. Both arms used stock firmware and zero NIC ARC recorder cores. The driver reported 1.24.2.79e284b. Engine SHA-256 was `26b4792c5336fbb4bec7866fd36e3788a088e34225ce7104d629d59e04ea306f`. Configure the Qwen3.8-27B-FP8 checkpoint, its per-channel activation scales and packed weights, with vision enabled. Prefix cache and host cache were both off. The SDK communication layer was disabled with the 16 MiB recipe ring and 20 MiB firmware pool. The PNG SHA-256 was `87ea079a9cf7e6adfe94b9350c2ba245949bed136b0867fdc0cfba08feb94f86`. The image has 1,200 patches (300 image tokens). The client disables prompt reuse, fixes seed 2026, requests generated token IDs and disables thinking. For a K=0 reference, omit the drafter from a fifth server and run the same three pairs once.

The same server invocation serves both schedules. Set `DEFER` to 0 or 1. `TARGET`, `DRAFTER`, `PACKED`, `KERNELS` and `RECIPES` point to the target checkpoint, drafter checkpoint, per-channel pack, built kernels and recipe cache. Use the site's approved 20 MiB pool override for `SCAL_CFG_OVERRIDE_PATH`. For the K=0 reference remove both draft options.

```sh
ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false HBM_GLOBAL_MEM_SIZE_MEGAS=16 \
GAUDIUM_SPEC_DEFER="$DEFER" gaudium --serve --host 127.0.0.1 --port 18173 \
  --model "bench=$TARGET" --draft-model "bench=$DRAFTER" --draft-k 7 \
  --precision bench=fp8 --fp8-act "bench=$PACKED/act_scales_lc.txt" --fp8-cache "bench=$PACKED" \
  --parallel 1 --prefix-cache 0 --cache-ram 0 --vision-max-patches 1200 --max-ctx 4096 \
  --verbose --idle-park 0 --cache-dir "$RECIPES" --kernels "$KERNELS"
```

Run the workload against each server, using a fresh output filename. The client runs one uncounted warm-up pair for each prompt followed by six measured pairs for each prompt. For the reference use `--repeats 0`.

```sh
python3 tools/bench/eos_queue.py "$CHAT_COMPLETIONS_URL" "$MODEL_ID" "$IMAGE_PNG" "$OUTPUT_JSONL"
```

Each pair runs on two HTTP connections. The successor asks for the four seasons as soon as the prior stream delivers nonempty content. The client verifies that the successor started before the prior answer's last visible content and that the server measured over 1 ms in its queue. The prior either answers a short text question, describes the image, or generates a story up to a 384-token cap. A pair ends after both streams finish.

Client TTFT measures submission to the first nonempty text delta. Prior answer duration measures submission to last visible content. Response duration extends through the terminal stream event. The server reports queue time, decode duration, generated IDs and throughput; verbose step diagnostics give the compute-stream drain after the final token. Host waits overlap card execution. Reported throughput counts both requests and divides by elapsed pair wall time. Median and empirical tail statistics use complete pairs, with equal weight per repeat.
