# Collecting speculative results before the next launch

The experimental switch `GAUDIUM_SPEC_DEFER=1` makes the dense Qwen host loop collect the pending step before it can submit another. Once a verified step yields EOS, the existing token loop stops. With the switch off, the normal device-drafter pipeline can enqueue the next step while its predecessor runs. The host learns of EOS when it collects the result. A launch already accepted by the runtime runs to completion. The normal stop path waits on the compute stream and discards its unused tokens. Device teardown drains the streams. The single-flight treatment changes only the submission decision. Both arms use the existing event, parity buffers, token acceptance, budget, cancellation and drain paths.

Gaudium's event and synchronization calls are the boundary used in this experiment. The Gaudi Grimoire tier-B Synapse stream implementation and Intel's documented blocking stream synchronization agree with this interpretation. [Intel stream synchronization example](https://docs.habana.ai/en/latest/API_Reference_Guides/HCCL_APIs/Using_HCCL.html)

## Reproduction

Start a single-lane Qwen server for each of four independent processes in pipeline, deferred, deferred, pipeline order. Use the same binary, kernels, recipe cache, greedy sampling, DSpine-b16 at fixed K=7 and 4,096 context positions. Configure the Qwen3.8-27B-FP8 checkpoint, its per-channel activation scales and packed weights, with vision enabled. The image has 1,200 patches (300 image tokens). The client disables prompt reuse, fixes seed 2026, requests generated token IDs and disables thinking. For a K=0 reference, omit the drafter from a fifth server and run the same three pairs once.

Run the workload against each warm server, using a fresh output filename. The client runs one uncounted warm-up pair for each prompt followed by six measured pairs for each prompt. For the reference use `--repeats 0`.

```sh
python3 tools/bench/eos_queue.py "$CHAT_COMPLETIONS_URL" "$MODEL_ID" "$IMAGE_PNG" "$OUTPUT_JSONL"
```

Each pair runs on two HTTP connections. The successor asks for the four seasons as soon as the prior stream delivers nonempty content. The client verifies that the successor started before the prior answer's last visible content and that the server measured over 1 ms in its queue. The prior either answers a short text question, describes the image, or generates a story up to a 384-token cap. A pair ends after both streams finish.

Client TTFT measures submission to the first nonempty text delta. Prior answer duration measures submission to last visible content. Response duration extends through the terminal stream event. The server reports queue time, decode duration, generated IDs and throughput; verbose step diagnostics give the compute-stream drain after the final token. Host waits overlap card execution. Reported throughput counts both requests and divides by elapsed pair wall time. Median and empirical tail statistics use complete pairs, with equal weight per repeat.
