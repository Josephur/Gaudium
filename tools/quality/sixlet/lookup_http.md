# Sampled Qwen4 prompt lookup on loopback

This client checks an existing single-lane Gaudium test endpoint. It uses the standard Python library, [lookup.py](lookup.py) and the checkout's offline tokenizer and parser. It never starts a server. The default live test sends requests serially, cancels one of its own streams and verifies the next complete reply.

## Check the plan offline

Follow [Build and verify](README.md#build-and-verify) to compile `host.rs` and set `src`, `work` and `model`. The `--model` argument points to the local tokenizer directory. Set `alias` to the served model ID. Both commands below work without a running server.

```bash
host=(--host "$work/host" --model "$model")
python3 -B -S "$src/test_lookup_http.py" "${host[@]}"
python3 -B -S "$src/lookup_http.py" "${host[@]}" --alias "$alias" --dry-run
```

## Capture and replay

Use an idle, isolated BF16 Qwen4 Direct DFlash2 endpoint built with prompt lookup enabled. Set `port` to its local HTTP port. The client accepts only loopback IP addresses and `localhost`, uses direct HTTP connections and follows no redirects. It requires Gaudium's chat, control and engine reporting extensions. Choose a new output directory outside the checkout. Keep the archived requests, streams, IDs and timings private.

```bash
python3 -B -S "$src/lookup_http.py" "${host[@]}" --alias "$alias" \
    --base "http://localhost:$port" --out "$work/sampled"
python3 -B -S "$src/lookup_http.py" "${host[@]}" --rescore "$work/sampled"
```

The default pairs each candidate with an explicit `gaudium_method="0"` request on the same endpoint. If the endpoint cannot select K=0 per request, first capture controls on an independent K=0 alias with matching target weights, precision and tokenizer. Set `control_alias` and `control_port` for that endpoint.

```bash
python3 -B -S "$src/lookup_http.py" "${host[@]}" --alias "$control_alias" \
    --base "http://localhost:$control_port" --serial-only --out "$work/controls"
python3 -B -S "$src/lookup_http.py" "${host[@]}" --alias "$alias" \
    --base "http://localhost:$port" --reference "$work/controls" --out "$work/paired"
python3 -B -S "$src/lookup_http.py" "${host[@]}" --rescore "$work/paired" --reference "$work/controls"
```

Replay reads the plan, requests, SSE events, wire metadata and selected engine fields from disk. It reconstructs every request and revalidates each stream. A summary alone is insufficient. The server reports prompt length and cache usage. It does not attest to the exact input IDs or checkpoint revision, so keep the endpoint configuration with the capture.

## Interpret the evidence

- Eleven matched requests cover copying, two code edits, repeated instructions, a periodic phrase, a generated integer series, a near-limit prompt and sampler controls. They include top-k values 0, 32, 128 and 129, plus two seeds that agree in the low 32 bits. Seed sensitivity is a diagnostic on these draws. A repeated sample can fail this check even when its seed was honored.
- Each pair must have identical generated IDs, finish reason, content and reasoning. The grader checks usage against the prompt length and emitted count, checks EOS placement, and independently replays the IDs through the chat parser. Task correctness is reported separately. A shared wrong answer can be lossless.
- Nine pairs require a sampled lookup-enabled engine and actual draft activity. The logprob and penalty requests exercise the K=0 fallback. The client verifies selected logprob token bytes, alternative ordering and probability mass, compares returned logprob rows, and checks that asking for logprobs preserved the draw. It reports whether penalties changed the draw.
- The engine selects one resident width policy. A fixed-width selector counts as exercised only if its sampled response proves that route and matches K=0. An unavailable width must return the specific HTTP 400 method refusal. The engine combines neural and lookup proposals in its draft counters. Individual lookup hits, accepted lookup IDs and speedup attributable to lookup remain unknown.
- Cancellation targets the stream's own ID after at least two launches and three reported output tokens. Acknowledgement, a shorter exact prefix, a cancelled finish and full recovery must all pass. The final prefix may include more tokens than the cancellation trigger. Use `--skip-cancel` to omit this test explicitly.

The client exits with status 0 on success, 1 on verification or transport failure and 2 for invalid arguments. A failed live capture preserves partial evidence and records the error in `failure.json`. A controls-only run makes no speculative identity claim.
