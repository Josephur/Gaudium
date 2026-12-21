# Mixed-length Qwen4 serving latency

[mixed_itl.py](mixed_itl.py) checks eight-lane greedy K=0 serving with a long prompt arriving during seven short decodes. It imports [mixed_sampling.py](mixed_sampling.py) from the same directory and uses the Python 3.10+ standard library. Offline commands never connect to the server.

## Replay or compare captures

Set `capture` to an archived run directory. For comparisons, set `baseline` and `candidate` to directories containing the same wave schedule and request settings. Each directory must contain the original plan, serial references, requests, SSE streams, timestamps and slot snapshots. Generated summaries alone are insufficient.

```bash
src="$(git rev-parse --show-toplevel)/tools/quality/sixlet"
work=$(mktemp -d)
python3 -B -S "$src/test_mixed_itl.py"
python3 -B -S "$src/mixed_itl.py" --dry-run --long-tokens 3500 --cancel
python3 -B -S "$src/mixed_itl.py" --rescore "$capture" --out "$work/replay"
python3 -B -S "$src/mixed_itl.py" --compare "$baseline" "$candidate" --out "$work/comparison"
```

Omit `--out` for a read-only report on stdout. Otherwise use a new directory outside the checkout. Replay writes `summary.json` and `rows.jsonl`. Comparison writes `comparison.json` with candidate minus baseline deltas in milliseconds. The tool rebuilds the plan, checks every request and verifies the original token IDs, finish reason, text, reasoning, usage and zero cache reuse. A cancelled stream must match a shorter prefix of its serial control. Malformed evidence or identity mismatches fail the run. Warnings identify missing timing or concurrency evidence.

## Collect a new capture

Use an existing, isolated BF16 Qwen4 Direct K=0 endpoint with eight lanes, BF16 KV and enough room for the long prompt and reply. Set `port` to its loopback HTTP port and `alias` to the served model ID. The client never starts a server. Keep raw captures private.

```bash
python3 -B -S "$src/mixed_itl.py" --base "http://localhost:$port" --model "$alias" \
    --long-tokens 3500 --long-new 16 --short-new 64 --rounds 2 --inject-at 3 \
    --overflow 4 --cancel --out "$work/capture"
```

One serial control per prompt initializes the model and supplies the reference answers. The four short prompts contain 47, 48, 56 and 55 tokens. The long inventory can be resized with `--long-tokens`, for example to 8000. The verifier checks actual prompt counts. Use `--serial-only` to collect controls separately. Pass that directory or its `serial.json` to `--reference` for subsequent runs with matching configuration. This trusts the supplied serial references and sends one excluded startup request.

The default two rounds alternate control then mixed, followed by mixed then control. After seven clients each report the third token, the eighth sends a short control or the long prompt. The extra pair of waves adds four more short clients after the eighth request is sent. Use `--overflow 0` to skip those waves, or `--inject-at 0` to release all clients together. Serial and startup requests, cancellation and recovery stay outside the latency groups.

## Read the evidence

- **Inter-token latency (ITL)** is the gap between client receipts of adjacent token counts, timed on complete SSE data lines with a monotonic clock. A counter jump leaves the affected arrivals unknown. Duplicate counters, progress messages and final usage never fill in gaps. The report separates first visible content, first token, queue time, server TTFT, SSE frame gaps and server counter deltas. Client gaps include transport and buffering.
- **P50 and P95** use nearest rank over the pooled exact intervals of the first seven short streams, grouped by client count and control or mixed kind. The same seven positions contribute across repeated rounds. The eighth stream and overflow clients have separate wave summaries. `max_gap_by_request_ms` summarizes each request's worst gap. Check `missing_intervals` before comparing percentiles.
- **Injection** spans the eighth client's request start through its first observed token, including queueing. The touching set retains gaps straddling either boundary. The enclosed set counts gaps entirely within the window. A gap spanning the whole window can appear only in the touching set.
- **Concurrency** requires a single snapshot with distinct slot IDs and distinct active job IDs matching the streams. The long-prefill overlap count includes only the first seven short jobs seen decoding in that same sample. `all_responses_open_ms` measures the interval from the last response headers to the earliest stream completion. Twelve open responses can share eight slots. Check the extra clients' queue times and `overflow_jobs_observed` before drawing conclusions about their lane assignments. `--no-slots` disables this evidence.
- **Cancellation** adds two eight-client short waves. The client cancels the first stream by its own ID after at least three output tokens. The report checks acknowledgement, the final exact prefix, peers still in flight, and every recovery reply. It identifies which recovery job was observed on the cancelled slot. Replaying the original prompt and reusing the original slot are separate checks.

## Card baseline

One HL-225 ran Qwen4-35B-A3B Direct with eight lanes, 4,096 positions
per lane, BF16 weights, head and KV, FP32 recurrent state and greedy
K=0. There was no drafter. The client submitted a 3,500-token prompt
during seven short generations. These are the gaps between token
receipts on the seven short streams, pooling two rounds with eight
clients and one with twelve. The control wave used the same load
pattern with a short prompt in place of the long one.

| Clients | Long prompt | Gaps | p95 gap (ms) | Worst gap (ms) | p95 first token (ms) |
|---:|:---:|---:|---:|---:|---:|
| 8 | No | 882 | 18.566 | 23.876 | 1,032.716 |
| 8 | Yes | 882 | 18.840 | 31.813 | 1,034.407 |
| 12 | No | 441 | 18.362 | 27.790 | 1,020.498 |
| 12 | Yes | 441 | 22.743 | 24.148 | 1,032.755 |

The seven short streams all received tokens during the long prefill.
The long request in each eight-client round took about 58 seconds to
reach its first token. Both twelve-client waves had twelve open
responses and all eight slots occupied. The sample does not identify
the eventual slots of the other four requests. These few waves cannot
establish a tail-latency guarantee.

Five serial references supplied 272 output IDs. The 72 subsequent
responses matched 4,404 IDs, counting the four-token prefix from the
cancelled request. The server acknowledged cancellation after the third
receipt. The other seven responses were open at that point, and three
had token receipts both before and after it. All eight recovery requests
matched, including a different prompt on the cancelled slot.

The planned 68.39 GiB comprised 65.28 GiB of weights, 0.81 GiB of
KV, 1.66 GiB of state and 0.64 GiB of scratch. Peak host RSS was
1,221,732 KiB. Client receipt gaps include network and buffering effects.
The capture has no physical memory transaction counters.
