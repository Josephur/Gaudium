# One-stream Qwen4 Direct on 0.0.3

One Intel Gaudi 2 ran Qwen4-35B-A3B with BF16 dense, expert and output weights,
BF16 KV, FP32 recurrent state, BF16 DFlash2 and greedy verification. The
context limit was 4,096. One user sent code, math, JSON and prose prompts
with 45, 54, 50 and 44 input tokens. Each request returned 128 tokens with
EOS stopping disabled. The same four requests ran twice per process. No
prefix cache or other lanes contributed tokens.

The stock binary ran three times. The integrated binary ran once. Each
column below uses the second pass through the four prompts, with total
tokens divided by total elapsed time. Each stock figure is the highest
rate for that metric across the three runs.

| Rate in tokens per second | Stock best | 0.0.3 with single-stream changes | Change |
| --- | ---: | ---: | ---: |
| Decode, excluding first token | 276.82 | 277.32 | +0.18% |
| Prefill through first token | 902.29 | 947.01 | +4.96% |
| End to end, excluding model load | 249.76 | 251.52 | +0.71% |

All 1,024 generated IDs matched the original and the K=0 reference. Decode
was effectively tied. The warm pass generated 508 tokens after the first
tokens in 169 launches, averaging 3.006 tokens per launch and 10.839 ms
per launch. Median time to first token was 50.9 ms. The first pass delivered
277.40 decode and 945.62 prefill tokens per second. Planned HBM was
79.43 GiB and peak process RSS was 2,282 MiB. Hardware traffic and active
engine intervals were unavailable. The short prompts do not establish
throughput at longer contexts or under concurrency.

The build enabled `q4-direct-single,q4-direct-t64-trim` with
`GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1`. Padding removal applies only to
the single-stream 64-row committed prompt. The 4K suffix index is limited
to DFlash2 text requests without a DFusion session. For an active DFusion
session, the release proposal protocol remains in control. The integrated
server uses the 0.0.3 request and sampling protocols. The separate top-64
readout experiment has no role in this measurement.
