# Direct Qwen4 prompt state

On one-lane Qwen4-35B-A3B Direct, with or without a drafter, set `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1`
to commit the FP32 GDN state on the last real row of a 32- or 64-row prompt
panel. Leave the variable unset for ordinary replay. The variant needs the
separate `direct_gdn_f32rc_gaudi2.o` kernel built by the TPC makefile. The lanes of `--parallel` read
prompts in the same panels and always commit, whatever the variable says.

Verification has to wait for the accepted row count. Prompt processing knows
that count before launch. The prompt kernel replays a pending input prefix
once, computes each row in the original order, saves the state after the last
real row and omits the delta-ring write. The next launch skips replay for
that committed panel. Smaller panels and speculative decisions keep their
original replay semantics. The convolution history still uses the true
previous slot. No BF16 mirror or reassociation is involved.

The commit works the same at every context. One function chooses each kernel
from the row count, the context and the option, the engine reads from the
kernels it bound whether a width commits, and a load is refused if a width
that must commit has no commit kernel. Builds from #548 up to the fix
of #565 ignored the option above 4,096 positions but skipped the replay
all the same, so the last wide tile of a prompt was missing from the
recurrent state. On those builds leave the variable at 0.

With the commit on, a single-stream 64-row prompt panel also skips the MoE
assignments of its padding rows (the rows after the last real one): its route
plan uses `direct_rows_group_trim_gaudi2.o`, its combine
`direct_mcomb_pad_gaudi2.o`, which writes zeros for those rows, and the
engine checks the routed counters against the exact bounds for the real
rows. Batched, prompt-only and smaller panels keep the full route plan. This
used to need the `q4-direct-t64-trim` build feature; it is now part of every
build, and the feature name has no effect.

## Measurements

The initial card screen used BF16 weights, head, KV and DFlash2, FP32 GDN,
one lane, greedy adaptive K in {1, 3, 7}, a 4,096-token context and three
independent 3,944-token prompts with a 24-token output budget.

| Metric | Ordinary replay | Commit |
|---|---:|---:|
| Median uncached prefill (ms) | 3,691.2 | 3,293.3 |
| Median prompt tokens/s | 1,068.5 | 1,197.6 |
| Retrievals, including formatted answers | 3/3 | 3/3 |
| Warm short-prompt median decode tokens/s | 272.67 | 273.13 |
| Warm short-prompt aggregate end-to-end tokens/s | 249.76 | 250.07 |
| Warm short-prompt median ms/step | 10.715 | 10.700 |
| Warm short-prompt median prefill (ms) | 53.55 | 53.80 |

All 24 long-prompt IDs and all 1,024 IDs from eight 128-token completions
matched the controls. The simulator checks replay, state readout, partial
panels and untouched delta storage. The sample is small and short replies
are unsuitable for a steady decode estimate. The change targets prefill.

## Fidelity and resource checks

The BF16 non-speculative control and the committed variant generated identical
IDs on all eight coding, math, JSON and function-call cases (348 IDs, EOS
included). Both returned five strictly formatted and six content-correct
answers. The sampled HTTP screen matched the control on 61 pairs per arm
(3,570 IDs per arm, including boundary checks). Across the 50 timed samples
the draft path averaged 2.291 output IDs per decode step. Median decode was
170.4 tokens/s and the combined client rate was 145.5 tokens/s. These
measurements support correctness of sampled decoding. The paired median
decode ratio against ordinary DFlash2 was 1.0002.

A separate instrumented run submitted the same 1,723 input IDs as a teacher
forced BF16 control, using 26 full panels of 64 and one panel of 59. From
the final prefix position onward, every one of the 1,708 scored rows matched
the control at all 248,320 BF16 logits. Each row was checked against its
recorded digest. Perplexity was 3.645483 on both arms, with zero change in
mean NLL and zero KL divergence. This test includes the transition from a
full to a partial panel. Dump timings are excluded above.

Both memory plans totalled 79.43 GiB, including 66.39 GiB of weights,
0.09 GiB of KV, 0.87 GiB of recurrent state and 11.95 GiB of scratch.
Peak host RSS for the long-prompt runs was 2,327,124 KiB for replay and
2,331,452 KiB for commit. The warm short-prompt median of the per-request
mean accepted lengths was 2.923 on both arms. Physical HBM traffic and
engine-active counters were unavailable for these runs. The change uses
the existing Reports image and SDK. These measurements ran at a
4,096-token context. Results for longer standalone batches belong to the
separate batch engine.
