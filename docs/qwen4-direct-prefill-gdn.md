# Direct Qwen4 prompt state

## One recurrence for every step

The FP32 state of the DeltaNet recurrence is defined on the grid of positions: it moves once per
chunk of 64 positions, and a row adds the rows of its own chunk before it, in an order that depends
on the position alone. So a reply does not depend on how its rows came in: one row a step, a
drafted step, a lane, or prompt tiles of any size, cold or behind a kept prompt, give the same
bits. `kernels/tpc/gdn_grid.h` holds the arithmetic. Three builds of `gdn_grid_gaudi2.c` run it:
for steps of up to 16 rows, for prompt tiles of 32 and 64 rows, and for wider tiles.

Each recurrent layer keeps three tensors, and a step of up to 64 rows updates them in place:

| Tensor | Content |
|---|---|
| `gs` | the state in front of a chunk, for the chunks of even and of odd number |
| `gk` | the keys of the current and the last chunk |
| `gd` | the other rows of the current and the last chunk |

A step has one launch, which goes through the chunks that its rows touch. When the rows reach the
end of a chunk it writes the state behind the chunk into the other half of `gs` and goes on from the
copy in its registers: a launch never reads back what it stored. A rejected draft leaves nothing to undo: the rows behind the cursor are
written again before a later row reads them.

A tile above 64 rows starts on an even chunk and holds whole ones, so it leaves no rows behind. It
reads the even half of `gs` and writes the odd one, and a copy (60 MB for all layers) puts the
result into the even half when the tile is done. A prompt block hands the state from part to part
through its own scratch in the same way. So a block that is stopped half way changes nothing the
lane reads.

## `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT`

The option is on unless the variable is `0`, which is for comparisons only: it gives the same
replies, but the first 32,768 positions are then read in steps of 8 rows, which is slower. A start
without `--q4-direct` refuses only a `1` that somebody set.

On one-lane Qwen4-35B-A3B Direct, with or without a drafter, the option gives every prompt width
one program instead of two. The convolution states alternate between two sides. With the option a
prompt tile copies its last row back to the first side, so that the next step can start there. It
is also what tiles above 64 rows need.

With the commit on, a single-stream 64-row prompt panel also skips the MoE
assignments of its padding rows (the rows after the last real one): its route
plan uses `direct_rows_group_trim_gaudi2.o`, its combine
`direct_mcomb_pad_gaudi2.o`, which writes zeros for those rows, and the
engine checks the routed counters against the exact bounds for the real
rows. Batched, prompt-only and smaller panels keep the full route plan. This
used to need the `q4-direct-t64-trim` build feature; it is now part of every
build, and the feature name has no effect.

## What a load leaves out when command pages run short

`multi/live/order.rs` lists the parts a load adds behind the programs it cannot do without. What comes
last is the first to go, whole, with one line at load. No part that is left out changes a reply.

1. The 64-row prompt tile, then the widest tile, each with its attention in place, the copies of its
   state and the drafter behind it.
2. With several lanes: the step of 4 rows for a lane that writes alone, then the shared step of 2 rows a
   lane where one of 4 rows is loaded too, then the step of 1 row for a lane that writes alone. Then the
   32-row tile (one lane: 128 or 32 rows) and the lanes' own steps of 8 and 2 rows.
3. With one lane: the kept positions, the reply steps for the first 65,536 positions, the prompt block,
   the reply steps for longer fronts of the context, then those that read the first positions in place.
4. The shorter forms of the widest tile's attention.

## Scores that are not finite

A sum with a value that is not finite is not finite, even where that value has the weight 0. So such a value must not lie where another step or request multiplies it by 0.

- The attention of a reply step copies the values its rows picked, and leaves the rest of its place as it is. In a step that lanes share, attentions of different lanes never have the same place. After every reply step the host looks at the scores of each row whose greedy token is 0, padding rows and idle lanes included. If they are not finite, it clears the places before the next step. A step without token 0 costs nothing.
- Prompt tiles read whole chunks of the K/V rows. After a tile with scores that are not finite, or a step of a lane that writes alone, the rows are cleared before the next prompt. With several lanes, that is the area where prompts are read, with what the drafter keeps there.
- With several lanes, a lane that got such a row is offered to nobody: no other request, shelf, host memory or file takes its rows or kept positions, and another prompt that starts the same is read anew. Its rows, state and drafter are cleared at once if it has no request, or else before its next one starts.
- The scores are the only check. The expert routing does not look for such values: a row that is NaN gets real experts with the weights NaN, and the card refuses nothing. The value goes on through the recurrent state to the prompt's last row, whose scores show it. A key that is not finite gets the weight 0 in a reply step, which leaves no trace in the scores.
- A prompt that was cancelled before it had scores is not checked. Its rows stay on the card for a request that starts the same, and go to no shelf, host memory or file. If they are not finite, one later request may end with the error, and the rows are cleared behind it.
- A request whose row has such scores ends alone with an error, with one lane and with several. The other lanes are not affected.
- The Direct engines of the other models read prompts and replies in place in the same way, and do not clear rows between requests. There the model closes behind scores that are not finite, whether it has experts or not, and the next request loads it again, at most twice within 30 minutes. After that the card stays closed until the server starts again. Requests on other lanes end with an error that says another request was the cause. They can be sent again.

## Measurements of the option before the chunked recurrence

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
