# Rapid

Rapid loads a model once and runs competing prefill and decode programs on the same real tokens. It swaps the program **between replays** on every card in the grant. Weights stay in place. Each replay starts at the same prompt position with equivalent starting state, restored or rebuilt by the adapter.

## Pick the model first

Use the same model on `plan`, `init` and `run`. Use the session ID alone to select the model on `next`. Start small.

```sh
tools/rapid plan both --model gemma4 --count 2
tools/rapid run both --model gemma4 --count 2 --prepare-only
# Only the authorized queue owner runs this line.
tools/rapid run both --model gemma4 --count 2 --wait 120
```

| Model | Available experiments | Context in tokens |
|---|---|---|
| `nano`, `flash` | NemoChonk Direct V2, schedules, tiles, pipeline, TPC replacement and scratch | 1,024–262,144 |
| `gemma4`, `inkling2` | Single-card schedules, native single lane | 4,096 (default) or 8,192 |
| `muse`, `qwen3` | Single-card schedules, native single lane | 1,024–8,192, default 8,192 |
| `qwen4` | Single-card schedules, the block verifier that serves without a drafter | 1,024–8,192, default 4,096 |

Select the checkpoint explicitly. `gemma4` selects E2B. `gemma4-e4b`, `gemma4-12b` and `gemma4-31b` use the same adapter. `qwen3` selects 8B. `qwen3.6` selects 35B-A3B and `qwen3.8` selects 27B. `qwen4` selects 35B-A3B, `muse` selects Glimmer 1.5 30B and `inkling2` selects Mini. Captures stay tied to the original selector.

The five single-card adapters use the installed engine with K=0, BF16 requests and BF16 KV. Inkling uses its checkpoint expert unpacking. Qwen3 rounds physical KV capacity up to whole pages. Qwen3.6 preserves routed prefill sections. In a combined decode section it fixes the positions of routed operations and their direct inputs. Only independent work between those boundaries can move. Qwen4 rounds its allocation up to a multiple of 4,096 positions and holds its lookup table in RAM before the first timed sample. The report says so. A session that cannot hold the table in RAM stops before timing. These are experimental text-only paths. Check the exact checkpoint and precision in the site review. A successful preflight verifies tokenization, plan bounds and memory estimates. Executing the prepared programs and checking their outputs requires a grant.

For those adapters, use built-in candidates, `priority` in JSON, or `order` with a matching graph capture. Start with `tools/rapid init prefill --model muse --count 6`. Use prefill from position zero or one decode row after a positive prefix. Qwen4 defaults to 32 prefill rows or a 32-token prefix. The others default to 1,024. Each sample rebuilds the prefix outside the timer. Long prefixes can consume most of the lease. Skip extra scratch, kernel images, time ordering, chain, tile, pipeline and engine overrides. The remaining examples about those features apply to NemoChonk.

**Read single-card schedule evidence carefully.** Rapid compares finite final logits bit for bit on the fixed prompt. It times the forward pass as serving runs it, including the token read. It reads the scores for the comparison after the timer. It does not check every cache byte or sample a reply. Counts describe the programs a replay submitted. Confirm a promising schedule with a profiler and a separate generation benchmark. No worker compute breakdown is available on these adapters.

Each adapter replays the programs serving selects for one lane, K=0 and BF16, from the same builders: the native prompt tiles and the native step. Qwen3 keeps its paired and whole-step programs. Qwen4 uses the block verifier that serves greedy text without a drafter. The report then reads `The control is the program serving runs`. A report that reads `THE CONTROL IS NOT THE SERVED PROGRAM` names the difference. Rank schedules with such a screen. It does not predict serving speed. The Qwen adapters keep the native programs bound and prepare only changed programs in spare command pages, so a tight load can refuse more candidates.

Up to a context of 528,384 positions, a BF16 load of Inkling 2 with one lane already serves its decode steps in the order `priority` finds with the weights `[0,2,1,0,0,-32]` (`critical` of `GAUDIUM_DIRECT_STEP_ORDER`). The candidate with these weights then moves nothing and equals the control. To measure the steps in their listed order, or to compare both in one load, set `GAUDIUM_DIRECT_STEP_ORDER=listed` in the environment of the engine that Rapid starts. That candidate is then the program serving runs, and the report says that the control is not.

A candidate the engine cannot prepare appears as `refused` with the engine's reason. One whose scores are not finite appears as `nonfinite`. Rapid verifies the control again and continues with the next candidate. A failed drain, release or control still ends the session.

## First NemoChonk run

Start with a bottleneck from a profile. For NemoChonk Flash on four cards, run these checks in order.

```sh
tools/rapid plan prefill --model flash --count 6
tools/rapid doctor
tools/rapid run both --model flash --prepare-only
```

`plan` checks the list offline. `doctor` checks the selected engine's hooks. `--prepare-only` checks the actual model, kernels, token count and per-card memory on a configured site. None requests a card or measures speed.

**Only an authorized queue owner** runs the next command. It queues one group, screens 20 prefill candidates and 20 decode candidates, then releases all four cards automatically.

```sh
tools/rapid run both --model flash
```

Use `--model nano` for one card. `--cards N` selects an explicit placement. Check the printed model and card count. If your identity cannot start a session, send the owner your command and variant files. Never borrow an identity or open a second process on a card.

## Send another batch without reloading

A wait of 120 gives you up to two minutes of idle time after the planned work finishes. The lease and queue stop rules still apply. On a site whose adapter detaches sessions, `run` only relays the progress. The session continues when that terminal closes.

```sh
tools/rapid run prefill --model flash --count 6 --wait 120
```

Use the exact ID printed after `Joining the queue` from any shell. Replace the example ID. Send `next` at any time after that line, also while the session waits for a card, loads or measures. The batch takes the next free slot and runs when the rounds before it are done, without an idle gap.

```sh
SESSION=rapid-YYMMDDhhmmss-abcdef
tools/rapid next "$SESSION" decode --prefix 4096 --count 6 --samples 9
tools/rapid status "$SESSION" --until-ready
tools/rapid finish "$SESSION"
```

`status` alone shows progress, completed rounds and the time left to start new work. `finish` asks for release after submitted work. Each batch can set its own `--samples`. Wait for the closing report with its health checks, then use `tools/rapid report "$SESSION"` or add `--json`. Keep the review record even when an attempt failed.

| Situation | Command |
|---|---|
| The terminal of `run` is gone | `tools/rapid attach "$SESSION"` follows the session again. |
| Nothing follows the session and its card job has ended | `tools/rapid collect "$SESSION"` fetches the evidence and checks it. |
| The session should not run, or should stop now | `tools/rapid cancel "$SESSION"` leaves the queue. A running session stops after its current measurement, drains and releases the card. |

A batch that arrives after the runner stopped reading rounds is refused at submission and named as not run. Nothing of it was measured. Send it to a new session. A session that stops early keeps every round that ended with its own exact control. The report marks it `PARTIAL SESSION` and exits 1.

**One load for several runs.** A site adapter may add a `run` to a session of the same owner that is queued or running with the same model, cards, formats, context, scratch, prompt, control and engine. The run becomes further rounds of that session. It needs no second load, and a session still in the line saves the wait as well. The output reads `Joined your session ID` and continues with that session's progress. The session keeps its own `--wait` and `--minutes`. A run that asks for a longer idle window than the session has starts its own session. `--new-session` always loads again.

**A round must fit the lease.** After a round's first scored control the runner projects the round's length from that control. A round that cannot end before the queue stops new attempts is not started. The report reads `NOT STARTED round N`, the earlier rounds stay a clean result and the session closes. Send that batch to a new run, with fewer candidates or samples or more `--minutes`.

## Make your own alternatives

```sh
work=$(mktemp -d)
tools/rapid init prefill --cards 4 --rows 4096 --count 6 > "$work/ideas.json"
# Edit the list, then check it before booking cards.
tools/rapid plan prefill --model flash --rows 4096 --variants "$work/ideas.json"
tools/rapid run prefill --model flash --rows 4096 --variants "$work/ideas.json"
```

For example, this list tests three ways to run 4,096 rows on four cards. The middle one shows what the engine's chaining is worth.

```json
[
  {"id":"pair", "pipeline":2},
  {"id":"plain", "chain":false},
  {"id":"smaller", "tile":512, "priority":{"matrix":32, "depth":2}}
]
```

Use unique names. Rapid inserts the control. The control is the program the engine runs by itself, and a candidate changes only what it names. Remove `--count` when supplying a list. Repeat `--variants FILE` to combine several agents' lists. For two phases in one load, use `both --prefill FILE --decode FILE`. Files are resolved relative to their own manifest. Prepare lists before booking a grant.

| Choice | Effect |
|---|---|
| `tile` | Split prefill into equal tiles. Each is a multiple of 32, divides the measured rows and fits in 1,024 rows. The control uses the largest standard tile up to 1,024, which is the engine's own width with its default tile settings. If the site's settings give the prompt another width, the round is refused before the model loads. |
| `pipeline` | Limit simultaneous prefill tiles to 1 through the smaller of card count and tile count. The control uses the maximum, as the engine does. Use several tiles to test this. |
| `chain` | `true` chains expert work in prefill, `false` does not. Without it the engine's setting applies. |
| `time` | `true` issues prompt and writing programs in time order, `false` in the engine's listed order. Without it they keep the orders the engine resolved, for example those of a schedule preset. Chained expert groups use time ordering in either case. |
| `priority` | Change the order of ready operations after the native schedule. Legal dependencies still apply. Higher scores run first. Ties keep earlier indices. |
| `order` | Write a local scheduling algorithm for captured graphs. |
| `kernel` or `changes` | Compile and bind different TPC instructions with the original operands, shapes, scalars and launch contract. |

Priority keys accept integer weights from −1,024 to 1,024. `matrix` favors matrix work, `depth` the longest path left, `fanout` the most direct dependents, `bytes` the log₂ of matrix operand bytes, `position` later indices and `locality` the last engine used. Negative weights reverse the preference. Scaling all weights by the same positive factor makes the same policy.

## Replace code or supply a scheduler

Use the `Capture` paths from `status` or the completed run. `kernels-NNN.tsv` lists the targets actually bound by a control. `graphs-NNN.tsv` records operation kinds, sizes and predecessors. The files carry the engine and workload identity. Keep them intact.

**Change the math.** Use the engine selected by `doctor` for both building and running. Inspect the source, compiler diagnostics and pins before queuing. A digest identifies instructions. It cannot prove that edited code stays within its declared tensors.

```sh
tools/rapid kernels
tools/rapid kernel gdp_gate_gaudi2.o first.c second.c --out "$work/gates"
tools/rapid run prefill --model flash --variants "$work/gates/variants.json"
```

Use the generated `variants.json` as a starting point. Keep each `build` record intact. It names the full engine commit, `kernels/tpc/FILE.c` and the `tpc-clang` command. A raw make command omits the base needed to review the source diff. A site adapter refuses an object built for another engine than the session's. It also refuses a replacement whose target the latest matching control never bound, because that candidate would use a slot and measure nothing. Add `--allow-unbound` when a flag of the same candidate brings the kernel in.

For one source with a selector, use `--sweep UNROLL=1,2,4`. For a commit containing edited TPC sources and updated pins, set `KERNEL_COMMIT` and `KERNELS` to the commit and matching kernel capture. The command below builds eligible objects individually and together. `--active` skips targets absent from the capture. The source base must match. Rust changes in that commit stay out of the experiment.

```sh
tools/rapid changes "$KERNEL_COMMIT" --active "$KERNELS" --out "$work/change"
tools/rapid plan prefill --model flash --variants "$work/change/variants.json"
```

**Change the scheduler.** Set `GRAPHS` to the control capture for the same placement, formats, phase, prefix and rows. The example below assumes the default Flash prefill workload.

```sh
tools/rapid order "$GRAPHS" tools/rapid_lib/example_order.py --out "$work/order"
tools/rapid run prefill --model flash --variants "$work/order/variants.json"
```

The catalog combines matching graph shapes across workers. It does not record rank traversal. Vector byte counts are unknown and encoded as zero. Graphs with transfers, paired reductions or compact trains keep their native order and are absent from this catalog. A custom order from one control cannot describe the graphs of another. Use priority weights to screen post-chain reordering.

Copy [the example](../tools/rapid_lib/example_order.py) to edit. A trusted local Python script defines `order(nodes)` or a `planners` dictionary of named functions. Each node has `engine`, `bytes` and `after`. Return original indices with every parent before its children, or `None` to keep a graph unchanged. The runner receives checked permutations and validates them again against the bound graphs. Explicit orders use the control's program, so the capture and the session need the same baseline and the same engine settings. Do not combine them with priority, tile, pipeline, chain or time settings.

## What stays fixed

The multi-card adapter covers **NemoChonk Nano and Flash, Direct V2, one lane, K=0**. It runs token embedding, all blocks and the output head. The coordinator supports 1–8 workers. Every worker must acknowledge a switch before the next replay. One-card Nano and four-card Flash have hardware evidence. Eight-card Flash has passed host preflight only. A site may set a lower limit.

Rapid builds a private runner from a compatible committed engine. It drains work and replaces prepared Direct programs at a safe boundary. It cannot edit an executing graph, replace arbitrary Rust code or resize the arena in flight. A new checkpoint, card count, placement, layout, precision, context, scratch allocation or engine requires a fresh session. Serving, drafting and concurrent requests need their own benchmarks. No firmware change is required.

- **Memory** — Leave `--reserve-mib auto` on. After normal allocations on each card, Rapid sets aside a 256 MiB margin and takes one eighth of the remainder, rounded down to MiB and capped at 128 MiB. Little room can mean zero extra. Where the engine does not chain expert work by itself, Rapid takes the 512 MiB to 3 GiB that chained candidates need, if they fit. Without that room a list with `"chain":true` is refused before the model loads. Check the printed reserve. `0` disables it. Request a larger number at startup only if it fits. This is extra HBM scratch, separate from SRAM and context.
- **Inputs** — Prefill defaults to 1,024 rows after zero tokens. Select 32–1,024 by 32 or 2,048–8,192 by 1,024. Decode defaults to one writing row after 1,024 real tokens. A width of four measures one four-row forward pass. It does not generate four successive replies. `--prefix` is 0–8,192 by 32. The prompt and context must both cover prefix plus rows. Use `--prompt ab` for longer input. `--context 32768` and `--context 131072` increase allocated capacity only. Neither extends the 8,192-token prefix limit or creates more input tokens.
- **Samples** — Each arm takes three warm samples in prefill and seven in decode. Decode replays are short and noisy and cost little to repeat. `--samples 2..20` sets the count for a run or for one `next` batch.
- **Control** — `next` keeps the control of the session. Start a new session for another `--baseline`.
- **Limits** — 1–64 candidates per round, 16 rounds per load, 16 TPC objects per candidate and 64 distinct replacement images per load. Use a single phase for custom rows or prefix. `next` may change phase, rows and prefix within the original prompt and allocation.

## Read the result

The control runs before and after each candidate. On NemoChonk, Rapid restores the lane, recurrent state, convolution buffers and relevant KV and index rows before every replay. It checks tokens, finite logits bit for bit, and the committed state on every worker. The committed state is read through each block's current convolution side, so a tile size that ends on the other side still compares equal. A changed numerical method may need separate fidelity evaluation.

Rapid keeps one control output per workload for as long as the weights stay loaded. When a later round's control differs, the session stops with `reference changed since round K`. An earlier candidate may have altered resident state. Discard every round after K.

**How a lead is decided.** A candidate's samples are compared with the control samples taken directly before and after it. It leads when all three hold.

1. An exact one-sided rank test of its samples against those control samples gives a chance of at most 0.07. Three samples against six controls reach 1/84 when every candidate sample is faster.
2. Its median beats each of the two control medians by more than 3% and 0.5 µs.
3. The two control medians agree within 3%. Otherwise the row reads `unstable controls` and cannot lead.

The mirrored test marks a candidate slower. Everything else is a tie. More samples never make a real lead harder to show. Overlapping leaders share the shortlist.

Every measured NemoChonk candidate with worker records also shows its median compute time, the change against the adjacent control samples, and the two control medians. The same test runs on worker compute with a floor of 0.5% for prefill and 3% for decode. A row whose compute lead elapsed time does not confirm is labelled `compute lead`. Treat it as a reason to repeat with more samples. It is not a result. Check individual ranks because their changes can cancel in the sum. Use `report ID --json` for `compute_pair` and `compute_by_rank`.

Elapsed time covers the warm stage call as serving runs it, including normal host work, the head and the token pick. Reading every score for the comparison is a separate operation after the timer, and the report prints its cost per sample. On one card the report prints how much of the control's elapsed time lies outside the worker. A saving in compute shows smaller in elapsed time by that share. Upload, switching, first execution, restoration and comparison are outside the timer. Inspect `warm_us` separately for setup cost. Worker compute times can overlap. Use elapsed time to rank. `moved` counts only reordering after the native schedule. A native change can alter the program with zero moves.

**What the control runs.** On NemoChonk the control is the engine's own program: its defaults plus the session's environment, for every setting. There is no second list to maintain. After the load the runner prints what each card resolved, and the report shows it.

```text
Engine settings: fp8=1, full-fp8=0, experts=fp8-v2, dense=bf16, …, chain=1, prompt-order=time, write-order=polish-burst, schedule=chain-polish-burst, prewarm=1, tile=1024, slot=32, fine-scan=0
  Control: the engine's own program. Savings are against this program.
```

Formats, `chain`, both orders, the schedule preset, tile and slot width, `fine-scan` and `prewarm` always appear. Any other switch appears only when it is not at its default. A session whose cards resolved different settings stops before the first round.

The default lists hold both values of `chain` in prefill and of `time` in both phases (`plain` and `chain`, `time` and `listed`). A value the engine already uses gives the control's program. It reads `duplicate-control  same program as the control, not timed`. The other value measures what the engine's choice is worth.

`--baseline` overrides the control explicitly, per phase. What it does not name stays as the engine resolved it.

```sh
tools/rapid plan prefill --model flash --count 6 --baseline '{"prefill":{"chain":false}}'
```

Prefill accepts `tile`, `pipeline`, `chain` and `time`. Decode accepts `time`. The value is JSON text or a file. `--baseline none` is the same as leaving the option out. With a baseline the plan and the report print `Control as served: … (baseline given)`. One control holds for a whole session.

A graph capture belongs to the control it was taken from. It carries the engine settings, and the digest of the baseline if there was one. The client refuses an order whose capture names another baseline. The runner refuses it when the loaded engine resolved other settings.

A bundle of an older client names every switch in its plan lines. It keeps its meaning: without a baseline its control has chaining off.

| Result | Action |
|---|---|
| `SCREEN LEADER` or `SHORTLIST` | Repeat the contenders with `--repeat 2 --prompt b` for forward and reverse order on held-out input. |
| `compute lead` on a row | Repeat that candidate with more samples, for example `next ID PHASE --variants FILE --samples 9`. |
| `UNSTABLE`, `TIE` or `CONTROL` | Keep the control. Repeat noisy trials. A row with drifting controls cannot lead. |
| `duplicate-…` or `same program as …` | Count the effective program once for that workload. `duplicate-control` means the engine already runs this. |
| `DUPLICATES` | Every candidate compiled to a program already measured. Nothing was timed. Try different ideas. Exit 1. |
| `unused-kernel` or `unused-graph` | Inspect the capture and workload. A matching filename alone proves no coverage. |
| `refused` or `nonfinite` | The engine could not prepare the candidate, or its scores were not finite. Read the reason on the row. The other rows of the round stand. |
| `PARTIAL` or `FAILED` | Exit 1. Keep the evidence for diagnosis. Do not promote a candidate. |
| `PARTIAL SESSION` | The runner stopped before a clean close. The header names why and the card health after the run. Finished rounds are for diagnosis. Repeat a contender before relying on it. |
| `UNVERIFIED SESSION` | The runner finished, but the queue, live or health record did not pass. Check the queue log before using any number. |
| `NOT RUN round-NNN` | That batch arrived after the runner stopped reading, or the lease could not hold it. Send it to a new session. |
| `NOT STARTED round N` | The runner judged from the round's own control that it would not end inside the lease. No candidate of it ran. Send it again with fewer candidates or samples, or more `--minutes`. Exit 1. |
| Bad control, missing evidence, failed health checks or interruption | Stop. Check the queue log, worker records and release before trying again. |

A raw log alone cannot establish queue health. Keep the review file and report distinct exact programs, rejections and repeats. Confirm any winner with a matched end-to-end benchmark and [the repository checks](../AGENTS.md#5-correctness-and-measurement). Time saved in a stage does not establish a serving speedup.

## Site and host checks

The site supplies a compatible pinned engine, model files, real prompts and an ignored `.agents/tools/rapid-site` adapter in the common checkout. The adapter verifies the grant, workers, telemetry, health and release. It checks card health on every way out of a session, including a stop by the queue. It may run each session detached from the starting terminal and then answers `attach`, `collect` and `cancel`. An optional `.agents/tools/rapid-compile` provides the SDK compiler. Otherwise the kernel tools use local `tpc-clang`. See [all commands and options](reference.md#rapid-experiment-commands).

```sh
python3 -B tools/tests/test_rapid.py
(cd gaudium && cargo test --locked --test rapid)
(cd gaudium && cargo test --locked --features rapid-family --lib rapid)
(cd gaudium && cargo build --locked --release --features rapid-family --bin rapid-family)
```

Run the full repository checks before handoff.
