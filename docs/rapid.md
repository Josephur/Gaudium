# Rapid

Rapid loads a model once and runs competing prefill and decode programs on the same real tokens. It swaps the program **between replays** on every card in the grant. Weights stay in place. Each replay starts at the same prompt position with equivalent starting state, restored or rebuilt by the adapter.

## What Rapid can and cannot do

`tools/rapid scope` prints this section. Read it before you plan an experiment and before you report a result.

<!-- rapid scope: begin -->
Rapid answers one question. Of several versions of **one prefill or decode program**, on **one loaded model**, which give the control's output, and which run faster? Everything else is outside it.

Work that Rapid cannot express is measured directly under AGENTS.md §5. That work is not second-class. Nobody needs a Rapid result to propose it, to test it or to merge it.

**Good at. Use it first for these.**

- Trying many versions of a prefill or decode program on one model load. On every model: the order of operations, by priority weights or by your own scheduler on captured graphs. On NemoChonk also chaining, issue order, tile width, tiles in flight and replaced TPC kernels.
- Rejecting a wrong program in seconds. A timed screen compares every score of the tile or step bit for bit with the control's, on the same real tokens.
- Finding candidates that compile to the same program, so that each is counted once.
- Checking that a changed program still gives the control's tokens and scores deep in a long context (`--replay`), on one load. By default it compares the token and every score at 33 places in each block of 4,096 positions.
- A first figure for new arithmetic over a long text (`--replay` with a replaced kernel): the share of equal tokens, a lower bound of the KL divergence from the control, and a perplexity ratio from one place a block.

**Works, with limits. Read the limit before you use the number.**

- **Speed of a stage.** One prompt tile or one decode step at one context depth, 2 to 20 samples, on one load. It ranks candidates against the control of that load and shows leads above about 3 %. It is not a serving speed.
- **Speed in a replay.** One run per arm, so indicative only, and only for a whole fill: the control's, and a candidate's with `--full`. It shows where a program slows down with depth. Quick mode prints no candidate speed. Every block ends in a ragged tile and a readout. That is the program mix of a long conversation, not of one long prompt.
- **What a replay compares.** Tokens and scores at the checked places. It compares no K/V row, and on the single-card models no state between blocks. A wrong row that no checked place reads passes.
- **Context length of a replay.** Any multiple of 4,096 up to the model's rated context is accepted. The guide lists the longest replay that has run on a card for each model. Beyond that length a replay is untested, and the plan says so before a card is taken. Qwen4 at 1,048,576 does not load at all: the engine refuses the load on the card (issue 748). The context a model is loaded with can change the programs the engine builds: Qwen4 loaded for 1,048,576 reads prompts with other programs than Qwen4 loaded for 262,144. A replay qualifies a candidate for the programs of its own load only, so replay in a load of the context that is served.
- **Quick mode of a replay** (models nano, flash, qwen3, qwen3.6, qwen3.8, qwen4). The control fills the context once. A candidate is checked only in windows at both ends and around 8K, 32K, 64K, 128K, 250K and 512K, from the rows the control wrote. A fault outside the windows, or one that needs the candidate's own rows over the whole context, is missed. `--full` checks every block and costs one fill per candidate.
- **Gemma 4, Inkling 2, Muse, Qwen3 and Qwen4.** One card, BF16 weights and K/V, one lane, K=0, changes of order only. No kernel replacement, no tile, chain or pipeline choice, no baseline. Those of them without quick mode fill the whole context with every candidate of a replay.
- **A load whose command memory is full.** Gemma 4 31B at 262,144 fills its command memory with spare programs, and the order of a candidate can change the pages a program takes. A candidate is built with the control's spare programs, so that both run the same programs, and the report says so. A served build of that order can make a few other spare programs. On Gemma 4, Inkling 2, Muse, Qwen3 and Qwen4 a candidate that runs other programs than the control is refused alone with that reason.
- **Several cards.** NemoChonk only, 1 to 8 workers. One-card Nano and four-card Flash have card evidence.
- **The command area of NemoChonk.** Rapid runs every NemoChonk load in the common command area, with prompt tiles of 1,024 rows. The engine by itself serves one lane on one card from its wide command area, with wider prompt tiles, in the formats it measured them with and up to 262,144 context. For such a load the control is the program of `GAUDIUM_NEMO_WIDE_COMMANDS=0`, not the one the engine serves by itself. The off-card check and the report say so in capitals. Four-card Flash and loads above 262,144 context are served from the common area and are not affected.
- **Formats.** Rapid runs the formats the engine resolves for the load and cannot change them. The single-card models load BF16 weights and K/V. One-card Nano runs its experts in FP8 beside BF16 dense weights and K/V. The off-card check (`run --prepare-only`) and every report print them. Name them with every number.
- **Time.** A session lasts 12 to 25 minutes, a replay up to 90. Book what the plan needs, never the maximum as a margin: the off-card check prints the need where the site has past sessions. A timed round that does not fit is not started and says so. In a replay the control's fill always runs first. Candidates that do not fit behind it are not started, and the report keeps the fill. A fill that outlasts the lease itself ends the session without a result.

**Not good at. It runs, but the answer is weak. Use the named tool.**

- **Is new arithmetic good enough?** The replay figures come from one text and one greedy path. `tools/quality/quality.py` and the task suites decide.
- **Small gains.** Below about 3 % a stage timing is noise. Use a matched end-to-end run with repeats.
- **The gain of a whole request.** A stage saving shows smaller end to end, by the share of the request that the stage takes.
- **Where the time goes.** Rapid compares programs. It does not find the bottleneck. Profile first (AGENTS.md §1a).

**Cannot do. Do not use Rapid for these, and do not read its output as evidence for them.**

- **Generation from scratch.** A reply longer than the tokens generated per block (32 by default, 512 at most), sampling, penalties, constrained output and stop rules. A replay reads its text, and every generated token is fed the control's token. `REPLAY EXACT` is not a generation result.
- **Drafting and speculation.** DFlash2, DSpine, MTP, prompt lookup, accepted tokens per step, any K above 0.
- **Serving.** HTTP, streaming, time to first token, concurrent requests, more than one lane, batching, prefix reuse, the prompt store, media.
- **Anything fixed at load.** Weight formats and their conversion, the K/V format, the memory and context plan, the checkpoint, the card count and placement, the engine build. One session has one load. Compare two loads with direct runs.
- **Changes outside the prefill and decode programs.** Engine code in Rust, the loader, the sampler, tokenization, model math that needs new tensors or new weights, firmware, transfers between cards.
- **A new kernel interface.** A replaced kernel keeps the original operands, shapes, scalars and launch contract.
- **Proof for release.** A context, a reply or a speed counts only after the ladder runs of AGENTS.md §5: 8,192, 32,768, 65,536, 131,072 and 250,000 tokens and the model's maximum, generated from scratch, without drafts and with them.
<!-- rapid scope: end -->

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
| `nano`, `flash` | NemoChonk Direct V2, schedules, tiles, pipeline, TPC replacement and scratch | 1,024–1,048,576 |
| `gemma4`, `inkling2` | Single-card schedules, native single lane | Multiples of 4,096, default 4,096 |
| `muse`, `qwen3` | Single-card schedules, native single lane | Multiples of 1,024, default 8,192 |
| `qwen4` | Single-card schedules, the block verifier that serves without a drafter | Multiples of 1,024, default 4,096 |

The single-card models accept a context up to the checkpoint's rating: 1,048,576 for `muse`, `inkling2` and `qwen4`, 262,144 for `qwen3.6`, `qwen3.8`, `gemma4-12b` and `gemma4-31b`, 131,072 for `gemma4` and `gemma4-e4b`, 40,960 for `qwen3`. The load decides whether a context fits the card. A timed screen reads at most 8,192 tokens. A longer context is for [a replay](#check-a-long-context-quickly).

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

`plan` checks the list offline. `doctor` checks that the selected engine carries the runner this tool belongs to. `--prepare-only` checks the actual model, kernels, token count and per-card memory on a configured site. It prints the formats the engine resolves for the load. Where the site has run this kind of round before, it also prints the card time the plan needs and the `--minutes` that covers it. None requests a card or measures speed.

**Formats.** `--kv` sets the K/V format. The engine chooses the weight formats for the load, and Rapid cannot change them. One-card Nano runs its experts in FP8 beside BF16 dense weights. The single-card models load BF16 weights. The report repeats the resolved formats in its `Engine settings` line. Name them with every number.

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

To check dependencies with the engine's [Direct planner](direct-planner.md), set `GAUDIUM_DIRECT_PLANNER` to the path of a trusted local build. For example, with the [pinned OpenRattle checkout](rattle.md) selected in `RATTLE_HOME`, run these commands before `order` and keep the variable set when preparing the variants.

```sh
tools/rattle/planner build "$work/direct_planner"
export GAUDIUM_DIRECT_PLANNER="$work/direct_planner"
python3 -B -m unittest tools/tests/test_rapid.py
```

Rapid sends one `place` request per returned order through one local process per command, including both phases. It checks the list, the indices and the dependencies itself first, so an error reads the same with and without the planner. A reply names the order but not the dependencies it was held to, so Rapid also requires the planner to accept or refuse exactly as it does. A failed process, a malformed or disagreeing reply or a timeout (10 seconds per request and for the end) stops preparation before publication, and the error repeats up to 200 bytes of a rejected reply or gives the exit status.

The program runs in its own process group, which Rapid ends with the session. Do not name a wrapper that leaves a process behind: one that still holds the connection stops preparation, and one that moved to a process group of its own is not ended.

With the variable unset, or for a graph outside the protocol's 8,192 operations or 65,536 dependencies, Rapid checks the dependencies alone. The planner is a second opinion and takes longer than the check in Python. It stays on the client.

## Check a long context quickly

A timed screen covers one tile. `--replay` runs candidates over a long real text on one load, up to the model's rated context. It answers one question: does a changed program still give the control's tokens and scores at every depth?

A replay takes candidates that change the order of operations, and replaced kernels on NemoChonk. The switches of a timed screen (`chain`, `time`, tile width, tiles in flight) are not part of it, so the built-in list of a replay differs from that of a screen. To take the same candidates through both, save the list a replay uses (`tools/rapid init prefill --replay > list.json`, or `decode`) and pass that file to both runs with `--variants`, or with `--prefill` and `--decode` on `both`. The plan says so whenever it uses a built-in list.

```sh
tools/rapid plan prefill --model nano --replay 262144
tools/rapid run decode --model muse --replay max --prepare-only
# Only the authorized queue owner runs this line.
tools/rapid run prefill --model nano --replay 262144
```

**What runs.** The context is filled from position zero in blocks of 4,096 positions. Most of a block is read wide from a long real text, as one stretch of a prompt that ends there. The engine cuts it into its own tiles, whole tiles first and the ragged rest last, so the programs of a long prompt run. The decode step then **generates** the last tokens of the block one step at a time, each from the one before it. Generated tokens stay in the context and the next block continues the text behind them. The control fills the whole context first. Its choices and score digests are the record.

| Phase | The candidates change | Runs natively | Generated per block |
|---|---|---|---|
| `prefill` | The prompt programs that read the blocks | The step that generates | 32, or `--generate 0..512` |
| `decode` | The step that generates | The prompt programs | 32, or `--generate 1..512` |

`--replay TOKENS` is the number of positions to fill, a multiple of 4,096. `--replay max` fills the rated context. The context defaults to the smallest one that holds the replay. A replay has no `--rows`, `--prefix`, `--samples` or `--baseline`. Candidates are built-in names, `priority` lists, replaced kernels on NemoChonk, or orders from a capture of a replay with the same length and context. A capture of a timed screen names other graphs and is refused. In quick mode an order is used only on the graphs that occur in the windows. Orders for graphs of other depths are not exercised and not counted. `--full` runs all of them.

**Quick mode and `--full`.** A candidate that fills the whole context costs as much as the control. On the models with quick mode (`nano`, `flash`, `qwen3`, `qwen3.6`, `qwen3.8` and `qwen4`) the control therefore keeps its state at the start of a few windows while it fills the context. Each candidate then replays only those windows, deepest first, so every window still finds the control's rows in front of it. The windows are the first blocks, two blocks around each of 8,192, 32,768, 65,536, 131,072, 249,856 and 524,288 positions, and the last two blocks. After each candidate the control repeats the windows from the first, which also writes its own rows back. Quick mode takes six candidates by default.

Before the first candidate the control replays the windows once in a candidate's order. The whole fill runs the programs of every depth, so only this pass shows what the control's own program looks like in the windows. A candidate that compiles to it reads `same program as the control` and is not counted.

Quick mode checks a candidate only in the windows, from the rows the control wrote. A fault that shows only outside the windows, or only after a candidate's own rows have built up over the whole context, is not found. `--full` makes every candidate fill the whole context, and the control then repeats the first two blocks. It takes two candidates by default. The other models have no quick mode yet and always run this way. The plan and the report say which mode ran and how many blocks a candidate covered.

A candidate receives the control's recorded token at every generated position. That token equals its own while it is exact, so one wrong choice gives one finding with its position and the replay goes on to count the rest.

**What is compared.** In every block Rapid keeps the engine's choice and a digest of every score after the rows read wide and after every generated token: 33 positions a block by default. NemoChonk reads the text in the tiles the engine chooses for the load, one tile at a time on every card, and compares the committed state on every worker where a window ends. A replay compares no K/V row, unlike a timed screen, and the single-card models compare no state between blocks: a wrong row that no checked position reads passes. On Gemma 4 a `prefill` candidate also orders the step programs, as in the timed screen, because the readout behind a prompt runs the tail of the step.

**Reading is not generating.** A replay reads most positions wide. Only the tokens the decode step generated count as generated, and the plan and the report print that share. A replay does not exercise sampling, drafts, stop rules or long unbroken generation. Never report it as a generation result, a context qualification or a speed. It rejects a wrong program in minutes. A program that passes still has to generate from scratch under [the repository checks](../AGENTS.md#5-correctness-and-measurement).

| Result | Action |
|---|---|
| `REPLAY EXACT` | Every checked position gave the control's token and score digest. Generate from scratch with the contender next, without drafts and with them, at the ladder lengths. After quick mode, a contender also needs `--full` or those runs before the blocks between the windows count as checked. |
| `REPLAY DIVERGED` | A row reads `DIVERGED at position N` with the control's token, the candidate's token and the closeness figures. The candidate only reorders work, so this is a fault. Reject or debug it. Exit 1. |
| `REPLAY SAME TOKENS` | The tokens agree and the scores are not bit-equal. The candidate only reorders work, so this is a fault. Exit 1. |
| `REPLAY NOT EXACT` | A candidate with a replaced kernel is not bit-equal: its scores differ, and some of its tokens may differ too. That is new arithmetic: neither a fault nor a pass. Its row shows the closeness figures. Run the quality suite before any claim. Exit 0. |
| `control changed after replay` | The control no longer gave its own record after a candidate. The session stops. Discard that candidate's row and start a new session. |

**Closeness figures.** A row that is not exact shows how far it is from the control on this text. The share of checked positions with the control's token. The number of positions whose scores differ. The KL divergence from the control, as a mean over the checked positions and at the worst one. It is computed over the control's 32 likeliest tokens with all others as one, so it is a lower bound. The perplexity ratio on the text's own next token, which exists at one place a block. With generated tokens that place follows the tokens the engine chose itself. Only `--generate 0` puts it behind pure text. These figures come from one text and one greedy path. They sort candidates and catch a broken one. `tools/quality/quality.py` and the task suites decide whether new arithmetic is good enough.

**The record.** The control's fill is saved next to the captures as `replay-NNN.record`: per checked position the token, the score digest, the likeliest 32 tokens with their scores and the loss of the text's next token. It names what a later replay of the same text can be held against.

The report prints the read speed and the time per generated token of the control's fill, and with `--full` of every candidate, for each stretch up to 8,192, 32,768, 65,536, 131,072, 249,856 and 524,288 positions and the end. Each is one sample. Use them to see where a program slows down with depth. In quick mode the report prints no candidate speed: a candidate replays the windows deepest first, and the first window of every arm includes its cold start, so its timing is no comparison. It is kept in `result.json`. Rank candidates with a timed screen. On a large model the programs of a candidate may not all fit on the card beside the load's own (Qwen4 prefill candidates). In a replay they then take turns there: each is prepared and checked once when the candidate is bound, and one that left the card is prepared again when the replay meets it. The report then prints no candidate speed either. A single program that finds no room alone is refused before any row, and a timed screen refuses a candidate that does not fit as a whole.

**Time.** The control's fill costs one prefill of that length. A candidate costs the same again with `--full`. In quick mode it costs its windows twice, once for itself and once for the control's repeat. The runner measures the control's fill and starts the candidates only when they fit the lease. When they do not fit, the round reads `NOT STARTED`, no candidate runs and the report still shows the control's fill by depth. A fill that outlasts the lease itself ends the session without a result.

Book the time the plan needs with `--minutes`, never the maximum as a margin. `run --prepare-only` prints that need wherever the site has run this kind of round before, and the `--minutes` that covers it. A run that books far more is refused. Only a replay may take more than 25 minutes, up to 90.

**How far a replay has run on a card.** Beyond these lengths a replay is untested for that model. The formats are those the engine resolves for the load.

| Model | Formats | Rated context | Longest replay that ran | Mode | What was compared |
|---|---|---|---|---|---|
| NemoChonk Nano, one card | FP8 experts (V2), BF16 dense weights and K/V | 1,048,576 | 1,048,576 | quick | one prefill and one decode candidate, exact in the windows. Six prefill candidates at 262,144 |
| NemoChonk Flash, four cards | as the engine resolves them | 1,048,576 | none | | no replay has run |
| Gemma 4 E2B | BF16 | 131,072 | 131,072 | whole fill | two prefill and two decode candidates, exact |
| Gemma 4 E4B | BF16 | 131,072 | 131,072 | whole fill | two prefill and two decode candidates, exact |
| Gemma 4 12B | BF16 | 262,144 | 262,144 | whole fill | one prefill candidate, exact. The decode candidate was the control's own program |
| Gemma 4 31B | BF16 | 262,144 | 262,144 | whole fill | one prefill candidate, exact, built with the control's spare programs. The decode candidate was the control's own program |
| Muse Glimmer 1.5 30B | BF16 | 1,048,576 | 262,144 | whole fill | one prefill and one decode candidate, exact |
| Inkling 2 Mini | BF16 | 1,048,576 | 262,144 | whole fill | one prefill candidate, exact. The decode candidate was the control's own program |
| Qwen3-8B | BF16 | 40,960 | 40,960 | quick, and whole fill | two prefill and two decode candidates, exact |
| Qwen3.8-27B | BF16 | 262,144 | 262,144 | quick | two prefill and two decode candidates, exact |
| Qwen3.6, Holo4 | | 262,144 | none | | no BF16 checkpoint of Qwen3.6 was at hand, and Holo4 is not in the runner's model table |
| Qwen4-35B-A3B | BF16 | 1,048,576 | 262,144 | quick | two prefill and two decode candidates, exact. At 1,048,576 the engine refuses the load (issue 748) |

All on one card except Flash, one lane, K=0. "Exact" means the control's token and score digest at every checked position. A candidate here is a change of operation order. The plan a `run` prints names a replay that is longer than the one in this table, before a card is taken (`REPLAYED` in `tools/rapid_lib/plans.py`). Whoever runs a longer one updates both.

## What stays fixed

The multi-card adapter covers **NemoChonk Nano and Flash, Direct V2, one lane, K=0**. It runs token embedding, all blocks and the output head. The coordinator supports 1–8 workers. Every worker must acknowledge a switch before the next replay. One-card Nano and four-card Flash have hardware evidence. Eight-card Flash has passed host preflight only. A site may set a lower limit.

Rapid builds its runner from a committed engine, outside the source tree. The NemoChonk runner is engine code behind the Cargo feature `rapid-stage`: `gaudium/src/engine/rapid/` and the entry points in the engine marked with that feature. The single-card family runner is behind `rapid-family` (`gaudium/src/bin/rapid-family.rs` and `gaudium/src/engine/rapid_family.rs`). A build without those features holds none of them. The tool refuses an engine whose runner is not its own, so use the `tools/rapid` of the commit you select. When `RATTLE_HOME` and `--sdk` (or `GAUDIUM_RAPID_SDK`) point to the pinned OpenRattle checkout and prebuilt G2CFirm OpenRattle SDK, `tools/rapid build` and `tools/rapid kernels` compile natively with `tools/rattle/native` (`--build auto`, the default); otherwise they fall back to Cargo. Pass `--build native` to require OpenRattle without fallback, `--build cargo` to force Cargo, and `--target rapid-family` to build the single-card runner. Set `GAUDIUM_RAPID_NATIVE_CACHE` to share the OpenRattle crate cache across checkouts (otherwise it defaults to `openrattle-cache` inside the runner cache directory). It drains work and replaces prepared Direct programs at a safe boundary. It cannot edit an executing graph, replace arbitrary Rust code or resize the arena in flight. A new checkpoint, card count, placement, layout, precision, context, scratch allocation or engine requires a fresh session. Serving, drafting and concurrent requests need their own benchmarks. No firmware change is required.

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
| `REPLAY …` | See [the replay results](#check-a-long-context-quickly). |
| Bad control, missing evidence, failed health checks or interruption | Stop. Check the queue log, worker records and release before trying again. |

A raw log alone cannot establish queue health. Keep the review file and report distinct exact programs, rejections and repeats. Confirm any winner with a matched end-to-end benchmark and [the repository checks](../AGENTS.md#5-correctness-and-measurement). Time saved in a stage does not establish a serving speedup.

## Site and host checks

The site supplies a compatible pinned engine, model files, real prompts and an ignored `.agents/tools/rapid-site` adapter in the common checkout. The adapter verifies the grant, workers, telemetry, health and release. It checks card health on every way out of a session, including a stop by the queue. It may run each session detached from the starting terminal and then answers `attach`, `collect` and `cancel`. After the off-card check it prints the formats the runner resolved (the `formats` line of the check) and, from the times of past sessions, the card time the plan needs. It refuses a run that books far more than that. An optional `.agents/tools/rapid-compile` provides the SDK compiler. Otherwise the kernel tools use local `tpc-clang`. See [all commands and options](reference.md#rapid-experiment-commands).

```sh
python3 -B tools/tests/test_rapid.py
(cd gaudium && cargo test --locked --test rapid)
(cd gaudium && cargo test --locked --features rapid-family,rapid-stage --lib rapid)
(cd gaudium && cargo build --locked --release --features rapid-family --bin rapid-family)
(cd gaudium && cargo build --locked --release --features rapid-stage --bin rapid-stage)
# Native OpenRattle runner builds (requires RATTLE_HOME and prebuilt G2CFirm SDK):
tools/rattle/native rapid-family --sdk <G2CFirm SDK build>
tools/rattle/native rapid-stage --sdk <G2CFirm SDK build>
tools/check-native --sdk <G2CFirm SDK build> --rapid
```

Run the full repository checks before handoff.
