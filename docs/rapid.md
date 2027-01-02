# Rapid

Rapid loads a model once and tests competing **prefill** or **decode** programs on the same real tokens, swapping compiled Direct programs between runs without reloading weights. Read [What Rapid can and cannot do](#what-rapid-can-and-cannot-do) (`tools/rapid scope`) before planning a run or reporting a result.

---

## Quickstart: from nothing to a correct result

### Pick the model first

First read the living Gaudi 2 hardware facts ([docs/gaudi2-facts.md](gaudi2-facts.md)), check that your question is in scope, and check that the committed engine carries both Rapid runners:

```sh
tools/rapid facts
tools/rapid scope
tools/rapid doctor
```

When a Rapid run verifies (or disproves) a new model-agnostic Gaudi 2 hardware, compiler, or scheduling rule, record it with `tools/rapid facts add --title ... --fact ... --guidance ... --numbers ... --evidence A|B|C|D --source ... --state verified|suspected|disproved` (never enter a guess or inference `D` as `verified`).

Use the exact `--model` selector below on `plan`, `init`, and `run` (`next` inherits it from the session ID). Start small (`--count 2`).

| `--model` | Checkpoint (cards) | Resolved formats | What you can change | Default rows / ctx | Replay mode (longest card-verified) |
|---|---|---|---|---|---|
| `nano` | NemoChonk Nano (1) | FP8-V2 experts, BF16 elsewhere | Order, `tile`, `pipeline`, `chain`, `time`, `--baseline`, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (1,048,576) |
| `flash` | NemoChonk Flash (4) | FP8-V2 experts, BF16 elsewhere | Same as `nano` | 1,024 / 8,192 | Quick (8,192) |
| `gemma4` | Gemma 4 E2B (1) | BF16 weights & KV | Order (`priority` or `order`), `.c` and `.s` TPC kernels | 1,024 / 4,096 | Whole fill (131,072) |
| `gemma4-e4b` | Gemma 4 E4B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 4,096 | Whole fill (131,072) |
| `gemma4-12b` | Gemma 4 12B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 4,096 | Whole fill (262,144) |
| `gemma4-31b` | Gemma 4 31B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 4,096 | Whole fill (262,144) |
| `inkling2` | Inkling 2 Mini (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 4,096 | Whole fill (262,144) |
| `muse` | Muse Glimmer 1.5 30B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Whole fill (262,144) |
| `qwen3` | Qwen3-8B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (40,960) |
| `qwen3.6` | Qwen3.6-35B-A3B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (8,192) |
| `qwen3.8` | Qwen3.8-27B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (262,144) |
| `holo4-27b` | Holo4-27B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (untested on card) |
| `holo4-35b` | Holo4-35B-A3B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels | 1,024 / 8,192 | Quick (untested on card) |
| `qwen4` | Qwen4-35B-A3B (1) | BF16 weights & KV | Order, `.c` and `.s` TPC kernels (block verifier; lookup table in RAM) | 32 / 4,096 | Quick (1,048,576) |

All single-card models run 1 lane, K=0, BF16, zero extra scratch (`--reserve-mib 0`), prefill from position 0, and 1-row decode after a positive prefix. Keep `--reserve-mib auto` on `nano`/`flash`.

### Plan and preflight off-card

```sh
tools/rapid plan both --model gemma4 --count 2
tools/rapid run both --model gemma4 --count 2 --prepare-only
```

- `plan` checks candidate lists offline. `--prepare-only` checks the actual checkpoint, kernels, prompt length, per-card HBM, resolved formats, and recommended `--minutes` without requesting a card.
- **Read the preflight warnings before queuing.** On 1-card `nano` (up to 262,144 context), Rapid prints in capitals that the control runs the common command area (`GAUDIUM_NEMO_WIDE_COMMANDS=0`, 1,024-row tiles), not the wider prompt tiles the engine serves by itself (#745). On 4-card `flash`, Rapid omits the MTP block and runs trunk-only in the 128 MiB common command area (1,024-row tiles), whereas served 4-card Flash always keeps MTP resident on the last rank (different last-rank memory and placement inputs) and chooses its command area at load time: MTP-disabled loads (`--draft-model <id>=off`) keep the 128 MiB common area, while eligible one-lane loads with active built-in MTP and `--draft-head fp8` (up to 1,048,576 context) choose the 224 MiB wide command area at load time (selecting 1,024-row tiles up to 65,536 unread tokens and 4,096-row tiles above 65,536 within that area; a `K=0` request on that active-MTP load uses the very same plan as `K=3`, #1245).
- **No queue permission?** Stop after `--prepare-only` and hand the queue owner your command, variant files, and preflight summary. Never borrow another identity.

### Run on a card (queue owner only)

**Timed screen (one load, auto-releases when done):**

```sh
tools/rapid run both --model gemma4 --count 2 --minutes 12
```

**Keep a load warm for follow-up batches (`--wait`, `next`, `finish`):**

```sh
tools/rapid run prefill --model nano --count 4 --wait 120 --minutes 12
# Copy the Session ID printed after "Joining the queue".
SESSION=rapid-YYMMDDhhmmss-abcdef
tools/rapid next "$SESSION" decode --count 4 --prefix 1024 --samples 7
tools/rapid status "$SESSION" --until-ready
tools/rapid finish "$SESSION"
tools/rapid report "$SESSION"
```

- `next` returns immediately; send it at any time (even while queued or loading) to queue up to 16 rounds on one load without idle gaps.
- A second `run` with identical load settings joins your queued or running session (`Joined your session ID`); pass `--new-session` to force a fresh load.
- Lost terminal? `tools/rapid attach "$SESSION"` reconnects. Client died and job ended? `tools/rapid collect "$SESSION"` fetches and checks the result. Need to stop? `tools/rapid cancel "$SESSION"` withdraws from the queue or drains cleanly after the current arm.

### Check a long context quickly

```sh
tools/rapid plan prefill --model nano --replay 40960
tools/rapid run prefill --model nano --replay 40960 --prepare-only
# Queue owner only (book the --minutes printed above, up to 90):
tools/rapid run prefill --model nano --replay 40960 --minutes 15
```

- `--replay TOKENS|max` fills `TOKENS` positions (a multiple of 4,096) in 4,096-token blocks: reads most of each block wide from a long text, then generates the last `--generate N` tokens (default 32, max 512; >= 1 for `decode`) one step at a time, checking token + full score digest at `1 + N` positions per block (33 by default; `--generate 0` checks only 1 position per block with zero generated tokens, so it checks almost nothing).
- On quick-mode models (`nano`, `flash`, `qwen3`, `qwen3.6`, `qwen3.8`, `qwen4`), `--count` defaults to 6 and candidates replay only windows around the ladder depths (`--full` checks every block, default `--count 2`). Other models always fill the whole context per candidate.
- `--replay` does **not** accept `--rows`, `--prefix`, `--samples`, `--baseline`, or timed-screen JSON keys (`tile`, `pipeline`, `chain`, `time`). Use `tools/rapid init prefill --model MODEL --replay > list.json` for a list that works in both a replay and a timed screen.
- Every replay round saves the control's full-context check capture to `replay-NNN.record` (`RAPIDREC` v1: greedy token, 64-bit score digest, log-sum-exp, text-continuation loss, and top-32 logits per checked row). Compare two control records offline across engine builds or sessions with `tools/rapid compare <REF_SESSION_OR_RECORD> <NEW_SESSION_OR_RECORD> [--round N] [--json]` or `tools/rapid report <SESSION> --against <REF_SESSION_OR_RECORD>` (exits `0` when bit-exact and `1` with token-agreement, KL lower-bound, and perplexity-ratio closeness figures when not).

### Read and report the result correctly

Rapid sandwiches every candidate between control runs (`C - V - C`), checks logits bit for bit (readout is outside the timer), and declares a lead only when (1) the exact one-sided rank test has `p <= 0.07`, (2) the candidate median beats both adjacent control medians by >3% and >0.5 µs, and (3) both control medians agree within 3%.

| Verdict / status | Meaning and next step |
|---|---|
| `SCREEN LEADER` / `SHORTLIST` | Candidate beat control on this stage. Repeat contenders with `--repeat 2 --prompt b` (forward + reversed order, held-out prompt), then qualify end-to-end under `AGENTS.md §5`. |
| `TIE` / `CONTROL` | No candidate beat control. Keep control. |
| `UNSTABLE` | Adjacent controls drifted >3%. Repeat on a quieter host; never cite as a win. |
| `compute lead` | Worker compute dropped with stable controls, not confirmed in elapsed time. Repeat with more `--samples`; not a result. |
| `duplicate-control` / `DUPLICATES` | Compiled to the same program as control (or an earlier arm); not timed twice. |
| `unused-kernel` / `unused-graph` | Replacement or order did not match any bound kernel/graph. Check capture and workload. |
| `refused` / `nonfinite` / `wrong-logits` | Engine rejected the program or scores diverged/became non-finite. Debug or reject; exit 1 on mismatch. |
| `PARTIAL SESSION` | Stopped early (yield, cancel, lease). Finished rounds stay in `partial.json` for diagnosis only; exit 1. Repeat before citing. |
| `NOT STARTED round N` | Projected round exceeded remaining lease; skipped cleanly. Re-run with more `--minutes`, fewer candidates/samples, or without `--full`. |
| `REPLAY EXACT` | All checked positions matched control token + score digest. **Not a generation, context, or speed result.** After quick mode, run `--full` or full §5 from-scratch generation (with and without drafts). |
| `REPLAY DIVERGED` / `REPLAY SAME TOKENS` | Reordering changed tokens or scores (fault, exit 1). Reject or debug. |
| `REPLAY NOT EXACT` | Replaced kernel changed arithmetic (exit 0); inspect equal-token %, KL lower bound, and perplexity ratio, then run `tools/quality/quality.py`. |

**Reporting checklist (never skip):**
1. Name the `--model`, card count, resolved formats (`Formats of this load`), session ID, and site review file.
2. State whether the control was the served program (on 1-card `nano` <= 262,144, explicitly note `GAUDIUM_NEMO_WIDE_COMMANDS=0`, #745; on 4-card `flash`, distinguish Rapid's trunk-only load omitting MTP in the 128 MiB common area, served MTP-disabled Flash with resident last-rank MTP in the 128 MiB common area, and served active-MTP Flash with `--draft-head fp8` choosing the 224 MiB wide area at load time — where the 65,536-token cutoff selects tile width within that area and a `K=0` request uses the very same plan as `K=3`, #1245).
3. Count **distinct exact** programs; never double-count duplicates.
4. Never report a stage screen as a serving speed, and never report a lead before reversed-order held-out confirmation + `AGENTS.md §5` end-to-end runs.
5. For `--replay`, always report the read token count, generated token count (and %), and mode (quick windows vs `--full`), and state that `REPLAY EXACT` is a screen, not a generation result.

---

NemoChonk `plan`, `run`, and `live start` accept `--precision`, `--experts file|fp8`, `--dense`,
`--recurrent`, `--attention`, `--latent`, `--lm-head`, and `--index` alongside `--kv`. A named weight
part overrides `--precision` for that part. Live starts without weight flags request BF16 layers and
file experts. Without format flags, batch runs use the format in the table. The preflight prints
resolved weight and cache formats. `--bf16-join 1` requires file experts. Rapid runs at K=0.

For live starts and explicitly formatted batch runs, the queue adapter must advertise
`format_bundle: 1` in `defaults`, include `bundle/formats` in off-card preflight and in the pinned
queue inputs, and compare the bundle contents when reusing or appending to a loaded session.

## Short reference

### Custom JSON variants (`init`, `--variants`, `--baseline`)

```sh
work=$(mktemp -d)
tools/rapid init prefill --model nano --count 4 > "$work/ideas.json"
# Edit $work/ideas.json (keep unique "id" values), then omit --count:
tools/rapid plan prefill --model nano --rows 1024 --variants "$work/ideas.json"
tools/rapid run prefill --model nano --rows 1024 --variants "$work/ideas.json" --prepare-only
```

- Pass `--variants FILE` (repeatable) for `prefill`/`decode`, or `--prefill FILE --decode FILE` for `both`. Always drop `--count` when supplying files.
- Example testing tile widths on Nano prefill (`--rows 1024`, control uses `tile: 1024`):
  ```json
  [
    {"id": "tile-512", "tile": 512},
    {"id": "tile-256", "tile": 256},
    {"id": "no-chain", "chain": false}
  ]
  ```
- **JSON candidate keys:**
  - `priority` (all models): dict of integer weights `-1024..1024` for `matrix`, `depth`, `fanout`, `bytes`, `position`, `locality`. Higher runs first; legal dependencies always hold.
  - `tile` (NemoChonk prefill): equal tile width, multiple of 32, divides `--rows`, `<= 1024` (tiles above 1,024 belong to the wide command area, #745, and are not selectable in Rapid).
  - `pipeline` (NemoChonk prefill): tiles in flight, `1..min(cards, tiles)`.
  - `chain` (NemoChonk prefill): `true` or `false` expert chaining.
  - `time` (NemoChonk prefill/decode): `true` (time order) or `false` (listed order).
- **`--baseline JSON|FILE|none` (NemoChonk only):** overrides the control per phase, e.g. `--baseline '{"prefill":{"chain":false}}'` (prefill accepts `tile`, `pipeline`, `chain`, `time`; decode accepts `time`). Without it, the control is the engine's own resolved program.

### Custom Python scheduler (`order`)

Use a `graphs-NNN.tsv` capture from a matching control run (same engine, model, phase, rows, prefix, baseline, or replay length). Copy `tools/rapid_lib/example_order.py` and define `order(nodes)` or `planners = {"name": fn}` returning a valid topological permutation of `0..len(nodes)-1` (or `None` to leave unchanged). `order` takes no `--id` flag.

```sh
tools/rapid order "$GRAPHS" tools/rapid_lib/example_order.py --out "$work/order"
tools/rapid run prefill --model gemma4 --variants "$work/order/variants.json" --prepare-only
```

Set `GAUDIUM_DIRECT_PLANNER` to a trusted local build (`tools/rattle/planner build "$work/direct_planner"`) to cross-check dependencies with the engine's OpenRattle Direct planner offline. Do not combine explicit orders with `priority`, `tile`, `pipeline`, `chain`, or `time`.

### TPC kernel replacements (`kernels`, `kernel`, `changes` — all models)

```sh
tools/rapid kernels
tools/rapid kernel nc_relu2_gaudi2.o edit1.c edit2.c --out "$work/k"
# Hand-scheduled assembly, also in the place of a C kernel:
tools/rapid kernel nc_relu2_gaudi2.o edit1.c edit1.s --out "$work/ka"
# Or sweep a C macro on one source:
tools/rapid kernel nc_relu2_gaudi2.o edit.c --sweep UNROLL=1,2,4 --out "$work/ks"
# Or build all changed TPC .c and .s files from a commit active in a capture:
tools/rapid changes "$KERNEL_COMMIT" --active "$KERNELS_TSV" --out "$work/kc"
tools/rapid run prefill --model nano --variants "$work/k/variants.json" --prepare-only
```

Keep generated `build` records intact. Sources are single `.c` or `.s` files under 2 MiB. Targets absent from the latest matching control capture are refused unless `--allow-unbound` is passed.

**Assembly sources (`.s`).** `kernel`, `changes`, `live check` and `live try` take them, and the objects go through the same `.text` limit, `S0` hazard scan and SHA-384 pin as those from C.

- A target that `kernels.mk` builds from a `.s` file keeps its own recipe. A `.s` file for a target built from C gets the assembler flags of the engine's own assembly kernels (`tpc-clang -cc1as`). A `.c` file for an assembly target is refused.
- Put everything into one file. The assembler has no preprocessor and reads a line such as `#include` or `#if` as a comment, so Rapid refuses those, `.include` and `-D` selectors (`--sweep`, `--define`). Write one file for each version.
- The only file a source may name is itself, `.incbin "TARGET_gaudi2.s"` in `.section .source`. See `kernels/tpc/lbf16_4e_asm_pf_gaudi2.s`. You can test a source without that line, with a warning, but `live promote` refuses it before it writes anything, also with `--force`, because the pin check of the engine reads the source from the object.
- `changes` compares each object with the pin that the commit binds to that target. The same digest elsewhere in the engine does not count. It also refuses a target when the commit, or the original engine if it holds the same digest, has a pin that cannot be tied to one kernel and may be that target's, as `live promote` does.
- **Some digests cover a whole kernel sequence.** `VISITS` in `qwen4/direct/resident/token.rs` is one digest over the texts and core counts of all launches of the Qwen4 token graph. It is the pin of no kernel. When a change moves a kernel of that graph, `changes` and `live promote` print `REVIEW BY HAND` with the constant and the kernel (`sequence_reviews` in the JSON of `live promote`). Rapid never writes the value. Recheck the placements first, then update it, or the engine refuses the graph at load. The order of the launches is on record in `tools/rapid_lib/sequences.py`, and it has to reproduce the value at the last commit shared with `origin/main`, where the suite holds the value to the graph. When anything but digests under `gaudium/` differs from that commit, the graph may have changed too, and Rapid names every moved kernel as one that may be covered. When Rapid does not find the constant in the form it knows, it refuses the kernels on record and names every other moved kernel.
- The output of `live check --save-asm` shows how the compiler scheduled a kernel, but it does not assemble as it is. The assembler wants one instruction a line with four slots (`load; scalar; vector; store`, `nop` for an empty one) and registers without `%`.
- The compiler keeps the distance in instructions between a result and its use, the assembler does not. No check here finds a use that comes too early, and the [simulator](kernel-sim.md) models the numerics, not the timing. Rapid finds only a read of `S0` right behind a load-unit move into it, for C and assembly alike, and the engine checks scalar addresses again at load. The card's exact output check decides.
- `live promote` copies a `.s` winner over a `.s` kernel. It refuses to change a kernel's language and names the steps: add the file, change its rule in `kernels.mk`, update the pin.

**Kernel-screening rules before promoting edits (lessons from #1416):**
1. **Screen every consumer phase for shared kernels:** when an edited kernel runs in more than one path, screen **prefill, decode, and MTP verification** — not prefill alone.
2. **Audit static caps against both served tile widths:** verify static buffer, loop, and grid caps against **both `1,024`-row and `4,096`-row served tiles** (1-card Nano Rapid screens at `1,024` rows under #745, while serving uses `4,096`-row tiles up to 262,144 context).
3. **Isolate kernel attribution:** test **one kernel per trial** or run a **leave-one-out comparison** before combining edits into one PR so regressions or no-ops cannot hide inside a multi-kernel bundle.

### Commands and key options

| Command | Purpose |
|---|---|
| `facts` | Read `docs/gaudi2-facts.md` (`--recent N`, `--state`, `--json`) or append a validated entry (`facts add ...`). |
| `scope` | Print what Rapid can and cannot show (same text as below). |
| `doctor` | Check engine compatibility for `rapid-stage` and `rapid-family` (`--target all\|rapid-stage\|rapid-family`, `--engine`, `--sdk`). |
| `plan` / `run` | Offline plan / on-card (or `--prepare-only`) session for `prefill`, `decode`, or `both`. |
| `init` | Emit editable JSON variants to stdout (`prefill\|decode`, `--model`, `--count`, `--rows`, `--cards`, `--replay`). |
| `order` / `kernels` / `kernel` / `changes` | Build checked custom-scheduler or TPC-kernel variant manifests. |
| `next` / `status` / `finish` | Add batches to an open session, inspect progress (`--until-ready`), or drain after queued rounds. |
| `attach` / `collect` / `cancel` | Reconnect to a detached run, fetch an unfollowed finished run, or withdraw/stop a session. |
| `report` | Print ranked report from a session ID or directory (`--against` to compare replay control records across builds; `--json` for machine output). |
| `compare` | Compare saved `replay-NNN.record` control captures across two engine builds or sessions (`--round N`, `--json`). |
| `live` | Open-ended real-time session (all models; 1..8 cards on `nano`/`flash`, 1 card on other Direct families): `start`, `check` (off-card `-S` audit), `workload`, `try`, `control`, `status`, `stop`, `export-kernels`, `promote` (1 JSON line in/out). |
| `build` | Compile a runner (`--target rapid-stage\|rapid-family`, `--build auto\|native\|cargo`, `--sdk`). |

**Key options:** `--kv bf16|fp8` (NemoChonk), `--precision auto|bf16|hybrid-moe-fp8|fp8|fp8-all`, `--experts file|bf16|fp8-v2`, `--dense bf16|fp8`, `--mixers bf16|fp8`, `--mixers-bf16 CSV`, `--full-fp8`/`--no-full-fp8`, `--target-head bf16|fp8`, `--index bf16|fp8`, `--lbf16-head 0|1`, `--bf16-join auto|0|1`, `--v2-hbm off|compact|speed|decode-speed`, `--stages blocks|reads|decode|decode-k0|fullfp8` (NemoChonk per-part formats; drafter flags and `--lbf16-trunk` are refused off card), `--context` (multiple of 1,024 or 4,096 up to rated max), `--rows` (prefill 32–1,024 by 32 or 2,048–8,192 by 1,024; decode 1–16 on NemoChonk, 1 on single-card families), `--prefix` (0–8,192 by 32), `--samples 2..20` (default 5 prefill, 7 decode), `--repeat 1..8`, `--prompt a|b|ab|stream`, `--wait 0..120`, `--minutes 12..25` (up to 90 for `--replay`), `--reserve-mib auto|N`, `--new-session`, `--allow-unbound`.

**Native OpenRattle builds:** When `RATTLE_HOME` and `--sdk` (or `GAUDIUM_RAPID_SDK`) point to the pinned OpenRattle checkout and prebuilt G2CFirm SDK, `build` and `kernels` compile natively with `tools/rattle/native` (`--build auto`, default); otherwise they fall back to Cargo (`--build native` forbids fallback; `--build cargo` forces Cargo). `GAUDIUM_RAPID_NATIVE_CACHE` shares the OpenRattle crate cache across checkouts.

---

## Live session (all models, single-card & multi-card real-time mode)

For interactive or adaptive search without a 20-candidate batch cap, keep a model loaded on a yielding card grant and send one candidate at a time (one command in, one compact JSON line out). `nano` and `flash` run on `rapid-stage` across `1..8` cards (`--cards`, `--pipeline`, switches, orders, and TPC `.c`/`.s`/`.o` kernels); all other Direct models (`gemma4`, `gemma4-e4b`, `gemma4-12b`, `gemma4-31b`, `inkling2`, `muse`, `qwen3`, `qwen3.6`, `qwen3.8`, `holo4-27b`, `holo4-35b`, `qwen4`) run on `rapid-family` on 1 card in BF16 (priority weights, captured `.order` schedules, and TPC `.c`/`.s`/`.o` kernels; unsupported switches or `--cards > 1` are refused cleanly).

**1. Start a session** (defaults to pure BF16 / `experts=file` with zero silent FP8; pass `--experts fp8-v2` or `--precision hybrid-moe-fp8|fp8|auto` for FP8 experts; use `--prepare-only` first to verify resolved formats and HBM off card; add `--reload` to reload automatically after clean queue yields when health passes):
```bash
# Single-card Nano (256K):
tools/rapid live start --model nano --context 262144 --prompt stream --reload
# Explicit V2 FP8 experts:
tools/rapid live start --model nano --experts fp8-v2 --context 262144 --prompt stream
# Four-card Flash (default 4 cards):
tools/rapid live start --model flash --cards 4 --context 8192 --prompt stream
# Single-card Direct family (Gemma 4, Inkling 2, Muse, Qwen3/3.6/3.8, Holo4, Qwen4):
tools/rapid live start --model qwen3.8 --context 8192 --prompt stream
# Prints: Session ID <SID>  followed by a ready JSON line.
```

**2. Set the active workload** (`decode`, 8K `prefill`, multi-card `--pipeline` `prefill`, or deep `prefill` up to loaded `--context`):
```bash
tools/rapid live workload <SID> decode --prefix 1024 --rows 1 --samples 5 --control-every 5
# Or deep prefill (NemoChonk):
tools/rapid live workload <SID> prefill --prefix 245760 --rows 1024 --samples 3 --control-every 5
# Or multi-card Flash multi-tile prefill:
tools/rapid live workload <SID> prefill --prefix 0 --rows 4096 --tile 1024 --pipeline 4 --samples 3
```

**3. Audit `.c` and `.s` kernel edits off card before spending a try** (`tpc-clang -S` with exact `kernels.mk` `-x c++` flags, or the `.s` source as written: checks `.text` bytes vs 64 KiB cap, VLM local-memory `st_l_v`/`ld_l_v` counts separated by immediate vs register addressing, `set_indx`, `nop`, hardware loop depth `>= 4` `#1321` risk, and Small-VLM 16 KiB errors; pass a directory to `--save-asm` when checking multiple kernels):
```bash
tools/rapid live check v2_mxfp4_deq_fp8_gaudi2.o:path/to/edit.c [--save-asm /tmp/asm] [--json]
```

**4. Send one try** (switch, priority weights, checked `.order`, or edited TPC `.c`/`.s`/`.o` kernel — combinable):
Use a positional candidate ID or `--id`. Both `-k TARGET=PATH` and `--kernel TARGET:PATH` work.
```bash
tools/rapid live try <SID> pri-m128 --priority '{"matrix":128,"depth":32}'
tools/rapid live try <SID> --id ord-1 --order path/to/plan.order
tools/rapid live try <SID> k-1 -k v2_mxfp4_deq_fp8_gaudi2.o=path/to/edit.c
```
To pull a single capture file (e.g. `graphs-001.tsv` or `kernels-001.tsv`) from a remote card host, pass a destination **directory** (such as `.` or `$work/`) rather than a renamed filename so the file lands directly inside that directory.

**5. Read the answer:** every command returns one JSON line with `ok`, `exact`, `status`, `change`, `med_ms`, `control_ms`, `delta_pct`, `compute_delta_pct`, `drift_pct`, `signature` (program hash), `code_slots_left`, `yield_after`, and `effective_tries_per_hour` (which includes load and prefix-fill time). Kernel tries also record a structured `kernels` provenance array (`target`, `source`, `source_sha256`, `object`, `object_sha256`, `text_sha384`, `text_bytes`, and any `-D` `defines`) on the reply and in `client-ledger.jsonl`, and order tries record `order` (`path`, `sha384`). Wrong or refused candidates cost only that try; the runner restores state behind the prefix and re-verifies bit-exact control output immediately (`control_verified_after_wrong`). The site adapter renews a live Top-20 Markdown table after every try (`top20` field in the JSON reply).

**6. Explicit control check, status, clean stop, and promoting winners to `main`:**
```bash
tools/rapid live control <SID> --samples 5
tools/rapid live status <SID>
tools/rapid live stop <SID>
# Export winning .o + source + SHA256SUMS + MANIFEST.md from a verified exact try:
tools/rapid live export-kernels <SID> <seq-or-id> <out-dir>
# Promote winning .c or .s sources into a clean worktree, update Rust .text pins & direct_sources.txt, and list affected families:
tools/rapid live promote <SID> <seq-or-id> <worktree>
```

> **Pin authentication rule:** Compiled `.o` objects from a live session cannot be laid over `--kernels` of an already-built release — the server refuses any kernel whose `.text` SHA-384 pin differs from the binary's Rust pins. Always confirm twice with a fresh control (reversed order + held-out prompt), run `tools/rapid live promote <SID> <seq> <worktree>` to copy the sources and update all Rust pins and `kernels/tpc/direct_sources.txt`, build a staged release (`g2r stage <worktree> --quick`), verify full-model token equality in every format and model family that loads the kernel (FP8 and BF16, without and with drafts), open an issue and draft PR, run the `AGENTS.md §5` ladder (`8K..250K`, both orders), run the suite, get review, and merge. Both `live-top20.md`, `live stop`, and `tools/rapid report` print these steps whenever an exact candidate beats control beyond drift.

---

## What Rapid can and cannot do

`tools/rapid scope` prints this section verbatim.

<!-- rapid scope: begin -->
Rapid answers one question. Of several versions of **one prefill or decode program**, on **one loaded model**, which give the control's output, and which run faster? Everything else is outside it.

Work that Rapid cannot express is measured directly under AGENTS.md §5. That work is not second-class. Nobody needs a Rapid result to propose it, to test it or to merge it.

**Good at. Use it first for these.**

- Screening many versions of one prefill or decode program on one model load: operation order (`priority` weights or a custom Python scheduler via `order`) and replaced `.c` and `.s` TPC kernels on every model, plus chaining, issue order, tile width, and tiles in flight on NemoChonk.
- Rejecting a wrong program in seconds (bit-exact final-logit check against the control on real tokens) and deduplicating candidates that compile to the same program.
- Screening a changed program over a long real text (`--replay`, `1 + N` checked positions per 4,096-token block, 33 by default) and getting a first closeness screen for new arithmetic (equal-token share, KL lower bound, perplexity ratio).

**Works, with limits. Read the limit before you use the number.**

- **Stage timing.** One prompt tile or one decode step at one context depth, 2–20 samples on one load. Ranks leads above ~3% against that load's control; not a serving speed.
- **Replay timing and checks.** Single-run read/generate figures are indicative only (control fill and `--full`; quick mode prints no candidate speed). Compares tokens and score digests at checked positions, not K/V rows or (on single-card families) state between blocks.
- **Quick mode** (models nano, flash, qwen3, qwen3.6, qwen3.8, holo4-27b, holo4-35b, qwen4). Control fills the context once; candidates replay only windows at both ends and around 8K, 32K, 64K, 128K, 250K, and 512K from the control's rows. Faults outside the windows or needing candidate-built history are missed; `--full` checks every block.
- **Gemma 4, Inkling 2, Muse, Qwen3/3.6/3.8, Holo4, Qwen4.** One card, BF16 weights and K/V, one lane, K=0, operation order and replaced `.c`/`.s`/`.o` TPC kernels (no tile/chain/pipeline/time switches or `--baseline`). Models without quick mode fill the whole context per candidate. Inkling 2 in a context of 32,768 to 262,144 tokens reads its prompt page by page: a replay that changes the prompt programs is refused there (#1360), changed decode steps run.
- **NemoChonk wide command area (#745, #1245).** Rapid omits the MTP block and runs every NemoChonk load trunk-only in the 128 MiB common command area (`GAUDIUM_NEMO_WIDE_COMMANDS=0`, 1,024-row tiles). One-card Nano up to 262,144 context serves wider tiles even without MTP, so preflight and `report` print in capitals that Rapid's control is `GAUDIUM_NEMO_WIDE_COMMANDS=0` (one-card Nano above 262,144 is not affected). Served four-card Flash keeps the MTP block resident on the last rank (giving different last-rank memory and placement inputs from Rapid's trunk-only load) and chooses its command area at load time: MTP-disabled loads (`--draft-model <id>=off`) keep the 128 MiB common area (1,024-row tiles), while eligible one-lane loads with active built-in MTP and `--draft-head fp8` (up to 1,048,576 context) choose the 224 MiB wide command area with co-resident 1,024- and 4,096-row tiles (the 65,536-token unread cutoff selects the tile width within that area, and a K=0 request on that active-MTP load uses the very same plan as K=3). `plan` and `report` state all three configurations explicitly.
- **Formats, command memory, multi-card, and time.** The engine resolves weight formats (printed in preflight and every report; name them with every number). Full command memory reuses the control's spare programs and refuses candidates that run different programs. Multi-card is NemoChonk only (1–8 workers in both batch and `live` modes; 1-card Nano and 4-card Flash batch card-qualified; multi-card `live` and non-NemoChonk `live` are host-tested pending on-card qualification). Leases are 12–25 min (up to 90 min with `--replay`); rounds that will not fit are not started. Untested replay lengths print a warning before any card is taken.

**Not good at. It runs, but the answer is weak. Use the named tool.**

- **New arithmetic quality:** use `tools/quality/quality.py` and the task suites (replay uses one text and one greedy path).
- **Small gains (< ~3%):** use a matched, repeated end-to-end run.
- **Whole-request speed:** a stage gain shrinks end to end by that stage's share of the request.
- **Finding the bottleneck:** Rapid compares programs; profile first (AGENTS.md §1a).

**Cannot do. Do not use Rapid for these, and do not read its output as evidence for them.**

- **Generation from scratch.** Replies past per-block generated tokens (default 32, max 512), sampling, penalties, constrained output, or stop rules. Every generated replay token receives the control's token. `REPLAY EXACT` is not a generation result.
- **Drafting and speculation.** DFlash2, DSpine, MTP, prompt lookup, accepted tokens per step, or any K > 0.
- **Serving.** HTTP, streaming, TTFT, concurrent requests, multiple lanes, batching, prefix reuse, prompt store, or media.
- **Load-time or Rust/interface changes.** Weight or K/V format comparisons, context/memory plans, card count/placement, engine builds, Rust code outside prefill/decode programs, firmware, cross-card transfers, or new kernel interfaces (a replaced kernel keeps its original operands, shapes, scalars, and launch contract).
- **Release proof.** A context, reply, or speed counts only after AGENTS.md §5 ladder runs (8K, 32K, 64K, 128K, 250K, and model max) generated from scratch, without drafts and with them.
<!-- rapid scope: end -->
