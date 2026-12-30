# Prefix parking

`--prefix-park-gb <GiB|id=GiB>` (off by default) lets an engine with one lane keep a few
prompts on the card after another conversation has taken the lane. Several lanes of a
Direct engine do the same ([below](#several-lanes)).

## What it does

An engine resumes a request from the rows of its prompt that the card still holds
(`--prefix-cache`). With one lane, the card holds one conversation at a time: when a second
one arrives, the first is gone from the lane, and when it comes back its rows are restored
from host memory (`--cache-ram`) or prefilled again.

With parking on, a request that is about to overwrite the held prompt first copies it into a
parking slot on the card: the K/V rows up to its last kept position that fits a slot, the
recurrent state at that position, and the drafter's context. A later request whose prompt
starts like a parked one gets those copied back and then runs as if the rows had never left
the lane: the same prefill tiles, on the same rows, from the same state. Parking computes no
row, so the answer is the one a full prefill gives.

Bytes that need not move are not copied:

- a save into the slot of the same conversation copies only the tiles that slot lacks;
- a restore copies only the tiles past the rows the card's held prompt shares with the parked
  one (two chats over one document share its rows).

## Options

All three are given first, before the mode (like `--load-threads`).

| Option | Meaning |
|---|---|
| `--prefix-park-gb <GiB\|id=GiB>` | Turns parking on. A ceiling for the device memory parking takes. |
| `--prefix-park-rows <N\|id=N>` | Rows of a prompt one slot holds (default 4096). |
| `--prefix-park-copy <d2d\|edma>` | No effect: the Direct engines copy with programs of their own. The former values are still accepted. |

Both size options take a plain value, for every served model, or `<model id>=<value>` for one
model (given again for another), as `--model-ctx` and `--parallel` do; a model's own value wins
over the plain one. One command line can so give most models 2.7 GiB of 2,048-row slots
and one at 262,144 positions slots of 100,000 rows:

```
gaudium --prefix-park-gb 2.7 --prefix-park-rows 2048 \
        --prefix-park-gb long=15 --prefix-park-rows long=100000 --serve ...
```

A `--prefix-park-rows` for a model needs a `--prefix-park-gb` that applies to it (its own or the
plain one).

Parking is planned after the context and everything else in the load's device plan and takes
what is left, down to nothing: it never costs a token of context. The start log says what a
load got:

```
[gaudium] HBM plan: total ... + prefix park 2.65 (6 slots of 2048 rows); ...
[gaudium] prefix park: 6 slot(s) of 2048 rows (0.44 GiB each: rows 0.12, state 0.15, rings 0.17), copies by ...
```

or why it parks nothing (`[gaudium] prefix park: off (...)`). Parking needs prefix reuse and is
off for an engine with several lanes (`--parallel`), which keeps its prefixes in the lanes.

A slot holds a prompt up to its last kept position inside `--prefix-park-rows`. A longer
prompt is parked up to that position only, or not at all when it keeps none there; the host
tier still serves it.

The response of a request says what parking did for it, under `gaudium.prefix.park`:
`restored`, `restore_ms`, `restore_bytes`, `restore_tokens`, `restore_skipped_tiles`, `parked`,
`park_ms`, `park_bytes`, `copy` (`d2d`, `edma` or `none`), `submit_ms`, `wait_ms`.

## Muse Glimmer Direct

Muse Glimmer's Direct engine parks too (one lane, prefix reuse on). Its full-attention K/V
only grows; its sliding-window layers and the drafter keep rings, which the prefix table
already copies at kept positions (`engine/direct_prefix.rs`). So a parked conversation is:

- the full-attention rows of its 13 layers (K and V: 26 caches of 512 bytes a row, 13,312
  bytes a token), in whole 16,384-row chunks, the unit the caches are allocated in;
- the copy of the rings at its last kept position (the kept-position slot, about 150 MB with
  the drafter).

`--prefix-park-rows` is rounded up to whole chunks and capped at the context the load
allocates. Rounding is safe: rows below the point a copy starts from are the ones both
prompts share, and rows past the parked prompt's end are written again before they are read.

Every copy is an eDMA program prepared and checked at load, per slot, chunk and direction
(at most 32 linear copies of at most 32 MiB each), and run synchronously; a program that
would run MME work is refused. Nothing is allocated after load: the arena is part of the HBM
plan (`kv-park` in the plan report), sized from what was asked, clamped to what fits beside
the rest of the plan in the card's HBM. The parent decides and tells the worker the same
plan over the worker protocol; a worker that cannot rebuild it from its own layout fails its
load. The response reports `copy: "edma"`.

The context comes first. The kept positions (`--prefix-cache`, or the default) shrink to as many
as fit beside it, down to none, and parking takes what is then left. The copies are prepared after
the engine's own programs: when the card's command space has no room for those of a slot, the
load goes on with the slots before it, down to none, and logs the count and the pages. The memory
of the slots left out stays reserved, as planned.

A request that is about to overwrite the held prompt parks it (rows, then rings); a later
request whose prompt starts like a parked one gets it back (rows, then rings, then the kept
position slot) before the table plans its prefill. A failed copy fails the request and frees
the parking slot it was writing or reading; a failed restore also drops the held prompt, so
no request resumes from a partial state: the next one reads its prompt again.
Images are keyed as for the prefix table, and `cache_prompt: false` neither parks nor
restores.

| Family | Bytes a parked token | Fixed per parked prompt | Parks today |
|---|---|---|---|
| Muse Glimmer Direct | 13,312 | rings at the kept position (~150 MB with the drafter) | yes |
| Gemma 4 Direct (12B) | 16,384 (global K/V, whole 4,096-row chunks) | sliding rings (640 MiB) | yes |
| Qwen3.8 Direct (262,144 context) | 65,536 | the kept-position slot (357 MiB) | yes |
| Qwen4 Direct | 23,680 | a kept position (~0.9 GiB) | yes |
| Qwen3-8B Direct (above 4,096) | 147,456 | the drafter's rings (none without a drafter) | yes |

## Gemma 4 Direct

Gemma 4's Direct engine parks on the same code: the rows are the global layers' K/V in whole
4,096-row chunks, the live state is every sliding ring, and kept positions are 1,024 rows (two
prompt tiles) apart, so a resumed prompt runs the tile pairs a cold one runs.

## Qwen4 Direct

Qwen4's block verifiers (with DFlash2, a DFusion seed or no drafter, at every context) park on the
same code. The rows are the K/V of the attention layers and the indexer's key rows and block
entries (23,680 bytes a token), in whole 4,096-row chunks; one slot holds a chunk of every cache,
one after another, because the caches differ in size. The state is a kept position (about 0.9 GiB),
with the record of its lane, so parking takes at least that much a slot. The engine that reads one
row a step, for diagnostic options only, parks nothing.

With `--prefix-cache 0` nothing is kept, so nothing is parked (logged). Several lanes park on
[shelves](#several-lanes).

## Host memory behind the Direct engines

With `--cache-ram` a Direct engine also keeps prompts in host memory (`engine/direct_host.rs`): while
no request waits, the rows and the kept positions of the held prompt are copied out, and a later
request that starts like a saved prompt gets them back when that is faster than reading, by the rates
the engine measured. When a request of another conversation arrives before the copy is done, the copy
goes on behind it: the request waits only for the rows it writes over, before each of its steps. That is
done when the conversation on the card has had a follow-up already, or when what the request waits for
takes at most a sixth of the time reading that prompt again would. Otherwise the prompt is not saved, and
the log says so (`left the card unsaved`). When such a prompt comes back, it is read again and from then
on saved like any other conversation, so it is lost once at most. A prompt that is read faster than it is
copied (a short one of a model with a large recurrent state) is not saved however often it comes back.

Every saved block has a checksum (a 64-bit sum of each MiB of its pieces), taken from the bytes as they
come from the card and checked on the bytes that go back to it, so a bit that changed in host memory in
between is found: the saved copy is dropped, the log says so in one line, and the prompt is read from
its start.

While the model is loaded, it keeps the buffers that its copies pass through, at most 90 MiB on each of
its cards, beside the budget of `--cache-ram`. They are counted when the budget is checked, and go when
the model does.

As long as there is room, all kept positions of a prompt are saved, so a turn that was edited far back
also resumes. When room is needed, positions leave first, of the conversation used least recently
first and from the start of its prompt: all but the newest one and the one behind the turn before. Only
when no such position is left does a whole conversation leave. So a full store holds more
conversations: about three times as many on a model whose state is large beside its rows (Inkling 2).
A position that would itself be the first to leave is only saved when no conversation has to go for it.
`/props` counts both (`cache_ram.dropped_positions`, `cache_ram.evictions`).

A request waits for a copy no longer than reading the rows again would take, by the reading speed this load
has measured. Past that the copy is given up, for example on a machine whose processors are all busy. A
prompt that was on its way to host memory is then read again when it comes back. A prompt that was on its
way back to the card is read by its request from the first row, and host memory keeps it. The replies are
the same. No transfer still runs when the request goes on. Copies that no request waits for may take as long
as they take. `/props` counts the two cases (`cache_ram.saves_given_up`, `cache_ram.restores_given_up`).
(The Synapse engines stop only copies to host memory.)

The lanes of a load share one store (`engine/lane_reuse.rs`): a prompt that one lane saved comes back
into the caches of whichever lane its next turn runs in, unless a lane still holds as much of it. They
save while no lane has work, or when a request takes a lane whose conversation is worth it; the other
lanes write nothing during such a copy. Every Direct engine that serves several lanes has it.

What to save, what to bring back and what to drop are the decisions of the shared host tier
(`engine/host_tier.rs`). The store lies in the worker that owns the card: it lasts as long as the loaded
model, and holds at most what the server's budget has left when the worker starts. On Qwen4 the kept
positions then lie 128 rows apart instead of 64, the blocks in which its V rows are permuted.

### Prompt reuse on the block verifiers

The block verifiers keep `--prefix-cache` positions (at most 16; 0 turns reuse off) on the same
shared code, described in `engine/qwen4/direct/multi/live/kept.rs`. A next turn that starts like
the held prompt resumes at the furthest kept position below its common prefix, restores the
state there and runs the rest of its prompt; its answer, and the drafts each step accepts, are
the ones a request with `cache_prompt: false` gets.

- **What a kept position holds:** everything a request reset clears except the rows. That is
  both copies of the recurrent state, the replay checkpoints and the step inputs, the token
  lines, and the drafter's context rings, block state, activations and residual taps. The
  cursor, the state copy in use and the replay start lie beside it in a record of 128 bytes.
  At 4,096 positions a position takes 913.4 MiB with DFlash2: 880.5 MiB of target state,
  32.8 MiB of drafter state and 0.1 MiB of token lines. The default 8 positions take 7.1 GiB.
  Longer contexts need about the same per position, because the recurrent state does not grow
  with the context.
- **Rows in place:** the attention caches and the indexer's key rows and block entries stay
  where the prompt pass wrote them. A resume reads them there and restores no row. The rows past
  the resume position hold what an earlier request wrote instead of zeros. The readers mask
  them, as they mask the rows a rejected draft leaves behind the cursor.
- **Where a position is kept:** on multiples of 64 rows (of the widest prompt width on a load
  whose widest is 32 or 8), at the end of a full block that is not the prompt's last. Every indexer
  block entry below it is then complete, and the drafter has read it as context. The state there
  does not depend on the widths of the blocks before it, so a request may resume at a position
  that its own cold read would cross inside a wider block.
- **Spacing far behind the end:** positions half a wide block or more behind the last one move down
  to a multiple of the widest prompt width that loaded. The prompt then goes in wide blocks up to
  its last two, and only those give way to 64-row blocks.
- **The prompt pass goes by those positions:** no block runs past a position the plan keeps, and
  after an image, which leaves the pass on a multiple of 8 rows only, 8- and 32-row blocks lead
  back to a multiple of 64. A prompt with images also keeps the last position up to the end of
  its last image, so another question on the same image reads less than 64 rows of it again.
- **Cancelled and K=0 requests:** a
  cancelled prompt pass keeps the position it stops at if that is a multiple of 64. A request at
  K=0 on a load with a drafter resumes from kept positions and keeps no new one, because the
  drafter does not read its prompt.
- **Memory:** the kept positions are part of the memory plan (`prefix cache: kept prompt
  positions`). The context comes first: the count, given with `--prefix-cache`
  or the default, shrinks to as many as fit beside the rest of the plan, down to none, and the
  load logs how many it keeps and why. Each position adds two eDMA programs, prepared at load
  after every other program, the wide prompt widths included: where the command space is short, a
  position is left out, not a width that speeds up every prompt. The start log gives their command
  pages and the pages still free.

## Qwen3.8 Direct

At 262,144 positions Qwen3.8's Direct engine parks on the same shared code as Muse Glimmer
(`engine/direct_prefix.rs`, `engine/park_tier.rs`); `engine/qwen3/direct/reuse.rs` only
describes the family's state. At 4,096 positions it does not park: every request clears all
K/V there, and the kept positions already copy it all. Qwen3-8B runs on the same engine: its rows
are those of all 36 layers, and it has no recurrent state.

A parked conversation is:

- the rows of the 16 attention layers' K and V caches (32 caches of 2,048 bytes a row, 65,536
  bytes a token), in whole 16,384-row chunks of 32 MiB each;
- the state at its deepest kept position inside the slot's rows: the recurrent state of the 48 Gated
  DeltaNet layers in the bank a full pair of tiles wrote, the drafter's rings and its K/V
  blocks (374,472,704 bytes).

Images count as part of the prompt: a next turn takes over the rows up to the first image that
is not the same picture at the same place, on the card and from a parking slot, and a text
prompt with the same tokens shares nothing from the first image on. Every request writes the
position rows it reads, so nothing about an image has to come back with a kept position. The
text before an image is read by the same tiles as in a prompt without one.

At 262,144 positions the engine keeps three positions of the last prompt (the table's anchor,
at least 9 rows before the prompt's end, and one and three steps behind it) and its exact end:
1,428.5 MiB in all. A next turn that rewrites a few rows below the last kept position (a chat
client's generation tail, stripped thinking) still resumes one or three steps back. A step is
512 rows, a full pair of 256-row tiles; with FP8 weights, whose prompt parts are two 512-row
tiles, it is 1,024 rows, so that every kept position is the end of a part. With the drafter's
8,192-row window a position is kept only where the drafter read every row of its window from
this prompt. At 4,096 positions it keeps one position and the end (976 MiB).

Parking copies one kept state with a parked prompt: the deepest kept position inside the rows
the slot holds. A conversation that comes back after a side request resumes from there; one
whose next turn rewrites rows below that position is read again.

What `--prefix-park-gb` holds beside the live plan (BF16 with the vision tower: 77.2 GiB of
95.06 GiB usable before this change, 77.76 GiB with three kept positions):

| Asked | Slots |
|---|---|
| 15 GiB, 100,000 rows (one long conversation of 100k tokens) | 2 of 114,688 rows, 7.35 GiB each |
| 40 GiB, 100,000 rows | 2 of 114,688 rows (what fits) |
| 2.7 GiB, 2,048 rows (the plain value) | 2 of 16,384 rows (prompts up to 16,384 tokens) |
| 40 GiB, 262,144 rows | 1 of 262,144 rows, 16.35 GiB |
| 5 GiB, 100,000 rows | none: it holds no slot of 7.35 GiB, and the load log says so |

`--prefix-park-rows` is rounded up to whole chunks. When parking is asked and not one slot
fits (in the size asked, or beside the rest of the plan), the load parks nothing and logs the
numbers: a context the card can hold is never refused for the sake of reuse. The line says for
example `no slot of 16.35 GiB fits beside the rest of the plan (80.00 of 95.06 GiB
usable)`. One slot that holds the long conversation is enough for it to survive short side
requests: a side request parks the long prompt, and when the long one comes back it is restored
from its slot (a request never evicts the slot it restores from). A second slot keeps a second
long conversation.

The copies are eDMA programs prepared at load, four commands a chunk each way and six for the
state. A BF16 load keeps every command set it prepares beside them. An FP8 load with two
slots of 114,688 rows has fewer pages to spare (75 with text only, 101 with images): it trades
a short decode command set for them, and the start log says so.

When the engine runs in a worker process, the parent plans the slots and tells the worker
their count and rows over the worker protocol; a worker that cannot plan the same slots from
its own layout fails its load. The response reports what parking did under
`gaudium.prefix.park`, as for the other engines.

The decisions (what is parked and when, slot layout, which tiles a copy skips, which entry a request is restored from)
are in `gaudium/decisions/src/prefix_park.rs`.

## Several lanes

`GAUDIUM_LANE_STORES=0` in the server's environment turns this section's shelves off, and with them
the host memory (`--cache-ram`) and the saved prompts (`--prompt-store`) of several lanes. They then
keep their prompts in the lanes alone, and the log says so. One lane is not affected.

A Direct load of several lanes has *shelves*: places with a lane's K/V caches (whole chunks of
`--prefix-park-rows` rows) and the state of one kept position, which no step reads or writes. A
request goes on from a shelf exactly as it goes on from another lane that holds its prompt.

- Before a request overwrites the prompt its lane holds, that prompt goes to a shelf, unless the
  request goes on from it or another lane or shelf holds it too.
- The shelf the request itself goes on from is never the one written. A shelf whose prompt
  another place also holds is written first, then the one used longest ago. So `L` lanes and `N`
  shelves keep `L + N - 1` conversations on the card in any order of their turns.
- The copies go through the prompt staging of the lanes and run between two steps, so another
  lane's reply waits for them.

`--prefix-park-gb` is again a ceiling: the load plans as many shelves as fit in it and beside the
lanes, their context and their kept positions, and logs the count. Shelves whose copies find no
command space are left out, with a log line. Every Direct engine that serves several lanes has them.

## A new model family

What a prompt leaves on the card is described once for a family (`engine/direct_state.rs`,
`PromptState`), and the kept positions, parked prompts, host memory, files, lanes and shelves of this page
and of [saved prompts](prompt-store.md) follow from the description:

- the caches whose rows are only appended, by form: K/V of full or sparse attention, an indexer's key rows
  and block entries. A form names the bytes of a row, the heads whose rows lie together, the rows of a chunk,
  and the rows of a block whose order inside is the kernel's own;
- the state that later rows overwrite: recurrences, the last rows of a convolution, sliding rings;
- what a drafter adds to that state, by itself;
- the rows between two positions a request may go on from, always the end of a prompt tile of a cold read.

Gemma 4, Muse Glimmer and Inkling 2 are described this way. Qwen4 and Qwen3 use the same tables, copies,
host memory and files, and set them up themselves: a kept position of Qwen4 also holds the record of its
lane, and one of Qwen3.8 has one of two forms, by the bank its recurrence stands in. A test in that file
describes a family with a recurrence, sparse attention, an indexer and a drafter, and compares every way
back with a cold read. A model that is spread over several cards has one description a card, and the cards
have to keep and drop the same positions together: that decision is not a part of this code yet.
