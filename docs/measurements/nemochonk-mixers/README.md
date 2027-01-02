# What the mixers of a long NemoChonk prompt cost

How to measure the index scan, the selection, the gather and the recurrence of a prompt tile (#1662).
**No numbers have been taken with it yet.** This page says what the numbers can and cannot show, so that
nobody reads a saving out of them.

## What is measured

A stage runs a tile as a list of programs, and no program starts before the last one has drained. An
ordinary submission already notes the time of each program from doorbell to drain and then drops it.
`GAUDIUM_NEMO_MIXER_TIMING=walls` keeps it. Programs, order and submission stay as they are, so these times
are exact for a program and add up along the tile. Programs are named after the parts they hold:

| Kind | Holds |
|---|---|
| `index` | index queries and keys, and the Q, K and V projections |
| `scan+select` | the scan of the index keys and the choice of the best ones, for a panel of query rows |
| `index+scan+select` | both of the above in one program: up to 32K keys, or the first panel under a polished order |
| `gather+attention` | the gather, the attention over the selected keys, its projection and the residual write |
| `recurrent` | a whole recurrent mixer: projections, recurrence and residual write |
| `attention`, `copy`, `other` | attention without a gather, copies, and dense layers, norms and the head |
| `unlabelled` | a program whose steps the load could not name |

Scan and selection share a program, and so do gather and attention. Their work overlaps, so no run of the
ordinary program can give each an exact time. `queues=<tile start>,...` runs the named tiles with queue
marks and gives two bounds for each part:

- `alone`: the time in which only steps of this part had work queued;
- `any`: the time in which any step of this part had work queued.

## How to measure

Use the same build, checkpoint, formats, cards, context, draft setting and prompt for every run, one request
at a time, with the prompt cache off. For prompts that end at 4K, 32K, 36K and 131K the last full tiles of
4,096 rows start at 0, 28672, 32768 and 126976. One prompt of 131,072 tokens holds all four. Send each
length by itself as well, since the last tile of a prompt also runs the head.

1. **Ordinary:** the variable unset. Keep the replies and the prompt time. This is the reference.
2. **Control:** `GAUDIUM_NEMO_MIXER_TIMING=walls`, three repeats after a warm-up.
3. **Attribution:** `GAUDIUM_NEMO_MIXER_TIMING=queues=0,28672,32768,126976`, two repeats.
4. Repeat the control, to see drift.

The replies of all runs must be token for token equal, and the prompt time of the control must be that of the
ordinary run within its own spread. Then:

```bash
python3 tools/bench/mixer_costs.py --walls control-1.log control-2.log --queues marked.log \
    --stages 4 --at 0,28672,32768,126976 --json mixers.json
```

Give `--stages` the number of cards. Without it the tool accepts a log that lacks a stage, and the slowest
stage is only the slowest of those it names. Keep one request in each log. `queues=0` marks the first tile of
every request and lane, the warm-up too, and the tool counts equal tiles of one log as repeats.

Leave `GAUDIUM_NEMO_PROFILE` off for the comparison with the ordinary run. It adds lines of its own.

## What the tool refuses

- A control tile whose programs, experts, setup and steps inside miss its wall time by more than 5 %, one
  with more than 5 % of host work around its programs, and a log with missing or cut records.
- Control runs that hold different programs.
- With `--stages N`, a log in which a tile did not run equally often on each of the stages 0 to N-1, and with
  `--at` a position without a marked tile.

A part is **unknown, not zero**, if

- one of its programs ran without a trace because the command area had no room, or could only be traced by
  whole lists, where a window starts before the work does;
- a dispatch could not be traced back to named steps, or the trace holds no time for the part;
- the marked programs took 5 % more or less time than those of the control;
- a program is `unlabelled`, as all programs of lossless compressed (LBF16) loads are.

## Limits

- **Neither bound is a saving.** A queue window includes waits inside an engine's list. If a part were gone,
  others could take its place, or the steps that wait for it could start sooner. Only a changed program,
  measured whole, shows a saving.
- A marked tile submits its programs one at a time. The program is the same, but what a sequence carries over
  from one program to the next is set up again. The 5 % check covers the programs, not the time between them.
- On several cards the times are those of one stage. Stages work on different tiles at the same time, so stage
  times do not add up to the prompt time. The tool ranks parts on the slowest stage only.
- Only cached prompt tiles are timed. Uncached tiles, the drafter's own prompt work, the experts' inner parts
  and the transfers between cards are not. Experts count as one interval.
- The time of a tile starts when its program is looked up and ends with its last mixer or expert. Reading back
  the head comes later.
