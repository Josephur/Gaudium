# Prompts on disk (`--prompt-store`)

Reading a prompt of 262,144 to 1,048,576 tokens takes minutes, and tests of long contexts read
the same one again in every process. With these options an engine saves what it has read, and a
later process copies it back and reads only the rest. They are off by default.

> **Never use a restored prompt to qualify a change to how prompts are read.** The restored rows
> were made by the build that saved them, so an error in the new code would not show. Use it to
> test what comes after the prompt: decoding, drafting, sampling, memory use.

```
# read the prompt once and save it
gaudium --prompt-store /data/prompts --prompt-save last --generate ... --q3-direct <H6>
# any later process of the same build with the same model and formats
gaudium --prompt-store /data/prompts --generate ... --q3-direct <H6>
```

| Option | Meaning |
|---|---|
| `--prompt-store <dir>` | Restore from `<dir>` (absolute). It is made for its user only when it is not there. |
| `--prompt-save last` | Also save each prompt there, at the last position before its end the engine can resume from. |
| `--prompt-save <N>` | The same, at the last such position up to row `N`. A shorter prompt is not saved. |
| `--prompt-store-gb <N>` | Size limit of the directory in GiB (default 64). The oldest files make room for a new one. |
| `--prompt-store-any-build` | Also take files another build of gaudium wrote. |

They go before the mode and work with `--generate` and `--serve`. With `--prompt-save` a server
saves every text prompt it reads that allows prompt reuse, so use it for tests, not for service.

A prompt sent with `cache_prompt: false` is written to no file. Builds before this rule wrote some of
them, with several lanes and `--prompt-save`, and those files stay until newer ones need their room. To
remove all saved prompts, delete the `.prompt` files: `rm <dir>/*.prompt`. The server may run; it reads
the prompts again.

## Where it works

Text prompts of:

- **Direct Qwen3.8 and Qwen3-8B**, one or several lanes, with a context above 4,096 positions and
  BF16 or (Qwen3.8) FP8 K/V. Positions are 1,024 rows apart with 512-row prompt tiles and 512 rows
  apart without them.
- **Direct Muse Glimmer**, one or several lanes, with BF16 or FP8 weights, with or without a
  drafter, at any context. Positions are 1,024 rows apart with one lane and 512 with several.
- **Direct Gemma 4**, with one or several lanes, with BF16 or FP8 weights, at any context. Positions are 1,024 rows
  apart.
- **Direct Qwen4**, one or several lanes, with or without a drafter, at any context. Positions are
  64 rows apart, or 32 or 8 on a load whose widest prompt tile is that, and 128 with several lanes.
- **Direct Inkling 2**, one or several lanes, at any context. Positions are a widest prompt tile apart.

A file holds the same bytes whatever load wrote it. A prompt saved with one lane comes back into a
load with several and the other way round, with any context that holds it. Qwen4 is the exception:
several lanes keep less state behind a prompt than one lane does, so a file comes back into any number
of lanes from two on, or into one lane, but not from one of these to the other.

The load keeps a prompt position on the card for it (`--prefix-cache`); a context that leaves no
room for one runs without saved prompts, and the log says so. Any other engine refuses the options when it is served alone; beside other
models it is served without them, and `/props` lists them as off. The file format is shared code,
and a new model family gets its files from the description of its state ([a new model family](prefix-park.md#a-new-model-family)).

## When a prompt is saved

No token waits for a save. A prompt goes to disk after its reply:

- **From host memory** (`--cache-ram`), by a thread of its own, also while later requests run.
- **From the card**, on a load of one lane whose host memory is off or did not take the prompt. This
  happens while no request waits. A request that comes in gets the card after at most one part of
  64 MiB. The unfinished file is thrown away, and the save starts again when the card is idle, as
  long as the prompt is still there.
- **With `--generate`** the program finishes the file before it ends.

So a file appears some time after the reply, and not at all when the server stops first or when the
next request comes too early for a prompt that host memory does not hold. The log names each prompt
that is not saved, and `/props` counts them: `prefix_cache.files` has `saved`, `saved_bytes` and
`skipped`.

## When a prompt comes back

A file is used only while that is faster than reading the prompt. There is no option for it: a load
measures how fast it reads prompts, and how fast the drive gives the file at that moment.

- A file that comes too slowly is given up on the way, and the log says why. The reply is the same.
- Nothing the card or host memory holds is lost by that. The prompt is read from the last row they hold.
- A drive that hangs costs a request an eighth of the time its prompt takes to read, and the next request
  the same. Those behind them wait for nothing until the drive has answered.
- A request without a file never waits for the drive. The program knows the names of the files; one that
  another process writes meanwhile is found by the second request that could use it.
- A load that has not read a prompt yet cannot compare, and reads the first one. The measured speeds are
  kept beside the files (`.speed-*`), so this happens once for each directory and kind of load.

- A drive that hangs does not hold the card. A load waits up to 2 seconds for the names of the files and goes
  on without them until they come. A load that ends waits up to 30 seconds for a file it is still writing.
  A program that ends behind its reply (`--prompt`) gives a prompt up once the drive has taken nothing of it for
  30 seconds, says so in the log, and closes the card.

- No reply and no step waits for a file that is written: a thread of its own writes it, from copies in host
  memory. With one lane and no such copy the card gives its rows only while no request waits. A server gives a
  file up when the drive, after 10 seconds of writing, is so slow that the whole file would need more than
  2 minutes; the log says how fast it is, and that prompt is not tried again. `--prompt` writes its file
  however long that takes.

- The directory is checked before the card is opened. A drive that does not answer for 30 seconds then refuses the
  load, with a message that names the directory.

Two things are not covered. The system cannot end a process while a drive hangs inside a read or a write: it
stays until the drive answers. And the program takes what it reads for the drive's speed, also where the
file system has a cache of its own below the system's page cache, as ZFS has.

## Several lanes

`GAUDIUM_LANE_STORES=0` in the server's environment turns saved prompts off for several lanes: beside
other models they are served without them, alone they are refused.

No lane waits for the disk while another one replies:

- **Saving.** Always from host memory, and not at all when it has no room for the prompt.
  `--cache-ram 0` together with `--prompt-store` is refused.
- **Restoring.** A request whose prompt a file holds waits until that file is in host memory, and
  goes on from there like any other prompt host memory holds. The other lanes go on. A cancel ends the wait.
- A save pauses while a request waits for a file.
- A lane saves at the last position that a load with one lane can also resume from, when there is
  one within 1,024 rows of the end; else at its last one.

## When a file is used

A file is restored when all of this holds. Otherwise the log says why and the prompt is read as
usual.

- **The same tokens.** The prompt starts with every token of the file. The longest such file wins,
  if it covers more than the card already holds.
- **The same load.** The file states the checkpoint (its configuration, tokenizer and every weight file,
  with name, size and time of the last change: a copy of a checkpoint that does not keep the times is
  another one), the weight format (with FP8 its activation table), the K/V format, the form of positions (`--rope-scaling`), the
  layout of the state, the prompt tiles, the kernel files, the `GAUDIUM_DIRECT_*` switches that are
  set (for Qwen4 also `GAUDIUM_Q4_DIRECT_*`, and which prompt widths commit their state), the
  version of gaudium and a number for the format of the state. A difference is named in the log.
  The context size is not part of it, so a prompt saved with one context serves another with the
  same tiles, and neither is the number of lanes. With FP8 K/V the scale of the cache changes when a load also takes extended
  positions, and that is a difference.
- **The same drafter, if the load has one.** What a drafter adds stands behind the rest. A load
  without a drafter takes any file and leaves that part unread; a load with one takes only files
  that the same drafter wrote. (Qwen4: the drafter is always a part of the load.)
- **The same build.** The file states the size and checksum of the program that wrote it (see
  below).
- **An undamaged file.** The header and every 8 MiB block have a CRC-32C, checked before the block
  goes to the card. After a damaged block no more of the file is used, and the prompt is read.
- **Only this user can write it.**

The checksums are made from what the card sent. An error in host memory before that is not
found, so compare the reply with that of a full read once for each saved prompt.

## After a rebuild

A file of another build is skipped, and the log names the option that takes it. Nothing else in a
file can tell that the build that read the prompt had a fault, and a server may run for weeks. A
new save of the same prompt replaces the file.

`--prompt-store-any-build` takes such files, with a warning in the log. Use it to test a change of
the decode path behind a prompt an earlier build has read. All the other conditions still hold.
For a change of the code that reads prompts, do not restore at all. Raise the number of the format
in the engine's key when the order or the meaning of the state changes.

## Files

- Qwen3.8: a row takes 32 KiB with FP8 K/V and 64 KiB with BF16, in whole groups of 512 rows,
  and the state behind the rows about 0.35 GiB. Qwen3-8B, all of whose layers keep K/V, takes
  144 KiB a row.
- Muse Glimmer: a row takes 13 KiB, in whole groups of 512 rows, and the state behind the rows
  about 0.1 GiB, a little more with a drafter.
- Gemma 4 12B with BF16 K/V: a row takes 16 KiB, in whole groups, and the sliding
  windows behind the rows 640 MiB.
- Qwen4: a row takes 23 KiB, in whole groups, and the state behind the rows about
  0.9 GiB.
- The directory stays under `--prompt-store-gb`, and a save leaves 5 GiB of the disk free. The
  oldest files are deleted when a new one needs their room. Without room, or when the disk fills
  while a file is written, the prompt is read and not saved, and the request goes on.
- **A file holds the prompt's token ids and what the model made of them.** Files are readable by
  their user only (mode 0600). The last group of rows can also hold some of an earlier, longer prompt.
- A file has its final name only when it is complete. A process that is killed while it saves
  leaves a file named `.saving-*`, which the next load reports.
- A damaged file is deleted when it is found, and the prompt can be saved again. An unfinished file
  goes after a day. Nothing else in the directory is touched.
- At most one block is in memory, and the page cache is dropped on the way.
- The time to restore is part of the prompt time the request reports. The log gives it on its own.
  The time to save is in no request's time.
