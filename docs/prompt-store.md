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

## Where it works

One lane and text prompts of:

- **Direct Qwen3.8 and Qwen3-8B** with a context above 4,096 positions and BF16 or (Qwen3.8)
  FP8 K/V. Positions are 1,024 rows apart with 512-row prompt tiles and 512 rows apart without them.
- **Direct Muse Glimmer** with BF16 or FP8 weights, with or without a drafter, at any context.
  Positions are 1,024 rows apart.
- **Direct Gemma 4** with BF16 or FP8 weights, at any context. Positions are 1,024 rows apart, and
  a file serves loads with and without a drafter.
- **Direct Qwen4** with or without a drafter, at any context. Positions are 64 rows apart, or 32
  or 8 on a load whose widest prompt tile is that.

The load keeps a prompt position on the card for it (`--prefix-cache`); a context that leaves no
room for one runs without saved prompts, and the log says so. Any other engine refuses the options when it is served alone; beside other
models it is served without them, and `/props` lists them as off. The file format is shared code, so other Direct engines can use it.

## When a file is used

A file is restored when all of this holds. Otherwise the log says why and the prompt is read as
usual.

- **The same tokens.** The prompt starts with every token of the file. The longest such file wins,
  if it covers more than the card already holds.
- **The same load.** The file states the checkpoint, the drafter's checkpoint, the weight format
  (with FP8 its activation table), the K/V format, the form of positions (`--rope-scaling`), the
  layout of the state, the prompt tiles, the kernel files, the `GAUDIUM_DIRECT_*` switches that are
  set (for Qwen4 also `GAUDIUM_Q4_DIRECT_*`, and which prompt widths commit their state), the
  version of gaudium and a number for the format of the state. A difference is named in the log.
  The context size is not part of it, so a prompt saved with one context serves another with the
  same tiles. With FP8 K/V the scale of the cache changes when a load also takes extended
  positions, and that is a difference.
- **The same build.** The file states the size and checksum of the program that wrote it (see
  below).
- **An undamaged file.** The header and every 8 MiB block have a CRC-32C, checked before the block
  goes to the card. After a damaged block nothing of the file is used.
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

- Qwen3.8: a row takes 32 KiB with FP8 K/V and 64 KiB with BF16, in whole chunks of 16,384 rows,
  and the state behind the rows about 0.35 GiB. Qwen3-8B, all of whose layers keep K/V, takes
  144 KiB a row.
- Muse Glimmer: a row takes 13 KiB, in whole chunks of 16,384 rows, and the state behind the rows
  about 0.1 GiB, a little more with a drafter.
- Gemma 4 12B with BF16 K/V: a row takes 16 KiB, in whole chunks of 4,096 rows, and the sliding
  windows behind the rows 640 MiB.
- Qwen4: a row takes 23 KiB, in whole chunks of 4,096 rows, and the state behind the rows about
  0.9 GiB.
- The directory stays under `--prompt-store-gb`, and a save leaves 5 GiB of the disk free. The
  oldest files are deleted when a new one needs their room. Without room, or when the disk fills
  while a file is written, the prompt is read and not saved, and the request goes on.
- **A file holds the prompt's token ids and what the model made of them.** Files are readable by
  their user only (mode 0600). The last chunk can also hold rows of an earlier, longer prompt.
- A file has its final name only when it is complete. A process that is killed while it saves
  leaves a file named `.saving-*`, which the next load reports.
- A damaged file is deleted when it is found, and the prompt can be saved again. An unfinished file
  goes after a day. Nothing else in the directory is touched.
- At most one block is in memory, and the page cache is dropped on the way.
- The time to save or restore is part of the prompt time the request reports. The log gives it on
  its own.
