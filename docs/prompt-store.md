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
# any later process with the same model and formats
gaudium --prompt-store /data/prompts --generate ... --q3-direct <H6>
```

| Option | Meaning |
|---|---|
| `--prompt-store <dir>` | Restore from `<dir>` (absolute). It is made for its user only when it is not there. |
| `--prompt-save last` | Also save each prompt there, at the last position before its end the engine can resume from. |
| `--prompt-save <N>` | The same, at the last such position up to row `N`. A shorter prompt is not saved. |

Both go before the mode and work with `--generate` and `--serve`. With `--prompt-save` a server
saves every text prompt it reads that allows prompt reuse, so use it for tests, not for service.

## Where it works

Direct Qwen3.8 with one lane, a context above 4,096 positions, BF16 or FP8 K/V, and text prompts.
The load keeps a prompt position on the card for it (`--prefix-cache`); a context that leaves no
room for one runs without saved prompts, and the log says so. Any other engine
refuses the options when it is served alone; beside other models it is served without them, and
`/props` lists them as off. The file format is shared code, so other Direct engines can use it.

Positions are 1,024 rows apart with 512-row prompt tiles and 512 rows apart without them.

## When a file is used

A file is restored when all of this holds. Otherwise the log says why and the prompt is read as
usual.

- **The same tokens.** The prompt starts with every token of the file. The longest such file wins,
  if it covers more than the card already holds.
- **The same load.** The file states the checkpoint, the drafter's checkpoint, the weight format
  (with FP8 its activation table), the K/V format, the form of positions (`--rope-scaling`) and
  the layout of the state. A difference is named in the log. The context size and the height of
  the prompt tiles are not part of it, so a prompt saved with one context serves another. With FP8
  K/V the scale of the cache changes when a load also takes extended positions, and that is a
  difference.
- **An undamaged file.** The header and every 8 MiB block have a CRC-32C, checked before the block
  goes to the card. After a damaged block nothing of the file is used.
- **Only this user can write it.**

The checksums are made from what the card sent. An error in host memory before that is not
found, so compare the reply with that of a full read once for each saved prompt.

## Files

- A row takes 32 KiB with FP8 K/V and 64 KiB with BF16, in whole chunks of 16,384 rows, and the
  state behind the rows about 0.35 GiB. The free space is checked before the prompt is read, with
  1 GiB to spare; without room the prompt is read and not saved.
- **A file holds the prompt's token ids and what the model made of them.** Files are readable by
  their user only (mode 0600). The last chunk can also hold rows of an earlier, longer prompt.
- A file has its final name only when it is complete. A process that is killed while it saves
  leaves a file named `.saving-*`, which the next load reports.
- Nothing is deleted. Remove files yourself.
- At most one block is in memory, and the page cache is dropped on the way.
- The time to save or restore is part of the prompt time the request reports. The log gives it on
  its own.
