# NIC-core firmware

The engine's own firmware for the NIC queue-manager ARC cores of a Gaudi 2 (ARC HS4x, about 976 MHz,
32 KiB of data memory each). One card has 24 of them; with a single card and no multi-card
communication they are idle. The engine can load this image on them (`gaudium --direct-nic`,
`docs/nic-cores.md`) and give some of them work while a model generates:

| ARC number | role | work |
|---|---|---|
| 45 | radar | sums the keys of a run of context positions into a summary; scores a decode step's queries against every summary (`docs/context-radar.md`) |
| 46 | probes | multiplies rows of probe weights with hidden-state rows (`docs/mind-reader.md`) |
| 47 | recorder | follows the compute sync manager's launch counters, one record per launch (no part of the engine asks for them now) |
| 48 | patcher | multiplies hidden-state rows with one steering direction per layer, runs the dose rule on the products and keeps each lane's dose in a control table in device memory (`docs/steering.md`) |
| 49 | observer | reads retained Direct route slots or activation samples for the [inference observatory](../../docs/observatory.md) |
| 68 | watchdog | counts the NaNs and infinities in rows of a step's buffer (asked by `--nic-selftest` only) |
| 50..67 | none | answers the runtime's start handshake and idles |

The runtime loads one image per engine cluster, so all 24 cores get the same image; a core reads its
ARC number and takes its role from it. Direct authenticates the staged scale-up
image and leaves the scale-out slot stock. Only ARC 49 services observatory
requests. The observer does no HBM writes and needs no extra HBM allocation.

No built image is in the repository. Build it, run both checks, then hand the `.bin` to the engine.

## Files

| file | what |
|---|---|
| `fw/nicfw.h` | the layout the image and the engine share (control block, mailbox, request words, limits); `gaudium/card/src/nic/layout.rs` holds the same numbers and a test compares them |
| `fw/main.c` | boot, the start handshake, the two address windows, the mailbox and the workers |
| `fw/crt0.S` | vector table, reset code, fault handler, data-cache flush |
| `fw/link.ld`, `fw/pack.py` | memory layout; the container the runtime loads (header, data-memory image, code image) |
| `build.sh` | compiles, packs and audits the listing |
| `check/gen_scenario.py` | writes the scenario files from an integer model of the firmware written independently of `main.c` |
| `check/scenario_*.txt` | seven scenarios covering the six roles and one idle core |
| `check/run_fwcheck.sh`, `check/ArcFwCheck.java` | runs a scenario in Ghidra's p-code emulator |
| `check/run_simcheck.sh`, `check/gen_gdb.py` | runs the same scenario under QEMU's ARCv2 model, driven by gdb |

## Build

Needs the public ARC GNU toolchain (`arc-elf32-gcc`, release 2023.09 was used) and, read only, the
runtime's stock `eng_nic_scale_up.bin` (the packer checks that our container has the stock header and size):

```
ARC_GNU_BIN=<toolchain>/bin NIC_STOCK_IMAGE=<runtime>/engines_fw/eng_nic_scale_up.bin ./build.sh
```

Output: `out/eng_gaudium_nic.bin` (and the ELF, map, listings and its SHA-256). The build fails when:

- anything initialised would land in data memory (the data-memory part of the image must be all zero: its
  first word is the runtime's canary);
- the listing holds an instruction class the image may not use: atomics, floating point, 64-bit pairs, vector
  forms, zero-overhead loops, delay slots, or one of the forms under "Emulator limits";
- there is more than one uncached store (the start acknowledgement), or another number of uncached loads than one
  (the recorder's read of a sync-manager counter, `sm3_count`);
- an auxiliary register is written that is not on the list: core set-up, the timer, the data-cache flush and
  invalidate registers, and the six registers of the two spare address windows.

## Checks: both must pass before an image goes on a card

```
GHIDRA_HOME=<ghidra> JAVA_HOME=<jdk> check/run_fwcheck.sh check/scenario_radar.txt
QEMU_ARC=<qemu-system-arc> ARC_GNU_BIN=<toolchain>/bin check/run_simcheck.sh check/scenario_radar.txt
```

and the same for `scenario_probes.txt`, `scenario_recorder.txt`, `scenario_patcher.txt`,
`scenario_watchdog.txt`, `scenario_observer.txt` and `scenario_idle.txt`. All fourteen runs must end in
`FWCHECK PASS` or `SIMCHECK PASS`. With `NIC_FW_OUT` set, both scripts read the image from that directory. The Ghidra check
needs the community ARCv2 language module; QEMU needs an ARC system
emulator (the one in the Zephyr SDK host tools was used, `-M arc-sim -cpu archs`).

A scenario presets registers and memory, boots the image, sends mailbox requests and states what every
answer and every result word must be: summaries with one-byte and two-byte elements and with packed rows, a
chunk in two pieces with a channel wrap, summaries of up to 4096 positions with every element at its limit, a
packed piece with more rows than the core fetches steps for at a time, scores with a chunk that has no
summary, probe products with saturating and vanishing inputs, the watchdog's counts of NaNs and infinities in
either half of a word and in an odd last element, the patcher's products and sums of squares, every step of its
dose rule (fire, ramp, hold, release, manual, off, a request's start), a prompt reading on either side of its
threshold, every word of its control table after each update, and the observer's matched route slots, missing
or mismatched projections, BF16 magnitudes, both single-row banks and every refusal (wrong role, no
configuration, each argument out of range, an address outside the process's device memory, an odd address, a
buffer across a window's end). The expected values come from
`check/gen_scenario.py`'s own integer model, so a scenario also checks the firmware's arithmetic bit for bit.
The engine's model (`gaudium/card/src/nic/twin.rs`) is tested against the same files, and `gaudium --nic-selftest`
compares a card's answers with that model at real shapes.

Regenerate the scenarios after a layout change: `python3 check/gen_scenario.py radar > check/scenario_radar.txt`
(and `probes`, `recorder`, `patcher`, `watchdog`, `observer`, `idle`).

### Emulator limits

The two emulators disagree on some instructions, and the image must run the same under both, so the build
keeps those out. In every case QEMU agreed with the instruction set and Ghidra's community ARCv2 module did not.

| form | what the module does | kept out by |
|---|---|---|
| a conditionally executed instruction in a branch delay slot | the branch falls through | `-mno-cond-exec -fno-if-conversion -fno-if-conversion2`, `-fno-delayed-branch` |
| delay slot of a taken compare-and-branch | the slot instruction is skipped | `-fno-delayed-branch` |
| 64-bit pair loads and stores, two-word vector forms | no decoder | `-mno-ll64`, `-fno-tree-vectorize` |
| `sub3` | subtracts `c << 2` | no range test on a request kind (one equality test per kind) |
| `btst_s` | leaves the Z flag unchanged | the cache-flush wait is assembly with `and` + `breq` |
| `mpy_s` (16-bit multiply) | wrong product | every product goes through a spelled-out 32-bit `mpy` |
| `xbfu` (bit-field extract) | extracts another field | the exponent field is a spelled-out shift and a mask |
| `ldh_s.x` (16-bit sign-extending load) | zero-extends | sign-extending loads are spelled-out 32-bit `ldh.x` / `ldb.x` |
| a sign-extending load that also steps its address register | loads from the stepped address | `-fno-auto-inc-dec` |
| `lsr.f 0,…` (a shift only for its flags) | not emulated | bit counting compares instead of shifting to zero |
| `min`, `max`, `abs` | `min` compares unsigned | conditional assignments are kept as compare-and-branch |
| `asr_s` by a register | shifts logically | arithmetic shifts by a variable are spelled-out 32-bit `asr` |
| zero-overhead loops | not relied on | `-fno-branch-count-reg` |

The checks also rely on two fixes to the module's carry flag (`cmp_s`, `neg`) and to the 3-bit immediate of the
16-bit h-register forms (7 means -1); without them the handshake address test and small constants go wrong.

## What the image does

- **Boot.** Sets up the core as the stock image does (alignment checking off, uncached region, vector base,
  caches on, a stack in data memory), starts TIMER0 free-running, reads its ARC number, remembers the two spare
  window registers as the runtime left them, and writes 1 to the address the runtime left in aux SCRATCHPAD_0
  if it has the shape of a queue manager's fence register. Every engine core must do that or the device
  acquire fails. Then it marks its control block valid.
- **Loop.** Bumps a heartbeat (also in the word the runtime reads as the engine heartbeat), copies the timer
  beside it, and answers at most one mailbox request.
- **Windows.** A core reaches device memory through address windows of 256 MiB. Two are spare (regions 6 and
  7). A request points one at a buffer; the image first checks that the device address is in the range the
  runtime hands out for device memory, that it is even, and that the buffer ends inside the window, flushes and
  drops its data cache, writes the three window registers and reads them back. The window registers carry no
  address-space id and no bypass bit, so the device MMU translates every access with the process's own address
  space: a core reaches what the process has mapped and nothing else. Window 0 is only read; window 1 is read
  and written.
- **Radar.** `RADAR_CONFIG` (shape, the summary buffer, the value of each one-byte code), `RADAR_CHUNK` (sum the
  elements of up to 16 pieces into one summary: per kv head a row of signed bytes with one exponent),
  `RADAR_SCORE` (sum the step's query rows, then one dot product per summary and kv head, combined at a common
  exponent). Elements are BF16, one byte decoded through a table the engine supplies, or packed rows: signed
  codes, a BF16 step per row at an address of its own, and a table of the byte each channel stands in. A
  summary covers up to 4096 positions. Beyond 1024 every element (and every step) is decoded one bit coarser
  per doubling, with the exponent raised by as much, so that no sum passes 2^30.
- **Probes.** `PROBE_CONFIG` (the weight rows), `PROBE_STEP` (each named hidden-state row to 12-bit fixed point,
  then one dot product per weight row).
- **Watchdog.** `WD_CONFIG` (row length and the bytes from one row to the next), `WD_SCAN` (each named row of
  BF16 values read a 32-bit word at a time; an element whose exponent field is all ones, an infinity or a NaN,
  is counted, and the first one's row, element and bits are kept).
- **Patcher.** `STEER_CONFIG` (the buffer: a control table of 256 bytes, then one direction row of signed
  bytes per layer and one per prompt reading; the trigger layer and the rule's thresholds, dose, ramp and hold; the
  lanes; each prompt reading's threshold), `STEER_CTL`
  (a lane's mode, off, manual with a dose, or auto; a request's start clears the lane's rule state),
  `STEER_STEP` (per named row and layer the product of the row, in the probes' 12-bit fixed point, with the
  layer's direction, and the row's sum of squares; with the rule flag the trigger layer's products drive the
  lane's rule row by row; with a prompt reading's number the rows of one buffer are taken against that reading's
  direction alone, and drive the rule with its threshold). After every change of a dose the core writes all lanes' doses to the table's slot
  that is not live and makes it live with one store, so a reader never sees a slot half written.
- **Recorder.** `FR_START` (clear the record, start sampling), `FR_READ` (copy up to 31 records from a given
  number on). While started, every loop also reads the first MME, TPC and EDMA counter of each signal set that
  has a launch counting or resetting, and of one idle set in turn (sync manager 3, objects 2048 + 128 s +
  {0, 16, 80}, through `sm3_count`, the image's only uncached load), and keeps one record per launch.
- **Stop.** Puts both windows back as the runtime left them.
- **Faults.** Any exception or interrupt stores its cause in the control block and halts the core; the engine
  reports it and sends the core nothing more.

The image never touches the regions the runtime uses, a queue, a NIC or any register that selects an address
space, never writes a sync object, writes to config space exactly once (the start acknowledgement) and reads
from it only the recorder's 48 counters.

## Memory map (data memory, 32 KiB)

| offset | what |
|---|---|
| `0x0000` | the runtime's canary (never written by the image) |
| `0x0004` | heartbeat, where the runtime reads an engine's |
| `0x0600` | control block: magic, version, state, role, fault record, the mailbox, and at `0xe8` what the image can do beyond the first of its version (`struct nicfw_block`) |
| `0x0800` | stack (2 KiB) |
| `0x1000` | request parameters, written by the engine (384 words) |
| `0x1600` | results, written by the core before it acknowledges (1024 words) |
| `0x2600` | the core's work memory (the recorder: 16 set trackers, then 128 records of 32 words) |

Measured on a card (`gaudium --nic-selftest`, firmware as in this tree): a summary of 256 positions x 4 heads x
256 elements takes 7.3 ms with BF16 keys, 4.0 ms with one-byte keys and 3.3 ms with packed rows; one of 4096
positions 64 ms with one-byte keys and 52 ms with packed rows; the scores of 1024 summaries take 12 to 15 ms;
one probe on one hidden state of 5120 values takes 80 us.
