# Flight recorder (`--flight-recorder`)

> **Not available now (#1133).** The host recorder read the counters of the graph engines' launches,
> which are removed. Direct `--serve`, `serve`, `--generate`, `run`, `--embed`, `embed`, `--fp8-calibrate`,
> `--kv-calibrate` and `--vision-suite` starts (one model or several) refuse `--flight-recorder`
> (and `--flight-recorder-sleep-us` / `--flight-recorder-mib`) by name before opening the card.
> `--flight-recorder-nic` is also refused ([#1127](https://github.com/Josephur/Gaudium/issues/1127)).
> `tools/flight_recorder.py` still reads old files. [Rapid](rapid.md) measures the steps of a Direct
> engine. The text below describes the recorder as it was built.

An opt-in diagnostic for legacy Synapse device sessions that records the card's progress **inside** each launch: which engine
classes are signalling, how far a launch has got, and the gaps between launches. It is off by
default and is meant for diagnosis, not for serving: where a decode step's time goes per layer
group without a profiling build, a census of every launch (the short ones included), and, after a
hang or a kill, where the card was.

```
gaudium --flight-recorder /path/fr.bin --generate ...
gaudium --no-comm-layer --flight-recorder /path/fr.bin --serve ...
python3 tools/flight_recorder.py /path/fr.bin --profile
```

The options come first, before the mode, in any order with `--no-comm-layer`:

| Option | Meaning |
| :--- | :--- |
| `--flight-recorder <file>` | Turn the recorder on and write to `<file>` (created or truncated). |
| `--flight-recorder-sleep-us <N>` | Sleep between polling passes, microseconds (default 200; 0 = no pause, one host core busy). |
| `--flight-recorder-mib <N>` | Size of the record ring in MiB (default 256, 16 bytes per record). The whole file is reserved on disk at the start; when it does not fit, the recorder stays off and the engine runs on. |

## What it does

While the card is open, one engine thread (`gdm-flightrec`):

- maps the compute sync manager's object block a second time, **read-only**, through the same
  driver call the runtime uses for its own mapping. It never writes to the device and makes no
  runtime call;
- polls the objects of the runtime's compute pools: the 16 signal sets (one per launch in
  flight; inside a set each engine has its own counter: slots 0-15 MME, 16-79 TPC, 80-95 EDMA),
  the completion-queue slots and the long launch counters. An object that changed is read on
  every pass for the next 100 ms; of the rest, 24 are read per pass in turn;
- writes every change of a value as a 16-byte record into a ring in `<file>`, a file-backed shared
  mapping: the record is in the file as soon as it is written, so it survives a kill, a crash or
  a hang of the process;
- sleeps between passes, so it does not hold a host core.

It starts when the device is opened and is stopped and joined when the device is closed, after
the streams are drained and before any device memory is freed or the device released. A process
that opens the device more than once (a server that parks and loads again, or switches models)
keeps one file: each later session continues the same ring and clock, and starts with a session
mark. `--vision-suite` passes the recorder on to each row's process, which writes
`flight-recorder.bin` in its row directory. The start log names the file; each stop line gives the record count and the session's
thread CPU time.

What it cannot see: anything finer than one polling pass (a few hundred microseconds with the
default sleep; a launch shorter than that may be missed or seen only in part), and anything the
runtime's counters do not count. Whole-step device time is better taken from the engine's own
step timing.

## The file

Little-endian. A 4096-byte header, then a ring of records. The n-th record written is in ring
slot `n % capacity`; the header's `count` is how many were written, so the ring holds the last
`min(count, capacity)` records and the oldest are overwritten.

Header (offsets in bytes):

| Offset | Field | Meaning |
| ---: | :--- | :--- |
| 0 | `magic` | `GDMFLREC` |
| 8 | `version`, `header_bytes`, `record_bytes` | 1, 4096, 16 |
| 20 | `state` | 1 starting, 2 polling, 3 stopped in order, 4 gave up (`note` says why) |
| 24 | `capacity`, `count` | records the ring holds; records written so far |
| 40 | `t0_unix_ns` | wall-clock time of the start; every other time is nanoseconds after it |
| 48 | `t_heartbeat_ns` | refreshed about every millisecond while polling |
| 56 | `t_end_ns` | 0 until the recorder stopped in order |
| 64 | `passes`, `reads`, `cpu_ns`, `max_read_ns` | totals over all sessions; the thread's CPU time; the longest reading part of a pass |
| 96 | `pid`, `session`, `sleep_us`, `hot_ms`, `cold_quota`, `objects` | 32-bit each; `session` is the current or last device session (0 first) |
| 120 | `block_addr`, `block_bytes`, `sync_manager` | the device block mapped |
| 136 | `note` | 256 bytes, NUL-terminated text |

A record is `t_ns: u64, sm: u16, obj: u16, val: u32`. The low byte of `sm` is the sync manager;
its upper bits give the kind: `0x0000` a change (`val` is the object's new raw value; the count
is bits 14:0), `0x8000` a non-zero value seen at the start, `0x4000` a mark (about every 10 ms;
`obj` 0 = passes in the window, 1 = longest reading pass in ns, 2 = objects hot, 3 = time spent
reading in ns; and `obj` 4 once at the start of every device session, `val` = the session number).

**Stopped in order or not.** `state` 3 with a non-zero `t_end_ns` means the device was closed
normally. `state` 2 with `t_end_ns` 0 after the process is gone means it was killed or crashed
(or exited without closing the device). While the process still runs, a heartbeat that keeps
moving with counters that no longer change means the card stopped making progress; the last
launch in the file then shows how far it got.

## Reading it

`tools/flight_recorder.py <file>` (Python standard library only) prints:

- the header: stopped in order or not, run time, polling rate, the thread's CPU use;
- a launch census: each launch's signal set, start, how long its counters moved, the gap to the
  launch before, and the final count per engine class;
- launch shapes: launches with the same final counts (a decode step of one verify width, a
  prefill chunk) with their median device time and gap;
- with `--profile`, for the two most common shapes, the time each sixteenth of a launch's MME
  signals takes. The MME counter is a progress bar through the layers, so this is a per-layer-group
  timeline of the step (for a 64-layer model one sixteenth is four layers); and when the TPC and
  EDMA counters move;
- the last launch seen, and whether it completed.

The file can be read while the engine still writes it: a copy that the writer overtook is read again, and records overwritten during the copy are left out. A launch is split from the next one on its set when the counters are seen at zero, or when a counter is seen lower than before (the reset fell between two samples).

`--list N` prints the first N launches, `--from MS` skips the first MS milliseconds, `--csv out.csv`
writes every record as a row.

The slot numbers and pool ranges are the runtime's stock layout on Gaudi 2. A runtime update
could move them; the recorder then still reads only inside the block it mapped, but the analyser's
picture would be wrong until they are updated.

## The launch waterfall, and the recorder on a NIC core (`--flight-recorder-nic`)

The Web UI can draw one bar per launch the card ran: how long its counters rose, how long its reset took,
its highest MME / TPC / EDMA counts, and for the latest launch the time to every 64 MME signals (a
progress bar through the layers). `GET /gaudium/waterfall[?since=N]` serves the frames (the newest 256),
the event stream `/gaudium/events` sends new ones as `{"type":"waterfall",...}` events, and the card
dialog and the live readout draw them. Two sources fill it, both opt-in:

- **The host recorder** (`--flight-recorder <file>`, legacy Synapse device only, refused on Direct text starts: #1133): its thread already reads the first MME, TPC and EDMA
  counter of each of the 16 signal sets; every pass steps each set through the verified machine
  `fw_sm3_step` and frames a launch when it ends. Resolution is the recorder's pass time (about 0.2 ms with
  the default sleep).
- **A NIC core** (`--flight-recorder-nic`, needs `--nic-firmware`, `docs/nic-cores.md`, which no Direct start takes: #1127): the core with ARC
  number 47 reads the same 48 counters itself, a pass about every 3 us, runs the same machine in its
  firmware, and keeps one 32-word record per launch (its newest 128 in its own data memory). The engine
  asks for the new records every 5 ms; a record the core overwrote before the engine read it is counted as
  lost. The core only reads the counters (one uncached load in the whole image) and writes no sync object
  and no device memory; no host core is kept busy. When it records, the host's frames are left out.

```
gaudium --flight-recorder /var/tmp/fr.bin --serve ...      # the same waterfall from the host's reads
```

The machine keeps a launch's highest counts and takes the first counter that goes down as the start of
its reset: the scheduler zeroes a set's counters one after another, so a sample can land in the middle of
it. A frame whose counters were seen going to zero one after another is marked (amber in the Web UI); its
counts are the launch's, not the half-reset ones.

What is verified (`gaudium/decisions/src/flight_waterfall.rs`): the machine (`fw_sm3_step`: an active launch never
loses its highest counts, a counter that goes down starts the reset and commits nothing, the frame is
committed with the held counts once all three are back at zero, a clean zero commits at once) and the
ring's cursor (`fw_wf_pending`, `fw_wf_oldest`, `fw_wf_drain_next`: a reader never gets more than the ring
holds, never misses a frame it still holds, never moves backwards or past the newest frame). The firmware
runs the same machine in C: `firmware/nic-core/check/scenario_recorder.txt` checks it under two
emulators, and the engine's twin runs that scenario through the verified `fw_sm3_step`
(`nic::twin`). Times are the core's clock (976 MHz) or the host's, and are only reported. The core's
32-bit timer wraps about every 4.4 s: a frame's later times are counted from its own start, so they
stay in order inside a launch (shorter than that), while the start times of two launches on either
side of a wrap are not comparable.
