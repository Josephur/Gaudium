# Files of the flight recorder

`--flight-recorder` wrote the progress of each launch of the vendor's graph runtime to a file: which engine classes were
signalling, how far a launch had got, and the gaps between launches. No engine uses that runtime any more, and the option
is retired. [Rapid](rapid.md) measures the steps of a Direct engine.

`tools/flight_recorder.py` still reads the files that were written.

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
