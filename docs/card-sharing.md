# Card sharing: one Gaudi 2, a server and several agents

One HL-225 is shared by the chat server and by four or five agents that test engine builds on
it. This document is the protocol they all obey and the list of failures it is built to
survive. The server's side of it is opt-in (`--card-queue`, below); the queue itself is a site
tool outside this repository, and the server talks to it only through the contract in section 4.

## 1. What the protocol rests on

| Fact | Evidence |
|---|---|
| The driver keeps one compute context per device. A second open of the compute node while one is active is refused (`EBUSY`, "another user is working on it"), and an open while the last context is still being released (its device memory scrubbed) is refused with `EAGAIN`. When a context closes with engines still busy, the driver may reset the device. | Driver source, `hl_device_open`, `hl_device_release`, `hpriv_release` (tier B). |
| Two programs on the card at once still go wrong in practice: a second Synapse program started beside a running one has crashed both, and a process that exits with launches queued can fault the device MMU and reset the card. | Measured on this card (AGENTS.md section 8). |
| The control node (`/dev/accel/accel_controlD<N>`) answers the information ioctl `HL_INFO_OPEN_STATS` without opening a compute context: `is_compute_ctx_active`, `compute_ctx_in_release`, an ever-growing `open_counter` and the length of the last open. The control node accepts every information opcode except the event-fd ones. | Driver source, `hl_info_ioctl_control` and `open_stats_info`; user library `hlthunk_get_open_stats` (tier B); the counters' introduction on the kernel mailing list (web). Measured: an unprivileged process outside the SDK container reads it while the card is idle, and it agrees with the server's state. |
| A process's open file descriptors are visible only inside its own PID namespace and, for another user's process, only to root. A scan of `/proc/*/fd` from the host as an ordinary user does not see a container process that holds the device. | Linux `proc(5)`; the reason the queue's old device check could miss a holder. |
| A release followed by a re-acquire costs the server one engine start: 25 to 32 s with the recipe cache warm and the checkpoint in the page cache (the start log's `ready (... s init)`), minutes from a cold page cache. | Measured on this card (server start logs). |

So "nobody holds the lock" never proves "nobody holds the device". The control node does, from
any namespace, and the protocol asks it before every grant and before every release.

## 2. Participants

- **The queue**: a directory shared by every place that runs card work (the host and the SDK
  container) holding one `holder` record, one ticket file per waiter in `queue/`, the run order
  in `order`, an audit `log`, and a lock file that every state change takes (`flock`).
- **Jobs**: short-lived. A job runs one command under the queue's `run` wrapper, which waits for
  the grant, renews the lease while the command runs, and releases when it has ended.
- **The server**: long-lived, and on the card only while it serves. With `--card-queue` it is
  an ordinary queue member that joins and leaves the queue many times a day.

## 3. The rules

**P1. Only a granted holder opens the device.** The queue grants under its lock, to the first
ticket of the run order, only when there is no holder and the control node shows no compute
context and none in release. A job or a server that has not been granted never opens the
compute node; the server also asks the control node itself just before it opens the device,
and waits (then refuses with the reason) rather than opening beside a context.

**P2. Release only once the device is closed.** A holder releases the queue only after its own
device handle is closed and the control node shows no compute context. A holder whose device is
still held after its job ended (a process left behind, a hang in the kernel) is marked STUCK:
its lease never expires, new grants are refused, nothing is signalled, and a person decides.

**P3. Leases end, but never onto a busy card.** A holder renews its lease; each renewal also
writes a heartbeat. An expired lease, or a holder whose process is provably gone (dead in a
namespace that can see it, or a heartbeat older than three renewal periods), is reaped only
when the control node shows the device free. An expired lease over a busy device is reported,
never broken. A renewal loop renews only while the process it renews for is alive.

**P4. Waiters that are gone leave the queue.** A waiter touches its ticket on every poll. A
ticket whose heartbeat is older than the stale limit and whose waiter is not alive (or cannot be
seen and has gone quiet) is dropped by the next queue decision, with a log line. A live waiter
whose ticket was dropped writes it again under its original enqueue time, so a wrong drop costs
it nothing. A waiter whose caller (the `run` wrapper, the server) is gone leaves the queue
instead of taking the card for nobody. Tickets record the waiter's process start time next to its PID, so a reused PID is
not mistaken for the waiter.

**P5. The server is an ordinary member.** To open the device the server queues: its waiter is a
child process that the kernel stops when the server dies (parent-death signal) and that the
server stops with TERM when no request needs the card any more. The server never writes the
holder record or the queue log itself; the queue does, at the grant.

An engine started inside a card job (`gaudi-card run`, which exports `GAUDI_CARD_OWNER` and the
live directory) never creates, removes or takes the holder record either, and writes no lock log
line. A record is the engine's own only when it was read cleanly and names the owner the
process was given in `GAUDI_CARD_OWNER` (`live_holder_mine`: a record that cannot be read, or a
process given no owner, owns none). The live reporter rewrites only the record's `note` and
`progress` lines (what the dashboard shows), under the tool's meta lock, and only while the record
is its own and not STUCK (`live_holder_may_note`). The engine opens the device only while there is
no record, or the record is its own and not STUCK (`live_lock_may_open`). It finds the lock
directory from `GAUDI_CARDLOCK_DIR`, else from the live directory it is given, even when the job copy is disabled
(`GAUDI_LIVE=0` or a missing directory). Disabling the job copy leaves this check in place.

**P6. The server yields, the queue never takes.** Nothing is ever taken from a holder. The
server gives the card back by its own rules, which are a verified state machine
(`gaudium/decisions/src/card_share.rs`):

- never while a request runs or a model loads;
- with a job waiting, after `--idle-yield` seconds without a request; once the oldest waiting job
  has waited `--card-fair-wait` seconds, at the next pause of `--card-fair-pause` seconds;
- once it has waited `--card-fair-max-wait` seconds (off by default), between two requests, whatever the
  pause: no request starts any more (lane sessions admit no more either), the card goes back as soon as
  the running ones end, and the chats that waited queue for the card again behind that job. The chat user
  pays one reload (about 30 s for the 27B, section 8) plus the job's time, each time the rule acts;
- with nobody waiting, after `--idle-release` seconds (0: keep the card);
- `hold` (from the engine endpoint) beats every idle rule; an explicit park does not;
- every release ends with P2;
- the job that is next in line when a yielding holder gives the card back gets the next grant, also
  before a chat that arrives in between: the queue keeps its place for a minute.

**P7. Re-acquire queues, in the user lane.** A request that arrives while the server is not on
the card queues for it. A chat is the owner asking, so its ticket goes in the user lane: it
sorts before every other ticket (but not before a job the card was just yielded to, P6) and
never interrupts the holder. While it waits, the request
and the Web UI are told "waiting for the card, position N, about T s"; T is the holder's
expected remaining time plus the expected time of every job ahead (from those owners' past
jobs, else their leases) plus the server's own start time, and says which of the two it is.

**P8. Order.** User lane first, then the express lane (short jobs with a hard cap, a shared time
budget between two normal jobs), then normal jobs, which take turns across agents (the part
of the owner name before `/`): an agent's turn counts from its last grant or from when its oldest
waiting job was queued, whichever is later, and the longest ago goes first, so a waiting agent's
turn never moves and nobody starves. Jobs go back to back when their configuration matches the
previous job exactly (within limits). Ticket names are compared bytewise in every locale.

**P9. Accounting.** Every grant and release is logged with owner, lane, time waited, time held
and the device opens made during the hold (the change of `open_counter`). A change of
`open_counter` while nobody holds the lock is logged as an unlocked open. A per-agent summary
(card time, jobs, waiting, express use, unlocked opens) is available from the queue.

## 4. The contract between the server and the queue

The server uses five commands of the queue tool and reads the files below. Nothing else is assumed.
Every call gets `GAUDI_CARDLOCK_DIR`, the state directory the server reads.

| Use | Command or file | Meaning |
|---|---|---|
| Ask | `<tool> version` | `<name> <number> ...`, read once at the start. 2 or later: a holder that yields (below) may renew past the short lanes' total, so chats use the user lane; an older tool gets them in the normal lane. |
| Join | `<tool> lock --owner O --lease M --note TEXT [--priority \| --express]` with `GAUDI_CARD_BEAT=1` (the grant is the first heartbeat) and, in the user lane, `GAUDI_CARD_YIELDS=1` (this holder gives the card back by itself) | Blocks until granted (exit 0) and writes the holder record with the caller's parent PID, which is the server. Exit 9: the card is STUCK. Other non-zero: refused. TERM leaves the queue; from the moment the holder record is written TERM is ignored and the exit is 0. |
| Renew | `<tool> renew --owner O --lease M` with `GAUDI_CARD_BEAT=1` | Extends the lease and writes the heartbeat, every 30 s while the server holds the lock. |
| Leave | `<tool> unlock --owner O` | Releases; called only after P2 holds. A failed `unlock` with the server still listed as the holder keeps the lock, and the release is tried again. |
| Look | `holder`, `queue/*`, `order`, `acct` | `key=value` lines: owner, pid, lane, note, `since`, `lease_until`, `enqueued`, `lease`, `stuck`, `yields`; `acct` has one line per past hold. Read-only; used for the waiting position and estimate, for "a job is waiting", and to see whether this server is the listed holder. Which ticket files count: below. |

A waiter makes its ticket file before it writes it, a long ticket in more than one piece, and writes it again in place
if it was dropped. The note and the group are free text and may have several lines, some of which can look like fields.
The server supports the tickets that the queue tool has written since its first version:

- **Lines, in this order:** `owner`, `note`, `where`, `pidns` (newer tools), `pid`, `lease`, `lane`, `enqueued`, `group`
  (not in the oldest tools). From version 2 on `wpid`, `wpid_start` and `hb` follow.
- **File name:** `<enqueued>.<waiter>.<number>`, with `0.` before that in the express lane and `0.0.` in the user lane,
  and `0.<enqueued>.<waiter>.r<number>` for an express ticket that is back in its line. An express ticket parked behind
  another has that one's name and `.x<waiter>`. A file with any other name is not a ticket.

When a ticket counts:

- **Version 2 or later:** once its `wpid` line, the waiter's own process number, is written whole with the number in the
  file's name. Everything is read from above that line.
- **An older tool** has no such line: once `where` to `enqueued` are written with the time in the file's name. A parked
  one counts as it is, because that tool only renames a ticket it has written.

`where` to `group` are read only where they stand directly behind each other, so loose lines in a note or a group are
never taken for them. The format has no escapes: a whole copy of these lines, with the same time where the file's name
has one, can't be told from the ticket's own. Such a ticket counts as a waiter. What the copies say differently is not
known: without a process number it is no ticket of this server, without a time it counts as just queued. It then gets
the card after `--idle-yield` like any other, but not earlier for having waited. The server writes a fixed one-line
note. If its inherited group contains a complete copy with a different process number, the server cannot tell which
ticket is its own and reports its queue position as unknown.

A whole file is also the beginning of a longer one whose note goes on with the same lines. From version 2 on this is
excluded because the note and the group are given before the waiter has its process number. A caller that puts that
number into its note on purpose, or with an older tool a copy with its own time to the second, can have its ticket
counted while the file is still being written.

The server asks for the tool's version once, at its start. Restart it when the tool changes, once the old waiters have
left the queue. A server that still takes the tool for an older one reads the new tickets by the older rule. After a
restart under version 2, waiters of the older tool that are still in the queue do not count, because their tickets can't
be told from unfinished ones. They keep their place and get the card when it is released for another reason.

A lock the queue no longer lists as the server's (broken from outside, seen after a failed
renewal or just before a load) is lost: the engine is released as soon as no request runs, and
nothing is loaded on it. The release is then complete whatever the next job has on the device,
and `unlock` is called only onto a free device.

A server that is parked, or stops, loads nothing more: it leaves the queue, and a grant it has not
started to load on goes back at once.

## 5. Threats

| # | Threat | What happened before | Answer | Checked by |
|---|---|---|---|---|
| T1 | A job crashes or exits non-zero | `run` released once no process it could see held the device. | P2 with the control node: released only once the device is free, whoever looks. | queue tests |
| T2 | The job's `run` wrapper gets SIGKILL | Its renewal loop kept the lease alive with nobody behind it. | P3: the loop renews only while the wrapper lives; the heartbeat goes stale; reaped once the device is free. | queue tests, stress harness |
| T3 | A waiter gets SIGKILL | Its ticket stayed first and the queue stalled. | P4. | queue tests, stress harness |
| T4 | The server gets SIGKILL while it holds the card | The holder record it had written itself stayed for its 30-minute lease; the kernel closed the device. Cleared by hand twice (a crash, a restart) in the week before this protocol. | P3: dead or quiet holder, device free, reaped. If launches were queued the card may reset: the device status is checked before the next grant. | stress harness |
| T5 | The server gets SIGKILL while it waits | A waiter whose parent died kept waiting and later took the card with no process behind it (seen with a killed wrapper). | P5: the parent-death signal stops the waiter, which removes its ticket; P4 covers a waiter that cannot. | stress harness |
| T6 | A hang in a host-memory pin (uninterruptible) | The job's wrapper gave up and the lock went FREE for 50 minutes while the engine still held the device. | P1 and P2 through the control node: no grant while a compute context exists, from any namespace; STUCK names it. | queue tests (a held fake device), card run |
| T7 | A lease expires while its holder still works | The next waiter could break it and start on top. | P3: an expired lease over a busy device is never broken. | queue tests |
| T8 | The SDK container restarts | Container processes die (their device handles close); their holder and tickets stay; PIDs are reused in the new namespace. | P3 and P4 through heartbeats and process start times, never PIDs alone. | queue tests (PID reuse) |
| T9 | Two waiters enqueue in the same second from places with different locales | Each sorted the queue its own way and waited for the other. | P8: bytewise order everywhere. | queue tests |
| T10 | Two waiters race for a free card | | The queue lock serialises decisions; only the first ticket of the run order is granted. | queue tests, stress harness |
| T11 | The owner chats while an agent's job holds the card | The server did not queue: it could open the device beside the job, or the chat failed. | P7: user lane, next after the job, never interrupting it; position and estimate shown. | server tests, stress harness |
| T12 | An agent waits while the owner chats | | P6: the card is yielded at the first idle gap of `--idle-yield`, shorter once the agent has waited `--card-fair-wait`; between two requests once it has waited `--card-fair-max-wait`. | verified laws, stress harness, server tests |
| T13 | The owner's next message arrives just after a yield | The server got the card back before the waiting job had looked (first card run of this protocol). | P6: the job the card was yielded to still runs next. P7: the message is queued at once in the user lane; the conversation's rows come back from host memory when the host-RAM tier holds them. | queue tests, stress harness, card run |
| T14 | Every request waiting for the card is cancelled | | P5: the waiter leaves the queue. | verified laws, server tests |
| T15 | The grant arrives just after the last request was cancelled | | The server releases at once without opening the device. | verified laws |
| T16 | The server wrote the holder record while another job held the card | It overwrote that job's record. | P5: in queue mode the server never writes it. | server tests |
| T17 | A host-side wrapper of a container job is signalled | It could not see the container process holding the device and released. | P2 through the control node. | queue tests, card run |
| T18 | A manual `lock` holder forgets to unlock | | Its lease ends (P3), never onto a busy device. | queue tests |
| T19 | The device is in reset or not operational | | No grant while the control node cannot be asked or shows a context (P1); the reason is shown. | queue tests |
| T20 | Someone opens the device without the lock | Nothing noticed it. | P9: an unlocked open is logged. | queue tests |
| T21 | The queue's lock file is held by a hung command | Every decision waits on it (60 s limit, then the command fails with a message). | Unchanged; heartbeats are written before the lock is taken, so a long wait does not make live waiters look stale. | queue tests |
| T22 | A job runs several engines one after another | Each engine wrote the holder record as its own and removed it when it ended: the lock was released between two engines of one job, the next waiter was granted, and the job's next engine wrote itself in again over that holder (two processes on the card, kept apart only by the device open failing). | P5: an engine notes only its own record, never creates or removes one, and refuses to open the device while the record is not its own or is STUCK. | live reporter tests |

## 6. What is verified and what is not

The server's membership state machine and its idle rules are decision functions
(`gaudium/decisions/src/card_share.rs`): it opens the device only after a grant, leaves the queue
only after a confirmed release, never releases mid-request or mid-load, yields only to a waiter,
an explicit park or the long idle limit, lets `hold` win over idle rules, and leaves the queue
when nobody needs the card. The queue tool is a shell program with its own tests; the control
node query, the child process and the file formats are Rust with Rust tests.
`tools/card_share_stress.py` runs the real queue tool, a real server with a stand-in engine, and
five agents whose jobs crash and are killed against one fake device, and checks that nothing ever
overlaps and nothing stands still.

## 7. Known limits

- Nothing is ever taken from a holder, so a job that holds the card keeps a chat waiting until it
  ends. Under unbroken traffic a server yields only with `--card-fair-max-wait` set; without it, a
  server whose chats never leave a pause of `--card-fair-pause` keeps the card for as long as they last.
- The owner name is the queue's only credential: a program that uses another's name can renew or
  release that lock.
- A program that opens the device without the lock is noticed (P9), not stopped.
- While the control node cannot be read (a reset, a driver reload) nothing is granted; an expired
  lease may then still be broken.

## 8. Measured

Two card runs of the whole protocol (a server with `--card-queue` and version 2 of the queue tool on a
scratch queue directory, inside one ordinary job of the site's queue each; Qwen3.8 27B, FP8 weights, BF16
K/V cache, 262144 tokens of context, vision tower of 8192 patches, DSpine drafter; greedy chats of 64
tokens). The text after every re-acquire equals the first one's of its run.

| What | Time |
|---|---|
| Job ends to the server's grant (the waiter looks every 3 s; the device settles for up to 3 s) | 2.4 to 2.8 s |
| Grant to a loaded engine, 11 loads (three in a new server process) | 27.2 to 28.5 s (the first of all: 32.5 s) |
| of it: device open | 2.3 s |
| recipes, all from the cache | 2.0 to 2.4 s |
| plan, allocations, other | 1.1 to 1.5 s |
| trunk weights, 27.5 GiB | 11.9 to 12.3 s, of it 10.3 s reading files at 2.4 GiB/s |
| drafter and vision weights, their tables | 8.4 to 9.3 s |
| launch preparation | 1.2 to 1.3 s |
| Chat sent while a job runs: job's end to first token | 31 s |
| Chat sent in the same second as a yield to a 5 s job: send to first token (the job ran first) | 39 to 40 s |
| Job queued while chats keep coming every 3.5 s (`--card-fair-wait 25 --card-fair-pause 2`): its wait | 33 s |
| Release: engine dropped to lock given back (a stop by SIGTERM while held) | 1.2 s |
| Lock given back to the waiting job's start | 2.6 to 3.7 s |
| Compute context in release, as the control node shows it | 0.1 to 0.2 s |

What stays warm across a yield today: compiled recipes, packed FP8 codes and the weights' files on
disk, and the conversation's rows in host memory (the host-RAM tier). Nothing stays on the device,
whose context is closed. About 20 s of the 28 s move weights, two thirds of that at the speed of the
storage, so the part worth keeping warm is the packed weights in pinned host memory (about 32 GiB for
this model with its drafter). The server does not do that yet: it would take the memory of other jobs'
host-side work, so it needs its own plan and its own limit.

### Machine dashboard

An administrator can install a directory symlink at `/etc/gaudium-live` pointing to the shared
live directory, in each mount namespace used for device jobs. Device engines publish there even
if a wrapper drops all environment variables or sets `GAUDI_LIVE=0`. A distinct existing
`GAUDI_LIVE_DIR` receives a second copy unless disabled. Explicit reporters, off-card cache builds
and tests retain their own destinations. Only install the link where jobs consent to sharing
model names, progress and resource use. The link never supplies a card owner or a lock grant.

`phase` is the state of the moment a record was written, and a dashboard may look only every few
seconds. A short reply can start and end between two looks. `published` therefore names every phase
this process has put into the live directory, with the `ts`, `request_seq` and `gen_tokens` of its
newest record. A job that must show that its engine generated accepts a `decode` entry from a fresh
record of the same PID, written after the job started and with at least one generated token
(`tools/bench/live_phases.py`). It takes one more look after the last reply, before it stops the
engine. `published` is the history of the first destination, the machine's directory if there is one.
The copy in `GAUDI_LIVE_DIR` holds the same record, so it says nothing about writes of the copy.

For overlapping lanes, `lane_session: true` marks aggregate generation and decode rates since
the first admission. Each lane's first token counts in generation and is excluded from decode.
`requests_running` follows occupied slots. Context during decode is the longest active sequence.
Prompt progress covers overlapping prefills and TTFT is the latest lane's time to first token.
Embedding requests report input rows as prefill. They have no generation or draft acceptance.
