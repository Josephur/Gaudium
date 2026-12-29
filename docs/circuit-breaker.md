# Circuit breaker (`--circuit-breaker`)

> **Not available now.** The breaker watched the decode loops of the graph engines, which are removed. No Direct
> engine lets it watch a request yet, so a start with `--circuit-breaker` or one of its settings is refused by
> name (issue #1120). The text below describes the detector as it was built. A server ends a reply that repeats
> itself without it: `--loop-guard`, `server.md` 7.9.

An opt-in watchdog, off by default. It ends a request whose model has gone wrong, with an error that says
why (`circuit breaker: ...`), instead of letting it stream garbage until its token budget runs out:

- **a repetition loop**: the reply repeats the same stretch of tokens over and over;
- **a NaN or an infinity** in the logits the host reads, or, with `--circuit-breaker-nic`, in the hidden state
  the head reads, scanned by a NIC core on every decode step.

```
gaudium --circuit-breaker --serve ...
gaudium --circuit-breaker --circuit-breaker-snapshot /var/log/gaudium-breaker.jsonl --serve ...
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --circuit-breaker --circuit-breaker-nic --serve ...
```

| Option | Meaning |
|---|---|
| `--circuit-breaker` | turn the breaker on |
| `--circuit-breaker-nic` | also scan every decode step's last-layer output on NIC core ARC 68 (needs `--nic-firmware`, `docs/nic-cores.md`) |
| `--circuit-breaker-repeat <N>` | periods a loop repeats before it trips (default 8; 0 = no loop detection) |
| `--circuit-breaker-span <N>` | tokens a loop spans at least before it trips (default 128) |
| `--circuit-breaker-nudges <N>` | nudges a loop gets before the request ends (default 0; see below) |
| `--circuit-breaker-snapshot <file>` | append one JSON line per trip or nudge |

All are taken before the mode, like `--nic-firmware`. The knobs need `--circuit-breaker`.

## Without nudges it only watches

A breaker without nudges changes nothing about a request it does not end: the request takes the same decode
loop it would take without the breaker (the pipelined greedy loop, speculative decoding, the plain loop), and
its tokens are those of the same build without the breaker. The verified rule `cb_fast_paths_kept` says so. A
request it ends stops as a cancelled request does: after its last synced launch, with nothing left queued on
the card. Measured cost: see the pull request that added it (card numbers with their configuration).

## Repetition loops

The detector runs on the host, on every reply token of every decode loop. For each token it looks up the
n-gram of the last 8 tokens among those of the last 256 positions; the distance to its last occurrence is the
period at which the reply repeats itself there. A loop trips when the same period has held for at least
`--circuit-breaker-repeat` periods and at least `--circuit-breaker-span` tokens (`cb_loop_need`,
`cb_loop_step`). So a reply that copies a passage once, repeats a table rule or a line of code a few times, is
left alone, while a phrase repeated for ever trips after about 8 repeats and 128 tokens.

A reply that is asked to repeat something many times (a list of 200 identical lines, a long run of the same
character) looks like a loop and is ended. Raise `--circuit-breaker-span` or set `--circuit-breaker-repeat 0`
for such work.

The server has a second, default-on protection that needs no flag: its repetition guard (`--loop-guard`,
`server.md` 7.9) watches every reply of every engine, method and lane for an exact loop of up to 2048 tokens
and ends the reply as one that reached its token limit. The breaker's loop detector trips much earlier (128
tokens against 2048) and can nudge the sampler; a request the breaker ends is an error.

## NaN and infinity

- **Logits the host reads.** A step whose token the host picks (sampled on the host, a penalised request) has
  its logits row on the host already; the breaker checks every element before the token is taken
  (`cb_logit_ok`), and a NaN or an infinity ends the request at once.
- **On a NIC core (`--circuit-breaker-nic`).** The default decode loops pick their tokens on the card and the
  host never sees the logits. With the flag, the engine reports each decode step to a thread that asks NIC core
  ARC 68 to scan the step's rows of the last layer's output for NaNs and infinities. That is the hidden state
  the head reads: a NaN or an infinity that any layer makes ends up in it. The core reads the rows through its
  own address window, as the mind reader's core reads its rows (`docs/nic-cores.md`); the buffers are the
  step's own, given three more copies that the steps write in turn, so a core has time to read one before it is
  written again. The decode loop never waits for the core. An answer counts only when the core read the buffer
  as the step wrote it (`nc_fresh`, `cb_scan_event`); when the core falls behind, the steps in between are
  skipped, and the end-of-request log line says how many. A core request names at most 32 rows, each fewer
  than 64 rows from the address it is given, so the engine splits a lane's rows over as many requests as it
  needs, each from that lane's own place in the step's buffer: every accepted row of every lane of a batched
  step is scanned, however many lanes and drafts the step holds. (A row that would cross the end of the core's
  256 MiB window cannot be read; the end-of-request log line counts such rows.)

  What this does not see: a fault inside the head alone (a finite hidden state giving a non-finite logit).
  Scanning the logits rows instead would see it, but a logits row of the served models holds 248,320 values
  (about 3 ms of a core's time per row, against about 0.06 ms for a hidden-state row) and their extra buffers
  would take about 60 MiB of device memory with speculative decoding.

  A NaN found this way ends the request at the next token: the tokens of the step or two before the core's
  answer came are already out. A NaN in the last step or two of a reply may be found after the reply ended
  and is then only logged.

## Nudges change tokens

With `--circuit-breaker-nudges N` (N > 0) a loop first gets up to N nudges: after nudge n the following steps
are sampled on the host with the temperature raised by 0.25 n (at most 2), and a penalised request also gets
its repetition penalty raised by 0.15 n. A nudged reply is not token-identical to anything; nudges are off by
default and stay opt-in. A nudge needs the plain decode loop, so a breaker with nudges keeps its requests off
the pipelined greedy loop and speculative decoding, and says so in the start log. With the on-card sampler a
nudge cannot change the sampling and only delays the end.

## Where it watches

The Qwen3, Qwen4-MoE, Gemma 4 and Inkling 2 engines: one request at a time (the `--generate` modes and a
server with one lane) and the requests of their lanes (`--parallel` above 1), each with a breaker of its own.
Other engines would say at load that their requests are not watched (none today). Gemma 4 picks a lane's
tokens on the card, so in a lane its breaker has the loop detector and the NIC scan (and the host's read of
the prompt's last row when the host samples it). On Qwen4-MoE the NIC scan reads the residual of the last
layer (`L39_R_out` of the 35B-A3B, all four hyper-connection streams). In a lane the loop detector sees every token handed over, the
host checks the logits rows it reads (a host-picked lane), and the NIC scan reads the lane's own rows of each
batched step. A lane's batched steps keep their sampling as the request set it: a nudge does not change it
there and only delays the end, as with the on-card sampler. The NIC scan follows the loops the NIC-core features follow
(`docs/context-radar.md`, "Where it runs" and "Lanes"); a model it cannot follow is refused, or, on a server
of several models, loaded without it (`/props` says why).

A request the breaker watches that fails anywhere after it starts (its prompt's prefill, a lane that cannot
be set up, a step that fails) is recorded as a fault and ends the request's readouts. A request refused before
it starts (admission: a prompt over the context, a full server, a bad field) is not a breaker event: it never
had a breaker, and the refusal is the request's error.

## Snapshots

`--circuit-breaker-snapshot <file>` appends one JSON line per trip or nudge:
`{"seq", "tokens", "ended", "nudges", "what", "recent_tokens"}` (`recent_tokens`: the last 8 tokens).

## Test hook

`GAUDIUM_CIRCUIT_BREAKER_TEST_NAN=<n>` plants a NaN in decode step `n` of every request: in the logits row the
host reads, and with `--circuit-breaker-nic` in the row the NIC core scans for that step (a buffer nothing
reads after its step, so the tokens do not change). The request must end with `circuit breaker: ... NaN ...`.

## What is verified

`verified/circuit_breaker.bend`:

- `cb_classify_bf16`, `cb_logit_ok`: exponent field 255 is an infinity (zero mantissa) or a NaN; every other
  value is finite (`cb_nan_refused`, `cb_inf_refused`, `cb_finite_accepted`).
- `cb_loop_step`: a tripped detector stays tripped; threshold 0 never trips; a changed period starts a new
  streak; no trip before the threshold; `cb_loop_rearm` gives a fresh detector after a nudge.
- `cb_loop_need`: with no cycles asked for the detector never trips; otherwise a loop trips only after the asked
  periods and the asked span, and the threshold is never above the two together.
- `cb_guard_step`: the end is final; a NaN / infinity or a fault ends the request whatever the nudges; nudges
  never exceed the budget; a loop with budget left is nudged, without it ends the request.
- `cb_scan_event`: a stale or clean answer of the NIC core leaves the guard as it was; a fresh one that found a
  non-finite value ends the request.
- `cb_fast_paths_kept`: a breaker without nudges never takes a request off its decode loop.
- `cb_ring_slot`: the snapshot ring's slot stays inside the ring and wraps.

Not verified, tested instead: the n-gram hashing and the search for the period (host code), the firmware's
scan (`firmware/nic-core/check/scenario_watchdog.txt` under two emulators, `--nic-selftest` on the card), the
nudge's sampling parameters, threads.
