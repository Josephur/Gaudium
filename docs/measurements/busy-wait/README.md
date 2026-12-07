# Polling for the end of device work instead of sleeping (`--busy-wait`)

A wait for device work sleeps in the driver until the completion interrupt wakes the thread.
`--busy-wait <us>` makes every wait first poll the runtime's query call, which only reads the
completion counter the driver maps into the process, for up to `<us>` microseconds. The blocking
wait is then called as before and decides the wait's status.

**Polling buys 0.4 to 1.3 % more tokens per second on Qwen4-35B-A3B, 0.3 % on the plain `K = 0`
loop of Qwen3.8-27B, and nothing on its enqueue-ahead and speculative loops. It costs one host
core at 100 %, and it only pays with the runtime's own error log turned down: as the runtime ships,
every poll that finds the work unfinished writes two error lines to that log, and decode gets
0.1 to 1.2 % slower instead.** Tokens are the same in every arm.

The option stays opt-in and off by default. It is not worth a default: the wake-up it removes is
10 to 40 microseconds per wait, and the device's idle time between two steps is the launch call
(0.5 to 0.6 ms of host work per step), which polling does not shorten.

## Decode speed

256 generated tokens after a 32 to 43-token prompt, medians of three timed rounds after one
warm-up, client tok/s (the sum over the streams). Every busy-wait arm used a budget of 50,000
microseconds, longer than a step, so at most 4 waits of a run went on to sleep. The time to
the first token is the same in both arms of every pair (within 0.3 ms).

With the runtime's log turned down in both arms (`LOG_LEVEL_SYN_API=5 LOG_LEVEL_SYN_STREAM=5`):

| Model | Decode path | Streams | Sampling | Blocking wait | Busy wait | Change | Host cores, blocking | Host cores, busy wait |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | `K = 0`, routed MoE | 1 | greedy | 147.47 | 148.02 | **+0.4 %** | 0.10 | 1.00 |
| Qwen4-35B-A3B | `K = 0`, routed MoE | 1 | sampled | 132.86 | 134.61 | **+1.3 %** | 0.10 | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes | 1 | greedy | 148.94 | 149.78 | **+0.6 %** | 0.06 | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes (a sampled request runs `K = 0`) | 1 | sampled | 146.48 | 147.19 | **+0.5 %** | 0.06 | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes | 2 | greedy | 235.16 | 236.77 | **+0.7 %** | 0.06 | 1.00 |
| Qwen3.8-27B | plain `K = 0` loop | 1 | greedy | 66.18 | 66.41 | +0.3 % | 0.04 | 1.00 |
| Qwen3.8-27B | plain `K = 0` loop | 1 | sampled | 65.47 | 65.69 | +0.3 % | 0.04 | 1.00 |
| Qwen3.8-27B | enqueue-ahead `K = 0` (default) | 1 | greedy | 67.70 | 67.69 | 0.0 % | 0.04 | 1.00 |
| Qwen3.8-27B | enqueue-ahead `K = 0` (default) | 1 | sampled | 66.58 | 66.62 | +0.1 % | 0.04 | 1.00 |
| Qwen3.8-27B | DSpine, 1 lane | 1 | greedy | 107.77 | 107.77 | 0.0 % | 0.04 | 1.00 |
| Qwen3.8-27B | DSpine, 1 lane | 1 | sampled | 100.77 | 100.78 | 0.0 % | 0.04 | 1.00 |

The Qwen4 `K = 0` pair ran twice, in two jobs: +0.44 % and +1.35 % the first time, +0.37 % and
+1.31 % the second. The blocking arm of one configuration repeats within 0.1 % from job to job
(66.07 to 66.18 and 65.47 to 65.48 on the plain Qwen3.8-27B loop, 147.38 to 147.50 and 132.80 to
132.90 on Qwen4 `K = 0`), so a change of 0.3 % is above the noise and a change of 0.1 % is not.

Per token the option saves 0.05 ms on the plain Qwen3.8-27B loop (15.109 to 15.058 ms a step),
0.025 ms on greedy Qwen4 `K = 0` and 0.10 ms on sampled Qwen4 `K = 0`. A plain step has 3.5 waits
and a Qwen4 `K = 0` token 2.5, so a wake-up costs about 10 to 40 microseconds.

With the runtime's log as it ships:

| Model | Decode path | Streams | Sampling | Blocking wait | Busy wait | Change | Host cores, busy wait |
|---|---|---:|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | `K = 0`, routed MoE | 1 | greedy | 147.50 | 146.07 | −1.0 % | 1.00 |
| Qwen4-35B-A3B | `K = 0`, routed MoE | 1 | sampled | 132.90 | 133.16 | +0.2 % | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes | 1 | greedy | 148.89 | 147.93 | −0.6 % | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes (a sampled request runs `K = 0`) | 1 | sampled | 146.61 | 145.32 | −0.9 % | 1.00 |
| Qwen4-35B-A3B | DFlash2, 2 lanes | 2 | greedy | 235.18 | 234.48 | −0.3 % | 1.00 |
| Qwen3.8-27B | plain `K = 0` loop | 1 | greedy | 66.16 | 65.82 | −0.5 % | 1.00 |
| Qwen3.8-27B | plain `K = 0` loop | 1 | sampled | 65.48 | 64.72 | −1.2 % | 1.00 |
| Qwen3.8-27B | enqueue-ahead `K = 0` (default) | 1 | greedy | 67.70 | 67.64 | −0.1 % | 1.00 |
| Qwen3.8-27B | enqueue-ahead `K = 0` (default) | 1 | sampled | 66.57 | 66.45 | −0.2 % | 1.00 |
| Qwen3.8-27B | DSpine, 1 lane | 1 | greedy | 107.77 | 107.70 | −0.1 % | 1.00 |
| Qwen3.8-27B | DSpine, 1 lane | 1 | sampled | 100.78 | 100.69 | −0.1 % | 1.00 |
| Qwen3.8-27B | DSpine, 2 lanes | 1 | greedy | 107.27 | 107.28 | 0.0 % | 0.99 |
| Qwen3.8-27B | DSpine, 2 lanes | 2 | greedy | 203.45 | 203.62 | +0.1 % | 1.00 |
| Qwen3.8-27B | DSpine, 2 lanes | 2 | sampled | 174.34 | 174.34 | 0.0 % | 1.00 |
| Gemma 4 31B | `K = 0` | 1 | greedy | 52.28 | 52.09 | −0.4 % | 1.00 |
| Inkling 2 Mini | `K = 0`, routed MoE | 1 | greedy | 88.54 | 87.75 | −0.9 % | 0.91 |
| Qwen3.8-27B | plain `K = 0` loop, budget 2,000 us | 1 | greedy | 66.07 | 66.14 | +0.1 % | 0.18 |
| Qwen3.8-27B | plain `K = 0` loop, budget 2,000 us | 1 | sampled | 65.48 | 65.36 | −0.2 % | 0.18 |

The last two rows use a budget shorter than a step: the short waits of a step end in the spin,
the wait for the step itself spins for 2 ms and then sleeps (2,087 of 7,157 waits slept). It
changes nothing.

## What a poll costs

The server's system calls during three seconds of decode on the plain Qwen3.8-27B loop (`strace
-f -c`, a run of its own whose timing is not used):

| | Blocking wait | Busy wait, runtime log as it ships |
|---|---:|---:|
| `ioctl` calls (the driver's wait, `DRM_IOCTL_HL_WAIT_CS`) | 595 (three per step) | 2 |
| `write` calls | 42 | 137,545 |

- **The query call makes no system call.** With the mode on, the waiting thread stays out of the
  driver: the polls do not enter it, and the blocking wait that follows a finished spin returns
  in 0.7 to 1.4 microseconds. With the log turned down the server's system time is zero and a poll
  takes 0.5 microseconds (56.6 million polls in 30 s).
- **The runtime logs every poll that finds the work unfinished.** Each one writes two lines at
  error level to the runtime's log file (`synStreamQuery: SYN_API_CALL failed status: 22[synBusy]`
  from the component `SYN_API`, and `failed to query since query failed with status 22[synBusy]`
  from `SYN_STREAM`). A poll then takes 2.3 to 4.1 microseconds, 45 to 50 % of the spinning
  core's time is system time, and the log grows by about 60 MB a second. The file rotates at
  100 MB and one older copy is kept, so the disk is not filled, but the log of everything else is
  gone within about three seconds.
- **The log is what makes the mode lose.** The device's own view of the plain loop (flight
  recorder, 765 launches per row, runtime log as it ships):

  | Loop | Sampling | Wait | Gap between two launches, median | mean | longest | Launch call |
  |---|---|---|---:|---:|---:|---:|
  | plain | greedy | blocking | 0.437 ms | 0.473 ms | 0.67 ms | 591 us |
  | plain | greedy | busy | 0.443 ms | 0.555 ms | 21.46 ms | 513 us |
  | plain | sampled | blocking | 0.484 ms | 0.449 ms | 1.08 ms | 576 us |
  | plain | sampled | busy | 0.390 ms | 0.547 ms | 19.10 ms | 517 us |
  | enqueue-ahead | greedy | blocking | 0.122 ms | 0.165 ms | 0.74 ms | 595 us |
  | enqueue-ahead | greedy | busy | 0.157 ms | 0.180 ms | 7.56 ms | 541 us |

  The median gap does not move. With the mode on, 6 to 8 of the 765 gaps of the plain loop are
  5 ms or longer (none without it), up to 21 ms: about as many as the times the log file reached
  100 MB and was rotated during the round. These stalls are the loss.
- **Where the gap is.** In the blocking arm the thread enters the driver three times per step.
  One wait lasts the step (14.5 ms). From its return to the next step's wait 0.73 ms pass, 0.5 to
  0.6 ms of them inside the launch call. The wake-ups are a few tens of microseconds of that,
  which is all a faster wait can remove.

## Token identity

Every busy-wait arm against the blocking arm of the same binary and configuration: 105 streams,
26,880 tokens, all equal (greedy and seeded sampled, one and two streams). On the serving
configuration (Qwen4-35B-A3B, DFlash2, two lanes, vision on the host) `tools/lanes_check.py
--serial --image` also compared two text prompts and one image prompt, greedy and sampled, 96
tokens each, with the log as it ships and with it turned down: 6 of 6 streams equal both times.

## Faults

The spin only comes before the blocking wait, never instead of it. The decisions are verified
(`gaudium/verified/wait_poll.bend`): a wait never spins past its budget or past the cap of
250 ms, a failed query ends the spin at once, and a device whose earlier wait failed is not
polled again. The blocking call's status is the wait's status, so a stalled, failed or reset
device is reported by the same call and with the same code as without the option, and the
drain before teardown never polls. This is covered by unit tests with a mock runtime (a device
that never finishes, a failing query, a device already marked undrained). No device fault was
injected on the card.

## Memory

The option adds no buffer and no host mapping: the plan and the host memory of the two arms of
a configuration are the same.

| Configuration | HBM plan, GiB | weights | KV | state / rings | prefix reuse | activations | drafter | workspace | HBM left free, GiB | Largest context loaded | Host peak RSS, GiB | Host RSS serving, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B FP8, `K = 0` | 34.85 | 28.47 | 0.50 | 0.29 | 1.17 | 4.17 | 0 | 0.25 | 60.21 | 8,192 | 4.5 | 1.0 |
| Qwen3.8-27B FP8, DSpine, 1 lane | 44.07 | 28.47 | 0.50 | 4.68 | 1.17 | 4.20 | 4.82 | 0.25 | 50.99 | 8,192 | 13.1 | 1.1 |
| Qwen3.8-27B FP8, DSpine, 2 lanes | 43.20 | 28.47 | 1.33 | 0.91 | 2.34 | 4.96 | 4.95 | 0.25 | 51.86 | 8,192 | 13.4 | 1.5 |
| Gemma 4 31B FP8, `K = 0` | 36.39 | 31.00 | 1.25 | 1.56 | - | 2.32 | 0 | 0.25 | 58.67 | 16,384 | 21.8 to 35.1 | 0.9 |
| Inkling 2 Mini BF16, `K = 0` | 26.18 | 18.95 | 0.50 | 0.93 | - | 0.47 | 0 | 0.25 | 68.88 | 16,384 | 19.1 | 0.8 |
| Qwen4-35B-A3B BF16, `K = 0`, 1 lane | 74.26 | 65.51 | 5.60 | 0.18 | - | 0.08 | 0 | 2.88 | 20.80 | 253,952 | 68.0 | 1.6 |
| Qwen4-35B-A3B BF16, DFlash2, 2 lanes | 81.86 | 66.88 | 11.42 | 0.53 | - | 0.12 | in weights | 2.91 | 13.20 | 253,952 | 69.4 | 1.9 |

The card had 95.06 of 95.11 GiB free at each start and the host 82.5 to 83.6 GiB of memory
available while each server ran. The drafter column of the Qwen3.8-27B rows is its weights,
caches and activations. The Inkling 2 Mini plan also holds 5.08 GiB the load log does not
itemise on its summary line. The host peak of the Gemma 4 rows is the quantisation at load,
which differed between the two arms (21.8 and 35.1 GiB) before any wait was polled.

## Method

Card measurements (tier A) on one HL-225, driver and runtime 1.24.2, on a 24-core host; one
server process per arm, the blocking arm first. Sampled requests use temperature 0.8, top-k 40,
top-p 0.95 and a fixed seed. Every server ran with the communication layer off, a 16 MiB recipe
ring and a 20 MiB firmware pool, stock firmware, no host cache, and recipes compiled on demand
from a warm recipe cache. The flight recorder was on (without a pause between its passes) only
in the two arms of the device-gap table, where it takes a second core in both.

| Model | Precision | Context |
|---|---|---:|
| Qwen3.8-27B | FP8 weights per output channel, BF16 KV, F32 recurrent state | 8,192 |
| Qwen4-35B-A3B | BF16, routed MoE, vision on the host | 253,952 |
| Gemma 4 31B | FP8 weights per output channel | 16,384 |
| Inkling 2 Mini | BF16, routed MoE | 16,384 |

```sh
# one arm: without --busy-wait (blocking) or with it; QUIET is empty or
# "LOG_LEVEL_SYN_API=5 LOG_LEVEL_SYN_STREAM=5"; GAUDIUM_K0_PIPELINE=0 for the plain loop
env $QUIET ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false HBM_GLOBAL_MEM_SIZE_MEGAS=16 \
gaudium --no-comm-layer --busy-wait 50000 \
  --serve --host 127.0.0.1 --port 18290 --kernels "$KERNELS" --cache-dir "$RECIPES" \
  --prepare-recipes on-demand --cache-ram 0 --verbose \
  --model "$ID=$MODEL" --max-ctx 8192 --parallel 1 2> "$RUN/$ARM.server.log"
```

The speed rows come from the streaming client of the host-gap baseline (`host_gap.py`, pull
request #332): a warm-up and three timed rounds of 256 tokens per sampling mode, one or two
streams at once, with the engine's token ids kept for the comparison of the arms. The host
cores are the server process's user and system time over the wall time of the client run. The
device gaps come from that baseline's report over the flight-recorder file. At its end a server
with the mode on logs what its waits did, for example:

```
[gaudium] busy wait: 5019 waits polled, 5018 ended in the spin, 1 went on to sleep (0 after a
failed query); 36686303 polls, 19948.3 ms spinning (3974.6 us per wait); the blocking call
after a finished spin took 1.26 us on average
```

What the calls do, from the vendor's runtime source (tier B, the open Gaudi software tree tagged
for Gaudi 2 and Gaudi 3; the installed 1.24.2 library exports the same calls) and confirmed by
the system-call counts above (tier A):

- `synStreamQuery` and `synEventQuery` end in the same completion-group wait as
  `synStreamSynchronize` and `synEventSynchronize`, with a timeout of zero.
- That wait first compares the completion counter the driver maps into the process with the
  target. Reached: success, without a system call. Not reached and a timeout of zero: busy.
  Otherwise it sleeps in the driver's wait-for-interrupt ioctl.
- So the query call already is the mapped-counter poll, and the option needs no access below
  the runtime's public calls.
- `LOG_LEVEL_<component>=5` limits a component's log to critical lines (the vendor's logging
  guide, tier B); the two components above are the ones that log a busy query.

Not measured: a device fault, reset or timeout on the card with the mode on (mock runtime
only); Gemma 4, Inkling 2 Mini and the two-lane Qwen3.8-27B rows with the log turned down;
more than two streams; long prompts (a prefill of several tiles);
the waits that stay blocking in every mode (the drain at teardown and the expert-slot uploads
of the routed MoE cache).

[Every pair of arms](summary.csv) · [Device gap histograms](device-gaps.csv)
