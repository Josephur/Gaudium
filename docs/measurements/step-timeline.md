# Where a synchronous generation step spends its time

Use `GAUDIUM_NEMO_STEP_TIMELINE=1` for one NemoChonk lane with the ordinary single border buffer. Use a fresh log for one model load. Keep the same plan, devices, input IDs, precision, seed, drafting settings and request order on the control without this setting. Leave `GAUDIUM_DIRECT_STEP_PROF` and `GAUDIUM_NEMO_PROFILE` unset for both. A marked submission changes the work being measured. Drain and close the instance before reading its log.

The scheduler, each worker and each card session record on the same host monotonic clock. They buffer at most 16,384 events each. A worker uses five per decode step plus a begin event per request. A session uses two per cached decode or draft submission. Recording adds no card instructions or transfers. With the switch off no diagnostic buffers, timestamps, messages or log lines are added. The command protocol is unchanged.

## Reading a trace

Save the resolved layout and settings for the load in a plan file. Take each input length and decode launch count from the corresponding client's response, in request order. This example uses two successive requests with 384 outputs and drafting off.

```sh
python3 -B tools/bench/step_timeline.py --experiment control-1 --plan plan.txt \
    --stages 4 server.log 8192:383 131072:383 > steps.json
```

The report names the experiment, build, schema version and SHA-256 of the plan file. A trace for a different plan is a different observation. The parser refuses missing stages, a different build within a trace, missing events, dropped records, unknown versions, a clock reversal or a mismatch with the requested lengths or launch counts. Use only the synchronous single-lane path with one cached decode submission per stage per step. Packed steps, asynchronous borders and uncached or split calls need separate measurements.

Each line beginning with `[step-wall]` contains a JSON object. Schema 1 records the source, rank, event index, step sequence and nanoseconds. A closing record contains the build, event count and dropped count. Sequence zero identifies events that are joined by enclosure on the same worker. No input text, tokens or scores are recorded.

| Source | Event | Meaning of a and b |
|---|---|---|
| scheduler | dispatch, complete | First position and row count at dispatch. Completion includes all stage replies. |
| worker | begin | Prompt length and cached length. Each begin starts a request. |
| worker | queue | First position and row count when the command enters the worker queue. |
| worker | receive, send | Start of the synchronous receive and send sections. |
| worker | compute, sent | Bytes and reported DMA nanoseconds of the preceding receive or send. |
| session | decode_hit, decode_miss, draft, return | Context bucket for decode and program count at entry. Return ends the host call. |

The measured span starts at the first decode dispatch and ends with the last completion. Compare it with the client's generation window after the first token. Report any time outside the span. Inside it, `between_ns` includes drafting and host work between steps. The per-step `cuts_ns` fields partition dispatch to completion. The first and last intervals include scheduler and worker overhead. Each rank's compute section is split into time before the guarded submission, the synchronous call and time after it. A sender can finish returning while its peer receives. The report charges transmission only until the peer begins receiving and labels any following gap separately. Full queue, send and DMA durations are overlapping observations. Do not add them to the partition.

These are host intervals. They do not show when individual engines ran, prove the cause of a wait, or give a lower bound on possible speedup. Check output IDs and reverse the order of the control and instrumented runs. For generation analysis require at least 95% of the client interval accounted for and at most 1% perturbation on stable pairs. Report cold compilation costs and steady steps separately.

Sequence numbers can restart on the next request. The reader joins each one within its request in issue order and checks every trailer. On the final rank, `draft_ns` counts only the draft session calls wholly between two generation steps in that request. It excludes prompt processing and the first draft before the first dispatch. The rest of `between_ns` is `other_between_ns`. It can include work on the host, waits, and program preparation. The per-call `drafts` list names the step that follows each call.

A session records a miss when the executing step had to prepare its cached program on that rank. The request lists those sequence numbers in `prepared_steps` and reports `hit_mean_ms` only for steps where all ranks hit. A program prepared ahead while waiting on a peer will be a hit when the step executes. Inspect the corresponding queue interval when testing preparation ahead. A miss identifies compilation on the path, but the interval before submission can also include other work.
