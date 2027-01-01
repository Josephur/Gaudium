# Work on the idle NIC cores

A Gaudi 2 has 24 NIC ports, each with its own small processor (an ARC core at about 976 MHz with 32 KiB of
data memory). On one card that serves a model they do nothing. The engine's own firmware lets features compute on them
beside the model: the [context radar](context-radar.md), the [mind reader](mind-reader.md) and the
[inference observatory](observatory.md), whose core (ARC 49) reads one bounded sample per decode step across all layers.
It is opt-in and off by default. Without it nothing changes: stock firmware, no extra buffers, the same tokens and the
same speed.

A Direct engine takes the image from a staged profile (`--direct-nic <dir>`, `--q4-direct-nic <dir>` for Qwen4): see
[Direct NIC profiles](g2cfirm.md#nic-discovery-and-readouts-on-direct-scal). `--nic-firmware`, which loaded an image
through the vendor's runtime, is retired.

```
gaudium --nic-selftest eng_gaudium_nic.bin
```

`--nic-selftest <image>` checks an image on the card against the engine's model of it, and prints what each request costs
on a core. It opens the card as the Direct engines do, on a private staged profile, and needs no model.

The image is built from `firmware/nic-core` (see its README: the build, and the two emulator checks an image
must pass before it goes on a card). The repository holds no built image.

## What is checked before a core gets work

An image is refused unless it has the size and container header of an engine image, an all-zero data-memory part, and
the tag this engine's firmware carries with its interface version. Nothing installed is written: the profile is a private
directory with the stock images and ours, and the driver resets the cores when the process releases the device.

After the card is open the engine maps the data memory of the cores that have a role (the driver
offers every engine core's data memory as a mappable block) and checks that its
firmware runs there: the magic and interface version, the state, the ARC number and role, the start
acknowledgement, a moving heartbeat and an answered ping. A core that does not check out is logged and left
alone, and a feature that needs it refuses to load. When the device closes, the cores are told to put their
address windows back before any device memory is freed. A core that left a request unanswered is waited for
(two seconds, some fifty times its longest request): once it has answered or its fault handler has halted it,
it reads no more. If it does neither, the engine does not free its device memory itself and leaves it to
the release of the device.

## What a core can reach

A core reaches device memory through address windows it points itself. The window registers hold an address
only; the address-space id and the MMU setting of each window are in registers a core cannot write, and the
driver sets them to the process's own. So a core can read and write what the process has mapped and nothing
else, and the engine only ever names its own planned buffers to it. The image also has a role on ARC 47 that
reads, and only reads, 48 counters of the compute sync manager at fixed addresses. No part of the engine asks it for them now. A further role reads hidden-state rows and writes a control table of
doses for activation steering; no engine gives a core that role now (`docs/steering.md`). The firmware checks every address and
length again (the device address range, the window's end) and refuses anything else. A refusal, a fault or a
missed answer takes a core out of use until the device is closed; the model goes on unaffected. Every model
load opens the device again (a switch, a reload after a park, a load after a failed one), and the cores are
checked afresh then: a core that went out of use costs the rest of that load only.

## What it costs

Measured on the card (27B, FP8 weights, DSpine, 4096 context, the same prompts and seed) with the retired
`--nic-firmware` on the former graph runtime:

| Run | Decode, prompt 1 | Decode, prompt 2 | Prefill | Tokens |
|---|---|---|---|---|
| `main` | 387.65 tok/s | 151.32 tok/s | 1587.9 / 1244.9 tok/s | reference |
| this change, no flag | 387.60 | 151.31 | 1587.8 / 1245.6 | identical |
| `--nic-firmware` | 387.68 | 151.35 | 1588.0 / 1247.1 | identical |

`--nic-selftest` (no model loaded) compares every summary byte, score and probe product a core returns with the
engine's own integer model, at the shapes of the 27B, with one chunk laid across the end of an address window:
all equal. One summary of 256 positions takes a core 7.3 ms with BF16 keys and 4.0 ms with FP8 keys, the scores
of 1024 summaries 12 to 15 ms, one probe on one hidden state 80 us. When the watchdog's core (ARC 68) answers,
the self-check also scans rows of 248,320 BF16 values (a logits row of the served models) with NaNs and
infinities planted in some, compares the counts and first positions with the model, and prints the time per
row.

## What is verified

`gaudium/decisions/src/nic_core.rs`: when a feature runs for a model (`nc_feature_use`), a core's session
(`nc_core_step`, `nc_admits`: a core that failed or missed an answer is sent nothing more, and work goes
only to a core that accepted its configuration; `nc_quiet`, `nc_settle`: device memory is not freed under a
core that is in use or has a request unanswered, and only its answer or its halt ends that), how a run of
device memory is cut at window ends
(`nc_piece_len`: never past the run, never past the window, never empty), where a row of a buffer starts and
how large the buffer is (`nc_row_off`, `nc_rows_bytes`), whether results fit the core's result area
(`nc_count_fits`), and whether a step's buffer is still that step's when a core has read it (`nc_fresh`).
The words of a core's data memory the engine touches are bounded by `fr_obj_readable`.

`gaudium/decisions/src/insight_taps.rs` holds what the shared tap layer (`src/engine/insight/`) decides for every engine
family: whether a feature runs for a model (`it_use`: exactly when its core answers and the model fits, and
never silently off for a process that serves one model), whether the firmware takes the radar's shape and the
model's query blocks and key elements (`rd_take`, `rd_kv_known`: whole groups of four key channels, BF16 or FP8
keys), the share of the radar's summary table each lane owns (`rd_lane_cap`, `rd_lane_chunk`: one lane's chunks
never overlap another's), and whether the watchdog and the mind reader can read a model's hidden rows (`it_wd_ok`,
`it_probes_take`: BF16 rows, a hidden size and a row stride the firmware takes). Which rows of a step a core reads
is checked in `src/engine/insight/direct.rs` (`validate_rows`: rows of that step, in order, at most the core's
limit, all inside the committed context).

A core that a refused
request took out of use stays out (`nc_failed_stays_out`) until the device closes, and counts as not answering
for a feature that starts later in the same load; a configuration the firmware refuses at the start fails that
load with its answer, and the next load checks and configures the core again. A refusal stays a fault of the
core, not an answer: the firmware forgets its old configuration before it checks a new one, so a core whose
configuration was refused does no work for any feature.

Not verified, tested instead: the firmware itself (C, checked by the scenario files under two emulators and by
`--nic-selftest` on the card), that packed 8-bit keys and chunks of more than 1024 positions are sent only to an
image that takes them, the staged profile, the mapping of device blocks, threads.

## Limits

- One card. The cores of a card used for multi-card communication are not idle, so a model whose cards exchange over their links
  does not run these features.
- The interplay with other users of the network engines has not been measured.
- The image depends on facts of the 1.24 runtime and driver (the cluster's place in the scheduler's
  configuration, the start handshake, the window registers). The `test` operations and the engine's checks
  turn a change of those into a refused start, not into a wrong one.
