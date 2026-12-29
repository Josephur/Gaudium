# Work on the idle NIC cores (`--nic-firmware`)

For Direct, use the staged profiles in the [inference observatory guide](observatory.md).
The observer role on ARC 49 reads one bounded sample per decode step across all layers.
The `--nic-firmware` flag below only serves `--nic-selftest`: serving and generation refuse it, and a Direct
worker takes its NIC image from its own staged profile (`--direct-nic`).

A Gaudi 2 has 24 NIC ports, each with its own small processor (an ARC core at about 976 MHz with 32 KiB of
data memory). On one card that serves a model they do nothing. `--nic-firmware <image>` loads the engine's own
firmware on them for the life of the process, so that features can compute on them beside the model:
the context radar (`docs/context-radar.md`), the mind reader (`docs/mind-reader.md`), the circuit breaker's
watchdog (`docs/circuit-breaker.md`, `--circuit-breaker-nic`), the flight recorder's launch waterfall
(`docs/flight-recorder.md`, `--flight-recorder-nic`) and activation steering (`docs/steering.md`, `--steer`).
It is opt-in and off by default. Without it nothing changes: stock firmware, no extra buffers, the same tokens and the same speed.

```
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --nic-selftest
```

| Option | Meaning |
|---|---|
| `--nic-firmware <image>` | load this image on the NIC cores (needs `--no-comm-layer`); taken before the mode, like `--no-comm-layer` |
| `--nic-selftest` | a mode: check the firmware on the card against the engine's model of it, and print what each request costs on a core |

The image is built from `firmware/nic-core` (see its README: the build, and the two emulator checks an image
must pass before it goes on a card). The repository holds no built image.

## What the flag does

Before the runtime library is loaded:

1. **Checks the image**: the size and container header of an engine image, an all-zero data-memory part, and
   the tag this engine's firmware carries with its interface version. Another file is refused.
2. **Refuses without `--no-comm-layer`.** The runtime's communication layer sends a command to every NIC core
   when the device is acquired and waits without limit for an answer only the stock firmware gives.
3. **Makes a private directory** (under the system's temporary directory, removed by a later start once the
   process is gone) with a link to every stock image and a copy of ours, and puts it first in
   `HABANA_SCAL_BIN_PATH`. The stock images are taken from `ENGINES_FW_RELEASE_BUILD`, else
   `/opt/habanalabs/engines_fw`.
4. **Extends the runtime's configuration patch.** `SCAL_CFG_OVERRIDE_PATH` may already name a patch (RFC 6902);
   its operations are kept and three are appended: two `test` operations (the cluster is still the NIC cluster
   with the stock image name, else the acquire fails instead of patching something else) and the `replace` of
   the cluster's image name. A patch that already changes that cluster is refused. The variable then names the
   merged file.

Nothing installed is written: not the stock images, not the driver. The runtime loads the image at the device
acquire of this process only; the driver resets the cores when the process releases the device, and the next
process without the flag gets the stock firmware.

After the device is acquired the engine maps the data memory of the cores that have a role (the driver
offers every engine core's data memory as a mappable block, as the runtime itself uses) and checks that its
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
else, and the engine only ever names its own planned buffers to it. The flight recorder's core (ARC 47) also reads, and only
reads, 48 counters of the compute sync manager (three per signal set, at fixed addresses), the one
uncached load of the image. The steering core (ARC 48) reads hidden-state rows and writes one planned
buffer, its control table of doses. The firmware checks every address and
length again (the device address range, the window's end) and refuses anything else. A refusal, a fault or a
missed answer takes a core out of use until the device is closed; the model goes on unaffected. Every model
load opens the device again (a switch, a reload after a park, a load after a failed one), and the cores are
checked afresh then: a core that went out of use costs the rest of that load only.

## What it costs

Measured on the card (27B, FP8 weights, DSpine, 4096 context, the same prompts and seed; `--no-comm-layer` in
every run):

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

`verified/nic_core.bend`: when the firmware is started (`nc_start`: never with the communication layer on,
never an image without the engine's tag), when a feature runs for a model (`nc_feature_use`), a core's session
(`nc_core_step`, `nc_admits`: a core that failed or missed an answer is sent nothing more, and work goes
only to a core that accepted its configuration; `nc_quiet`, `nc_settle`: device memory is not freed under a
core that is in use or has a request unanswered, and only its answer or its halt ends that), how a run of
device memory is cut at window ends
(`nc_piece_len`: never past the run, never past the window, never empty), where a row of a buffer starts and
how large the buffer is (`nc_row_off`, `nc_rows_bytes`), whether results fit the core's result area
(`nc_count_fits`), and whether a step's buffer is still that step's when a core has read it (`nc_fresh`).
The words of a core's data memory the engine touches are bounded by `fr_obj_readable`.

`verified/insight_taps.bend` holds what the shared tap layer (`src/engine/insight/`) decides for every engine
family: whether a feature runs for a model (`it_use`: exactly when its core answers and the model fits, and
never silently off for a process that serves one model), which rows of a step a core reads (`it_lane_row_ok`,
`it_row`, `it_rows_taken`: only inside the reporting lane's own rows, never past the core's limit), where a
lane's rows start in a batched step (`it_next_row0`: where the step packs the slot, `ln_pack_end`), which
buffer of a tapped tensor a launch writes (`it_turn_slot`: never the one a launch still in flight was given; `it_kind_gap`: a launch that picks its buffer another way first makes every earlier readout stale),
and the launch clock all lanes share moves by a whole ring when a lane starts a request (or a one-row prompt
launches a stray step): the other lanes then lose the readouts of up to four steps still being read (shown data
only, never tokens),
a bound on the rows of a verify step counted final (`it_final_rows`: the count of a tree step's rows that lie in
place is a scan in the shell, and the chain verify passes its accepted count), whether the firmware takes the
radar's shape and the model's query blocks and key elements (`rd_take`, `rd_shape_ok`, `rd_kv_known`: whole groups of
four key channels, BF16 or FP8 keys), the share of the radar's summary table each lane owns (`rd_lane_cap`, `rd_lane_chunk`: one lane's
chunks never overlap another's), whether the watchdog and the mind reader can read a model's hidden rows
(`it_wd_ok`, `it_probes_ok`, `it_probes_take`: BF16 rows, a hidden size and a row stride the firmware takes) and
whether a step is given to a core (`it_step_ok`, `it_step_give`: it fits, and names rows), and whether a step's
tokens extend the context the radar's summaries are of (`it_ctx_continues`: a step that starts past its end
never does, so `rd_keep` never keeps a summary of text at another position). A core that a refused
request took out of use stays out (`nc_failed_stays_out`) until the device closes, and counts as not answering
for a feature that starts later in the same load; a configuration the firmware refuses at the start fails that
load with its answer, and the next load checks and configures the core again. A refusal stays a fault of the
core, not an answer: the firmware forgets its old configuration before it checks a new one, so a core whose
configuration was refused does no work for any feature.

Not verified, tested instead: the firmware itself (C, checked by the scenario files under two emulators and by
`--nic-selftest` on the card), that packed 8-bit keys and chunks of more than 1024 positions are sent only to an
image that takes them, the runtime settings and the JSON patch, the mapping of device blocks, threads.

## Limits

- One card. The cores of a card used for multi-card communication are not idle; the flag needs the
  communication layer off.
- The interplay with other users of the network engines has not been measured.
- The image depends on facts of the 1.24 runtime and driver (the cluster's place in the runtime's
  configuration, the start handshake, the window registers). The `test` operations and the engine's checks
  turn a change of those into a refused start, not into a wrong one.
