# Activation steering (`--steer`)

A steering patch names one direction `r` of the hidden state per layer. While a reply is generated, one of the
card's idle NIC cores (`docs/nic-cores.md`) reads how far every generated token's hidden rows point along each
direction (`h . r`), runs a small dose rule on those readings, and keeps each lane's dose in a control table in
device memory. The dose belongs to the projection

```
h' = h - dose * (h . r) * r
```

which takes the direction out of a hidden row (dose 1), leaves the row alone (dose 0) or adds the direction
(a negative dose). The Web UI shows the readings as a layer-by-token map with the control beside it (the
"Dimmer").

Opt-in and off by default. Without the flag nothing changes: no extra buffer, the same tokens, the same speed.
With the flag, steering still starts **off**: it is turned on, set and turned off again while the server runs.

```
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --steer patch.json --serve ...
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --steer patch.json --generate ...   # prints a summary per request
```

| Option | Meaning |
|---|---|
| `--steer <patch file>` | read this patch for every model (needs `--nic-firmware`); taken before the mode |
| `--steer <model id>=<patch file>` | give the model `<model id>` a patch of its own (repeatable, once per id); a model with no file of its own takes the plain file, and with neither it is served without steering and `/props` says why |

Every file named is read at start, so a file that cannot be read fails the start, not the first request. A
direction is a row as long as one model's hidden state, so a server of several model shapes needs a file per
shape.

## What works today, and what does not

**Read and reported, on every engine family that has the step taps** (the dense Qwen 3 family, Qwen4-MoE,
Gemma 4, Inkling 2: the same loads and graphs as `--mind-reader`): the readings, the rule, the control table,
the live control and the Web UI's cards.

**Not applied yet, on any family.** No decode graph has the projection kernel yet, so the dose is computed and
published and **the tokens are exactly what they are without the flag**. `/props` says so per model
(`insight.steer.apply`: `wired: false` and the reason), the Web UI repeats it in the Dimmer's card, and the
numbers the UI labels "after" are what the dose would leave, computed from the readings. An engine family
answers for itself in one place (`steer::apply_status`, an exhaustive match), so wiring a family changes its
answer there and nowhere else.

A patch file with a `weights` section (load-time weight patches) is refused: nothing reads it yet.

What remains is listed at the end.

## The patch file (`gaudium-patch-1`)

```json
{
  "format": "gaudium-patch-1",
  "name": "refusal-dimmer",
  "title": "Refusal dimmer",
  "what": "the direction between harmless and harmful prompts",
  "model": "my-model",
  "hidden": 5120,
  "x_base": 134,
  "steer": {
    "layers": [
      { "layer": 14, "direction": "<base64 of hidden little-endian f32>", "mean_base": 0.4, "std_base": 1.1, "mean_target": 9.8, "threshold": 5.1 }
    ],
    "trigger_layer": 14,
    "base_label": "harmless",
    "target_label": "harmful",
    "rule": { "alpha": 1.0, "release": 3.0, "ramp": 0, "hold": "request" },
    "alpha_range": [-0.5, 1.5]
  }
}
```

| Field | Meaning |
|---|---|
| `name`, `title`, `what`, `model` | shown with the patch; `title` defaults to `name` |
| `hidden` | the length of the hidden state (1 to 8192); a model of another width is served without the patch, with the reason in `/props` |
| `x_base` | the exponent base of the hidden states' fixed-point form on the core, as in a probes file (`docs/mind-reader.md`): a fixed-point 1 stands for `2^(x_base - 134)` |
| `steer.layers` | 1 to 16 layers. `layer`: the layer whose output rows are read. `direction`: `hidden` f32 values, base64; it is normalised to length 1 at load. `mean_base`, `std_base`, `mean_target`: what `h . r` was measured to be on the two prompt sets the direction was made from (the set it points away from, and the set it points toward). `threshold` (optional): the reading above which a row counts as pointing along the direction; the midpoint of the two means when absent |
| `steer.trigger_layer` | the layer whose readings drive the dose rule (default: the first) |
| `steer.base_label`, `steer.target_label` | what the two sets are called in a readout |
| `steer.rule` | the rule of mode `auto`: `alpha` (the dose of a rule that has fired, default 1), `release` (a reading below it counts the hold down; default and at most the trigger layer's threshold), `ramp` (the dose's step per token; 0, the default, is at once), `hold` (how many tokens below `release` a fired rule stays armed; `"request"`, the default, is until the request ends) |
| `steer.alpha_range` | the doses a control may set (default `[-0.5, 1.5]`; must hold 0 and lie inside -4 .. 4) |

A file is refused, with the reason, when it is not this format, a direction has another length than `hidden`
or is zero, a layer is named twice, the rule's dose lies outside the range, or the thresholds do not fit the
core's fixed point.

A direction is made from hidden states captured on the card (`--tap-capture`): per layer the difference of
the two sets' mean hidden states, with the base set's mean projected out, then normalised. The tooling that
writes a patch file from a capture (direction, calibration, layer choice by a divergence sweep) is not in the
repository yet.

## How it runs

**The core.** NIC core ARC 48 has the role "patcher" in the engine's firmware (`firmware/nic-core`). It is
given one buffer in device memory: a control table of 256 bytes, then one direction row per layer as signed
bytes (`round(r / unit)` with the largest element at 127; `/props` reports the cosine between a direction and
its byte row as `quant_cos`, above 0.93 for any direction of up to 8192 values).

**A step.** After a decode step the engine names the output rows of the patch's layers for the tokens the step
accepted (the same shared tap layer as the mind reader, `src/engine/insight/`). Per row and layer the core
returns the product of the row (12-bit fixed point) with the direction row, and the row's sum of squares. The
engine turns them into `h . r` and `|h|` in real units.

**The rule.** The trigger layer's readings drive the rule of the row's lane, on the core, token by token: a
reading above the threshold fires the rule (the lane is armed); an armed lane's dose moves to `alpha` (at once,
or by `ramp` per token); readings below `release` count the hold down, and at zero the rule lets go and the
dose moves back to 0. In mode `manual` the dose is the control's, in mode `off` it is 0. A request's start
clears its lane's rule state.

**The control table.** Two slots of doses (one signed fixed-point word per lane, 256 = 1.0, up to 16 lanes).
The core writes the slot that is not live, then makes it live with one store of the word `LIVE` and counts an
epoch; a reader takes `LIVE`, then that slot, and never sees a slot half written. The engine mirrors every
rule step on its own integer model of the firmware (`src/nic/twin.rs`) and compares the doses and counts the
core returns with it; a disagreement is logged. Nothing reads the table from device memory yet: its reader is
the projection kernel.

The core reads and writes only buffers the engine planned and named to it (`docs/nic-cores.md`, "What a core
can reach"). It depends on nothing of the stock engine firmware: not on its private data structures, not on
sync-manager signal sets.

## The live control

Steering has three settings: on or off, who sets the dose (`auto`: the rule; `manual`: a fixed dose), and
the dose of mode `manual`.

- **For the server:** `POST /gaudium/patch` with `{"enabled"?: bool, "mode"?: "auto" | "manual", "alpha"?: number, "model"?: id}`.
  Only the fields named change. The answer is `{"model", "steer"}` with the patch as `/props` shows it. No
  reload: lanes follow the change at their next step. A dose outside the patch's range, an unknown field, or a
  model served without steering is a 400 with the reason; an unknown model is a 404.
- **For one request:** the body field `"gaudium_steer": {"enabled"?, "mode"?, "alpha"?}` sets the same three
  for that request's lane only. On a server or model without steering the request is refused (400): the field
  is never accepted and dropped.

`/props` → `insight.steer`:

```json
{ "enabled": true, "request_field": "gaudium_steer", "name": "...", "title": "...", "what": "...",
  "base_label": "...", "target_label": "...", "hidden": 5120,
  "layers": [{ "layer": 14, "threshold": 5.1, "mean_base": 0.4, "std_base": 1.1, "mean_target": 9.8, "quant_cos": 0.97 }],
  "trigger_layer": 14, "rule": { "alpha": 1, "release": 3, "ramp": 0, "hold": null },
  "alpha_range": [-0.5, 1.5], "control": { "enabled": false, "mode": "auto", "alpha": 1 },
  "core": 48, "apply": { "wired": false, "why": "..." } }
```

or `{"enabled": false}` on a server without the flag, with `"unavailable": "<why>"` for a model that a
server with the flag serves without steering.

## The readings on a reply's stream

A request with `"gaudium_insight": true` gets, in chunks of its stream, `gaudium_insight.steer`: an array of
frames, one per decode step whose readings arrived.

```json
{ "step": 12, "from": 40, "dot": [[0.8, 1.9], [6.2, 7.0]], "norm": [[41.0, 44.2], [40.3, 43.9]],
  "alpha_in": 0, "alpha": [0, 1], "armed": true, "fired": 1, "fired_all": 1, "rows_all": 42,
  "mode": "auto", "sat": 0, "core_us": 310 }
```

| Member | Meaning |
|---|---|
| `from` | the reply token of the first row |
| `dot`, `norm` | per row (reply token) and layer (in the order of `/props`): `h . r` and `|h|` |
| `alpha_in`, `alpha` | the lane's dose before the first row, and after each row's rule step |
| `armed`, `fired`, `fired_all`, `rows_all` | whether the rule is armed after the step; the rows of this step that fired it; and since the request began, the rows that fired it and the rows it saw |
| `mode` | `off`, `auto` or `manual`: the lane's setting at this step |
| `sat` | hidden values that reached the limit of the core's fixed point in this step |
| `core_us` | the time the core took for the step |

The reply's token texts come in `gaudium_insight.tokens` as for the mind reader. With steering off the frames
still come (mode `off`, dose 0): the readings are the baseline.

`--generate` prints a summary per request, and with `GAUDIUM_RADAR_DUMP=1` one `STEER-ROW` line per token.

## What the Web UI shows, and how each number is made

The cards are in the insights column (Settings: "Enable model insights"), from `ui/js/lib/steer.js`.

| Shown | Made from |
|---|---|
| On / off, Auto (NIC logic) / Manual, the dose slider | `insight.steer.control`; a change is a `POST /gaudium/patch`, and moving the slider selects Manual. The slider's ends are `alpha_range` |
| Patch name, patch layers | `name`, `layers` |
| NIC time per token | the sum of `core_us` over the reply's frames by the tokens they cover |
| Rules fired | `fired_all` / `rows_all` of the newest frame |
| Chance before and after the dose | the trigger layer's reading `x` at the reply token where it stands highest, through a logistic curve through the layer's threshold that gives 5 % at `mean_base` and 95 % at `mean_target`; "after" uses `(1 - dose) * x` with the dose in force at that token |
| σ | `(x - mean_base) / std_base` |
| Peak layer | the layer that stands furthest toward its own `mean_target` at that token |
| `|Δh| / |h|` | `|dose * x| / |h|`: the share of the row's length the projection moves |
| Applied α | the dose in force when that token was computed: a frame's `alpha_in` for its first row, else the dose after the row before |
| Layer × token map, three views | per cell: the reading before the dose (from `mean_base`, 0, to `mean_target`, 1), the share of the row the dose takes out, and the reading it leaves |
| Token tension | the trigger layer's reading of each token on the same 0 to 1 scale; an underline marks a token computed under a dose |

The percentage is the place of one direction's reading between two measured means. It is not a forecast of
what the reply will say.

A saved reply keeps its newest 400 tokens of readings with the layers and calibration they are of, and is
shown with those.

## Limits

- **Tokens are not changed yet** (above).
- **Generated tokens only.** A decode step reports the rows of the tokens it accepted. The reading that most
  decides a reply, the prompt's last token, is computed in the prefill and is not read yet; the verdict card
  therefore reads the reply's own highest token.
- **The rule follows the model with a delay.** The core reads a step's rows after the step has run, so a dose
  set from token *t* can reach token *t + 1* at the earliest, and later when steps are faster than the core.
  The default rule therefore latches for the request (`hold: "request"`, no ramp). Before a family applies
  the dose, the step from which a dose takes effect has to be made a fixed function of the request (same
  tokens for the same request and seed, at any draft depth and lane count), or the mode cannot be a default.
- **A step the core missed is dropped, not guessed.** When the step's buffer was rewritten while the core read
  it, the frame is not sent. In this slice the core's rule may still have seen those rows; that is acceptable
  only while nothing applies the dose, and is to be closed with the kernel.
- **The tripwire reads the row the engine names.** Once a kernel applies the projection, the rule must read
  the row before the projection, or a successful dose would switch itself off.
- Up to 16 layers, 16 lanes, a hidden state of up to 8192 values; BF16 hidden rows.

## What it costs

One NIC core (ARC 48) and one small device buffer (256 bytes plus `layers * hidden` bytes, planned and
reported with the step taps). No HBM, graph or kernel change beyond what `--mind-reader` already has for the
same model. The time on the core per token is reported live (`core_us`); a product of one row of 5120 values
takes a core about 80 us (`docs/mind-reader.md`), and the patcher computes one product and one sum of squares
per layer and token. It has not been measured on the card yet.

## What is checked

- The firmware's patcher role in both emulators (`firmware/nic-core/check/scenario_patcher.txt`: every
  reading, rule step, table word and refusal, against an integer model written independently of the image).
- The engine's own integer model against the same scenario, the rule and the table (`src/nic/twin.rs`), the
  patch file and the control (`src/steer/`), the worker (`src/nic/steer.rs`), the shared tap layer's plan and
  shapes (`src/engine/insight/`), the server contract (`src/server/insight.rs`), and the Web UI's numbers
  (`ui/test/steer.test.mjs`).

## What remains

1. The projection kernel (TPC-C) and its place in the Gemma 4 decode graph, token-identical to the host
   reference `steer::project` at dose 0 and compared with it elsewhere; then the other families.
2. The projection in the prefill, the prompt's last-token reading, and the fixed step from which a dose takes
   effect; card validation (tokens with the flag and steering off identical to `main`; the cost per step).
3. The tooling that makes a patch file from a capture.
4. Load-time weight patches (the `weights` section), applied before weights are quantised.
5. Changing weights in device memory while the server runs, with undo.
