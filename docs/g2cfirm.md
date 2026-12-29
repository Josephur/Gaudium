# Running Gaudium with G2CFirm

Each device owner runs one backend. A server can offer several backends under
different model IDs. It closes the previous owner before starting the next
one. Each Direct worker authenticates its own images in a fresh process.
Keep the installed images in place.

| Entry point | Execution and firmware | Coverage |
| --- | --- | --- |
| Ordinary `--serve` and `--generate` | Wave MME or MME passthrough, with the existing scheduler and optional Gaudium NIC firmware | Normal model loading, drafting, concurrent requests and server features |
| `--generate --q3-direct` and `--serve --q3-direct` | Direct-SCAL with the stock compute profile and optional Gaudium NIC firmware | Qwen3.8-27B, BF16 or FP8 (and Qwen3-8B, BF16 or FP8, and Qwen3.6-35B-A3B, BF16 or FP8 with BF16 K/V, or FP8 values with `--kv-cache bf16-fp8`, text and images on 1, 2, 3 (BF16 weights only), 4 or 8 lanes at K=0, or on 1, 2, 4 or 8 with DFlash2), K=0, DSpine, DFlash2 or a DFusion seed, a context that is a multiple of 4096 up to 262144 and on-card or host vision on one lane. `--serve` also runs several lanes (`--parallel`), up to 64 at K=0 and up to 8 with DSpine or DFlash2, on Qwen3.8-27B and Qwen3.6-35B-A3B with images and videos (the latter drafts with DFlash2 alone, on 2, 4 or 8 lanes) |
| `--generate --q4-direct` and `--serve --q4-direct` | Direct-SCAL with Compact MME or G2R1. Block verification uses Reports and the token plan. | Qwen4-35B-A3B in BF16, or converted with `--precision fp8` (the experts) or `fp8-all`, or its FP8 release, with DFlash2, a DFusion seed or no drafter (K=0), up to 1048576 positions on one lane. `--serve` also runs 2 to 64 lanes in the same formats (`--parallel`), with DFlash2 or without a drafter. One lane and several take text, images and videos (on-card or host vision). Captures and other plans read one row a step in BF16 at 4096 text positions. |
| `--generate --mg-direct` and `--serve --mg-direct` | Direct-SCAL with the stock compute profile | BF16 (or `--precision fp8` dense-weight) Muse-Glimmer-1.5-30B, K=0, matching assistant or DFusion seed, up to 1048576 positions and on-card or host vision on one lane. `--serve` also runs 2 to 64 lanes (`--parallel`) of text, images and videos at K=0, and up to 16 with the assistant |
| `--q4-v5-experts` and `--q4-v5-readout` | V5 owner with a separate scheduler, MME, TPC and eDMA image set | Numerical qualification of the eight-expert group and full output head from private captures |

[DFusion](dfusion.md) can adapt the matching drafter or learn a seed on
each of these three Direct generation families. It uses the existing
device owner and requires no NIC firmware. The [BF16 batch paths](dfusion.md#learn-on-parallel-lanes)
can teach a seed at K=0. Reopen it on one lane to validate and deploy it.

V5 does not yet run the whole model. The SDK at `85e73a57` bounds the program
owner's shared region to 256 MiB. The Direct token plan needs over 65 GiB.
A full migration needs a way to bind the model bank and persistent state
across programs, plus model-level tests for each scheduler and NIC combination.
The normal serving path remains available.

## Loading and isolation

- Keep `g2cf-proto`, `g2cf-mme-desc` and `g2cf-exec` on one revision and
  update `Cargo.lock` with them. Run `cargo check --locked --all-targets`
  and `cargo test --locked` from `gaudium`. Include the examples with
  `cargo test --locked --all-targets`. Save the control binary
  before rebuilding. Changing the host crates and changing the MME image
  need separate measurements.
- Verify both the delivery and Stage 5 manifests first. Use the SCAL configuration and
  image set prepared for the same SDK revision. Use absolute paths.
  Set `HABANA_SHIM_DISABLE=1` in the child and remove
  `HABANA_SCAL_DEBUG_BIN_PATH` from its environment.
- Start each profile in an empty image directory. Since `91bcb70b` the SDK requires
  updated PDMA and network eDMA workers. The loader checks their digests
  even when the names and ABI match. On a digest error, check the entire
  delivery and stage the profile again. Keep the control installation
  intact. Gaudium's Wave NIC transport and Direct discovery do not require
  the optional network copy workers.
- Leave `pdma-add` out of these runs. An interrupted reduction can leave
  the device in a mode that ordinary copy workers do not clear. If that
  happens, the hardware owner must check recovery before card reuse.
- Use a separate exclusive `gaudi-card` grant for each live process.
  Direct execution checks `GAUDI_CARD_OWNER` and `GAUDI_CARDLOCK_DIR`.
  Wait for the previous owner to drain and the driver to finish teardown.
  Keep all image overrides process local.
- Captures and prompt state are private. Use new paths outside the
  checkout, restrict access, and delete them when the comparison is done.
  Expert captures contain checkpoint bytes. Readout captures contain
  activations, token IDs and full-row digests. Neither format contains
  reusable device addresses.

### Wave MME and NIC (retired on live CLI)

Live generation, serving, embeddings, calibration and `--vision-suite` now run on Direct
(`--h6` / `GAUDIUM_H6`). `--mme-buckets-v2` and `--build-cache` are retired on the CLI.
The standalone `--mme-selftest` (`--mme-firmware`) and `--nic-selftest` (`--no-comm-layer --nic-firmware`)
commands remain available for firmware image checks under separate exclusive card leases.

The historical Wave notes below describe the retired SynapseAI MME path:

Pass the standalone MME image with `--mme-firmware`. For Qwen4 Wave
execution, also pass `--mme-buckets-v2`. On a single-model generation
command this second option is specific to Qwen4. Other model families
can load the same image in passthrough mode. With a multi-model server,
the request's model and engine determine whether to use Wave.

For Qwen4 DFlash2, each active lane verifies the draft and one target
row. With `--mme-buckets-v2` the BF16 expert path accepts up to 64 rows
per launch. With a block of eight, the automatic draft widths are 1, 3
and 7 through eight lanes, then 1 and 3 for nine through sixteen lanes.
FP8 experts support all three widths through sixteen lanes. An explicit
width still has to fit the launch. Keep the same lane count, draft
model and NIC feature flags when preparing the recipe cache offline.
The NIC watchdog can change which tensors a recipe has to expose.

For a cold-start check, give each build a new `--cache-dir`. Run the
server command with `--build-cache` first, then start it with the same
options and cache directory under its own lease. Check the first request
with `--verbose` before doing warmups. Separate the load log from the
prefill breakdown when counting recipes compiled during a request.

- Qwen4 prepares narrow prefill tiles for the first chunk and the largest
  chunked attention bucket reachable by a prompt. Extra KV positions
  reserved for drafting do not extend that prompt limit. The PLE gather
  recipes depend on available memory and can still compile at load.
- A prompt-free Inkling 2 build prepares padded text tails for the first
  chunk. For a 128-row tile, these have 8, 16, 32 and 64 rows. A build
  with explicit prompts uses their tile sizes.

Other attention buckets or unpadded end-of-context shapes can still compile
on first use. Keep the same weight and KV formats when comparing replies.
Check `kv_cache` on [loaded generation slots](server.md) when testing
Qwen3.8 with BF16, FP8 or mixed-width caches.

The engine checks the pinned digest, ABI, capabilities and advancing
heartbeats of **both** MME cores before sending bucket commands. The
Compact and Reports images have different expected capability words.
Reports can run the existing MMIO protocol. Selecting its image alone
does not enable a G2R1 report reader or switch the scheduler.

The existing `--nic-firmware` option stays independent. Confirm the NIC
role set before requesting radar, probes, a flight recorder or the
circuit breaker. Run `--mme-selftest` and `--nic-selftest` under separate
leases. Check the authenticated roles and the device health after exit.
Do not infer that an unselected role has passed a test.

### Media and image checks

Wave serving uses the [resident device for compressed media](server.md).
Check token counts and reject an over-budget request while the model is
parked. Then submit a supported MP4 as the first request. Compare its
tokens to K = 0 on the same model, request text concurrently and retry
after disconnecting a stream. Verify the decoder selected in the logs.
Test frame lists and software-decoded images separately.

The SDK's [Queue 0 image API](https://github.com/Josephur/G2CFirm-SDK/tree/85e73a57932d8a5c06ec956d5baa628f02e89210/crates/g2cf-exec#whole-image-rotation)
requires its own process. Run `g2cf-rot image-sweep` offline, then run
the matching preflight with the process-local image set and override.
Acquire a fresh exclusive lease for each live check after the inference
owner exits.

| Image set | Override | Offline preflight | Live coverage |
| --- | --- | --- | --- |
| `rot-stock` | `rot.json` | `g2cf-rot --queue-preflight` | EXIF 6 and 8 in one pass, EXIF 3 in two |
| `rot-axes` | `rot-axes.json` | `g2cf-rot --axes-preflight` | EXIF 1 through 8 in one pass with `with_axes_queue` |

For a Gaudium comparison, use the same decoded RGB8 buffer for both
paths. Compare `Queue::rotate` to `vision::decode::apply_orientation`
for each supported orientation. Check the output dimensions and every channel. Include
non-square images and padded strides. Check `ImagePlan::jobs` against
`Queue::remaining_jobs` before submitting. Compare default batching to
`set_transfer_batching(false)` on a fresh queue, set before reading its
budget. The server continues to apply orientation on the host.

The SDK JPEG pilot runs in simulation. A native Y8 comparison requires a
decoder that delivers a packed grayscale frame directly. Record RGB
channel extraction, luma-plane selection and software fallback separately.

### Direct-SCAL

Use the MME-only SCAL configuration for `SCAL_CFG_OVERRIDE_PATH` and the
matching image directory for `HABANA_SCAL_BIN_PATH`. The Reports reader
requires its own image. Supply the verified H6 coefficients separately.

`--q3-direct` with Qwen3.6-35B-A3B needs the same configuration and Reports
image, because its experts are routed. The other `--q3-direct` models need the
stock ones. A server that runs both names the Reports profile in
`GAUDIUM_DIRECT_ROUTED_PROFILE`: a directory with that configuration as
`config.json` and the images in `images/`. Context radar, mind reader and
observatory need the Gaudium NIC image in that directory as well (a
`--q4-direct-nic` profile has both), beside `--direct-nic` for the server.
Beside other models this model runs without them where that image is missing:
one line of the log and `/props` name what to add. A server of this model
alone does not start with a display it cannot show.

On several lanes this model runs a step of all lanes as one program, and has a
step of its own for each lane that is the only one with a reply to write, over
views of 4 pages (16,384 positions) and more. These programs need the 224 MiB
of commands described below for Inkling 2, and take 96 MiB more HBM. Without
the larger area, or where the pages end, a load leaves out the lanes' own steps
first, then shorter views, and last it runs a step in many programs, which is
correct but about twice as slow. This helps only where the commands have no
room: a load that takes more HBM than is free is refused, with the numbers. The
log line `[q3-batch]` names what it has. A load with a steering direction has no
steps of a lane alone.

Inkling 2 Mini (`--ik2-direct`) needs the same profile, and runs with or
without the NIC image in it, by the same rule. With that image and
`--direct-nic` it has the context radar, the mind reader and the observatory,
on one lane and on several. With several lanes it prepares steps for each lane
and for all of them, which takes more than the 128 MiB of commands of that
configuration. The server then gives its worker 224 MiB, at the cost of 96 MiB
of HBM. For a profile with the NIC image it makes a private copy in the
directory for temporary files, with the same checked images and the larger
command area. The worker checks the copy like any other profile, and the server
removes it when the worker has ended. A server that is killed leaves it, as
`gaudium-wide-*`. The next load that makes such a copy removes it, if the
process that made it is gone and nobody holds its lock (a folder of an older
version, which has no lock, after seven days). For a profile without the NIC
image, put the SDK's configuration with the larger area beside it as
`config-wide.json`. Without that file such a load prepares its programs again
more often and is slower.

Past the first 3,072 positions a step of this model (one row, or the eight
rows that verify a DFlash2 block) is two programs:
the whole step with its attention over the first groups of 16,384 positions,
and the readout. A load prepares the program over its whole context first, so
every position has one, and then those over fewer groups, which take less
time, while command pages and run tables last. Its log names the numbers of
groups it has and those it left out. A step then runs the next larger one. If
the first does not fit, the load keeps a separate program for each layer and
group.

```sh
gaudium --generate --q4-direct "$H6" --q4-direct-g2r1 reports \
  --q4-direct-plan token --model "$MODEL" --kernels "$KERNELS" \
  --precision bf16 --max-ctx 4096 --chat --no-think --temperature 0 \
  --seed 0 --prompt-file "$PROMPT" --max-new 128 --dump-tokens
```

The [single token program](measurements/qwen4-direct-token/README.md)
uses one submission. With Reports, `windowed`
and `tpc-trains` use `run_sequence_streamed`. Rows requested with
`--profile-steps` use traced submissions. Check the unprofiled rows
after the trace too. A sampled request reads the complete BF16 logits
row back to the host. The greedy path still reads just the selected
token unless a diagnostic, teacher-forcing or logprob request needs more.

When serving, Direct exposes its prefill progress and per-token launch
feed to the HTTP writer. The owner finishes each device step before
passing the token to the writer. It waits for the callback before
reporting a later launch when a listener is attached. This also lets
a disconnect observed by the callback cancel the next step. Inspect
`timings.launches`, `gaudium.steps` and `gaudium.aseq` on an ordinary
single-choice reply. Each K = 0 launch after the first token adds
one zero to `aseq`. The CLI keeps its buffered token channel when
there is no listener.

### Isolating prefill from decode

Use `--q4-save-prefill` with greedy BF16 Direct text generation, then
`--q4-resume-prefill` in a new Direct process on the same checkpoint.
Both need Qwen4-35B-A3B, K = 0, a single lane and context 4,096. Keep the
checkpoint, prompt IDs and sampling parameters fixed. Save each distinct
prompt once per directory.

```sh
# 1. Save Direct prefill state under one exclusive lease
gaudium --generate --h6 "$H6" --q4-direct-g2r1 reports --q4-direct-plan token \
  --model "$MODEL" --kernels "$KERNELS" --precision bf16 --max-ctx 4096 \
  --chat --no-think --temperature 0 --seed 0 --prompt-file "$PROMPT" \
  --max-new 128 --dump-tokens --q4-save-prefill "$STATE"

# 2. After lease release, restore and verify identical generation under a fresh lease
gaudium --generate --h6 "$H6" --q4-direct-g2r1 reports --q4-direct-plan token \
  --model "$MODEL" --kernels "$KERNELS" --precision bf16 --max-ctx 4096 \
  --chat --no-think --temperature 0 --seed 0 --prompt-file "$PROMPT" \
  --max-new 128 --dump-tokens --q4-resume-prefill "$STATE"
```

*Historical Wave cross-check (pre-Direct builds prior to #787 / #795 only):*
Wave and Direct kept recurrent state in different forms, so cross-backend
comparisons used a pre-Direct build with `--mme-firmware "$MME" --mme-buckets-v2`
and a separate state directory per backend. `--mme-buckets-v2` is retired on
current Direct builds.

Only restore trusted, private files. The archive carries the last
residual, recurrent state and live cache rows. Each backend verifies the
archive and computes the first prediction again. Compare all generated
IDs, starting with that prediction. Repeat in the opposite direction
and compare each resumed run to the backend that wrote the archive.
This separates a difference in the two prefill paths from a difference
in subsequent generation. Measure native latency in fresh runs without
either option. Capture and restore include host transfers and file I/O.

For an offline greedy comparison, enable `--dump-prompt-ids` and
`--dump-tokens` on both processes and capture their standard error.
After checking both exit statuses, pass the Wave log first regardless
of which process wrote the state. Set `--prompts` to the number of
distinct prompts in each run.

```sh
python3 tools/quality/check_direct.py --prompts 1 wave.log direct.log
```

Add `--sample-check` to both single-lane K = 0 commands for a diagnostic
run. Wave and Direct compare the device prediction with a host argmax
over the raw logits before applying any masks or forced token. Confirm
one checked row per generated token and zero mismatches. Keep these
full-row transfers out of throughput measurements.

### Comparing independent prompts (historical pre-Direct builds)

*The Wave `--q4-step-prefill` path is retired on current Direct builds; this
comparison applies only to pre-Direct Wave builds (prior to #787 / #795).*

For a second comparison on a pre-Direct Wave build, add `--q4-step-prefill`
to use the entire K = 0 decode graph for each prompt token. This includes
the prediction head. The final launch supplies both the residual and the
first prediction. The ordinary `--prefill tile=1` still uses separate layer
recipes and a separate readout. It answers a different question.

Enable `--verbose --sample-check --dump-prompt-ids --dump-tokens` and
`--q4-save-prefill` on **both** processes. Give each command a different
new directory to create. Omit `--q4-resume-prefill` on both. After
successful exit, pass the two logs and the expected number of prompts.

```sh
python3 tools/quality/check_direct.py --fresh 1 wave.log direct.log
```

The checker requires one Wave launch per input token and compares the
input IDs, the checksum covering the checkpoint identity, prompt and
packed state, all generated IDs and both host argmax checks. It rejects
restored or forced requests. Keep the logs private even after deleting
the state files. Use regular tiled Wave prefill for normal serving and
time each backend with its native prompt processing separately.

### Serving Qwen4 text

With the same external lease, process environment and G2R1 Reports
image set as the generation example, start an isolated server on an
unused loopback port. Keep the lease for the whole process lifetime.

```sh
gaudium --serve --q4-direct "$H6" --q4-direct-g2r1 reports \
  --q4-direct-plan token --model "q4=$MODEL" --kernels "$KERNELS" \
  --max-ctx 4096 --host 127.0.0.1 --port "$PORT" --no-vision
```

The two selectors are the defaults and can be left out. The server runs the
model in its own worker, as an alias selected with `--q4-direct-model` does,
so it takes the same contexts, images and prompt reuse. Another plan or
reader runs the diagnostic engine that reads one row a step, at 4096 text
positions.

Concurrent clients queue for one lane. The engine reads the full logits row
for sampling, penalties, constraints and log probabilities. Simple
greedy generation reads the winning token. A request whose grammar and
token bans leave no valid continuation fails independently.

Start with `--serve` unless requesting the optional NIC taps described
below. Use the same profile and lease for the entire server process.
A client may disconnect mid-stream. SIGTERM asks the active request to stop between completed rows. Wait for the
server to report card release and exit successfully before releasing
the lease. A failed close prevents the server from reusing the device.

The CLI registers `signals::reassert` with the SDK before using SCAL.
The SDK calls it after loader and device operations, including failures.
The callback preserves the stop flag and restores ignored SIGPIPE.
Normal server startup calls `signals::install` once. Calling it again in
the callback would clear a pending shutdown. Synapse and media operations
outside the SDK retain their own handler restoration.

Library users should call `gaudium::signals::register_direct()` before
their first SCAL operation. Repeated calls reuse the registration. A
conflicting hook or an earlier callback failure fails startup. This is a
post-call hook. A signal arriving inside a vendor call can still reach
that library's handler.

Standalone probes and replays install handlers before preflight. V5
finishes the active program before honoring a stop. The stock expert
replays call SCAL directly through function pointers and restore the
handlers after those calls. The SDK manages the higher-level sessions.

#### Compare HTTP serving outputs

Start the Direct server under an exclusive lease (with `--prefix-cache 0`
when checking uncached per-request outputs):

```sh
gaudium --serve --model "q4=$MODEL" --kernels "$KERNELS" --h6 "$H6" \
  --max-ctx 4096 --prefix-cache 0 --host 127.0.0.1 --port "$PORT" --no-vision
```

*Historical Wave HTTP comparison (pre-Direct builds prior to #787 / #795 only):*
Older pre-Direct builds compared Direct against a separate Wave server started
with `--no-comm-layer --mme-firmware "$MME" --mme-buckets-v2 --serve --q4-step-prefill`
(both retired on current Direct builds).

Request `gaudium_return_tokens` on both control and candidate servers. Compare every choice,
including tools and constrained replies. Check the final stream event
against its saved response and count the token list once. For seeded
sampling, repeat a seed after an intervening request. Compare log
probabilities and the text-only response formats separately.

Keep a private directory per run. Save each JSON request as
`name.request.json` and its reply as `name.json`, using the same name
in both directories. For a streaming chat or completion, save the raw
`data:` lines, including `[DONE]`, in `name.sse` and the final JSON
event in `name.json`. Preserve all frames for multiple choices. The
final event has the finish reason of the last choice and the returned
IDs of every choice. Use nonstreaming requests for Messages and
Responses. Check the directories offline from the repository root.

```sh
python3 tools/quality/check_serving.py "$CONTROL" "$CANDIDATE"
```

The checker compares the requests, model names, every choice's IDs,
text, tool functions, log probabilities and embedding vectors. It
reconstructs streamed content even if the chunk boundaries differ.
`returned_ids` includes the primary array and all additional choices.
`stream_ids_rechecked` counts the IDs verified again against the wire.
Messages and Responses count as text checks. Timings, cache hits and
generated request IDs can vary across runs.

To test streaming against nonstreaming replies, repeat each request
with the same seed and generation options. Name the two cases
`name-ref` and `name-sse`. For example, the second case has
`name-sse.request.json`, `name-sse.json` and `name-sse.sse`.

```sh
python3 tools/quality/check_serving.py --stream-pairs "$CONTROL" "$CANDIDATE"
```

With this option each case needs both forms. A single directory also
works. The checker assembles tool arguments by call index, keeps each
choice's reasoning and content in order and checks one log probability
per generated token when requested. It compares both chat and text
completion formats. A plain request and a streaming request each
count once. Rechecking a final stream event adds no output tokens.

For single-choice streams that expose complete launch timings, also run

```sh
python3 tools/quality/check_serving.py --check-steps "$CANDIDATE"
```

Use uninterrupted replies and a prompt that produces visible draft pieces
when testing `gaudium_ghost`. The checker reconciles each launch with the
final `aseq` and token IDs. It checks draft width, remaining space, accepted
pieces and rejected pieces for previews sent on their own or with the
previous step. Preview pieces never add to the output count. Test resumed
thinking and streams with several choices separately.

### NIC discovery and readouts on Direct-SCAL

This opt-in path uses the SDK's stock scheduler. It authenticates the
Gaudium scale-up image at boot and leaves the scale-out slot stock.
Ordinary Direct-SCAL runs keep both stock slots. A private deployment
alone selects read-only discovery. Qwen4's token schedule can also run
Context Radar and Mind Reader after discovery. For a single asynchronous
collector on the token plan or Direct DSpine, see the
[inference observatory](observatory.md). Its observer image covers all
three features. Use Wave for recording,
steering, live weight changes and the circuit breaker.

Set `PROFILE` to a new absolute directory beneath a private, trusted
parent outside the checkout. Use a pinned standalone MME and one of the
Gaudium NIC releases accepted by the engine. Stage and verify without
opening the card.

```sh
gaudium --q4-nic-profile stage "$MME" "$NIC" "$PROFILE"
with_profile() (
    unset HABANA_SCAL_DEBUG_BIN_PATH
    export HABANA_SHIM_DISABLE=1
    export SCAL_CFG_OVERRIDE_PATH="$PROFILE/config.json"
    export HABANA_SCAL_BIN_PATH="$PROFILE/images"
    "$@"
)
with_profile gaudium --q4-nic-profile preflight "$PROFILE"
```

In a fresh leased process, run the probe. It installs the verified H6
table and checks both ends of four independent 8 MiB HBM segments.
Release the lease before the next invocation.

```sh
with_profile gaudium --q4-nic-profile probe "$PROFILE" "$H6"
```

For real decoding, use a Reports profile with the token command above,
prepend `with_profile` and pass `--q4-direct-nic "$PROFILE"`.
A Compact profile accepts the original Compact reader. SRAM B is
probe-only here. Each process reconstructs the plan from independently
pinned digests and verifies the manifest, patch, image set, stock links
and active paths. Keep the directory private and unchanged until the
owner closes. Remove the private copy afterwards.

For each physical ARC in the selected cluster the owner checks the
release, the running state, canary, expected role and ARC number in both
samples. It rejects missing heartbeat progress, any prior requests or
configuration, a changed boot timestamp and nonzero fault registers.

For synchronous readouts, request radar, probes or both before the mode.
Use a fresh external lease and the Reports image. Supply a probe file
trained for the model's layer and all four residual streams, with 8192
BF16 values per row on Qwen4-35B-A3B. A probe file made for another
checkpoint is not used: the server makes this model's own probes at its
first load (`docs/mind-reader.md`). To name a file for one model and fail
on a mismatch, use `--mind-reader q4="$PROBES"`. Keep `--nic-firmware` and `--no-comm-layer` for Wave.

```sh
with_profile gaudium --context-radar --mind-reader "$PROBES" --serve \
  --q4-direct "$H6" --q4-direct-g2r1 reports --q4-direct-plan token \
  --q4-direct-nic "$PROFILE" --model "q4=$MODEL" --kernels "$KERNELS" \
  --precision q4=bf16 --max-ctx 4096 --host 127.0.0.1 --port "$PORT" --no-vision
```

From another shell, check actual readouts on a synthetic prompt. This
compares token IDs against a second greedy stream that declines the taps.
For radar alone, omit `--mind-reader "$PROBES"` from startup and add
`--expect radar` to the checker.

```sh
python3 tools/nic_insight/check_stream.py --url "http://127.0.0.1:$PORT" \
  --model q4 --precision bf16 --lines 12 --max-tokens 16
```

The first prediction comes from prefill. Each subsequent step reads the
previous generated token. Radar needs a complete summary chunk and at
least two chunks for visible heat variation. The NIC reads committed
keys in place before the owner can advance the cache. The owner keeps
the query and hidden rows in private HBM until acknowledgment.

The Direct server can [run Radar scoring and probe evaluation alongside
the next step](measurements/direct-readouts/README.md#overlapping-radar-scoring).
If both copies do not fit together, Radar finishes before the hidden
rows reuse the space. On failure, the owner waits for outstanding reads
to settle before releasing the allocation. Keep the card lease until
teardown finishes.

### Serving a Direct alias alongside Wave

Keep every existing Wave `--model` entry. Add a separate text-only
Qwen4 alias and select **its served ID** with `--q4-direct-model`.
The selection is independent of the model directory. Requests for the
original ID still use Wave even when both IDs share a checkpoint.
The single-model Direct command above continues to work without the
alias selector.

Keep the usual Wave environment and options on the server. Stage the
private Reports and NIC profile as above. Give the service a verified
H6 file or an open, inherited descriptor that remains readable for
the service's lifetime. The following example uses a queue-managed
service and two aliases. The queue tool and state directory must be
available to the service. An externally leased service can instead
keep its existing grant for its whole lifetime.

```sh
gaudium --no-comm-layer --nic-firmware "$NIC" --mme-firmware "$WAVE_MME" \
  --context-radar --mind-reader "$WAVE_PROBES" --mind-reader "q4-direct=$Q4_PROBES" \
  --serve --model "ordinary=$WAVE_MODEL" --model "q4-direct=$MODEL" \
  --kernels "$KERNELS" --card-queue "$QUEUE_TOOL" --card-queue-dir "$QUEUE_DIR" \
  --card-owner "$OWNER" --host 127.0.0.1 --port "$PORT" --lazy \
  --model-ctx q4-direct=4096 --parallel q4-direct=1 --model-vision q4-direct=off \
  --precision q4-direct=bf16 --q4-direct-model q4-direct --q4-direct "$H6" \
  --q4-direct-g2r1 reports --q4-direct-plan token --q4-direct-nic "$PROFILE"
```

The example uses the BF16 Qwen4-35B-A3B checkpoint, one text lane and
4096 positions. Keep steering and weight patches off. Without a drafter
it reads the prompt in wide tiles and runs one target row per decode
step. To serve [DFlash2](measurements/qwen4-direct-dflash2/README.md)
on this ID, add `--draft-model "q4-direct=$DRAFT"`, where `DRAFT` is the
matching BF16 DFlash2 checkpoint. To offer both paths, give the second
model its own ID and repeat the per-ID options and `--q4-direct-model`.
Only the ID with the draft checkpoint uses DFlash2.

This ID also takes `--precision q4-direct=fp8` or `fp8-all`, with
`--fp8-cache q4-direct=<dir>` for the converted codes. For Qwen4 `fp8` converts
the routed experts only and needs no table (`hybrid-moe-fp8` is another name
for it). `fp8-all` converts the dense projections too and needs
`--fp8-act q4-direct=<table>`, the activation scales that
`gaudium --fp8-calibrate ... --q4-direct <H6>` measures. A table of the graph
engine serves too. K/V, recurrent state, the prediction head and the drafter
stay BF16. Both run on one lane or several, and the table can
[keep single matrices in BF16](quality.md).

`MODEL` may also be the FP8 release of the model, Qwen4-35B-A3B-FP8. It has
the routed experts and the n-gram table in FP8 and everything else in BF16.
Its experts run in FP8 by default, without `--precision` or a table.
`--precision q4-direct=bf16` turns them into BF16 while loading, `fp8-all`
also converts the dense projections and needs the activation table. The
[release compared with BF16](measurements/qwen4-direct-token/precision.md#the-fp8-release-of-the-model)
passes the same quality bars.

BF16 is the default. Neither FP8 form loses anything measurable on 1,910
published tasks, but replies differ from BF16's. `fp8` stays closer to them: it
picks another next token at 6.1 % of the positions, `fp8-all` at 7.2 %. It takes
30.1 GiB less card memory than BF16, `fp8-all` 33.4 GiB less. See the
[measurements](measurements/qwen4-direct-token/precision.md#fp8-on-1910-published-tasks).

It also takes images and larger
contexts in multiples of 4096. `--model-vision q4-direct=4096` encodes
images of up to 4096 patches on the card and `q4-direct=host` on the host.
Check the [memory plan](measurements/dfusion/direct.md#startup-and-checkpoint-compatibility)
before selecting the maximum.

* Greedy and sampled requests can preview drafts with `gaudium_ghost`. The verifier
  chooses 1, 3 or 7 proposals per step. The worker commits only the
  matching prefix and the next target token, respecting EOS and the
  remaining output budget.
* For [seeded sampling](measurements/qwen4-direct-sampling/README.md),
  the parent picks from one verified target row at a time. Each pick
  uses the same seed and position as K=0. A mismatch ends the block.
  Only committed rows advance the lane and feed optional readouts.
* Penalties, `logit_bias` and grammars keep the drafter: the parent
  picks each verified row with the request's picker, from the row's
  top-64 shortlist when that proves the whole row's pick and from the
  full row otherwise ([how](server.md)). A mismatch ends the block, as for sampling.
* Forced tokens and log probabilities use K=0.
  Set `gaudium_method` to `"0"` to disable speculation explicitly.
  With several lanes, leave drafting on for chats and mixed traffic: it writes more tokens in total
  while the lanes stay busy. Turn it off for a job that fills every lane at once with replies of
  equal length and then waits for all of them. Drafted lanes finish at different times, so the last
  replies share a step that is half empty: eight replies of 400 tokens on eight lanes were done 6 to
  8 % sooner without drafts in BF16, and about 10 % in FP8. The tokens are the same either way.
  The prompt is read [in blocks](measurements/qwen4-direct-prompt/README.md)
  at K=0 too. The available prompt widths depend on the context plan.
* Radar and probes are optional. A probe file for this ID overrides the
  default. Check the stream as above with `--model q4-direct`. Turning off
  `gaudium_insight` skips both readouts. The [Observatory](observatory.md)
  has its own capture setting.

The one public server serializes model changes. It closes the previous
owner, checks the grant and starts a fresh child for a selected ID.
Only the child has the Direct image paths. It has no listening port.
Before reusing the card, the server waits for confirmed teardown and
process exit. A missing close receipt or an abnormal exit blocks reuse.
An unsuccessful Direct load never silently changes the requested backend.
To keep serving on Wave, use an original alias following a clean close.
Remove the additional model, its options and its Direct selectors to
return to the prior Wave-only command.

The HTTP parent owns the queue ticket. Each Direct worker publishes
its own engine record before opening SCAL and keeps it until the
device closes. On a dashboard, match the worker PID during model
loading and generation. Weight upload progress counts completed
copies. The parent continues to report per-request progress to clients.

### Qwen3.8 Direct DSpine

See the [one-lane DSpine and K=0 measurements](measurements/qwen38-direct/README.md)
for latency, throughput, memory and quality across the two backends.
The [long-context measurements](measurements/direct-long-context/README.md)
include fresh prompts at four lengths and the early stopping procedure.
The [512-row prompt tile measurements](measurements/direct-prompt-tiles/README.md)
cover the current FP8 prompt path, its accuracy and its memory.

Use a matching dense Qwen3.8-27B checkpoint and a 16-row DSpine drafter.
The target keeps a BF16 readout and KV, with recurrent state in FP32.
The FP8 target selects the FP8 drafter and draft readout. Supply the
per-model activation scales and the corresponding packed weight cache.
The BF16 target uses a BF16 drafter. Both paths can verify 7 or 15 drafts.
An FP8 Qwen3-8B runs its drafter in FP8 when the drafter has an activation
table, else in BF16. The load log says so. The layers its own table marks
`bf16` keep their feed-forward block in BF16. With `--parallel` Qwen3-8B runs
its lanes in either format, up to 8 of them with a drafter, each up to 131,072
positions as one lane does.
With FP8 weights either Qwen3 model keeps its keys in BF16 and its values in
FP8, on one lane and on several. `--kv-cache <id>=bf16` keeps the values in BF16
too, and `--kv-cache <id>=fp8` both in FP8. Muse Glimmer takes `bf16` and
`bf16-fp8` alike; more than 16 lanes of up to 8,192 positions, which attend in
one shot, keep BF16 values. The load log, `GET /slots` and the model description
name the format. A prompt saved in one is not read in another.
The lanes of either Qwen3 model read a prompt in the tiles one lane reads it
in, up to 512 tokens each, with a decode step of the other lanes after every
tile. The tiles run on caches of their own, one lane's K/V beside those of
the lanes, and a prompt read to its end is copied into its lane. A lane keeps
the rows of its last prompt for the next request (`--prefix-cache 0`: none). A
context that does not fit is refused at load with the bytes it needs and the
largest one that fits.
The lanes of Qwen3.8-27B, Muse Glimmer and Gemma 4 read images and videos as
one lane does, encoded on the card or, but for Gemma 4, on the host
(`--model-vision id=<N>` or `host`). Those of Gemma 4 E2B, E4B and 12B take
audio clips too.
The card encodes an image or a clip between two steps of the other lanes, just
before the tile that holds its rows. The host encodes it beside the card, and
the other lanes go on writing meanwhile. A chat with the same images goes on from
the rows its lane keeps, and every reply has the tokens it has alone. Muse
Glimmer's lanes take images where they read prompts in tiles (up to 16 lanes,
or more than 8,192 tokens a lane). Beside a request with an image of 3,960
patches encoded on the card, a reply on another lane waited at most 0.41 s for
a token on Qwen3.8-27B and 0.52 s on Muse Glimmer, most of it in the encoder
(BF16, four lanes, measured). Encoded on the host, the same image takes many
seconds, and the longest wait of the other reply was 0.04 s (Muse Glimmer).
Gemma 4 makes at most 280 tokens of an image: beside the largest one, a video
and a clip, a reply on another lane waited at most 0.07 s for a token on E4B,
0.11 s on 12B (both four lanes) and 0.25 s on 31B (two lanes, no clip; BF16).
Choose `--max-ctx 262144` for the full checkpoint or `--max-ctx 4096`
for a smaller allocation. The server reserves 128 positions for verification.
The prompt and reply together can use 262,016 or 3,968 tokens respectively.
Visual tokens count towards the same limit. Both sizes support the host
vision tower, seeded sampling, draft previews and optional NIC readouts.

The full target keeps 16 GiB of keys and values in HBM. Each of its
16 attention layers has 64 pages of 4,096 positions. After the first
page, each query reads the entire causal prefix in groups of four pages.
The reduction combines the partial values using their maxima and sums.
A shared workspace holds partial results and row statistics while each
layer runs. Wider prompt and decode programs read the KV pages in place.
For 64- and 128-row prompt tails the engine stages one group at a time.

Both precisions store BF16 keys and values. Beyond the first page, and
in every 512-row tile, the FP8 target's prompt path scales queries
before the score product, keeps BF16 scores and converts probabilities
and values to FP8 for the value product. It keeps a 4 GiB FP8 copy of
the values, so a 512-row tile converts only its own rows. BF16 weights
use FP32 scores and a BF16 value product. Both accumulate page results
in FP32. Decode and verification always use the FP32 score path. These
prompt arithmetic choices can change a generated sequence relative to
other backends. The drafter uses its own 8,192-position sliding window.
It proposes tokens while the target still verifies against the entire
prefix.

DSpine and K=0 share the same prompt calculation. At 262,144 positions
the FP8 target processes every full, aligned block of 512 prompt rows
as one tile, from the first row and also with images. Two consecutive
full tiles run one layer apart. The rest of the prompt uses the smaller
tiles below, so lengths that are not a multiple of 512 take slightly
longer. Rounding differs from 256-row tiles and can change the wording
of a long reply. `GAUDIUM_DIRECT_EARLY_TILES=0` restores 256-row tiles
for the first 4,096 rows and is slower. See the
[speed, accuracy and memory results](measurements/direct-prompt-tiles/README.md).

Otherwise Direct divides the prompt into tiles of 64, 128 or 256 rows.
This covers BF16, the 4,096-position configuration and the last rows of
an FP8 prompt. An unpaired first tile of 128 or 256 rows with at least
three quarters of its rows filled uses
[batched FP32 matrix products](measurements/direct-prompt/README.md).
These operate on all 48 DeltaNet heads in 64-row chunks. The state
updates run in order. The change in rounding can affect subsequent
tokens compared with the earlier serial calculation.

Within the first 4,096 text positions, Direct can start a second
256-row tile while the first is still moving through the layers. In FP8, the first tile
of a pair uses batched products. The second does too when at least 192
of its rows are valid. In BF16, both tiles use batched products when
the second has at least 224 valid rows. Both use the serial recurrence
below that threshold. Images and positions beyond the first page use
single tiles. In the 262,144-position configuration, single 256-row tiles
using the full attention view run the 48-head batched recurrence and
reuse SRAM for projection inputs after each layer drains. The remaining
trailing tiles use the serial recurrence. Padding never advances the
token position.

Rebuild the kernel package with the executable. Direct DSpine sizes
command memory at model load. It first reserves every program needed
for the selected context, then chooses sets of shorter attention programs that fit
the available stock MME pool. A shorter program reads less of the KV
cache. The worker uses the narrowest available program that covers the
entire step, including its padded rows. A smaller pool therefore has
the same context limit.

The budget includes kernel code, alignment and setup. Allocation stops
when the selected programs fit, up to 128 MiB including setup. Verbose
startup logs show the selected set and page counts. The parent checks
the worker's itemized allocation against its preflight estimates.
The Qwen4 Compact and Reports profiles keep their 64 MiB limit.

Ordinary seeded sampling runs on the card. For constrained JSON, tool arguments, penalties or log
probabilities, the host reads the required target rows. DSpine still
verifies the selected tokens. Set `gaudium_method` to `"0"` to disable
drafting for one request.

With `--serve`, a positive `--prefix-cache` reserves one HBM slot per
resident Direct DSpine model. The slot holds the full state at the end
of the last eligible text prompt. A repeat reuses this state. A longer
prompt can resume there if it starts with the same token IDs and the
remaining tiles fit. An extension can change which tiles use batched
arithmetic. Direct reuses a prefix only if the new prompt would have
computed the same state from scratch. The slot can also hold three
intermediate states at 512-token boundaries. If the last state is
incompatible or the prompt was edited, Direct resumes from the latest
shared boundary it still holds, or starts over. At least one fresh row
must follow an intermediate state to produce the first prediction. The server reports
the number of reused tokens in its progress and timing events.

An entry saved by K=0 lacks the draft context, so a subsequent DSpine
request recomputes it. Images and requests with `cache_prompt: false`
bypass the slot. In the full-context layout the target reuses the
prefix in place. A request that overwrites any part of the saved prefix
invalidates it before writing, including an image or uncached request.
Use `--prefix-cache 0` to skip the allocation.

With Radar active, the NIC can summarize completed key chunks while
the engine works on the next prompt tile. Only complete, acknowledged
chunks inside a restored prefix survive a cache hit. Every request gets
fresh query scores and Mind Reader rows.

For a private NIC deployment, stage the Gaudium image alongside stock
compute firmware. Use a fresh directory separate from the Qwen4 profile.
One such profile serves every Direct backend on the stock compute
firmware (`--q3-direct`, `--mg-direct`): pass it once as `--direct-nic`.
`--q3-nic-profile` and `--q3-direct-nic` are the older spellings and still
work for Qwen 3.8 alone.

```sh
gaudium --direct-nic-profile stage "$NIC" "$DS_PROFILE"
(
    unset HABANA_SCAL_DEBUG_BIN_PATH
    export HABANA_SHIM_DISABLE=1
    export SCAL_CFG_OVERRIDE_PATH="$DS_PROFILE/config.json"
    export HABANA_SCAL_BIN_PATH="$DS_PROFILE/images"
    gaudium --direct-nic-profile preflight "$DS_PROFILE"
)
```

For a queued server, keep its Wave configuration, set `--context-radar`
and the desired `--mind-reader` probe files, and include these arguments.
Use the same H6 source for the lifetime of the server. The parent passes
the appropriate profile to each Direct worker. Leave the Wave environment
on the parent.

```sh
--q3-direct "$H6" --direct-nic "$DS_PROFILE" \
--model "ds-fp8=$FP8_MODEL" --q3-direct-model ds-fp8 \
--model-ctx ds-fp8=262144 --parallel ds-fp8=1 --model-vision ds-fp8=4096 \
--precision ds-fp8=fp8 --draft-model "ds-fp8=$DSPINE" \
--fp8-act "ds-fp8=$ACT_SCALES" --fp8-cache "ds-fp8=$FP8_CACHE" \
--model "ds-bf16=$BF16_MODEL" --q3-direct-model ds-bf16 \
--model-ctx ds-bf16=262144 --parallel ds-bf16=1 --model-vision ds-bf16=4096 \
--precision ds-bf16=bf16 --draft-model "ds-bf16=$DSPINE"
```

Place the preferred ID first in the model list for a cold start. Requests
without a model select the resident model when one is loaded. Explicit
model IDs take precedence. `--model-vision id=<N>` encodes images of up to
`N` patches (at most 8192) on the card, `id=host` encodes them on the CPU, and
`id=off` serves text only. Select a Wave ID for concurrent lanes, independent prefix
slots for several prompts, steering or live weight changes.

To check a release, send a greedy and a fixed-seed sampled request to each
Direct ID. Repeat with `"gaudium_method":"0"` and compare the generated
token IDs at the same precision. Also check that the DSpine run proposed
and accepted actual drafts. Set `gaudium_insight` to false to check the
same input without NIC readouts. With previews enabled, count only the
committed output tokens. Radar and probe rows correspond to committed
inputs, so a 40-token reply can have 39 probe rows.

To compare two builds, run the [prefill check](../tools/bench/direct_prefill.py)
once per build with the same model settings. For example, from the
repository root with the FP8 alias above, use

```sh
python3 tools/bench/direct_prefill.py --server "$BASE" --model ds-fp8 \
    --insight --output baseline.jsonl
python3 tools/bench/direct_prefill.py --server "$BASE" --model ds-fp8 \
    --insight --output candidate.jsonl --reference baseline.jsonl
```

The check uses fresh prompts with three codes placed near the start,
middle and end. It tests 8,181, 8,192, 32,768, 131,072 and 261,984
input tokens, leaving 32 for the reply and 128 for verification. With a
reference, it compares elapsed prefill times at matching input positions.
After 8,192 tokens a regression over 8% that persists for 2,048 more
tokens closes the response and stops the series. A completed miss or
regression also stops the next size. Partial measurements never count as
completed prompts. Use `--slack` to change the allowed fraction.

### V5 qualification

Use the separate `combined.json` override and one complete, matching V5
image set. Run the SDK preflight and the live audit for Compact, or the
SRAM preflight and live SRAM probe for SRAM B. Release the card between
live commands. The V5 commands take no Wave, NIC or G2R1 flags.

1. Produce a layer-zero capture by setting `GAUDIUM_Q4_CAPTURE_W12` to
   a new private file for one ordinary BF16 Wave `--generate` run
   with no drafter. Generate at least two tokens so a decode step runs.
2. In a fresh V5 Compact process, run
   `gaudium --q4-v5-experts hbm "$EXPERTS" "$KERNELS"`.
3. To check SRAM B, use its own four-image profile and run
   `gaudium --q4-v5-experts sram "$EXPERTS" "$KERNELS"`.
   The 32 MiB gate/up bank moves to SRAM. The 16 MiB down bank stays
   in HBM. The two Compact trains, SwiGLU, shared-branch reduction and
   gated eDMA feedback all run under one V5 owner. The test checks
   intermediate and final bytes, untouched inputs, guards, weight banks,
   feedback order and descriptor counts. Timing a repeated layer does
   not measure autoregressive token generation.
4. For the output head, add `--q4-save-readout "$ROWS"` to the Direct
   token command above. Capture one unforced greedy request of 1 to 128
   tokens. In a fresh V5 Compact process run
   `gaudium --q4-v5-readout "$ROWS" "$MODEL" "$KERNELS"`.
   The owner stages 60 full weight tiles and a final 2,560-column tile.
   It checks a digest of every 248,320-entry BF16 row and runs Gaudium's
   pinned argmax on the reconstructed rows. Timings with capture or
   readback enabled must be excluded from throughput comparisons.

## Comparing changes

First compare the generated IDs for each prompt. For a pin comparison,
keep the model, precision, prompt tokens, seed, context, schedule, wait
policy, kernels and firmware fixed. Alternate order across fresh grants,
warm both arms, and report decode time separately from prefill and load.
The [offline checker](../tools/bench/q4_direct_pair.py) accepts four logs
in ABBA order or eight in ABBA BAAB order. Use the [six prompt
procedure](measurements/qwen4-wave-mme/direct-g2r1.md) twice in each
process. Make each log after exit by joining the ARC check from stdout
and the verbose records from stderr. Keep every run separate.

The checker verifies both program parities, the reader and capabilities,
the plan, and every output ID including warmups. For the token schedule
it also checks the joined program and CPU spin settings. The second
pass summary excludes the first prompt. Verify the actual inputs, image
digests, lease and exit status separately. The memory report describes
the allocation plan. Record host peak RSS separately. Older logs leave
the streamed field unknown.

For a drafter compare against K = 0 at the same precision and seed. Check
that drafts actually ran and that some tokens were accepted. Compare
embedding arrays directly, including the order of batched results.

### Measuring reusable weights

Use the same stock MME and TPC graph, real inputs, completion policy and
output checks for every arm. First measure direct HBM. Warm each plan
and alternate the measurement order. Leave entry tracing off during timing.
Entry markers identify queue waits and cannot establish engine utilization.

- For reuse **across calls**, `prepare_weight_placement` uses the measured
  time of a fill and a resident call. Include the initial fill and any
  refills after the weight changes. Compare total times over the same
  number of calls, including the cost of the first use.
- For reuse **within a call**, `prepare_weight_staging` uses the measured
  duration of the whole graph. Include the eDMA copies on every invocation.
  Check the selected plan against the original HBM output and guard regions.
  Both selectors keep direct HBM on a tie.

The Qwen4 token graph includes routed Compact operations and leaves less
SRAM than even one 1 MiB router weight. Its existing placement stays in
force. A crossover for one output-head tile only applies to that tile,
graph and reuse count.
