# Qwen-Image 2.1 and Turbo

This experimental Linux x86-64 backend uses stock Direct-SCAL. With
`--kernels` or `GAUDIUM_KERNELS`, the card runs the matrix projections,
flow-transformer attention, head normalization and rotary embedding,
modulated LayerNorm, gated residuals, flow MLPs, Euler updates and the
optional vision tower. Seven pinned TPC programs support both projection
precisions. Single-lane flow also loads two head layout kernels and the
two range softmax kernels shared with the vision encoders.
Generation without a kernel directory uses the host flow reference with
Direct projections. A supplied directory must pass kernel validation.

The host prepares the text and image conditioning inputs, position angles,
time features and initial noise. Direct flow keeps the hidden rows, Q/K/V,
MLP intermediates and two alternating latent buffers in HBM. The final
latent returns to the host for VAE decoding and PNG formatting. The single-lane Turbo measurements below cover generation and editing.
Sustained serving and multi-lane performance remain unqualified.

For a single CLI render, `--image-latents <new.f32>` saves the final latent
before VAE rescaling as raw little-endian F32 rows of shape
`[height / 16, width / 16, 64]`. The CLI checks the grid and its finiteness
and logs load, conditioning, individual denoising steps, capture and decode
times in microseconds. The render timer excludes load, teardown and file writes.
Use separate new paths for the latent and the PNG. This diagnostic cannot
be combined with `--rapid-image`.

With Direct flow on a single lane, `GAUDIUM_DIRECT_STEP_PROF=1,1` marks
the second denoising step. The device totals include matrix, vector, joint
and neither-engine queue windows grouped by projection or kernel. The
instrumented host interval also includes marker overhead. Measure ordinary
latency separately.

## Checkpoint

Provide a local pipeline root, with the components from the same revision of
[base](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3)
or [Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b).
The loader uses component metadata and shapes. Directory names and aliases
do not select the schedule.

| Relative path | Required contents |
| --- | --- |
| `model_index.json` | QwenImage21Pipeline with the five declared components. Turbo also has eight decreasing `sample_sigmas`. |
| `processor/` | `tokenizer.json` and either `preprocessor_config.json` or the nested `image_processor` in `processor_config.json` |
| `text_encoder/` | `config.json` and `model.safetensors` or its index and shards, including Qwen3-VL vision and DeepStack weights |
| `transformer/` | `config.json` and `diffusion_pytorch_model.safetensors` or its index and shards, for the 32-block single-stream transformer |
| `vae/` | `config.json` including 64 means and standard deviations, and `diffusion_pytorch_model.safetensors` or its index and shards, for the four-channel encoder and decoder |
| `scheduler/` | `scheduler_config.json` for deterministic flow matching |

The loader accepts original F32 and BF16 VAE tensors. It preserves F32
biases and normalization gains on the host and rounds F32 convolution weights
to BF16 during upload in both precision modes.

An index is named by appending `.index.json` to the corresponding safetensors
filename. Include every referenced shard. The base text encoder has four
shards and Turbo has a single file. Both transformers have two shards.
Use `gaudium --inspect-model <pipeline>` to check the metadata and display
automatic precision and planned generation HBM with the Direct flow kernels
and without the optional vision tower. Inspection opens no device.

## Precision

- `bf16` requires BF16 input. The text and flow-transformer matrices use BF16.
- `fp8` converts BF16 dense matrices at load time or accepts native
  `F8_E4M3` and `F8_E4M3FN` matrices with the same names and shapes. Each
  optional scale replaces the `.weight` suffix with one of `.weight_scale_inv`,
  `.weight_scale` or `.scale_weight`. Values are positive BF16 or F32
  dequantization multipliers, scalar, per output row, or on a 128 by 128
  block grid. Omitted scales mean unit scale. Packing converts block scales
  and extended-range codes to device row scales. Activations are quantized
  per input row and the matrix result is BF16 before rescaling. Direct
  flow packs rows and applies row and channel scales on the card.
- `auto` selects FP8 when any supported dense matrix is native FP8 and BF16
  otherwise. Embeddings, learned normalization weights, vision and VAE
  weights stay BF16. Flow prefix keys and values use F32.

For a 512×512 RGB Turbo image at seed 42 and eight steps with F32 attention, converting to
FP8 reduced the one-lane generation plan from 35.20 to 22.11 GiB. It took
84.74 seconds to render compared with 76.62 seconds in BF16. Against the
same CPU reference the images scored 38.48 and 52.50 dB PSNR respectively.
Use FP8 to save memory. BF16 was faster and closer to the reference in
this test.

At the same seed, output size and step count, the single-lane BF16
attention screen measured the following render times on stock Direct.
The edit changed a red square to blue on white. PSNR compares each RGB
output to the independent CPU image, using the same resized input for
the edit. These are individual runs on separate cards.

| Turbo 512×512 | F32 attention | Matrix attention | F32 PSNR | Matrix PSNR |
| --- | ---: | ---: | ---: | ---: |
| Generation | 76.62 s | 42.33 s | 52.50 dB | 52.27 dB |
| Edit | 130.48 s | 56.20 s | 52.96 dB | 52.98 dB |

## Memory and conditioning

Before opening a device the owner budgets the packed text, transformer and
VAE matrices, projection panels, optional reference encoder and workspace,
alignment and stock runtime reserve. Direct flow adds 6,579,544,064 bytes
of workspace, 32,768 bytes of head norms and a 2 GiB conditioning bank for
32 blocks. FP8 also uses 5,898,496 bytes of resident flow channel scales. The largest attention panel holds 98,304 keys.

On a single lane the matrix engines compute target attention when the
rows tile evenly. Each head uses BF16 queries, keys, values and
probabilities, with F32 scores and output. FP8 projections restore F32
rows before the head split, so attention uses the same precision with
both weight formats. The range
softmax excludes padding. Up to 4,096 padded keys use rotating slots
in 36 MiB of reserved SRAM. Longer rows through 16,384 keys reuse the
inactive tail of the query buffer in HBM. Conditioning, larger key
counts, incompatible grids and multiple lanes keep the F32 running
softmax in tiles of up to 128 query rows. Set
`GAUDIUM_IMAGE_F32_ATTENTION=1` to use that path throughout.

For single-lane Direct flow, the loader places the FP8 channel scales in
one buffer. With resident conditioning, unmarked denoising steps reuse
programs within the render when the kernel, scalars, weights, layouts
and operand spans match. The time projection, latent input and Euler
update remain separate. The engine checks the lease and cancellation
before each program, releases the cache before decoding and returns
to one-off preparation if there are too few command pages. Set
`GAUDIUM_IMAGE_REPLAY=0` to disable both program reuse and the shared
scale allocation. Multiple lanes always use individual preparations
and scale allocations.

One server worker keeps the matrix weights and enabled vision tower resident
across requests for the same alias. It retains one complete conditioning
prefix. Up to 2,048 rows of keys and values per block stay in HBM with
Direct flow. Longer prefixes use a host cache and copy their fixed K/V
rows into the attention panels for each layer and step. The reference path
uses host memory. The cache key includes the framed token IDs, alpha mode and ordered SHA-384
digests of the original reference bytes. The worker fixes the checkpoint,
precision and kernel layout. A miss invalidates the old entry before writing
any new rows. A complete entry can be reused across output sizes, seeds
and step counts. Each request creates fresh noise, output and progress state.
No prompt cache survives an unload, alias change or worker restart.

## Generate and edit

Run under an authorized exclusive card grant. The output must be a new file.

```sh
gaudium --generate-image --model "$PIPELINE" --precision fp8 \
  --kernels "$GAUDIUM_KERNELS" --prompt 'A red kite above a field of white flowers' \
  --size 1024x1024 --seed 42 --output kite.png

gaudium --generate-image --model "$PIPELINE" --precision bf16 \
  --kernels "$GAUDIUM_KERNELS" --image kite.png --rgba \
  --prompt 'Isolate the kite as a sticker' --output sticker.png
```

Edits also require `GAUDIUM_H6` pointing to the matching SDK coefficient file
and the pinned Direct vision kernels. Repeat `--image` for up to ten PNG,
JPEG or WebP references. Each input is limited to 16 Mi pixels before
resizing and the vision processor targets at most 1 Mi pixels. White
compositing is confined to the vision input. The VAE receives RGBA.

Output sides must be multiples of 16 through 4096, with at most 5 Mi pixels
in total. The default is 1024 by 1024. Base uses 40 steps by default and
accepts 2 through 200. Turbo requires its saved eight steps. The seed defaults
to zero. `--rgba` adds a transparency instruction and preserves the predicted
alpha channel. The default PNG contains RGB.

The [model paper, sections 3.2 and 3.3](https://arxiv.org/abs/2612.18943)
describes the conditioning sequence and mask. Each text row sees its prefix.
Each reference image also sees its entire own block. The fixed prefix uses
time zero. Each noisy target attends to the cached prefix and all target
rows. Only this fixed conditioning sequence is reusable.

## Check program replay

The engine logs which path ran:

- Every load with Direct flow logs `image flow precision=P native_fp8=B
  lanes=N matrix_attention=B replay=B`.
- Every single-lane render, from the command or the server, logs `image
  replay programs=N command_pages=N hits=N replayed_steps=[N,...] late=N
  unkept=N capacity_fallback=B` when it releases its programs. `hits` counts runs of
  a program that was already prepared, also inside the first step.
  `replayed_steps` names the later steps that used every kept program,
  prepared none and finished, `[2,3,4,5,6,7,8]` of eight when all goes well.
  A step that a cancellation interrupts is not listed. `late` counts programs
  that a later step had to prepare, and `unkept` programs that found no room in the
  command pages and ran once. With `unkept` above zero, or after a shortage
  that ended replay, `capacity_fallback` is `true`. The picture is the same
  either way.
- Every group on several lanes logs `image group requests=N pictures=N
  cancelled=N failed=B` when it ends.
- Every request that reached the card's owner logs one last line, `image
  request run=ID model="ALIAS" size=WxH seed=N steps=N/N ended=E`. `E` is
  `complete`, `error`, or the first reason the server saw to stop the
  request: `client-cancelled` when that client closed its connection and no
  shutdown had been asked for, `shutdown`, or `stopped` for any other. What
  happens while the request cleans up does not change it. The prompt is
  never logged.

The lines of a request are written behind it, so they can follow the reply.

`tools/bench/image_replay_check.py` compares pictures and reads these lines.
Run it under an exclusive card grant with a new output directory. It exits
nonzero on the first check that fails and writes `results.json`. A server
that ends early, or whose last device close fails, also fails the run.
SIGTERM or an interrupt ends the run, after its engine has drained. With
`GAUDI_LIVE_DIR` set, the dashboard record of every card open must show it
loading and rendering after that open began.

```sh
python3 tools/bench/image_replay_check.py pair --engine gaudium \
  --kernels "$GAUDIUM_KERNELS" --model "$PIPELINE" --precision bf16 \
  --size 512x512 --out pair-bf16

python3 tools/bench/image_replay_check.py serve --engine gaudium \
  --kernels "$GAUDIUM_KERNELS" --models full="$PIPELINE":bf16 \
  --models compact="$PIPELINE":fp8 --image red-square \
  --expect square=pair-bf16 --out serve

python3 tools/bench/image_replay_check.py lanes --engine gaudium \
  --kernels "$GAUDIUM_KERNELS" --models full="$PIPELINE":bf16 --lanes 2 --out lanes
```

`pair` renders once with `GAUDIUM_IMAGE_REPLAY=0` and once with `1` and
requires equal final latents and PNGs. `serve` keeps one lane and covers
streaming, several grids in one load, a cancellation followed by another
grid, edits and a round trip between two aliases. `--expect` names the
directory of a passed `pair` run. The check reads both of its arms again and
refuses it unless replay was off in the control, the request was the same
and both loads and the alias agree in format, in native or converted FP8 and
in the kind of attention. One build must have made both pictures: the same
program file, running program and kernels. `results.json` keeps their
digests and lists the requests without a reference. `red-square` is a
built-in edit input. `lanes` compares pictures from a shared group with the
same requests alone, cancels one lane, cancels every request of a group and
reloads the worker. A cancellation counts only when the server's last line
for that request says `client-cancelled`.

A server returns pictures and no latents, so `serve` and `lanes` compare
PNGs only. The check does not cover native FP8 checkpoints, for which no
published file is known, nor the paired projections of the Rapid screen and
of `GAUDIUM_IMAGE_PAIR_QKV` and `GAUDIUM_IMAGE_PAIR_MLP`.

## Rapid image screen

Run the CLI under one exclusive grant with a complete pipeline and pinned
Direct kernels. Start with a short base run. Use eight steps for Turbo.

```sh
gaudium --generate-image --model "$PIPELINE" --precision bf16 \
  --kernels "$GAUDIUM_KERNELS" --prompt 'A red kite above a field of white flowers' \
  --size 128x128 --steps 2 --seed 42 --rapid-image both --output control.png
```

Select `flow` to pack each normalized tile once for Q/K/V and once for
the MLP gate and up projections. Each group runs in one checked program.
Its products use separate slices of the existing output panel and retain
their own FP8 channel scales. Convolution patches are always gathered
directly into padded BF16 upload rows for encoding and decoding, in normal
generation and HTTP serving as well as in the screen; this also applies to
the BF16 VAE in an FP8 pipeline (#679). Select `vae` to replay that served
packing: it runs the control's exact programs, so the verdict is
`duplicate-control` and timings are never ranked (#1465). Select `both`
to screen the `flow` pairing on top of the always-on packing; only the
flow part can win or lose.

The order is control, candidate, candidate, control, all in one load.
Each render starts with fresh conditioning and the same seed. Every replay
must match the first control's final latent digest and PNG bytes. A mismatch
aborts and drains the session. The output file contains the first control.
For a distinct candidate the screen stops after the first pair if it takes
over 10% longer, and shortlists only candidates saving more than 5% in
both orders.

Stderr reports the resolved precision, resident load time, counts of
completed projection groups and directly packed patch rows, conditioning,
each diffusion step, latent checksum, VAE plus PNG encoding, and total
render time in microseconds. The first step includes target preparation.
The total starts at prompt preparation and runs through PNG encoding,
including the checksum. Loading, reference file preprocessing and output
file I/O are separate. Compare fresh requests at representative sizes and
seeds before promoting a candidate. Exact replay within one precision
cannot establish fidelity across precisions or against a reference model.

## Serve

```sh
gaudium --observatory --serve --host 127.0.0.1 --port 8080 --ui-dir ui \
  --kernels "$GAUDIUM_KERNELS" --model full="$PIPELINE" --precision full=bf16 \
  --model compact="$PIPELINE" --precision compact=fp8
```

The image-only root page exposes generation, reference uploads when configured, seed,
step progress, cancellation and PNG download. Configure the standard API key
and TLS options as needed.

The default is one lane per image alias. With Direct flow kernels, set
`--parallel compact=2` to let two independent requests share one loaded
alias. Both base and Turbo accept 1 through 16 lanes subject to memory
admission. The service reserves a separate 2 GiB conditioning bank plus
positions, masks, latent buffers and gains per lane. It checks the combined
host working set before accepting each additional job. A request that
cannot fit receives HTTP 503. A single call still requires `n=1`.

Requests for one alias can join the same group while it waits for its turn
or for up to 12 ms from the start of that wait if the turn is available.
A full group starts as soon as it has the turn. There is room for one
waiting group per alias. Further requests receive HTTP 503 until space
opens. Invalid step counts receive HTTP 400 before they can take a waiting
slot. A running group never takes new members. Each lane keeps its own
last exact conditioning key, seed, schedule, references and output.
The owner projects all active timesteps together each round. By default
it then runs the remaining transformer work one lane at a time. Conditioning
and VAE decoding are serial. Each writer has room for the start, all requested
progress events and the final image. A disconnect stops only that job. A
device error ends the group and drains the worker. So does a
watched step whose observation cannot be published.

### Experimental paired projections

Set `GAUDIUM_IMAGE_PAIR_QKV=1`, `GAUDIUM_IMAGE_PAIR_MLP=1` or both before
starting the server. Both switches default to off. Unset a switch or set it
to `0` and restart to disable it. The image model fields `pair_qkv` and
`pair_mlp` report the active settings. Single-lane aliases, CLI generation
and the Rapid screen keep their ordinary paths.

Each round pairs requests within a multi-lane alias, preferring equal latent
row counts in arrival order. QKV pairing also matches the remaining requests
in arrival order, even when their lengths differ. Each tile combines up to
128 rows from each request without padding. An unmatched request takes the
serial step.

With QKV pairing, one input conversion feeds the three projection matrices
in each transformer block. Each request keeps its own positions, mask and
key/value range. If the two targets and their conditioning prefixes together
exceed 98,304 rows, that block runs separate QKV projections. Attention and
its output projection always run separately. MLP pairing batches the gate,
up and down projections after both attention passes finish. It works with
unequal lengths when QKV pairing is also enabled.

Each request applies its own residual gain and Euler update. If either
request cancels during shared work, the owner discards the incomplete step
and reruns the surviving request from its previous latent. Completed steps
are reported once per request. Card latency and image equivalence remain
unmeasured.

### Mixed serving

To serve chat and images together, add image aliases to a stock Direct
server with a kernel directory. Scope chat-specific backend and lane
options to their chat aliases. All aliases share the server turn queue
and card ownership. Switching drains and joins the previous owner before
opening the next one. Chat and image inference are serialized on one card.
Use `/images.html` for the image composer on a mixed listener.

```sh
gaudium --serve --kernels "$GAUDIUM_KERNELS" --ui-dir ui \
  --model chat="$CHAT" --q4-direct "$GAUDIUM_H6" --q4-direct-model chat \
  --model compact="$PIPELINE" --precision compact=fp8
```

The first image request loads its alias. To preload, POST
`{"model":"compact"}` to `/models/load`. POST to `/models/unload` to
release the resident model. The next request reloads on demand. The
listener supports `--idle-park` and the shared `--card-queue` rules.
A queued server waits for its grant and checks device release before
opening. An unconfirmed teardown blocks reuse.

```sh
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"compact","prompt":"Blue ink drawing of a wren","seed":7,"size":"512x768"}'

curl -sS http://127.0.0.1:8080/v1/images/edits \
  -F model=full -F 'prompt=Change the kite to yellow' -F 'image[]=@kite.png'
```

The edits route accepts repeated multipart `image` or `image[]` parts or a
JSON `image` containing one base64 string or an array. Both routes accept
`model`, `prompt`, `size`, `steps`, `seed`, `background` (`opaque` or
`transparent`), `n=1`, `response_format=b64_json`, `output_format=png`
and `stream`. Unknown fields are rejected. Read the PNG from
`data[0].b64_json`. Streaming sends SSE `image.progress` events with `step`
and `steps`, then the result or an error, then `[DONE]`. Disconnect to
cancel. Cancellation is cooperative. The owner checks between upload chunks,
programs and tiles, drains submitted work and closes the worker on failure.
A running device program must finish before cancellation can complete.

`/props` and `/v1/models` expose image precision, `parallel`, `flow`, `loaded` and
`prefix_cache`. `/slots` and `/gaudium/live` expose each active slot’s run and step
(under `image_slots` in mixed live responses). The device owner reports
weight upload, prompt processing, cache hits, denoising and teardown. With `--observatory`,
poll `/gaudium/observatory` during inference. The frames view carries
host time per denoising step (excluding shared timestep work with multiple
lanes) and grouped activation peaks for the first target row of each layer.
On a paired step both runs report the shared interval with their own
activation samples. Do not add their wall times. Watching a run adds one 16 KiB read per block
and step on Direct flow. Use `run` from the slot to filter frames.
Image runs expose the frames view only. ARC reports, language decoder probes
and the chat prompt store do not apply to image runs.
