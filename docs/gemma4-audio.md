# Gemma 4 audio input

The Gemma 4 E sizes (E2B, E4B) hear audio clips: a 12-layer encoder over the clip's log-mel
frames makes one soft token per 40 ms, and those rows take the place of the clip's placeholder
rows in the prompt. The 12B has no encoder: a soft token is its own frame of 640 raw samples
(40 ms), through a weightless RMS norm and the embedder's projection. The 31B has no audio path
(`audio_config: null`).

## Using it

The server (`--serve`) accepts WAV clips on E2B, E4B and 12B when the image path is loaded.
All three APIs accept base64 data or a data URL.

- chat completions: `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`
  (also `{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,..."}}`);
- Responses: an `input_audio` part of the same form;
- Messages: `{"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data":
  "<base64>"}}` (the Messages API defines no audio block; this server takes this one, and the
  chat form `input_audio`).

The model's template writes `<|audio|>` for each clip, and the server puts the processor's run in
its place (begin marker, one placeholder per 40 ms, end marker): the prompt ids equal the model's
own processor's. `--audio-max-tokens <N>` (default 750, one 30 s clip; 0: no audio) bounds a
request's audio soft tokens; a clip or a request over it is refused with both numbers. One clip may
be 30 s on E2B and E4B, whose processor reads no more, and as long as `--audio-max-tokens` allows on
the 12B; a longer one gets a 400 with its length and the limit (10 ms over are cut, as recorders and
resampling round). A conversation repeats its clips with every turn, so only the last user message's
are refused: an earlier clip that is too long or cannot be read, and the oldest ones once they do not
all fit, are left out with a note to the model and in the reply's `gaudium.ignored` (`docs/server.md`).
`/props` says `modalities.audio` and `audio: {max_clip_s, max_clip_tokens, max_tokens, rate}`,
`/v1/models` lists `audio` among a model's `input_modalities`, and `/gaudium/count_tokens` counts
`audio_clips` and `audio_tokens`. The Web UI's recorder and file attach (shown when
`modalities.audio` is true) convert every clip to a 16 kHz WAV and stop or refuse at
`audio.max_clip_s`.

`--generate` (one request's clips, for tests and measurements):

```
gaudium --generate --model <E-size dir> --kernels <dir> --audio clip.wav [--audio more.wav] \
        --prompt "Transcribe this audio clip." --chat [--dump-audio-emb rows.bf16]
```

- `--audio <wav>`: PCM (8 to 32 bit) or float WAV, any channel count (averaged) and rate
  (resampled to 16 kHz). A clip that is too long is refused with both lengths. A text prompt
  gets the processor's run for each clip (begin marker, one `<|audio|>` per soft token, end
  marker) where it writes `<|audio|>`, else in front of the text; a token-ID prompt
  (`--prompt-ids`) must carry the expanded runs itself.
- `--audio-max-tokens <N>`: audio soft tokens one request may hold (default with `--audio`: 750,
  one 30 s clip; 0: no audio input). The encoder's buffers are planned for the longest clip this
  allows; a clip or a request that does not fit is refused with both numbers.
- The clips' soft tokens land in the image path's feature buffer, so an audio run plans the image
  path too (`--vision-max-patches`, default 4096 then).
- `--dump-audio-emb <file>`: the clips' soft tokens as the decoder reads them (tokens x hidden,
  raw BF16), for comparison with a reference.

Speculative decoding with the size's own drafter (`--spec assistant`) is token-identical to K = 0
on audio prompts as on text and image prompts (measured below).

## How it runs

- Host: WAV decoding, resampling and the log-mel frontend (`gaudium/src/audio/`), the clip's
  stage-1 tap rows and the stage-2 gather table (`engine/gemma4_audio.rs`).
- Card, three recipes per clip size (`engine/gemma4_audio_graphs.rs`): the two subsampling stages
  as GEMMs (stage 2 gathers its neighbours' rows by the host's table), one generic encoder layer
  launched once per layer (banded attention with a distance term: `gaudium_ga_relattn`; causal
  depthwise convolution: `gaudium_ga_dwconv`), the output projection and the embedder written
  straight into the feature buffer at the clip's column.
- A clip runs in recipes of its token count rounded up to 8 rows (fewer recipes to compile); the
  encoder is causal, so the rows behind the clip change nothing in front of them and land in the
  feature buffer's padding columns. Media are encoded in prompt order, so the next image or clip
  overwrites them.
- Audio rows are causal in the decoder (only images attend their block both ways); at a soft-token
  row the per-layer input gathers the pad id, as the reference does.
- The 12B: the host cuts the clip into frames of 640 samples (the last zero-padded, as its
  processor pads it); one recipe of 256 rows (BF16 frames, the weightless norm in f32 with one
  rounding, the projection to 3840) runs once per 256 soft tokens into the feature buffer.
- The 12B on Direct-SCAL (`--g4-direct`, `engine/gemma4/direct/image.rs`, `engine/direct_audio.rs`):
  the same reader, frames, limits and pairing of clips with placeholder runs. The host rounds the
  frames to BF16 and norms them; the card runs the projection, one more matrix (4.7 MiB) in the
  image embedder's buffers, once per 512 soft tokens on a load for the default image size. The rows
  go into the prompt's tiles as an image's do, but a tile may end inside a clip, because its rows
  attend backwards only. A follow-up turn may start inside a clip it sends again; kept prompts tell
  two clips of one length apart by a digest of their samples. The K/V, the readout and both
  embedders stay BF16 with FP8 weights.
- E2B and E4B on Direct-SCAL (`engine/gemma4/direct/audio.rs`): the host makes the log-mel frames and
  the card does the rest, in three programs: the two subsampling stages with the projection behind them
  (`ga_subsample`, `ga_lnrelu`), one layer, launched once per layer over weights a copy brings to where
  the program reads them, and the output projection with its bias, the weightless norm and the embedder
  (`ga_biasnorm`). Every program exists for 128, 256, 384, 512 and as many rows as the longest clip takes,
  rounded up to 256 (768 for 30 s). The encoder is causal, so the rows behind the clip are left unread. The
  bounds the checkpoint sets on the inputs and outputs of its projections are applied by the kernels on
  both sides of each product, from one table a layer. The soft tokens then take the 12B's way into the
  prompt. The encoder needs the image path loaded.
- Decisions (stage lengths, taps, gather indices, recipe rows, write columns, the feature buffer's
  size, a request's admission, the 12B's token count) are in `gaudium/verified/gemma4_audio.bend`.

## Measured (Gaudi 2, BF16, 2026-12-02)

A public-domain 11 s speech clip: its first 3.5 s (88 soft tokens), the whole clip (275), and the
two parts as two clips (88 + 188), each with the processor's prompt.

| size | prompt | time to first token (encoder + prefill) | greedy answer (K = 0 and the drafter) |
|---|---|---|---|
| E2B | 3.5 s | 13.1 ms | And so my fellow Americans. |
| E2B | 11 s | 29.3 ms | And so my fellow Americans ask not what your country can do for you ask what you can do for your country. |
| E2B | two clips | 31.7 ms | The speaker asks the listeners to consider what their country can do for them and what they can do for their country. |
| E4B | 3.5 s | 16.7 ms | And so my fellow Americans. |
| E4B | 11 s | 38.5 ms | (as E2B) |
| E4B | two clips | 40.3 ms | The speaker asks the listeners to consider what they can do for their country, rather than what their country can do for them. |

The first request of a clip size compiles its three recipes (140 to 350 ms more).

- The soft tokens against the reference (transformers' encoder and embedder on CPU, BF16, the
  clip's real frames; `gaudium/tests/data/audio/make_encoder_refs.py`, compared by
  `compare_audio_emb.py`): relative error 1.0 to 1.3 % for the 3.5 s clip and the two clips
  (cosine of every row at least 0.997), 1.4 to 1.5 % for the 11 s clip except two rows (8.0 s
  into the clip) that differ by 60 to 95 %. Those rows are a sensitive point of the model: the same
  reference run in f32 differs from its BF16 run by 21 % there and by 60 % at two other rows.
- Every drafter run equals its K = 0 run on every audio prompt, greedy and seeded sampling (12
  comparisons, both sizes).
- Text and image prompts (four text prompts and a photo, greedy and seeded sampling, every size
  E2B / E4B / 12B / 31B) give the same streams as the binary before this change, with and without
  the encoder loaded (E sizes).

### The 12B (raw samples)

| clip | greedy answer (thinking on, as the reference prompt) | drafter = K = 0 |
|---|---|---|
| 3.5 s | "And so, my fellow Americans," is a classic opening phrase often used in political speeches ... (the reference answer, word for word) | yes (greedy, sampled) |
| 11 s | The quote is attributed to **John F. Kennedy** (JFK). He delivered this famous line during his **Inaugural Address** on January 20, 1961. | yes |

The 12B's soft tokens against a reference (the processor's frames, the embedder in f32 with BF16
rounding where the model rounds): 99.99 % of the values equal as BF16, relative error 4e-6 (3.5 s)
and 1.3e-5 (11 s). Text and image streams (three text prompts and the photo, greedy and sampled)
with the 12B's audio loaded equal the base binary's. The server's prompt ids for the reference
conversations equal the model's own processor's on both the 12B and the E4B.

### The 12B on Direct-SCAL (2026-12-23)

Context 32,768, the K/V in BF16, the model's own drafter, one BF16 load of the server and one FP8 load
of the CLI. The clip is the one above, and "22 s" is that clip twice.

| what | result |
|---|---|
| soft tokens on the card against the reference, 22 s (550 rows of 3,840) | 99.991 % of the values equal, the others at most 2 BF16 steps apart |
| encoding a clip | 88 soft tokens 2.5 to 5.8 ms, 275 in 3.6 to 4.9 ms, 550 in 5.1 to 8.7 ms; one the last request held, 0.1 ms |
| words of 11 s, and of 22 s | all of them, in order; the 22 s clip twice |
| a picture and a clip, in either order | the text of the picture and the words of the clip |
| drafted = K = 0 | on every prompt with a clip that ran both ways: 5 greedy and 1 sampled (BF16), 1 greedy (FP8) |
| kept prompt that ends inside a clip (row 2,048) | the reply of a full read, and so has the follow-up question |
| decode, 22 s clip, FP8 | K = 0 121.4 tok/s, drafted 396.6 tok/s (120 tokens) |
| card memory planned (images, clips, drafter) | BF16 27.35 GiB, FP8 15.33 GiB |

- Against the replies of the table above: the 11 s reply has the same words. The 3.5 s reply is the
  same for 28 tokens and then takes " a" where the stored one has " designed": the reference model
  gives both the same score there, and its own first choice is " a".
- Two clips (3.5 s and 7.5 s, "write the words of each on its own line"): the reply leaves out the
  first clip's "And so, my fellow Americans" and gives the rest. That is the model's own reply: a
  separate forward pass on the CPU over the same prompt and the reference's soft tokens has each of
  its 19 tokens as first choice, and starts with another word when the second clip's rows are put in
  the first one's place.
- A clip over the limit, an MP3, a file that is no WAV and a mu-law WAV each get a 400 that says why,
  and the conversation goes on.
- Not measured: two clips of one length in place of each other in a kept prompt (the two replies
  were about the text around the clip, so they prove nothing; a host test covers the comparison),
  and contexts above 32,768 with a clip.

### E2B and E4B on Direct-SCAL (2026-12-23)

Context 131,072, weights and K/V in BF16, the model's own drafter, images and audio both loaded, one
load of the server a size. The encoder's soft tokens are compared with the CPU reference above. Speeds
are of one card in one server; another host changes the host's part.

| what | E2B | E4B |
|---|---|---|
| soft tokens against the reference, 88 / 188 / 275 rows: mean cosine | 0.99995 / 0.99991 / 0.99987 | 0.99994 / 0.99991 / 0.99987 |
| the lowest row (in the 11 s clip, the sensitive point named above) | 0.984 | 0.986 |
| the encoder on the card, 88 / 188 / 275 / 450 / 750 rows | 7.0 / 9.4 / 13.1 / 16.7 / 23.1 ms | 6.7 / 9.0 / 13.5 / 17.3 / 24.7 ms |
| the log-mel frames on the host, the same clips | 6.3 / 5.7 / 9.5 / 10.9 / 11.1 ms | 4.2 / 3.3 / 7.8 / 12.6 / 10.6 ms |
| replies to the reference's prompts, 3.5 s and 11 s | the reference's text | the reference's text |
| log-probabilities against the reference, mean difference | 0.0004 and 0.023 | 0.037 and 0.030 |
| drafted = K = 0 | 3.5 s, 11 s, picture and clip, clip and picture, two clips, and one sampled prompt | the same six |
| decode after the 11 s clip, K = 0 and drafted | 3.6 and 1.5 ms a token | 6.2 and 1.6 ms a token |
| card memory planned | 12.19 GiB | 19.00 GiB |
| of it: weights, audio weights, vision weights, RoPE, drafter | 8.62, 0.55, 0.35, 0.25, 0.14 | 13.90, 0.55, 0.35, 0.25, 0.15 |
| K/V, kept prompts; step, vision and audio workspace; session | 0.76, 0.09; 0.75, 0.28, 0.20; 0.19 | 2.04, 0.31; 0.77, 0.28, 0.20; 0.19 |

95.25 GiB of the card were free before each load. The encoder gives the same bits on every program size
that holds the clip.

Time to the first token of a clip the server has not seen, in ms, seen by the client (which sends the WAV)
and, in brackets, the encoder and the prompt alone. "Before" is the graph path with the log-mel frames made
on one thread, on the same card with the driver 1.24.1; "now" is Direct with the driver 1.24.2:

| clip | E2B before | E2B now | E4B before | E4B now |
|---|---|---|---|---|
| 3.5 s | 38.8 (14.3) | 25.4 (12.6) | 47.3 (19.0) | 29.6 (19.9) |
| 7.5 s | 76.4 (20.9) | 29.6 (16.7) | 72.7 (25.5) | 41.3 (25.4) |
| 11 s | 114.4 (31.3) | 44.4 (25.2) | 120.1 (38.9) | 63.7 (39.8) |
| 18 s | 177.9 (42.4) | 75.2 (33.2) | 187.5 (52.6) | 81.4 (46.2) |
| 22 s | 218.6 (52.5) | 85.6 (44.4) | 188.1 (65.2) | 106.9 (63.4) |
| 30 s | 291.4 (65.6) | 89.3 (43.3) | 304.8 (81.6) | 125.3 (70.3) |

- Most of the gain is the host's: the frames now come from tables and are shared out over up to eight
  threads, with the same bits as before.
- A 30 s clip (750 rows) is read and its words come back. With 0.3 s more behind it (758 rows) the request
  gets a 400 that names both numbers; so do an MP3, a file that is no WAV and a mu-law WAV, and the
  conversation goes on. A 31 s clip in an earlier turn is left out and the reply goes on without it.
- A follow-up after a kept prompt has the reply of a full read, also with another clip of the same length.
- After 2,000 tokens of a logbook, E2B answers about the logbook and not about the clip. It gave the same
  replies on the graph path, so this is the model's own; E4B answers about the clip.
- With FP8 weights (`--precision fp8`, the encoder and the K/V in BF16), one more load a size passes the same
  checks. The 11 s reply is the reference's on both. The 3.5 s reply is too on E2B; E4B leaves out its last
  full stop, where the reference's lead is 0.125 in log-probability. Card memory planned: 10.48 GiB and 15.37 GiB.
  First token of a new 11 s clip: 43.9 ms and 61.9 ms.
- On four lanes of 32,768 tokens (`--parallel 4`) E4B and 12B gave text, clips, images and a video, alone and
  all ten requests at once, the tokens of one lane of 131,072. So they did with FP8 weights, on E4B with the
  K/V in FP8 too.
- Not measured: more than 2,500 tokens around a clip.

## Not yet
- Longer contexts (> 2,500 tokens around a clip) are not yet measured. (Direct Gemma 4 audio compiles no Synapse recipes; `--build-cache` is retired.)
