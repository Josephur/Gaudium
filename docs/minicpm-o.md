# MiniCPM-o 5.5

**Support is incomplete.** Gaudium loads the text decoder of
[openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) and serves it as a text
model on one slot. Pictures, video, audio input, speech output and the duplex mode are not built
yet. Nothing on this page is a card result: every line marked host-tested ran without a card.

| Part | State | Issue |
|---|---|---|
| Text on one slot, without a drafter | implemented, host-tested | [#1559](https://github.com/Josephur/Gaudium/issues/1559) |
| Text on several slots, drafters, embeddings | missing, refused at the start | [#1559](https://github.com/Josephur/Gaudium/issues/1559) |
| Pictures | missing, refused | [#1560](https://github.com/Josephur/Gaudium/issues/1560) |
| Audio input | missing, refused | [#1561](https://github.com/Josephur/Gaudium/issues/1561) |
| Video | missing, refused | [#1562](https://github.com/Josephur/Gaudium/issues/1562) |
| Speech output | missing, the request fields are reported as not applied | [#1563](https://github.com/Josephur/Gaudium/issues/1563) |
| Duplex mode (listening while speaking, turn taking, interruption) | missing | [#1564](https://github.com/Josephur/Gaudium/issues/1564) |

The whole model is tracked in [#1552](https://github.com/Josephur/Gaudium/issues/1552).

## The checkpoint

The engine is developed against revision `18ef3e5c94ad00c99fe984c8c111eda0d83c0152` (Apache 2.0):
16 Safetensors files with 1,721 tensors, all BF16, 71,889,859,420 bytes of weights. Its
`config.json` names the parts, and the tensor names say which part a tensor belongs to.

| Tensors | Part | Count |
|---|---|---|
| `llm.` | Text decoder: the Qwen3.5 mixture of experts (40 layers, 30 recurrent and 10 with attention, 2,048 channels, 256 experts of which 8 run per token), 248,168 tokens, 262,144 positions | 693 |
| `vpm.`, `resampler.` | Picture encoder and the layer that turns its patches into tokens | 459 |
| `apm.`, `audio_projection_layer.` | Audio encoder and its projection | 371 |
| `tts.` | Speech decoder; the vocoder is in `assets/` | 198 |

The text decoder has the shape of Qwen3.6-35B-A3B under other names (`llm.model.…`,
`llm.lm_head.weight`), so it runs on the same Direct engine with the same programs. It has no MTP
head.

## Using it

```bash
gaudium --serve --model <model_dir> --kernels <kernel_dir> --ui-dir ui
```

- **Slots.** One (`--parallel 1`, the default). More are refused at the start.
- **Context.** Any multiple of 4,096 positions up to the model's 262,144. The plan of one BF16
  slot at 262,144 positions is 81,733,750,784 bytes (76.1 GiB) of a card's 96 GiB.
- **Formats.** BF16 as the file stores it, or FP8 by the engine's conversion (`--precision fp8`
  with a table of scales, as for the other Qwen models), and the output layer in FP8 with
  `--lm-head fp8`. The cache is BF16, or FP8 with `--kv-cache fp8`. No format is chosen for you.
- **Pictures.** The server starts this model without its picture encoder. Asking for it
  (`--model-vision`) is refused with the issue number.
- **Sampling.** A request that names no setting gets those of the file's
  `generation_config.json`: temperature 0.6, top-k 20, top-p 0.95.
- **Thinking.** Off, as the model's chat template has it. A request turns it on with
  `"chat_template_kwargs": {"enable_thinking": true}`.
- **Tools.** The template lists the tools in the system message. The model answers with
  `<tool_call><function=…><parameter=…>` blocks, which the server returns as `tool_calls`.
- **Text completions.** The tokenizer adds no token to a text. The file names its turn marker
  `<|im_start|>` as begin token, and a byte-level tokenizer such as this one puts it before no
  text unless `add_bos_token` asks for it.

A request with a picture, a video or an audio clip in its last user message gets a 400 that names
the issue. The same parts in earlier messages are left out with a note, as for every text model.
`modalities` and `audio` of a chat request are listed in `gaudium.ignored`: the reply is text.

## 248,168 tokens on a card that reads blocks of 128

The kernels of the Qwen3 engine read the scores of a step in blocks of 128. 248,168 tokens are
1,938 blocks and 104 more, so the card holds 248,192 rows. The model description keeps both
numbers: `tokens` and the rows on the card.

- The 24 rows behind the tokens are zeros in both vocabulary matrices (zero codes with scale 1 in
  an FP8 output layer).
- Each readout of the model adds a constant to its scores: nothing to a token's score, and
  −1.0003 × 10³⁰ to a row behind the tokens. The product goes to its own buffer and the sum to the
  buffer the samplers read, because a program may write each byte once.
- A low score alone does not keep a row out of a reply at every temperature. So the host reads,
  ranks and reports only the tokens' scores (sampling on the host, penalties, bias, constrained
  output, logprobs and the scores a client can download). The card draws a token itself only at
  temperatures up to 10²⁰, where its sampler leaves out everything that far below the best score.
  Above that the host draws. Every token id that comes back from the card is checked against the
  number of tokens, and one beyond it ends the request with an error.
- No request can name a row behind the tokens: prompt ids, bias and stop ids are checked against
  the tokenizer's 248,168 names.

What a card still has to show, before this path counts as qualified
([#1559](https://github.com/Josephur/Gaudium/issues/1559)): that the addition leaves every score
of a token bit for bit as the product made it, including zeros of both signs and subnormal values,
and that sampled replies at the same seed equal those drawn on the host from the tokens alone.
The first has its own test, which opens a card (AGENTS.md §6) and takes less than a minute: with
`GAUDIUM_MODEL` at the checkpoint, `GAUDIUM_KERNELS` at the built kernels and `GAUDIUM_H6` at the
H6 tables, it runs the launch the engine binds for the sum over every BF16 value, in rows of the
model's own size.

```bash
cd gaudium
cargo test --locked --lib -- --ignored --exact --nocapture \
  engine::qwen3::direct::tail_card::card_the_mask_keeps_every_score_and_bars_every_row_behind_the_vocabulary
```

It prints `SAME BITS` or `DIFFERENT` for each kind of score (zero, subnormal, normal, infinite, not
a number) and for the rows behind the vocabulary, and the time one more such launch takes.

## The tokenizer file

`tokenizer.json` splits words with the pattern that has no `\p{M}` in its letter runs, while
`tokenizer_config.json` names the pattern with `\p{M}` in `pretokenize_regex`. Gaudium follows
`tokenizer.json`, as the tokenizer class of the library version the model card names does. The two
differ only for text with combining marks.

## Coverage

Status per area as [AGENTS.md §3c](../AGENTS.md) asks for it. "Host-tested" names the test.
No cell is card-qualified.

| Area | Status | Evidence |
|---|---|---|
| BF16 weights, one slot | implemented, host-tested | plans at 4,096, 32,768 and 262,144 positions (`a_vocabulary_of_no_whole_blocks_plans_with_a_masked_readout`), weights of the published files (`minicpm_o_packs_the_weights_of_its_layout`) |
| FP8 weights by conversion, FP8 output layer | implemented, host-tested | the same two tests, `the_fp8_readout_has_rows_of_zeros_behind_the_tokens` |
| Native FP8 file, low-bit weights, FP8 experts alone | inapplicable: none is published; low-bit weights are missing for every model ([#1036](https://github.com/Josephur/Gaudium/issues/1036)) | |
| FP8 cache | implemented by the shared engine, untested for this model | |
| Drafter formats | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)) | refusal host-tested |
| Server with one slot | implemented, host-tested with a scripted engine | `server::http_tests::minicpm_o_tests` |
| Command line (`--generate`) | implemented by the shared engine, untested for this model | |
| Several slots, long-context batch routes | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)) | refusal host-tested |
| Two aliases of the checkpoint | untested | |
| Greedy and sampled replies without drafts | implemented, host-tested against the host's copy of the card sampler | `no_draw_names_a_row_behind_the_vocabulary`, `the_card_draws_for_rows_behind_the_vocabulary_up_to_a_temperature` |
| Bias, penalties, constrained output, logprobs | implemented on the tokens' scores alone, untested for this model beyond the shared tests | |
| Streaming, cancellation and recovery, prefix reuse | implemented, host-tested with a scripted engine | `prefix_usage_and_cancellation_follow_the_shared_http_contract` |
| Drafters (DFlash2, DSpine, MTP, prompt lookup) | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)); the file has no MTP head | refusal host-tested |
| Chat template, tools, thinking switch, tokenizer | implemented, host-tested against the published files | `the_published_files_are_read_as_their_makers_wrote_them` |
| Controls on the page | unchanged: this model adds no option | |
| Pictures, video, audio input | missing ([#1560](https://github.com/Josephur/Gaudium/issues/1560), [#1562](https://github.com/Josephur/Gaudium/issues/1562), [#1561](https://github.com/Josephur/Gaudium/issues/1561)) | refusal host-tested |
| Speech output, duplex mode | missing ([#1563](https://github.com/Josephur/Gaudium/issues/1563), [#1564](https://github.com/Josephur/Gaudium/issues/1564)) | |
| Telemetry, context radar, observatory, mind reader | implemented by the shared engine, untested for this model | the taps are host-tested (`check_description`) |

## Checking against the published files

Two host tests read the published files. Set `GAUDIUM_MINICPM_O_DIR` to their directory.

```bash
cd gaudium
# tokenizer, chat template, tensor list: needs no weights
cargo test --locked --lib -- --exact server::http_tests::minicpm_o_tests::the_published_files_are_read_as_their_makers_wrote_them
# vocabulary matrices and two layers, in BF16 and FP8: reads about 10 GB of the weights
cargo test --locked --lib -- --ignored --exact engine::qwen3::direct::stream::minicpm_o_packs_the_weights_of_its_layout
```

Expect one passing test each. Without the variable the first test checks nothing.
