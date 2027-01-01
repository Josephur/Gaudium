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
- No program changes a score. The 24 rows score exactly 0, which can be more than every token
  scores, so every reader of the scores stops at the tokens instead.
- The pick of the best score (a request without sampling) runs on the card. Its kernel is given
  the first 248,168 scores of each row as its operand and leaves out what the last block holds
  behind them, so it cannot name one of the 24 rows.
- Every sampled request is drawn on the host from the tokens' scores alone, whatever its
  temperature, top-k, top-p and min-p are. The card's sampler has no count of tokens, so a load
  of this model builds neither the sampler's programs nor the card's lists of best scores. This
  costs the download of one row of scores per sampled token.
- Penalties, bias, constrained output, logprobs and the scores a client can download work on the
  tokens' scores too. A row with a score that is no number ends the request with an error, and so
  does a bias or a response format that leaves no token.
- Planning refuses a program that reads the scores on the card by anything but that pick. Every
  token id that comes back from the card is checked against the number of tokens, and one behind
  them ends the request with an error.
- No request can name a row behind the tokens: prompt ids, bias and stop ids are checked against
  the tokenizer's 248,168 names.

An earlier design added a constant to the scores on the card: nothing to a token's score and a
large negative number to the 24 rows. A card run showed that the BF16 addition of the kernel
returns zero for every subnormal score, even when it adds −0, so it was removed
([#1559](https://github.com/Josephur/Gaudium/issues/1559)).

What a card still has to show, before this path counts as qualified
([#1559](https://github.com/Josephur/Gaudium/issues/1559)): that the pick names the best token
whatever the 24 rows hold, since no model with a part block ran this kernel before. It has its
own test, which opens a card (AGENTS.md §6) and takes a few seconds on it: with `GAUDIUM_MODEL` at
the checkpoint, `GAUDIUM_KERNELS` at the built kernels and `GAUDIUM_H6` at the H6 tables, it runs
the launch the engine binds for the pick, at the model's own counts and at 1, 8 and 16 rows.

```bash
cd gaudium
cargo test --locked --lib -- --ignored --exact --nocapture \
  engine::qwen3::direct::tail_card::card_the_best_score_is_picked_among_the_tokens_alone
```

The rows hold zeros behind the tokens as the product leaves them, then higher scores than any
token has, infinite ones and no numbers, with the best token at the ends of the blocks and among
equal ones. It prints `SAME PICKS` or `DIFFERENT` for each kind and width, and the time one more
such launch takes beside one over whole rows.

## The tokenizer file

`tokenizer.json` splits words with the pattern that has no `\p{M}` in its letter runs, while
`tokenizer_config.json` names the pattern with `\p{M}` in `pretokenize_regex`. Gaudium follows
`tokenizer.json`, as the tokenizer class of the library version the model card names does. The two
differ only for text with combining marks.

The ids are checked against the reference library without Python at test time:
`gaudium/tests/data/minicpm-o-5_5-token-ids.json` holds the library's ids and decoded text for 59
texts, 30 of them written for this model (`minicpm-o-5_5-token-texts.txt` beside it): combining
marks alone, stacked, at the start of a text and at the borders of added tokens, and added tokens
side by side, inside words and nearly written. Versions 0.23.3 and 1.0.1 of the library wrote the
same file. The library reads `tokenizer.json` as data and runs nothing of the checkpoint.

```bash
uv run --no-project --with tokenizers python -I tools/api_check/hf_tokenizer_check.py \
  --write-ids gaudium/tests/data/minicpm-o-5_5-token-ids.json \
  --text-file gaudium/tests/data/minicpm-o-5_5-token-texts.txt <model_dir>
```

## Coverage

Status per area as [AGENTS.md §3c](../AGENTS.md) asks for it. "Host-tested" names the test.
No cell is card-qualified.

| Area | Status | Evidence |
|---|---|---|
| BF16 weights, one slot | implemented, host-tested | plans at 4,096, 32,768 and 262,144 positions (`a_vocabulary_of_no_whole_blocks_plans_with_a_pick_among_its_tokens`), weights of the published files (`minicpm_o_packs_the_weights_of_its_layout`) |
| FP8 weights by conversion, FP8 output layer | implemented, host-tested | the same two tests, `the_fp8_readout_has_rows_of_zeros_behind_the_tokens` |
| Native FP8 file, low-bit weights, FP8 experts alone | inapplicable: none is published; low-bit weights are missing for every model ([#1036](https://github.com/Josephur/Gaudium/issues/1036)) | |
| FP8 cache | implemented by the shared engine, untested for this model | |
| Drafter formats | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)) | refusal host-tested |
| Server with one slot | implemented, host-tested with a scripted engine | `server::http_tests::minicpm_o_tests` |
| Command line (`--generate`) | implemented by the shared engine, untested for this model | |
| Several slots, long-context batch routes | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)) | refusal host-tested |
| Two aliases of the checkpoint | untested | |
| Greedy replies without drafts | implemented, host-tested: the pick's contract and view (`the_pick_among_the_first_scores_reads_those_alone`, `the_sdk_takes_every_program_of_a_vocabulary_of_no_whole_blocks`); its card test is written and has not run | |
| Sampled replies without drafts | implemented on the host, host-tested at every setting and temperature | `the_host_draws_every_request_of_a_model_with_rows_behind_its_vocabulary`, `every_draw_is_a_token_of_the_scores_given`, `a_draw_over_the_cards_rows_names_rows_behind_the_vocabulary_and_the_hosts_never` |
| Bias, penalties, constrained output | implemented on the tokens' scores alone, host-tested | `a_bias_or_a_ban_gives_a_token_or_the_reason`, `a_format_gives_tokens_it_admits` |
| Logprobs | implemented on the tokens' scores alone, untested for this model beyond the shared tests | |
| Streaming, cancellation and recovery, prefix reuse | implemented, host-tested with a scripted engine | `prefix_usage_and_cancellation_follow_the_shared_http_contract` |
| Drafters (DFlash2, DSpine, MTP, prompt lookup) | missing ([#1559](https://github.com/Josephur/Gaudium/issues/1559)); the file has no MTP head | refusal host-tested |
| Chat template, tools, thinking switch, tokenizer | implemented, host-tested against the published files and the reference library's ids | `the_published_files_are_read_as_their_makers_wrote_them`, `the_tokenizer_gives_the_ids_of_the_reference_library` |
| Controls on the page | unchanged: this model adds no option | |
| Pictures, video, audio input | missing ([#1560](https://github.com/Josephur/Gaudium/issues/1560), [#1562](https://github.com/Josephur/Gaudium/issues/1562), [#1561](https://github.com/Josephur/Gaudium/issues/1561)) | refusal host-tested |
| Speech output, duplex mode | missing ([#1563](https://github.com/Josephur/Gaudium/issues/1563), [#1564](https://github.com/Josephur/Gaudium/issues/1564)) | |
| Telemetry, context radar, observatory, mind reader | implemented by the shared engine, untested for this model | the taps are host-tested (`check_description`) |

## Checking against the published files

Three host tests read the published files. Set `GAUDIUM_MINICPM_O_DIR` to their directory.

```bash
cd gaudium
# tokenizer, chat template, tensor list: needs no weights
cargo test --locked --lib -- --exact server::http_tests::minicpm_o_tests::the_published_files_are_read_as_their_makers_wrote_them
# the ids of 59 texts against those of the reference library: needs no weights
cargo test --locked --lib -- --exact server::http_tests::minicpm_o_tests::the_tokenizer_gives_the_ids_of_the_reference_library
# vocabulary matrices and two layers, in BF16 and FP8: reads about 10 GB of the weights
cargo test --locked --lib -- --ignored --exact engine::qwen3::direct::stream::minicpm_o_packs_the_weights_of_its_layout
```

Expect one passing test each. Without the variable the first two tests check nothing.
