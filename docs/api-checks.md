# API checks: clients, tokenizers and request features

Four scripts in `tools/api_check/` check the server against real clients and the tokenizers against their
reference library, and a fifth checks every request feature on a served model (last section). The four do
not open the card: the two client checks start the server with the card-free
mock engine (`gaudium --serve --mock-engine`, see `gaudium --help-all`), which reads only a model's
`config.json`, tokenizer and chat template. Each starts its own server on a free loopback port and stops it
with SIGTERM.

Python packages are not installed system-wide: run the Python scripts with `uv run --with <package>`.

## The Anthropic Python SDK against the Messages API

```bash
uv run --with anthropic tools/api_check/anthropic_sdk_check.py \
    --gaudium target/release/gaudium --model-dir <Qwen3.5 / 3.8 checkpoint>
```

Checks a plain and a streamed message (the SDK's stream accumulator must rebuild the plain one), thinking
blocks and their return in the history, a tool loop plain and streamed with `tool_choice` `any` and `tool`,
`count_tokens` against the usage of the same request, `max_tokens` and `stop_sequences`, an image block, and
the error shapes of a bad request and of a wrong API key (a second server runs with `--api-key`). With
`--base-url <url>` it checks a running server instead; add `--engine` for a real engine, where only the
structure of the replies is checked.

## The OpenAI Python SDK against the Responses API

```bash
uv run --with openai tools/api_check/openai_responses_check.py \
    --gaudium target/release/gaudium --model-dir <Qwen3.5 / 3.8 checkpoint>
```

Checks `responses.input_tokens.count` against `usage.input_tokens` of the same `responses.create`, for plain
input, for instructions with a function tool, and for a request that continues from a stored response
(`previous_response_id`), and the error shape of an unknown previous response. With `--base-url <url>` it
checks a running server instead. Both SDK checks start their servers through `tools/api_check/mock_server.py`.

## Claude Code against the Messages API

```bash
tools/api_check/claude_code_check.sh target/release/gaudium <Qwen3.5 / 3.8 checkpoint> [model id]
```

Runs `claude -p` in an empty scratch directory with a throwaway home and configuration directory, a dummy
key and a clean environment (`env -i`): the user's own settings, credentials and `ANTHROPIC_*` variables are
never read, and no request leaves the machine. The mock calls the first tool Claude Code offers, with no
arguments; Claude Code returns a tool result (an input error is a result too) and the mock's next reply
quotes it. The check passes when Claude Code exits 0 and prints that reply: one whole tool round went
through the server. The server runs with `--max-ctx 65536`, because Claude Code's system prompt and tool
definitions alone take about 12K tokens.

## The tokenizers against the reference library

```bash
uv run --with tokenizers tools/api_check/hf_tokenizer_check.py \
    --gaudium target/release/gaudium <model dir>...
```

For each model directory and each text of a fixed set (English, code, several scripts, emoji, numbers, runs
of whitespace, chat markup with added tokens; more with `--text` or `--text-file`), compares the ids of
`gaudium --tokenize` with the reference `encode(text, add_special_tokens=False)`, and the engine's decoding
of its ids with the reference `decode`. A difference is reported with its first differing position.
It works with the library before and since its version 1.

With `--write-ids <file.json>` and one model directory it runs no engine. It writes the library's
ids and decoded text of every text instead, for a host test that compares the engine with them
where no Python is at hand (as `gaudium/tests/data/minicpm-o-5_5-token-ids.json`).

## Every request feature on a served model (uses the card)

```bash
tools/api_check/request_features.py --url http://127.0.0.1:8080 --model <served id> \
    [--audio speech.wav --audio-word <a word in it>] [--only thinking,image] [--out result.json]
tools/api_check/request_features.py --url http://127.0.0.1:8155 --model <id> --log server.log -- \
    gaudium --serve --port 8155 --model <id>=<dir> ...
```

The first form checks a running server, the second starts one, checks it and stops it with SIGTERM. Take
the card first, as for any other job. It covers sampling, penalties, `logit_bias`, structured output, tools,
log probabilities, several choices, stop strings, streaming, thinking, images, video frames, audio, cancelled
and too long requests, simultaneous requests, prompt reuse, the readouts on the NIC cores and the counters.
Each check proves an effect: a field that is dropped silently fails. Where a model has a drafter, the reply
must equal the same request with `gaudium_method: "0"`.

With several slots and a drafter, `--only "lanes show their drafts"` compares concurrent streams
with previews off, on for alternate requests and on for every request against K=0. A draft that
fades in full still counts as shown. The check accounts for each preview's solid and faded pieces,
rejects previews sent to other requests and requires at least half the requests in the all-on group
to show drafts. The scheduler can run the remaining requests without speculation.

`--videos <folder>` adds a check with whole files: short H.264, HEVC and VP9 clips and a JPEG. Make the folder
once, on any machine with `ffmpeg` (libx264, libx265, libvpx-vp9); no card is needed:

```bash
(cd gaudium && cargo build --release --locked --example vdec_check)
tools/api_check/make_video_clips.py gaudium/target/release/examples/vdec_check <folder>
```

Beside each H.264 and HEVC clip lie its pictures, decoded by the engine's own decoder on the processor. The
reply to the clip must have the same log probabilities as the reply to these pictures, number for number, so the
check finds a single wrong value of the decoder, whether the processor or the card decoded the file. The clips are
intact and hold no H.264 with CABAC coding. With the default settings only H.264 is taken and the other
formats are listed as refused. To check the card's decoder, start the server with `--vdec gaudi2` and add
`--all-videos`: then every file has to work.

Use `--only ignore_eos` to check that a greedy reply continues through its original
end token to 96 tokens. The check compares token IDs and usage for streamed and
ordinary replies, checks that false and null match the default, and rejects
invalid types. It needs a model that finishes the short control reply within 95 tokens.

One line per check: `works`, `refused` (a 400 with its reason), `missing` (the server says it does not offer
it), `inapplicable` (the model itself has no such thing: the script reads that from its `config.json` when the
server runs on the same machine) or `broken`. A `~` before the method says that the request ran without the loaded drafter. The exit code
is 1 when anything is broken. On a server with one lane and a loaded model a run takes about 1.5 minutes.
