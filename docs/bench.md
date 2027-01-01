# Benchmarks: the record format and the tools

Every measurement that will be compared with another build, another configuration or another
day is kept as **one JSON record per timed run** in a JSONL file, written by
`tools/bench/bench.py`, and summarised by `tools/bench/compare.py`. Both use only the Python
standard library.

## The rules

1. **One run, one record.** Means belong in the summary table, not in a record.
2. **Prefill and decode are separate numbers.** A single "tok/s" is never reported alone:
   prefill is the time to the first token and the prompt tokens per second of the engine's own
   clock; decode is the tokens after the first over the decode time, with tokens and time per
   launch for a speculative method.
3. **The prompt type is part of every row**; rows of different types are never averaged.
4. **The context is part of every row** (the prompt's tokens, and the context the model was
   loaded for).
5. **Precision is stated for the weights, the K/V cache, the recurrent state and the drafter.**
   FP8 rows and BF16 rows are different configurations and never share a row.
6. **Every record states its exactness reference**: for a speculative run the engine's own
   non-speculative K=0 run of the same prompt with the same sampling (seed included) in the same
   process, and whether the run was token-identical to it or where it first differed
   (AGENTS.md section 7). A sampled run is never compared with a greedy stream.
7. **Sampled and greedy runs are never merged.**
8. **Say what else ran.** `--note` records what shared the card or the host; every record
   carries the host's 1-minute load at the start and the end of the run.

## The four standard prompts

`tools/bench/prompts.json` holds one short prompt per type: `code`, `story`, `list` and
`explain`. Each request renders it with the served model's own chat template (`--no-think`
turns the thinking block off). `--prompts <file>` takes another file of the same shape and
`--only code,list` a subset.

The [Qwen4 native-context retrieval measurement](measurements/qwen4-needle-317/README.md)
records the million-token needle grid and its reproduction commands.
`tools/bench/fact_depths.py` hides one fact at 12 depths of one long prompt and pairs two weight formats
([Gemma 4 12B at 250,000 tokens](measurements/gemma4-12b-fact-depths/README.md)).

## Driving a server

```bash
tools/bench/bench.py server --base http://localhost:8090 --model <id> \
    --methods ds-ap --ref-method ds-ap --sampling greedy --sampling 1.0:20:0.95:0:7 \
    --repeats 3 --max-tokens 256 --out results.jsonl --label <branch> --note "nothing else on the card"
```

Each request names its method (`gaudium_method`: `0` is the plain K=0 loop; the server's
`/gaudium/engine` lists the method a model runs), asks for a cold prefill
(`cache_prompt: false`) and for its token ids (`gaudium_return_tokens`). The reference method
(`--ref-method`, default `0`), when it is among `--methods`, runs first for every prompt and
sampling, and every other run's stream is compared with its first run. A reply without timings
or token ids is recorded as a failed request, never as an identical one. Prefill and decode
come from the server's `timings`; with streaming (the default) the client's own time to the first token is recorded beside them. The
configuration comes from the server's model description in `/props`, read after the warm-up (a
parked model's description leaves out what only loading tells). An API key is read from
`--api-key` or `GAUDIUM_API_KEY`; `--insecure` reaches an `https` server whose certificate names
another host (a local server addressed as `localhost`). Untimed warm-up requests (`--warmup`
per method and prompt, at most 16 tokens) run first, so no timed prefill loads or compiles a
recipe.

A server runs one method per model and sampling kind, plus `gaudium_method: "0"` (no
speculation) for a model whose drafter its engine can leave out of a request: the model's
`selectable` list in `/gaudium/engine` names `0` then (`server.md` 7.4), and `--methods 0,<served>`
measures the K=0 reference and the drafter in one server. Before the first request the
harness reads the methods the server runs (`/gaudium/engine`) and stops when a method it was
given is not among them. Against a server that does not list `0` (an older one, or Gemma 4 in
lanes) the K=0 reference comes from `generate` mode with `--compare-k0` (below), or from a
server whose model has no drafter; `--ref-method <the served method>` compares every repeat with
the first one, which shows that the server repeats itself, not that it is exact.

## Driving the engine without a server

```bash
tools/bench/bench.py generate --gaudium gaudium/target/release/gaudium --repeats 3 --out results.jsonl -- \
    --model <dir> --kernels <dir> --max-ctx 32768 --spec dspine --draft-model <dir> --compare-k0
```

One `gaudium --generate` process runs the prompts as requests of one loaded engine (a warm-up
request, then every prompt `--repeats` times), with `--chat`, `--max-new`, `--dump-tokens` and
the options after `--`. The records are parsed from the engine's report lines; with
`--compare-k0` each carries the engine's identity verdict against its own K=0 run (a stream
that is only shorter or longer is recorded as differing where the shorter one ends). `--log`
keeps the engine's stderr. Paths in the recorded engine options are cut to their last part.
The harness plans the requests, so engine options that change how many requests a prompt
gives (`--repeat`, `--sampling`, `--sweep-draft-k`, `--width-sweep`, `--parallel`, more prompt
files, `--max-new`) are refused; global options (those before `--generate`, such as
`--load-threads`) can not be passed, so use their environment form where one exists. When the
engine's log holds another number of requests than planned, no record is written.

Both modes take the card: run them under the card lock of your site, never beside another
process that holds the device.

## The record

| Field | Meaning |
|---|---|
| `schema`, `date`, `system`, `variant`, `label`, `notes` | record version, UTC time, `gaudium`, `server` or `generate`, the name given with `--label`, `--note` |
| `model`, `n_ctx` | the served model id (or the model directory's name) and the context it was loaded for |
| `precision`, `kv_cache_precision`, `state_precision`, `draft_precision` | as the server's model description states them (generate mode: the weight precision the engine prints with `--verbose`, else the `--precision` option, followed by `(lm-head <p>)` when `--lm-head` asks for an FP8 readout matrix, and the `--kv-cache` option; the state and drafter precision are not recorded) |
| `drafters` / `drafter`, `draft_model`, `draft_k` | the drafters, drafter checkpoint and widths the model description states (server), or the `--spec` / `--draft-model` / `--draft-k` options (generate) |
| `requested_method`, `method` | the `gaudium_method` asked for, and the method label the engine reports |
| `prompt_name`, `prompt_type`, `think`, `max_tokens` | the prompt and how it was asked |
| `sampling` | `"greedy"`, or `{temperature, top_k, top_p, min_p, seed}` |
| `repeat`, `cold_prefill` | the repeat number (1..R; warm-ups are not recorded), and that no prefix was reused |
| `context_tokens`, `reused_tokens` | the prompt's tokens, of them taken over from a cache (0 in a cold run) |
| `prefill_ms`, `prefill_tok_s` | the engine's prefill time to the first token and its rate |
| `ttft_client_ms`, `wall_ms`, `queued_ms` | the client's time to the first streamed text, the request's wall time, the time it waited for the card |
| `gen_tokens`, `decode_ms`, `decode_tok_s` | tokens generated (the first included) and the decode time and rate of those after the first |
| `launches`, `tok_per_launch`, `ms_per_launch` | decode launches, and tokens and time per launch |
| `drafted`, `accepted`, `acceptance`, `accept_per_pos`, `accept_sequence` | what the drafts did (speculative methods) |
| `agreement` | `{reference, is_reference}` on the reference run; else `{reference, identical, first_divergence}` |
| `tokens_sha256` (and `tokens` with `--keep-tokens`) | the generated stream, to compare across days (every request names the same day, `chat_template_kwargs.current_date`, for a model whose template writes the date into the prompt) |
| `host_load` | the 1-minute load average at the start and the end |
| `recipe_ms_in_prefill` | generate mode: recipe loading or compiling inside the first request's prefill |
| `error` | the request failed; no numbers |

## Comparing

```bash
tools/bench/compare.py results.jsonl                     # one table per configuration
tools/bench/compare.py main.jsonl branch.jsonl           # rows side by side with the ratios
tools/bench/compare.py all.jsonl --by label --base main  # one file, sets told apart by a field
```

A row is one configuration x prompt x sampling x method, the mean over its repeats (with the
standard deviation of the decode rate and the prefill time when there are several). Every row
says whether all its runs were identical to their reference. Two sets are compared only on rows
whose configuration and row fields match; the rest are counted, never matched up across
configurations; a paired row also says whether both sets generated the same tokens (by the
records' token digests). A row that holds the reference run says so, and whether its repeats matched it.
Records of failed requests carry no numbers: they are counted under the tables, never averaged.
`--json` prints the rows as JSON.

The harness's own tests run without a card:
`python3 -m unittest discover -s tools/bench -p 'test_*.py'`.
