# Offline Qwen4 quality checks

These tools prepare deterministic inputs and score saved results. They never start inference, dispatch a tool call or contact a server. They use the checkout's Qwen4 tokenizer, chat template and server output parser. The original [quality suite](../quality.py) supplies the haystack vocabulary and teacher-forcing corpus. [check_direct.py](../check_direct.py) supplies the CLI record and row-hash readers.

## Build and verify

Start in any Gaudium checkout with Rust, Bash, Python 3.10+ and NumPy. Set `model` to the Qwen4-35B-A3B model directory containing the tokenizer and configuration. The offline build uses already cached Cargo dependencies. Rebuild the helper when changing revisions.

```bash
repo=$(git rev-parse --show-toplevel)
src="$repo/tools/quality/sixlet"
work=$(mktemp -d)
cargo build --manifest-path "$repo/gaudium/Cargo.toml" --lib --release \
    --locked --offline --target-dir "$work/target"
lib="$work/target/release"
deps=(-L "dependency=$lib/deps")
for dep in "$lib"/build/g2cf-*/*/out; do
    if test -d "$dep"; then deps+=(-L "dependency=$dep"); fi
done
rustc --edition 2021 -C opt-level=2 --extern "gaudium=$lib/libgaudium.rlib" \
    "${deps[@]}" "$src/host.rs" -o "$work/host"
host=(--host "$work/host" --model "$model")
python3 -B "$src/test_logits.py"
python3 -B "$src/test_screen.py" "${host[@]}"
python3 -B "$src/screen.py" prepare "${host[@]}" --out "$work/inputs"
```

Preparation requires a new directory. The default covers three fresh depths at each of 3944, 4064, 8192, 32768, 131072, 262144 and 1048544 input tokens. The last length leaves 32 reply positions within 1048576. Restrict generation with `--lengths 8192 32768` or pass `--lengths` alone for the eight tasks and teacher-forcing corpus. The integration test checks byte-level fixture hashes and replays correct and malformed function calls.

## Grade saved free generations

Set the file variables to the archived inputs and outputs of the runs under comparison. The commands print JSON to stdout. Omit `--reference` for an absolute score. Both runs must have completed successfully. Keep model, decoding settings, input order and reply limits matched.

```bash
python3 -B "$src/screen.py" tasks "${host[@]}" \
    --reference "$reference_log" --cli "$candidate_log"
python3 -B "$src/screen.py" tasks "${host[@]}" --require-identical \
    --reference-cli "$reference_log" --prompts "$work/inputs/v2/tasks.jsonl" \
    --batch "$candidate_answers"
python3 -B "$src/screen.py" niah "${host[@]}" --length 32768 \
    --prompts "$batch_inputs" --reference "$reference_answers" \
    --batch "$candidate_answers" --require-identical
```

Both screens accept verbose greedy CLI logs with `PROMPT_IDS`, `TOKENS` and request records, or saved batch answers with the corresponding `--prompts` JSONL. CLI scoring checks every prompt ID. Batch scoring verifies the archived input against regenerated IDs, then matches responses by ID and length. A batch response cannot independently prove which input was actually consumed.

- **Tasks V2** uses `v2/tasks.order`, eight `.ids` files and a 768-token reserve. The matching request files describe the tools and JSON schemas. Raw prompt IDs alone do not enforce a grammar. The grader interprets the boolean expression on all eight input combinations and checks exact typed values, duplicate keys and tool arguments. A correct final answer after working or a fenced JSON object can earn content credit while failing strict formatting. Without a reference, all eight strict checks must pass. With a reference, losing any previously successful strict or content check fails, even if other cases improve. A relative pass can still contain failures shared by both runs.
- **Needle retrieval** requires one correct five-digit answer, bare or inside one matched Markdown wrapper. Use `--require-bare` to disallow wrappers. Each `niah-<length>.meta.json` records the actual position, key and prompt hash. Use `--depth 10`, `50` or `90` for a single request. Use `--reserve 24` for a short control with that actual reply limit.
- **Stop integrity** is independent. An absent EOS, extra IDs after the first EOS, or a contradictory batch stop flag fails the screen even if the visible answer is right. `--require-identical` also compares the entire generated ID stream, including stop tokens. Use it for lossless changes at matched precision.

## Check lossless prompt lookup

Use the helper and variables from **Build and verify**. Set each log variable to a completed verbose CLI log with prompt and generated ID dumps, numbered greedy requests, timings, EOS flags and method lines.

```bash
python3 -B "$src/test_lookup.py" "${host[@]}"
python3 -B "$src/lookup.py" prepare "${host[@]}" --out "$work/lookup"
python3 -B "$src/lookup.py" compare "${host[@]}" --k0 "$k0_log" \
    --draft "$dflash_log" --lookup "$lookup_log"
python3 -B "$src/lookup.py" compare "${host[@]}" --k0 "$k0_log" --paired "$paired_log"
```

Preparation writes seven no-thinking chat prompts as comma-separated IDs, a manifest with targets and hashes, and the request orders. Use `lookup.order` for each separate run, including the K=0 control. Match the model, kernels and precision across runs and the drafter across both speculative arms. The screen expects uncached BF16 Direct greedy generation, a 4096-token context, 3968 served positions, a 320-token reply cap and adaptive widths 1, 3 and 7. The 3917-token edge case leaves 51 reply positions. The grader regenerates prompts and checks all IDs. It checks matching model, kernel and drafter arguments when every log includes a `--generate` command echo. Without echoes, verify the configuration independently.

Use `--paired` for a single archived run instrumented to switch lookup per request. The standard method line identifies each arm. The grader recognizes both `initial.tsv` (22 pairs) and `revised.tsv` (30 pairs). Each row names a prompt and arm. Adjacent pairs alternate which arm goes first. The initial order starts with one warmup pair, makes four passes through the five core prompts in alternating directions and ends with the edge case. The revised order starts with two warmup pairs and adds the edge and a repeat of the non-copy prompt to each pass.

Every output must match K=0 through its final EOS, including the stop ID and flag. Each copy and edit must also match its target with at most one trailing newline. The non-copy task requires the exact ordered JSON integer sequence. The report separates verbatim text from content correctness and withholds speed summaries on failure.

Warmups are checked and excluded from totals. Review copy/edit, non-copy and edge results separately. The core total excludes the edge and includes every non-copy repeat. Ratios divide DFlash2 latency by lookup latency, so values above one favor lookup. AL divides decode tokens by launches. Prefill includes the first generated token. Engine end-to-end throughput divides all output tokens by summed prefill and decode time, excluding setup and process overhead. K=0 totals always describe the single control pass.

For sampled requests, [exercise prompt lookup over HTTP](lookup_http.md) and compare every generated token and finish reason with the same-seed K=0 response. The client also checks cancellation, recovery and log probabilities.

## Compare saved full logits

The two files must contain headerless little-endian BF16 next-token logits in vocabulary order. Each row predicts one forced label after the prefix and all preceding labels. Supply a matching verbose teacher-forcing log with both token dumps, `--sample-check` and every row's SHA256 digest for each file. The standard CLI can log hashes. This comparison additionally requires archived raw rows from an instrumented run. Neither top-k lists nor hashes can reconstruct a distribution.

```bash
python3 -B "$src/compare_logits.py" "$reference_rows" "$candidate_rows" \
    --prefix "$work/inputs/texts.prefix.ids" --labels "$work/inputs/texts.rest.ids" \
    --reference-log "$reference_teacher_log" --candidate-log "$candidate_teacher_log" \
    --rows-out "$work/per-row.jsonl"
```

The comparator verifies labels, row order, byte counts, finiteness, top-1 counts, losses and per-row digests. It reads one pair of vocabulary rows at a time. Both KL directions and NLL are in nats per token. PPL is the exponential of mean NLL. Overflowing exponentials are reported as JSON null. The optional `--raw` mode skips log verification and labels the result unverified. It cannot establish alignment. Use `--require-identical` for a bitwise equality gate. Otherwise the numeric report has no pass threshold.

**Why function calling and other free generations matter.** Teacher forcing always supplies the correct history. Lower mean PPL can coexist with a changed top prediction at a critical step. In free generation that choice changes subsequent inputs. A lost leading zero, wrong tool, dropped field or incorrect calculation can invalidate the result despite better mean likelihood. Review individual cases and retrieval separately from aggregate scores.

Exit status 0 means the selected checks passed, 1 means a failed quality or identity gate, and 2 means invalid evidence or arguments. Keep generated inputs, dumps and logs outside the repository.

## Compare K=0 lane counts

Use [lanes.py](lanes.py) on saved Qwen4 Direct batch runs
with 2–64 lanes and a 4,096-position context. Use the same BF16 model,
kernel bundle, generation options and input bytes in all runs. Each
JSONL request needs a unique string `id`, an array of `prompt_ids` and
a positive `max_new`. The [two-lane short suite](b2.md) provides a small
input that exercises lane reuse. The CLI seeds request `i` (counted
from zero in the prompt file) with `seed ^ (i << 16)`, so two runs of the
same file give each request the same seed. An input at position 4,095
can still produce one output.

For each run, capture the following in one log.

1. Save the output of `sha256sum "$prompts"` and verify that entry with
   `sha256sum -c` against the file actually submitted to the engine.
2. Log the shell-quoted, non-secret batch arguments on one line starting
   with `--q4-direct-batch`. Include `--model`, `--kernels`, `--lanes`,
   `--max-ctx 4096`, `--max-new`, `--seed`, `--temperature`, `--prompts`
   and `--out`. Preserve any `--h6 <path>`, `--top-k`, `--top-p` or
   `--no-eos` setting.
   Keep credentials and device grants out of the log.
3. Save full stderr and the exit status from GNU time in verbose mode.
   Keep the output JSONL in its original completion order. Each current
   log has a `[q4-batch] live` header with the device memory breakdown
   in bytes (weights, KV, state, scratch and other), a `lane=` timing
   and `reply` record per answer, and a final `DONE` line.

```bash
python3 -B "$src/test_lanes.py"
python3 -B "$src/test_main_format.py"
python3 -B "$src/lanes.py" --prompts "$prompts" \
    --run "$small_log" "$small_answers" --run "$large_log" "$large_answers"
```

The checker follows the scheduler step and lane recorded for each
completed ID. It checks refill order, EOS location, caps, total steps,
timing and every output ID. Live runs can use several widths within one
request, so the single panel width and mean active lane count are null. In greedy runs it also requires repeated prompts with the
same limit to give the same output. Sampled duplicates use different
seeds and are not compared. Wall rate
includes all prompt and generation steps. The first-token percentiles
start at lane admission and exclude time waiting for a lane. Per-lane
decode divides outputs after the first by summed lane decode time.
Capture executable and weight digests separately. Matching command
paths alone cannot authenticate those files. The digest and sampler
arguments check consistency within the supplied logs. They cannot
prove what a binary read or how it used the seed. Keep the digest,
verification, argument line, batch messages and exit in execution
order. Retain every batch message.

For archived single-panel logs only, add `--queue-clock` to bound the median and 95th percentile time to
the first prediction since the whole batch started. This applies to
the closed FIFO runner with one input per active lane per step.
The batch clock begins after model loading and prompt parsing. A
request waits for a vacant lane before its own TTFT clock starts.
Neither clock includes delivery over HTTP.

For each step, admissions in lane order precede one shared prediction
timestamp. Completions in lane order precede the next admissions.
The checker constrains this sequence using the printed admission-to-first
and first-to-completion durations (±0.0005 ms each) and the batch
duration (±0.05 ms). It propagates lower bounds forward from batch start
and backward from batch end. The two endpoints for each percentile
are timing bounds for that one run. The median averages the middle pair
for an even count and p95 uses nearest rank. A contradiction fails the
check. Use original logs with the printed precision intact.

See [measured lane counts](../../../docs/measurements/qwen4-direct-token/batches.md) for the three workload comparisons.

## Compare single-lane prefill

[The prefill checker](prefill.py) compares two or more saved greedy
`--q4-direct-batch --lanes 1` runs. Use the same log and prompt format as
the lane comparison above. Keep the same model, prompt bytes, context,
seed and stopping rules. Record a `--max-ctx` in whole 4,096-token chunks,
up to 1,048,576. Supply `--temperature 0` and include the actual
`--q4-prompt-128` or `--q4-prompt-256` switch if used. Save the
`[gaudium] Qwen4 Direct prompt widths` line as well as the batch records.
Allow 128 positions beyond the prompt and requested reply. A refusal
identifies the row and the command exits with an error after processing
the other valid rows. Use a successful run for comparison.

```bash
python3 -B "$src/test_prefill.py"
python3 -B "$src/prefill.py" --prompts "$prompts" \
    --run "$control_log" "$control_answers" --run "$wide_log" "$wide_answers"
```

Add `--allow-kernel-change` when the two programs require different kernel
directories. The report includes both paths. Verify the checkpoint, build
and kernel digests separately. Paths and logs alone cannot prove which
bytes the device executed.

Live runs report loaded prompt widths and count decode launches after
the first output. Prompt steps are null because the owner can pad and
combine tiles. Loaded widths alone do not show which tiles ran.

For archived logs the checker reconstructs launch counts from the widest complete
prompt panel at each position. The last prompt position predicts the
first output. Each later output takes a single-row step. It checks all
output IDs, EOS decisions, repeated prompts, rates and the total step
count. The reconstruction relies on the recorded program inventory and
the greedy panel selection rule. It cannot prove individual dispatches.

The [format test](test_main_format.py) requires `rustc`. It compiles the
engine log formatters and JSONL writer and replays their output with
the lane, prefill and paired checkers. The test needs no card or weights.

For the extended 256-row build, retain the reset program's free page
count before the upload record. Up to 303,104 allocated positions, that
build uses ten sections and handles remainders with eight-row and
single-row steps. At 307,200 positions and above it uses twenty sections
and only single-row steps for the remainder. The checker requires a
separate reset record in that case. It accepts older short-context runs
without this record and reports the corresponding count as null. The
engine on main limits `--q4-prompt-256` to 49,152 positions and prints
no reset record. That part of the checker applies to the older
extended build only.

For a mixture of retrieval prompts and shorter tasks, the report splits
the longest inputs from all shorter requests. Within each group it uses
the median first-token time, total input tokens divided by total prefill
time, and post-first tokens divided by total decode time. The group
output rate uses summed request times. The scheduler rate uses the whole
batch interval, excluding loading, file parsing and teardown. For very
long prompts the logged output rate can round to zero. The checker
verifies the rounding and computes the rate from the output count and
elapsed time. Grade retrieval and task accuracy separately. Matching
outputs can include the same mistakes in every build.
