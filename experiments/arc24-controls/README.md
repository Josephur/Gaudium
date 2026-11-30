# DSpine controls and NIC ARC experiments

The [24-core physical experiment](PHYSICAL.md) runs a sharded confirmed-history predictor alongside the target on one card. Its records include gated controls, consumed and accepted rows, per-core work and the original-primary readback audit.

## Earlier stock-firmware controls and host replay

These experiments use the 27B model, prompts and first 256 output tokens from the [NIC0 study](../arc-history/RESULTS.md). The on-card controls run the unmodified `de4921b` engine. The 24-shard C predictor cross-compiles for ARC HS4x. Its candidate search runs on the host against recorded histories. These earlier records contain host-search and stock-firmware timings.

Intel documents 24 Gaudi 2 RDMA NICs. The Gaudi Grimoire's tier B hl-thunk source identifies the engine ARC IDs. The engine's existing graph lookup uses 24 **TPC** scan partitions. The physical control numbers measure model generation with that graph or ordinary DSpine. [Intel architecture](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html) · [Intel engine definitions](https://github.com/HabanaAI/hl-thunk-open/blob/2a0673214b7ac03fefac5639b53d63fc3206ec49/tests/engines-arc/include/gaudi2/gaudi2_arc_common_packets.h) · [Graph implementation](../../gaudium/src/engine/dspine.rs)

## Physical results

Across 96 timed requests each output matched its 256-token K=0 trace. The additional live K=0 comparison matched on all six prompts. The shorter graph passed 8/8 vision-suite identity and 8/8 semantic checks under greedy and seeded sampling, including the follow-on text request. [Exactness records](exactness.json) Each cell below is the arithmetic mean of two processes. All columns use stock NIC firmware and the same engine binary. The shorter-root experiment changes the graph policy.

| Prompt | Base decode tok/s | Graph decode tok/s | Base / graph prefill ms | Graph, shorter match tok/s | Fixed K=15 graph / shorter tok/s |
|---|---:|---:|---:|---:|---:|
| Code | 345.6 | 332.4 | 24.6 / 24.6 | 324.0 | 355.1 / 345.4 |
| Story | 144.8 | 144.7 | 24.1 / 24.1 | 143.7 | 142.0 / 140.4 |
| Module edit | 681.0 | 1032.2 | 176.3 / 176.3 | 1032.1 | 713.0 / 713.0 |
| Manifest copy | 758.2 | 1077.3 | 176.8 / 176.8 | 1076.5 | 757.3 / 757.3 |
| Long prose | 177.3 | 176.8 | 2422.9 / 2423.7 | 171.2 | 174.3 / 168.7 |
| Long source edit | 590.0 | 595.1 | 1976.5 / 1977.0 | 595.2 | 589.0 / 588.8 |

In the first lease the ordinary adaptive root graph cut the module edit from 18 to 10 launches and the manifest from 16 to 10. At fixed K=15 the graph and base both took 17 launches on the edit and 16 on the manifest. In the second lease the shorter root threshold cost one launch on code and two on long prose, in both adaptive and fixed-width tests. It saved no launches on the other four prompts. These results give no reason to lower the default threshold across requests.

At the 16-token root threshold, replay found an alternate that beat a competing primary at 13 of 255 manifest roots and five long-edit roots. At 29 manifest roots and 32 long-edit roots the primary beat an available alternate. On the other four fixtures the alternate won only when the strict root lookup had no proposal. The ordinary DSpine block may already cover such positions. These replay counts describe candidate availability. The separate physical experiment measures acceptance at the launch boundaries actually visited.

The [per-request records](requests.jsonl) include prefill, decode, launches, widths, acceptance, host timings and token hashes. The [chart data](chart.csv) retain each comparison suite and the fixed-width controls.

## Card runs

Use the single-card lease and the owning process's normal stock runtime configuration. Each label below starts a fresh engine process. All six requests share a model load. Use the base engine and kernel set identified by the [previous configuration](../arc-history/records/configuration.json), including per-channel FP8 weights, BF16 KV, F32 recurrent state and the DSpine-b16 drafter. The common arguments are

```sh
--generate --model "$MODEL" --fp8-cache "$FP8_CACHE" --kernels "$KERNELS" \
--cache-dir "$CACHE" --spec dspine --draft-model "$DRAFTER" --seed 2026 \
--verbose --max-ctx 20480 --max-new 256 --dump-tokens \
--prompt-ids-file "$CODE_IDS" --prompt-ids-file "$STORY_IDS" \
--prompt-ids-file "$LONG_PROSE_IDS" --chat --no-think \
--also-prompt-file "$EDIT" --also-prompt-file "$MANIFEST" --also-prompt-file "$LONG_COPY"
```

Input hashes and short fixtures are in [prompts.json](../arc-history/records/prompts.json). The input order is code, story, long prose, module edit, manifest copy and long source edit. The first decoded ID is timed in prefill. Decode throughput measures the following 255 IDs. Each process runs greedy with the normal two-flight submission setting.

| Arm | Verify widths | Graph options |
|---|---|---|
| base | 7,15 | Default DSpine |
| graph | 7,15,31 | 16 lookup rows, 16-token maximum match, root branch, gate 0.05, shared scratch, full rows 22 |
| shorter | 7,15,31 | Same graph options, with both branch thresholds set to 4 |
| fixedbase, fixedgraph, fixedshorter | 15 | Corresponding arm's options |

The graph arguments are `--draft-lookup 16 --draft-lookup-match 16 --draft-lookup-branch root --draft-gate 0.05 --draft-share-scratch 1 --draft-full-rows 22`. The shorter-match arm adds `--draft-lookup-branch-min 4 --draft-lookup-branch-low 4`. Use `--draft-k` for the width choices. A fixed width holds the maximum work per launch constant. Each gate still decides how many rows are valid, and acceptance can change the number of launches.

The first lease uses base1, graph1, graph2, base2, fixedbase1, fixedgraph1, fixedgraph2, fixedbase2. The second uses graph1, shorter1, shorter2, graph2, fixedgraph1, fixedshorter1, fixedshorter2, fixedgraph2. The final text identity check uses shorter with `--compare-k0`. The vision check uses the standard suite's 27B FP8 DSpine row with the same shorter graph options. The last two checks are excluded from timings. Model loading and startup graph compilation are outside the per-request timing. The first graph process in the first lease compiled 36 step recipes during startup.

Name each timed process log after its arm and repeat, e.g. `fixedgraph2.log`. Run `python3 collect.py BASELINE_LOG_DIR THRESHOLD_LOG_DIR OUTPUT_DIR` to check every ID against the stored K=0 sequence and regenerate the request records and chart means. The host enqueue, wait and readback timings measure host elapsed time per launch. The runs did not instrument device-engine occupancy.

## Search replay

`replay.py` keeps an index per request. Each confirmed four-token key belongs to one of 24 disjoint shards by its end position modulo 24. At every confirmed output root it ranks earlier matching occurrences by suffix length, then by recency. The primary candidate models the existing longest-match root search with a 16-token length cap. It evaluates both endpoints of the ordinary adaptive branch threshold, 8 and 16. The alternate search considers suffixes up to 64 tokens, with at least four matching tokens. When the primary exists, the alternate must have a distinct first token. Both continuations stop at masked positions and are capped at 16 tokens. The search sees only the prompt and confirmed output through the query root.

Run from this directory with the base binary, tokenizer and the two long fixtures. The file hashes and tokenized prompt lengths are checked before replay.

```sh
python3 replay.py --engine "$ENGINE" --model "$MODEL" \
  --long-prose "$LONG_PROSE_IDS" --long-copy "$LONG_COPY" > replay.jsonl
```

Each fixture contributes 255 overlapping roots per threshold. Wins count roots whose alternate matches more of the subsequent K=0 output. These are opportunity counts. Actual launches visit a subset of the roots, and the device drafter can already supply the same tokens when the root branch is unused. No replay counter measures a physical launch, useful consumption by the verifier or net additional model output.

## Shard implementation

[shard.c](shard.c) accepts a read-only confirmed-token buffer and keeps a 128-bucket index and 1,024 collision links per shard across appends. Each shard indexes one end position in every 24. It evicts ends at a distance of 24,576 tokens. It returns the best 16-token-capped primary and the two longest alternatives with different first IDs. Returning two distinct first IDs per shard preserves the best alternative when reduction excludes the primary's first ID. The merged result contains at most one alternate. Request and cursor checks reject a stale query, and reset clears the prior request's index. A caller must keep the confirmed prefix immutable for the duration of a search. The prototype does not supply a device transport or a model-graph consumer.

Build the pure search for ARC or run its native differential check:

```sh
arc-elf32-gcc -mcpu=hs4x -std=c11 -O2 -Wall -Wextra -Werror -c shard.c -o "$OUT/shard.o"
cc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC shard.c -o "$OUT/shard.so"
python3 check_shards.py --library "$OUT/shard.so" --engine "$ENGINE" --model "$MODEL" \
  --long-prose "$LONG_PROSE_IDS" --long-copy "$LONG_COPY" > host-shards.jsonl
```

The check assigns one worker task to each logical shard, compares the merged output at every root and both thresholds with the Python reference, and exercises stale cursors, request mismatches, request reset and masked positions. Native examination counts include hash collisions. All counters in [host-shards.jsonl](host-shards.jsonl) refer to host work.

The [host timing control](host-timing.jsonl) runs the same compiled search and reduces all 24 shard replies to one distinct alternative on one CPU thread. On a Threadripper 3960X with GCC 14.2.0 and `-O2`, median append, search and reduction time ranged from 0.591 to 1.392 µs across prompts. Per-prompt p95 ranged from 0.631 to 2.555 µs. The measurement uses 20 warm repetitions after one unmeasured pass, 255 roots each, with a monotonic clock around the C work. Prompt seeding is timed separately. The immutable history is in host memory. Transport, scheduling, model verification and data acquisition are outside this interval. Every resulting alternate was checked against the replay. To repeat, compile `time_host.c` in place of `shard.c` with the same native flags above, then run `time_host.py` with the same arguments as `check_shards.py`.
