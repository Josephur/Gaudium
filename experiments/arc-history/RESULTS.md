# Physical Gaudi 2 results

The NIC index supplied verified output tokens on every text workload. Replacing the start of the DSpine draft with the most recent exact four-token match reduced decode throughput on all six prompts. The largest regression was on the manifest copy, where unmodified DSpine already accepted every draft in its 17 launches. The history producer took 33–35 launches.

| Prompt | Input tokens | Prefill ms, base / ARC | Base tok/s | Matched scan tok/s | ARC tok/s | ARC vs base | Launches, base / ARC | ARC drafts accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 39 | 24.6 / 24.6 | 346.1 | 313.6 | 313.2 | -9.5% | 36 / 38 | 2/60 |
| Story | 30 | 24.1 / 24.0 | 145.2 | 141.4 | 141.4 | -2.6% | 93 / 93 | 6/44 |
| Module edit | 1,196 | 176.4 / 176.3 | 681.3 | 596.3 | 593.6 | -12.9% | 18 / 20 | 416/510 |
| Manifest copy | 1,207 | 176.9 / 176.9 | 721.2 | 346.3 | 354.7 | -50.8% | 17 / 33–35 | 434/910 |
| Long prose | 16,384 | 2422.3 / 2422.0 | 175.6 | 165.6 | 165.2 | -5.9% | 65 / 66 | 7/37 |
| Long source edit | 13,451 | 1977.3 / 1975.8 | 596.5 | 463.4 | 462.4 | -22.5% | 18 / 22 | 13/75 |

The short-prompt rates are arithmetic means over two processes per arm. The long prompts have one process per arm. The draft counts sum the ARC replicates. The manifest's adaptive width choices differed between repetitions. These small samples do not resolve sub-percent timing differences. The engine includes the first token in prefill, then times the remaining 255 tokens as decode. On the long source edit, loading its last prefill recipe from cache cost 1.2–1.3 ms in the three timed arms.

At fixed K=15, both producers issued identical numbers of launches and supplied identical accepted/proposed counts for every prompt in both repetitions. The measured difference between the ARC and the matched scan ranged from −0.02% on code to −0.48% on the module edit. On the manifest both accepted 213 of 435 proposals over 30 launches per run. The scan averaged 397.19 tok/s and the ARC 396.35 tok/s. This control isolates the index and mailbox from adaptive width changes.

The existing in-graph lookup used a longer match and a gated branch, with adaptive K of 7, 15 or 31. It produced 977.75 tok/s on the module edit and 1,077.98 tok/s on the manifest. Adding the experimental root overlay to that configuration gave 799.74 and 485.33 tok/s. The matched CPU overlay gave 802.08 and 486.57 tok/s. The in-graph comparison changes both the policy and the available rows.

## Attribution and exactness

The firmware maintained the index, resolved collisions, selected the earlier occurrence and returned each draft ID. Only the benchmark's check mode ran the CPU twin beside the ARC. The ordinary ARC arm validated the reported source without searching the window. The cost of losing the normal two-launch pipeline is included. The stale control kept the physical mailbox traffic and serialized launches but discarded all 163 replies. Its outputs matched K=0 and it supplied zero drafts. On code and story it decoded at 329.86 and 141.45 tok/s, versus 346.1 and 145.2 for the unmodified two-flight baseline.

All six text fixtures matched the unmodified target's K=0 token stream for all 256 tokens. The checked ARC arm agreed with the existing scan at every queried cursor. The standard vision suite passed 8/8 semantic and 8/8 K=0 identity checks under greedy and seeded sampling, plus its follow-on text check. Those short vision answers generated no eligible four-token hits. In the additional image-plus-copy case, the model read the number 4271 and reproduced the passage. Both greedy and seeded sampling accepted 48 of 51 firmware draft rows in five launches with hints, and each output exactly matched its K=0 reference. The suite also passed its follow-on text check.

Text runs used one HL-225, the Qwen3.8-27B-FP8 checkpoint with per-channel FP8 weights, BF16 KV, F32 recurrent state, the normal target verifier and a DSpine-b16 drafter with FP8 layers and full-vocabulary FP8 readout. The comparison base was `de4921b`. The primary policy chose K=7 or 15, greedy with seed 2026. Context limits were 8,192 for the short prompts and 20,480 for the long prompts. Recipe, memory-pool, communication-layer and kernel settings matched across arms. The vision suite used its separately configured 27B checkpoint and FP8 cache.

Per-request prefill and decode timings, verify widths, launches, per-position acceptance, producer counters, and output hashes are in [requests.jsonl](records/requests.jsonl). The exact output IDs are in [tokens.json](records/tokens.json). The [input records](records/prompts.json), [configuration and binary hashes](records/configuration.json), and [vision results](records/vision.json) identify what was measured.
