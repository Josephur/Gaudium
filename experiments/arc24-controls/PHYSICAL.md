# DSpine alternate continuations on 24 physical NIC ARCs

The verifier consumed real firmware replies. Across two pipelined repeats, it accepted 2 of 28 ARC rows on story and 12 of 12 on module edit. Code and manifest consumed zero. In the separate readback audit on the root graph, every accepted ARC ID matched the original DSpine ID at the same row. The ordinary DSpine audit also accepted one story row and six edit rows, all present in its original proposal. The two timed repeats took the same number of launches with consumption enabled and disabled.

| Prompt | Original DSpine | Root graph | Single flight, off | Single flight, on | Pipelined, off | Pipelined, on |
|---|---:|---:|---:|---:|---:|---:|
| Code | 345.6 | 332.3 | 321.6 | 321.7 | 339.3 | 339.4 |
| Story | 144.9 | 144.7 | 142.0 | 141.1 | 144.7 | 144.0 |
| Module edit | 681.0 | 977.3 | 1016.6 | 1017.0 | 947.2 | 947.1 |
| Manifest copy | 720.8 | 1077.7 | 1129.6 | 1129.7 | 1040.6 | 1041.3 |

Values are mean decode tokens/s over two fresh processes per arm. Off means the ARC image ran and consumption was gated off. Against that matched control, the largest pipelined difference was on story, about −0.5%. Two repeats establish the observed outcomes but give little precision on differences this small. Prefill ranged from 24.5–24.9 ms for code, 24.1 ms for story, 176.2–176.4 ms for edit and 176.8–177.0 ms for manifest. Individual timings, accepted rows and hashes are in the [request CSV](physical_chart.csv).

Scheduling affected the copy prompts. The single-flight arms used 10 launches on edit and 9 on manifest, versus 11 and 10 for both pipelined arms. The pipelined arm enqueued ahead on 32 of 37 code launches and 89 of 93 story launches, versus 2 of 11 on edit and 1 of 10 on manifest. This pattern repeated on the second pass. On the first pipelined repeat, the combined mailbox transaction and host validation averaged 0.306–0.407 ms per root across the four prompts. That host elapsed time can overlap the outstanding primary. The data support leaving this predictor opt-in.

## Exactness and card state

All 48 timed requests and eight readback-audit requests reproduced their stored 256-token K=0 traces. A separate live pipelined comparison matched K=0 for all four prompts. The standard vision suite passed 8/8 identity and semantic checks. The copy-after-image suite passed 4/4 with the same checks, including the follow-on text request. Both suites included greedy and seeded sampling. The image-copy queries found five candidates in six searches and one confirmed continuation per sampling mode. No remaining ARC rows entered a subsequent verify launch on those image requests. The card stayed operational with zero additional hard resets.

## Hardware and method

One Gaudi 2 HL-225 hosted a single owning engine process for each run. Its SCAL configuration loaded the experimental image on the NIC scale-up cluster with the communication layer disabled. Each ARC kept a private 2,048-token circular history and indexed every 24th possible end position, relative to the start of the seed. This window fits the index and its collision links in each core's private memory. The earlier [host replay](README.md#search-replay) used a 24,576-position index and a shared immutable transcript.

The host submitted each batch to all 24 mailboxes before gathering replies. It obtained each mapping from the descriptor already owned by the engine, checked image version, run state and expected ARC number on **every** mapping, and required a matching acknowledgement, epoch and end position for every transaction. No data-plane network operations or second device opener were involved. Intel's driver test maps an engine's private block through the owning descriptor (Gaudi Grimoire, tier B). Intel documents the runtime engine-image directory. The per-core counters are physical measurements (tier A). [Intel driver test](https://github.com/HabanaAI/hl-thunk-open/blob/2a0673214b7ac03fefac5639b53d63fc3206ec49/tests/gaudi2/hlthunk_tests_gaudi2.c#L2642-L2695) · [Intel SDK environment](https://docs.habana.ai/en/latest/Installation_Guide/Driver_Installation.html)

Each shard considered matches of 4 through 64 confirmed tokens, broke ties by recency, and returned up to 16 IDs. Negative image or video markers terminate matches and proposed continuations. The process selected the longest reported match across lanes, breaking ties by source position. The host checked the source key and every proposed ID against its own masked confirmed text. The physical window is shorter than the earlier replay window. The physical reducer keeps the longest candidate per root and tests divergence against the actual primary launch.

The first launch at a queried root verified the existing DSpine inputs. While it ran, the host transacted with the ARCs. A candidate carried the request epoch, confirmed cursor and root token. To continue the alternate, **every** ID emitted by the primary launch, including its target bonus, had to match the corresponding candidate prefix. The primary also had to miss a draft inside its valid rows. The next launch used the confirmed bonus as root and the remaining candidate IDs up to its existing valid-row capacity. The target verified those rows normally.

The single-flight arm waited for each primary before enqueuing its successor. The pipelined arm allowed a second model launch on a search miss. A candidate reserved the successor until the first launch supplied the evidence needed to consume or discard it. Mailbox submission and gathering were synchronous on the host in both cases, and overlapped an already submitted model launch. Each gated-off control used the same image, search, matching, and scheduling policy as its enabled arm, suppressing the upload. An additional untimed audit read the untouched primary IDs at the next root before the upload. Accepted rows after the first primary difference count how far the alternate extended that particular launch. Throughput and launches per completed request measure net benefit.

## Reproduction

Build the device image using the same validated engine startup used by the [NIC0 experiment](../arc-history/README.md). Supply the sharded translation unit as the fifth argument. It uses the fixed mailbox ABI shared with the host port. Build the port in the SDK environment and run the native search comparison separately.

```sh
../arc-history/build_image.sh "$ARC_TOOLCHAIN_BIN" "$HBMWIN_STARTUP" \
    "$REFERENCE_NIC_IMAGE" "$OUT" firmware.c
cc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC $THUNK_CFLAGS port.c \
    $THUNK_LDFLAGS -lhl-thunk -o "$OUT/port.so"
cc -std=c11 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror \
    test_physical.c -o "$OUT/test-physical"
"$OUT/test-physical"
```

Run the startup harness's QEMU and Ghidra scenarios against the packed ELF using [scenario.txt](scenario.txt). The checks cover the startup acknowledgement, a nonzero shard number, row contents, the number of examined positions, the match length, and invalid epoch and batch requests. The native differential test checks each core against an exhaustive search across evictions, masked spans, reseeding, periodic continuations and two absolute seed offsets. The initial simulator disagreement on the modulo-based shard assignment was resolved with an explicit round-robin lane counter. Both emulators checked the final image.

Timed text runs used Qwen3.8-27B per-channel FP8 weights, BF16 KV, F32 recurrent state, the DSpine-b16 drafter with FP8 layers and full-vocabulary FP8 draft readout, and the existing target verify path. The context limit was 20,480. Each fresh process served the same code, story, module-edit and manifest-copy prompts in that order, with greedy decoding, seed 2026, and 256 output IDs. Input fixtures and hashes are in [prompts.json](../arc-history/records/prompts.json). The first output was timed with prefill. Acceptance counts include the final verify launch, even when the output budget truncates some of its emitted rows. The remaining 255 formed the decode interval, which includes ARC history seeding. Startup and loading were outside the request timings. All arms used the same binary, kernels, recipe cache, 16 MiB recipe ring and 20 MiB firmware pool. The stock control used the resident firmware configuration. The ARC arms preloaded the experimental port and selected the audited SCAL image only for that process.

Use the [stock control CLI and graph options](README.md#card-runs) with the four prompts above. Original DSpine used adaptive K=7,15. The root graph and the experimental timings used adaptive K=7,15,31, 16 lookup rows, a 16-token maximum lookup match, gate 0.05, shared scratch and 22 full rows. For each experimental arm set `GAUDIUM_DSPINE_HISTORY` to `arc24-sync`, `arc24-sync-off`, `arc24` or `arc24-off`. Select `arc24-audit` for the untimed primary readback. The reference and graph controls leave the variable unset.

[Request measurements and chart data](physical_chart.csv) retain individual repeats. Empty ARC cells indicate a stock-firmware arm or a metric collected only during an audit. [Per-core measurements](physical_cores.csv) include acknowledged command and search counts, examined candidate ends reported by firmware, nonempty local replies and global selection counts. Each search sends a query to every lane. A lane can acknowledge a search and examine zero candidates. Run `python3 collect_physical.py LOG_DIR OUTPUT_DIR` to check each emitted token against K=0 and regenerate both CSVs.

The measured engine source is commit `f7ccb1c`. SHA-256 fingerprints are `9780755cb920ca9abdb7b0992280ca1030a11c76cda321176ea052f9cef6319d` for the release executable, `44785a13703083ce655fa40f1caa4724196355af27db35de5eeb247ad2c64097` for the packed firmware and `568fdfd6a8ea182ce29d953c480f43892cf6eaa53546eb80b90d7105fdf3ac01` for the in-process port.
