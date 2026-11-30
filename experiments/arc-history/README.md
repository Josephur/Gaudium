# Confirmed-history drafts on a Gaudi 2 NIC ARC

[Physical-card measurements and raw records](RESULTS.md)

The experimental DSpine producer searches recent confirmed text immediately before a verify launch. A single NIC core maintains a 2,048-token circular buffer, hash bucket heads and collision links in its private DCCM. It finds the most recent earlier four-token suffix, compares all four tokens, and sends the following tokens back to the engine. Overlapping copies extend periodically. Image and video positions have the engine's existing mask and terminate a continuation.

The load uses the lab's checked engine startup, the communication layer disabled and the existing process's driver-mapped NIC0 mailbox. The port exchanges incremental token batches and bounded replies. The core supplies the match position and every proposed ID. The host checks the cited suffix and continuation against the request's own masked text. It writes eligible drafts into the existing step-input buffer and launches the normal DSpine target verifier. Request ID, confirmed cursor and payload validity govern eligibility in the verified core. A discarded reply leaves the device drafter's inputs in place. The width policy still chooses K. The experiment uses one step in flight because host draft writes depend on the previous completion.

The driver mapping is supported by the Intel driver test that maps the per-engine DCCM block through the owning descriptor (Gaudi Grimoire, tier B). Firmware execution and acceptance are measured on the card (tier A). [Intel driver test](https://github.com/HabanaAI/hl-thunk-open/blob/2a0673214b7ac03fefac5639b53d63fc3206ec49/tests/gaudi2/hlthunk_tests_gaudi2.c#L2642-L2695)

## Repeat the checks

Build the sanitized host differential test with the two C sources. It compares the index with exhaustive search over 10,000 queries across ring evictions, masked spans, collisions, overlapping matches and the final representable cursor.

```sh
cc -std=c11 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror \
    index.c test_index.c -o /tmp/gaudium-index-test
/tmp/gaudium-index-test
```

From this directory, build the image against the validated hbmwin startup (`crt0.S`, `probe.h`, `link.ld`, `pack.py`). The fourth argument receives the build outputs. Run the lab's image audits and both its QEMU and Ghidra checks with `scenario.txt`. The scenario checks actual reply words, prefix reset, stale appends, message limits, image masking and the startup acknowledgement.

```sh
./build_image.sh "$ARC_TOOLCHAIN_BIN" "$HBMWIN_STARTUP" "$REFERENCE_NIC_IMAGE" "$BUILD_DIR"
```

Build `port.c` as a shared library against the SDK's `hlthunk.h` and `libhl-thunk`. Run the engine under the normal exclusive card procedure with the audited image, the matching SCAL override and the port preloaded. `GAUDIUM_DSPINE_HISTORY=arc` selects the physical producer. `scan` feeds the existing CPU lookup twin's drafts through the same verify path with stock firmware. `arc-check` checks each physical reply against the twin on that step's actual history. `arc-stale` presents the preceding reply to the consumer while the live index continues to advance. The variable is unset for ordinary adaptive DSpine.

The experimental producer initializes after prefill. The engine charges its prompt seeding and subsequent host validation, mailbox traffic and draft uploads to decode. The reported query time includes the mailbox and host validation, and the end-to-end decode figure also includes the upload and verification. Firmware draft acceptance counts rows inside actual verify launches, including the final launch when the request reaches its output limit.
