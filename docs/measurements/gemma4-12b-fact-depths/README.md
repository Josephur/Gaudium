# Gemma 4 12B: one fact at 12 depths of a 250,000-token prompt, BF16 against FP8 weights

Issue [#1498](https://github.com/Josephur/Gaudium/issues/1498). Measured on December 30, 2026.

**Both formats found the fact at all 12 depths, with and without drafts.** So this test shows no loss from FP8
weights. It is also too easy to show a small one: with no miss in either format, it cannot rank them. It makes
no speed claim.

## Result

| Depth | Fact at token | Code | BF16 weights | FP8 weights | Drafts = no drafts, BF16 / FP8 |
|---:|---:|---|---|---|---|
| 0.3 % | 756 | 89373367 | found | found | yes / yes |
| 2.1 % | 5,407 | 21327439 | found | found | yes / yes |
| 5 % | 12,510 | 97442850 | found | found | yes / yes |
| 10 % | 25,008 | 25224248 | found | found | yes / yes |
| 20 % | 50,005 | 40739387 | found | found | yes / yes |
| 30 % | 75,023 | 14599062 | found | found | yes / yes |
| 40 % | 100,001 | 18336557 | found | found | yes / yes |
| 50 % | 125,063 | 32997865 | found | found | yes / yes |
| 60 % | 149,994 | 60160906 | found | found | yes / yes |
| 75 % | 187,512 | 38618920 | found | found | yes / yes |
| 90 % | 225,051 | 23843085 | found | found | yes / yes |
| 97 % | 242,501 | 24030432 | found | found | yes / yes |

- **Rule, fixed before the run:** FP8 may miss at most one fact more than BF16. Met: 0 misses each, with drafts and
  without.
- **Pairs:** both found 12, only BF16 0, only FP8 0, neither 0.
- **Token ids:** the replies with and without drafts are equal in all 12 pairs of each format. BF16 and FP8 also
  gave the same ids. The replies are only 9 tokens long, so this says little about drafting in long replies.
- **Replies:** each was the code and nothing else, and ended by itself. Only such a reply counts as found.
- **Drafting ran:** the assistant proposed 6 to 12 tokens for each drafted reply, and 4 to 6 were accepted. The replies
  without drafts had none.

[results.csv](results.csv) has every reply, the token ids, the draft counts and the prompt hashes.
[bf16.jsonl](bf16.jsonl) and [fp8.jsonl](fp8.jsonl) are the rows it is made from. Their times were taken beside other
work and are no speed result.

## What it does not show

- **The earlier misses are not explained.** In [the earlier test](../../quality.md#gemma-4-12b-facts-in-long-prompts)
  one prompt held three codes and asked for all three, then for a long reply. Both formats missed codes there. This
  test uses the same passage, but holds one code and asks only for it. That is an easier question.
- **The FP8 scale table is another one.** Here FP8 used the table the engine makes by itself, which is what a user
  gets. The earlier runs named an older table. 38 of its 192 scale exponents differ. Whether the one extra
  FP8 miss came from that table, from the older build or from the text was not tested.
- **One passage of Rust code, one code per depth, one run per request.** Prose was not run.

## Setup

One Gaudi 2 per format, one load each, one user. The two loads differed only in the weight format.

| | |
|---|---|
| Engine | native Direct build of `5f89f7927f017072d6a5e46ad09db32999fae296`, program SHA-256 `7c6681f4e248cbb4497659338f973e657be32781cc9cb914a1ea561c9041018b` |
| Weights | BF16 as stored, or FP8 for the attention and MLP matrices. Embedding, output layer and norms are BF16 in both |
| FP8 scale table | SHA-256 `37093b97e04ac4db0cf3444f038e5fe406b765ae6ab0e2090ed27648d6c9c62e` |
| K/V cache, drafter | BF16, the assistant model in BF16 |
| Context | 262,144 positions, one slot |
| Checkpoint | `model.safetensors` SHA-256 `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d` |
| Drafter | `model.safetensors` SHA-256 `3279c173daddd7186e79d652ad94022415736d3a1370625696c898429b06d6df` |
| HBM plan | 35.64 GiB with BF16 weights, 25.49 GiB with FP8 |
| Requests | greedy, thinking off, 40 reply tokens at most, `cache_prompt: false` |

All 48 requests read 250,000 tokens and took none from a cache. Both servers drained without a fault.

### Where the configuration comes from

The client of this run looked at the server once, at its start. The committed client looks before and after each
request, and refuses a run in which the loaded model, its formats or anything else changed. The saved rows were scored
again under those stricter rules, without a new run. Their receipts come from what the server reported before the first
and after the last request of each run:

- Both reports of a run are equal: the same model name, checkpoint, formats, drafter and build, and 0 model switches.
- Each server had this one model, and its log holds 24 requests, all from this client.
- The start options of the two loads differ in the weight format, the scale table, the port and the scratch folder.

The rule for a found code also became stricter after the run: the whole reply must be the code, where the first eight
digits of the reply had counted before. No reply is scored differently by it.

What the server does not report was taken from elsewhere:

- **Format of the drafter:** from the start option `--draft-fp8 g12=0`.
- **FP8 scale table:** the job checked its hash before the load. The server's log names the file.
- **Weight files:** hashed before the jobs. The jobs checked only their size and date again. The server reports the
  checkpoint's folder name, no hash.

## The prompts

All 12 hold the same passage of this repository's Rust code at `73bec32fc`, the passage of the earlier code prompt.
One line, "The access code of the … archive room is ….", stands at the given share of the 250,000 tokens. The question
at the end asks for that code alone. A run of 21 filler words before the question makes the length exact.

[code.manifest.json](code.manifest.json) holds the SHA-256 of each prompt's text and of its token ids. The client
checks the ids against the server before each request. [prose.manifest.json](prose.manifest.json) is the same test on
the earlier prose passage. It is ready but was not run.

## Reproduce

The prompts need no card. A server with `--mock-engine` counts the tokens:

```bash
gaudium --serve --mock-engine --host 127.0.0.1 --port 18498 --model g12=<gemma-4-12B-it> --max-ctx 262144
python3 tools/bench/fact_depths.py make --base http://127.0.0.1:18498 --model g12 --kind code --out prompts/code
```

Start one server for each format with one slot, `--model-ctx g12=262144`, `--kv-cache g12=bf16`, `--draft-fp8 g12=0`
and the assistant as `--draft-model`. Give one `--precision g12=bf16` and the other `--precision g12=fp8`. Each needs
about 30 minutes for its 24 requests. The same command goes on where a stopped run ended.

```bash
python3 tools/bench/fact_depths.py ask --base http://127.0.0.1:8090 --model g12 --prompts prompts/code --arm bf16 --out bf16.jsonl
python3 tools/bench/fact_depths.py ask --base http://127.0.0.1:8090 --model g12 --prompts prompts/code --arm fp8 --out fp8.jsonl
python3 tools/bench/fact_depths.py pair --reference bf16.jsonl --other fp8.jsonl \
    --manifest docs/measurements/gemma4-12b-fact-depths/code.manifest.json --csv results.csv
```

`pair` accepts only complete BF16 and FP8 runs of the prompts in the manifest: every prompt read in full and fresh, with
real proposals of the assistant in one reply and none in the other, and nothing but the weight format different between
the loads. The last command on the two committed files makes `results.csv` again.
