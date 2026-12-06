# Qwen4-35B-A3B native-context needle retrieval

Issue [#317](https://github.com/Josephur/Gaudium/issues/317). One Intel Gaudi 2 HL-225, SDK 1.24.2-481, driver 1.24.2-52a555d, Gaudium `b1baac7ea239712b1eba79365888784361a1f335` and its matching kernels. The binary SHA-256 was `a189af144739a5104e3823cfb51abc04eab7a20d2e0c599b9b12fd6d7b618f66`.

Both Gaudium arms use the [base checkpoint at 849378c8](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920), with one lane, text only, greedy K=0, BF16 K/V, FP32 GDN recurrent state, and native RoPE. The base config sets `rope_type: default`, `rope_theta: 10000000`, partial rotary factor 0.25, interleaved mRoPE sections [11, 11, 10], and `max_position_embeddings: 1048576`. The BF16 arm decodes block-FP8 matrices in the base checkpoint to BF16 where needed. The FP8 arm uses Gaudium's per-output-channel FP8 packing and static activation scales.

The separate [official block-FP8 checkpoint at 4d35041f](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) failed an off-card pack on the same binary:

```text
FP8 PACK FAIL: 'model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv' is F32 [4, 16], expected BF16 [4, 16]
```

## Reproduce

Use the matching executable and built kernels. Run each serving command serially under your site's exclusive card lease and shut it down gracefully after the requests finish. The measurements used `HBM_GLOBAL_MEM_SIZE_MEGAS=16` and a SynapseAI SCAL patch that sets the Gaudi 2 control-core `hbm_shared` and `hbm_binary` pool sizes to 128 and 20 MiB. A recipe cache keeps compile overhead from dominating repeat runs.

```bash
gaudium --no-comm-layer --serve --verbose --host 127.0.0.1 --port 18179 \
  --model "q4=$MODEL_DIR" --kernels "$KERNEL_DIR" \
  --cache-dir "$RECIPE_CACHE" --max-ctx 1048576 --no-vision \
  --precision q4=bf16
```

For the FP8 arm, use `--precision q4=fp8` and add `--fp8-act "q4=$FP8_SCALE_TABLE" --fp8-cache "q4=$FP8_PACK_CACHE"`. Use a packing cache built from this base checkpoint. The calibration table used here has SHA-256 `f255d25cbbb035d5168ff4bd9399f77f83d41c47a6729a9553d8886a13ae99cc`. It came from a BF16 calibration pass at 4,096 context over one documentation passage, one code passage and one technical chat. To produce a new calibration table, pass the three inputs as repeated `--prompt-file` arguments to `gaudium --fp8-calibrate`. Record the actual scale-table hash when comparing runs.

Run the client once per precision, changing `--out` and keeping the same fixture directory. The recorded run used Python 3.12.3.

```bash
python3 tools/bench/needle.py --base http://127.0.0.1:18179 --model q4 \
  --fixtures "$FIXTURE_DIR" --out bf16.jsonl
```

The runner creates seeded synthetic station logs, inserts a single 12-character hexadecimal code at 0%, 25%, 50%, 75% or 100% of the haystack's lines, and asks the model to return just the code. The test compares the stripped final answer with the exact case-sensitive code. The grid reserves 256 generation tokens at each context length. The thinking spot check reserves 16,384 tokens at the full context, uses low reasoning effort and places the needle halfway through. An empty final answer with a length finish is scored as an exhausted thinking budget. Rendered prompt lengths come from the model's template and tokenizer and are checked against completion usage. The same generated chat messages are reused across the weight precisions. Prefix reuse is disabled per request.

These cases measure retrieval of one literal from repeated-format synthetic logs, with one prompt per depth and length. TTFT and decode throughput describe these short-answer requests.
