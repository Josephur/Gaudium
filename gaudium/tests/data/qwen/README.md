# Checkpoint fixtures before Wave retirement

Run `cargo test --locked --lib checkpoint_fixtures` from `gaudium/`. The nine
tests use synthetic fragments and host readers. The source baseline is
`befd9c99ac4fe20b1f33823b95b2e1de309092d5`.

- **GGUF (#783)**. [Checkpoint fixtures](../../../src/engine/checkpoint_fixtures.rs)
  check dense Qwen3 norm precision, Qwen3.5 MoE value head order and expert
  slices, and Inkling 2 projections, taps, cross-pass queries and expert rows.
  The existing [GGUF tests](../../../src/gguf/tests.rs) cover split files,
  metadata, dequantization and a dense hybrid mapping.
- **Native Qwen MTP (#784)**. The numbered SafeTensors shard needs its index.
  Preflight checks both the index and shard for required entries. The shared
  matrix reader checks the two fusion rows in SafeTensors and GGUF. Each row
  holds embedding columns followed by hidden columns. GGUF head selection
  uses a fusion marker and prefers an embedded head over ranked sidecars.
  The [Qwen4 reader test](../../../src/engine/qwen4/packer.rs) checks separate
  projections, a hidden norm spanning four streams and the narrower embedding
  norm shape. None of these checks requires a Wave MTP packer.
- **Qwen KV calibration (#785)**. [kv_scales.txt](kv_scales.txt) records
  synthetic maxima for full-attention layers 3 and 7. The checkpoint fixtures
  check the text and reload it with `KvCalibration`. The [source selection
  test](../../../src/engine/kv8.rs) checks the legacy default, explicit and
  automatic policies and errors. The model, weight precision and prompt notes
  are descriptive. The legacy reader does not bind a table to a checkpoint
  revision. The table identity comes from layer maxima.

## Wave reference bytes

The following reproduces the two Wave constants checked in `14c694b5566e2ed587041dfdb7d4cf7b955bf56f`.
The fresh window contained 256 little-endian signed positions. For layer 3
the synthetic Q and K norm weights were zero except at channel 173, with
values 1 and -5 respectively. The packer added 1 and used a rotary gain of
2 with 256 channels per head. The largest measured V magnitude was 8.

```python
import struct

mtp_fpos = struct.pack("<256i", *range(256))
L3_kv8 = bytes.fromhex("""
0000803f 0000803f 0000803f 0000803f
0000003f 0000003f 0000003f 0000003f
00000041 00000041 00000041 00000041
00000043 00000043 00000043 00000043
0000003e 00008044 00000000 00000000
00000000 00000000 00000000 00000000
00000000 00000000 00000000 00000000
00000000 00000000 00000000 00000000
""")
```

These layouts belong to Wave. Direct uses a different scale layout for
`Kv8Tables::Rows`. The fixtures establish no Direct support or performance
result. Live runs are still needed for calibration readbacks, worker use of
scales, prompt and media handling, accepted draft positions, cache recovery
and held-out greedy and seeded token comparisons against K=0.
