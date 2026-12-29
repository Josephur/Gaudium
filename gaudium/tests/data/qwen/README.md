# Checkpoint fixtures before Wave retirement

Run `cargo test --locked --lib checkpoint_fixtures` from `gaudium/`. The reference
is the host code at `befd9c99ac4fe20b1f33823b95b2e1de309092d5`. These synthetic
fragments exercise the readers and packers without compiling or running recipes.

- **GGUF (#783)**. [Checkpoint fixtures](../../../src/engine/checkpoint_fixtures.rs)
  check dense Qwen3 norm precision, Qwen3.5 MoE value head order and expert
  slices, and Inkling 2 projections, taps, cross-pass queries and expert rows.
  The existing [GGUF tests](../../../src/gguf/tests.rs) cover split files,
  metadata, dequantization and a dense hybrid mapping.
- **Native Qwen MTP (#784)**. The fixtures distinguish an indexed SafeTensors
  head from missing shard entries and compare embedded and competing GGUF
  heads by their data. GGUF discovery uses the fusion tensor as a marker.
  The [hybrid packer test](../../../src/engine/mtp.rs) checks the row-wise
  split and fresh position table. Qwen4 reads separate projections and a
  hidden norm across four streams. Presence checks leave shape validation
  to the packer.
- **Qwen KV calibration (#785)**. [kv_scales.txt](kv_scales.txt) records
  synthetic maxima for full-attention layers 3 and 7. The [KV tests](../../../src/engine/kv8.rs)
  check the text, source selection, reload, rejection and the 128 bytes
  packed for layer 3. The model, weight precision and prompt notes are
  descriptive. The legacy reader does not authenticate a checkpoint or bind
  a table to a revision. The table identity comes from layer maxima.

These checks establish no Direct support or performance result. Real checkpoints
and live runs are still needed for calibration readbacks, worker use of scales,
prompt and media handling, accepted draft positions, cache recovery, and
held-out greedy and seeded token comparisons against K=0. No generated tokens
or card baselines are included.
