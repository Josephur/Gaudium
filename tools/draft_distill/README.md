# On-HPU Soft-KL Draft-Head Self-Distillation (`tools/draft_distill`)

Offline tooling for distilling a lightweight draft head directly on an **Intel Gaudi 2 HPU** from Gaudium `--tap-capture` (`taps.bin`) hidden states and exporting checkpoints loadable by Gaudium without modifying the verified serving hot path or `K=0` token identity (`AGENTS.md` §7).

## Components

- `prompts.py`: Generates disjoint train and held-out evaluation prompt sets (`.txt` files) for on-policy `--tap-capture` runs.
- `data.py`: Reads one or more `GDMTAPS1` capture files (`taps.bin` / `taps-*.bin`) plus optional on-policy verify JSONL logs, filters padded/empty steps, non-finite BF16 activations (NaN/Inf), and out-of-range token IDs, and splits surviving rows into strictly contiguous token-aligned segments (`pos[i+1] == pos[i] + 1` and `tin[i+1] == tout[i]`).
- `models.py`: PyTorch implementations matching Gaudium's runtime graphs and checkpoint contracts:
  - `--arch dspine` (default): EAGLE-3-style multi-layer `[low, mid, high]` tap-fusion head (`fc.weight` + `hidden_norm`) + `nl >= 1` Qwen3 layers + DSpine selected-prefix code bridge + exact-sender last-write refinement (`gaudium/src/engine/dspine.rs`). Exports `config.json` + `model.safetensors` loadable directly by `gaudium --spec dspine --draft-model <dir>`.
  - `--arch mtp`: Single-layer MTP projection head (`mtp.pre_fc_norm_*`, `mtp.fc`, `mtp.layers.0.*`, `mtp.norm`) matching `gaudium/src/engine/mtp.rs`. Exports `mtp.safetensors` (and optional symlink overlay directory via `--mtp-overlay`).
- `fp8_export.py`: Exact Gaudi 2 `fp8_143` (E4M3, bias 7, max finite 240.0, per-output-channel power-of-two scales) quantizer and Gaudium cache exporter (`<draft_dir>-gaudium-pc/act_scales_ds.txt` + `<name>-<sha256[:16]>.{w8,scale}`, including optional `ds_W_lmd_f8` readout).
- `distill.py`: End-to-end on-HPU top-K soft-KL trainer:
  1. Loads only the target checkpoint's frozen `embed_tokens`, `model.norm`, and `W_lm` (`lm_head`).
  2. Precomputes compact teacher top-K distributions `(indices [N, K], probs [N, K])` from `L<last>_out` on the Gaudi 2 MME (avoiding full-vocab softmax on host).
  3. Trains the draft head on Gaudi 2 MME with fixed-shape batches (single Synapse graph compile) using exact truncated top-K forward KL against full-vocab student `logsumexp`.
  4. Exports BF16 checkpoint + optional calibrated `fp8_143` cache (`--export-fp8`, `--fp8-head`).

## Single-Card Driver Requirements (`--no-comm-layer` vs `/dev/infiniband/uverbs*`)

SynapseAI's private global configuration flag `GCFG_INIT_HCCL_ON_ACQUIRE` defaults to `true` (`synapse/src/graph_compiler/habana_global_conf.cpp`, confirmed in `libSynapse.so` 1.24.1–1.24.2). At `synDeviceAcquire`, SynapseAI calls `hcclInitDevice(0)`:

- **Default mode (without `--no-comm-layer`):** HCL/RDMA initialization runs during device acquire, which requires `/dev/infiniband/uverbs*` to be exposed and readable inside the container (e.g. via the Habana container runtime or bind-mounted `/dev/infiniband/uverbs0`) and reserves HBM for collective communication buffers (measured on Gaudi 2, SynapseAI 1.24.2: `94.62 / 94.62 GiB` available).
- **Single-card `--no-comm-layer` mode:** Passing `--no-comm-layer` to `distill.py` sets
  ```bash
  ENABLE_EXPERIMENTAL_FLAGS=true
  INIT_HCCL_ON_ACQUIRE=false
  ```
  *before* importing `habana_frameworks.torch` (mirroring Gaudium's own `--no-comm-layer` flag in `gaudium/card/src/synapse/comm_layer.rs`). This skips `hcclInitDevice(0)` on acquire so single-card HPU distillation runs without requiring `/dev/infiniband/uverbs*` and frees ~297 MiB of HBM (measured on Gaudi 2, SynapseAI 1.24.2: `94.90 / 94.91 GiB` available).
- **Non-login container shells:** PyTorch HPU graph compilation requires `GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so` (normally exported by `/etc/profile.d/habanalabs.sh`). `distill.py` automatically sets `GC_KERNEL_PATH`, `HABANA_SCAL_BIN_PATH`, and `HABANA_PLUGINS_LIB_PATH` via `setdefault` when those standard SDK paths exist.
- **One card, one process (`AGENTS.md` §8):** Never run `distill.py` on the HPU while another process holds `/dev/accel/accel0`. Always wrap card runs in the host's card queue / lock. For CPU-only tests, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0 HABANA_VISIBLE_DEVICES=` (handled automatically by `--device cpu`).

## End-to-End Workflow

The example uses **Qwen3-8B** throughout: 36 layers, so the last one is 35, and a vocabulary of 151,936. For another
checkpoint change the layers, `--vocab-size` and `--intermediate-size` together. The Direct engine takes a DSpine drafter
with 7 or 15 drafts a step (`--draft-k`), so `--block-size` is 8 or 16, and it needs five tapped layers. It has no
DSpine for Qwen3.6-35B-A3B.

`$MODEL` is the checkpoint, `$KERNELS` the kernel folder and `$H6` the
[coefficient table](../../docs/upgrading.md#what-a-machine-needs). Both `gaudium` commands were checked up to the point
where the program opens the card, with an empty drafter of this shape. This drafter has not been trained or run on a card.

### 1. Generate prompts and capture target taps on Gaudi 2

```bash
python3 tools/draft_distill/prompts.py /tmp/distill_prompts --split both

gaudium --tap-capture /tmp/tap_cap \
  --tap-capture-tensors L1_out,L9_out,L17_out,L25_out,L33_out,L35_out \
  --generate --model "$MODEL" --kernels "$KERNELS" --h6 "$H6" \
  --max-ctx 4096 --max-new 256 --chat --no-think \
  --prompt-file /tmp/distill_prompts/train/train_000.txt \
  --also-prompt-file /tmp/distill_prompts/train/train_001.txt ...
```

### 2. Filter and prepare clean contiguous segments

```bash
python3 tools/draft_distill/data.py /tmp/tap_cap \
  --tap-layers 1,9,17,25,33 --last-layer 35 --vocab-size 151936 \
  --out /tmp/distill_data/prepared.npz
```

### 3. Distill on one Gaudi 2 HPU and export (BF16 + `fp8_143`)

```bash
python3 tools/draft_distill/distill.py \
  --model "$MODEL" \
  --dataset /tmp/distill_data/prepared.npz \
  --out /tmp/distilled_dspine \
  --save-untrained /tmp/untrained_dspine \
  --arch dspine --device hpu --no-comm-layer \
  --num-layers 5 --block-size 16 --intermediate-size 12288 \
  --code-size 1024 --rank 512 --top-k 64 --epochs 12 --batch-size 32 \
  --export-fp8 --fp8-head
```

### 4. Load in Gaudium and verify `K=0` token identity

```bash
gaudium --generate \
  --model "$MODEL" --kernels "$KERNELS" --h6 "$H6" \
  --spec dspine --draft-model /tmp/distilled_dspine --draft-k 15 \
  --max-ctx 4096 --max-new 192 --chat --no-think --compare-k0 \
  --prompt-file /tmp/distill_prompts/eval/eval_000.txt
```

With FP8 weights in the model (`--precision fp8`), pass `--draft-fp8 1` to use the exported `fp8_143` cache (`<draft_dir>-gaudium-pc/act_scales_ds.txt` + `.w8`/`.scale`).

## Unit Tests (CPU, no HPU required)

```bash
python3 -m venv /tmp/draft-distill-tests
/tmp/draft-distill-tests/bin/pip install -r tools/draft_distill/requirements-test.txt
/tmp/draft-distill-tests/bin/python -B -m unittest discover -s tools/draft_distill -p 'test_*.py' -v
```

The environment holds the CPU build of PyTorch and takes about 1.1 GB. The last lines must say `OK` without `skipped`.
Without PyTorch or safetensors the two tests in `TestModelsAndDistillCPU`, which train, export and read back a small
DSpine and a small MTP drafter, are skipped, and `-v` names the missing module. Any other failed import is an error.

The short check of a pull request runs these commands when a file in this folder changes. All other workflow runs have no
PyTorch and skip the two tests.
