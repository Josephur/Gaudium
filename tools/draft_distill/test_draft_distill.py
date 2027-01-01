#!/usr/bin/env python3
"""Unit tests for tools/draft_distill (CPU-only, no HPU required)."""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["HABANA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (
    MAGIC,
    VerifyFilter,
    bf16_bits_all_finite,
    bf16_to_f32,
    f32_to_bf16_bits,
    load_prepared_dataset,
    read_and_filter_captures,
    save_prepared_dataset,
    split_segments_by_request,
)
from fp8_export import (
    ActScale,
    default_dspine_fp8_dir,
    draft_vocab_ids,
    dspine_fp8_cache_key,
    e4m3_to_f32_array,
    e4m3_to_f32_scalar,
    export_dspine_fp8_cache,
    f32_to_e4m3_array,
    f32_to_e4m3_scalar,
    quantize_rows_bf16,
)
from prompts import EVAL_PROMPTS, TRAIN_PROMPTS, write_prompts

# Only these two may be missing. An import that fails in the tool itself is a fault, never a reason to skip.
try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    MISSING = ""
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] not in ("torch", "safetensors"):
        raise
    MISSING = e.name
else:
    import distill
    from models import (
        ActSiteTracker,
        DSpineDraftHead,
        MtpDraftHead,
        TargetModelSpec,
    )


def _make_synthetic_taps_bin(
    path: str,
    hidden: int,
    layer_ids: list[int],
    requests: list[list[dict]],
    include_end: list[bool] | None = None,
) -> None:
    """Write a synthetic `GDMTAPS1` binary file for testing `data.py`."""
    if include_end is None:
        include_end = [True] * len(requests)
    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<6I", hidden, 4, 2, 128, 2, len(layer_ids))
    for l in layer_ids:
        name = f"L{l}_out".encode("utf-8")
        buf += struct.pack("<I", len(name)) + name + struct.pack("<2I", 0, l)

    for req_steps, end_mark in zip(requests, include_end):
        # Tag 1: request begins (prompt of 4 tokens)
        buf += struct.pack("<II", 1, 4) + struct.pack("<4i", 1, 2, 3, 4)
        for step in req_steps:
            trows = step["trows"]
            nacc = step["nacc"]
            cursor = step["cursor"]
            buf += struct.pack("<5IQ", 2, step.get("path", 0), 0, trows, nacc, cursor)
            for tin, tout, lp in step["rows"]:
                buf += struct.pack("<iif", tin, tout, lp)
            for l in layer_ids:
                arr = step["tensors"].get(l)
                if arr is None:
                    buf += struct.pack("<I", 0)
                else:
                    raw = np.ascontiguousarray(arr, dtype="<u2").tobytes()
                    buf += struct.pack("<I", len(raw)) + raw
        if end_mark:
            # Tag 3: request ends (0 key dumps)
            buf += struct.pack("<II", 3, 0)

    with open(path, "wb") as fh:
        fh.write(buf)


class TestDataPrep(unittest.TestCase):
    def test_filters_padded_nonfinite_bad_tokens_and_discontinuities(self) -> None:
        hidden = 16
        layers = [1, 5, 9]
        rng = np.random.default_rng(7)

        def good_vec(n: int) -> np.ndarray:
            return f32_to_bf16_bits(rng.normal(0, 0.5, size=(n, hidden)).astype(np.float32))

        nan_vec = good_vec(2)
        nan_vec[1, 3] = np.uint16(0x7FC0)  # quiet NaN in row 1
        inf_vec = good_vec(1)
        inf_vec[0, 0] = np.uint16(0x7F80)  # +Inf

        # Build 1 request with:
        # - step 0: padded/empty step (nacc=0) -> skipped
        # - step 1: 4 clean contiguous rows at pos 10..13 (toks 10->11->12->13->14)
        # - step 2: 2 rows at pos 14..15 where row 1 has NaN -> row 0 kept (pos 14), row 1 dropped -> segment breaks (len 5)
        # - step 3: 1 row with Inf -> dropped
        # - step 4: 4 clean contiguous rows at pos 20..23 (toks 20->21->22->23->24)
        # - step 5: 1 row with out-of-vocab token -> dropped
        req0 = [
            {"trows": 4, "nacc": 0, "cursor": 10, "rows": [], "tensors": {}},
            {
                "trows": 4,
                "nacc": 4,
                "cursor": 10,
                "rows": [(10, 11, -0.1), (11, 12, -0.2), (12, 13, -0.3), (13, 14, -0.1)],
                "tensors": {l: good_vec(4) for l in layers},
            },
            {
                "trows": 4,
                "nacc": 2,
                "cursor": 14,
                "rows": [(14, 15, -0.1), (15, 16, -0.2)],
                "tensors": {1: good_vec(2), 5: nan_vec, 9: good_vec(2)},
            },
            {
                "trows": 1,
                "nacc": 1,
                "cursor": 16,
                "rows": [(16, 17, -0.1)],
                "tensors": {1: inf_vec, 5: good_vec(1), 9: good_vec(1)},
            },
            {
                "trows": 4,
                "nacc": 4,
                "cursor": 20,
                "rows": [(20, 21, -0.1), (21, 22, -0.1), (22, 23, -0.1), (23, 24, -0.1)],
                "tensors": {l: good_vec(4) for l in layers},
            },
            {
                "trows": 1,
                "nacc": 1,
                "cursor": 24,
                "rows": [(24, 999999, -0.1)],
                "tensors": {l: good_vec(1) for l in layers},
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            cap = os.path.join(td, "taps.bin")
            _make_synthetic_taps_bin(cap, hidden, layers, [req0])
            segs, hid, stats = read_and_filter_captures(
                [td],
                tap_layers=[1, 5],
                last_layer=9,
                vocab_size=1024,
                min_segment_len=4,
            )
            self.assertEqual(hid, hidden)
            self.assertEqual(stats.steps_padded_or_empty, 1)
            self.assertEqual(stats.rows_dropped_nonfinite, 2)
            self.assertEqual(stats.rows_dropped_bad_token, 1)
            self.assertEqual(len(segs), 2)
            self.assertEqual(len(segs[0].tin), 5)
            self.assertEqual(len(segs[1].tin), 4)
            self.assertTrue(np.all(bf16_bits_all_finite(segs[0].taps)))
            self.assertTrue(np.all(bf16_bits_all_finite(segs[1].last_hidden)))

            # Verify save/load round-trip
            npz_path = os.path.join(td, "prep.npz")
            manifest = save_prepared_dataset(npz_path, segs, hid, [1, 5], 9, stats)
            self.assertEqual(manifest["num_tokens"], 9)
            loaded = load_prepared_dataset(npz_path)
            self.assertEqual(loaded["taps"].shape, (9, 2, hidden))
            self.assertEqual(loaded["last_hidden"].shape, (9, hidden))

    def test_verify_filter_and_request_split(self) -> None:
        hidden = 8
        layers = [0, 3]
        ones = f32_to_bf16_bits(np.ones((4, hidden), dtype=np.float32))
        reqs = []
        for r in range(3):
            reqs.append(
                [
                    {
                        "trows": 4,
                        "nacc": 4,
                        "cursor": 4,
                        "rows": [(10 + i, 11 + i, -0.1) for i in range(4)],
                        "tensors": {0: ones, 3: ones},
                    }
                ]
            )
        with tempfile.TemporaryDirectory() as td:
            cap = os.path.join(td, "taps.bin")
            _make_synthetic_taps_bin(cap, hidden, layers, reqs)
            vlog = os.path.join(td, "verify.jsonl")
            with open(vlog, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"request_index": 0, "accepted_tokens": [11, 12, 13, 14]}) + "\n")
                fh.write(json.dumps({"request_index": 1, "skip": True}) + "\n")
                fh.write(json.dumps({"request_index": 2, "accepted_tokens": [11, 12, 13, 14]}) + "\n")
            vf = VerifyFilter.from_jsonl([vlog])
            segs, _, stats = read_and_filter_captures(
                [cap], tap_layers=[0], last_layer=3, min_segment_len=4, verify_filter=vf
            )
            self.assertEqual(len(segs), 2)
            self.assertEqual(stats.rows_dropped_verify_filter, 4)

            tr, va = split_segments_by_request(np.array([0, 0, 1, 2, 3, 4]), val_fraction=0.2, seed=1)
            self.assertEqual(set(tr).intersection(va), set())
            # Request 0's two segments stay together
            self.assertEqual((0 in va), (1 in va))

    def test_refuses_cut_captures_and_reads_old_files_with_allow_legacy(self) -> None:
        import warnings

        hidden = 8
        layers = [0, 3]
        ones = f32_to_bf16_bits(np.ones((4, hidden), dtype=np.float32))
        req = [
            {
                "trows": 4,
                "nacc": 4,
                "cursor": 4,
                "rows": [(10 + i, 11 + i, -0.1) for i in range(4)],
                "tensors": {0: ones, 3: ones},
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1. Cut cleanly between records (no tag 3): refused by default.
            old_cap = os.path.join(td, "old.bin")
            _make_synthetic_taps_bin(old_cap, hidden, layers, [req], include_end=[False])
            with self.assertRaisesRegex(ValueError, "not finished.*cannot be checked for completeness"):
                read_and_filter_captures([old_cap], tap_layers=[0], last_layer=3, min_segment_len=4)

            # Old file readable with allow_legacy=True and warns clearly.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                segs, _, stats = read_and_filter_captures(
                    [old_cap],
                    tap_layers=[0],
                    last_layer=3,
                    min_segment_len=4,
                    allow_legacy=True,
                )
            self.assertEqual(len(segs), 1)
            self.assertEqual(stats.unfinished_requests, 1)
            self.assertEqual(stats.legacy_files, [old_cap])
            self.assertIn("completeness_note", stats.to_dict())
            self.assertIn("cannot be checked for completeness", str(caught[0].message))

            # 2. Mixed capture (first request ended with tag 3, second did not): always refused.
            mixed_cap = os.path.join(td, "mixed.bin")
            _make_synthetic_taps_bin(
                mixed_cap, hidden, layers, [req, req], include_end=[True, False]
            )
            for allow_legacy in (False, True):
                with self.assertRaisesRegex(ValueError, "cut GDMTAPS1 capture.*not finished"):
                    read_and_filter_captures(
                        [mixed_cap],
                        tap_layers=[0],
                        last_layer=3,
                        min_segment_len=4,
                        allow_legacy=allow_legacy,
                    )

            # 3. Mid-record truncation: always refused.
            trunc_cap = os.path.join(td, "trunc.bin")
            with open(old_cap, "rb") as fh:
                raw = fh.read()
            with open(trunc_cap, "wb") as fh:
                fh.write(raw[:-5])
            for allow_legacy in (False, True):
                with self.assertRaisesRegex(ValueError, "truncated GDMTAPS1 capture"):
                    read_and_filter_captures(
                        [trunc_cap],
                        tap_layers=[0],
                        last_layer=3,
                        min_segment_len=4,
                        allow_legacy=allow_legacy,
                    )


class TestFp8Export(unittest.TestCase):
    def test_gaudi2_e4m3_vectors_match_fp8_rs(self) -> None:
        # Exact test vectors from `gaudium/base/src/fp8.rs`
        self.assertEqual(f32_to_e4m3_scalar(240.0), 0x77)
        self.assertEqual(e4m3_to_f32_scalar(0x77), 240.0)
        self.assertEqual(f32_to_e4m3_scalar(-240.0), 0xF7)
        self.assertEqual(e4m3_to_f32_scalar(0xF7), -240.0)
        self.assertEqual(f32_to_e4m3_scalar(248.0), 0x77)
        self.assertEqual(f32_to_e4m3_scalar(1000.0), 0x77)
        self.assertEqual(f32_to_e4m3_scalar(-500.0), 0xF7)
        self.assertEqual(f32_to_e4m3_scalar(0.0), 0x00)
        self.assertEqual(e4m3_to_f32_scalar(0x00), 0.0)
        self.assertEqual(f32_to_e4m3_scalar(1.0), 0x38)
        self.assertEqual(e4m3_to_f32_scalar(0x38), 1.0)
        self.assertEqual(f32_to_e4m3_scalar(1.0 / 512.0), 0x01)
        self.assertEqual(e4m3_to_f32_scalar(0x01), 1.0 / 512.0)
        self.assertTrue(math.isnan(e4m3_to_f32_scalar(0x7F)))
        self.assertEqual(f32_to_e4m3_scalar(float("nan")) & 0x7F, 0x7F)

        # Vectorized matches scalar on broad grid
        grid = np.array(
            [0.0, -0.0, 1.0 / 512.0, 1.0 / 256.0, 2.0 ** -6, 0.5, -1.0, 3.5, 240.0, -240.0, 248.0, 999.0, float("nan")],
            dtype=np.float32,
        )
        vec = f32_to_e4m3_array(grid)
        for x, got in zip(grid, vec):
            self.assertEqual(int(got), f32_to_e4m3_scalar(float(x)))

    def test_row_quantization_and_cache_export(self) -> None:
        # Exact test vector from `row_quantization_uses_exact_pow2_scales` in `fp8.rs`
        vals = np.array([[0.5, -1.0, 2.0, -3.5], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        bf16 = f32_to_bf16_bits(vals)
        w8, scales = quantize_rows_bf16(bf16)
        self.assertAlmostEqual(float(scales[0]), 2.0 ** -6, places=7)
        self.assertEqual(float(scales[1]), 1.0)
        recon = e4m3_to_f32_array(w8[0]) * scales[0]
        self.assertTrue(np.all(np.abs(recon - vals[0]) <= 0.1))
        self.assertTrue(np.all(w8[1] == 0))

        # Draft vocab ids with EOS tail
        ids = draft_vocab_ids(vocab_size=1024, eos_token_ids=[900], nvd=256)
        self.assertEqual(len(ids), 256)
        self.assertEqual(int(ids[127]), 127)
        self.assertEqual(int(ids[128]), 900)

        with tempfile.TemporaryDirectory() as td:
            draft_dir = os.path.join(td, "my-draft")
            os.makedirs(draft_dir)
            scales_map = {
                "D0_xin": ActScale.from_stats(30.0, 0.5),
                "D0_core": ActScale.from_stats(60.0, 3.0),
                "D0_h2": ActScale.from_stats(8.0, 0.2),
                "D0_m": ActScale.from_stats(500.0, 2.0),
                "D1_xin": ActScale.from_stats(40.0, 2.0),
            }
            lm = f32_to_bf16_bits(np.ones((256, 16), dtype=np.float32) * 0.1)
            info = export_dspine_fp8_cache(
                draft_dir=draft_dir,
                layer_weights_bf16={"D0_W_q": bf16},
                act_scales=scales_map,
                lm_head_bf16=lm,
                eos_token_ids=[200],
                draft_vocab=0,
            )
            self.assertEqual(info["fp8_dir"], default_dspine_fp8_dir(draft_dir))
            self.assertTrue(os.path.isfile(info["act_scales_file"]))
            k_q = dspine_fp8_cache_key("D0_W_q", bf16.tobytes(), 2, 4)
            self.assertTrue(os.path.isfile(os.path.join(info["fp8_dir"], f"{k_q}.w8")))
            self.assertTrue(os.path.isfile(os.path.join(info["fp8_dir"], f"{k_q}.scale")))
            self.assertIn("ds_W_lmd", info["matrices"])


class TestPrompts(unittest.TestCase):
    def test_train_and_eval_prompts_disjoint(self) -> None:
        self.assertEqual(set(TRAIN_PROMPTS).intersection(EVAL_PROMPTS), set())
        self.assertGreaterEqual(len(TRAIN_PROMPTS), 40)
        with tempfile.TemporaryDirectory() as td:
            ps = write_prompts(td, "eval")
            self.assertEqual(len(ps), len(EVAL_PROMPTS))


@unittest.skipIf(MISSING, f"no module {MISSING}: install tools/draft_distill/requirements-test.txt")
class TestModelsAndDistillCPU(unittest.TestCase):
    def _create_tiny_target_model(self, td: str, hidden: int = 128, vocab: int = 256, n_layers: int = 6) -> str:
        mdir = os.path.join(td, "tiny-qwen3")
        os.makedirs(mdir, exist_ok=True)
        cfg = {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": 256,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "tie_word_embeddings": False,
            "eos_token_id": 250,
            "bos_token_id": 249,
        }
        with open(os.path.join(mdir, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        torch.manual_seed(0)
        sd = {
            "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.1,
            "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.1,
        }
        save_file(sd, os.path.join(mdir, "model.safetensors"))
        return mdir

    def test_end_to_end_dspine_distill_and_fp8_export_cpu(self) -> None:
        hidden, vocab, n_layers = 128, 256, 6
        with tempfile.TemporaryDirectory() as td:
            mdir = self._create_tiny_target_model(td, hidden=hidden, vocab=vocab, n_layers=n_layers)
            # Build synthetic tap capture with 4 requests x 24 tokens
            rng = np.random.default_rng(123)
            layers = [1, 3, 5]
            reqs = []
            for r in range(4):
                toks = rng.integers(1, 200, size=25)
                rows = [(int(toks[i]), int(toks[i + 1]), -0.2) for i in range(24)]
                tensors = {
                    l: f32_to_bf16_bits(rng.normal(0, 0.5, size=(24, hidden)).astype(np.float32))
                    for l in layers
                }
                reqs.append([{"trows": 24, "nacc": 24, "cursor": 4, "rows": rows, "tensors": tensors}])
            cap = os.path.join(td, "taps.bin")
            _make_synthetic_taps_bin(cap, hidden, layers, reqs)

            out_dir = os.path.join(td, "out-dspine")
            untrained_dir = os.path.join(td, "out-untrained")
            rc = distill.main(
                [
                    "--model", mdir,
                    "--captures", cap,
                    "--tap-layers", "1,3",
                    "--last-layer", "5",
                    "--out", out_dir,
                    "--save-untrained", untrained_dir,
                    "--arch", "dspine",
                    "--device", "cpu",
                    "--num-layers", "1",
                    "--block-size", "4",
                    "--intermediate-size", "256",
                    "--code-size", "128",
                    "--rank", "128",
                    "--ctx-window", "12",
                    "--min-ctx", "2",
                    "--epochs", "2",
                    "--batch-size", "8",
                    "--top-k", "16",
                    "--export-fp8",
                    "--fp8-head",
                ]
            )
            self.assertEqual(rc, 0)

            # Verify exported config matches every contract check in `DSpineCfg::from_json`
            with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            self.assertEqual(cfg["num_attention_heads"], 32)
            self.assertEqual(cfg["num_key_value_heads"], 8)
            self.assertEqual(cfg["head_dim"], 128)
            self.assertEqual(cfg["rms_norm_eps"], 1e-6)
            self.assertEqual(cfg["block_size"], 4)
            self.assertEqual(cfg["num_hidden_layers"], 1)
            dc = cfg["dflash_config"]
            self.assertEqual(dc["target_layer_ids"], [1, 3])
            self.assertTrue(dc["draft_block_causal"])
            self.assertEqual(dc["selected_prefix_decode_mode"], "serial")
            self.assertEqual(dc["selected_prefix_feature_layers"], [1])
            self.assertEqual(dc["selected_prefix_last_write_refine"]["head_topk"], 16)

            # Verify exported safetensors keys & dtypes
            with safe_open(os.path.join(out_dir, "model.safetensors"), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for req_k in [
                    "fc.weight",
                    "hidden_norm.weight",
                    "norm.weight",
                    "layers.0.input_layernorm.weight",
                    "layers.0.self_attn.q_proj.weight",
                    "layers.0.self_attn.k_proj.weight",
                    "layers.0.self_attn.v_proj.weight",
                    "layers.0.self_attn.o_proj.weight",
                    "layers.0.self_attn.q_norm.weight",
                    "layers.0.self_attn.k_norm.weight",
                    "layers.0.mlp.gate_proj.weight",
                    "layers.0.mlp.up_proj.weight",
                    "layers.0.mlp.down_proj.weight",
                    "selected_prefix_bridge.codebook",
                    "selected_prefix_bridge.read_weight",
                    "selected_prefix_bridge.gate.weight",
                    "selected_prefix_bridge.gate.bias",
                    "selected_prefix_bridge.predecessor_gate.weight",
                    "selected_prefix_bridge.prev.weight",
                    "selected_prefix_bridge.feature_write_weights",
                    "draft_block_causal_version",
                ]:
                    self.assertIn(req_k, keys)
                self.assertEqual(sf.get_tensor("fc.weight").shape, (hidden, 2 * hidden))
                self.assertEqual(sf.get_tensor("fc.weight").dtype, torch.bfloat16)
                self.assertEqual(sf.get_tensor("draft_block_causal_version").dtype, torch.int64)

            # Verify FP8 export sidecar directory
            fp8_dir = default_dspine_fp8_dir(out_dir)
            self.assertTrue(os.path.isfile(os.path.join(fp8_dir, "act_scales_ds.txt")))
            with open(os.path.join(fp8_dir, "act_scales_ds.txt"), encoding="utf-8") as fh:
                act_txt = fh.read()
            for site in ["D0_xin", "D0_core", "D0_h2", "D0_m", "D1_xin"]:
                self.assertIn(site, act_txt)

    def test_end_to_end_mtp_distill_cpu(self) -> None:
        hidden, vocab, n_layers = 128, 256, 6
        with tempfile.TemporaryDirectory() as td:
            mdir = self._create_tiny_target_model(td, hidden=hidden, vocab=vocab, n_layers=n_layers)
            rng = np.random.default_rng(7)
            reqs = []
            for _ in range(3):
                toks = rng.integers(1, 200, size=21)
                rows = [(int(toks[i]), int(toks[i + 1]), -0.2) for i in range(20)]
                tensors = {5: f32_to_bf16_bits(rng.normal(0, 0.5, size=(20, hidden)).astype(np.float32))}
                reqs.append([{"trows": 20, "nacc": 20, "cursor": 4, "rows": rows, "tensors": tensors}])
            cap = os.path.join(td, "taps.bin")
            _make_synthetic_taps_bin(cap, hidden, [5], reqs)

            out_dir = os.path.join(td, "out-mtp")
            rc = distill.main(
                [
                    "--model", mdir,
                    "--captures", cap,
                    "--tap-layers", "5",
                    "--last-layer", "5",
                    "--out", out_dir,
                    "--arch", "mtp",
                    "--device", "cpu",
                    "--mtp-seq-len", "16",
                    "--epochs", "2",
                    "--batch-size", "2",
                    "--top-k", "16",
                    "--mtp-overlay",
                ]
            )
            self.assertEqual(rc, 0)
            with safe_open(os.path.join(out_dir, "mtp.safetensors"), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for k in [
                    "mtp.pre_fc_norm_embedding.weight",
                    "mtp.pre_fc_norm_hidden.weight",
                    "mtp.fc.weight",
                    "mtp.norm.weight",
                    "mtp.layers.0.self_attn.q_proj.weight",
                ]:
                    self.assertIn(k, keys)
                self.assertEqual(sf.get_tensor("mtp.fc.weight").shape, (hidden, 2 * hidden))


if __name__ == "__main__":
    unittest.main()
