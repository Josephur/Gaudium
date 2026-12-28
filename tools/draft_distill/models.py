#!/usr/bin/env python3
"""Draft-head PyTorch models matching Gaudium's runtime graphs and checkpoint contracts.

Supports:
  1. `DSpineDraftHead` (`--arch dspine`): EAGLE-3-style multi-layer `[low, mid, high]` tap-fusion
     causal block drafter with `nl >= 1` Qwen3 layers and DSpine selected-prefix code bridge
     (exact mathematical match to `gaudium/src/engine/shared/drafts/dspine.rs`, `ds_bridge_gaudi2.c`, and
     `ds_tail_gaudi2.c`). Exports `config.json` + `model.safetensors` loadable directly by
     `gaudium --spec dspine --draft-model <dir>` (plus optional `fp8_143` cache via `fp8_export.py`).
  2. `MtpDraftHead` (`--arch mtp`): Single-layer MTP projection head matching
     `gaudium/src/engine/mtp.rs` (`mtp.pre_fc_norm_embedding.weight`, `mtp.pre_fc_norm_hidden.weight`,
     `mtp.fc.weight`, `mtp.layers.0.*`, `mtp.norm.weight`). Exports `mtp.safetensors` (and optional
     symlink overlay directory) loadable by `gaudium --spec mtp`.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from fp8_export import ActScale, DEFAULT_ACT_MARGIN

DSPINE_N_HEADS = 32
DSPINE_N_KV_HEADS = 8
DSPINE_HEAD_DIM = 128
DSPINE_Q_DIM = DSPINE_N_HEADS * DSPINE_HEAD_DIM  # 4096
DSPINE_KV_DIM = DSPINE_N_KV_HEADS * DSPINE_HEAD_DIM  # 1024
DSPINE_EPS = 1e-6


@dataclass
class TargetModelSpec:
    model_dir: str
    model_type: str
    architectures: List[str]
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    norm_plus1: bool
    attn_gate: bool
    text_prefix: str
    eos_token_ids: List[int]
    bos_token_id: Optional[int]
    default_mask_token_id: int

    @classmethod
    def from_dir(cls, model_dir: str) -> "TargetModelSpec":
        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        tc = raw.get("text_config", raw)
        archs = list(raw.get("architectures") or [])
        arch_str = " ".join(archs)
        model_type = str(raw.get("model_type") or tc.get("model_type") or "qwen3")

        is_q35_or_q4 = (
            "qwen3_5" in model_type
            or "qwen4" in model_type
            or "Qwen3_5" in arch_str
            or "Qwen4" in arch_str
        )
        has_text_cfg = "text_config" in raw
        text_prefix = "model.language_model." if has_text_cfg else "model."

        hidden = int(tc["hidden_size"])
        n_layers = int(tc["num_hidden_layers"])
        n_heads = int(tc["num_attention_heads"])
        n_kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc.get("head_dim") or (hidden // n_heads))
        vocab = int(tc["vocab_size"])
        inter = int(tc.get("intermediate_size") or tc.get("moe_intermediate_size") or hidden * 3)
        eps = float(tc.get("rms_norm_eps", 1e-6))

        rope_params = tc.get("rope_parameters") or {}
        rope_theta = float(
            rope_params.get("rope_theta")
            or tc.get("rope_theta")
            or raw.get("rope_theta")
            or 1_000_000.0
        )
        partial_rotary = float(
            rope_params.get("partial_rotary_factor")
            or tc.get("partial_rotary_factor")
            or 1.0
        )
        rotary_dim = int(round(head_dim * partial_rotary))
        tie_word_embeddings = bool(
            tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
        )
        attn_gate = bool(tc.get("attn_output_gate", is_q35_or_q4))

        eos_raw = tc.get("eos_token_id", raw.get("eos_token_id"))
        if isinstance(eos_raw, list):
            eos_ids = [int(x) for x in eos_raw]
        elif eos_raw is not None:
            eos_ids = [int(eos_raw)]
        else:
            eos_ids = []
        bos_raw = tc.get("bos_token_id", raw.get("bos_token_id"))
        bos_id = int(bos_raw) if bos_raw is not None else None

        # Choose a safe special-token mask_id inside [0, vocab)
        default_mask = 248070 if vocab >= 248320 else (151669 if vocab >= 151936 else max(0, vocab - 1))

        return cls(
            model_dir=model_dir,
            model_type=model_type,
            architectures=archs,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            vocab_size=vocab,
            rms_norm_eps=eps,
            rope_theta=rope_theta,
            tie_word_embeddings=tie_word_embeddings,
            norm_plus1=is_q35_or_q4,
            attn_gate=attn_gate,
            text_prefix=text_prefix,
            eos_token_ids=eos_ids,
            bos_token_id=bos_id,
            default_mask_token_id=default_mask,
        )


def _find_tensor_file(model_dir: str, candidates: Sequence[str]) -> Tuple[str, str]:
    """Locate the safetensors shard and key for any candidate tensor name."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as fh:
            wm = json.load(fh).get("weight_map", {})
        for key in candidates:
            if key in wm:
                return os.path.join(model_dir, wm[key]), key
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(single):
        with safe_open(single, framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            for key in candidates:
                if key in keys:
                    return single, key
    for fname in sorted(os.listdir(model_dir)):
        if fname.endswith(".safetensors"):
            fpath = os.path.join(model_dir, fname)
            with safe_open(fpath, framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for key in candidates:
                    if key in keys:
                        return fpath, key
    raise KeyError(f"none of {list(candidates)} found in safetensors under {model_dir}")


def load_frozen_target_head(
    spec: TargetModelSpec,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load ONLY the target's frozen `(embed_tokens, final_norm_effective, lm_head)` in BF16.

    `final_norm_effective` already applies `(1 + w)` when `spec.norm_plus1` is True.
    """
    emb_path, emb_key = _find_tensor_file(
        spec.model_dir,
        [f"{spec.text_prefix}embed_tokens.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight"],
    )
    norm_path, norm_key = _find_tensor_file(
        spec.model_dir,
        [f"{spec.text_prefix}norm.weight", "model.norm.weight", "model.language_model.norm.weight"],
    )
    with safe_open(emb_path, framework="pt", device="cpu") as sf:
        embed = sf.get_tensor(emb_key).to(torch.bfloat16).contiguous()
    with safe_open(norm_path, framework="pt", device="cpu") as sf:
        norm_w = sf.get_tensor(norm_key).to(torch.float32)
    if spec.norm_plus1:
        norm_w = norm_w + 1.0
    norm_w = norm_w.to(torch.bfloat16).contiguous()

    if spec.tie_word_embeddings:
        lm_head = embed
    else:
        lm_path, lm_key = _find_tensor_file(
            spec.model_dir,
            ["lm_head.weight", f"{spec.text_prefix}lm_head.weight"],
        )
        with safe_open(lm_path, framework="pt", device="cpu") as sf:
            lm_head = sf.get_tensor(lm_key).to(torch.bfloat16).contiguous()

    return embed, norm_w, lm_head


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv_rms) * weight.float()).to(x.dtype)


def build_rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int,
    theta: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build NeoX half-split RoPE `(cos, sin)` of shape `[..., rotary_dim // 2]` in float32."""
    half = rotary_dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    freqs = theta ** (-2.0 * idx / float(rotary_dim))
    angles = positions.float().unsqueeze(-1) * freqs
    return torch.cos(angles), torch.sin(angles)


def apply_neox_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: Optional[int] = None
) -> torch.Tensor:
    """Apply NeoX half-split RoPE matching `df_attn_prep_gaudi2.c` and `packer_dspine.rs`.

    `x`: `[B, H, T, D]`, `cos`/`sin`: `[B, 1, T, R/2]` (or broadcastable).
    """
    d = x.shape[-1]
    r = d if rotary_dim is None else rotary_dim
    x_rot = x[..., :r].float()
    half = r // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    y = torch.cat([y1, y2], dim=-1).to(x.dtype)
    if r < d:
        return torch.cat([y, x[..., r:]], dim=-1)
    return y


class ActSiteTracker:
    """Tracks per-site activation `(amax, rms)` statistics for Gaudium FP8 calibration."""

    def __init__(self) -> None:
        self.amax: Dict[str, float] = {}
        self.sq_sum: Dict[str, float] = {}
        self.count: Dict[str, int] = {}

    @torch.no_grad()
    def record(self, site: str, x: torch.Tensor) -> None:
        xf = x.detach().float()
        cur_max = float(xf.abs().max().item())
        self.amax[site] = max(self.amax.get(site, 0.0), cur_max)
        self.sq_sum[site] = self.sq_sum.get(site, 0.0) + float((xf * xf).sum().item())
        self.count[site] = self.count.get(site, 0) + xf.numel()

    def to_act_scales(self, margin: float = DEFAULT_ACT_MARGIN) -> Dict[str, ActScale]:
        out: Dict[str, ActScale] = {}
        for site, amax in sorted(self.amax.items()):
            cnt = max(1, self.count.get(site, 1))
            rms = math.sqrt(self.sq_sum.get(site, 0.0) / cnt)
            out[site] = ActScale.from_stats(amax=amax, rms=rms, margin=margin)
        return out


class DSpineLayer(nn.Module):
    """One Qwen3 drafter layer with cross-attention to context KV + causal block self-attention."""

    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dropout = float(dropout)
        self.input_layernorm_weight = nn.Parameter(torch.ones(hidden_size))
        self.post_attention_layernorm_weight = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, DSPINE_Q_DIM, bias=False)
        self.k_proj = nn.Linear(hidden_size, DSPINE_KV_DIM, bias=False)
        self.v_proj = nn.Linear(hidden_size, DSPINE_KV_DIM, bias=False)
        self.o_proj = nn.Linear(DSPINE_Q_DIM, hidden_size, bias=False)
        self.q_norm_weight = nn.Parameter(torch.ones(DSPINE_HEAD_DIM))
        self.k_norm_weight = nn.Parameter(torch.ones(DSPINE_HEAD_DIM))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def project_ctx_kv(
        self,
        ctx_hidden: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project fused target context `[B, C, H]` to `(K_ctx, V_ctx)` of shape `[B, 8, C, 128]`."""
        b, c_len, _ = ctx_hidden.shape
        k = self.k_proj(ctx_hidden).view(b, c_len, DSPINE_N_KV_HEADS, DSPINE_HEAD_DIM)
        v = self.v_proj(ctx_hidden).view(b, c_len, DSPINE_N_KV_HEADS, DSPINE_HEAD_DIM)
        k = rms_norm(k, self.k_norm_weight, DSPINE_EPS).transpose(1, 2)  # [B, 8, C, 128]
        k = apply_neox_rope(k, ctx_cos, ctx_sin)
        v = v.transpose(1, 2)  # [B, 8, C, 128]
        return k, v

    def forward(
        self,
        x_in: torch.Tensor,
        resid: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        blk_cos: torch.Tensor,
        blk_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        layer_idx: int = 0,
        tracker: Optional[ActSiteTracker] = None,
    ) -> torch.Tensor:
        """Run attention + MLP on block rows `[B, T, H]`, returning pre-bridge `raw` `[B, T, H]`."""
        b, t, _ = x_in.shape
        if tracker is not None:
            tracker.record(f"D{layer_idx}_xin", x_in)

        q = self.q_proj(x_in).view(b, t, DSPINE_N_HEADS, DSPINE_HEAD_DIM)
        k = self.k_proj(x_in).view(b, t, DSPINE_N_KV_HEADS, DSPINE_HEAD_DIM)
        v = self.v_proj(x_in).view(b, t, DSPINE_N_KV_HEADS, DSPINE_HEAD_DIM)

        q = rms_norm(q, self.q_norm_weight, DSPINE_EPS).transpose(1, 2)  # [B, 32, T, 128]
        k = rms_norm(k, self.k_norm_weight, DSPINE_EPS).transpose(1, 2)  # [B, 8, T, 128]
        v = v.transpose(1, 2)  # [B, 8, T, 128]

        q = apply_neox_rope(q, blk_cos, blk_sin)
        k = apply_neox_rope(k, blk_cos, blk_sin)

        k_all = torch.cat([k_ctx, k], dim=2)  # [B, 8, C + T, 128]
        v_all = torch.cat([v_ctx, v], dim=2)

        # Expand 8 KV heads -> 32 Q heads (group size = 4)
        k_exp = k_all.repeat_interleave(DSPINE_N_HEADS // DSPINE_N_KV_HEADS, dim=1)
        v_exp = v_all.repeat_interleave(DSPINE_N_HEADS // DSPINE_N_KV_HEADS, dim=1)

        scale = 1.0 / math.sqrt(float(DSPINE_HEAD_DIM))
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale
        scores = scores + attn_mask  # [B, 1, T, C + T] with 0 or -1e9
        probs = torch.softmax(scores, dim=-1).to(v_exp.dtype)
        core = torch.matmul(probs, v_exp)  # [B, 32, T, 128]
        core = core.transpose(1, 2).contiguous().view(b, t, DSPINE_Q_DIM)

        if tracker is not None:
            tracker.record(f"D{layer_idx}_core", core)
        attn_out = self.o_proj(core)
        if self.dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout, training=True)
        h = resid + attn_out

        h2 = rms_norm(h, self.post_attention_layernorm_weight, DSPINE_EPS)
        if tracker is not None:
            tracker.record(f"D{layer_idx}_h2", h2)
        m = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        if tracker is not None:
            tracker.record(f"D{layer_idx}_m", m)
        mlp_out = self.down_proj(m)
        if self.dropout > 0.0 and self.training:
            mlp_out = F.dropout(mlp_out, p=self.dropout, training=True)
        raw = h + mlp_out
        return raw


class DSpineDraftHead(nn.Module):
    """Multi-layer tap-fusion DSpine drafter (`nl >= 1`, default `nl = 1`)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        vocab_size: int,
        tap_layers: Sequence[int],
        num_layers: int = 1,
        block_size: int = 6,
        code_size: int = 128,
        rank: int = 128,
        mask_token_id: int = 151669,
        rope_theta: float = 1_000_000.0,
        sliding_window: Optional[int] = 2048,
        num_target_layers: int = 36,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if not (2 <= block_size <= 32):
            raise ValueError("block_size must be in 2..=32")
        if code_size % 128 != 0 or rank % 128 != 0 or rank > 512:
            raise ValueError("code_size and rank must be multiples of 128 with rank <= 512")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.tap_layers = list(tap_layers)
        self.num_layers = num_layers
        self.block_size = block_size
        self.code_size = code_size
        self.rank = rank
        self.mask_token_id = mask_token_id
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.num_target_layers = num_target_layers
        self.dropout = float(dropout)

        # Tap fusion (EAGLE-3 style [low, mid, high] concatenation -> hidden)
        self.fc = nn.Linear(hidden_size * len(self.tap_layers), hidden_size, bias=False)
        self.hidden_norm_weight = nn.Parameter(torch.ones(hidden_size))

        self.layers = nn.ModuleList(
            [DSpineLayer(hidden_size, intermediate_size, dropout=self.dropout) for _ in range(num_layers)]
        )
        self.norm_weight = nn.Parameter(torch.ones(hidden_size))

        # Selected-prefix code bridge matching `ds_bridge_gaudi2.c` & `dspine.rs`
        cb = torch.randn(vocab_size, code_size)
        cb = F.normalize(cb, dim=-1)
        self.codebook = nn.Parameter(cb)
        self.read_weight = nn.Parameter(torch.empty(code_size, hidden_size))
        if num_layers > 1:
            self.early_read_weights = nn.Parameter(torch.empty(num_layers - 1, code_size, hidden_size))
        else:
            self.register_parameter("early_read_weights", None)
        self.gate_weight = nn.Parameter(torch.empty(rank, code_size))
        self.gate_bias = nn.Parameter(torch.zeros(rank))
        self.predecessor_gate_weight = nn.Parameter(torch.empty(rank, code_size))
        self.prev_weight = nn.Parameter(torch.empty(rank, code_size))
        self.feature_write_weights = nn.Parameter(torch.empty(num_layers, hidden_size, rank))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.num_layers)
        nn.init.normal_(self.fc.weight, std=std / math.sqrt(max(1, len(self.tap_layers))))
        for layer in self.layers:
            nn.init.normal_(layer.q_proj.weight, std=std)
            nn.init.normal_(layer.k_proj.weight, std=std)
            nn.init.normal_(layer.v_proj.weight, std=std)
            nn.init.normal_(layer.o_proj.weight, std=resid_std)
            nn.init.normal_(layer.gate_proj.weight, std=std)
            nn.init.normal_(layer.up_proj.weight, std=std)
            nn.init.normal_(layer.down_proj.weight, std=resid_std)
        nn.init.normal_(self.read_weight, std=std)
        if self.early_read_weights is not None:
            nn.init.normal_(self.early_read_weights, std=std)
        nn.init.normal_(self.gate_weight, std=std)
        nn.init.normal_(self.predecessor_gate_weight, std=std)
        nn.init.normal_(self.prev_weight, std=std)
        # Small initial write gain so training starts stable from attention+MLP residual
        nn.init.normal_(self.feature_write_weights, std=0.01)

    @torch.no_grad()
    def init_from_target(self, embed_weight: torch.Tensor) -> None:
        """Align tap fusion and code bridge codebook with the target's representation space.

        1. `fc.weight`: start with identity pass-through on the highest tap (`L_high_out`) plus
           small Gaussian weights on earlier taps so context features begin in the target's
           residual geometry instead of random projections.
        2. `codebook`: initialize from a random orthonormal projection of the target's frozen
           `embed_tokens` (unit-normalized per token) so even tokens unseen during short
           self-distillation runs retain semantically aligned codes.
        """
        h = self.hidden_size
        nn.init.normal_(self.fc.weight, std=0.01 / math.sqrt(max(1, len(self.tap_layers))))
        eye = torch.eye(h, device=self.fc.weight.device, dtype=self.fc.weight.dtype)
        self.fc.weight[:, -h:].copy_(eye)

        # Orthonormal random projection [H, C] -> [V, C] unit-normalized codes
        proj = torch.empty((h, self.code_size), dtype=torch.float32)
        nn.init.orthogonal_(proj)
        emb_f = embed_weight.detach().to("cpu", dtype=torch.float32)
        cb = emb_f @ proj
        cb = F.normalize(cb, dim=-1)
        self.codebook.copy_(cb.to(device=self.codebook.device, dtype=self.codebook.dtype))

    def _bridge_step(
        self,
        raw: torch.Tensor,
        layer_idx: int,
        anchor_ids: torch.Tensor,
        next_norm_weight: torch.Tensor,
        gt_block_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Exact PyTorch equivalent of `gaudium_ds_read/_codes/_msg/_finish`.

        Returns `(normed, out_written, exact_sender_normed_if_last_layer)`.
        """
        b, t, _ = raw.shape
        raw_f = raw.float()
        ms = raw_f.pow(2).mean(dim=-1, keepdim=True).clamp_min(1.17549435e-38)
        rms = torch.sqrt(ms)  # [B, T, 1]
        nrm = (raw_f / (rms + DSPINE_EPS)).to(raw.dtype)

        if layer_idx + 1 == self.num_layers:
            r_w = self.read_weight
        else:
            assert self.early_read_weights is not None
            r_w = self.early_read_weights[layer_idx]
        z = F.linear(nrm, r_w)  # [B, T, C]

        sqrt_c = math.sqrt(float(self.code_size))
        z_f = z.float()
        z_norm = torch.sqrt(z_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(1.17549435e-38))
        codes_pred = (sqrt_c * z_f / (z_norm + DSPINE_EPS)).to(raw.dtype)
        anchor_code = (sqrt_c * self.codebook[anchor_ids].float()).to(raw.dtype).unsqueeze(1)
        codes = torch.cat([anchor_code, codes_pred[:, 1:, :]], dim=1)  # [B, T, C]

        pw = torch.cat([self.gate_weight, self.predecessor_gate_weight, self.prev_weight], dim=0)
        pk = F.linear(codes, pw)  # [B, T, 3R]
        q_b, s_b, v_b = pk.chunk(3, dim=-1)

        gate = torch.sigmoid(q_b[:, 1:, :].float() + s_b[:, :-1, :].float() + self.gate_bias.float())
        msg_tail = (gate * v_b[:, :-1, :].float()).to(raw.dtype)
        msg = torch.cat([torch.zeros_like(msg_tail[:, :1, :]), msg_tail], dim=1)

        w_write = self.feature_write_weights[layer_idx]  # [H, R]
        delta = F.linear(msg, w_write)  # [B, T, H]
        rms_zero0 = torch.cat([torch.zeros_like(rms[:, :1, :]), rms[:, 1:, :]], dim=1)
        out = (raw_f + rms_zero0 * delta.float()).to(raw.dtype)
        normed = rms_norm(out, next_norm_weight, DSPINE_EPS)

        normed_exact: Optional[torch.Tensor] = None
        if gt_block_ids is not None and layer_idx + 1 == self.num_layers:
            # Exact-sender serial last-write refinement (`gaudium_ds_base` + `gaudium_ds_score`)
            # Sender for proposal row t (1..T-1) is ground-truth token at row t-1.
            sender_ids = gt_block_ids[:, :-1]  # [B, T - 1]
            sender_codes = (sqrt_c * self.codebook[sender_ids].float()).to(raw.dtype)
            s_exact = F.linear(sender_codes, self.predecessor_gate_weight)
            v_exact = F.linear(sender_codes, self.prev_weight)
            g_exact = torch.sigmoid(q_b[:, 1:, :].float() + s_exact.float() + self.gate_bias.float())
            m_exact = (g_exact * v_exact.float()).to(raw.dtype)
            d_exact = F.linear(m_exact, w_write)
            out_exact = (raw_f[:, 1:, :] + rms[:, 1:, :] * d_exact.float()).to(raw.dtype)
            normed_exact = rms_norm(out_exact, next_norm_weight, DSPINE_EPS)

        return normed, out, normed_exact

    def forward(
        self,
        ctx_taps: torch.Tensor,
        ctx_pos: torch.Tensor,
        ctx_valid: torch.Tensor,
        blk_ids: torch.Tensor,
        blk_pos: torch.Tensor,
        embed_weight: torch.Tensor,
        gt_block_ids: Optional[torch.Tensor] = None,
        tracker: Optional[ActSiteTracker] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run context fusion + block pass.

        Args:
          ctx_taps: `[B, C, num_taps, H]` BF16 target tap hidden states
          ctx_pos: `[B, C]` int64 absolute positions for context rows
          ctx_valid: `[B, C]` bool mask (True = valid context position `< cur`)
          blk_ids: `[B, T]` int64 block token IDs (`[anchor, mask, ..., mask]`)
          blk_pos: `[B, T]` int64 block positions (`[cur, cur+1, ..., cur+T-1]`)
          embed_weight: `[V, H]` frozen target embedding table
          gt_block_ids: optional `[B, T]` ground-truth tokens (`[anchor, y_1, ..., y_{T-1}]`)
            for training the exact-sender last-write refinement path.

        Returns:
          `(hf_par [B, T-1, H], hf_exact [B, T-1, H] or None)`: final normed hidden rows
          for proposal positions `t = 1..T-1`, ready to project through frozen `W_lm`.
        """
        b, c_len, m, h = ctx_taps.shape
        t_len = blk_ids.shape[1]
        device = ctx_taps.device

        # 1. Context fusion: concat([taps]) -> fc -> hidden_norm
        cat = ctx_taps.reshape(b, c_len, m * h)
        ctx_hidden = rms_norm(self.fc(cat), self.hidden_norm_weight, DSPINE_EPS)

        # RoPE cos/sin for context and block
        ctx_cos, ctx_sin = build_rope_cos_sin(ctx_pos, DSPINE_HEAD_DIM, self.rope_theta, device)
        ctx_cos = ctx_cos.unsqueeze(1)  # [B, 1, C, 64]
        ctx_sin = ctx_sin.unsqueeze(1)
        blk_cos, blk_sin = build_rope_cos_sin(blk_pos, DSPINE_HEAD_DIM, self.rope_theta, device)
        blk_cos = blk_cos.unsqueeze(1)  # [B, 1, T, 64]
        blk_sin = blk_sin.unsqueeze(1)

        # Attention mask `[B, 1, T, C + T]` matching `gaudium_ds_softmax` (CAUSAL)
        # Context valid iff ctx_valid and (sliding_window is None or pos >= blk_pos - (W - 1))
        ctx_ok = ctx_valid.unsqueeze(1).expand(b, t_len, c_len)  # [B, T, C]
        if self.sliding_window is not None:
            lo = blk_pos.unsqueeze(-1) - (self.sliding_window - 1)  # [B, T, 1]
            ctx_ok = ctx_ok & (ctx_pos.unsqueeze(1) >= lo)
        blk_ok = torch.tril(
            torch.ones((t_len, t_len), device=device, dtype=torch.bool)
        ).unsqueeze(0).expand(b, t_len, t_len)
        full_ok = torch.cat([ctx_ok, blk_ok], dim=-1)  # [B, T, C + T]
        attn_mask = torch.where(
            full_ok,
            torch.zeros(1, device=device, dtype=torch.float32),
            torch.full((1,), -1e9, device=device, dtype=torch.float32),
        ).unsqueeze(1)  # [B, 1, T, C + T]

        # 2. Block embeddings & initial input_layernorm
        resid = F.embedding(blk_ids, embed_weight)  # [B, T, H]
        x_in = rms_norm(resid, self.layers[0].input_layernorm_weight, DSPINE_EPS)
        anchor_ids = blk_ids[:, 0]

        hf_exact: Optional[torch.Tensor] = None
        for l_idx, layer in enumerate(self.layers):
            k_ctx, v_ctx = layer.project_ctx_kv(ctx_hidden, ctx_cos, ctx_sin)
            raw = layer(
                x_in=x_in,
                resid=resid,
                k_ctx=k_ctx,
                v_ctx=v_ctx,
                blk_cos=blk_cos,
                blk_sin=blk_sin,
                attn_mask=attn_mask,
                layer_idx=l_idx,
                tracker=tracker,
            )
            next_norm_w = (
                self.layers[l_idx + 1].input_layernorm_weight
                if l_idx + 1 < self.num_layers
                else self.norm_weight
            )
            x_in, resid, normed_exact = self._bridge_step(
                raw=raw,
                layer_idx=l_idx,
                anchor_ids=anchor_ids,
                next_norm_weight=next_norm_w,
                gt_block_ids=gt_block_ids,
            )
            if normed_exact is not None:
                hf_exact = normed_exact

        if tracker is not None:
            tracker.record(f"D{self.num_layers}_xin", x_in)

        return x_in[:, 1:, :], hf_exact

    def export_config(self, target: TargetModelSpec) -> Dict[str, object]:
        """Return `config.json` dict matching every check in `DSpineCfg::from_json`."""
        return {
            "architectures": ["DFlashDraftModel"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "block_size": int(self.block_size),
            "bos_token_id": target.bos_token_id,
            "code_bridge_second_pass": {
                "first_exact": int(self.num_layers - 1),
                "head_topk": 16,
                "mode": "serial_table",
            },
            "dflash_config": {
                "draft_block_causal": True,
                "mask_token_id": int(self.mask_token_id),
                "selected_prefix_code_bridge": {
                    "code_size": int(self.code_size),
                    "eps": DSPINE_EPS,
                    "kappa": 10.0,
                    "rank": int(self.rank),
                },
                "selected_prefix_decode_mode": "serial",
                "selected_prefix_feature_layers": list(range(1, self.num_layers + 1)),
                "selected_prefix_feature_write_mode": "independent",
                "selected_prefix_feature_writes": True,
                "selected_prefix_last_write_refine": {
                    "head_topk": 16,
                    "kind": "exact_sender",
                    "version": 1,
                    "weight": 1.0,
                },
                "selected_prefix_terminal": False,
                "target_layer_ids": [int(t) for t in self.tap_layers],
            },
            "draft_vocab_size": int(self.vocab_size),
            "dtype": "bfloat16",
            "eos_token_id": target.eos_token_ids[0] if len(target.eos_token_ids) == 1 else (target.eos_token_ids or None),
            "head_dim": DSPINE_HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "layer_types": ["full_attention"] * self.num_layers,
            "model_type": "qwen3",
            "num_attention_heads": DSPINE_N_HEADS,
            "num_hidden_layers": int(self.num_layers),
            "num_key_value_heads": DSPINE_N_KV_HEADS,
            "num_target_layers": int(self.num_target_layers),
            "rms_norm_eps": DSPINE_EPS,
            "rope_parameters": {
                "rope_theta": float(self.rope_theta),
                "rope_type": "default",
            },
            "rope_theta": float(self.rope_theta),
            "sliding_window": int(self.sliding_window) if self.sliding_window is not None else None,
            "tie_word_embeddings": False,
            "use_cache": True,
            "use_sliding_window": self.sliding_window is not None,
            "vocab_size": int(self.vocab_size),
        }

    def export_state_dict_bf16(self) -> Dict[str, torch.Tensor]:
        """Build exact BF16 + I64 Safetensors dict expected by `gaudium/src/engine/shared/drafts/dspine.rs`."""
        sd: Dict[str, torch.Tensor] = {}
        bf = lambda t: t.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        sd["fc.weight"] = bf(self.fc.weight)
        sd["hidden_norm.weight"] = bf(self.hidden_norm_weight)
        sd["norm.weight"] = bf(self.norm_weight)

        for l_idx, layer in enumerate(self.layers):
            lp = f"layers.{l_idx}."
            sd[f"{lp}input_layernorm.weight"] = bf(layer.input_layernorm_weight)
            sd[f"{lp}post_attention_layernorm.weight"] = bf(layer.post_attention_layernorm_weight)
            sd[f"{lp}self_attn.q_proj.weight"] = bf(layer.q_proj.weight)
            sd[f"{lp}self_attn.k_proj.weight"] = bf(layer.k_proj.weight)
            sd[f"{lp}self_attn.v_proj.weight"] = bf(layer.v_proj.weight)
            sd[f"{lp}self_attn.o_proj.weight"] = bf(layer.o_proj.weight)
            sd[f"{lp}self_attn.q_norm.weight"] = bf(layer.q_norm_weight)
            sd[f"{lp}self_attn.k_norm.weight"] = bf(layer.k_norm_weight)
            sd[f"{lp}mlp.gate_proj.weight"] = bf(layer.gate_proj.weight)
            sd[f"{lp}mlp.up_proj.weight"] = bf(layer.up_proj.weight)
            sd[f"{lp}mlp.down_proj.weight"] = bf(layer.down_proj.weight)

        b = "selected_prefix_bridge."
        sd[f"{b}codebook"] = bf(self.codebook)
        sd[f"{b}read_weight"] = bf(self.read_weight)
        if self.early_read_weights is not None:
            sd[f"{b}early_read_weights"] = bf(self.early_read_weights)
        sd[f"{b}gate.weight"] = bf(self.gate_weight)
        sd[f"{b}gate.bias"] = bf(self.gate_bias)
        sd[f"{b}predecessor_gate.weight"] = bf(self.predecessor_gate_weight)
        sd[f"{b}prev.weight"] = bf(self.prev_weight)
        sd[f"{b}feature_write_weights"] = bf(self.feature_write_weights)

        # Contract version markers checked by `DSpine::check_checkpoint`
        one = torch.tensor([1], dtype=torch.int64)
        sd["draft_block_causal_version"] = one.clone()
        sd["last_write_refine_version"] = one.clone()
        sd[f"{b}independent_write_version"] = one.clone()
        sd[f"{b}terminal_disabled_version"] = one.clone()
        return sd

    def fp8_layer_matrices_bf16(self) -> Dict[str, np.ndarray]:
        """Return Gaudium FP8 matrix names (`D{l}_W_*`) -> `[out, in]` uint16 BF16 arrays."""
        mats: Dict[str, np.ndarray] = {}
        for l_idx, layer in enumerate(self.layers):
            pairs = [
                ("W_q", layer.q_proj.weight),
                ("W_k", layer.k_proj.weight),
                ("W_v", layer.v_proj.weight),
                ("W_o", layer.o_proj.weight),
                ("W_gate", layer.gate_proj.weight),
                ("W_up", layer.up_proj.weight),
                ("W_down", layer.down_proj.weight),
            ]
            for suffix, param in pairs:
                u16 = (
                    param.detach()
                    .to("cpu", dtype=torch.bfloat16)
                    .contiguous()
                    .view(torch.uint16)
                    .numpy()
                )
                mats[f"D{l_idx}_{suffix}"] = u16
        return mats

    def save_checkpoint(self, out_dir: str, target: TargetModelSpec) -> str:
        os.makedirs(out_dir, exist_ok=True)
        cfg_path = os.path.join(out_dir, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(self.export_config(target), fh, indent=2)
        st_path = os.path.join(out_dir, "model.safetensors")
        save_file(self.export_state_dict_bf16(), st_path)
        return out_dir


class MtpDraftHead(nn.Module):
    """Single-layer MTP projection head matching `gaudium/src/engine/mtp.rs`.

    Forward pass for sequence positions `p = 0..S-1`:
      `x[p] = W_fc_e @ norm_e(embed(token[p+1])) + W_fc_h @ norm_h(h_final[p])`
      `-> causal self-attention layer (with optional output gate + partial RoPE)`
      `-> mlp -> mtp_norm -> frozen W_lm -> predicts token[p+2]`.
    """

    def __init__(self, target: TargetModelSpec, intermediate_size: Optional[int] = None) -> None:
        super().__init__()
        self.hidden_size = target.hidden_size
        self.intermediate_size = intermediate_size or target.intermediate_size
        self.n_heads = target.num_attention_heads
        self.n_kv_heads = target.num_key_value_heads
        self.head_dim = target.head_dim
        self.rotary_dim = target.rotary_dim
        self.rope_theta = target.rope_theta
        self.eps = target.rms_norm_eps
        self.norm_plus1 = target.norm_plus1
        self.attn_gate = target.attn_gate

        self.pre_fc_norm_embedding = nn.Parameter(torch.ones(self.hidden_size))
        self.pre_fc_norm_hidden = nn.Parameter(torch.ones(self.hidden_size))
        self.fc = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)

        self.input_layernorm = nn.Parameter(torch.ones(self.hidden_size))
        self.post_attention_layernorm = nn.Parameter(torch.ones(self.hidden_size))
        q_out = self.n_heads * self.head_dim * (2 if self.attn_gate else 1)
        kv_out = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, q_out, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_out, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_out, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.norm = nn.Parameter(torch.ones(self.hidden_size))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std = 0.02
        nn.init.normal_(self.fc.weight, std=std / math.sqrt(2.0))
        nn.init.normal_(self.q_proj.weight, std=std)
        nn.init.normal_(self.k_proj.weight, std=std)
        nn.init.normal_(self.v_proj.weight, std=std)
        nn.init.normal_(self.o_proj.weight, std=std / math.sqrt(2.0))
        nn.init.normal_(self.gate_proj.weight, std=std)
        nn.init.normal_(self.up_proj.weight, std=std)
        nn.init.normal_(self.down_proj.weight, std=std / math.sqrt(2.0))

    def forward(
        self,
        next_token_ids: torch.Tensor,
        h_final: torch.Tensor,
        positions: torch.Tensor,
        embed_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
          next_token_ids: `[B, S]` int64 (`token[p + 1]`)
          h_final: `[B, S, H]` BF16 (`L_last_out[p]`)
          positions: `[B, S]` int64 (`p`)
          embed_weight: `[V, H]` frozen BF16 embeddings
        Returns:
          `[B, S, H]` BF16 normed hidden states ready for frozen `W_lm` (predicting `token[p + 2]`).
        """
        b, s, _ = h_final.shape
        device = h_final.device
        e = F.embedding(next_token_ids, embed_weight)
        en = rms_norm(e, self.pre_fc_norm_embedding, self.eps)
        hn = rms_norm(h_final, self.pre_fc_norm_hidden, self.eps)
        x = self.fc(torch.cat([en, hn], dim=-1))

        h_in = rms_norm(x, self.input_layernorm, self.eps)
        if self.attn_gate:
            qg = self.q_proj(h_in).view(b, s, self.n_heads, 2 * self.head_dim)
            q, gate = qg.split(self.head_dim, dim=-1)
        else:
            q = self.q_proj(h_in).view(b, s, self.n_heads, self.head_dim)
            gate = None

        k = self.k_proj(h_in).view(b, s, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h_in).view(b, s, self.n_kv_heads, self.head_dim)
        q = rms_norm(q, self.q_norm, self.eps).transpose(1, 2)
        k = rms_norm(k, self.k_norm, self.eps).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = build_rope_cos_sin(positions, self.rotary_dim, self.rope_theta, device)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = apply_neox_rope(q, cos, sin, self.rotary_dim)
        k = apply_neox_rope(k, cos, sin, self.rotary_dim)

        k_exp = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        v_exp = v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale
        causal = torch.tril(torch.ones((s, s), device=device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e9)
        probs = torch.softmax(scores, dim=-1).to(v_exp.dtype)
        core = torch.matmul(probs, v_exp).transpose(1, 2)  # [B, S, NH, DH]
        if gate is not None:
            core = core * torch.sigmoid(gate.float()).to(core.dtype)
        core = core.contiguous().view(b, s, self.n_heads * self.head_dim)
        h1 = x + self.o_proj(core)

        h2 = rms_norm(h1, self.post_attention_layernorm, self.eps)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        out = h1 + mlp
        return rms_norm(out, self.norm, self.eps)

    def export_state_dict_bf16(self) -> Dict[str, torch.Tensor]:
        """Export `mtp.*` Safetensors keys matching `gaudium/src/engine/mtp.rs`."""
        bf = lambda t: t.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        # Qwen3.5/3.8 checkpoints store zero-centered norm weights (`w_stored = w_effective - 1`)
        norm_bf = lambda t: bf(t - 1.0) if self.norm_plus1 else bf(t)
        return {
            "mtp.pre_fc_norm_embedding.weight": norm_bf(self.pre_fc_norm_embedding),
            "mtp.pre_fc_norm_hidden.weight": norm_bf(self.pre_fc_norm_hidden),
            "mtp.fc.weight": bf(self.fc.weight),
            "mtp.norm.weight": norm_bf(self.norm),
            "mtp.layers.0.input_layernorm.weight": norm_bf(self.input_layernorm),
            "mtp.layers.0.post_attention_layernorm.weight": norm_bf(self.post_attention_layernorm),
            "mtp.layers.0.self_attn.q_proj.weight": bf(self.q_proj.weight),
            "mtp.layers.0.self_attn.k_proj.weight": bf(self.k_proj.weight),
            "mtp.layers.0.self_attn.v_proj.weight": bf(self.v_proj.weight),
            "mtp.layers.0.self_attn.o_proj.weight": bf(self.o_proj.weight),
            "mtp.layers.0.self_attn.q_norm.weight": norm_bf(self.q_norm),
            "mtp.layers.0.self_attn.k_norm.weight": norm_bf(self.k_norm),
            "mtp.layers.0.mlp.gate_proj.weight": bf(self.gate_proj.weight),
            "mtp.layers.0.mlp.up_proj.weight": bf(self.up_proj.weight),
            "mtp.layers.0.mlp.down_proj.weight": bf(self.down_proj.weight),
        }

    def save_checkpoint(
        self,
        out_dir: str,
        target: TargetModelSpec,
        create_overlay: bool = False,
    ) -> str:
        os.makedirs(out_dir, exist_ok=True)
        sd = self.export_state_dict_bf16()
        mtp_file = os.path.join(out_dir, "mtp.safetensors")
        save_file(sd, mtp_file)
        if create_overlay:
            _build_mtp_overlay(out_dir, target.model_dir, "mtp.safetensors", list(sd.keys()))
        return out_dir


def _build_mtp_overlay(
    overlay_dir: str,
    target_dir: str,
    mtp_shard_name: str,
    mtp_keys: Sequence[str],
) -> None:
    """Create a symlink overlay of `target_dir` replacing `mtp.*` entries with `mtp_shard_name`."""
    idx_src = os.path.join(target_dir, "model.safetensors.index.json")
    for name in os.listdir(target_dir):
        if name in ("model.safetensors.index.json", mtp_shard_name):
            continue
        dst = os.path.join(overlay_dir, name)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(target_dir, name)), dst)

    if os.path.isfile(idx_src):
        with open(idx_src, "r", encoding="utf-8") as fh:
            idx = json.load(fh)
        wm = {k: v for k, v in idx.get("weight_map", {}).items() if not k.startswith("mtp.")}
        for k in mtp_keys:
            wm[k] = mtp_shard_name
        idx["weight_map"] = wm
        with open(os.path.join(overlay_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as fh:
            json.dump(idx, fh, indent=2)
