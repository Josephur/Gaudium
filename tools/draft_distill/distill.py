#!/usr/bin/env python3
"""On-HPU top-K soft-KL self-distillation of a Gaudium draft head from `--tap-capture` data.

Runs on a single Intel Gaudi 2 HPU (`torch` + `habana_frameworks.torch`) using the Gaudi 2 MME
for both frozen teacher top-K logit computation and draft-head training, with CPU fallback for
local unit testing.

Single-card driver mode (`--no-comm-layer`):
  Sets `ENABLE_EXPERIMENTAL_FLAGS=true` and `INIT_HCCL_ON_ACQUIRE=false` BEFORE importing
  `habana_frameworks.torch` so SynapseAI skips `hcclInitDevice(0)` on device acquire, avoiding
  RDMA/uverbs initialization and freeing ~450 MiB of HBM. Without `--no-comm-layer`, SynapseAI
  initializes HCL at acquire time and requires `/dev/infiniband/uverbs*` to be accessible.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# Parse --no-comm-layer and --device BEFORE importing torch / habana_frameworks so SynapseAI
# global config env vars take effect before libSynapse.so initializes.
def _preparse_driver_env(argv: Sequence[str]) -> Tuple[bool, str]:
    no_comm = "--no-comm-layer" in argv
    device = "hpu"
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv):
            device = argv[i + 1]
        elif arg.startswith("--device="):
            device = arg.split("=", 1)[1]
    if no_comm:
        os.environ["ENABLE_EXPERIMENTAL_FLAGS"] = "true"
        os.environ["INIT_HCCL_ON_ACQUIRE"] = "false"
    if device == "cpu":
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        os.environ["HABANA_VISIBLE_DEVICES"] = ""
    else:
        # Ensure standard SynapseAI SDK kernel/firmware paths are set in non-login shells
        for env_key, default_path in (
            ("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so"),
            ("HABANA_SCAL_BIN_PATH", "/opt/habanalabs/engines_fw"),
            ("HABANA_PLUGINS_LIB_PATH", "/opt/habanalabs/habana_plugins"),
        ):
            if env_key not in os.environ and os.path.exists(default_path):
                os.environ[env_key] = default_path
    return no_comm, device


if __name__ == "__main__":
    _preparse_driver_env(sys.argv[1:])

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (
    VerifyFilter,
    bf16_to_f32,
    load_prepared_dataset,
    read_and_filter_captures,
    save_prepared_dataset,
    split_segments_by_request,
)
from fp8_export import DEFAULT_ACT_MARGIN, export_dspine_fp8_cache
from models import (
    ActSiteTracker,
    DSpineDraftHead,
    MtpDraftHead,
    TargetModelSpec,
    load_frozen_target_head,
    rms_norm,
)


def check_hpu_driver_env(no_comm_layer: bool) -> Dict[str, object]:
    """Inspect single-card Gaudi 2 driver prerequisites and report clear diagnostics."""
    uverbs = sorted(glob.glob("/dev/infiniband/uverbs*"))
    accel = sorted(glob.glob("/dev/accel/accel*"))
    info = {
        "no_comm_layer": no_comm_layer,
        "ENABLE_EXPERIMENTAL_FLAGS": os.environ.get("ENABLE_EXPERIMENTAL_FLAGS"),
        "INIT_HCCL_ON_ACQUIRE": os.environ.get("INIT_HCCL_ON_ACQUIRE"),
        "PT_HPU_LAZY_MODE": os.environ.get("PT_HPU_LAZY_MODE"),
        "accel_devices": accel,
        "uverbs_devices": uverbs,
    }
    if not no_comm_layer and not uverbs:
        print(
            "[draft_distill] WARNING: /dev/infiniband/uverbs* not visible and --no-comm-layer is off; "
            "SynapseAI initializes HCL at device acquire by default (INIT_HCCL_ON_ACQUIRE=true). "
            "Pass --no-comm-layer or expose /dev/infiniband/uverbs*.",
            file=sys.stderr,
        )
    return info


def setup_device(device_name: str, no_comm_layer: bool):
    """Initialize `torch.device` and return `(device, mark_step_fn, sync_fn)`."""
    if device_name == "hpu":
        if no_comm_layer:
            os.environ["ENABLE_EXPERIMENTAL_FLAGS"] = "true"
            os.environ["INIT_HCCL_ON_ACQUIRE"] = "false"
        os.environ.setdefault("PT_HPU_LAZY_MODE", "1")
        import habana_frameworks.torch as ht  # noqa: F401
        import habana_frameworks.torch.core as htcore

        lazy = os.environ.get("PT_HPU_LAZY_MODE", "1") == "1"
        mark_step = htcore.mark_step if lazy else (lambda: None)
        sync = torch.hpu.synchronize
        return torch.device("hpu"), mark_step, sync

    return torch.device(device_name), (lambda: None), (lambda: None)


@torch.no_grad()
def precompute_teacher_topk(
    last_hidden_u16: np.ndarray,
    tout: np.ndarray,
    norm_w: torch.Tensor,
    lm_head: torch.Tensor,
    top_k: int,
    temperature: float,
    device: torch.device,
    mark_step,
    sync,
    chunk_size: int = 256,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute teacher top-K `(indices [N, K] int32, probs [N, K] float16)` on HPU MME.

    Avoids full-vocab softmax on host: runs `[chunk, H] @ [H, V]` on Gaudi 2 MME, takes
    `torch.topk(k=top_k)` on-device, computes top-K softmax at `temperature`, and copies only
    the compact `[chunk, K]` tensors back to host RAM.

    Also returns `top1_agreement` against `tout` from `taps.bin` as a sanity check.
    """
    n_tok = last_hidden_u16.shape[0]
    k_eff = min(top_k, lm_head.shape[0])
    out_idx = np.empty((n_tok, k_eff), dtype=np.int32)
    out_prob = np.empty((n_tok, k_eff), dtype=np.float16)

    norm_d = norm_w.to(device)
    lm_t = lm_head.to(device)  # [V, H] BF16
    matches = 0

    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        real_n = end - start
        # Pad last chunk to static `chunk_size` on HPU to avoid a second graph compile
        if real_n < chunk_size and device.type == "hpu":
            pad = np.zeros((chunk_size - real_n, last_hidden_u16.shape[1]), dtype=np.uint16)
            arr = np.concatenate([last_hidden_u16[start:end], pad], axis=0)
        else:
            arr = last_hidden_u16[start:end]

        h_bf16 = torch.from_numpy(np.ascontiguousarray(arr)).view(torch.bfloat16).to(device)
        hn = rms_norm(h_bf16, norm_d, eps)
        logits = F.linear(hn, lm_t)  # [chunk, V] BF16 on MME
        vals, idx = torch.topk(logits.float(), k=k_eff, dim=-1)
        probs = torch.softmax(vals / float(temperature), dim=-1).to(torch.float16)
        mark_step()

        idx_cpu = idx[:real_n].to("cpu", dtype=torch.int32).numpy()
        prob_cpu = probs[:real_n].to("cpu").numpy()
        out_idx[start:end] = idx_cpu
        out_prob[start:end] = prob_cpu
        matches += int(np.sum(idx_cpu[:, 0] == tout[start:end]))

    sync()
    agreement = matches / max(1, n_tok)
    return out_idx, out_prob, agreement


def topk_soft_kl_loss(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_probs: torch.Tensor,
    temperature: float = 1.0,
    ce_target: Optional[torch.Tensor] = None,
    ce_weight: float = 0.0,
) -> torch.Tensor:
    """Exact truncated top-K forward KL against full-vocab student log-probabilities.

    `student_logits`: `[..., V]` (BF16 or FP32)
    `teacher_idx`: `[..., K]` int64
    `teacher_probs`: `[..., K]` float32/float16 (sums to 1 over K)

    Uses full-vocab `logsumexp(student_logits / tau)` on HPU so out-of-top-K logits are
    properly suppressed, while teacher supervision is stored compactly in top-K form.
    """
    tau = float(temperature)
    z = student_logits.float() / tau
    log_z = torch.logsumexp(z, dim=-1, keepdim=True)  # [..., 1]
    z_topk = torch.gather(z, dim=-1, index=teacher_idx)  # [..., K]
    log_q_topk = z_topk - log_z

    p = teacher_probs.float().clamp_min(1e-9)
    p = p / p.sum(dim=-1, keepdim=True)
    kl = (p * (torch.log(p) - log_q_topk)).sum(dim=-1).mean() * (tau * tau)

    if ce_target is not None and ce_weight > 0.0:
        z1 = student_logits.float()
        log_z1 = torch.logsumexp(z1, dim=-1)
        z_gt = torch.gather(z1, dim=-1, index=ce_target.unsqueeze(-1)).squeeze(-1)
        ce = (log_z1 - z_gt).mean()
        return (1.0 - ce_weight) * kl + ce_weight * ce
    return kl


def build_dspine_anchors(
    seg_offsets: np.ndarray,
    seg_indices: Sequence[int],
    block_size: int,
    min_ctx: int = 1,
    stride: int = 1,
) -> List[Tuple[int, int]]:
    """Return list of `(seg_idx, local_anchor_offset)` pairs for DSpine block training.

    For a segment of length `L`, an anchor at local index `a` (`min_ctx <= a <= L - (block_size - 1)`):
      - Context rows available: `0 .. a - 1` (at least `min_ctx` rows)
      - Block row 0: `anchor = tin[a]` at `pos[a]`
      - Block row `t` (`1 <= t < block_size`): `mask_id` at `pos[a] + t`,
        predicting `tout[a + t - 1]` with teacher logits from `last_hidden[a + t - 1]`.
    """
    anchors: List[Tuple[int, int]] = []
    need_tail = block_size - 1
    for s_idx in seg_indices:
        s0 = int(seg_offsets[s_idx])
        s1 = int(seg_offsets[s_idx + 1])
        length = s1 - s0
        if length < min_ctx + need_tail:
            continue
        for a in range(min_ctx, length - need_tail + 1, max(1, stride)):
            anchors.append((s_idx, a))
    return anchors


def pack_dspine_batch(
    anchors: Sequence[Tuple[int, int]],
    taps_u16: np.ndarray,
    tin: np.ndarray,
    tout: np.ndarray,
    pos: np.ndarray,
    seg_offsets: np.ndarray,
    teacher_idx: Optional[np.ndarray],
    teacher_prob: Optional[np.ndarray],
    ctx_window: int,
    block_size: int,
    mask_token_id: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Assemble one fixed-shape batch for `DSpineDraftHead`."""
    bsz = len(anchors)
    num_taps = taps_u16.shape[1]
    hid = taps_u16.shape[2]
    n_pred = block_size - 1

    ctx_taps = np.zeros((bsz, ctx_window, num_taps, hid), dtype=np.uint16)
    ctx_pos = np.zeros((bsz, ctx_window), dtype=np.int64)
    ctx_valid = np.zeros((bsz, ctx_window), dtype=bool)
    blk_ids = np.full((bsz, block_size), mask_token_id, dtype=np.int64)
    gt_block_ids = np.zeros((bsz, block_size), dtype=np.int64)
    blk_pos = np.zeros((bsz, block_size), dtype=np.int64)
    target_toks = np.zeros((bsz, n_pred), dtype=np.int64)

    has_teacher = teacher_idx is not None and teacher_prob is not None
    if has_teacher:
        k_top = teacher_idx.shape[1]
        t_idx = np.zeros((bsz, n_pred, k_top), dtype=np.int64)
        t_prob = np.zeros((bsz, n_pred, k_top), dtype=np.float32)

    for b_i, (s_idx, a) in enumerate(anchors):
        s0 = int(seg_offsets[s_idx])
        g_anchor = s0 + a
        c_end = g_anchor
        c_start = max(s0, c_end - ctx_window)
        c_len = c_end - c_start
        # Right-align valid context inside [0..ctx_window)
        dst0 = ctx_window - c_len
        ctx_taps[b_i, dst0:] = taps_u16[c_start:c_end]
        ctx_pos[b_i, dst0:] = pos[c_start:c_end]
        ctx_valid[b_i, dst0:] = True

        anchor_tok = int(tin[g_anchor])
        anchor_p = int(pos[g_anchor])
        blk_ids[b_i, 0] = anchor_tok
        gt_block_ids[b_i, 0] = anchor_tok
        blk_pos[b_i] = np.arange(anchor_p, anchor_p + block_size, dtype=np.int64)

        preds = tout[g_anchor : g_anchor + n_pred]
        target_toks[b_i] = preds
        gt_block_ids[b_i, 1:] = preds

        if has_teacher:
            t_idx[b_i] = teacher_idx[g_anchor : g_anchor + n_pred]
            t_prob[b_i] = teacher_prob[g_anchor : g_anchor + n_pred].astype(np.float32)

    batch: Dict[str, torch.Tensor] = {
        "ctx_taps": torch.from_numpy(ctx_taps).view(torch.bfloat16).to(device),
        "ctx_pos": torch.from_numpy(ctx_pos).to(device),
        "ctx_valid": torch.from_numpy(ctx_valid).to(device),
        "blk_ids": torch.from_numpy(blk_ids).to(device),
        "gt_block_ids": torch.from_numpy(gt_block_ids).to(device),
        "blk_pos": torch.from_numpy(blk_pos).to(device),
        "target_toks": torch.from_numpy(target_toks).to(device),
    }
    if has_teacher:
        batch["teacher_idx"] = torch.from_numpy(t_idx).to(device)
        batch["teacher_prob"] = torch.from_numpy(t_prob).to(device)
    return batch


def build_mtp_windows(
    seg_offsets: np.ndarray,
    seg_indices: Sequence[int],
    seq_len: int,
) -> List[Tuple[int, int, int]]:
    """Return `(seg_idx, local_start, length)` windows for MTP training (needs +1 lookahead)."""
    windows: List[Tuple[int, int, int]] = []
    for s_idx in seg_indices:
        s0 = int(seg_offsets[s_idx])
        s1 = int(seg_offsets[s_idx + 1])
        usable = (s1 - s0) - 1  # position p predicts tout[p + 1]
        if usable < 2:
            continue
        start = 0
        while start < usable:
            length = min(seq_len, usable - start)
            if length >= 2:
                windows.append((s_idx, start, length))
            start += seq_len
    return windows


def pack_mtp_batch(
    windows: Sequence[Tuple[int, int, int]],
    last_hidden_u16: np.ndarray,
    tout: np.ndarray,
    pos: np.ndarray,
    seg_offsets: np.ndarray,
    teacher_idx: Optional[np.ndarray],
    teacher_prob: Optional[np.ndarray],
    seq_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    bsz = len(windows)
    hid = last_hidden_u16.shape[1]
    h_in = np.zeros((bsz, seq_len, hid), dtype=np.uint16)
    next_ids = np.zeros((bsz, seq_len), dtype=np.int64)
    pos_arr = np.zeros((bsz, seq_len), dtype=np.int64)
    target_toks = np.zeros((bsz, seq_len), dtype=np.int64)
    valid = np.zeros((bsz, seq_len), dtype=bool)

    has_teacher = teacher_idx is not None and teacher_prob is not None
    if has_teacher:
        k_top = teacher_idx.shape[1]
        t_idx = np.zeros((bsz, seq_len, k_top), dtype=np.int64)
        t_prob = np.zeros((bsz, seq_len, k_top), dtype=np.float32)

    for b_i, (s_idx, st, ln) in enumerate(windows):
        g0 = int(seg_offsets[s_idx]) + st
        h_in[b_i, :ln] = last_hidden_u16[g0 : g0 + ln]
        next_ids[b_i, :ln] = tout[g0 : g0 + ln]
        pos_arr[b_i, :ln] = pos[g0 : g0 + ln]
        target_toks[b_i, :ln] = tout[g0 + 1 : g0 + 1 + ln]
        valid[b_i, :ln] = True
        if has_teacher:
            t_idx[b_i, :ln] = teacher_idx[g0 + 1 : g0 + 1 + ln]
            t_prob[b_i, :ln] = teacher_prob[g0 + 1 : g0 + 1 + ln].astype(np.float32)

    batch: Dict[str, torch.Tensor] = {
        "h_in": torch.from_numpy(h_in).view(torch.bfloat16).to(device),
        "next_ids": torch.from_numpy(next_ids).to(device),
        "pos": torch.from_numpy(pos_arr).to(device),
        "target_toks": torch.from_numpy(target_toks).to(device),
        "valid": torch.from_numpy(valid).to(device),
    }
    if has_teacher:
        batch["teacher_idx"] = torch.from_numpy(t_idx).to(device)
        batch["teacher_prob"] = torch.from_numpy(t_prob).to(device)
    return batch


@torch.no_grad()
def evaluate_dspine(
    model: DSpineDraftHead,
    anchors: Sequence[Tuple[int, int]],
    taps_u16: np.ndarray,
    tin: np.ndarray,
    tout: np.ndarray,
    pos: np.ndarray,
    seg_offsets: np.ndarray,
    teacher_idx: Optional[np.ndarray],
    teacher_prob: Optional[np.ndarray],
    embed_d: torch.Tensor,
    lm_d: torch.Tensor,
    ctx_window: int,
    block_size: int,
    mask_token_id: int,
    batch_size: int,
    temperature: float,
    device: torch.device,
    mark_step,
    sync,
    tracker: Optional[ActSiteTracker] = None,
) -> Dict[str, float]:
    """Evaluate held-out loss, per-position top-1 / top-16 accuracy, and expected tok/launch."""
    model.eval()
    n_pred = block_size - 1
    total_loss = 0.0
    n_batches = 0
    pos_top1 = np.zeros(n_pred, dtype=np.int64)
    pos_top1_exact = np.zeros(n_pred, dtype=np.int64)
    pos_top16 = np.zeros(n_pred, dtype=np.int64)
    total_accept_tokens = 0.0
    total_blocks = 0

    for start in range(0, len(anchors), batch_size):
        chunk = list(anchors[start : start + batch_size])
        real_n = len(chunk)
        if real_n < batch_size and device.type == "hpu":
            chunk = chunk + [chunk[-1]] * (batch_size - real_n)
        batch = pack_dspine_batch(
            chunk, taps_u16, tin, tout, pos, seg_offsets,
            teacher_idx, teacher_prob, ctx_window, block_size, mask_token_id, device,
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            hf_par, hf_exact = model(
                ctx_taps=batch["ctx_taps"],
                ctx_pos=batch["ctx_pos"],
                ctx_valid=batch["ctx_valid"],
                blk_ids=batch["blk_ids"],
                blk_pos=batch["blk_pos"],
                embed_weight=embed_d,
                gt_block_ids=batch["gt_block_ids"],
                tracker=tracker,
            )
            logits_par = F.linear(hf_par.to(lm_d.dtype), lm_d)  # [B, n_pred, V]
            logits_ex = F.linear(hf_exact.to(lm_d.dtype), lm_d) if hf_exact is not None else logits_par

        if "teacher_idx" in batch:
            loss = topk_soft_kl_loss(
                logits_par[:real_n],
                batch["teacher_idx"][:real_n],
                batch["teacher_prob"][:real_n],
                temperature=temperature,
            )
        else:
            loss = F.cross_entropy(
                logits_par[:real_n].float().reshape(-1, logits_par.shape[-1]),
                batch["target_toks"][:real_n].reshape(-1),
            )
        top16_idx = torch.topk(logits_par[:real_n].float(), k=min(16, logits_par.shape[-1]), dim=-1).indices
        ex_top1 = logits_ex[:real_n].argmax(dim=-1)
        mark_step()

        total_loss += float(loss.item())
        n_batches += 1

        t16_np = top16_idx.to("cpu").numpy()  # [real_n, n_pred, 16]
        ex1_np = ex_top1.to("cpu").numpy()  # [real_n, n_pred]
        gt_np = batch["target_toks"][:real_n].to("cpu").numpy()  # [real_n, n_pred]

        for p_i in range(n_pred):
            pos_top1[p_i] += int(np.sum(t16_np[:, p_i, 0] == gt_np[:, p_i]))
            pos_top1_exact[p_i] += int(np.sum(ex1_np[:, p_i] == gt_np[:, p_i]))
            pos_top16[p_i] += int(np.sum(np.any(t16_np[:, p_i, :] == gt_np[:, p_i : p_i + 1], axis=-1)))

        # Simulated greedy acceptance length (1 bonus token + consecutive exact matches)
        # Note: exact-sender refinement matches only if token is in top-16 AND top-1 under exact sender
        in_top16 = np.any(t16_np == gt_np[:, :, None], axis=-1)
        match_mat = in_top16 & (ex1_np == gt_np)
        for row_m in match_mat:
            acc = 0
            for ok in row_m:
                if ok:
                    acc += 1
                else:
                    break
            total_accept_tokens += 1 + acc
        total_blocks += real_n

    sync()
    denom = max(1, total_blocks)
    res: Dict[str, float] = {
        "val_loss": total_loss / max(1, n_batches),
        "val_expected_tok_per_launch": total_accept_tokens / denom,
        "val_pos0_top1": float(pos_top1[0] / denom),
        "val_pos0_top1_exact": float(pos_top1_exact[0] / denom),
        "val_pos0_top16": float(pos_top16[0] / denom),
        "val_mean_top1": float(pos_top1.sum() / (denom * n_pred)),
        "val_mean_top1_exact": float(pos_top1_exact.sum() / (denom * n_pred)),
        "val_mean_top16": float(pos_top16.sum() / (denom * n_pred)),
    }
    return res


def train_dspine(args: argparse.Namespace) -> Dict[str, object]:
    driver_info = check_hpu_driver_env(args.no_comm_layer)
    device, mark_step, sync = setup_device(args.device, args.no_comm_layer)

    target = TargetModelSpec.from_dir(args.model)
    ds = load_prepared_dataset(args.dataset)
    taps_u16 = ds["taps"]
    tin = ds["tin"]
    tout = ds["tout"]
    pos = ds["pos"]
    seg_offsets = ds["seg_offsets"]
    seg_req_ids = ds["seg_request_ids"]
    tap_layers = [int(x) for x in ds["tap_layers"]]
    has_last = "last_hidden" in ds

    if args.loss == "soft-kl" and not has_last:
        raise ValueError("--loss soft-kl requires `last_hidden` (capture L<last>_out) in dataset")
    use_soft_kl = has_last and args.loss in ("auto", "soft-kl")

    t_load0 = time.perf_counter()
    embed_cpu, norm_cpu, lm_cpu = load_frozen_target_head(target)
    t_load = time.perf_counter() - t_load0

    teacher_idx: Optional[np.ndarray] = None
    teacher_prob: Optional[np.ndarray] = None
    teacher_top1_agree = 0.0
    t_teacher = 0.0
    if use_soft_kl:
        t0 = time.perf_counter()
        teacher_idx, teacher_prob, teacher_top1_agree = precompute_teacher_topk(
            last_hidden_u16=ds["last_hidden"],
            tout=tout,
            norm_w=norm_cpu,
            lm_head=lm_cpu,
            top_k=args.top_k,
            temperature=args.temperature,
            device=device,
            mark_step=mark_step,
            sync=sync,
            chunk_size=args.teacher_chunk,
            eps=target.rms_norm_eps,
        )
        t_teacher = time.perf_counter() - t0
        print(
            f"[draft_distill] teacher top-{args.top_k} precomputed on {device} for "
            f"{len(tout)} tokens in {t_teacher:.2f}s (top-1 agreement with tout: {teacher_top1_agree * 100:.2f}%)"
        )

    train_segs, val_segs = split_segments_by_request(seg_req_ids, args.val_fraction, args.seed)
    train_anchors = build_dspine_anchors(
        seg_offsets, train_segs, args.block_size, min_ctx=args.min_ctx, stride=args.anchor_stride
    )
    val_anchors = build_dspine_anchors(
        seg_offsets, val_segs, args.block_size, min_ctx=args.min_ctx, stride=max(1, args.val_stride)
    )
    if not train_anchors:
        raise ValueError("no training anchors built; lower --block-size or --min-ctx")

    torch.manual_seed(args.seed)
    mask_id = args.mask_token_id if args.mask_token_id is not None else target.default_mask_token_id
    inter = args.intermediate_size or target.intermediate_size

    model = DSpineDraftHead(
        hidden_size=target.hidden_size,
        intermediate_size=inter,
        vocab_size=target.vocab_size,
        tap_layers=tap_layers,
        num_layers=args.num_layers,
        block_size=args.block_size,
        code_size=args.code_size,
        rank=args.rank,
        mask_token_id=mask_id,
        rope_theta=target.rope_theta,
        sliding_window=args.sliding_window if args.sliding_window > 0 else None,
        num_target_layers=target.num_hidden_layers,
        dropout=args.dropout,
    ).to(device=device, dtype=torch.float32)

    if args.save_untrained:
        model.save_checkpoint(args.save_untrained, target)
        print(f"[draft_distill] saved untrained baseline checkpoint to {args.save_untrained}")

    if not args.no_target_init:
        model.init_from_target(embed_cpu)
        if args.freeze_codebook:
            model.codebook.requires_grad_(False)

    embed_d = embed_cpu.to(device)
    lm_d = lm_cpu.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # Evaluate untrained baseline on held-out anchors
    untrained_metrics: Dict[str, float] = {}
    if val_anchors:
        untrained_metrics = evaluate_dspine(
            model, val_anchors, taps_u16, tin, tout, pos, seg_offsets,
            teacher_idx, teacher_prob, embed_d, lm_d,
            args.ctx_window, args.block_size, mask_id, args.batch_size,
            args.temperature, device, mark_step, sync,
        )
        print(
            f"[draft_distill] untrained val: loss={untrained_metrics['val_loss']:.4f} "
            f"pos0_top1={untrained_metrics['val_pos0_top1'] * 100:.2f}% "
            f"expected_tok/l={untrained_metrics['val_expected_tok_per_launch']:.3f}"
        )

    # Master FP32 optimizer parameters for clean AdamW updates on BF16 HPU weights
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = max(1, len(train_anchors) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = np.random.default_rng(args.seed)
    n_pred = args.block_size - 1
    history: List[Dict[str, float]] = []
    total_train_pred_tokens = 0
    total_train_time = 0.0
    steady_train_pred_tokens = 0
    steady_train_time = 0.0

    best_score: Optional[float] = None
    best_epoch = 0
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Dict[str, float] = {}

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_anchors))
        epoch_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        epoch_steps = 0
        t_ep0 = time.perf_counter()

        for b_start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            batch_anchors = [train_anchors[i] for i in order[b_start : b_start + args.batch_size]]
            batch = pack_dspine_batch(
                batch_anchors, taps_u16, tin, tout, pos, seg_offsets,
                teacher_idx, teacher_prob, args.ctx_window, args.block_size, mask_id, device,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hf_par, hf_exact = model(
                    ctx_taps=batch["ctx_taps"],
                    ctx_pos=batch["ctx_pos"],
                    ctx_valid=batch["ctx_valid"],
                    blk_ids=batch["blk_ids"],
                    blk_pos=batch["blk_pos"],
                    embed_weight=embed_d,
                    gt_block_ids=batch["gt_block_ids"] if args.refine_weight > 0.0 else None,
                )
                logits_par = F.linear(hf_par.to(lm_d.dtype), lm_d)
                if use_soft_kl:
                    loss_par = topk_soft_kl_loss(
                        logits_par,
                        batch["teacher_idx"],
                        batch["teacher_prob"],
                        temperature=args.temperature,
                        ce_target=batch["target_toks"],
                        ce_weight=args.ce_weight,
                    )
                else:
                    loss_par = F.cross_entropy(
                        logits_par.float().reshape(-1, logits_par.shape[-1]),
                        batch["target_toks"].reshape(-1),
                    )

                if hf_exact is not None and args.refine_weight > 0.0:
                    logits_ex = F.linear(hf_exact.to(lm_d.dtype), lm_d)
                    if use_soft_kl:
                        loss_ex = topk_soft_kl_loss(
                            logits_ex,
                            batch["teacher_idx"],
                            batch["teacher_prob"],
                            temperature=args.temperature,
                            ce_target=batch["target_toks"],
                            ce_weight=args.ce_weight,
                        )
                    else:
                        loss_ex = F.cross_entropy(
                            logits_ex.float().reshape(-1, logits_ex.shape[-1]),
                            batch["target_toks"].reshape(-1),
                        )
                    loss = (1.0 - args.refine_weight) * loss_par + args.refine_weight * loss_ex
                else:
                    loss = loss_par

            loss.backward()
            mark_step()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss_acc = epoch_loss_acc + loss.detach().float()
            mark_step()

            step_toks = args.batch_size * n_pred
            total_train_pred_tokens += step_toks
            global_step += 1
            epoch_steps += 1
            if global_step == 1:
                sync()
                t_ep0 = time.perf_counter()

        sync()
        t_ep = time.perf_counter() - t_ep0
        epoch_loss = float(epoch_loss_acc.item())
        total_train_time += t_ep
        if epoch >= 2 or args.epochs == 1:
            steady_train_time += t_ep
            steady_train_pred_tokens += epoch_steps * args.batch_size * n_pred

        rec: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": epoch_loss / max(1, epoch_steps),
            "epoch_s": t_ep,
            "train_tok_per_s": (epoch_steps * args.batch_size * n_pred) / max(1e-6, t_ep),
            "lr": float(scheduler.get_last_lr()[0]),
        }
        if val_anchors:
            vm = evaluate_dspine(
                model, val_anchors, taps_u16, tin, tout, pos, seg_offsets,
                teacher_idx, teacher_prob, embed_d, lm_d,
                args.ctx_window, args.block_size, mask_id, args.batch_size,
                args.temperature, device, mark_step, sync,
            )
            rec.update(vm)
            print(
                f"[draft_distill] epoch {epoch}/{args.epochs}: train_loss={rec['train_loss']:.4f} "
                f"val_loss={vm['val_loss']:.4f} pos0_top1={vm['val_pos0_top1'] * 100:.2f}% "
                f"pos0_ex={vm['val_pos0_top1_exact'] * 100:.2f}% top16={vm['val_pos0_top16'] * 100:.2f}% "
                f"exp_tok/l={vm['val_expected_tok_per_launch']:.3f} ({rec['train_tok_per_s']:.0f} tok/s)"
            )
            if args.select_best != "last":
                score = (
                    -vm["val_loss"]
                    if args.select_best == "val_loss"
                    else vm["val_expected_tok_per_launch"]
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_epoch = epoch
                    best_val_metrics = dict(vm)
                    best_state_cpu = {
                        k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()
                    }
        else:
            print(
                f"[draft_distill] epoch {epoch}/{args.epochs}: train_loss={rec['train_loss']:.4f} "
                f"({rec['train_tok_per_s']:.0f} tok/s)"
            )
        history.append(rec)

    if best_state_cpu is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
        print(
            f"[draft_distill] restored best validation checkpoint from epoch {best_epoch} "
            f"(select={args.select_best}, val_loss={best_val_metrics.get('val_loss', 0.0):.4f}, "
            f"exp_tok/l={best_val_metrics.get('val_expected_tok_per_launch', 1.0):.3f})"
        )

    # Export BF16 DSpine checkpoint
    model.save_checkpoint(args.out, target)
    print(f"[draft_distill] exported DSpine BF16 checkpoint to {args.out}")

    # Optional fp8_143 calibration & cache export
    fp8_info: Optional[Dict[str, object]] = None
    if args.export_fp8:
        cal_anchors = val_anchors if val_anchors else train_anchors[: min(512, len(train_anchors))]
        tracker = ActSiteTracker()
        evaluate_dspine(
            model, cal_anchors, taps_u16, tin, tout, pos, seg_offsets,
            teacher_idx, teacher_prob, embed_d, lm_d,
            args.ctx_window, args.block_size, mask_id, args.batch_size,
            args.temperature, device, mark_step, sync, tracker=tracker,
        )
        act_scales = tracker.to_act_scales(margin=args.fp8_margin)
        lm_u16 = (
            lm_cpu.view(torch.uint16).numpy()
            if args.fp8_head
            else None
        )
        if not args.fp8_head:
            act_scales.pop(f"D{args.num_layers}_xin", None)
        fp8_info = export_dspine_fp8_cache(
            draft_dir=args.out,
            layer_weights_bf16=model.fp8_layer_matrices_bf16(),
            act_scales=act_scales,
            lm_head_bf16=lm_u16,
            eos_token_ids=target.eos_token_ids,
            draft_vocab=args.fp8_draft_vocab,
        )
        print(
            f"[draft_distill] exported Gaudi 2 fp8_143 cache to {fp8_info['fp8_dir']} "
            f"({len(fp8_info['matrices'])} matrices, {len(fp8_info['sites'])} act sites)"
        )

    sec_per_100k = (
        100_000.0 * steady_train_time / max(1, steady_train_pred_tokens)
        if steady_train_pred_tokens > 0
        else 0.0
    )
    summary = {
        "arch": "dspine",
        "device": str(device),
        "driver": driver_info,
        "target_model": args.model,
        "out_dir": args.out,
        "tap_layers": tap_layers,
        "num_layers": args.num_layers,
        "block_size": args.block_size,
        "intermediate_size": inter,
        "code_size": args.code_size,
        "rank": args.rank,
        "sliding_window": args.sliding_window,
        "num_parameters": n_params,
        "loss_mode": "soft-kl" if use_soft_kl else "ce",
        "top_k": args.top_k,
        "temperature": args.temperature,
        "ce_weight": args.ce_weight,
        "refine_weight": args.refine_weight,
        "train_anchors": len(train_anchors),
        "val_anchors": len(val_anchors),
        "target_head_load_s": t_load,
        "teacher_topk_precompute_s": t_teacher,
        "teacher_top1_agreement": teacher_top1_agree,
        "total_train_pred_tokens": total_train_pred_tokens,
        "total_train_time_s": total_train_time,
        "steady_sec_per_100k_tokens": sec_per_100k,
        "steady_tokens_per_s": steady_train_pred_tokens / max(1e-6, steady_train_time),
        "untrained_val": untrained_metrics,
        "best_epoch": best_epoch if best_epoch > 0 else args.epochs,
        "best_val": best_val_metrics if best_val_metrics else (history[-1] if history else {}),
        "final_val": history[-1] if history else {},
        "history": history,
        "fp8_export": fp8_info,
    }
    with open(os.path.join(args.out, "distill_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def train_mtp(args: argparse.Namespace) -> Dict[str, object]:
    driver_info = check_hpu_driver_env(args.no_comm_layer)
    device, mark_step, sync = setup_device(args.device, args.no_comm_layer)

    target = TargetModelSpec.from_dir(args.model)
    ds = load_prepared_dataset(args.dataset)
    if "last_hidden" not in ds:
        raise ValueError("--arch mtp requires `last_hidden` (L<last>_out) in prepared dataset")
    last_u16 = ds["last_hidden"]
    tout = ds["tout"]
    pos = ds["pos"]
    seg_offsets = ds["seg_offsets"]
    seg_req_ids = ds["seg_request_ids"]

    embed_cpu, norm_cpu, lm_cpu = load_frozen_target_head(target)
    use_soft_kl = args.loss in ("auto", "soft-kl")

    teacher_idx: Optional[np.ndarray] = None
    teacher_prob: Optional[np.ndarray] = None
    teacher_top1_agree = 0.0
    t_teacher = 0.0
    if use_soft_kl:
        t0 = time.perf_counter()
        teacher_idx, teacher_prob, teacher_top1_agree = precompute_teacher_topk(
            last_hidden_u16=last_u16,
            tout=tout,
            norm_w=norm_cpu,
            lm_head=lm_cpu,
            top_k=args.top_k,
            temperature=args.temperature,
            device=device,
            mark_step=mark_step,
            sync=sync,
            chunk_size=args.teacher_chunk,
            eps=target.rms_norm_eps,
        )
        t_teacher = time.perf_counter() - t0

    train_segs, val_segs = split_segments_by_request(seg_req_ids, args.val_fraction, args.seed)
    seq_len = args.mtp_seq_len
    train_wins = build_mtp_windows(seg_offsets, train_segs, seq_len)
    val_wins = build_mtp_windows(seg_offsets, val_segs, seq_len)
    if not train_wins:
        raise ValueError("no MTP training windows built")

    torch.manual_seed(args.seed)
    model = MtpDraftHead(target, intermediate_size=args.intermediate_size).to(
        device=device, dtype=torch.float32
    )
    embed_d = embed_cpu.to(device)
    lm_d = lm_cpu.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    rng = np.random.default_rng(args.seed)
    history: List[Dict[str, float]] = []
    total_toks = 0
    total_time = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_wins))
        ep_loss = 0.0
        ep_steps = 0
        t0 = time.perf_counter()
        for start in range(0, len(order), args.batch_size):
            idxs = list(order[start : start + args.batch_size])
            if len(idxs) < args.batch_size and device.type == "hpu":
                idxs = idxs + [idxs[-1]] * (args.batch_size - len(idxs))
            chunk = [train_wins[i] for i in idxs]
            batch = pack_mtp_batch(
                chunk, last_u16, tout, pos, seg_offsets, teacher_idx, teacher_prob, seq_len, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hf = model(batch["next_ids"], batch["h_in"], batch["pos"], embed_d)
                logits = F.linear(hf.to(lm_d.dtype), lm_d)
                mask = batch["valid"]
                if use_soft_kl:
                    loss = topk_soft_kl_loss(
                        logits[mask],
                        batch["teacher_idx"][mask],
                        batch["teacher_prob"][mask],
                        temperature=args.temperature,
                        ce_target=batch["target_toks"][mask],
                        ce_weight=args.ce_weight,
                    )
                else:
                    loss = F.cross_entropy(
                        logits[mask].float(), batch["target_toks"][mask]
                    )
            loss.backward()
            mark_step()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            mark_step()
            ep_loss += float(loss.item())
            ep_steps += 1
            total_toks += int(mask.sum().item())
        sync()
        dt = time.perf_counter() - t0
        total_time += dt
        rec = {"epoch": float(epoch), "train_loss": ep_loss / max(1, ep_steps), "epoch_s": dt}
        history.append(rec)
        print(f"[draft_distill] mtp epoch {epoch}/{args.epochs}: train_loss={rec['train_loss']:.4f} ({dt:.2f}s)")

    model.save_checkpoint(args.out, target, create_overlay=args.mtp_overlay)
    summary = {
        "arch": "mtp",
        "device": str(device),
        "driver": driver_info,
        "target_model": args.model,
        "out_dir": args.out,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "teacher_topk_precompute_s": t_teacher,
        "teacher_top1_agreement": teacher_top1_agree,
        "total_train_tokens": total_toks,
        "total_train_time_s": total_time,
        "sec_per_100k_tokens": 100_000.0 * total_time / max(1, total_toks),
        "history": history,
    }
    with open(os.path.join(args.out, "distill_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="On-HPU top-K soft-KL draft-head self-distillation from Gaudium --tap-capture hidden states."
    )
    ap.add_argument("--model", required=True, help="Target model directory (for config.json, embed_tokens, norm, lm_head)")
    ap.add_argument("--dataset", default=None, help="Prepared .npz dataset from data.py")
    ap.add_argument("--captures", nargs="+", default=None, help="Raw capture dirs / taps.bin (auto-prepares if --dataset omitted)")
    ap.add_argument("--tap-layers", default=None, help="Comma-separated tap layer IDs (used with --captures)")
    ap.add_argument("--last-layer", type=int, default=None, help="Final layer ID for soft-KL teacher logits (used with --captures)")
    ap.add_argument("--verify-log", action="append", default=[], help="Optional verify JSONL log(s) when reading --captures directly")
    ap.add_argument("--out", required=True, help="Output drafter checkpoint directory")
    ap.add_argument("--save-untrained", default=None, help="Optional directory to save the untrained init checkpoint for baseline comparison")
    ap.add_argument("--arch", choices=["dspine", "mtp"], default="dspine", help="Draft head architecture (default: dspine)")
    ap.add_argument("--device", default="hpu", choices=["hpu", "cpu"], help="Execution device (default: hpu)")
    ap.add_argument("--no-comm-layer", action="store_true", help="Set ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false for single-card HPU without uverbs")
    ap.add_argument("--loss", choices=["auto", "soft-kl", "ce"], default="auto", help="Distillation loss (default: auto -> soft-kl if last_hidden present)")
    ap.add_argument("--top-k", type=int, default=64, help="Top-K teacher logits for soft-KL (default: 64)")
    ap.add_argument("--temperature", type=float, default=1.0, help="Soft-KL temperature (default: 1.0)")
    ap.add_argument("--ce-weight", type=float, default=0.1, help="Hard CE blend weight alongside soft-KL (default: 0.1)")
    ap.add_argument("--refine-weight", type=float, default=0.5, help="Weight on exact-sender last-write refinement loss in DSpine (default: 0.5)")
    ap.add_argument("--num-layers", type=int, default=1, help="Number of draft transformer layers (default: 1)")
    ap.add_argument("--block-size", type=int, default=6, help="DSpine block size = 1 anchor + (block-1) drafts (default: 6)")
    ap.add_argument("--intermediate-size", type=int, default=None, help="Draft MLP intermediate size (default: target intermediate_size)")
    ap.add_argument("--code-size", type=int, default=128, help="DSpine bridge code_size, multiple of 128 (default: 128)")
    ap.add_argument("--rank", type=int, default=128, help="DSpine bridge rank, multiple of 128 <= 512 (default: 128)")
    ap.add_argument("--sliding-window", type=int, default=2048, help="DSpine sliding window (0 = unbounded, default: 2048)")
    ap.add_argument("--mask-token-id", type=int, default=None, help="Mask token ID for DSpine block rows")
    ap.add_argument("--ctx-window", type=int, default=64, help="Context tap window length per training block (default: 64)")
    ap.add_argument("--min-ctx", type=int, default=4, help="Minimum context tokens before an anchor (default: 4)")
    ap.add_argument("--anchor-stride", type=int, default=1, help="Stride between training anchors (default: 1)")
    ap.add_argument("--val-stride", type=int, default=2, help="Stride between validation anchors (default: 2)")
    ap.add_argument("--mtp-seq-len", type=int, default=64, help="Sequence window length for MTP training (default: 64)")
    ap.add_argument("--mtp-overlay", action="store_true", help="Create symlink overlay directory for loading MTP head with Gaudium")
    ap.add_argument("--epochs", type=int, default=8, help="Training epochs (default: 8)")
    ap.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    ap.add_argument("--teacher-chunk", type=int, default=256, help="Mini-batch size for on-HPU teacher top-K precomputation (default: 256)")
    ap.add_argument("--lr", type=float, default=3e-4, help="Peak AdamW learning rate (default: 3e-4)")
    ap.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay (default: 0.05)")
    ap.add_argument("--dropout", type=float, default=0.1, help="Residual dropout during draft training (default: 0.1)")
    ap.add_argument("--freeze-codebook", action="store_true", help="Keep embedding-projected codebook frozen to prevent vocab overfitting on small captures")
    ap.add_argument("--no-target-init", action="store_true", help="Disable identity tap-fusion + embedding-projected codebook init")
    ap.add_argument("--select-best", choices=["val_accept", "val_loss", "last"], default="val_loss", help="Checkpoint selection criterion across epochs (default: val_loss)")
    ap.add_argument("--warmup-steps", type=int, default=50, help="Linear LR warmup steps (default: 50)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 norm clip (default: 1.0)")
    ap.add_argument("--val-fraction", type=float, default=0.1, help="Held-out request fraction (default: 0.1)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    ap.add_argument("--export-fp8", action="store_true", help="Calibrate and export Gaudi 2 fp8_143 cache (<out>-gaudium-pc/)")
    ap.add_argument("--fp8-head", action="store_true", help="Also export ds_W_lmd_f8 + D{nl}_xin activation scale for FP8 draft readout")
    ap.add_argument("--fp8-draft-vocab", type=int, default=0, help="Draft vocab size for ds_W_lmd_f8 (0 = full vocab, default: 0)")
    ap.add_argument("--fp8-margin", type=float, default=DEFAULT_ACT_MARGIN, help="Safety margin for FP8 activation scale k (default: 1.25)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _preparse_driver_env(raw_argv)
    ap = build_argparser()
    args = ap.parse_args(raw_argv)

    if args.dataset is None:
        if not args.captures or not args.tap_layers:
            ap.error("provide either --dataset <prepared.npz> or (--captures ... --tap-layers ...)")
        target = TargetModelSpec.from_dir(args.model)
        tap_layers = [int(x.strip()) for x in args.tap_layers.split(",") if x.strip()]
        vf = VerifyFilter.from_jsonl(args.verify_log) if args.verify_log else None
        segs, hid, stats = read_and_filter_captures(
            args.captures,
            tap_layers=tap_layers,
            last_layer=args.last_layer,
            vocab_size=target.vocab_size,
            min_segment_len=max(args.min_ctx + args.block_size, 8),
            verify_filter=vf,
        )
        os.makedirs(args.out, exist_ok=True)
        prep_path = os.path.join(args.out, "prepared_taps.npz")
        save_prepared_dataset(prep_path, segs, hid, tap_layers, args.last_layer, stats)
        args.dataset = prep_path

    if args.arch == "dspine":
        train_dspine(args)
    else:
        train_mtp(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
