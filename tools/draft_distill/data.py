#!/usr/bin/env python3
"""Prepare clean training trajectories from Gaudium `--tap-capture` (`taps.bin`) captures
and optional on-policy verify logs.

Reads one or more `GDMTAPS1` binary capture files (`taps.bin` / `taps-*.bin`), optionally
cross-checks or filters against on-policy verify trajectory JSONL logs, drops padded /
empty rows, non-finite BF16 activations (NaN/Inf), and out-of-range token IDs, and splits
surviving rows into contiguous token-aligned segments where:
  - `pos[i + 1] == pos[i] + 1`
  - `tin[i + 1] == tout[i]`

Outputs a compact `.npz` dataset (keeping tapped hidden states as raw little-endian BF16
`uint16` bit patterns to preserve exact Gaudi 2 activations) plus a JSON manifest. The per-row
`logprob` column carries the GDMTAPS1 unmasked selected-token log-probability `ln p(tout)`
(greedy `T = 1` whole-row softmax or sampled `1 / T` support-truncated softmax, before any
request bias, penalties, or grammar; `NaN` when unrecorded or picked after a request mask).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MAGIC = b"GDMTAPS1"
# BF16 exponent mask (bits 14..7 all 1s => NaN or Inf)
BF16_EXP_MASK = 0x7F80


def bf16_bits_all_finite(u16: np.ndarray) -> np.ndarray:
    """Return boolean mask along axis 0: True iff every BF16 element in the row is finite."""
    nonfinite = (u16 & BF16_EXP_MASK) == BF16_EXP_MASK
    if nonfinite.ndim == 1:
        return ~nonfinite
    return ~np.any(nonfinite, axis=tuple(range(1, nonfinite.ndim)))


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian uint16 BF16 bit patterns to float32."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 array to uint16 BF16 bit patterns."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, out)


@dataclass
class FilterStats:
    files_read: int = 0
    requests_seen: int = 0
    steps_seen: int = 0
    steps_padded_or_empty: int = 0
    steps_missing_tensor: int = 0
    rows_raw: int = 0
    rows_dropped_verify_filter: int = 0
    rows_dropped_nonfinite: int = 0
    rows_dropped_bad_token: int = 0
    rows_kept: int = 0
    discontinuities: int = 0
    segments_kept: int = 0
    segments_dropped_too_short: int = 0
    truncated_tail_bytes: int = 0
    unfinished_requests: int = 0
    legacy_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "files_read": self.files_read,
            "requests_seen": self.requests_seen,
            "steps_seen": self.steps_seen,
            "steps_padded_or_empty": self.steps_padded_or_empty,
            "steps_missing_tensor": self.steps_missing_tensor,
            "rows_raw": self.rows_raw,
            "rows_dropped_verify_filter": self.rows_dropped_verify_filter,
            "rows_dropped_nonfinite": self.rows_dropped_nonfinite,
            "rows_dropped_bad_token": self.rows_dropped_bad_token,
            "rows_kept": self.rows_kept,
            "discontinuities": self.discontinuities,
            "segments_kept": self.segments_kept,
            "segments_dropped_too_short": self.segments_dropped_too_short,
            "truncated_tail_bytes": self.truncated_tail_bytes,
            "unfinished_requests": self.unfinished_requests,
        }
        if self.legacy_files:
            out["legacy_files"] = list(self.legacy_files)
            out["completeness_note"] = (
                "old GDMTAPS1 files without tag-3 end records cannot be checked for completeness"
            )
        return out


@dataclass
class TapHeader:
    hidden: int
    nkv: int
    gq: int
    dh: int
    elem: int
    tensors: List[Tuple[str, int, int]]  # (name, kind, layer)


@dataclass
class Segment:
    request_id: int
    taps: np.ndarray  # [L, num_taps, hidden] uint16 BF16
    last_hidden: Optional[np.ndarray]  # [L, hidden] uint16 BF16
    tin: np.ndarray  # [L] int32
    tout: np.ndarray  # [L] int32
    pos: np.ndarray  # [L] int64
    # [L] float32: GDMTAPS1 unmasked ln p(tout) (NaN if unrecorded or request-masked)
    logprob: np.ndarray


@dataclass
class VerifyFilter:
    """Optional filter built from on-policy verify JSONL logs.

    Each JSONL record may carry:
      - `request_index` (int, optional)
      - `accepted_tokens` or `tokens` (list[int]): accepted token sequence for that request
      - `skip` / `rejected` (bool, optional): drop this request
      - `min_logprob` (float, optional): per-row minimum logprob filter
    """

    accepted_by_req: Dict[int, List[int]] = field(default_factory=dict)
    skipped_reqs: set = field(default_factory=set)

    @classmethod
    def from_jsonl(cls, paths: Sequence[str]) -> "VerifyFilter":
        vf = cls()
        auto_idx = 0
        for p in paths:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    req_idx = int(obj.get("request_index", auto_idx))
                    auto_idx = max(auto_idx, req_idx + 1)
                    if obj.get("skip") or obj.get("rejected"):
                        vf.skipped_reqs.add(req_idx)
                        continue
                    toks = obj.get("accepted_tokens")
                    if toks is None:
                        toks = obj.get("tokens")
                    if isinstance(toks, list):
                        vf.accepted_by_req[req_idx] = [int(t) for t in toks]
        return vf


def resolve_capture_files(paths: Sequence[str]) -> List[str]:
    """Expand directories and globs into sorted list of `taps*.bin` files."""
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            cand = sorted(glob.glob(os.path.join(p, "taps*.bin")))
            out.extend(cand)
        elif os.path.isfile(p):
            out.append(p)
        else:
            matches = sorted(glob.glob(p))
            out.extend(m for m in matches if os.path.isfile(m))
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for f in out:
        ap = os.path.abspath(f)
        if ap not in seen:
            seen.add(ap)
            uniq.append(f)
    return uniq


def parse_tap_header(buf: memoryview) -> Tuple[TapHeader, int]:
    if len(buf) < 32 or bytes(buf[:8]) != MAGIC:
        raise ValueError("not a GDMTAPS1 tap capture file")
    hidden, nkv, gq, dh, elem, n_tensors = struct.unpack_from("<6I", buf, 8)
    at = 32
    tensors: List[Tuple[str, int, int]] = []
    for _ in range(n_tensors):
        if at + 4 > len(buf):
            raise ValueError("truncated tensor header")
        (ln,) = struct.unpack_from("<I", buf, at)
        if at + 12 + ln > len(buf):
            raise ValueError("truncated tensor metadata")
        name = bytes(buf[at + 4 : at + 4 + ln]).decode("utf-8")
        kind, layer = struct.unpack_from("<2I", buf, at + 4 + ln)
        tensors.append((name, kind, layer))
        at += 12 + ln
    return TapHeader(hidden=hidden, nkv=nkv, gq=gq, dh=dh, elem=elem, tensors=tensors), at


def read_and_filter_captures(
    capture_paths: Sequence[str],
    tap_layers: Sequence[int],
    last_layer: Optional[int] = None,
    vocab_size: Optional[int] = None,
    min_segment_len: int = 8,
    verify_filter: Optional[VerifyFilter] = None,
    require_contiguous_tokens: bool = True,
    allow_legacy: bool = False,
) -> Tuple[List[Segment], int, FilterStats]:
    """Read `taps*.bin` captures and return clean contiguous finite segments.

    Returns `(segments, hidden_size, stats)`.
    """
    files = resolve_capture_files(capture_paths)
    if not files:
        raise FileNotFoundError(f"no tap capture files found in {list(capture_paths)}")

    want_tap_names = [f"L{l}_out" for l in tap_layers]
    want_last_name = f"L{last_layer}_out" if last_layer is not None else None
    required_names = list(want_tap_names)
    if want_last_name is not None and want_last_name not in required_names:
        required_names.append(want_last_name)

    stats = FilterStats()
    segments: List[Segment] = []
    hidden_size: Optional[int] = None
    global_req_id = 0

    row_dtype = np.dtype([("tin", "<i4"), ("tout", "<i4"), ("lp", "<f4")])

    def flush_segment(
        req_id: int,
        buf_taps: List[np.ndarray],
        buf_last: List[np.ndarray],
        buf_tin: List[int],
        buf_tout: List[int],
        buf_pos: List[int],
        buf_lp: List[float],
    ) -> None:
        if not buf_tin:
            return
        if len(buf_tin) < min_segment_len:
            stats.segments_dropped_too_short += 1
            return
        taps_arr = np.stack(buf_taps, axis=0)  # [L, M, H]
        last_arr = np.stack(buf_last, axis=0) if want_last_name is not None else None
        segments.append(
            Segment(
                request_id=req_id,
                taps=taps_arr,
                last_hidden=last_arr,
                tin=np.asarray(buf_tin, dtype=np.int32),
                tout=np.asarray(buf_tout, dtype=np.int32),
                pos=np.asarray(buf_pos, dtype=np.int64),
                logprob=np.asarray(buf_lp, dtype=np.float32),
            )
        )
        stats.segments_kept += 1
        stats.rows_kept += len(buf_tin)

    for path in files:
        with open(path, "rb") as fh:
            raw_bytes = fh.read()
        mv = memoryview(raw_bytes)
        hdr, at = parse_tap_header(mv)
        stats.files_read += 1

        if hidden_size is None:
            hidden_size = hdr.hidden
        elif hidden_size != hdr.hidden:
            raise ValueError(
                f"hidden size mismatch in {path}: got {hdr.hidden}, expected {hidden_size}"
            )

        present_hidden = {name for name, kind, _ in hdr.tensors if kind == 0}
        missing = [n for n in required_names if n not in present_hidden]
        if missing:
            raise ValueError(
                f"{path} is missing required hidden tap tensors {missing}; "
                f"available hidden tensors: {sorted(present_hidden)}"
            )

        cur_req_id: Optional[int] = None
        cur_req_step_tok_cursor = 0
        ended_in_file = 0
        unfinished_in_file: List[int] = []
        file_truncated_bytes = 0
        buf_taps: List[np.ndarray] = []
        buf_last: List[np.ndarray] = []
        buf_tin: List[int] = []
        buf_tout: List[int] = []
        buf_pos: List[int] = []
        buf_lp: List[float] = []

        def reset_buf() -> None:
            nonlocal buf_taps, buf_last, buf_tin, buf_tout, buf_pos, buf_lp
            if cur_req_id is not None:
                flush_segment(
                    cur_req_id, buf_taps, buf_last, buf_tin, buf_tout, buf_pos, buf_lp
                )
            buf_taps, buf_last, buf_tin, buf_tout, buf_pos, buf_lp = [], [], [], [], [], []

        total_len = len(mv)
        while at < total_len:
            if at + 4 > total_len:
                file_truncated_bytes = total_len - at
                break
            (tag,) = struct.unpack_from("<I", mv, at)
            at += 4
            if tag == 1:
                if at + 4 > total_len:
                    file_truncated_bytes = total_len - (at - 4)
                    break
                (prompt_len,) = struct.unpack_from("<I", mv, at)
                need = 4 + 4 * prompt_len
                if at + need > total_len:
                    file_truncated_bytes = total_len - (at - 4)
                    break
                at += need
                if cur_req_id is not None:
                    unfinished_in_file.append(cur_req_id)
                reset_buf()
                cur_req_id = global_req_id
                global_req_id += 1
                cur_req_step_tok_cursor = 0
                stats.requests_seen += 1
            elif tag == 2:
                if at + 24 > total_len:
                    file_truncated_bytes = total_len - (at - 4)
                    break
                _path_flag, _parity, trows, nacc = struct.unpack_from("<4I", mv, at)
                (cursor,) = struct.unpack_from("<Q", mv, at + 16)
                at += 24
                rows_bytes = 12 * nacc
                if at + rows_bytes > total_len:
                    file_truncated_bytes = total_len - (at - 28)
                    break
                rows_meta = np.frombuffer(mv, dtype=row_dtype, count=nacc, offset=at)
                at += rows_bytes

                tensor_arrays: Dict[str, np.ndarray] = {}
                truncated = False
                for name, kind, _layer in hdr.tensors:
                    if at + 4 > total_len:
                        file_truncated_bytes = total_len - at
                        truncated = True
                        break
                    (nb,) = struct.unpack_from("<I", mv, at)
                    at += 4
                    if at + nb > total_len:
                        file_truncated_bytes = total_len - (at - 4)
                        truncated = True
                        break
                    if kind == 0 and nb > 0 and name in required_names:
                        expected_bytes = nacc * hdr.hidden * 2
                        if nb == expected_bytes:
                            tensor_arrays[name] = np.frombuffer(
                                mv, dtype="<u2", count=nacc * hdr.hidden, offset=at
                            ).reshape(nacc, hdr.hidden)
                    at += nb
                if truncated:
                    break

                stats.steps_seen += 1
                if cur_req_id is None:
                    cur_req_id = global_req_id
                    global_req_id += 1
                    stats.requests_seen += 1

                # Filter padded / empty decode steps
                if nacc == 0 or trows == 0:
                    stats.steps_padded_or_empty += 1
                    reset_buf()
                    continue

                if any(name not in tensor_arrays for name in required_names):
                    stats.steps_missing_tensor += 1
                    reset_buf()
                    continue

                stats.rows_raw += nacc

                # Optional verify-log request skip
                if verify_filter is not None and cur_req_id in verify_filter.skipped_reqs:
                    stats.rows_dropped_verify_filter += nacc
                    reset_buf()
                    continue

                # Finite check across all required hidden tap tensors
                finite_mask = np.ones(nacc, dtype=bool)
                for name in required_names:
                    finite_mask &= bf16_bits_all_finite(tensor_arrays[name])

                expected_verify_toks = (
                    verify_filter.accepted_by_req.get(cur_req_id)
                    if verify_filter is not None
                    else None
                )

                for i in range(nacc):
                    tin_i = int(rows_meta["tin"][i])
                    tout_i = int(rows_meta["tout"][i])
                    lp_i = float(rows_meta["lp"][i])
                    pos_i = int(cursor) + i

                    if expected_verify_toks is not None:
                        if (
                            cur_req_step_tok_cursor >= len(expected_verify_toks)
                            or expected_verify_toks[cur_req_step_tok_cursor] != tout_i
                        ):
                            stats.rows_dropped_verify_filter += 1
                            cur_req_step_tok_cursor += 1
                            reset_buf()
                            continue
                        cur_req_step_tok_cursor += 1

                    if not finite_mask[i]:
                        stats.rows_dropped_nonfinite += 1
                        reset_buf()
                        continue

                    if tin_i < 0 or tout_i < 0 or (
                        vocab_size is not None and (tin_i >= vocab_size or tout_i >= vocab_size)
                    ):
                        stats.rows_dropped_bad_token += 1
                        reset_buf()
                        continue

                    # Check continuity against previous row in segment
                    if buf_pos:
                        pos_ok = pos_i == buf_pos[-1] + 1
                        tok_ok = (not require_contiguous_tokens) or (tin_i == buf_tout[-1])
                        if not (pos_ok and tok_ok):
                            stats.discontinuities += 1
                            reset_buf()

                    tap_row = np.stack(
                        [tensor_arrays[name][i] for name in want_tap_names], axis=0
                    ).copy()
                    buf_taps.append(tap_row)
                    if want_last_name is not None:
                        buf_last.append(tensor_arrays[want_last_name][i].copy())
                    buf_tin.append(tin_i)
                    buf_tout.append(tout_i)
                    buf_pos.append(pos_i)
                    buf_lp.append(lp_i)
            elif tag == 3:
                if at + 4 > total_len:
                    file_truncated_bytes = total_len - (at - 4)
                    break
                (nd,) = struct.unpack_from("<I", mv, at)
                at += 4
                truncated = False
                for _ in range(nd):
                    if at + 12 > total_len:
                        file_truncated_bytes = total_len - at
                        truncated = True
                        break
                    _layer, npos, elem = struct.unpack_from("<3I", mv, at)
                    nb = npos * hdr.nkv * hdr.dh * elem
                    if at + 12 + nb > total_len:
                        file_truncated_bytes = total_len - at
                        truncated = True
                        break
                    at += 12 + nb
                if truncated:
                    break
                reset_buf()
                cur_req_id = None
                ended_in_file += 1
            else:
                raise ValueError(f"unknown GDMTAPS1 record tag {tag} in {path} at byte {at - 4}")

        if file_truncated_bytes > 0:
            stats.truncated_tail_bytes += file_truncated_bytes
            raise ValueError(
                f"truncated GDMTAPS1 capture {path}: {file_truncated_bytes} trailing bytes"
            )
        if cur_req_id is not None:
            unfinished_in_file.append(cur_req_id)
        if unfinished_in_file:
            if ended_in_file > 0:
                raise ValueError(
                    f"cut GDMTAPS1 capture {path}: request(s) {unfinished_in_file} "
                    "not finished (missing tag-3 end record)"
                )
            if not allow_legacy:
                raise ValueError(
                    f"cut or old GDMTAPS1 capture {path}: request(s) {unfinished_in_file} "
                    "not finished (missing tag-3 end record); pass allow_legacy=True / "
                    "--allow-legacy-taps to read an old file, which cannot be checked for completeness"
                )
            stats.unfinished_requests += len(unfinished_in_file)
            stats.legacy_files.append(str(path))
            warnings.warn(
                f"{path}: old GDMTAPS1 file without tag-3 end records cannot be checked for completeness "
                f"({len(unfinished_in_file)} unfinished request(s))",
                UserWarning,
                stacklevel=2,
            )

        reset_buf()

    assert hidden_size is not None
    return segments, hidden_size, stats


def save_prepared_dataset(
    out_path: str,
    segments: Sequence[Segment],
    hidden_size: int,
    tap_layers: Sequence[int],
    last_layer: Optional[int],
    stats: FilterStats,
) -> Dict[str, object]:
    """Write segments into a compact `.npz` file + sidecar `.json` manifest."""
    if not segments:
        raise ValueError("no clean segments survived filtering; cannot write empty dataset")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    taps = np.concatenate([s.taps for s in segments], axis=0)
    tin = np.concatenate([s.tin for s in segments], axis=0)
    tout = np.concatenate([s.tout for s in segments], axis=0)
    pos = np.concatenate([s.pos for s in segments], axis=0)
    logprob = np.concatenate([s.logprob for s in segments], axis=0)
    offsets = np.zeros(len(segments) + 1, dtype=np.int64)
    req_ids = np.zeros(len(segments), dtype=np.int64)
    for idx, seg in enumerate(segments):
        offsets[idx + 1] = offsets[idx] + len(seg.tin)
        req_ids[idx] = seg.request_id

    arrays: Dict[str, np.ndarray] = {
        "taps": taps,
        "tin": tin,
        "tout": tout,
        "pos": pos,
        "logprob": logprob,
        "seg_offsets": offsets,
        "seg_request_ids": req_ids,
        "tap_layers": np.asarray(tap_layers, dtype=np.int32),
    }
    has_last = last_layer is not None and all(s.last_hidden is not None for s in segments)
    if has_last:
        arrays["last_hidden"] = np.concatenate([s.last_hidden for s in segments], axis=0)
        arrays["last_layer"] = np.asarray([last_layer], dtype=np.int32)

    np.savez(out_path, **arrays)
    manifest = {
        "format": "gaudium-draft-distill-v1",
        "hidden_size": int(hidden_size),
        "tap_layers": [int(l) for l in tap_layers],
        "last_layer": int(last_layer) if has_last and last_layer is not None else None,
        "num_segments": len(segments),
        "num_tokens": int(offsets[-1]),
        "stats": stats.to_dict(),
    }
    manifest_path = os.path.splitext(out_path)[0] + ".json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_prepared_dataset(npz_path: str) -> Dict[str, np.ndarray]:
    """Load a prepared `.npz` dataset into a plain dictionary of numpy arrays."""
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}


def split_segments_by_request(
    seg_request_ids: np.ndarray,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split segment indices into (train_seg_ids, val_seg_ids) grouped by request_id.

    Ensures tokens from the same request never leak across train and validation splits.
    """
    unique_reqs = sorted(set(int(r) for r in seg_request_ids))
    if len(unique_reqs) <= 1 or val_fraction <= 0.0:
        return list(range(len(seg_request_ids))), []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_reqs)
    n_val = max(1, int(round(len(unique_reqs) * val_fraction)))
    n_val = min(n_val, len(unique_reqs) - 1)
    val_reqs = set(int(r) for r in perm[:n_val])
    train_idx = [i for i, r in enumerate(seg_request_ids) if int(r) not in val_reqs]
    val_idx = [i for i, r in enumerate(seg_request_ids) if int(r) in val_reqs]
    return train_idx, val_idx


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Prepare clean training segments from Gaudium --tap-capture (taps.bin) files."
    )
    ap.add_argument(
        "captures",
        nargs="+",
        help="Capture directories or taps*.bin file paths",
    )
    ap.add_argument(
        "--tap-layers",
        required=True,
        help="Comma-separated target layer indices to keep as drafter taps (e.g. 3,19,35)",
    )
    ap.add_argument(
        "--last-layer",
        type=int,
        default=None,
        help="Final target layer index (L<last>_out) for soft-KL teacher logits",
    )
    ap.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Target vocabulary size for token ID range validation",
    )
    ap.add_argument(
        "--verify-log",
        action="append",
        default=[],
        help="Optional on-policy verify trajectory JSONL file(s) to cross-check accepted tokens",
    )
    ap.add_argument(
        "--min-segment-len",
        type=int,
        default=8,
        help="Minimum contiguous rows required to keep a segment (default: 8)",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output .npz dataset path (writes sidecar .json manifest alongside)",
    )
    ap.add_argument(
        "--allow-legacy-taps",
        action="store_true",
        help="Read old GDMTAPS1 files that have no tag-3 end records (their completeness cannot be checked)",
    )
    args = ap.parse_args(argv)

    tap_layers = [int(x.strip()) for x in args.tap_layers.split(",") if x.strip()]
    if not tap_layers:
        ap.error("--tap-layers must name at least one layer")

    vf = VerifyFilter.from_jsonl(args.verify_log) if args.verify_log else None
    segments, hidden, stats = read_and_filter_captures(
        args.captures,
        tap_layers=tap_layers,
        last_layer=args.last_layer,
        vocab_size=args.vocab_size,
        min_segment_len=args.min_segment_len,
        verify_filter=vf,
        allow_legacy=args.allow_legacy_taps,
    )
    if stats.legacy_files:
        print(
            f"[draft_distill] warning: read {len(stats.legacy_files)} old GDMTAPS1 file(s) "
            "without tag-3 end records; old files cannot be checked for completeness",
            file=sys.stderr,
        )
    manifest = save_prepared_dataset(
        args.out,
        segments=segments,
        hidden_size=hidden,
        tap_layers=tap_layers,
        last_layer=args.last_layer,
        stats=stats,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
