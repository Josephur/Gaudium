#!/usr/bin/env python3
"""Gaudi 2 `fp8_143` (E4M3, bias 7, max finite 240.0) quantization and Gaudium DSpine FP8 export.

Matches `gaudium/base/src/fp8.rs` and `gaudium/src/engine/shared/drafts/dspine.rs` byte-for-byte:
  - Gaudi 2 `fp8_143`: sign(1) | exp(4, bias 7) | mant(3), max finite = 240.0 (0x77 / 0xF7),
    exp=15 mant=7 = NaN (0x7F / 0xFF), round-to-nearest-even, saturation >= 248.0 -> 240.0.
  - Per-output-channel symmetric power-of-two weight scales: `scale[r] = 2^ceil(log2(amax / 240))`.
  - Activation scale table `act_scales_ds.txt`: `<site> <k> <amax> <rms>`, where
    `k = floor(log2(240.0 / (amax * margin)))` (`cs = 2^k`, `sa = 2^-k`).
  - Disk cache files `<name>-<sha256[:16]>.w8` and `.scale` in `<draft_dir>-gaudium-pc/`,
    keyed by `DSpine::fp8_quantise`'s sampled SHA-256 hash (`gaudium-dspine-fp8-v1`).
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

FP8_MAX: float = 240.0
FP8_SAT_THRESHOLD: float = 248.0
DEFAULT_ACT_MARGIN: float = 1.25
DV_TAIL: int = 128


def pow2_ceil(s: float) -> float:
    return math.ldexp(1.0, int(math.ceil(math.log2(s))))


def f32_to_e4m3_scalar(f: float) -> int:
    """Exact scalar Gaudi 2 `fp8_143` round-to-nearest-even encoder (matches `fp8.rs`)."""
    sign = 0x80 if math.copysign(1.0, f) < 0.0 else 0x00
    a = abs(f)
    if math.isnan(a):
        return 0x7F | sign
    if a >= FP8_SAT_THRESHOLD:
        return 0x77 | sign
    min_normal = math.ldexp(1.0, -6)  # 2^-6
    if a < min_normal:
        # Round ties to even at 2^-9 step
        scaled = a * 512.0
        lo = math.floor(scaled)
        rem = scaled - lo
        if rem > 0.5 or (rem == 0.5 and (lo & 1) == 1):
            m = lo + 1
        else:
            m = lo
        if m >= 8:
            return sign | (1 << 3)
        return sign | int(m)
    bits = struct.unpack("<I", struct.pack("<f", a))[0]
    e = ((bits >> 23) & 0xFF) - 127
    frac = (bits & 0x007F_FFFF) / 8_388_608.0
    scaled = frac * 8.0
    lo = math.floor(scaled)
    rem = scaled - lo
    if rem > 0.5 or (rem == 0.5 and (lo & 1) == 1):
        mant = lo + 1
    else:
        mant = lo
    if mant == 8:
        mant = 0
        e += 1
    be = e + 7
    if be > 15 or (be == 15 and mant > 6):
        return 0x77 | sign
    return sign | (be << 3) | int(mant)


def e4m3_to_f32_scalar(v: int) -> float:
    """Exact scalar Gaudi 2 `fp8_143` decoder (matches `fp8.rs`)."""
    s = -1.0 if (v & 0x80) else 1.0
    be = (v >> 3) & 0x0F
    mant = float(v & 0x07)
    if be == 0:
        return s * mant * (1.0 / 512.0)
    if be == 15 and (v & 0x07) == 7:
        return float("nan")
    return s * (1.0 + mant / 8.0) * math.ldexp(1.0, be - 7)


def f32_to_e4m3_array(x: np.ndarray) -> np.ndarray:
    """Vectorized exact Gaudi 2 `fp8_143` encoder (matches `f32_to_e4m3` in `fp8.rs`)."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    sign = ((u >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    a = np.abs(f)
    is_nan = np.isnan(a)
    is_sat = a >= np.float32(FP8_SAT_THRESHOLD)
    min_normal = np.float32(2.0 ** -6)
    is_sub = (~is_nan) & (~is_sat) & (a < min_normal)

    out = np.zeros(f.shape, dtype=np.uint8)

    # Subnormal path: round-to-nearest-even on a * 512
    if np.any(is_sub):
        m = np.rint(a[is_sub] * np.float32(512.0)).astype(np.int32)
        sub_code = np.where(m >= 8, np.uint8(1 << 3), m.astype(np.uint8))
        out[is_sub] = sign[is_sub] | sub_code

    # Normal path
    is_norm = (~is_nan) & (~is_sat) & (~is_sub)
    if np.any(is_norm):
        an = a[is_norm]
        un = an.view(np.uint32)
        e = ((un >> np.uint32(23)).astype(np.int32)) - 127
        frac = (un & np.uint32(0x007F_FFFF)).astype(np.float32) / np.float32(8_388_608.0)
        mant = np.rint(frac * np.float32(8.0)).astype(np.int32)
        carry = mant == 8
        mant = np.where(carry, 0, mant)
        e = np.where(carry, e + 1, e)
        be = e + 7
        overflow = (be > 15) | ((be == 15) & (mant > 6))
        norm_code = np.where(
            overflow,
            np.uint8(0x77),
            ((be.astype(np.uint8) << np.uint8(3)) | mant.astype(np.uint8)),
        )
        out[is_norm] = sign[is_norm] | norm_code

    out[is_sat] = sign[is_sat] | np.uint8(0x77)
    out[is_nan] = sign[is_nan] | np.uint8(0x7F)
    return out


def e4m3_to_f32_array(codes: np.ndarray) -> np.ndarray:
    """Vectorized exact Gaudi 2 `fp8_143` decoder."""
    lut = np.array([e4m3_to_f32_scalar(i) for i in range(256)], dtype=np.float32)
    return lut[np.asarray(codes, dtype=np.uint8)]


def quantize_rows_bf16(bf16_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric power-of-two `fp8_143` quantization of a BF16 `[N, K]` matrix.

    Returns `(w8 [N, K] uint8, scales [N] float32)` matching `quantize_rows_bf16` in `fp8.rs`.
    """
    if bf16_u16.ndim != 2:
        raise ValueError(f"expected 2-D [N, K] BF16 matrix, got shape {bf16_u16.shape}")
    f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    amax = np.max(np.abs(f32), axis=1)
    scales = np.ones(bf16_u16.shape[0], dtype=np.float32)
    nz = amax > 0.0
    if np.any(nz):
        scales[nz] = np.exp2(np.ceil(np.log2(amax[nz] / np.float32(FP8_MAX)))).astype(np.float32)
    inv = (np.float32(1.0) / scales)[:, None]
    w8 = f32_to_e4m3_array(f32 * inv)
    return w8, scales


@dataclass
class ActScale:
    k: int
    amax: float
    rms: float

    @classmethod
    def from_stats(cls, amax: float, rms: float, margin: float = DEFAULT_ACT_MARGIN) -> "ActScale":
        if math.isnan(amax) or amax <= 0.0:
            k = 0
        else:
            k = int(math.floor(math.log2(FP8_MAX / (amax * margin))))
        return cls(k=k, amax=float(amax), rms=float(rms))

    def format_line(self, site: str) -> str:
        return f"{site} {self.k} {self.amax} {self.rms}"


def dspine_fp8_cache_key(name: str, src_bytes: bytes, n: int, k: int) -> str:
    """Compute the exact cache key of `DSpine::fp8_quantise` in `dspine.rs`.

    Matches `Sha256::update_str` (u64 LE len + UTF-8 bytes) and `update_u64` (u64 LE)
    from `gaudium/card/src/synapse/recipe_cache.rs`.
    """
    h = hashlib.sha256()
    tag = b"gaudium-dspine-fp8-v1"
    h.update(struct.pack("<Q", len(tag)))
    h.update(tag)
    h.update(struct.pack("<Q", n))
    h.update(struct.pack("<Q", k))
    step = 1 << 14
    for off in range(0, len(src_bytes), step):
        h.update(src_bytes[off : min(off + 32, len(src_bytes))])
    return f"{name}-{h.hexdigest()[:16]}"


def draft_vocab_ids(vocab_size: int, eos_token_ids: Sequence[int], nvd: int) -> np.ndarray:
    """Exact port of `mtp::draft_vocab_ids` in `gaudium/src/engine/mtp.rs`."""
    if nvd <= 0 or nvd >= vocab_size:
        return np.arange(vocab_size, dtype=np.int32)
    tail_candidates = [int(e) for e in eos_token_ids if nvd >= DV_TAIL and int(e) + DV_TAIL > nvd and int(e) < vocab_size]
    if tail_candidates:
        e0 = min(tail_candidates)
        head = np.arange(nvd - DV_TAIL, dtype=np.int32)
        tail = np.array([min(e0 + i, vocab_size - 1) for i in range(DV_TAIL)], dtype=np.int32)
        return np.concatenate([head, tail])
    return np.arange(nvd, dtype=np.int32)


def default_dspine_fp8_dir(draft_dir: str) -> str:
    """Matches `dspine::default_fp8_dir(draft_dir)`: `<draft_dir>-gaudium-pc`."""
    norm = os.path.normpath(draft_dir)
    return f"{norm}-gaudium-pc"


def write_atomic(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def write_act_scales(path: str, scales: Mapping[str, ActScale]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = [scales[site].format_line(site) for site in sorted(scales.keys())]
    write_atomic(path, ("\n".join(lines) + "\n").encode("utf-8"))


def write_fp8_cache_matrix(
    fp8_dir: str,
    name: str,
    bf16_u16: np.ndarray,
) -> Tuple[str, np.ndarray, np.ndarray]:
    """Quantize a BF16 `[N, K]` weight matrix and write `.w8` + `.scale` to `fp8_dir`."""
    os.makedirs(fp8_dir, exist_ok=True)
    arr = np.ascontiguousarray(bf16_u16, dtype="<u2")
    n, k = arr.shape
    key = dspine_fp8_cache_key(name, arr.tobytes(), n, k)
    w8, scales = quantize_rows_bf16(arr)
    write_atomic(os.path.join(fp8_dir, f"{key}.w8"), np.ascontiguousarray(w8, dtype=np.uint8).tobytes())
    write_atomic(
        os.path.join(fp8_dir, f"{key}.scale"),
        np.ascontiguousarray(scales, dtype="<f4").tobytes(),
    )
    return key, w8, scales


def export_dspine_fp8_cache(
    draft_dir: str,
    layer_weights_bf16: Mapping[str, np.ndarray],
    act_scales: Mapping[str, ActScale],
    lm_head_bf16: Optional[np.ndarray] = None,
    eos_token_ids: Sequence[int] = (),
    draft_vocab: int = 0,
    fp8_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Write `<draft_dir>-gaudium-pc/act_scales_ds.txt` and pre-quantized `.w8`/`.scale` files.

    `layer_weights_bf16` maps Gaudium DSpine weight names (e.g. `D0_W_q`, `D0_W_k`,
    `D0_W_v`, `D0_W_o`, `D0_W_gate`, `D0_W_up`, `D0_W_down`) to `[out, in]` uint16 BF16 arrays.
    When `lm_head_bf16` is given, also writes `ds_W_lmd-<hash>.{w8,scale}` matching Gaudium's
    `ds_W_lmd_f8` FP8 readout path (full vocab if `draft_vocab == 0`, else `draft_vocab` rows).
    """
    out_dir = fp8_dir or default_dspine_fp8_dir(draft_dir)
    os.makedirs(out_dir, exist_ok=True)
    act_path = os.path.join(out_dir, "act_scales_ds.txt")
    write_act_scales(act_path, act_scales)

    written: Dict[str, str] = {}
    for name, mat in sorted(layer_weights_bf16.items()):
        key, _, _ = write_fp8_cache_matrix(out_dir, name, mat)
        written[name] = key

    if lm_head_bf16 is not None:
        vocab = lm_head_bf16.shape[0]
        nvd = vocab if draft_vocab <= 0 or draft_vocab >= vocab else draft_vocab
        ids = draft_vocab_ids(vocab, eos_token_ids, nvd)
        sub_lm = np.ascontiguousarray(lm_head_bf16[ids], dtype="<u2")
        key, _, _ = write_fp8_cache_matrix(out_dir, "ds_W_lmd", sub_lm)
        written["ds_W_lmd"] = key

    return {
        "fp8_dir": out_dir,
        "act_scales_file": act_path,
        "sites": sorted(act_scales.keys()),
        "matrices": written,
    }
