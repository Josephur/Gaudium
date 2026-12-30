//! What each kernel asks of its tensors, scalars and index space.

use super::{
    DSA_CONTIG_KV_MAX_KEYS, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_SINGLE_STAGE_MAX,
    DSA_STREAM_TILE_K, DSA_TOPK,
};
use super::kernels::Checked;
use super::steps::bitmap_groups;
use crate::engine::direct_graph::{exact, CORES};
use g2cf_exec::packets::PacketError;
use g2cf_exec::tpc::{IndexSpace, Tensor};
use g2cf_exec::tpc::Element::{Bf16, Fp8_143, F32, I32};

pub(super) fn validate_layernorm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_eps] = *s else {
        return Err(PacketError::Job);
    };
    let c = t.first().ok_or(PacketError::Job)?.size[0];
    let rows = t.first().ok_or(PacketError::Job)?.size[1];
    if c == 0 || !c.is_multiple_of(128) || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[c, rows]),
            (Bf16, &[c]),
            (Bf16, &[c]),
            (Bf16, &[c, rows]),
        ],
        1,
        [rows, 1],
        sp,
    )
}

pub(super) fn validate_idx_prep_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [h_idx, _coff, _eps, _ws] = *s else {
        return Err(PacketError::Job);
    };
    if h_idx == 0 || h_idx > 16 || t.len() < 10 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    let w_stride = t[2].size[0];
    let lmax = t[8].size[1];
    if rows == 0 || w_stride < h_idx || lmax == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_IDX_HEAD_DIM * h_idx, rows]),
            (Bf16, &[DSA_IDX_HEAD_DIM, rows]),
            (Bf16, &[w_stride, rows]),
            (Bf16, &[DSA_IDX_HEAD_DIM]),
            (Bf16, &[DSA_IDX_HEAD_DIM]),
            (I32, &[1]),
            (Fp8_143, &[DSA_IDX_HEAD_DIM, h_idx * rows]),
            (F32, &[64, rows]),
            (Fp8_143, &[DSA_IDX_HEAD_DIM, lmax]),
            // TODO(rusty-bends-overhaul): prove `(F32, &[1, lmax])` enforces exact `lmax * 4`
            // footprint and `dim0 == 1` hardware culling so `dsa_idx_prep` needs zero `partialStore`.
            (F32, &[1, lmax]),
        ],
        4,
        [rows, 1],
        sp,
    )
}

pub(super) fn validate_idx_prep_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [h_idx, _coff, _eps, _ws] = *s else {
        return Err(PacketError::Job);
    };
    if h_idx == 0 || h_idx > 16 || t.len() < 9 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    let w_stride = t[2].size[0];
    let lmax = t[8].size[1];
    if rows == 0 || w_stride < h_idx || lmax == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_IDX_HEAD_DIM * h_idx, rows]),
            (Bf16, &[DSA_IDX_HEAD_DIM, rows]),
            (Bf16, &[w_stride, rows]),
            (Bf16, &[DSA_IDX_HEAD_DIM]),
            (Bf16, &[DSA_IDX_HEAD_DIM]),
            (I32, &[1]),
            (Bf16, &[DSA_IDX_HEAD_DIM, h_idx * rows]),
            (F32, &[64, rows]),
            (Bf16, &[DSA_IDX_HEAD_DIM, lmax]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

pub(super) fn validate_idx_score_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_k_base, _coff, blk] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (n_keys, h_idx, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if n_keys == 0 || !n_keys.is_multiple_of(128) || h_idx == 0 || h_idx > 16 || rows == 0 || blk == 0
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[n_keys, h_idx, rows]),
            (F32, &[64, rows]),
            (F32, &[n_keys]),
            (I32, &[1]),
            (I32, &[n_keys, rows]),
        ],
        1,
        [n_keys.div_ceil(blk), rows],
        sp,
    )
}

pub(super) fn validate_idx_score_raw16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_k_base, _coff, blk] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (n_keys, h_idx, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if n_keys == 0 || !n_keys.is_multiple_of(128) || h_idx == 0 || h_idx > 16 || rows == 0 || blk == 0
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[n_keys, h_idx, rows]),
            (F32, &[64, rows]),
            (F32, &[n_keys]),
            (I32, &[1]),
            (I32, &[n_keys, rows]),
        ],
        1,
        [n_keys.div_ceil(blk), rows],
        sp,
    )
}

pub(super) fn validate_idx_score_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_k_base, _coff, blk] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (n_keys, h_idx, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if n_keys == 0 || !n_keys.is_multiple_of(128) || h_idx == 0 || h_idx > 16 || rows == 0 || blk == 0
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[n_keys, h_idx, rows]),
            (F32, &[64, rows]),
            (I32, &[1]),
            (I32, &[n_keys, rows]),
        ],
        1,
        [n_keys.div_ceil(blk), rows],
        sp,
    )
}

pub(super) fn validate_idx_select(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    // kernel mode: dsa_idx_select_gaudi2.c: } else if (mode == 1) {
    let [topk, _coff, _choff, _chlen, mode] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (n_cand, n_chunks, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if topk == 0
        || topk > DSA_TOPK
        || n_cand == 0
        || n_cand > DSA_SINGLE_STAGE_MAX
        || n_chunks == 0
        || rows == 0
        || mode > 2
    {
        return Err(PacketError::Job);
    }
    let ng = bitmap_groups(n_cand);
    exact(
        t,
        &[
            (I32, &[n_cand, n_chunks, rows]),
            (I32, &[1]),
            (I32, &[64, ng, n_chunks, rows]),
        ],
        1,
        [n_chunks, rows],
        sp,
    )
}

pub(super) fn validate_idx_pack0(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [topk, _coff, ns] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (ng, rows) = (t0.size[1], t0.size[3]);
    if topk == 0 || !topk.is_multiple_of(64) || ng == 0 || rows == 0 || ns == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[(I32, &[64, ng, 1, rows]), (I32, &[1]), (I32, &[topk, rows])],
        1,
        [rows, ns],
        sp,
    )
}

pub(super) fn validate_idx_pack1(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [topk, _coff, ch_off, ch_len, ns] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 5 || topk == 0 || !topk.is_multiple_of(64) || ch_len == 0 || ns == 0 {
        return Err(PacketError::Job);
    }
    let (ng, n_batch, rows) = (t[0].size[1], t[0].size[2], t[0].size[3]);
    let ukey_len = t[1].size[0];
    let n_total = t[3].size[1];
    if ng == 0
        || ukey_len == 0
        || ukey_len > ch_len
        || ng != bitmap_groups(ukey_len)
        || n_batch == 0
        || rows == 0
        || ch_off + n_batch > n_total
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (I32, &[64, ng, n_batch, rows]),
            (I32, &[ukey_len, n_batch, rows]),
            (I32, &[1]),
            (I32, &[topk, n_total, rows]),
            (I32, &[topk, n_total, rows]),
        ],
        2,
        [n_batch * ns, rows],
        sp,
    )
}

pub(super) fn validate_idx_pack2(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [topk, _coff, ns] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 4 || topk == 0 || !topk.is_multiple_of(64) || ns == 0 {
        return Err(PacketError::Job);
    }
    let (ng, rows) = (t[0].size[1], t[0].size[3]);
    let n_cand = t[1].size[0];
    if ng == 0 || rows == 0 || n_cand == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (I32, &[64, ng, 1, rows]),
            (I32, &[n_cand, rows]),
            (I32, &[1]),
            (I32, &[topk, rows]),
        ],
        1,
        [rows, ns],
        sp,
    )
}

pub(super) fn validate_idx_stream_score(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_k_base, _coff, flags] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 8 || flags > 3 {
        return Err(PacketError::Job);
    }
    let (tile_k, h_idx, rows) = (t[0].size[0], t[0].size[1], t[0].size[2]);
    let s_slices = t[7].size[1];
    if tile_k == 0
        || !tile_k.is_multiple_of(2048)
        || h_idx == 0
        || h_idx > 16
        || rows == 0
        || s_slices == 0
        || !(tile_k / 2048).is_multiple_of(s_slices)
    {
        return Err(PacketError::Job);
    }
    let ng_tile = tile_k / 2048;
    exact(
        t,
        &[
            (Bf16, &[tile_k, h_idx, rows]),
            (F32, &[64, rows]),
            (F32, &[tile_k]),
            (I32, &[1]),
            (I32, &[64, rows]),
            (I32, &[tile_k, rows]),
            (I32, &[64, ng_tile, rows]),
            (I32, &[64, s_slices, rows]),
        ],
        3,
        [s_slices, rows],
        sp,
    )
}

pub(super) fn validate_idx_stream_sel(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    // kernel mode: dsa_idx_stream_gaudi2.c: is_first = flags & 1
    // kernel mode: dsa_idx_stream_gaudi2.c: is_last = (flags >> 1) & 1
    let [topk, _k_base, _coff, flags] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 9 || topk != DSA_TOPK || flags > 3 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    let s_slices = t[2].size[1];
    if rows == 0 || s_slices == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (I32, &[DSA_STREAM_TILE_K, rows]),
            (I32, &[64, 2, rows]),
            (I32, &[64, s_slices, rows]),
            (I32, &[topk, rows]),
            (I32, &[1]),
            (I32, &[topk, rows]),
            (I32, &[topk, rows]),
            (I32, &[64, rows]),
            (I32, &[64, 4, rows]),
        ],
        4,
        [rows.min(CORES), 1],
        sp,
    )
}

pub(super) fn validate_idx_stream_pack(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [topk, _k_base, flags] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 8 || topk != DSA_TOPK || flags > 3 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    if rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (I32, &[DSA_STREAM_TILE_K, rows]),
            (I32, &[topk, rows]),
            (I32, &[topk, rows]),
            (I32, &[64, 4, rows]),
            (I32, &[64, rows]),
            (I32, &[topk, rows]),
            (I32, &[topk, rows]),
            (I32, &[topk, rows]),
        ],
        3,
        [rows.min(CORES), 1],
        sp,
    )
}

pub(super) fn validate_kv_write_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 6 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    let lmax = t[3].size[1];
    if rows == 0 || lmax == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_HEAD_DIM, rows]),
            (Bf16, &[DSA_HEAD_DIM, rows]),
            (I32, &[1]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (F32, &[4, lmax]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

pub(super) fn validate_kv_write_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 5 {
        return Err(PacketError::Job);
    }
    let rows = t[0].size[1];
    let lmax = t[3].size[1];
    if rows == 0 || lmax == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_HEAD_DIM, rows]),
            (Bf16, &[DSA_HEAD_DIM, rows]),
            (I32, &[1]),
            (Bf16, &[DSA_HEAD_DIM, lmax]),
            (Bf16, &[DSA_HEAD_DIM, lmax]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

pub(super) fn validate_gather_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [ns] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 6 || ns == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[0].size[1];
    let topk = t[3].size[0];
    let rows = t[3].size[1];
    if lmax == 0 || topk == 0 || !topk.is_multiple_of(128) || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (F32, &[4, lmax]),
            (I32, &[topk, rows]),
            (Bf16, &[DSA_HEAD_DIM, topk, rows]),
            (Bf16, &[DSA_HEAD_DIM, topk, rows]),
        ],
        2,
        [rows, ns],
        sp,
    )
}

pub(super) fn validate_gather_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [ns] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 5 || ns == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[0].size[1];
    let topk = t[2].size[0];
    let rows = t[2].size[1];
    if lmax == 0 || topk == 0 || !topk.is_multiple_of(128) || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_HEAD_DIM, lmax]),
            (Bf16, &[DSA_HEAD_DIM, lmax]),
            (I32, &[topk, rows]),
            (Bf16, &[DSA_HEAD_DIM, topk, rows]),
            (Bf16, &[DSA_HEAD_DIM, topk, rows]),
        ],
        2,
        [rows, ns],
        sp,
    )
}

pub(super) fn validate_softmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, _scale] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (topk, h_q, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if topk == 0 || !topk.is_multiple_of(128) || h_q == 0 || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[topk, h_q, rows]),
            (I32, &[1]),
            (Bf16, &[topk, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
        ],
        2,
        [h_q * rows, 1],
        sp,
    )
}

pub(super) fn validate_out(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    if !s.is_empty() {
        return Err(PacketError::Job);
    }
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (h_q, rows) = (t0.size[1], t0.size[2]);
    if h_q == 0 || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[DSA_HEAD_DIM, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
            (Bf16, &[DSA_HEAD_DIM * h_q, rows]),
        ],
        1,
        [h_q * rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `k_len <= DSA_TOPK` (`2048`) and `k_len % 128 == 0` so
// `S_VLM[32]` (`32 * 64 = 2048` floats = 8 KiB VLM) never overflows in `dsa_softmax_linear`.
pub(super) fn validate_softmax_linear(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, _scale] = *s else {
        return Err(PacketError::Job);
    };
    let t0 = t.first().ok_or(PacketError::Job)?;
    let (k_len, h_q, rows) = (t0.size[0], t0.size[1], t0.size[2]);
    if k_len == 0 || k_len > DSA_TOPK || !k_len.is_multiple_of(128) || h_q == 0 || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[k_len, h_q, rows]),
            (I32, &[1]),
            (Bf16, &[k_len, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
        ],
        2,
        [h_q * rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `0 < k_len <= min(lmax, DSA_CONTIG_KV_MAX_KEYS)` and
// `k_len % 128 == 0` so contiguous FP8->BF16 KV unpack stays inside `[0, lmax)` and zeroes tail
// slots `j >= cursor + coff + rows` for both dense short (`<= 2,048`) and exact-mask contig-KV (`<= 8,192`).
pub(super) fn validate_kv_unpack_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, rows] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 6 || rows == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[0].size[1];
    let k_len = t[4].size[1];
    if lmax == 0
        || k_len == 0
        || k_len > lmax
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (F32, &[4, lmax]),
            (I32, &[1]),
            (Bf16, &[DSA_HEAD_DIM, k_len]),
            (Bf16, &[DSA_HEAD_DIM, k_len]),
        ],
        2,
        [k_len, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `0 < k_len <= min(lmax, DSA_CONTIG_KV_MAX_KEYS)` and
// `k_len % 128 == 0` so in-place BF16 KV tail zeroing stays strictly within `[cursor + coff + rows, k_len)`
// and eliminates uninitialized-HBM NaNs for both dense short (`<= 2,048`) and contig-KV (`<= 8,192`).
pub(super) fn validate_kv_zero_tail_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, rows] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 3 || rows == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[1].size[1];
    let k_len = sp.grid[0];
    if lmax == 0
        || k_len == 0
        || k_len > lmax
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (I32, &[1]),
            (Bf16, &[DSA_HEAD_DIM, lmax]),
            (Bf16, &[DSA_HEAD_DIM, lmax]),
        ],
        2,
        [k_len, 1],
        sp,
    )
}

pub(super) fn validate_q_quant_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    if !s.is_empty() || t.len() < 3 {
        return Err(PacketError::Job);
    }
    let m = t[0].size[1];
    if m == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[DSA_HEAD_DIM, m]),
            (Fp8_143, &[DSA_HEAD_DIM, m]),
            (F32, &[64, m]),
        ],
        2,
        [m, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `topk` is a positive multiple of 128 (`% 64 == 0`) so
// 64-slot-aligned slices in `dsa_gather_fp8_mme` partition `[0, topk)` disjointly for `ks_g`/`vs_g`.
pub(super) fn validate_gather_fp8_mme(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [ns] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 8 || ns == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[0].size[1];
    let topk = t[3].size[0];
    let rows = t[3].size[1];
    if lmax == 0 || topk == 0 || !topk.is_multiple_of(128) || topk > DSA_TOPK || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (F32, &[4, lmax]),
            (I32, &[topk, rows]),
            (Fp8_143, &[DSA_HEAD_DIM, topk, rows]),
            (Fp8_143, &[DSA_HEAD_DIM, topk, rows]),
            (F32, &[topk, rows]),
            (F32, &[topk, rows]),
        ],
        4,
        [rows, ns],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `k_len % 128 == 0` and `0 < k_len <= min(lmax, DSA_CONTIG_KV_MAX_KEYS)`
// so 64-row blocks `blk in 0..k_len/64` write disjoint 256B-aligned `ks_dense`/`vs_dense` vectors.
pub(super) fn validate_kv_repack_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, rows] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 8 || rows == 0 {
        return Err(PacketError::Job);
    }
    let lmax = t[0].size[1];
    let k_len = t[4].size[1];
    if lmax == 0
        || k_len == 0
        || k_len > lmax
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (Fp8_143, &[DSA_HEAD_DIM, lmax]),
            (F32, &[4, lmax]),
            (I32, &[1]),
            (Fp8_143, &[DSA_HEAD_DIM, k_len]),
            (Fp8_143, &[DSA_HEAD_DIM, k_len]),
            (F32, &[k_len, 1]),
            (F32, &[k_len, 1]),
        ],
        4,
        [k_len / 64, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `k_len <= DSA_TOPK` (`S_VLM[32]` bound) and `ks_rows` is
// either `rows` (sparse per-token scales) or `1` (dense short shared scales).
pub(super) fn validate_softmax_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, _scale] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 7 {
        return Err(PacketError::Job);
    }
    let (k_len, h_q, rows) = (t[0].size[0], t[0].size[1], t[0].size[2]);
    let ks_rows = t[3].size[1];
    if k_len == 0
        || k_len > DSA_TOPK
        || !k_len.is_multiple_of(128)
        || h_q == 0
        || rows == 0
        || (ks_rows != rows && ks_rows != 1)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[k_len, h_q, rows]),
            (I32, &[1]),
            (F32, &[64, h_q, rows]),
            (F32, &[k_len, ks_rows]),
            (F32, &[k_len, ks_rows]),
            (Fp8_143, &[k_len, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
        ],
        2,
        [h_q * rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `k_len <= DSA_CONTIG_KV_MAX_KEYS` (`8,192`) and `k_len % 128 == 0`
// so `MASK_BM[256]` (1 KiB SLM) and `S_VLM[128]` (32 KiB VLM) never overflow, and `1 <= hs <= h_q`
// partitions `[0, h_q)` disjointly per token in `dsa_softmax_masked_bf16`.
pub(super) fn validate_softmax_masked_bf16(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, _scale, hs] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 5 || hs == 0 {
        return Err(PacketError::Job);
    }
    let (k_len, h_q, rows) = (t[0].size[0], t[0].size[1], t[0].size[2]);
    let k_top = t[2].size[0];
    if k_len == 0
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(128)
        || h_q == 0
        || hs > h_q
        || rows == 0
        || k_top == 0
        || k_top > DSA_TOPK
        || !k_top.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[k_len, h_q, rows]),
            (I32, &[1]),
            (I32, &[k_top, rows]),
            (Bf16, &[k_len, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
        ],
        2,
        [rows, hs],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `k_len <= DSA_CONTIG_KV_MAX_KEYS` (`8,192`), `k_len % 256 == 0`,
// and `1 <= hs <= h_q` so every `P_fp8` row is 256B-aligned, every store is a full `v_f8_st_tnsr`
// (`partialStore == 0`), and every TPC core's head slice is 256B-cacheline disjoint in
// `dsa_softmax_masked_fp8`.
pub(super) fn validate_softmax_masked_fp8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_coff, _scale, hs] = *s else {
        return Err(PacketError::Job);
    };
    if t.len() < 8 || hs == 0 {
        return Err(PacketError::Job);
    }
    let (k_len, h_q, rows) = (t[0].size[0], t[0].size[1], t[0].size[2]);
    let k_top = t[2].size[0];
    if k_len == 0
        || k_len > DSA_CONTIG_KV_MAX_KEYS
        || !k_len.is_multiple_of(256)
        || h_q == 0
        || hs > h_q
        || rows == 0
        || k_top == 0
        || k_top > DSA_TOPK
        || !k_top.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[k_len, h_q, rows]),
            (I32, &[1]),
            (I32, &[k_top, rows]),
            (F32, &[64, h_q, rows]),
            (F32, &[k_len, 1]),
            (F32, &[k_len, 1]),
            (Fp8_143, &[k_len, h_q, rows]),
            (F32, &[64, 2, h_q, rows]),
        ],
        2,
        [rows, hs],
        sp,
    )
}
