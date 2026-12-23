//! Load the immutable part of a BF16 one-step plan. The checkpoint stays mapped.
//! Only one packed B tile or expert is staged at a time, including for the head.
use super::device::Lease;
use super::planner::{DecodePlan, Tile};
use crate::engine::fp8_pack::ExtPacker;
use crate::engine::qwen4::{split_layer, Qwen4Packer, KV_CHUNK};
use crate::model_spec::ModelSpec;
use crate::safetensors::{advise_dontneed, advise_sequential, SafetensorsStore};
use g2cf_exec::arena::{Arena, Span, CACHE_LINE, SRAM_BYTES};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::borrow::Cow;
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Largest packed tile in the plan (4096 vocabulary rows by 2048 channels).
const CHUNK: usize = 16 << 20;

#[allow(clippy::too_many_arguments)]
pub(super) fn upload(
    plan: &DecodePlan,
    token: bool,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    session: &mut DagSession,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    lease: &Lease,
    live: &crate::live_report::LiveReporter,
) -> Result<()> {
    lease.verify()?;
    let mut progress = live.weight_upload();
    stream(
        plan,
        token,
        store,
        spec,
        hbm.span(),
        sram.span(),
        |name, bank, part, data| {
            let buffer = if sram.span().contains(bank) {
                sram
            } else {
                hbm
            };
            let offset = part.address() - buffer.address();
            lease.before_program()?;
            session
                .upload_range(buffer, offset, data)
                .map_err(|e| format!("upload {name} at byte {offset}: {e}"))?;
            progress.completed(data.len());

            // Sample both ends of each physical bank, including expert 255 and
            // the short final vocabulary tile. Small constants are checked in full.
            let n = part.bytes().min(CACHE_LINE);
            let mut check = |start: u64| -> Result<()> {
                lease.verify()?;
                let actual = session.download_range(buffer, offset + start, n)?;
                if actual != data[start as usize..][..n as usize] {
                    return Err(format!(
                        "direct weight readback mismatch: {name} at byte {}",
                        offset + start
                    )
                    .into());
                }
                Ok(())
            };
            if part.address() == bank.address() {
                check(0)?;
            }
            if part.address() + part.bytes() == bank.address() + bank.bytes() && bank.bytes() > n {
                check(part.bytes() - n)?;
            }
            Ok(())
        },
    )
}

/// The resident one-token plan has BF16 programs only. FP8 weights run on
/// the row steps. Fail before any weight is staged.
// TODO(rusty-bends-overhaul): no FP8 weight request reaches a BF16 Direct program.
pub(super) fn fp8_unsupported(spec: &ModelSpec) -> Result<()> {
    if spec.has_fp8_moe() || spec.fp8_quantized || spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16 {
        return Err("the resident Direct Qwen4 step runs BF16 weights only; FP8 runs on the block verifier".into());
    }
    Ok(())
}

// The shared packer checks shapes but some transformations index into the
// source before returning. Check the actual mapped byte counts first.
// TODO(rusty-bends-overhaul): Shape products fit and equal the complete, mapped source extents.
// TODO(rusty-bends-overhaul): a Direct load reads a BF16 checkpoint and keeps a
// BF16 prediction head; FP8 codes come only from the converter.
fn check_store(store: &SafetensorsStore, spec: &ModelSpec) -> Result<()> {
    if spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16 {
        return Err("direct Qwen4 keeps a BF16 prediction head".into());
    }
    if spec.fp8_quantized
        || spec.autoround.is_some()
        || spec.autoround_plan.is_some()
        || spec.tie_word_embeddings
    {
        return Err("direct Qwen4 requires untied BF16 safetensors weights".into());
    }
    if !spec.rope_theta.is_finite() || spec.rope_theta <= 0.0 || spec.rotary_dim != 64 {
        return Err("invalid Qwen4 BF16 rotary configuration".into());
    }
    for name in store.names() {
        if name != "lm_head.weight" && !name.starts_with(&spec.text_prefix) {
            continue;
        }
        let t = store.get(name)?;
        let width = match t.dtype.as_str() {
            "BF16" => 2u64,
            "F32" => 4,
            "I64" => 8, // PLE metadata
            other => {
                return Err(format!("unsupported direct checkpoint dtype {other} in {name}").into())
            }
        };
        let bytes = tensor_bytes(width, &t.shape);
        if bytes != Some(t.nbytes as u64) || t.shard_idx.is_none() || t.lazy.is_some() {
            return Err(format!(
                "invalid mapped tensor {name}: {} bytes for {} {:?}",
                t.nbytes, t.dtype, t.shape
            )
            .into());
        }
    }
    Ok(())
}

fn tensor_bytes(width: u64, shape: &[u64]) -> Option<u64> {
    shape.iter().try_fold(width, |size, &d| size.checked_mul(d))
}

// An expert bank is already [expert, N, K] in the released checkpoint.
// Bypass the shared packer's full stacked dequantization (up to 1 GiB).
// TODO(rusty-bends-overhaul): Each fused source is a complete bank in increasing expert ID order.
fn expert_bank<'a>(store: &'a SafetensorsStore, spec: &ModelSpec, name: &str) -> Result<&'a [u8]> {
    let (layer, key) = split_layer(name).ok_or("missing expert layer")?;
    let (key, n, k) = match key {
        "EW12" => ("gate_up_proj", 2 * spec.moe_intermediate, spec.hidden),
        "EW3" => ("down_proj", spec.hidden, spec.moe_intermediate),
        _ => return Err(format!("unknown routed bank {name}").into()),
    };
    let full = format!("{}layers.{layer}.mlp.experts.{key}", spec.text_prefix);
    let t = store.get(&full)?;
    if t.dtype != "BF16" || t.shape != [spec.n_experts, n, k] {
        return Err(format!(
            "{full}: expected BF16 [{}, {n}, {k}], found {} {:?}",
            spec.n_experts, t.dtype, t.shape
        )
        .into());
    }
    Ok(store.tensor_bytes(&full)?.ok_or("unmapped expert bank")?)
}

// Same permutation as Tile::pack for one unpaired N slice. Group eight
// source rows so each strided store writes sixteen adjacent bytes.
// TODO(rusty-bends-overhaul): The transpose preserves every BF16 bit and never crosses an N slice.
pub(super) fn transpose(src: &[u8], dst: &mut [u8], k: usize, n: usize) -> Result<()> {
    if k == 0
        || n == 0
        || !n.is_multiple_of(8)
        || src.len() != dst.len()
        || k.checked_mul(n).and_then(|x| x.checked_mul(2)) != Some(src.len())
    {
        return Err("invalid direct BF16 tile extent".into());
    }
    let src = src.as_chunks::<2>().0;
    let dst = dst.as_chunks_mut::<2>().0;
    for (block, group) in src.chunks_exact(8 * k).enumerate() {
        let rows: [_; 8] = std::array::from_fn(|i| &group[i * k..][..k]);
        for (j, out) in dst.chunks_exact_mut(n).enumerate() {
            let values: [_; 8] = std::array::from_fn(|i| rows[i][j]);
            out[block * 8..][..8].copy_from_slice(&values);
        }
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): The ordered B spans exactly partition the bank, with one stride per expert.
fn matrices(
    packer: &Qwen4Packer<'_>,
    bank: Span,
    tiles: &[&Tile],
    source: &[u8],
    scratch: &mut [u8],
    mut emit: impl FnMut(Span, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut offset = 0;
    for &tile in tiles {
        // The first slot, bound to ID zero, describes the start and stride
        // of the entire bank. No routing decision is made at load time.
        let route = [0, 1, 2, 3, 4, 5, 6, 7];
        let routed = tile.routed_slot.is_some();
        let b = tile.bind(bank, routed.then_some(&route))?;
        let [_, k, n] = b.dimensions();
        let (address, bytes) = b.matrix_spans()[1];
        if address != bank.address() + offset || bytes > scratch.len() as u64 {
            return Err(format!("invalid direct B partition in {}", tile.weight).into());
        }
        if tile.second.is_some() || n < 8 {
            let second = tile
                .second
                .as_ref()
                .map(|(_, name)| packer.pack_weight(name))
                .transpose()?;
            let data = tile.pack(source, second.as_deref())?;
            if data.len() as u64 != bytes {
                return Err("incorrect paired or narrow tile size".into());
            }
            emit(bank.subspan(offset, bytes)?, &data)?;
            offset += bytes;
            continue;
        }
        if source.len() as u64 != bank.bytes() {
            return Err(format!("incorrect checkpoint length for {}", tile.weight).into());
        }
        let out = &mut scratch[..bytes as usize];
        let count = if routed { bank.bytes() / bytes } else { 1 };
        for _ in 0..count {
            let part = bank.subspan(offset, bytes)?;
            let src = &source[offset as usize..][..out.len()];
            transpose(src, out, k as usize, n as usize)?;
            emit(part, out)?;
            offset += bytes;
        }
    }
    if offset != bank.bytes() {
        return Err("incomplete direct B bank".into());
    }
    Ok(())
}

// Keep the pack/transfer boundary usable without a device for host checks.
// TODO(rusty-bends-overhaul): Every physical weight is loaded once, entirely within its assigned owner.
fn stream(
    plan: &DecodePlan,
    token: bool,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    hbm: Span,
    sram: Span,
    mut write: impl FnMut(&str, Span, Span, &[u8]) -> Result<()>,
) -> Result<()> {
    fp8_unsupported(spec)?;
    let bindings = plan.bind_storage(hbm)?;
    if sram != Arena::sram(SRAM_BYTES)?.backing() {
        return Err("unexpected direct SRAM mapping".into());
    }
    // Check the supplied geometry and immutable layout before writing. A
    // missing tile would otherwise be treated as an untransposed TPC tensor.
    let expected = if token {
        DecodePlan::token(spec)?
    } else {
        DecodePlan::resident(spec)?
    };
    if *plan != expected.0 {
        return Err("direct weight plan does not match the checkpoint configuration".into());
    }
    check_store(store, spec)?;
    let ext = ExtPacker::new(store, spec, Default::default(), None);
    let mut packer = Qwen4Packer::new(store, spec);
    packer.base.ext = Some(&ext);
    let (cos, sin) = packer.build_rope_tables(KV_CHUNK as usize);
    let mut scratch = vec![0; CHUNK];
    let mut matrices_by_name = BTreeMap::<&str, Vec<&Tile>>::new();
    let mut experts = BTreeMap::new();
    for tile in &plan.tiles {
        // Resolve all fused tensors before the first transfer, without faulting in their pages.
        if let Some(slot) = tile.routed_slot {
            if slot != 0 {
                continue;
            }
            experts.insert(
                tile.weight.as_str(),
                expert_bank(store, spec, &tile.weight)?,
            );
        }
        matrices_by_name.entry(&tile.weight).or_default().push(tile);
    }
    let mut names: Vec<_> = plan
        .storage
        .weight_names()
        .chain(plan.hot.keys().map(String::as_str))
        .collect();
    // Release mapped inputs of transformed weights (QKVZ, gated Q, etc.)
    // after each layer, including when the packer returns an owned buffer.
    names.sort_unstable_by_key(|name| split_layer(name).map(|(l, _)| l));
    let mut previous = None;
    for name in names {
        let layer = split_layer(name).map(|(l, _)| l);
        if previous != layer {
            for shard in 0..store.shard_count() {
                store.drop_shard_cache(shard);
            }
            previous = layer;
        }
        let bank = bindings.tensor(name, false)?;
        let tiles = matrices_by_name.remove(name).unwrap_or_default();
        let routed = matches!(split_layer(name), Some((_, "EW12" | "EW3")));
        let data: Cow<'_, [u8]> = match name {
            "rope_c" => Cow::Borrowed(&cos),
            "rope_s" => Cow::Borrowed(&sin),
            _ if routed => Cow::Borrowed(
                experts
                    .remove(name)
                    .ok_or_else(|| format!("unbound expert bank {name}"))?,
            ),
            _ => packer.pack_weight(name)?,
        };
        // The two vocabulary matrices and fused banks are mapped verbatim.
        // Advise only these file-backed slices, never a packer allocation.
        let mapped = if routed || matches!(name, "W_lm" | "embed_table") {
            let Cow::Borrowed(src) = &data else {
                return Err(format!("expected a mapped BF16 source for {name}").into());
            };
            advise_sequential(src);
            Some(*src)
        } else {
            None
        };
        let mut emit = |part: Span, bytes: &[u8]| -> Result<()> {
            if !tiles.is_empty() || name == "embed_table" {
                super::finite(&[bytes]).map_err(|e| format!("{name}: {e}"))?;
            }
            write(name, bank, part, bytes)?;
            if let Some(src) = mapped {
                let start = (part.address() - bank.address()) as usize;
                advise_dontneed(&src[start..][..bytes.len()]);
            }
            Ok(())
        };
        if tiles.is_empty() {
            if data.len() as u64 != bank.bytes() {
                return Err(format!(
                    "{name}: packed {} bytes, planned {}",
                    data.len(),
                    bank.bytes()
                )
                .into());
            }
            for (i, part) in data.chunks(CHUNK).enumerate() {
                emit(bank.subspan((i * CHUNK) as u64, part.len() as u64)?, part)?;
            }
        } else {
            matrices(&packer, bank, &tiles, &data, &mut scratch, emit)
                .map_err(|e| format!("packing {name}: {e}"))?;
        }
    }
    if !matrices_by_name.is_empty() {
        return Err("unbound direct weight tiles".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;

pub(super) mod packed;
