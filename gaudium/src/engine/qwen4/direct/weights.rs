//! Load the immutable part of a BF16 one-step plan. The checkpoint stays mapped, and
//! `direct_load::packing` bounds what is staged at a time.
use super::planner::{DecodePlan, Tile};
use crate::engine::direct_load::{Bank, Card, Link, Pool, Source};
use crate::engine::fp8_pack::ExtPacker;
use crate::engine::qwen4::{split_layer, Qwen4Packer, KV_CHUNK};
use crate::engine::shared::lease::Lease;
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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
    let spans = [hbm.span(), sram.span()];
    Card { session, buffers: &[hbm, sram], lease: Some(lease), live }.load(|link| stream(plan, token, store, spec, spans, link))
}

/// The resident one-token plan has BF16 programs only. FP8 weights run on
/// the row steps. Fail before any weight is staged.
// TODO(rusty-bends-overhaul): no FP8 weight request reaches a BF16 Direct program.
pub(super) fn fp8_unsupported(spec: &ModelSpec) -> Result<()> {
    if spec.has_fp8_moe() || spec.fp8_values || spec.fp8_quantized || spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16 {
        return Err("the resident Direct Qwen4 step runs BF16 weights and values only; FP8 runs on the block verifier".into());
    }
    Ok(())
}

// The shared packer checks shapes but some transformations index into the
// source before returning. Check the actual mapped byte counts first.
// TODO(rusty-bends-overhaul): Shape products fit and equal the complete, mapped source extents.
// TODO(rusty-bends-overhaul): a Direct load keeps a BF16 prediction head, takes FP8 tensors
// from a checkpoint that declares them only, and its FP8 codes come only from the converter.
fn check_store(store: &SafetensorsStore, spec: &ModelSpec) -> Result<()> {
    if spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16 {
        return Err("direct Qwen4 keeps a BF16 prediction head".into());
    }
    if spec.autoround.is_some() || spec.autoround_plan.is_some() || spec.tie_word_embeddings {
        return Err("direct Qwen4 requires untied BF16 or FP8 safetensors weights".into());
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
            "F8_E4M3" if spec.fp8_quantized => 1,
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

// An expert bank is already [expert, N, K] in the BF16 release: take it as it is mapped, past the
// shared packer's copy of up to 1 GiB. `None` for the FP8 release, which has a matrix an expert.
// TODO(rusty-bends-overhaul): Each fused source is a complete bank in increasing expert ID order.
fn expert_bank<'a>(store: &'a SafetensorsStore, spec: &ModelSpec, name: &str) -> Result<Option<&'a [u8]>> {
    let (layer, key) = split_layer(name).ok_or("missing expert layer")?;
    let (key, n, k) = match key {
        "EW12" => ("gate_up_proj", 2 * spec.moe_intermediate, spec.hidden),
        "EW3" => ("down_proj", spec.hidden, spec.moe_intermediate),
        _ => return Err(format!("unknown routed bank {name}").into()),
    };
    let full = format!("{}layers.{layer}.mlp.experts.{key}", spec.text_prefix);
    if spec.fp8_quantized && store.get(&full).is_err() {
        return Ok(None);
    }
    let t = store.get(&full)?;
    if t.dtype != "BF16" || t.shape != [spec.n_experts, n, k] {
        return Err(format!(
            "{full}: expected BF16 [{}, {n}, {k}], found {} {:?}",
            spec.n_experts, t.dtype, t.shape
        )
        .into());
    }
    Ok(Some(store.tensor_bytes(&full)?.ok_or("unmapped expert bank")?))
}

// TODO(rusty-bends-overhaul): The ordered B spans exactly partition the bank, with one stride per expert.
fn matrices<'env>(
    packer: &Qwen4Packer<'env>,
    pool: &Pool<'_, 'env>,
    name: &str,
    bank: Span,
    tiles: Vec<&'env Tile>,
    source: Source<'env>,
) -> Result<()> {
    // One part of the bank per tile: where it starts in the bank (and in its source), its size.
    let mut parts = Vec::with_capacity(tiles.len());
    let mut offset = 0;
    for tile in tiles {
        // The first slot, bound to ID zero, describes the start and stride
        // of the entire bank. No routing decision is made at load time.
        let route = [0, 1, 2, 3, 4, 5, 6, 7];
        let routed = tile.routed_slot.is_some();
        let b = tile.bind(bank, routed.then_some(&route))?;
        let [_, k, n] = b.dimensions();
        let (address, bytes) = b.matrix_spans()[1];
        if address != bank.address() + offset || bytes == 0 {
            return Err(format!("invalid direct B partition in {}", tile.weight).into());
        }
        let count = if routed { bank.bytes() / bytes } else { 1 };
        parts.push((tile, offset as usize, Bank { k: k as usize, n: n as usize, count: count as usize, code: 2 }));
        offset += bytes * count;
    }
    if offset != bank.bytes() {
        return Err("incomplete direct B bank".into());
    }
    // A bank in one part is packed in pieces. The tiles of the others are pieces of their own, which
    // the bank's readback check takes as one weight each.
    if let [(tile, _, matrix)] = parts[..] {
        if tile.second.is_none() {
            return pool.pack_kn(name, bank, source, matrix, super::finite_piece);
        }
    }
    if parts[0].0.second.is_none() && source.bytes().len() as u64 != bank.bytes() {
        return Err(format!("incorrect checkpoint length for {name}").into());
    }
    let source = Arc::new(source);
    for (tile, at, matrix) in parts {
        let bytes = matrix.bytes().ok_or("weight tile overflow")?;
        let dst = bank.subspan(at as u64, bytes as u64)?;
        let second = tile.second.as_ref().map(|(_, name)| packer.pack_weight(name)).transpose()?;
        let source = source.clone();
        // (a tile is at most 4,096 vocabulary rows of 2,048 channels, one piece)
        pool.pack(name, dst, bytes, move |_, out| {
            if second.is_some() {
                let made = tile.pack(source.bytes(), second.as_deref())?;
                if made.len() != out.len() {
                    return Err("incorrect paired tile size".into());
                }
                out.copy_from_slice(&made);
            } else {
                matrix.rows(source.bytes().get(at..at + bytes).ok_or("weight tile outside matrix")?, 0, out);
            }
            super::finite_piece(out)
        })?;
    }
    Ok(())
}

// Keep the pack/transfer boundary usable without a device for host checks.
// TODO(rusty-bends-overhaul): Every physical weight is loaded once, entirely within its assigned owner.
fn stream(plan: &DecodePlan, token: bool, store: &SafetensorsStore, spec: &ModelSpec, [hbm, sram]: [Span; 2], link: &Link) -> Result<()> {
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
    let (cos, sin) = packer.build_rope_tables(KV_CHUNK as usize)?;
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
                expert_bank(store, spec, &tile.weight)?.ok_or("this step takes stacked experts only")?,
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
    link.pool(|pool| {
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
            let data = match name {
                "rope_c" => Source::from(&cos[..]),
                "rope_s" => Source::from(&sin[..]),
                _ if matches!(split_layer(name), Some((_, "EW12" | "EW3"))) => {
                    Source::mapped(experts.remove(name).ok_or_else(|| format!("unbound expert bank {name}"))?)
                }
                // The two vocabulary matrices are mapped verbatim, never a packer allocation.
                "W_lm" | "embed_table" => vocabulary(name, packer.pack_weight(name)?)?,
                _ => packer.pack_weight(name)?.into(),
            };
            if tiles.is_empty() {
                let size = data.bytes().len() as u64;
                if size != bank.bytes() {
                    return Err(format!("{name}: packed {size} bytes, planned {}", bank.bytes()).into());
                }
                place(pool, name, bank, data, name == "embed_table")?;
            } else {
                matrices(&packer, pool, name, bank, tiles, data).map_err(|e| format!("packing {name}: {e}"))?;
            }
        }
        Ok(())
    })?;
    if !matrices_by_name.is_empty() {
        return Err("unbound direct weight tiles".into());
    }
    Ok(())
}

fn vocabulary<'env>(name: &str, data: Cow<'env, [u8]>) -> Result<Source<'env>> {
    match data {
        Cow::Borrowed(src) => Ok(Source::mapped(src)),
        Cow::Owned(_) => Err(format!("expected a mapped BF16 source for {name}").into()),
    }
}

/// A weight as it is; `finite`: checked like the matrices (the embedding rows and copies of those).
fn place<'env>(pool: &Pool<'_, 'env>, name: &str, dst: Span, data: Source<'env>, finite: bool) -> Result<()> {
    if !finite {
        return pool.copy(name, dst, data);
    }
    pool.pack(name, dst, 2, move |at, out| {
        crate::engine::direct_load::packing::read(&data.bytes()[at..][..out.len()], out);
        super::finite_piece(out)
    })
}

#[cfg(test)]
mod tests;

pub(super) mod packed;
