//! Lossless compressed BF16 weights (LBF16) on a card stage: which matrices, and how they unpack.
//!
//! Opt-in v7 storage. Only complete BF16 NK matrices in the manifest are packed.
//! Norms, biases, the padded indexer score matrix and FP32-output router stay raw.
//! Routed MXFP4 pools are unchanged. A cache error never changes this policy.

use super::stage_loader::{MtpWeightsPlan, StageArenaPlan, StageFormats};
use crate::engine::lbf16::{cache::*, codec::*, kernel::*, stream::*};
use crate::engine::nemochonk::{
    experts::weights::{HeadWeightsPlan, LayoutCursor, SpanSlice},
    spec::{NemoChonkSpec, TensorDtype, TensorSpec},
};
use crate::safetensors::SafetensorsStore;
use crate::synapse::recipe_cache::Sha256;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(super) mod admission;
mod inline;
pub(super) mod policy;
mod prepare;
mod products;
pub(super) mod programs;
pub(super) mod trunk;

const BANK: u64 = crate::engine::nemochonk::experts::wide::SRAM_BANK_BUDGET_BYTES;

// TODO(rusty-bends-overhaul): each full-K tile and its tail are 128-column aligned and fit one bank.
fn width(n: u32, k: u32) -> Result<u32, String> {
    if k == 0 || !k.is_multiple_of(128) || n == 0 || !n.is_multiple_of(128) {
        return Err(format!("invalid LBF16 NK [{n},{k}]"));
    }
    let w = BANK / (2 * u64::from(k)) / 128 * 128;
    if w == 0 {
        return Err("LBF16 tile exceeds bank".into());
    }
    Ok(n.min(w as u32))
}

const SECOND_BANK: u64 = crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES - MAX_SRAM_BANK_BYTES;

// TODO(rusty-bends-overhaul): score tiles divide a complete score block and fit either bank without splitting K.
pub(super) fn tile_width(n: u32, k: u32, head: bool) -> Result<u32, String> {
    if !head {
        return width(n, k);
    }
    width(n, k)?;
    let mut tile = super::decode_stage_join::HEAD_F32_COL_BLOCK;
    while tile >= 128 {
        if n.is_multiple_of(tile) && 2 * u64::from(k) * u64::from(tile) <= SECOND_BANK.min(MAX_SRAM_BANK_BYTES) {
            return Ok(tile);
        }
        tile /= 2;
    }
    Err("no aligned score tile fits SRAM".into())
}

// TODO(rusty-bends-overhaul): keep both spans inside the allocated sparse arena. Each score tile fits both banks.
fn unpack_banks(sram: Span) -> Result<Lbf16SramPlan, String> {
    let left = MAX_SRAM_BANK_BYTES;
    let right = crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES
        .checked_sub(left)
        .filter(|&size| size >= BANK)
        .ok_or("insufficient unpack SRAM")?;
    Lbf16SramPlan::from_banks([
        sram.subspan(0, left).map_err(|e| e.to_string())?,
        sram.subspan(left, right).map_err(|e| e.to_string())?,
    ])
}

fn matrix_slab(n: u32, k: u32, head: bool) -> Result<u64, String> {
    Lbf16MatrixSpans::slab_bytes_for_nk(n, k, tile_width(n, k, head)?)
}

fn slab(n: u32, k: u32) -> Result<u64, String> {
    matrix_slab(n, k, false)
}

pub(super) fn head_plan(spec: &NemoChonkSpec, f: &StageFormats) -> Result<HeadWeightsPlan, String> {
    let mut h = HeadWeightsPlan::from_spec_with_precision(spec, f.target_head)?;
    if f.lbf16_head {
        h.output_w.bytes = matrix_slab(h.vocab_size, h.dim, true)?;
        h.total_bytes = h
            .output_w
            .offset
            .checked_add(h.output_w.bytes)
            .ok_or("head slab overflow")?;
    }
    Ok(h)
}

// TODO(rusty-bends-overhaul): recompute each enclosing slice from its compact children, preserving the raw pool headroom.
fn place(cur: &mut LayoutCursor, s: &mut SpanSlice, bytes: u64) -> Result<(), String> {
    (s.offset, s.bytes) = cur.alloc(bytes)?;
    Ok(())
}
fn keep(cur: &mut LayoutCursor, s: &mut SpanSlice) -> Result<(), String> {
    let bytes = s.bytes;
    place(cur, s, bytes)
}

pub(super) fn mtp_plan(spec: &NemoChonkSpec, f: &StageFormats) -> Result<MtpWeightsPlan, String> {
    let mut p = MtpWeightsPlan::with_formats(spec, f.draft_head, f.drafter_layers)?;
    if !f.lbf16_drafter {
        return Ok(p);
    }
    if p.layers.len() != 1 || p.draft_groups.is_some() || p.draft_shortlist.is_some() {
        return Err("LBF16 drafter requires one MTP layer and full BF16 head".into());
    }
    let d = u32::try_from(spec.dim).map_err(|_| "MTP dimension")?;
    let mut cur = LayoutCursor::new();
    keep(&mut cur, &mut p.norm_e)?;
    keep(&mut cur, &mut p.norm_h)?;
    place(
        &mut cur,
        &mut p.linear,
        slab(d, d.checked_mul(2).ok_or("MTP linear width")?)?,
    )?;
    keep(&mut cur, &mut p.norm)?;
    for (slice, l) in &mut p.layers {
        let mut layer = LayoutCursor::new();
        let a = &mut l.attn;
        let q = a.n_heads.checked_mul(a.head_dim).ok_or("MTP q width")?;
        let kv = a.n_kv_heads.checked_mul(a.head_dim).ok_or("MTP kv width")?;
        let mut ac = LayoutCursor::new();
        keep(&mut ac, &mut a.mixer_norm_w)?;
        place(&mut ac, &mut a.wq, slab(q, d)?)?;
        place(&mut ac, &mut a.wk, slab(kv, d)?)?;
        place(&mut ac, &mut a.wv, slab(kv, d)?)?;
        place(&mut ac, &mut a.wo, slab(d, q)?)?;
        let i = a.indexer.as_mut().ok_or("missing MTP indexer")?;
        let mut ic = LayoutCursor::new();
        keep(&mut ic, &mut i.q_input_norm_w)?;
        keep(&mut ic, &mut i.q_input_norm_b)?;
        for s in [&mut i.wq_b, &mut i.wk] {
            let n = u32::try_from(s.bytes / (2 * u64::from(d))).map_err(|_| "indexer width")?;
            place(&mut ic, s, slab(n, d)?)?;
        }
        keep(&mut ic, &mut i.weights_proj_pad)?;
        keep(&mut ic, &mut i.k_norm_w)?;
        keep(&mut ic, &mut i.k_norm_b)?;
        i.total_bytes = ic.total_bytes();
        place(&mut ac, a.indexer_slice.as_mut().ok_or("indexer slice")?, i.total_bytes)?;
        a.total_bytes = ac.total_bytes();
        place(&mut layer, &mut l.attn_slice, a.total_bytes)?;
        let m = &mut l.moe;
        let extra = l.moe_slice.bytes.checked_sub(m.total_bytes).ok_or("MTP MoE headroom")?;
        let mut mc = LayoutCursor::new();
        if let Some(s) = &mut m.shortcut_norm_w {
            keep(&mut mc, s)?
        }
        for s in [&mut m.ffn_norm_w, &mut m.gate_w, &mut m.router_biases] {
            keep(&mut mc, s)?
        }
        place(&mut mc, &mut m.down_proj_w, slab(m.latent_dim, d)?)?;
        keep(&mut mc, &mut m.latent_norm_w)?;
        place(&mut mc, &mut m.up_proj_w, slab(d, m.latent_dim)?)?;
        place(&mut mc, &mut m.shared_w1, slab(m.shared_hidden_dim, d)?)?;
        place(&mut mc, &mut m.shared_w2, slab(d, m.shared_hidden_dim)?)?;
        for s in [&mut m.w1_codes, &mut m.w1_scales, &mut m.w2_codes, &mut m.w2_scales] {
            keep(&mut mc, s)?
        }
        m.total_bytes = mc.total_bytes();
        place(
            &mut layer,
            &mut l.moe_slice,
            m.total_bytes.checked_add(extra).ok_or("MoE size")?,
        )?;
        l.total_bytes = layer.total_bytes();
        place(&mut cur, slice, l.total_bytes)?;
    }
    p.total_bytes = cur.total_bytes();
    Ok(p)
}

pub(super) fn authenticate(f: &StageFormats, dir: &Path) -> Result<(), String> {
    if f.lbf16_head || f.lbf16_drafter || f.lbf16_trunk {
        if (f.lbf16_drafter || f.lbf16_trunk)
            && std::env::var("GAUDIUM_NEMO_NO_DECODE_CACHE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            return Err("LBF16 trunk and drafter require the decode cache".into());
        }
        load_lbf16_4e_elf(dir).map_err(|e| e.to_string())?;
        load_lbf16_tile_join_elf(dir).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Packed {
    pub(super) banks: Lbf16SramPlan,
    matrices: BTreeMap<u64, Lbf16UploadedMatrix>,
    join: Span,
    reserved: u64,
    pub(super) trunk: [u64; 5],
    pub(super) head: u64,
    pub(super) input: u64,
    pub(super) attention: u64,
    pub(super) latent: u64,
    pub(super) shared: u64,
}

impl Packed {
    pub(super) fn sram_bytes(&self) -> u64 {
        self.banks.banks().iter().map(|bank| bank.bytes()).sum()
    }
    pub(super) fn resident(&self) -> u64 {
        self.matrices.values().map(|m| m.hbm_bytes()).sum()
    }
    pub(super) fn reserved(&self) -> u64 {
        self.reserved
    }
    pub(super) fn traffic(&self) -> u64 {
        self.trunk.iter().sum::<u64>() + self.head + self.input + self.attention + self.latent + self.shared
    }
}

pub(super) fn join_bytes(spec: &NemoChonkSpec, f: &StageFormats) -> Result<u64, String> {
    let head = if f.lbf16_head {
        spec.vocab_size.checked_mul(8).ok_or("head join")?
    } else {
        0
    };
    let draft = if f.lbf16_drafter {
        let mtp = spec.mtp.as_ref().ok_or("MTP config")?;
        let largest = spec
            .dim
            .max(spec.n_heads.checked_mul(spec.head_dim).ok_or("MTP Q width")?)
            .max(mtp.dsa.n_heads.checked_mul(mtp.dsa.head_dim).ok_or("MTP index width")?)
            .max(spec.moe.shared_hidden_dim().map_err(|e| e.to_string())?)
            .max(spec.moe.expert_latent_dim);
        largest.checked_mul(1024).ok_or("MTP join")?
    } else {
        0
    };
    let old = head.max(draft).checked_mul(2).ok_or("join overflow")?;
    Ok(if f.lbf16_trunk {
        old.max(trunk::workspace(spec)?)
    } else {
        old
    })
}

// TODO(rusty-bends-overhaul): bind the full source digest, checkpoint, geometry and ABI to every validated v7 entry.
fn cached(
    dir: &Path,
    checkpoint: &[u8; 32],
    name: &str,
    raw: &[u8],
    n: u32,
    k: u32,
    head: bool,
    audited: Option<(u64, u64)>,
) -> Result<MappedLbf16Tiled, String> {
    let tile = tile_width(n, k, head)?;
    if u64::from(n) * u64::from(k) != raw.len() as u64 / 2 || raw.len() % 2 != 0 {
        return Err(format!("wrong BF16 length for {name}"));
    }
    let mut hash = Sha256::new();
    hash.update(checkpoint);
    hash.update(raw);
    let key = CacheKey::for_sources(&hash.finalize(), name, n, k, tile, TileLayout::Nk, &[(name, raw)]);
    let path = cache_file_path(dir, &key);
    let map = || load_mapped_tiled(&path, &key).map_err(|e| format!("{name}: {e}"));
    let mapped = if let Some(hit) = map()? {
        hit
    } else {
        let t = encode_tiled_4e_bf16_le_bytes_with(
            raw,
            n as usize,
            k as usize,
            tile as usize,
            if audited.is_some() {
                None
            } else {
                Some(&tile_max_esc_pairs)
            },
            |_| {},
        )?;
        if let Some((reserved, _)) = audited {
            if t.total_aligned_hbm_bytes() != reserved {
                return Err(format!("changed LBF16 size for {name}"));
            }
            t.validate().map_err(|e| e.to_string())?;
        } else {
            Lbf16MatrixSpans::check_tiled_fits_slab(&t, n, k, tile)?;
        }
        store_tiled(&path, &key, &t).map_err(|e| format!("{name}: {e}"))?;
        drop(t);
        map()?.ok_or("LBF16 entry disappeared after creation")?
    };
    check_mapping(&mapped, n, k, head, audited)?;
    Ok(mapped)
}

// TODO(rusty-bends-overhaul): both fresh and mapped entries match the admitted geometry, aligned bytes and active reads.
fn check_mapping(m: &MappedLbf16Tiled, n: u32, k: u32, head: bool, audited: Option<(u64, u64)>) -> Result<(), String> {
    let tile = tile_width(n, k, head)?;
    let Some((bytes, reads)) = audited else {
        return Lbf16MatrixSpans::check_mapped_fits_slab(m, n, k, tile);
    };
    if (m.rows, m.cols, m.tile_extent, m.layout) != (n, k, tile, TileLayout::Nk)
        || m.total_aligned_hbm_bytes() != bytes
        || m.tiles.len() != n.div_ceil(tile) as usize
        || m.tiles.iter().any(|t| u64::from(t.n_esc) > t.weight_count() / 2)
        || m.tiles
            .iter()
            .map(|t| t.weight_count() / 2 * 3 + 256 + 8 * u64::from(t.n_esc))
            .sum::<u64>()
            != reads
    {
        return Err("changed indexed LBF16 projection".into());
    }
    Ok(())
}

// NemoChonk checkpoints use params.json and a consolidated index. Each matrix
// also binds every byte of the actual shard slice, including on a cache hit.
fn checkpoint(dir: &Path) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"nemochonk-nk-v1");
    for file in [
        "params.json",
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ] {
        let path = dir.join(file);
        let data = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if file != "params.json" && e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        h.update(file.as_bytes());
        h.update_u64(data.len() as u64);
        h.update(&data);
    }
    Ok(h.finalize())
}

pub(super) type Prepared = BTreeMap<String, MappedLbf16Tiled>;

// TODO(rusty-bends-overhaul): admit all selected sources, validate every tile and pin before opening a stage.
pub(super) fn prepare(f: &StageFormats, spec: &NemoChonkSpec, dir: &Path) -> Result<Prepared, String> {
    let mut entries = vec![];
    if f.lbf16_trunk {
        for b in &spec.blocks {
            trunk::block(spec, b, f.raw_ffn, &mut LayoutCursor::new(), &mut entries, false)?;
        }
    }
    prepare_entries(f, spec, dir, &entries, 1)
}

pub(super) fn prepare_stage(a: &StageArenaPlan, spec: &NemoChonkSpec, dir: &Path) -> Result<Prepared, String> {
    let mut f = a.formats.clone();
    f.lbf16_head &= a.head.is_some();
    f.lbf16_drafter &= a.mtp.is_some();
    prepare_entries(&f, spec, dir, &a.trunk, a.world_size)
}

// Borrow single, unpadded matrices directly from the validated shard mapping.
// TODO(rusty-bends-overhaul): every source byte belongs to the declared tensor, with zero padding only after the last source.
fn source<'a>(store: &'a SafetensorsStore, e: &trunk::Entry) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let size = e.tensor.bytes().map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    for s in &e.source {
        check_source(store, s)?;
        let data = store
            .tensor_bytes(&s.name)
            .map_err(|e| e.to_string())?
            .ok_or("missing trunk weight")?;
        if data.len() as u64 != s.bytes().map_err(|e| e.to_string())? {
            return Err(format!("changed trunk weight {}", s.name));
        }
        if e.source.len() == 1 && data.len() as u64 == size {
            return Ok(std::borrow::Cow::Borrowed(data));
        }
        if data.len() > (size as usize).saturating_sub(raw.len()) {
            return Err("trunk source overrun".into());
        }
        if raw.is_empty() {
            raw.reserve_exact(size as usize);
        }
        raw.extend_from_slice(data);
    }
    raw.resize(size as usize, 0);
    Ok(std::borrow::Cow::Owned(raw))
}

fn prepare_entries(
    f: &StageFormats,
    spec: &NemoChonkSpec,
    dir: &Path,
    entries: &[trunk::Entry],
    stages: usize,
) -> Result<Prepared, String> {
    if !f.lbf16_head && !f.lbf16_drafter && !f.lbf16_trunk {
        return Ok(Prepared::new());
    }
    let store = SafetensorsStore::open(dir).map_err(|e| e.to_string())?;
    let fingerprint = checkpoint(dir)?;
    let cache = default_cache_dir(dir);
    let mut jobs: Vec<_> = entries.iter().filter(|e| !e.raw).map(|e| (&e.tensor, Some(e))).collect();
    jobs.extend(head_and_drafter(f, spec)?.into_iter().map(|t| (t, None)));
    prepare::matrices(
        &jobs, stages,
        |(t, entry)| t.bytes().map_err(|e| e.to_string())?
            .checked_mul(if entry.is_some() { 4 } else { 3 }).ok_or_else(|| "packing budget".into()),
        |&(t, entry)| {
            let (n, k) = dimensions(t)?;
            let owned;
            let (raw, audited) = if let Some(e) = entry {
                owned = source(&store, e)?;
                (owned.as_ref(), trunk::size(spec, t)?)
            } else {
                check_source(&store, t)?;
                let raw = store.tensor_bytes(&t.name).map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("missing {}", t.name))?;
                (raw, None)
            };
            let m = cached(&cache, &fingerprint, &t.name, raw, n, k, t.name == spec.output.name, audited)?;
            Ok((t.name.clone(), m))
        },
    )
}

// A checkpoint may carry auxiliary FP8 scales alongside the original BF16 words.
fn head_and_drafter<'a>(f: &StageFormats, spec: &'a NemoChonkSpec) -> Result<Vec<&'a TensorSpec>, String> {
    let mut selected = Vec::new();
    if f.lbf16_head {
        selected.push(&spec.output)
    }
    if f.lbf16_drafter {
        let mtp = spec.mtp_weights.as_ref().ok_or("MTP weights")?;
        if mtp.layers.len() != 1 {
            return Err("LBF16 requires one MTP layer".into());
        }
        let l = &mtp.layers[0];
        let a = &l.attention;
        let i = a.indexer.as_ref().ok_or("MTP indexer")?;
        let m = &l.moe;
        for linear in [
            &mtp.linear,
            &a.wq,
            &a.wk,
            &a.wv,
            &a.wo,
            &i.wq_b,
            &i.wk,
            &m.routed_expert_down_proj,
            &m.routed_expert_up_proj,
            &m.shared_w1,
            &m.shared_w2,
        ] {
            selected.push(&linear.weight);
        }
    }
    Ok(selected)
}

// TODO(rusty-bends-overhaul): both the declared matrix and its mapped source contain BF16 words of the same shape.
fn check_source(store: &SafetensorsStore, t: &TensorSpec) -> Result<(), String> {
    dimensions(t)?;
    let meta = store.get(&t.name).map_err(|e| e.to_string())?;
    if meta.dtype != "BF16" || meta.shape != t.shape {
        return Err(format!(
            "{} expected BF16 {:?}, got {} {:?}",
            t.name, t.shape, meta.dtype, meta.shape
        ));
    }
    Ok(())
}

fn dimensions(t: &TensorSpec) -> Result<(u32, u32), String> {
    let [n, k] = t.shape.as_slice() else {
        return Err("LBF16 requires a matrix".into());
    };
    if t.dtype != TensorDtype::Bf16 {
        return Err(format!("{} is not BF16", t.name));
    }
    Ok((
        u32::try_from(*n).map_err(|_| "matrix rows")?,
        u32::try_from(*k).map_err(|_| "matrix columns")?,
    ))
}

pub(super) fn upload(
    arena: &mut StageArenaPlan,
    spec: &NemoChonkSpec,
    mut ready: Prepared,
    session: &mut DagSession,
    buf: ResidentBuffer,
    sram: Span,
    live: &crate::live_report::LiveReporter,
) -> Result<(), String> {
    use crate::engine::direct_load;
    let Some(join) = arena.packed_join else { return Ok(()) };
    let root = buf.span();
    let banks = unpack_banks(sram)?;
    if !banks.is_sram() {
        return Err("LBF16 requires the stage SRAM banks".into());
    }
    direct_load::Card {
        session,
        buffers: &[buf],
        lease: None,
        live,
    }
    .load_with_threads(1, |link| {
        link.pool(|pool| {
            bind_manifest(arena, spec, root, banks, join.bind(root)?, |t, dst, n, k| {
                let matrix = ready.remove(&t.name).ok_or("missing prepared matrix")?;
                check_mapping(&matrix, n, k, t.name == spec.output.name, indexed_size(spec, t)?)?;
                let (spans, end) = Lbf16MatrixSpans::subspan_validated_mapped(dst, 0, matrix)?;
                if end > dst.bytes() {
                    return Err("LBF16 slab overrun".into());
                }
                spans.pack_into_pool(&t.name, pool).map_err(|e| e.to_string())
            })?;
            if !ready.is_empty() {
                return Err("unused LBF16 matrix".into());
            }
            Ok(())
        })
    })
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn indexed_size(spec: &NemoChonkSpec, t: &TensorSpec) -> Result<Option<(u64, u64)>, String> {
    Ok(spec
        .lossless_sizes
        .get()
        .map(|r| r.as_ref().map_err(Clone::clone))
        .transpose()?
        .and_then(|m| m.get(&t.name).copied()))
}

fn bind_manifest(
    arena: &mut StageArenaPlan,
    spec: &NemoChonkSpec,
    root: Span,
    banks: Lbf16SramPlan,
    join: Span,
    mut upload: impl FnMut(&TensorSpec, Span, u32, u32) -> Result<Lbf16UploadedMatrix, String>,
) -> Result<(), String> {
    let mut matrices = BTreeMap::new();
    let mut reserved = 0u64;
    let mut load = |t: &TensorSpec, dst: Span| -> Result<u64, String> {
        let (n, k) = dimensions(t)?;
        if indexed_size(spec, t)?.map_or(matrix_slab(n, k, t.name == spec.output.name)?, |v| v.0) != dst.bytes() {
            return Err(format!("invalid LBF16 slab for {}", t.name));
        }
        reserved = reserved.checked_add(dst.bytes()).ok_or("packed slab total")?;
        let uploaded = upload(t, dst, n, k)?;
        let read = uploaded
            .tiles()
            .iter()
            .map(|t| t.e4().bytes() + t.low().bytes() + t.lut().bytes() + u64::from(t.n_esc()) * 8)
            .sum();
        if matrices.insert(dst.address(), uploaded).is_some() {
            return Err("duplicate packed weight".into());
        }
        Ok(read)
    };
    let mut trunk = [0u64; 5];
    for e in arena.trunk.iter().filter(|e| !e.raw) {
        trunk[e.part] += load(&e.tensor, e.dst.bind(root)?)?;
    }
    let mut head = 0;
    if arena.head.is_some() && arena.formats.lbf16_head {
        let (s, h) = arena.head.as_ref().ok_or("missing shared LM head")?;
        head = load(&spec.output, h.output_w.bind(s.bind(root)?)?)?;
    }
    let (mut input, mut attention, mut latent, mut shared) = (0, 0, 0, 0);
    if arena.mtp.is_some() && arena.formats.lbf16_drafter {
        let (s, p) = arena.mtp.as_ref().ok_or("MTP arena")?;
        let w = p.bind(s.bind(root)?)?;
        let mtp = spec.mtp_weights.as_ref().ok_or("MTP weights")?;
        if w.layers.len() != mtp.layers.len() {
            return Err("MTP layer count changed".into());
        }
        input = load(&mtp.linear.weight, w.linear)?;
        for (l, t) in w.layers.iter().zip(&mtp.layers) {
            let a = &t.attention;
            let i = a.indexer.as_ref().ok_or("indexer")?;
            let iw = l.attn.indexer.as_ref().ok_or("indexer weights")?;
            for (matrix, dst) in [
                (&a.wq, l.attn.wq),
                (&a.wk, l.attn.wk),
                (&a.wv, l.attn.wv),
                (&a.wo, l.attn.wo),
                (&i.wq_b, iw.wq_b),
                (&i.wk, iw.wk),
            ] {
                attention += load(&matrix.weight, dst)?;
            }
            let m = &t.moe;
            latent += load(&m.routed_expert_down_proj.weight, l.moe.down_proj_w)?;
            latent += load(&m.routed_expert_up_proj.weight, l.moe.up_proj_w)?;
            shared += load(&m.shared_w1.weight, l.moe.shared_w1)?;
            shared += load(&m.shared_w2.weight, l.moe.shared_w2)?;
        }
    }
    arena.packed = Some(Arc::new(Packed {
        banks,
        matrices,
        trunk,
        reserved,
        join,
        head,
        input,
        attention,
        latent,
        shared,
    }));
    Ok(())
}

#[cfg(test)]
pub(super) fn fixture(arena: &mut StageArenaPlan, spec: &NemoChonkSpec, root: Span, sram: Span) {
    let join = arena.packed_join.unwrap().bind(root).unwrap();
    bind_manifest(arena, spec, root, unpack_banks(sram).unwrap(), join, |t, dst, n, k| {
        Ok(Lbf16UploadedMatrix::zero_escape_fixture(
            dst,
            n,
            k,
            tile_width(n, k, t.name == spec.output.name)?,
        ))
    })
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::super::stage_loader::{FormatSettings, FormatVars};
    use super::*;
    use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;

    #[test]
    fn lbf16_auxiliary_scales_preserve_bf16_only() {
        let f = StageFormats {
            lbf16_head: true,
            lbf16_drafter: true,
            ..StageFormats::BF16
        };
        let mut spec = nano_spec_for_tests();
        let linear = &mut spec.mtp_weights.as_mut().unwrap().linear;
        linear.scale = Some(linear.weight.clone());
        let tensors = head_and_drafter(&f, &spec).unwrap();
        assert_eq!(tensors.len(), 12);
        assert!(tensors.iter().all(|t| dimensions(t).is_ok()));
        for dtype in [TensorDtype::Fp8E4m3, TensorDtype::U8, TensorDtype::F32] {
            let mut t = tensors[1].clone();
            t.dtype = dtype;
            assert!(dimensions(&t).is_err());
        }
        if let Some(paths) = std::env::var_os("GAUDIUM_NEMOCHONK_DIR") {
            for path in std::env::split_paths(&paths) {
                let spec = NemoChonkSpec::from_dir(&path).unwrap();
                let store = SafetensorsStore::open(&path).unwrap();
                let tensors = head_and_drafter(&f, &spec).unwrap();
                assert_eq!(tensors.len(), 12);
                for t in tensors {
                    check_source(&store, t).unwrap();
                    assert_eq!(
                        store.tensor_bytes(&t.name).unwrap().unwrap().len() as u64,
                        t.bytes().unwrap()
                    );
                }
                eprintln!(
                    "checked 12 BF16 matrices dim={} auxiliary_scale={}",
                    spec.dim,
                    spec.mtp_weights.as_ref().unwrap().linear.scale.is_some()
                );
            }
        }
    }

    #[test]
    fn lbf16_options_roundtrip_and_fail_closed() {
        let spec = nano_spec_for_tests();
        let dir = std::env::temp_dir().join(format!("nc-pins-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        authenticate(&StageFormats::BF16, &dir).unwrap();
        for trunk in ["0", "1"] {
            for head in ["0", "1"] {
                for draft in ["0", "1"] {
                    let opts = FormatSettings {
                        lbf16_head: Some(head.into()),
                        lbf16_drafter: Some(draft.into()),
                        lbf16_trunk: Some(trunk.into()),
                        ..Default::default()
                    };
                    let worker = FormatSettings::from_fields(opts.fields().map(str::to_owned));
                    assert_eq!(opts, worker);
                    let f = StageFormats::resolve(&spec, worker.vars()).unwrap();
                    assert_eq!(f.lbf16_trunk, trunk == "1");
                    assert_eq!((f.lbf16_head, f.lbf16_drafter), (head == "1", draft == "1"));
                    if !f.lbf16_head && !f.lbf16_drafter && !f.lbf16_trunk {
                        continue;
                    }
                    assert!(authenticate(&f, &dir).is_err());
                    std::fs::write(dir.join(LBF16_4E_KERNEL_FILE), b"corrupt").unwrap();
                    assert!(authenticate(&f, &dir).is_err());
                    assert!(
                        StageFormats::resolve(
                            &spec,
                            FormatVars {
                                fp8: Some("1"),
                                draft_head: Some("full-fp8"),
                                ..opts.vars()
                            }
                        )
                        .is_err()
                    );
                    assert!(
                        StageFormats::resolve(
                            &spec,
                            FormatVars {
                                draft_head: Some("full-fp8"),
                                ..opts.vars()
                            }
                        )
                        .is_err()
                    );
                    if let Some(k) = std::env::var_os("GAUDIUM_KERNELS") {
                        authenticate(&f, Path::new(&k)).unwrap()
                    }
                }
            }
        }
        for bad in ["true", "2", "fp8"] {
            assert!(
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        lbf16_trunk: Some(bad),
                        ..Default::default()
                    }
                )
                .is_err()
            );
            assert!(
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        lbf16_head: Some(bad),
                        ..Default::default()
                    }
                )
                .is_err()
            );
            assert!(
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        lbf16_drafter: Some(bad),
                        ..Default::default()
                    }
                )
                .is_err()
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lbf16_exact_slab_is_canonical_on_miss_and_hit() {
        let dir = std::env::temp_dir().join(format!("nc-audited-v7-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let mut t = nano_spec_for_tests().output;
        let (n, k) = (1024u32, 1024u32);
        t.shape = vec![n.into(), k.into()];
        let mut raw = vec![0u8; 2 * (n * k) as usize];
        for (i, w) in raw.chunks_exact_mut(2).enumerate() {
            w[1] = if i % 64 == 0 {
                16 + ((i / 64) % 80) as u8
            } else {
                (i % 16) as u8
            };
        }
        let (bytes, reads) = trunk::measure(&t, &raw, false).unwrap();
        assert!(slab(n, k).unwrap() < bytes && reads <= bytes && bytes < raw.len() as u64);
        let load = |size| cached(&dir, &[1; 32], &t.name, &raw, n, k, false, size);
        assert!(load(None).is_err());
        assert!(load(Some((bytes + 128, reads))).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        for _ in 0..2 {
            let mapped = load(Some((bytes, reads))).unwrap();
            assert_eq!(mapped.total_aligned_hbm_bytes(), bytes);
            let words = decode_tiled_to_nk_ref(&mapped.to_owned_tiled()).unwrap();
            assert!(
                words
                    .iter()
                    .zip(raw.chunks_exact(2))
                    .all(|(&word, b)| word.to_le_bytes() == b)
            );
        }
        assert!(load(Some((bytes, reads + 8))).is_err());
        assert!(load(None).is_err());
        assert!(trunk::measure(&t, &raw[2..], false).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lbf16_maximum_bank_width_and_partial_tail() {
        for (n, k) in [(262144, 5632), (262144, 3072), (11264, 8192), (3072, 128), (128, 3072)] {
            let w = width(n, k).unwrap();
            assert!(w.is_multiple_of(128) && w <= n && 2 * u64::from(w) * u64::from(k) <= BANK);
            assert!(w == n || 2 * u64::from(w + 128) * u64::from(k) > BANK);
            assert_eq!((n % w) % 128, 0);
        }
        assert!(width(128, 0).is_err());
        assert!(width(1, 1024).is_err());
        assert!(width(128, 131072).is_err());
    }

    #[test]
    fn lbf16_trunk_raw_exceptions_require_valid_tiles() {
        let bytes = (0..1024).flat_map(|i| [0, i as u8]).collect::<Vec<_>>();
        assert!(tile_excess("w1", 0, &[&bytes], 0).unwrap().is_some());
        assert!(tile_excess("w1", 0, &[&bytes], 1024).unwrap().is_none());
        for n in [0, 1, 4, bytes.len() - 2] {
            assert!(tile_excess("w1", 0, &[&bytes[..n]], 0).is_err());
        }
    }

    #[test]
    fn score_tiles_respect_score_and_bank_boundaries() {
        use g2cf_exec::arena::{Arena, SRAM_BYTES};
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let banks = unpack_banks(sram).unwrap().banks();
        assert!(!banks[0].overlaps(banks[1]));
        let end = banks[0].bytes() + banks[1].bytes();
        assert_eq!(end, crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES);
        assert!(unpack_banks(sram.subspan(0, end - 128).unwrap()).is_err());
        for (n, k, cols) in [(262144, 3072, 2048), (262144, 5632, 2048), (640, 4096, 128)] {
            assert_eq!(tile_width(n, k, true).unwrap(), cols);
            assert!(4096u32.is_multiple_of(cols));
            assert!(banks.iter().all(|b| 2 * u64::from(k) * u64::from(cols) <= b.bytes()));
        }
        assert!(tile_width(129, 3072, true).is_err());
    }

    #[test]
    fn lbf16_cache_cold_reload_and_projection_identity() {
        let dir = std::env::temp_dir().join(format!("nc-v7-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let (n, k) = (11392, 1024);
        let mut weights = (0..n * k)
            .map(|i| 0x3c00 + ((i * 31) % 1024) as u16)
            .collect::<Vec<_>>();
        for i in (0..weights.len()).step_by(1021) {
            weights[i] = 0xbdf1
        }
        let mut raw = weights.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let read = |src: &[u8], id| cached(&dir, &[id; 32], "output.weight", src, n, k, true, None);
        let cold = read(&raw, 1).unwrap();
        let entries = || {
            std::fs::read_dir(&dir)
                .unwrap()
                .map(|f| f.unwrap().path())
                .collect::<Vec<_>>()
        };
        assert_eq!(entries().len(), 1);
        let file = entries().pop().unwrap();
        let hot = read(&raw, 1).unwrap();
        assert_eq!(cold.shard.as_bytes(), hot.shard.as_bytes());
        let mut tiled = hot.to_owned_tiled();
        let restored = decode_tiled_to_nk_ref(&tiled).unwrap();
        assert_eq!(restored, weights);
        let dot = |row: &[u16]| {
            row.iter().enumerate().fold(0f32, |sum, (i, &b)| {
                crate::fp8::bf16_to_f32(b).mul_add((i as i32 % 7 - 3) as f32, sum)
            })
        };
        for (a, b) in weights.chunks_exact(k as usize).zip(restored.chunks_exact(k as usize)) {
            assert_eq!(dot(a).to_bits(), dot(b).to_bits());
            assert_eq!(crate::fp8::f32_to_bf16_rne(dot(a)), crate::fp8::f32_to_bf16_rne(dot(b)));
        }
        tiled.tiles.swap(0, 1);
        assert!(tiled.validate().is_err());
        tiled.tiles.swap(0, 1);
        tiled.tiles[1].tile_offset = n;
        assert!(tiled.validate().is_err());
        let mut bad = hot.to_owned_tiled();
        bad.tiles[0].encoded.esc_data[0] = u32::MAX;
        assert!(bad.validate().is_err());
        drop(hot);
        drop(cold);
        raw[193] ^= 1;
        read(&raw, 1).unwrap();
        read(&raw, 2).unwrap();
        assert_eq!(entries().len(), 3);
        raw[193] ^= 1;
        let mut bytes = std::fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(file, bytes).unwrap();
        assert!(read(&raw, 1).is_err());
        let noise = (0..n * k).flat_map(|i| [0, (i % 256) as u8]).collect::<Vec<_>>();
        assert!(read(&noise, 1).is_err());
        assert_eq!(entries().len(), 3);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
