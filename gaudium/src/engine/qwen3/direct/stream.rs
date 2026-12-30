//! The bytes of a Qwen3 load on their way to the card: weights, scales and tables.
//!
//! Model-byte adapters. Reuse the standard loader's activation scales,
//! per-channel weight tables, vocabulary map, and serial table cache.
use super::{
    layout::{Feed, Layout},
    ModelSpec, Result,
};
use crate::engine::{
    direct_fp8,
    direct_load::{
        host::{fp8_cached, fp8_entry_name, packing_stage},
        packing::{in_memory, read, sending},
        Bank, Card, Link, Pool,
    },
    fp8_graph::{kept_in_bf16, split_layer_name, FP8_MATRIX_SUFFIXES},
    fp8_pack::ExtPacker,
    packer::WeightPacker,
    qwen3::{direct::Drafter, spec::{dflash2::{self, DFlash2}, dspine::{self, DSpine}}},
    step_opts::StepOpts,
};
use crate::safetensors::SafetensorsStore;
use crate::hostmem::Stage;
use crate::synapse::upload::ChunkHeads;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

// The target's first RMSNorm rounds the incremented BF16 weight before
// the product. A later add+norm takes its own unmodified coefficient.
// TODO(rusty-bends-overhaul): only the single-use L0 target weight folds.
fn offset_scale(bytes: &[u8], width: u64) -> Result<Vec<u8>> {
    if bytes.len() as u64 != width {
        return Err("invalid input norm width".into());
    }
    let mut out = Vec::with_capacity(bytes.len());
    for word in bytes.chunks_exact(2) {
        let x = crate::fp8::bf16_to_f32(u16::from_le_bytes(word.try_into()?));
        if !x.is_finite() {
            return Err("nonfinite input norm coefficient".into());
        }
        out.extend_from_slice(&crate::fp8::f32_to_bf16_rne(1.0 + x).to_le_bytes())
    }
    Ok(out)
}

/// Optional on-disk caches that [`Weights::upload`] maps rather than building in anonymous RAM.
#[derive(Clone, Copy, Default)]
pub(super) struct HostCaches<'a> {
    /// Target FP8 matrix cache (`--fp8-cache` / `GAUDIUM_FP8_CACHE`).
    pub quant: Option<&'a Path>,
    /// Recipe and DSpine serial-table cache (`--cache-dir`, `None` when `--no-cache`).
    pub recipe: Option<&'a Path>,
    /// Drafter checkpoint directory (`None` without a drafter).
    pub draft_dir: Option<&'a Path>,
    /// Drafter FP8 activation-scale table path (`--draft-fp8-act`), whose parent holds cached
    /// DSpine FP8 matrices.
    pub draft_act: Option<&'a Path>,
}

/// Output and input dimensions `(n, k)` of one target dense FP8 matrix `L<layer>_<suffix>`,
/// matching [`ExtPacker::plan`].
fn fp8_matrix_dims(spec: &ModelSpec, layer: usize, suffix: &str) -> Option<(u64, u64)> {
    let hid = spec.hidden;
    let attn = spec.is_full_attention_layer(layer);
    let mlp_inter = if spec.is_moe() {
        spec.shared_expert_intermediate
    } else {
        spec.intermediate
    };
    match suffix {
        "W_gate" | "W_up" => Some((mlp_inter, hid)),
        "W_down" => Some((hid, mlp_inter)),
        "W_qg" if attn => Some((spec.qg_dim(), hid)),
        "W_k" | "W_v" if attn => Some((spec.kv_dim(), hid)),
        "W_o" if attn => Some((hid, spec.n_heads * spec.head_dim)),
        "W_qkvz" if !attn => Some((spec.gdn_qkvz_dim(), hid)),
        "W_o" if !attn => Some((hid, spec.gdn_v_heads * spec.gdn_v_dim)),
        _ => None,
    }
}

/// Whether `dir` holds a cached `dspine-tables-*.bin` file of exact length `bytes` that
/// `SerialTables::cached` can map.
fn has_dspine_tables_cache(dir: Option<&Path>, bytes: u64) -> bool {
    let Some(dir) = dir else { return false };
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { return false };
        name.starts_with("dspine-tables-")
            && name.ends_with(".bin")
            && entry.metadata().is_ok_and(|m| m.is_file() && m.len() == bytes)
    })
}

/// Whether `dir` holds a valid cached DSpine FP8 matrix `{base}-*.w8` + `.scale` of shape `[n, k]`.
fn has_dspine_fp8_cache(dir: Option<&Path>, base: &str, n: u64, k: u64) -> bool {
    let Some(dir) = dir else { return false };
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let prefix = format!("{base}-");
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { return false };
        let Some(stem) = name.strip_suffix(".w8") else { return false };
        stem.starts_with(&prefix) && fp8_cached(Some(dir), stem, n, k)
    })
}

/// `[bytes_held_until_sent, extra_scratch_while_making]` for one target weight `name` of `bytes`
/// bytes that [`Weights::pack`] allocates on the host heap; `None` when the tensor is borrowed
/// directly from a mapped checkpoint or cache file.
// TODO(rusty-bends-overhaul): every target weight for which `Weights::pack` produces `Cow::Owned`
// returns `Some([bytes, beside])` with `bytes == layout.fields[name].bytes`.
fn target_owned_weight(
    name: &str,
    bytes: u64,
    spec: &ModelSpec,
    quant_cache: Option<&Path>,
) -> Option<[u64; 2]> {
    if name == "L0_w_in" && spec.norm_plus1 {
        return Some([bytes, 0]);
    }
    if matches!(name, "embed_table" | "W_lm" | "w_final") {
        return None;
    }
    if matches!(name, "norm_ones" | "zero_slot") {
        return Some([bytes, 0]);
    }
    if crate::engine::lm_head::is_fp8_tensor(name) {
        if name == crate::engine::lm_head::FP8_NAME {
            let entry = match spec.lm_head {
                crate::engine::lm_head::LmHeadPrecision::Fp8Amax => format!("{name}_amax"),
                _ => name.to_owned(),
            };
            return (!fp8_cached(quant_cache, &entry, spec.vocab, spec.hidden))
                .then_some([bytes, spec.vocab.saturating_mul(4)]);
        }
        return Some([bytes, 0]);
    }
    let (Some(layer), suffix) = split_layer_name(name)? else {
        return Some([bytes, 0]);
    };
    if matches!(suffix, "W_router" | "W_sgate" | "w_in" | "w_post") {
        return None;
    }
    if spec.is_moe() && matches!(suffix, "EW12" | "EW3") {
        // Routed experts are never read from `--fp8-cache` (`ExtPacker::fp8_matrix_as`).
        let rows = if suffix == "EW12" {
            2u64.saturating_mul(spec.n_experts).saturating_mul(spec.moe_intermediate)
        } else {
            spec.n_experts.saturating_mul(spec.hidden)
        };
        let beside = if spec.fp8_experts_at(layer) {
            rows.saturating_mul(4)
        } else {
            0
        };
        return Some([bytes, beside]);
    }
    if FP8_MATRIX_SUFFIXES.contains(&suffix) {
        let kept = kept_in_bf16(&spec.bf16_sites, name);
        if spec.fp8_weights && !kept {
            let entry = fp8_entry_name(spec, name);
            if let Some((n, k)) = fp8_matrix_dims(spec, layer, suffix) {
                if fp8_cached(quant_cache, &entry, n, k) {
                    return None;
                }
                return Some([bytes, n.saturating_mul(4)]);
            }
            return Some([bytes, 0]);
        }
        if spec.fp8_quantized {
            // Native block-FP8 checkpoint dequantised to BF16 in host memory.
            return Some([bytes, 0]);
        }
        if spec.is_moe() && matches!(suffix, "W_gate" | "W_up" | "W_down") {
            return Some([bytes, 0]);
        }
        if (suffix == "W_qg" && spec.attn_gate)
            || suffix == "W_v"
            || (suffix == "W_qkvz" && (spec.fp8_weights || spec.is_moe()))
        {
            return Some([bytes, 0]);
        }
        return None;
    }
    Some([bytes, 0])
}

/// The host-memory steps of [`Weights::upload`] (`Stage`s), derived from `l`, `spec`, `drafter`,
/// on-disk caches and `threads` ([`load_threads`](crate::engine::direct_load::packing::load_threads)).
// TODO(rusty-bends-overhaul): every owned weight, RoPE table, scale copy and drafter buffer
// allocated during `Weights::pack` is accounted for at or above its concurrent host-RAM peak.
pub(super) fn weight_steps(
    l: &Layout,
    spec: &ModelSpec,
    drafter: Option<&Drafter>,
    caches: HostCaches<'_>,
    threads: usize,
) -> Vec<Stage> {
    let emitted = super::emitted(spec);
    let send = sending(threads);
    let ropes_bytes: u64 = ["rope_c", "rope_s"]
        .into_iter()
        .filter_map(|n| l.fields.get(n))
        .map(|f| f.bytes)
        .sum();
    let mut scale_sources: BTreeSet<&str> = BTreeSet::new();
    let mut derived_bytes = 0u64;
    for (name, feed) in &l.constants {
        if let Feed::Derived(d) = feed {
            scale_sources.extend(d.sources());
            if let Some(f) = l.fields.get(name) {
                derived_bytes = derived_bytes.saturating_add(f.bytes);
            }
        }
    }
    let kept_scales: u64 = scale_sources
        .iter()
        .filter_map(|n| l.fields.get(*n))
        .map(|f| f.bytes)
        .sum();

    let mut pool_owned: Vec<[u64; 2]> = Vec::new();
    for (name, feed) in &l.constants {
        if !matches!(feed, Feed::Plain)
            || dspine::is_drafter_weight(name)
            || dflash2::is_drafter_weight(name)
            || matches!(name.as_str(), "rope_c" | "rope_s")
        {
            continue;
        }
        let Some(field) = l.fields.get(name) else { continue };
        if let Some(item) = target_owned_weight(name, field.bytes, &emitted, caches.quant) {
            pool_owned.push(item);
        }
    }

    // DFlash2 uploads inside the same `Pool` right behind the target loop.
    if matches!(drafter, Some(Drafter::DFlash2(_))) {
        let gguf = caches.draft_dir.is_some_and(crate::gguf::dflash2::is_dflash_gguf);
        for (name, feed) in &l.constants {
            if !matches!(feed, Feed::Plain) || !dflash2::is_drafter_weight(name) {
                continue;
            }
            let Some(field) = l.fields.get(name) else { continue };
            match name.as_str() {
                "rope128_c" | "rope128_s" => {
                    // `rope128_tables` builds both f32 tables while converting one to bytes.
                    pool_owned.push([field.bytes, field.bytes.saturating_mul(2)]);
                }
                "df_nofix" => pool_owned.push([field.bytes, 0]),
                _ if matches!(
                    name.rsplit_once('_').map(|(_, s)| s),
                    Some("w" | "base0" | "base1")
                ) =>
                {
                    pool_owned.push([field.bytes, 0]);
                }
                _ if gguf => pool_owned.push([field.bytes, 0]),
                _ => {}
            }
        }
    }

    let beside = ropes_bytes.saturating_add(kept_scales);
    let mut main_stage = packing_stage(
        "converting and sending weights and RoPE tables",
        pool_owned,
        beside,
        threads,
    );
    let rope_peak = ropes_bytes.saturating_mul(2).saturating_add(send);
    let derived_peak = beside.saturating_add(derived_bytes).saturating_add(send);
    main_stage.scratch = main_stage.scratch.max(rope_peak).max(derived_peak);
    let mut steps = vec![main_stage];

    // DSpine runs inside `link.pool` while `ropes` and `up.copies` stay alive.
    if let Some(Drafter::DSpine(dc)) = drafter {
        let tables_bytes = dc.vocab.saturating_mul(dc.rank).saturating_mul(6);
        let tables_cached = has_dspine_tables_cache(caches.recipe, tables_bytes);
        let tables_kept = if tables_cached { 0 } else { tables_bytes };
        let fw_bytes = (dc.nl as u64)
            .saturating_mul(dc.hidden)
            .saturating_mul(dc.rank)
            .saturating_mul(4);
        let tables_build = if tables_cached {
            0
        } else {
            let concat_peak = if caches.recipe.is_some() {
                tables_bytes.saturating_mul(2)
            } else {
                tables_bytes
            };
            tables_bytes.saturating_add(fw_bytes).max(concat_peak)
        };
        let f8_dir = caches.draft_act.and_then(Path::parent).or(caches.draft_dir);
        let mut max_single = 0u64;
        let mut ds_kn: Vec<[u64; 2]> = Vec::new();
        for (name, feed) in &l.constants {
            if !matches!(feed, Feed::Plain) || !dspine::is_drafter_weight(name) {
                continue;
            }
            let Some(field) = l.fields.get(name) else { continue };
            if l.kn.contains_key(name) {
                ds_kn.push([field.bytes, 0]);
            }
            match name.as_str() {
                "rope128_c" | "rope128_s" => {
                    max_single = max_single.max(field.bytes.saturating_mul(3));
                }
                "ds_W_lmd" => {
                    if dc.nvd > 0 && dc.nvd < emitted.vocab {
                        max_single = max_single
                            .max(dc.nvd.saturating_mul(emitted.hidden).saturating_mul(2));
                    }
                }
                "ds_W_lmd_f8" => {
                    let subset = if dc.nvd > 0 && dc.nvd < emitted.vocab {
                        dc.nvd.saturating_mul(emitted.hidden).saturating_mul(2)
                    } else {
                        0
                    };
                    let quant = if has_dspine_fp8_cache(f8_dir, "ds_W_lmd", dc.nvd, emitted.hidden)
                    {
                        0
                    } else {
                        dc.nvd.saturating_mul(emitted.hidden).saturating_mul(3)
                    };
                    max_single = max_single.max(subset.saturating_add(quant));
                }
                n if n.ends_with("_f8") => {
                    let base = &n[..n.len() - 3];
                    let scale_bytes = l
                        .fields
                        .get(&format!("{n}s"))
                        .map_or(0, |f| f.bytes);
                    let rows = scale_bytes / 4;
                    let cached = rows > 0
                        && field.bytes % rows == 0
                        && has_dspine_fp8_cache(f8_dir, base, rows, field.bytes / rows);
                    if !cached {
                        max_single = max_single.max(field.bytes.saturating_mul(3));
                    }
                }
                _ => {}
            }
        }
        let ds_kn_live = if ds_kn.is_empty() {
            0
        } else {
            in_memory(ds_kn, threads).saturating_sub(send)
        };
        let dspine_scratch = beside
            .saturating_add(send)
            .saturating_add(tables_build.max(tables_kept.saturating_add(max_single)))
            .saturating_add(ds_kn_live);
        steps.push(Stage {
            what: "preparing and sending the DSpine drafter weights",
            keeps: 0,
            scratch: dspine_scratch,
        });
    }

    steps
}

/// The weight files of a load, opened and checked before the card is asked for ([`direct_load::WeightFiles`]
/// for the families whose drafters are files alone).
///
/// [`direct_load::WeightFiles`]: crate::engine::direct_load::WeightFiles
pub(super) struct Checkpoints {
    pub model: SafetensorsStore,
    draft: Option<DraftFiles>,
}

enum DraftFiles {
    DSpine(PathBuf, dspine::DSpineCfg, SafetensorsStore),
    DFlash2(dflash2::DFlash2Cfg, SafetensorsStore),
}

impl Checkpoints {
    /// `draft`: the drafter and its checkpoint.
    pub(super) fn open(model: &Path, draft: Option<(&Path, &Drafter)>, spec: &ModelSpec, verbose: bool) -> Result<Self> {
        let spec = &super::emitted(spec);
        let model = crate::engine::qwen3::open_weights(model, None, verbose)?;
        let draft = draft.map(|(path, d)| {
            Ok::<_, String>(match d {
                Drafter::DSpine(_) => {
                    let (cfg, store) = DSpine::open(path, spec)?.into_files()?;
                    DraftFiles::DSpine(path.to_path_buf(), cfg, store)
                }
                Drafter::DFlash2(_) => {
                    let (cfg, store) = DFlash2::open(path, spec)?.into_files()?;
                    DraftFiles::DFlash2(cfg, store)
                }
            })
        });
        Ok(Self { model, draft: draft.transpose()? })
    }

    /// Asked with the card open, before the first copy.
    // TODO(rusty-bends-overhaul): no tensor is copied from a file that is not the one whose header was checked.
    pub(super) fn unchanged(&self) -> Result<()> {
        let draft = self.draft.as_ref().map(|d| match d {
            DraftFiles::DSpine(_, _, store) | DraftFiles::DFlash2(_, store) => store,
        });
        Ok(std::iter::once(&self.model).chain(draft).try_for_each(SafetensorsStore::unchanged).map_err(|e| e.to_string())?)
    }
}

// TODO(rusty-bends-overhaul): upload uses the validated snapshot and the planned BF16 blocks.
pub(super) fn upload_scales(
    cfg: &crate::engine::EngineConfig, model: &ModelSpec,
) -> std::result::Result<BTreeMap<String, crate::fp8::ActScale>, String> {
    use crate::engine::fp8_pack::{act_path_of, q3_scales};
    if !model.fp8_weights {
        return Ok(BTreeMap::new());
    }
    let path = act_path_of(cfg);
    let (act, kept) = q3_scales(&path, &cfg.model_dir, &super::emitted(model))?;
    if kept != model.bf16_sites {
        return Err(format!("{} changed its BF16 sites after planning", path.display()));
    }
    Ok(act)
}

pub(super) struct Weights<'a> {
    pub live: &'a crate::live_report::LiveReporter,
    pub files: Checkpoints,
    /// The drafter. A DFusion seed has none and uploads the target alone.
    pub draft: Option<&'a Drafter>,
    /// The drafter's activation table, where one was named.
    pub draft_act: Option<&'a Path>,
    pub act: BTreeMap<String, crate::fp8::ActScale>,
    pub quant: Option<&'a Path>,
    pub cache: Option<&'a Path>,
    /// The positions of the load, and its context.
    pub rope: (&'a crate::engine::rope::RopePlan, u64),
    pub verbose: bool,
}
/// Names the weights of a layout, each once.
struct Uploader<'p, 'env> {
    pool: &'p Pool<'p, 'env>,
    layout: &'env Layout,
    slab: Span,
    pending: BTreeSet<String>,
    copies: BTreeMap<String, Vec<f32>>,
    scales: BTreeSet<String>,
    written: u64,
    /// The model's norm weights are offsets from one (`ModelSpec::norm_plus1`).
    offset: bool,
}
impl<'env> Uploader<'_, 'env> {
    /// The place of a weight that was not named before.
    fn place(&mut self, name: &str, bytes: u64) -> Result<Span> {
        let f = self.layout.fields.get(name).ok_or_else(|| format!("missing packed field {name}"))?;
        let inside = f.offset.checked_add(f.bytes).is_some_and(|end| end <= self.layout.weight_bytes);
        if f.bytes != bytes || !inside || !self.pending.remove(name) {
            return Err(format!("upload {name}: got {bytes} need {}, not fresh or outside weights", f.bytes).into());
        }
        self.written += f.bytes;
        Ok(self.slab.subspan(f.offset, f.bytes)?)
    }
    fn put(&mut self, name: &str, data: Cow<'env, [u8]>) -> Result<()> {
        let dst = self.place(name, data.len() as u64)?;
        if self.scales.contains(name) {
            self.copies.insert(
                name.into(),
                direct_fp8::scales(&data).map_err(|e| format!("{name}: {e}"))?,
            );
        }
        if name == "L0_w_in" && self.offset {
            self.pool.copy(name, dst, offset_scale(&data, self.layout.hidden_row())?)
        } else if let Some(&(k, n)) = self.layout.kn.get(name) {
            self.pool.pack_kn(name, dst, data, Bank { k: k as usize, n: n as usize, count: 1, code: 2 }, |_| Ok(()))
        } else if let Some(b) = self.layout.banks.get(name) {
            self.pool.pack_kn(name, dst, data, Bank { k: b.k, n: b.n, count: b.count, code: b.code }, |_| Ok(()))
        } else {
            self.pool.copy(name, dst, data)
        }
    }
    /// [`Self::put`] for bytes that do not outlive the call.
    fn put_now(&mut self, name: &str, data: &[u8]) -> Result<()> {
        if self.scales.contains(name) || self.layout.kn.contains_key(name) || self.layout.banks.contains_key(name) {
            return self.put(name, Cow::Owned(data.to_vec()));
        }
        let dst = self.place(name, data.len() as u64)?;
        self.pool.copy_now(name, dst, data)
    }
    /// [`Self::put`] of a matrix that goes up as it is, with the first bytes of its chunks. Waits
    /// until they are taken.
    // TODO(rusty-bends-overhaul): every head comes from the bytes that went up, each chunk once.
    fn put_sampled(&mut self, name: &str, data: &'env [u8]) -> Result<ChunkHeads> {
        const STEP: usize = dspine::LM_HEADS_STEP;
        const WIDTH: usize = dspine::LM_HEADS_WIDTH;
        let dst = self.place(name, data.len() as u64)?;
        let (taken, heads) = std::sync::mpsc::channel();
        self.pool.pack(name, dst, STEP, move |at, out| {
            read(&data[at..][..out.len()], out);
            let heads: Vec<u8> = out.chunks(STEP).flat_map(|c| &c[..c.len().min(WIDTH)]).copied().collect();
            taken.send((at, heads)).map_err(|e| e.to_string())
        })?;
        let mut parts: Vec<(usize, Vec<u8>)> = heads.iter().collect();
        parts.sort_unstable_by_key(|p| p.0);
        let heads = parts.into_iter().flat_map(|p| p.1).collect();
        ChunkHeads::taken(data, STEP, WIDTH, heads).ok_or_else(|| format!("{name} was not read whole").into())
    }
    // TODO(rusty-bends-overhaul): the two projections occupy one whole
    // checkpoint-backed weight in order, with no transform or padding.
    fn concat(&mut self, name: &str, parts: &[&'env [u8]]) -> Result<()> {
        if !name.ends_with("_W_qkvz") || self.scales.contains(name) || parts.len() != 2 || parts.iter().any(|b| b.is_empty()) {
            return Err(format!("invalid Direct split input {name}").into());
        }
        let dst = self.place(name, parts.iter().map(|b| b.len() as u64).sum())?;
        let mut at = 0;
        for &part in parts {
            self.pool.copy(name, dst.subspan(at, part.len() as u64)?, part)?;
            at += part.len() as u64;
        }
        Ok(())
    }
    fn derived(&mut self) -> Result<()> {
        let get = |k: &str| {
            self.copies
                .get(k)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("missing scale: {k}"))
        };
        let mut values = vec![];
        for (name, feed) in &self.layout.constants {
            let bytes = match feed {
                Feed::Derived(d) => d.bytes(get)?,
                Feed::Plain => continue,
            };
            values.push((name, bytes));
        }
        for (name, bytes) in values {
            self.put(name, Cow::Owned(bytes))?;
        }
        if let Some(k) = self.pending.first() {
            return Err(format!("uninitialized weight {k}").into());
        }
        Ok(())
    }
}

impl Weights<'_> {
    pub(super) fn upload(
        self,
        s: &mut DagSession,
        slab: ResidentBuffer,
        l: &Layout,
        spec: &ModelSpec,
        lease: &crate::engine::shared::lease::Lease,
    ) -> Result<()> {
        let place = slab.span();
        Card { session: s, buffers: &[slab], lease: Some(lease), live: self.live }.load(|link| self.pack(place, l, spec, link))
    }

    fn pack(self, slab: Span, l: &Layout, spec: &ModelSpec, link: &Link) -> Result<()> {
        let begin = Instant::now();
        let source = self.draft.map_or("K=0", Drafter::name);
        let spec = &super::emitted(spec);
        self.files.unchanged()?;
        let Checkpoints { model: store, draft: files } = self.files;
        if self.draft.is_some() == l.seed {
            return Err("Direct layout and drafter checkpoint disagree".into());
        }
        let (mut draft, mut blocks) = (None, None);
        match (files, self.draft) {
            (Some(DraftFiles::DSpine(path, cfg, store)), Some(Drafter::DSpine(dc))) => {
                let mut own = DSpine::of(cfg, store);
                let opt = StepOpts {
                    draft_fp8: Some(dc.fp8),
                    draft_fp8_act: self.draft_act.map(Path::to_path_buf),
                    ..StepOpts::default()
                };
                let conf = own.configure(spec, &path, &opt)?;
                if (own.cfg.fp8, own.cfg.fp8_head, own.cfg.nvd) != (dc.fp8, dc.fp8_head, dc.nvd) {
                    return Err("incompatible drafter precisions".into());
                }
                if self.verbose {
                    eprintln!("[gaudium] Direct DSpine: {conf}");
                }
                draft = Some(own);
            }
            (Some(DraftFiles::DFlash2(cfg, store)), Some(Drafter::DFlash2(_))) => blocks = Some(DFlash2::of(cfg, store)),
            (None, None) => {}
            _ => return Err("the drafter's files are not those of the load".into()),
        }
        let ext = ExtPacker::new(&store, spec, self.act, self.quant.map(Path::to_path_buf)).with_fp8_experts();
        let mut packer = WeightPacker::new(&store, spec);
        packer.ext = Some(&ext);
        // FP8 K/V: the keys and queries take their scales from the layer's norm weights. The
        // values take none (V / 2).
        packer.kv8 = l.kv8();
        // TODO(rusty-bends-overhaul): the FP8 key and query scales leave room for the gain of
        // every form of positions a request of this load can take.
        let (rope, ctx) = self.rope;
        packer.rope_gain = rope.gain(ctx);
        let ropes = crate::engine::packer::rope_tables(rope.rope(crate::engine::rope::Positions::Native), l.program() as usize)?;
        link.pool(|pool| {
            let mut up = Uploader {
                pool,
                layout: l,
                slab,
                pending: l.constants.keys().cloned().collect(),
                copies: BTreeMap::new(),
                scales: BTreeSet::new(),
                written: 0,
                offset: spec.norm_plus1,
            };
            let mut weights = BTreeMap::new();
            for (name, feed) in &l.constants {
                match feed {
                    Feed::Derived(d) => {
                        up.scales.extend(d.sources().into_iter().map(str::to_owned));
                    }
                    Feed::Plain => {
                        weights.insert(name.clone(), l.fields[name].bytes);
                    }
                }
            }
            let mut heads = None;
            for name in weights.keys() {
                if dspine::is_drafter_weight(name) || dflash2::is_drafter_weight(name) {
                    // TODO(rusty-bends-overhaul): a seed never reads a drafter weight.
                    if self.draft.is_none() {
                        return Err(format!("drafter weight {name} in a DFusion seed layout").into());
                    }
                    continue;
                }
                if !spec.fp8_weights && name.ends_with("_W_qkvz") {
                    if let Some(parts) = packer.concat_parts(name)? {
                        up.concat(name, &parts)?;
                        continue;
                    }
                }
                let data = match name.as_str() {
                    "rope_c" => Cow::Borrowed(ropes.0.as_slice()),
                    "rope_s" => Cow::Borrowed(ropes.1.as_slice()),
                    _ => packer
                        .pack_weight(name)
                        .map_err(|e| format!("target weight {name}: {e}"))?,
                };
                match data {
                    Cow::Borrowed(bytes) if draft.is_some() && name == dspine::lm_heads_source(spec) => {
                        heads = Some(up.put_sampled(name, bytes)?);
                    }
                    data => up.put(name, data)?,
                }
            }
            if self.verbose {
                eprintln!(
                    "[gaudium] Direct {source}: target bytes={} time={:.3}",
                    up.written,
                    begin.elapsed().as_secs_f64()
                );
            }
            if let Some(draft) = draft.as_mut() {
                draft.stream_weights(
                    spec,
                    &packer,
                    self.cache,
                    &weights,
                    l.program(),
                    self.verbose,
                    heads.as_ref(),
                    |name, data| up.put_now(name, data).map_err(|e| e.to_string()),
                )?;
            }
            if let Some(blocks) = &blocks {
                for name in weights.keys().filter(|n| dflash2::is_drafter_weight(n)) {
                    up.put(name, blocks.pack(name, l.program())?)?;
                }
            }
            up.derived()?;
            if self.verbose {
                eprintln!("[gaudium] Direct {source}: complete bytes={} time={:.3}", up.written, begin.elapsed().as_secs_f64());
            }
            Ok(())
        })
    }
}
/// The files of a load, which `run` opens ahead of the grant (`the_places_that_read_a_checkpoint_are_known` holds
/// it to that): a damaged header is refused, and so is a file that changed while the load waited for the card.
#[cfg(test)]
#[test]
fn a_damaged_or_changed_checkpoint_is_refused() {
    use crate::engine::direct_load::up_to_the_grant::file;
    let dir = std::env::temp_dir().join(format!("gaudium-q3-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (spec, path) = (super::tests::model_35b(false), dir.join("model.safetensors"));
    let open = || Checkpoints::open(&dir, None, &spec, false);
    let sound = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    for (bytes, want) in [(file("{", 4), "json"), (file(sound, 3), "out of range"), (vec![0; 3], "too small")] {
        std::fs::write(&path, bytes).unwrap();
        let e = open().err().unwrap().to_string();
        assert!(e.contains("open safetensors") && e.contains(want), "{e}");
    }
    std::fs::write(&path, file(sound, 4)).unwrap();
    let files = open().unwrap();
    files.unchanged().unwrap();
    // (longer by a byte, so that it is noticed whatever the clock of the file system does)
    std::fs::write(&path, file(sound, 5)).unwrap();
    assert!(files.unchanged().unwrap_err().to_string().contains("changed after its header was checked"));
    std::fs::remove_dir_all(&dir).unwrap();
}
#[cfg(test)]
#[test]
fn input_scale_rounds_once_before_the_product() {
    let mut b = vec![0u8; 10240];
    for (i, (w, _)) in [(0x3b80u16, 0x3f80u16), (0x3c40, 0x3f82), (0xbf80, 0)]
        .iter()
        .enumerate()
    {
        b[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
    }
    let result = offset_scale(&b, 10240).unwrap();
    assert_eq!(&result[..6], &[0x80, 0x3f, 0x82, 0x3f, 0, 0]);
    assert!(offset_scale(&b[2..], 10240).is_err());
    b[1] = 0x7f;
    assert!(offset_scale(&b, 10240).is_err());
}

/// The products decide which weights go to the card transposed. For the 27B those are the ones a
/// list named before, at every precision and context.
#[test]
fn the_27b_transposes_the_weights_it_always_did() -> Result<()> {
    let listed = |name: &str| match name {
        n if n.starts_with('L') && n.ends_with("_W_ba") => Some((5120, 128)),
        "ds_PW" => Some((1024, 1536)),
        n if n.strip_prefix("ds_W").is_some_and(|x| matches!(x, "0" | "1" | "2" | "3" | "4")) => Some((512, 5120)),
        _ => None,
    };
    for fp8 in [false, true] {
        for long in [false, true] {
            let (s, mut d) = super::tests::model(fp8);
            if long {
                super::plan_context(&mut d, super::LONG)?;
            }
            let l = Layout::plan(&super::graphs(&s, &d), true)?;
            let want: BTreeMap<_, _> = l.fields.keys().filter_map(|n| Some((n.clone(), listed(n)?))).collect();
            assert!(want.len() > 6);
            assert_eq!(l.kn, want, "fp8={fp8} long={long}");
        }
    }
    Ok(())
}

/// The packer gives every weight of the 35B's layout at the size the layout keeps for it, in both
/// precisions: one recurrent layer, one attention layer and what no layer owns.
#[test]
#[ignore = "requires the Qwen3.6-35B-A3B checkpoint in GAUDIUM_MODEL, no card"]
fn the_35b_packs_the_weights_of_its_layout() -> Result<()> {
    use crate::fp8::ActScale;
    let model = std::path::PathBuf::from(std::env::var("GAUDIUM_MODEL")?);
    let store = crate::engine::qwen3::open_weights(&model, None, false)?;
    for fp8 in [false, true] {
        let spec = super::emitted(&super::tests::model_35b(fp8));
        let l = Layout::plan_seed_ctx(&super::seed_graphs(&spec, super::program_context(262_144)), true, 262_144, false)?;
        let sites = (0..spec.n_layers).flat_map(|l| ["h", "core", "h2", "ms"].map(|s| (format!("L{l}_{s}"), ActScale { k: 1, amax: 20.0, rms: 1.0 })));
        let ext = ExtPacker::new(&store, &spec, sites.collect(), None).with_fp8_experts();
        let mut packer = WeightPacker::new(&store, &spec);
        packer.ext = Some(&ext);
        let own = |name: &str| super::layout::layer(name).is_none_or(|l| matches!(l, 0 | 3));
        let (mut copies, mut sources, mut count) = (BTreeMap::new(), BTreeSet::new(), 0);
        for (name, feed) in &l.constants {
            match feed {
                Feed::Derived(d) if own(name) => sources.extend(d.sources().into_iter().map(str::to_owned)),
                _ => (),
            }
        }
        for (name, feed) in l.constants.iter().filter(|(n, _)| (own(n) || sources.contains(*n)) && !n.starts_with("rope_")) {
            if matches!(feed, Feed::Plain) {
                let start = Instant::now();
                let data = packer.pack_weight(name).map_err(|e| format!("{name}: {e}"))?;
                assert_eq!(data.len() as u64, l.fields[name].bytes, "{name} fp8={fp8}");
                if let Some(b) = l.banks.get(name) {
                    let took = start.elapsed();
                    let bank = Bank { k: b.k, n: b.n, count: b.count, code: b.code };
                    bank.rows(&data, 0, &mut vec![0; data.len()]);
                    eprintln!("fp8={fp8} {name}: {} MiB in {took:.2?}, {:.2?} with its transposition", data.len() >> 20, start.elapsed());
                }
                if sources.contains(name) {
                    copies.insert(name.clone(), direct_fp8::scales(&data).map_err(|e| format!("{name}: {e}"))?);
                }
                count += 1;
            }
        }
        for (name, feed) in l.constants.iter().filter(|(n, _)| own(n)) {
            if let Feed::Derived(d) = feed {
                let bytes = d.bytes(|k| copies.get(k).map(Vec::as_slice).ok_or_else(|| format!("missing scale: {k}")))?;
                assert_eq!(bytes.len() as u64, l.fields[name].bytes, "{name}");
                count += 1;
            }
        }
        eprintln!("fp8={fp8}: {count} weights");
    }
    Ok(())
}
