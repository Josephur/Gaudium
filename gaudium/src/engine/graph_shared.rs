//! Handling shared by the Synapse graph engines (Gemma 4, Inkling 2) and the lane runtimes of
//! every graph family (Gemma 4, Inkling 2, Qwen3, Qwen4).
//!
//! Only model-independent plumbing lives here: the enqueue-ahead gate and step-bucket ladder,
//! opening SynapseAI and the recipe cache, compiling a recipe onto the shared workspace, exact
//! binding selection, the one-scalar staging copies, the on-card sampler parameter upload, the
//! decode rates of a report, the `/slots` lane view, and the token hand-over of a lane request.
//! Attention, recurrence, routing, tensor layout and state movement stay with each model.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::core::lanes::LaneTable;
use crate::engine::{EngineConfig, LaneView};
use crate::sampler::DevSampleParams;
use crate::synapse::device::{CompileSession, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;

use crate::vision::vit::VisionTower;
use crate::vision::{PreparedImage, PromptLayout, VisionReport, VisionSpec};

/// Both Qwen graph engines use the same vision tower. Each engine still
/// owns the position tables and splice rules for its decoder.
#[derive(Default)]
pub(super) struct VisionRequestState {
    pub pending: Vec<PreparedImage>,
    pub last_report: Option<VisionReport>,
    pub last_layout: Option<PromptLayout>,
}

impl VisionRequestState {
    pub(super) fn clear_published(&mut self) {
        self.last_report = None;
        self.last_layout = None;
    }

    pub(super) fn set_images(
        &mut self,
        tower: &VisionTower,
        images: Vec<PreparedImage>,
    ) -> Result<(), String> {
        for (k, img) in images.iter().enumerate() {
            if img.n_patches() as u64 > tower.max_patches() {
                return Err(format!(
                    "image {k} has {} patches; the vision tower was planned for {} (--vision-max-patches)",
                    img.n_patches(), tower.max_patches()
                ));
            }
        }
        self.pending = images;
        Ok(())
    }

    pub(super) fn read_embeddings(
        &self,
        dev: &HpuDevice,
        tower: Option<&VisionTower>,
    ) -> Result<Vec<u8>, String> {
        let (Some(tower), Some(layout)) = (tower, &self.last_layout) else {
            return Err("no image request has run on this engine".into());
        };
        tower.read_embeddings(dev, layout.image_tokens())
    }
}

pub(super) fn plan_vision(
    spec: &crate::model_spec::ModelSpec,
    cfg: &EngineConfig,
    validate: impl FnOnce() -> Result<(), String>,
) -> Result<Option<VisionTower>, String> {
    let max_patches = cfg.vision_plan_patches();
    if max_patches == 0 {
        return Ok(None);
    }
    if !spec.has_vision {
        return Err(
            "image input was requested but this checkpoint has no vision tower (config.json has no vision_config)".into(),
        );
    }
    validate()?;
    let mut vs = VisionSpec::from_model_dir(&cfg.model_dir)?;
    vs.gelu_bf16 = cfg.vision_gelu_bf16;
    VisionTower::plan_with_device(
        vs,
        spec.hidden,
        max_patches,
        cfg.vision_max_tokens,
        &cfg.vision_precompile,
        cfg.vision_device,
        cfg.vision_host_budget_bytes,
    )
    .map(Some)
}

// ============================================================================
// Enqueue-ahead gate and step buckets
// ============================================================================

/// May a request take the enqueue-ahead `K = 0` loop? Decided by `verified/step_ahead.bend`:
/// the card must pick each token itself (`step_card_feeds`: greedy, or sampled with the on-card
/// sampler) and the host must have no turn between steps (`step_host_turn`: teacher forcing,
/// explicit plain loop, or a host re-check such as `sample_check`).
pub fn step_ahead_allowed_for(
    switch: bool,
    sampled: bool,
    card_sampler: bool,
    forced: bool,
    plain: bool,
    recheck: bool,
) -> bool {
    crate::verified::step_ahead_allowed(
        switch,
        crate::verified::step_card_feeds(sampled, card_sampler),
        crate::verified::step_host_turn(forced, plain, recheck, false),
    )
}

/// May a greedy request take the enqueue-ahead loop? Convenience wrapper over
/// [`step_ahead_allowed_for`].
pub fn greedy_step_ahead_allowed(switch: bool, forced: bool, plain: bool, recheck: bool) -> bool {
    step_ahead_allowed_for(switch, false, false, forced, plain, recheck)
}

/// Decode-step bucket (chunks of the global caches a step reads): the smallest rung of the ladder
/// `1, 2, 3, 4, 6, 8, 12, 16, ...` that holds `need` chunks, capped at `max_chunks`.
// TODO(rusty-bends-overhaul): need.clamp(1, max) <= step_bucket(need, max) <= max_chunks.
pub fn step_bucket(need: u64, max_chunks: u64) -> u64 {
    let need = need.clamp(1, max_chunks);
    let mut p = 1u64;
    loop {
        if p >= need {
            return p.min(max_chunks);
        }
        let mid = p + p / 2;
        if p >= 2 && mid >= need {
            return mid.min(max_chunks);
        }
        p *= 2;
    }
}

/// The decode-step buckets of a context of `max_chunks` chunks (every rung a decode can reach).
pub(in crate::engine) fn step_buckets(max_chunks: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (1..=max_chunks).map(|n| step_bucket(n, max_chunks)).collect();
    v.dedup();
    v
}

// ============================================================================
// SynapseAI session, device and recipe cache
// ============================================================================

pub(crate) fn mib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

/// Loads `libSynapse.so` and reads the driver version recipes are fingerprinted with.
pub(crate) fn load_synapse() -> Result<(Arc<SynapseApi>, String), String> {
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
    let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
    Ok((api, driver_version))
}

/// `--build-cache`: SynapseAI without a device (`None` on the card). The caller binds it before
/// every compiled recipe so recipes drop before the session closes.
pub(crate) fn compile_session(
    api: &Arc<SynapseApi>,
    plan_only: bool,
) -> Result<Option<CompileSession>, String> {
    if !plan_only {
        return Ok(None);
    }
    CompileSession::open(Arc::clone(api))
        .map(Some)
        .map_err(|e| format!("initialize SynapseAI (no device): {e}"))
}

/// Opens the card (none for an off-card cache build).
pub(crate) fn open_device(
    api: &Arc<SynapseApi>,
    cfg: &EngineConfig,
    plan_only: bool,
) -> Result<Option<HpuDevice>, String> {
    if plan_only {
        eprintln!(
            "[gaudium] build-cache: SynapseAI initialized without a device; the card is not opened"
        );
        return Ok(None);
    }
    HpuDevice::open_gaudi2_with_teardown(Arc::clone(api), cfg.teardown_err.clone())
        .map(Some)
        .map_err(|e| format!("open Gaudi 2 device: {e}"))
}

/// `(free, total)` HBM bytes of the opened card (`(0, 0)` without one).
pub(crate) fn hbm_info(dev: Option<&HpuDevice>) -> Result<(u64, u64), String> {
    match dev {
        Some(dev) => dev
            .memory_info()
            .map_err(|e| format!("query HBM info: {e}")),
        None => Ok((0, 0)),
    }
}

/// The recipe cache a load uses (`--no-cache`, `--cache-dir`, or the environment default).
pub(crate) fn recipe_cache(cfg: &EngineConfig, plan_only: bool) -> RecipeCache {
    if cfg.no_cache {
        RecipeCache::disabled()
    } else if let Some(dir) = &cfg.cache_dir {
        RecipeCache::at_dir(dir)
    } else {
        RecipeCache::from_env()
    }
    .for_offcard_build(plan_only)
}

/// Compiles (or loads from the cache) `gb` and binds it to the device's shared workspace.
pub(crate) fn compile_bound(
    gb: &GraphBuilder,
    dev: &HpuDevice,
    cache: &RecipeCache,
    driver_version: &str,
    verbose: bool,
    what: &str,
) -> Result<CompiledRecipe, String> {
    let t0 = Instant::now();
    let mut r = gb
        .compile(Arc::clone(dev.api()), cache, driver_version)
        .map_err(|e| format!("compile {what}: {e}"))?;
    r.bind_shared_workspace(dev)
        .map_err(|e| format!("bind {what} workspace: {e}"))?;
    if verbose {
        eprintln!(
            "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
            r.name,
            r.from_cache,
            mib(r.ws_size),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(r)
}

/// The binding list of `recipe`: every tensor it names, at its address in `pool`.
// TODO(rusty-bends-overhaul): every recipe tensor is bound, and only to an allocated pool buffer.
pub(crate) fn select_exact_bindings(
    recipe: &CompiledRecipe,
    pool: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, u64>, String> {
    let mut exact = BTreeMap::new();
    for t in recipe.tensors() {
        let &addr = pool.get(&t.name).ok_or_else(|| {
            format!(
                "recipe {} requires persistent tensor '{}' which has no allocated HBM buffer",
                recipe.name, t.name
            )
        })?;
        exact.insert(t.name.clone(), addr);
    }
    Ok(exact)
}

// ============================================================================
// Scalar staging and on-card sampler parameters
// ============================================================================

pub(super) fn write_i32s(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    writes: &[(u64, &[i32])],
) -> Result<(), String> {
    let mut transfers = Vec::with_capacity(writes.len());
    let mut off = 0usize;
    let buf = stage.as_mut_slice();
    for &(addr, vals) in writes {
        for (i, v) in vals.iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        transfers.push((off, vals.len() * 4, addr));
        off += (vals.len() * 4).next_multiple_of(64);
    }
    dev.copy_h2d_pinned_batch_sync(stage, &transfers)
        .map_err(|e| format!("spec H2D: {e}"))
}

pub(super) fn read_i32s(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    addr: u64,
    n: usize,
) -> Result<Vec<i32>, String> {
    dev.copy_d2h_pinned_sync(addr, stage, n * 4)
        .map_err(|e| format!("spec D2H: {e}"))?;
    Ok(stage.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

pub(super) fn read_features(
    dev: &HpuDevice,
    feat: u64,
    row: u64,
    spans: &[(u64, u64)],
    media: &str,
) -> Result<Vec<u8>, String> {
    if spans.is_empty() {
        return Err(format!("no {media} request has run on this engine"));
    }
    let mut out = Vec::new();
    for &(col, tokens) in spans {
        let mut b = vec![0u8; (tokens * row) as usize];
        dev.copy_d2h_sync(feat + col * row, &mut b)
            .map_err(|e| format!("read {media} features: {e}"))?;
        out.extend_from_slice(&b);
    }
    Ok(out)
}

pub(crate) fn sync_compute(dev: &HpuDevice, what: &str) -> Result<(), String> {
    // SAFETY: the compute stream is owned by `dev` and alive for its lifetime.
    unsafe { dev.sync_stream(dev.compute_stream()) }.map_err(|e| format!("sync {what}: {e}"))
}

/// Writes one `i32` to `hbm_addr` through the first 4 bytes of `stage`.
#[inline]
pub(crate) fn write_i32_scalar(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    hbm_addr: u64,
    val: i32,
) -> Result<(), String> {
    stage.as_mut_slice()[..4].copy_from_slice(&val.to_le_bytes());
    dev.copy_h2d_pinned_sync(stage, 4, hbm_addr)
        .map_err(|e| format!("write i32 H2D: {e}"))
}

/// Reads one `i32` from `hbm_addr` through the first 4 bytes of `stage`.
#[inline]
pub(crate) fn read_i32_scalar(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    hbm_addr: u64,
) -> Result<i32, String> {
    dev.copy_d2h_pinned_sync(hbm_addr, stage, 4)
        .map_err(|e| format!("read i32 D2H: {e}"))?;
    let b = &stage.as_slice()[..4];
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Applies a final-logit soft cap `cap * tanh(x / cap)` in f32 to a row of BF16 bit patterns, as
/// the reference does, rounding back to BF16 (`cap <= 0`: none).
pub(crate) fn softcap_bf16(words: &mut [u16], cap: f32) {
    if cap > 0.0 {
        let table = softcap_table(cap);
        for bits in words {
            *bits = table[usize::from(*bits)];
        }
    }
}

/// [softcap_bf16] for a row whose arg-max the card took before the cap. The rounding after the cap
/// makes ties of logits that were apart: those that tie with the top but were below it go one
/// BF16 step down, so that a pick from the row is the card's (the lowest index of the highest
/// raw logits).
// TODO(rusty-bends-overhaul): the first arg-max of the row is the same before and after.
pub(crate) fn softcap_bf16_keeping_top(words: &mut [u16], cap: f32) {
    use crate::fp8::bf16_to_f32;
    if cap <= 0.0 {
        return;
    }
    let table = softcap_table(cap);
    let top = words.iter().map(|&w| bf16_to_f32(w)).fold(f32::NEG_INFINITY, f32::max);
    let capped_top = words.iter().map(|&w| bf16_to_f32(table[usize::from(w)])).fold(f32::NEG_INFINITY, f32::max);
    for bits in words {
        let below = bf16_to_f32(*bits) < top;
        *bits = table[usize::from(*bits)];
        if below && bf16_to_f32(*bits) >= capped_top {
            *bits = bf16_below(*bits);
        }
    }
}

/// The next BF16 below a finite one.
fn bf16_below(bits: u16) -> u16 {
    match bits {
        0 | 0x8000 => 0x8001,
        b if b & 0x8000 == 0 => b - 1,
        b => b + 1,
    }
}

/// The soft cap of every BF16 bit pattern, computed once for a cap.
fn softcap_table(cap: f32) -> std::sync::Arc<[u16]> {
    use std::sync::{Arc, Mutex, PoisonError};
    static TABLES: Mutex<Vec<(u32, Arc<[u16]>)>> = Mutex::new(Vec::new());
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, table)) = tables.iter().find(|(c, _)| *c == cap.to_bits()) {
        return table.clone();
    }
    let of = |bits: u16| crate::fp8::f32_to_bf16_rne((crate::fp8::bf16_to_f32(bits) / cap).tanh() * cap);
    let table: Arc<[u16]> = (0..=u16::MAX).map(of).collect();
    tables.push((cap.to_bits(), table.clone()));
    table
}

/// The log-probability entry of `token` from one raw logits row (little-endian BF16) under the
/// request's sampler: the row is soft-capped first when the card wrote it before the cap
/// (`cap > 0`), so the numbers describe the distribution the token was picked from.
pub(crate) fn capped_row_logprob(
    raw: &[u8],
    cap: f32,
    dev: &DevSampleParams,
    token: i32,
    top: u64,
) -> crate::logprobs::TokenLogprob {
    let mut words: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
    softcap_bf16(&mut words, cap);
    crate::logprobs::row_logprobs_u16(&words, dev, token, top)
}

/// Logprobs for an engine whose plain `K = 0` loop synchronises after every launch (Gemma 4,
/// Inkling 2): reads the `vocab`-wide row at `logits_hbm` now and hands `token`'s entry to the
/// request's tap. Nothing is read when the request does not ask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_synced_logprob(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    tap: Option<&crate::logprobs::LogprobTap>,
    logits_hbm: u64,
    vocab: u64,
    cap: f32,
    sp: &DevSampleParams,
    token: i32,
) -> Result<(), String> {
    let Some(tap) = tap else {
        return Ok(());
    };
    let bytes = vocab as usize * 2;
    // TODO(rusty-bends-overhaul): the row copy never runs past the end of the staging buffer
    if bytes > stage.as_slice().len() {
        return Err(format!(
            "logprob readout: a {bytes}-byte row does not fit the {}-byte staging buffer",
            stage.as_slice().len()
        ));
    }
    dev.copy_d2h_pinned_sync(logits_hbm, stage, bytes)
        .map_err(|e| format!("read the logprob row D2H: {e}"))?;
    tap.push(capped_row_logprob(&stage.as_slice()[..bytes], cap, sp, token, tap.top));
    Ok(())
}

/// A lane request's own host pick (sampling penalties, `logit_bias`, a grammar): the shared
/// picker with the request's ledger, and why it failed, if it did. A failed pick ends only its
/// request (as a cancelled one stops), with that reason.
pub(crate) struct LanePick {
    picker: super::host_pick::Picker,
    failed: Option<String>,
}

impl LanePick {
    /// The pick of a request that needs one (`GenParams::host_picked`).
    pub(crate) fn new(params: &crate::engine::GenParams, prompt_len: usize) -> Option<Self> {
        params.host_picked().then(|| Self {
            picker: super::host_pick::Picker::begin(params, prompt_len),
            failed: None,
        })
    }

    pub(crate) fn failed(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    /// Reads the `width`-wide row at `logits_hbm` of a synchronised launch and picks the token
    /// after input position `pos` from it (soft-capped by `cap` first, as the host sampler caps
    /// it), recording its log probabilities from the row as the card wrote it when the request
    /// asks. `None`: the pick failed (a non-finite row, a grammar with no way on), and the
    /// request ends with [`Self::failed`]; a device error is `Err`.
    // TODO(rusty-bends-overhaul): each emitted token of a host-picked lane request is the pick of
    // exactly one row, read at its own input position, and the ledger advances once per pick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn take(
        &mut self,
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
        params: &crate::engine::GenParams,
        logits_hbm: u64,
        width: u64,
        cap: f32,
        sp: &DevSampleParams,
        pos: u64,
    ) -> Result<Option<i32>, String> {
        if self.failed.is_some() {
            return Ok(None);
        }
        let bytes = width as usize * 2;
        if bytes > stage.as_slice().len() {
            return Err(format!(
                "host pick: a {bytes}-byte row does not fit the {}-byte staging buffer",
                stage.as_slice().len()
            ));
        }
        dev.copy_d2h_pinned_sync(logits_hbm, stage, bytes)
            .map_err(|e| format!("read the host pick's row D2H: {e}"))?;
        Ok(self.pick_raw(&stage.as_slice()[..bytes], params, cap, sp, pos))
    }

    /// [`Self::take`] on a row already read (`raw`: little-endian BF16).
    fn pick_raw(
        &mut self,
        raw: &[u8],
        params: &crate::engine::GenParams,
        cap: f32,
        sp: &DevSampleParams,
        pos: u64,
    ) -> Option<i32> {
        if self.failed.is_some() {
            return None;
        }
        let mut row: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
        let picked = if row.iter().any(|x| x & 0x7f80 == 0x7f80) {
            Err("a non-finite logits row".to_string())
        } else {
            softcap_bf16(&mut row, cap);
            self.picker.pick(params, &mut row, pos)
        };
        match picked {
            Ok(tok) => {
                if let Some(tap) = &params.logprobs {
                    tap.push(capped_row_logprob(raw, cap, sp, tok, tap.top));
                }
                Some(tok)
            }
            Err(e) => {
                self.failed = Some(format!("host pick: {e}"));
                None
            }
        }
    }
}

/// Device address of slot `slot`'s row in a batched step's kept logits (`batch` rows of `stride`
/// BF16 values from `logits_base`), when the row's first `width` values lie inside it.
pub(crate) fn lane_row_addr(logits_base: u64, slot: u64, batch: u64, stride: u64, width: u64) -> Result<u64, String> {
    // TODO(rusty-bends-overhaul): a slot's row read stays inside its own row of the batch's logits
    let (off, len) = crate::core::lanes::logits_col_span(slot, batch, stride)
        .ok_or_else(|| format!("logprob readout: slot {slot} of {batch} rows of {stride} values is out of bounds"))?;
    if width.checked_mul(2).is_none_or(|w| w > len as u64) {
        return Err(format!("logprob readout: {width} values do not fit a row of {stride}"));
    }
    logits_base
        .checked_add(off)
        .ok_or_else(|| "logprob readout: the row address overflows".to_string())
}

/// Logprobs for slot `slot` of a synchronised batched step ([`lane_row_addr`],
/// [`push_synced_logprob`]); nothing is read when the request does not ask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_lane_logprob(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    tap: Option<&crate::logprobs::LogprobTap>,
    logits_base: u64,
    (slot, batch): (u64, u64),
    (stride, width): (u64, u64),
    cap: f32,
    sp: &DevSampleParams,
    token: i32,
) -> Result<(), String> {
    if tap.is_none() {
        return Ok(());
    }
    let addr = lane_row_addr(logits_base, slot, batch, stride, width)?;
    push_synced_logprob(dev, stage, tap, addr, width, cap, sp, token)
}

/// Uploads a sampled request's on-card sampler parameters (to `[samp_f, samp_i, samp_pos0]` at
/// `addrs`) and its starting sequence position (`prompt_len - 1`) before prefill starts.
pub(crate) fn upload_sampler_params(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    d: &DevSampleParams,
    addrs: [u64; 3],
    prompt_len: usize,
) -> Result<(), String> {
    let [af, ai, ap] = addrs;
    let buf = stage.as_mut_slice();
    for (i, v) in d.f.iter().enumerate() {
        buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in d.i.iter().enumerate() {
        buf[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    buf[128..132].copy_from_slice(&((prompt_len.saturating_sub(1)) as i32).to_le_bytes());
    dev.copy_h2d_pinned_batch_sync(stage, &[(0, 32, af), (64, 32, ai), (128, 4, ap)])
        .map_err(|e| format!("write sampler parameters H2D: {e}"))
}

// ============================================================================
// Reports and lanes
// ============================================================================

/// Decode rates of a report: `tokens` handed over by `launches` decode launches in `decode_ms`
/// (all zero without a launch).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepRates {
    pub decode_tok_s: f64,
    pub ms_per_step: f64,
    pub tokens_per_launch: f64,
}

pub(crate) fn step_rates(tokens: u64, launches: u64, decode_ms: f64) -> StepRates {
    if launches == 0 {
        return StepRates {
            decode_tok_s: 0.0,
            ms_per_step: 0.0,
            tokens_per_launch: 0.0,
        };
    }
    StepRates {
        decode_tok_s: tokens as f64 / (decode_ms / 1000.0).max(1e-9),
        ms_per_step: decode_ms / launches as f64,
        tokens_per_launch: tokens as f64 / launches as f64,
    }
}

/// The request half of one lane's `/slots` row.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LaneJobView {
    pub id: u64,
    pub prompt_tokens: u64,
    pub generated: u64,
    pub reused: u64,
}

/// The `/slots` view of `n` lanes: each lane's table state, plus its request (`job(i)`) if any.
pub(crate) fn lane_views(
    table: &LaneTable,
    n: usize,
    mut job: impl FnMut(usize) -> Option<LaneJobView>,
) -> Vec<LaneView> {
    (0..n)
        .map(|i| {
            let base = LaneView {
                state: table.state_name(i),
                busy: table.is_busy(i),
                ..LaneView::default()
            };
            match job(i) {
                Some(j) => LaneView {
                    job: Some(j.id),
                    prompt_tokens: j.prompt_tokens,
                    generated: j.generated,
                    reused: j.reused,
                    ..base
                },
                None => base,
            }
        })
        .collect()
}

/// The request bookkeeping every lane runtime's `Run` shares, expanded inside `impl Run`.
///
/// The struct must have the fields `out`, `generated`, `drafted`, `accepted`, `lane_steps`,
/// `cancel`, `breaker`, `budget`, `cur_tok`, `eos`, `params.stop_on_eos`, `stopped_by_eos` and
/// `stopped_by_cancel`, and `LaneOut` must be in scope. `lane_run_common!(emit)` also defines the
/// plain `emit`; a lane with extra per-token work writes its own `emit` from `admit_token` and
/// `hand_over`. The methods are inherent and statically dispatched, so the decode loops compile
/// to what the per-model copies did.
macro_rules! lane_run_common {
    () => {
        /// Reports the decode launches whose tokens were handed over since the last call.
        fn report_steps(&mut self) {
            $crate::engine::LaneSteps::report(
                &mut self.lane_steps,
                self.generated.len() as u64,
                self.drafted,
                self.accepted,
                &mut self.out,
            );
        }

        /// Notes a cancellation of the request (or its circuit breaker's end); whether it ends
        /// is then `Run::done`'s decision.
        fn observe_cancel(&mut self) {
            self.stopped_by_cancel |=
                self.cancel.load(std::sync::atomic::Ordering::Relaxed) || self.broken();
        }

        /// Has the request's circuit breaker ended it?
        fn broken(&self) -> bool {
            self.breaker.as_ref().is_some_and(|b| b.ended())
        }

        /// Runs `tok` through the circuit breaker's loop detector: `false` (and the request
        /// stops as a cancelled one does) when the breaker ends the request at this token.
        #[inline]
        fn admit_token(&mut self, tok: i32) -> bool {
            if crate::circuit_breaker::passes(self.breaker.as_deref(), tok) {
                true
            } else {
                self.stopped_by_cancel = true;
                false
            }
        }

        /// Hands one admitted token to the request: budget, history, stream, the next step's
        /// input, and the end-of-sequence stop.
        #[inline]
        fn hand_over(&mut self, tok: i32) {
            self.budget.record_emitted(1);
            self.generated.push(tok);
            (self.out)(LaneOut::Token(tok));
            self.cur_tok = tok;
            if self.params.stop_on_eos && self.eos.contains(&tok) {
                self.stopped_by_eos = true;
            }
        }
    };
    (emit) => {
        $crate::engine::graph_shared::lane_run_common!();

        /// Takes one generated token (through the circuit breaker's loop detector first: a
        /// token it ends the request at is not handed over).
        fn emit(&mut self, tok: i32) {
            if self.admit_token(tok) {
                self.hand_over(tok);
            }
        }
    };
}
pub(crate) use lane_run_common;

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot's row in a batched step's logits: slot `j` starts `j` padded rows in, and neither a
    /// slot past the batch nor a width past the row is read.
    #[test]
    fn a_lane_row_is_its_own_slot_of_the_batch() {
        assert_eq!(lane_row_addr(1 << 20, 0, 4, 1000, 1000), Ok(1 << 20));
        assert_eq!(lane_row_addr(1 << 20, 3, 4, 1024, 1000), Ok((1 << 20) + 3 * 2048));
        assert!(lane_row_addr(0, 4, 4, 1024, 1000).is_err());
        assert!(lane_row_addr(0, 1, 4, 1000, 1001).is_err());
        assert!(lane_row_addr(u64::MAX - 10, 1, 4, 1000, 1000).is_err());
    }

    /// A lane request's host pick: the request's ban holds on the capped row, its logprob comes
    /// from the row as the card wrote it, the ledger checks the row's position, and a failed
    /// pick ends only that request (every later row is refused without a pick).
    #[test]
    fn a_lane_pick_bans_records_and_fails_only_its_request() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let params = crate::engine::GenParams {
            penalties: Penalties {
                bias: TokenMask::new(vec![(0, Bias::Ban)]),
                ..Penalties::for_vocab(4)
            },
            logprobs: Some(crate::logprobs::LogprobTap::new(1)),
            ..Default::default()
        };
        assert!(LanePick::new(&crate::engine::GenParams::default(), 3).is_none());
        let mut pick = LanePick::new(&params, 3).unwrap();
        let row = |vals: [f32; 4]| -> Vec<u8> {
            vals.iter().flat_map(|&v| crate::fp8::f32_to_bf16_rne(v).to_le_bytes()).collect()
        };
        let sp = crate::engine::qwen3::samp_rt::dev_params(&params, 4);
        let raw = row([9.0, 1.0, 5.0, 0.0]);
        assert_eq!(pick.pick_raw(&raw, &params, 30.0, &sp, 2), Some(2));
        let lp = params.logprobs.as_ref().unwrap().pop().unwrap();
        assert_eq!((lp.token, lp.logprob), (2, capped_row_logprob(&raw, 30.0, &sp, 2, 1).logprob));
        // the next row is the one after the emitted token: a row from anywhere else is refused
        assert_eq!(pick.pick_raw(&raw, &params, 0.0, &sp, 7), None);
        assert!(pick.failed().is_some_and(|e| e.contains("host pick")));
        assert_eq!(pick.pick_raw(&raw, &params, 0.0, &sp, 3), None);
        // a non-finite row fails the request
        let mut pick = LanePick::new(&params, 3).unwrap();
        let mut bad = raw.clone();
        bad[2..4].copy_from_slice(&0x7f80u16.to_le_bytes());
        assert_eq!(pick.pick_raw(&bad, &params, 0.0, &sp, 2), None);
        assert!(pick.failed().is_some_and(|e| e.contains("non-finite")));
    }

    /// Logprobs of a soft-capped engine (Inkling 2) come from the capped row, the one the host
    /// sampler draws from; an uncapped one (Gemma 4 caps on the card) reads the row as it is.
    #[test]
    fn a_logprob_row_is_soft_capped_as_the_sampler_caps_it() {
        let vals = [100.0f32, 40.0, 0.0, -100.0];
        let raw: Vec<u8> = vals
            .iter()
            .flat_map(|&v| crate::fp8::f32_to_bf16_rne(v).to_le_bytes())
            .collect();
        let dev = crate::sampler::SampleParams::default().to_dev(vals.len() as u64);
        let mut capped: Vec<u16> = vals.iter().map(|&v| crate::fp8::f32_to_bf16_rne(v)).collect();
        softcap_bf16(&mut capped, 30.0);
        assert!(capped.iter().all(|&b| crate::fp8::bf16_to_f32(b).abs() <= 30.0));
        let want = crate::logprobs::row_logprobs_u16(&capped, &dev, 1, 2);
        let got = capped_row_logprob(&raw, 30.0, &dev, 1, 2);
        assert_eq!(got.logprob, want.logprob);
        assert_eq!(got.top.len(), 2);
        // without the cap token 1 is 60 nats below the top; with it, a few nats
        let raw_lp = capped_row_logprob(&raw, 0.0, &dev, 1, 2).logprob;
        assert!(raw_lp < -50.0 && got.logprob > -10.0, "{raw_lp} {}", got.logprob);
        let mut same = capped.clone();
        softcap_bf16(&mut same, 0.0);
        assert_eq!(same, capped);
    }

    #[test]
    fn a_soft_capped_row_keeps_the_top_the_card_picked() {
        use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
        let first_max = |row: &[u16]| {
            let v: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
            (0..v.len()).fold(0, |m, i| if v[i] > v[m] { i } else { m })
        };
        for vals in [[70.0f32, 71.0, 71.0, 3.0], [-0.0, -5.0, 0.0, -1.0], [-90.0, -80.0, -80.5, -95.0], [16.0, 12.0, 16.125, 16.0]] {
            let raw: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let (mut plain, mut kept) = (raw.clone(), raw.clone());
            softcap_bf16(&mut plain, 30.0);
            softcap_bf16_keeping_top(&mut kept, 30.0);
            let top = first_max(&raw);
            assert_eq!(first_max(&kept), top, "{vals:?}");
            assert_eq!(kept[top], plain[top]);
            // no entry moves by more than the one step
            assert!(kept.iter().zip(&plain).all(|(&k, &p)| k == p || k == bf16_below(p)), "{vals:?}");
        }
        // 70 and 71 cap to the same BF16
        let mut tied = [70.0f32, 71.0].map(f32_to_bf16_rne);
        softcap_bf16(&mut tied, 30.0);
        assert_eq!(tied[0], tied[1]);
    }

    #[test]
    fn greedy_step_ahead_gate_follows_the_verified_laws() {
        assert!(greedy_step_ahead_allowed(true, false, false, false));
        assert!(!greedy_step_ahead_allowed(false, false, false, false));
        assert!(!greedy_step_ahead_allowed(true, true, false, false));
        assert!(!greedy_step_ahead_allowed(true, false, true, false));
        assert!(!greedy_step_ahead_allowed(true, false, false, true));
    }

    #[test]
    fn sampled_step_ahead_gate_follows_the_verified_laws() {
        // greedy: card-fed with or without the on-card sampler
        assert!(step_ahead_allowed_for(
            true, false, false, false, false, false
        ));
        assert!(step_ahead_allowed_for(
            true, false, true, false, false, false
        ));
        // sampled: allowed iff the on-card sampler serves it and no host turn exists
        assert!(step_ahead_allowed_for(
            true, true, true, false, false, false
        ));
        assert!(!step_ahead_allowed_for(
            true, true, false, false, false, false
        ));
        assert!(!step_ahead_allowed_for(
            false, true, true, false, false, false
        ));
        assert!(!step_ahead_allowed_for(
            true, true, true, true, false, false
        ));
        assert!(!step_ahead_allowed_for(
            true, true, true, false, true, false
        ));
        assert!(!step_ahead_allowed_for(
            true, true, true, false, false, true
        ));
    }

    #[test]
    fn step_bucket_ladder_is_bounded_and_monotone() {
        for max in [1u64, 2, 3, 5, 8, 33, 64] {
            let mut prev = 0;
            for need in 0..=max + 2 {
                let b = step_bucket(need, max);
                assert!(
                    b >= need.clamp(1, max) && b <= max,
                    "need {need} max {max} -> {b}"
                );
                assert!(b >= prev);
                prev = b;
            }
        }
        assert_eq!(step_bucket(5, 64), 6);
        assert_eq!(step_bucket(9, 64), 12);
        assert_eq!(step_bucket(33, 64), 48);
    }

    #[test]
    fn step_rates_match_the_report_formulas() {
        let zero = StepRates {
            decode_tok_s: 0.0,
            ms_per_step: 0.0,
            tokens_per_launch: 0.0,
        };
        assert_eq!(step_rates(7, 0, 12.0), zero);
        let (n, steps, ms) = (37u64, 11u64, 123.456f64);
        let r = step_rates(n, steps, ms);
        assert_eq!(
            r.decode_tok_s.to_bits(),
            (n as f64 / (ms / 1000.0).max(1e-9)).to_bits()
        );
        assert_eq!(r.ms_per_step.to_bits(), (ms / steps as f64).to_bits());
        assert_eq!(
            r.tokens_per_launch.to_bits(),
            (n as f64 / steps as f64).to_bits()
        );
        // one token per launch (the `K = 0` loops) is exactly 1.0
        assert_eq!(step_rates(9, 9, 1.0).tokens_per_launch, 1.0);
        // a zero-length decode is clamped, not divided by zero
        assert!(step_rates(3, 1, 0.0).decode_tok_s.is_finite());
    }

    #[test]
    fn lane_views_fill_the_request_half_only_for_occupied_lanes() {
        let t = LaneTable::new(3);
        let v = lane_views(&t, 3, |i| {
            (i == 1).then_some(LaneJobView {
                id: 9,
                prompt_tokens: 4,
                generated: 2,
                reused: 1,
            })
        });
        assert_eq!(v.len(), 3);
        let free = LaneView {
            state: t.state_name(0),
            busy: t.is_busy(0),
            ..LaneView::default()
        };
        assert_eq!(v[0], free);
        assert_eq!(v[1].job, Some(9));
        assert_eq!((v[1].prompt_tokens, v[1].generated, v[1].reused), (4, 2, 1));
        assert_eq!(v[1].state, t.state_name(1));
    }
}
