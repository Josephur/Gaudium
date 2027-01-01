//! One socket exchange per committed DSpine or DFlash2 block. The parent owns the
//! host-only samplers, grammar, log probabilities and queue grant. The child
//! owns the host vision tower, all SCAL memory and the NIC completion rings.
use super::*;
use crate::dfusion::stream::{CANDIDATES, SCALES, SCORES};
use crate::{
    engine::{direct_owner, listed_pick, mem_report::MemReport, rope::RopeScaling, qwen3::{self, direct as ds}},
    graph::DataType,
    vision::{PreparedImage, VisionReport, VisionSpec},
};
use crate::engine::shared::spec::{DraftTokens, SpecInfo, SpecConfig, SpecMethod};
use std::{collections::VecDeque, path::PathBuf};

const MAX_CTX: usize = 1_048_576;
const MAX_WIDTH: usize = 16;
const BLOCK: u8 = 17;
const END: u8 = 18;
const PREVIEW: u8 = 19;
const DFUSION: u8 = 26;
const GENERATE_DFUSION: u8 = 32;
// A seed verifier asks the parent's learned head for its next chain.
const SEED: u8 = 23;
// The parent has no learned continuation. Echo only the verified anchor.
// A truncated SEED frame must never be mistaken for this decision.
const SEED_ANCHOR: u8 = 24;
// Initial steering dose sent right before GENERATE when `--steer` is loaded.
const STEER_DOSE: u8 = 27;
// Live steering dose update piggybacked on a PREFILL/BLOCK continue ack.
pub(super) const GO_DOSE: u8 = 28;
// Initial Mode::Auto prompt-boundary probe `(reading, verdict_row)` sent before GENERATE.
const STEER_AUTO: u8 = 29;
// Child to parent: resolved Mode::Auto prompt-boundary verdict (`armed: u8`).
pub(super) const STEER_VERDICT: u8 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    DSpine,
    DFlash2,
}

impl Kind {
    fn supports(self, k: u64) -> bool {
        match self {
            Self::DSpine => matches!(k, 7 | 15),
            Self::DFlash2 => matches!(k, 1 | 3 | 7),
        }
    }

    // TODO(proof #1217): the first token consumes the last prompt
    // row. Every later block stays within this owner's admitted draft set.
    fn valid_block(self, pos: usize, pin: u64, drafted: u64, emitted: u64) -> bool {
        if pos == 0 || pin == 0 {
            return drafted == 0 && emitted == 1;
        }
        self.supports(drafted)
            && (pin == u64::MAX || pin == drafted)
            && (1..=drafted + 1).contains(&emitted)
    }

    // TODO(proof #1217): only the last token of the request may come
    // from an adaptive DFlash2 step without drafts, and no preview precedes it.
    fn plain_end(self, pin: u64, left: usize, drafted: u64, previewed: bool) -> bool {
        self == Self::DFlash2 && pin == u64::MAX && left == 1 && drafted == 0 && !previewed
    }
}

/// What proposes the blocks of a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    /// The parent's learned head, or nothing. It has no checkpoint of its own.
    Seed,
    /// A block drafter of this name in the reports, and whether its weights are FP8.
    Block { method: &'static str, fp8: bool },
}

pub(super) struct Client {
    pub(super) kind: Kind,
    /// The served model's family, for the live report.
    family: crate::model_spec::ModelFamily,
    pub(super) max_ctx: u64,
    fp8: bool,
    /// The K/V format (`kv_cache::word`).
    kv: u8,
    /// The verify widths of the load (none without a drafter: every reply is K=0).
    widths: Vec<u64>,
    draft: PathBuf,
    /// What proposes the blocks.
    source: Source,
    // A DFusion seed verifier: no drafter checkpoint and one fixed width.
    // The parent's learned head supplies every chain over the link.
    pub(super) seed: bool,
    pub(super) vision: Option<VisionSpec>,
    /// Patches of the largest image the encoder was planned for.
    pub(super) max_patches: u64,
    pending: Vec<PreparedImage>,
    pub(super) pending_texts: Vec<Vec<PreparedImage>>,
    pub(super) last: Option<VisionReport>,
    /// Prompt reuse counters after the last request.
    pub(super) prefix: Option<PrefixStats>,
    /// The prefix parking the parent planned and admitted: `(slots, rows per slot)`.
    park: (u64, u64),
    /// The worker embeds texts and generates nothing.
    pub(super) embeds: bool,
    /// Loaded steering patch (when `--steer` is configured for this alias).
    pub(super) steer: Option<Arc<crate::steer::Steering>>,
    /// Whether this worker opened NIC observation taps (radar / probes / observatory).
    pub(super) tapped: bool,
}

// Search all valid pool sizes before diagnosing an accounting failure.
// matches_plan asserts for a single fixed allocation in debug builds.
fn allocated_plan(plans: &[MemReport], ledger: [u64; 5], total: u64) -> Option<&MemReport> {
    plans
        .iter()
        .find(|p| p.total_bytes() == total && p.totals() == ledger)
}

/// `routed`: the owner routes experts ([`ds::preflight`]).
pub(crate) fn preflight_dspine(h6: &Path, profile: &Path, routed: bool) -> Result<(), String> {
    coefficients(h6)?;
    ds::preflight(profile, routed)
}

/// What the one lane of `cfg` drafts with: whether that is a DFusion seed, the drafter's folder, the widths and
/// the source of the blocks, with the model as it is loaded.
#[allow(clippy::type_complexity)]
fn drafting(cfg: &EngineConfig) -> Result<(bool, PathBuf, Vec<u64>, ModelSpec, Source), String> {
    // A DFusion seed names no drafter: the child loads the target alone.
    let seed = matches!(cfg.spec.as_ref().map(|s| &s.method), Some(SpecMethod::DFusion));
    Ok(if seed {
        let (width, model) = ds::seed_descriptor(cfg)?;
        (true, PathBuf::new(), vec![width], model, Source::Seed)
    } else if cfg.spec.is_none() {
        (false, PathBuf::new(), vec![], ds::plain_descriptor(cfg)?, Source::Seed)
    } else {
        let (draft, widths, model, block) = ds::descriptor(cfg)?;
        (false, draft.to_owned(), widths, model, Source::Block { method: block.method(), fp8: block.fp8() })
    })
}

pub(crate) fn start_dspine(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    lease: Option<(&str, &Path)>,
    images: bool,
) -> Result<Box<dyn GenEngine>, String> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    // Without a NIC profile the owner runs on stock engines with no taps.
    match profile {
        Some(profile) => preflight_dspine(h6, profile, crate::engine::model_spec(&cfg.model_dir)?.is_moe())?,
        None => drop(coefficients(h6)?),
    }
    let (seed, draft, widths, model, source) = drafting(cfg)?;
    let vision = images
        .then(|| VisionSpec::from_model_dir(&cfg.model_dir))
        .transpose()?;
    let (plan, cfg, plans, park) = crate::engine::insight::direct::profile::with_profile_lazy(
        || {
            if model.is_moe() {
                profile.and_then(|_| crate::engine::direct_owner::routed_nic_root())
            } else {
                profile.map(Path::to_path_buf)
            }
        },
        || {
            let plan = ds::plan_taps(&model, cfg.max_ctx, [1, 1], cfg.probes_file.as_deref(), profile.is_some())?;
            // (the prompt tiles and kept positions are decided here, once: the worker plans them as told)
            let mut cfg = ds::with_commands(ds::kept_config(cfg, profile.is_some())?, profile.is_some())?;
            if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
                cfg.hbm_limit_bytes = crate::engine::direct_hbm::limit_opt_for(&cfg)?;
            }
            let plans = ds::serving_plans(&cfg, profile.is_some(), Some(images))?;
            let park = ds::park_told(&cfg, profile.is_some())?;
            Ok::<_, String>((plan, cfg, plans, park))
        },
    )?;
    let taps = super::Ask::selected(plan.as_ref(), cfg.probes_file.as_deref())
        .and_then(super::Ask::with_decode_capture)
        .map_err(|e| e.to_string())?;
    let cfg = &cfg;
    let steer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), &model)?
        .map(|p| p.steering);
    let client = Client {
        kind: Kind::DSpine,
        family: model.family,
        max_ctx: cfg.max_ctx,
        fp8: model.fp8_weights,
        kv: crate::engine::kv_word(&model),
        widths,
        draft,
        source,
        seed,
        vision,
        max_patches: cfg.vision_max_patches,
        pending: vec![],
        pending_texts: vec![],
        last: None,
        prefix: None,
        park,
        embeds: model.is_embedding,
        steer,
        tapped: plan.is_some(),
    };
    let worker = spawn(cfg, model, h6, profile, lease, taps, client)?;
    // TODO(proof #1217): accept only an exact itemized match
    // for one whole program set previously admitted by the parent.
    let total = worker.total()?;
    let expected = allocated_plan(&plans, worker.ledger, total)
        .ok_or("Direct DSpine worker memory disagrees with preflight")?;
    expected.log_plan();
    expected.publish_live(&worker.live);
    Ok(Box::new(worker))
}

impl Client {
    pub(super) fn qwen4(cfg: &EngineConfig, model: &ModelSpec, draft: Option<PathBuf>, tapped: bool) -> Result<Self, String> {
        let seed = draft.is_none() && cfg.spec.is_some();
        let widths = match cfg.spec.as_ref().map(|spec| spec.draft_k.as_slice()) {
            // no drafter and no seed: every request runs at K=0
            None => vec![],
            Some(_) if !seed => crate::engine::qwen4::DIRECT_DFLASH2_WIDTHS.to_vec(),
            Some([]) => vec![7],
            Some([k @ (1 | 3 | 7)]) => vec![*k],
            Some(_) => return Err("invalid Qwen4 seed width".into()),
        };
        let steer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), model)?
            .map(|p| p.steering);
        Ok(Self {
            kind: Kind::DFlash2,
            family: crate::model_spec::ModelFamily::Qwen4Moe,
            max_ctx: cfg.max_ctx,
            fp8: false,
            kv: 0,
            widths,
            draft: draft.unwrap_or_default(),
            source: if seed { Source::Seed } else { Source::Block { method: "dflash2", fp8: false } },
            seed,
            vision: (cfg.vision_max_patches > 0)
                .then(|| VisionSpec::from_model_dir(&cfg.model_dir))
                .transpose()?,
            max_patches: cfg.vision_max_patches,
            pending: Vec::new(),
            pending_texts: Vec::new(),
            last: None,
            prefix: None,
            park: (0, 0),
            embeds: false,
            steer,
            tapped,
        })
    }
    pub(super) fn open(&self, w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
        if self.kind == Kind::DFlash2 {
            return fusion::open(w, cfg);
        }
        w.path(&self.draft)?;
        w.send(self.max_ctx)?;
        let format = if self.fp8 { crate::engine::fp8_graph::WeightPrecision::Fp8 } else { crate::engine::fp8_graph::WeightPrecision::Bf16 };
        direct_owner::send_weight_files(w, cfg, format, self.kv)?;
        for word in cfg.rope_scaling.words() {
            w.send(word)?;
        }
        w.tag((cfg.prefix_slots > 0) as u8)?;
        w.tag((cfg.direct_tall == Some(true)) as u8)?;
        w.tag(self.vision.is_some() as u8)?;
        fusion::send_vision(w, cfg)?;
        w.ids(&self.widths.iter().map(|&x| x as i32).collect::<Vec<_>>())?;
        w.tag(self.seed as u8)?;
        // TODO(proof #1217): the worker loads a drafter in the format the parent planned.
        w.tag(matches!(self.source, Source::Block { method: "dflash2", .. }) as u8)?;
        w.tag(matches!(self.source, Source::Block { fp8: true, .. }) as u8)?;
        w.path(cfg.step.draft_fp8_act.as_deref().unwrap_or(Path::new("")))?;
        w.send(self.park.0)?;
        w.send(self.park.1)?;
        embed::open(w, self.embeds, cfg)?;
        fusion::send_store(w, cfg)?;
        match &cfg.steer_file {
            Some(src) => {
                w.tag(1)?;
                w.path(&src.path)?;
                match &src.model {
                    Some(m) => {
                        w.tag(1)?;
                        w.text(m.as_bytes())?;
                    }
                    None => w.tag(0)?,
                }
            }
            None => w.tag(0)?,
        }
        w.send(cfg.hbm_limit_bytes.unwrap_or(0))?;
        Ok(())
    }
    pub(super) fn steer(&self) -> Option<Arc<crate::steer::Steering>> {
        self.steer.clone()
    }
    pub(super) fn spec_info(&self) -> Option<SpecInfo> {
        (!self.widths.is_empty()).then(|| SpecInfo {
            method: match self.source {
                Source::Seed => "dfusion",
                Source::Block { method, .. } => method,
            },
            draft_k: self.widths.clone(),
            samples: crate::engine::direct_target::DirectTarget::for_model(self.family)
                .map(|target| target.drafting.samples)
                .unwrap_or(false),
            tree: None,
            drafter_matrix: match self.source {
                Source::Seed => None,
                Source::Block { fp8: true, .. } => Some(DataType::Fp8_143),
                Source::Block { .. } => Some(DataType::Bf16),
            },
        })
    }
    pub(super) fn set_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
        self.pending.clear();
        self.check_images(&images)?;
        self.pending = images;
        Ok(())
    }
    /// The images of every text of the next embedding batch.
    pub(super) fn set_text_images(&mut self, images: Vec<Vec<PreparedImage>>) -> Result<(), String> {
        self.pending_texts.clear();
        images.iter().try_for_each(|own| self.check_images(own))?;
        self.pending_texts = images;
        Ok(())
    }
    fn check_images(&self, images: &[PreparedImage]) -> Result<(), String> {
        if !images.is_empty() {
            let vs = self.vision.as_ref().ok_or("Direct vision disabled")?;
            let mut remaining = self.max_ctx as usize;
            for im in images {
                let size = checked_image(vs, im, &mut remaining).map_err(|e| e.to_string())?;
                if size != im.pixels.len() {
                    return Err("incomplete Direct image".into());
                }
                if im.n_patches() as u64 > self.max_patches {
                    return Err(format!(
                        "an image of {} patches exceeds the {} this model was loaded for",
                        im.n_patches(),
                        self.max_patches
                    ));
                }
            }
        }
        Ok(())
    }
}

pub(super) fn configure(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<bool> {
    let draft_model = w.recv_path()?;
    cfg.max_ctx = w.recv()?;
    if !qwen3::direct_context_supported(cfg.max_ctx) {
        return Err(bad("invalid Direct context"));
    }
    direct_owner::recv_weight_files(w, cfg)?;
    // TODO(proof #1217): the worker loads the positions the parent planned.
    cfg.rope_scaling = RopeScaling::of_words([w.recv()?, w.recv()?]).ok_or_else(|| bad("invalid worker positions"))?;
    cfg.prefix_slots = u64::from(w.flag()?);
    // TODO(proof #1217): the worker loads the prompt tiles the parent planned.
    cfg.direct_tall = Some(w.flag()?);
    let images = w.flag()?;
    fusion::recv_vision(w, cfg)?;
    let ks = w.recv_ids(2)?;
    let (seed, dflash2, draft_fp8) = (w.flag()?, w.flag()?, w.flag()?);
    let draft_act = w.recv_path()?;
    // TODO(proof #1217): an owner opened without a width has no drafter and no head.
    let plain = ks.is_empty() && !seed && draft_model.as_os_str().is_empty();
    if draft_fp8 && (plain || seed) {
        return Err(bad("a drafter format without its drafter"));
    }
    cfg.step.draft_fp8 = (!plain && !seed).then_some(draft_fp8);
    if !draft_act.as_os_str().is_empty() && (plain || seed || dflash2) {
        return Err(bad("a drafter FP8 table without a DSpine drafter"));
    }
    cfg.step.draft_fp8_act = (!draft_act.as_os_str().is_empty()).then_some(draft_act);
    if !plain && !matches!(ks.as_slice(), [7] | [15] | [15, 7]) || dflash2 && (seed || ks != [7]) {
        return Err(bad("invalid worker draft widths"));
    }
    // TODO(proof #1217): a seed owner is opened with one width and
    // no drafter path, and can never load a drafter checkpoint.
    let method = if seed {
        if ks.len() != 1 || !draft_model.as_os_str().is_empty() {
            return Err(bad("invalid worker seed verifier"));
        }
        SpecMethod::DFusion
    } else if dflash2 {
        SpecMethod::DFlash2 { draft_model }
    } else {
        SpecMethod::DSpine { draft_model }
    };
    cfg.spec = (!plain).then(|| SpecConfig {
        method,
        draft_k: ks.into_iter().map(|x| x as u64).collect(),
    });
    // what the parent planned and admitted: nothing else is parked here
    let park = (w.recv()?, w.recv()?);
    if park.0 > crate::engine::direct_prefix::MAX_SLOTS * 64 || (park.0 == 0) != (park.1 == 0) {
        return Err(bad("invalid worker prefix parking"));
    }
    cfg.park_told = Some(park);
    cfg.park = None;
    embed::configure(w, cfg)?;
    // ... and the prompts on disk are the ones it was asked for
    fusion::recv_store(w, cfg)?;
    cfg.steer_file = if w.flag()? {
        let path = w.recv_path()?;
        let model = if w.flag()? {
            Some(w.reason()?)
        } else {
            None
        };
        Some(crate::steer::Source { path, model })
    } else {
        None
    };
    let hbm_cap = w.recv()?;
    cfg.cards = None;
    cfg.hbm_limit_bytes = (hbm_cap > 0).then_some(hbm_cap);
    Ok(images)
}

pub(super) fn send_images(w: &mut Link, images: Vec<PreparedImage>) -> io::Result<()> {
    w.send(images.len() as u64)?;
    for im in images {
        for n in [im.src_width, im.src_height, im.width, im.height] {
            w.send(n as u64)?
        }
        w.pixels(&im.pixels)?;
    }
    Ok(())
}
pub(super) fn recv_images(
    w: &mut Link,
    vs: Option<&VisionSpec>,
    prompt: usize,
) -> io::Result<Vec<PreparedImage>> {
    let count = w.count(prompt.min(256))?;
    let mut out = Vec::with_capacity(count);
    let mut left = prompt;
    for _ in 0..count {
        let spec = vs.ok_or_else(|| bad("text model received images"))?;
        let (sw, sh, rw, rh) = (
            w.count(u32::MAX as usize)?,
            w.count(u32::MAX as usize)?,
            w.count(1 << 20)?,
            w.count(1 << 20)?,
        );
        let mut im = PreparedImage::sized((sw, sh), rw, rh, spec);
        let n = checked_image(spec, &im, &mut left)?;
        im.pixels = w.recv_pixels(n)?;
        out.push(im);
    }
    Ok(out)
}

fn send_report(w: &mut Link, r: &GenReport, vision: Option<VisionReport>, prefix: Option<PrefixStats>) -> io::Result<()> {
    w.tag(DONE)?;
    w.ids(&r.generated_tokens)?;
    w.text(r.method.as_bytes())?;
    for f in [
        r.ttft_ms,
        r.prefill_tok_s,
        r.decode_ms,
        r.decode_tok_s,
        r.ms_per_step,
        r.tokens_per_launch,
    ] {
        w.send(f.to_bits())?;
    }
    for n in [
        r.launches,
        r.drafted,
        r.draft_accepted,
        r.reused_tokens,
        r.prefix_common,
        r.accept_per_pos.len() as u64,
    ] {
        w.send(n)?;
    }
    for &f in &r.accept_per_pos {
        w.send(f.to_bits())?
    }
    w.tag(r.stopped_by_eos as u8)?;
    w.tag(r.stopped_by_cancel as u8)?;
    w.send_park(r.park)?;
    w.send_prefix(prefix)?;
    w.tag(vision.is_some() as u8)?;
    if let Some(v) = vision {
        for n in [
            v.images as u64,
            v.patches,
            v.image_tokens,
            v.encode_ms.to_bits(),
            v.rope_ms.to_bits(),
            v.rope_rows,
            v.rope_delta as u64,
        ] {
            w.send(n)?;
        }
    }
    w.flush()
}
fn recv_report(w: &mut Link, r: &mut GenReport, steps: u64) -> io::Result<(Option<VisionReport>, Option<PrefixStats>)> {
    if w.recv_ids(r.generated_tokens.len().min(MAX_CTX))? != r.generated_tokens {
        return Err(bad("Direct final IDs disagree"));
    }
    r.method = w.reason()?;
    r.ttft_ms = w.real()?;
    r.prefill_tok_s = w.real()?;
    r.decode_ms = w.real()?;
    r.decode_tok_s = w.real()?;
    r.ms_per_step = w.real()?;
    r.tokens_per_launch = w.real()?;
    r.launches = w.recv()?;
    r.drafted = w.recv()?;
    r.draft_accepted = w.recv()?;
    r.reused_tokens = w.recv()?;
    r.prefix_common = w.recv()?;
    if r.reused_tokens > r.prefix_common || r.prefix_common > r.prompt_tokens as u64 {
        return Err(bad("invalid reused length"));
    }
    let rows = w.count(MAX_WIDTH - 1)?;
    for _ in 0..rows {
        let x = w.real()?;
        if x > 1. {
            return Err(bad("invalid Direct acceptance rate"));
        }
        r.accept_per_pos.push(x)
    }
    r.stopped_by_eos = w.flag()?;
    r.stopped_by_cancel = w.flag()?;
    r.park = w.recv_park()?;
    let prefix = w.recv_prefix()?;
    r.host_tier = prefix.and_then(|p| p.tier());
    // TODO(proof #1217): all returned rows after the first are
    // either target anchors or accepted proposals in the reported launches.
    if r.launches != steps
        || r.draft_accepted > r.drafted
        || r.drafted > 15 * steps
        || r.launches.checked_add(r.draft_accepted)
            != Some(r.generated_tokens.len().saturating_sub(1) as u64)
    {
        return Err(bad("Direct block accounting mismatch"));
    }
    if !w.flag()? {
        return Ok((None, prefix));
    }
    let vision = VisionReport {
        images: w.count(256)?,
        patches: w.recv()?,
        image_tokens: w.recv()?,
        encode_ms: w.real()?,
        rope_ms: w.real()?,
        rope_rows: w.recv()?,
        rope_delta: w.recv()? as i64,
        ..Default::default()
    };
    Ok((Some(vision), prefix))
}

fn request_seed(w: &mut Link, rows: usize) -> io::Result<Option<Vec<i32>>> {
    if !(2..=MAX_WIDTH).contains(&rows) {
        return Err(bad("invalid DFusion seed rows"));
    }
    w.tag(SEED)?;
    w.send(rows as u64)?;
    w.flush()?;
    match w.code()? {
        SEED => {
            let ids = w.recv_ids(MAX_WIDTH)?;
            if ids.len() != rows || ids.iter().any(|&id| id < 0 || id as usize >= w.vocab()) {
                return Err(bad("invalid DFusion seed chain"));
            }
            Ok(Some(ids))
        }
        SEED_ANCHOR => Ok(Some(vec![w.id()?])),
        REJECTED => Ok(None),
        _ => Err(bad("unexpected DFusion seed response")),
    }
}

impl Remote {
    pub(crate) fn dfusion(
        &self,
        ids: &mut [u32],
        candidates: &[u32],
        scores: &[u32],
        scales: &[u32],
        readout: std::time::Duration,
    ) -> io::Result<()> {
        if (ids.len(), candidates.len(), scores.len(), scales.len())
            != (MAX_WIDTH, CANDIDATES, SCORES, SCALES)
        {
            return Err(bad("invalid DFusion frame dimensions"));
        }
        let mut w = self.link()?;
        w.tag(DFUSION)?;
        w.send(readout.as_nanos().min(u64::MAX as u128) as u64)?;
        for values in [&*ids, candidates, scores, scales] {
            w.words(values)?;
        }
        w.flush()?;
        let adjusted = w.recv_words(MAX_WIDTH)?;
        let vocab = w.vocab();
        // TODO(proof #1217): the parent may choose only members of
        // the corresponding candidate set and cannot replace the anchor.
        if adjusted[0] != ids[0]
            || adjusted[1..]
                .iter()
                .zip(candidates.as_chunks::<MAX_WIDTH>().0.iter().skip(1))
                .any(|(id, row)| *id as usize >= vocab || !row.contains(id))
        {
            return Err(bad("invalid DFusion proposal"));
        }
        ids.copy_from_slice(&adjusted);
        Ok(())
    }
    // TODO(proof #1217): one bounded request per verify step. The
    // answer has exactly the requested rows or an explicit anchor-only
    // decision. Only a verifier that supports switching can take the latter.
    /// The next chain of a seed verifier, anchor first, from the parent's
    /// learned head (`rows` includes the anchor). `None`: the parent refused,
    /// and the request ends at this drained boundary.
    pub(crate) fn seed(&self, rows: usize) -> io::Result<Option<Vec<i32>>> {
        request_seed(&mut *self.link()?, rows)
    }
    pub(crate) fn prompt_progress(&self, done: u64, reused: u64) -> io::Result<bool> {
        let mut w = self.link()?;
        w.tag(PREFILL)?;
        w.send(done)?;
        w.send(reused)?;
        w.flush()?;
        w.cancelled_or_dose(&self.steer_dose, &self.steer_mode, &self.steer_live_override)
    }
    // Already available as the next verification inputs. Sending the
    // preview never asks the parent for an ID and never reads the device.
    pub(crate) fn preview(&self, inputs: &[u32]) -> io::Result<()> {
        if !self.previews.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut w = self.link()?;
        w.tag(PREVIEW)?;
        w.ids(&inputs.iter().map(|&id| id as i32).collect::<Vec<_>>())?;
        w.flush()
    }
    pub(crate) fn block(
        &self,
        ids: &[i32],
        drafted: u64,
        tap: Option<&InsightTap>,
    ) -> io::Result<bool> {
        if !(1..=MAX_WIDTH).contains(&ids.len()) {
            return Err(bad("invalid committed block"));
        }
        let mut w = self.link()?;
        w.observations()?;
        w.tag(BLOCK)?;
        w.send(drafted)?;
        w.ids(ids)?;
        if let Some(tap) = tap {
            w.send_frames(tap, true)?
        }
        w.respond(END)?;
        w.cancelled_or_dose(&self.steer_dose, &self.steer_mode, &self.steer_live_override)
    }
    pub(super) fn serve_blocks(&self, engine: &mut dyn GenEngine, kind: Kind) -> io::Result<()> {
        let mut w = self.link()?;
        w.tag(READY)?;
        for n in engine.hbm_bytes() {
            w.send(n)?
        }
        w.send(VERSION)?;
        crate::engine::direct_steer::write_worker_digest(
            &mut w,
            engine.steer_patch().as_deref().map(crate::engine::direct_steer::patch_digest),
            |l, b| l.tag(b),
            |l, n| l.send(n),
        )?;
        w.flush()?;
        let seed = engine
            .spec_info()
            .is_some_and(|info| info.method == "dfusion");
        loop {
            w.stay_awake(false);
            let command = w.code()?;
            w.stay_awake(true);
            let capture = match command {
                CLOSE => return Ok(()),
                STEER_DOSE => {
                    let bits = u32::try_from(w.recv()?).map_err(|_| bad("invalid steer dose"))?;
                    let mode = crate::engine::direct_steer::decode_wire_mode(w.code()?)?;
                    self.steer_dose.store(bits, Ordering::Release);
                    self.steer_mode.store(mode, Ordering::Release);
                    self.steer_live_override.store(false, Ordering::Release);
                    *self.steer_auto.lock().unwrap_or_else(|p| p.into_inner()) = None;
                    continue;
                }
                STEER_AUTO => {
                    let probe = crate::engine::direct_steer::read_steer_auto(&mut *w, |l| l.recv())?;
                    self.steer_dose.store(0.0f32.to_bits(), Ordering::Release);
                    self.steer_mode.store(crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED, Ordering::Release);
                    self.steer_live_override.store(false, Ordering::Release);
                    *self.steer_auto.lock().unwrap_or_else(|p| p.into_inner()) = Some(probe);
                    continue;
                }
                GENERATE => false,
                GENERATE_DFUSION => true,
                embed::EMBED => {
                    let job = embed::recv(&mut w, engine.max_ctx() as usize, engine.vision_spec())?;
                    // (the SCAL thread reports its tiles on this link)
                    drop(w);
                    let poisoned = self.embed(engine, job)?;
                    if poisoned {
                        return Ok(());
                    }
                    w = self.link()?;
                    continue;
                }
                _ => return Err(bad("unknown Direct block command")),
            };
            let prompt = w.recv_ids(engine.max_ctx() as usize)?;
            let max_new = w.recv()?;
            let stop_on_eos = w.flag()?;
            let vocab = w.vocab();
            let extra_eos_ids = w.recv_ids(vocab)?;
            let reuse = w.code()?;
            let rows = w.flag()?;
            let shortlist = w.flag()?;
            if shortlist && !rows {
                return Err(bad("unsupported Direct shortlist request"));
            }
            self.rows.store(rows, Ordering::Release);
            self.shortlist.store(shortlist, Ordering::Release);
            let mut sampler = GenParams::default();
            if w.flag()? {
                let mut float = || -> io::Result<f32> {
                    Ok(f32::from_bits(
                        w.recv()?.try_into().map_err(|_| bad("bad float"))?,
                    ))
                };
                sampler.temperature = float()?;
                sampler.top_p = float()?;
                sampler.min_p = float()?;
                sampler.top_k = w.recv()?;
                sampler.seed = w.recv()?;
                sampler.coupled = w.flag()?;
                sampler.draft_trunc = w.flag()?;
                if kind != Kind::DSpine || rows || !ds::sampler::supported(&sampler) {
                    return Err(bad("unsupported sampling request"));
                }
            } else {
                sampler.temperature = 0.;
            }
            self.previews.store(w.flag()?, Ordering::Release);
            let insight = w.flag()?.then(InsightTap::new);
            let base = w.recv()?;
            if let Some(t) = &insight {
                t.set_base(base)
            }
            let pin = w.recv()?;
            if !matches!(pin, 0 | u64::MAX) && !kind.supports(pin) {
                return Err(bad("invalid Direct block width"));
            }
            let draft_tokens = DraftTokens::of_word(w.recv()?).ok_or_else(|| bad("an unknown number of draft tokens"))?;
            if w.flag()? {
                let home = w.count(crate::engine::multi_card::rotation::MAX_CARDS)?;
                sampler.together = Some(crate::engine::multi_card::Together { home, goes_on: w.flag()?, number: w.recv()? });
            }
            if capture {
                let stride = u32::try_from(w.recv()?).map_err(|_| bad("invalid capture stride"))?;
                let active = w.flag()?;
                // A seed step runs only on the parent's promoted head.
                if pin == 0 || stride == 0 && !active || seed && !active {
                    return Err(bad("invalid DFusion request"));
                }
                let ppm = w.count(40_000)? as u32;
                sampler.dfusion = Some(crate::dfusion::Tap::remote(stride, active).with_limit(ppm));
            }
            let images = recv_images(&mut w, engine.vision_spec(), prompt.len())?;
            let cancel = AtomicBool::new(w.flag()?);
            drop(w);
            sampler.set_reuse(reuse)?;
            let params = GenParams {
                max_new,
                stop_on_eos,
                extra_eos_ids,
                insight,
                non_speculative: pin == 0,
                // (a worker that knows the number of drafts finds the width itself)
                spec_k: (kind.supports(pin) && draft_tokens == DraftTokens::Auto).then_some(pin),
                draft_tokens,
                ..sampler
            };
            // The SCAL thread performs the synchronous grouped send. There
            // must be no concurrent reader on this socket while it does so.
            // Clear all pending image inputs on the return to text.
            let media = engine.set_request_images(images);
            let result = media.and_then(|_| {
                engine.generate_cancellable(&prompt, &params, Some(&cancel), &mut |_| {})
            });
            w = self.link()?;
            w.observations()?;
            match result {
                Ok(r) => send_report(&mut w, &r, engine.last_vision_report(), engine.prefix_stats())?,
                Err(reason) if engine.is_poisoned() => {
                    w.error(ERROR, &reason)?;
                    return Ok(());
                }
                Err(reason) => w.error(REJECTED, &reason)?,
            }
        }
    }
}

impl Client {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate(
        &mut self,
        state: &mut State,
        w: &mut Link,
        live: &LiveReporter,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        emit: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.last = None;
        let images = std::mem::take(&mut self.pending);
        if *state != State::Idle {
            return Err("Direct worker has retired".into());
        }
        if prompt.is_empty()
            || prompt
                .iter()
                .chain(p.force_tokens.iter().flatten())
                .any(|&id| id < 0 || id as usize >= w.vocab())
        {
            return Err("Direct worker needs a nonempty prompt and valid token IDs".into());
        }
        crate::engine::qwen4::direct::validate_sampler(p)?;
        // Validate per-request steering BEFORE marking the worker Busy so a client 400
        // (e.g. mode=auto or gaudium_steer on an unsteered model) never poisons the worker.
        let init_steer = match &self.steer {
            Some(st) => {
                let ask = p.steer.as_ref().and_then(|r| r.ask);
                let ver = st.version();
                let res = crate::engine::direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                let (last_dose, probing) = match res.start {
                    crate::engine::direct_steer::SteerStart::Fixed(d) => (d, false),
                    crate::engine::direct_steer::SteerStart::Auto { .. } => (0.0, true),
                };
                Some((
                    crate::engine::direct_steer::follows_live_control(ask.as_ref()),
                    ver,
                    res.start,
                    last_dose,
                    res.mode,
                    res.prior_verdict,
                    probing,
                ))
            }
            None => {
                if p.steer.is_some() {
                    return Err("request specified gaudium_steer, but this model was not loaded with --steer".into());
                }
                None
            }
        };
        let (widths, limit) = match self.kind {
            Kind::DSpine if self.seed => match self.widths.as_slice() {
                &[k] => ds::seed_request_widths(self.max_ctx, k, prompt.len(), p)?,
                _ => return Err("invalid Direct DFusion seed worker".into()),
            },
            Kind::DSpine => ds::request_widths(self.max_ctx, &self.widths, prompt.len(), p)?,
            Kind::DFlash2 => {
                let (mut widths, limit) = dflash_widths_at(prompt, p, self.max_ctx)?;
                if self.widths.is_empty() {
                    // TODO(proof #1217): an owner without a drafter is never asked for a draft.
                    if p.spec_k.or(p.force_draft_k).is_some_and(|k| k != 0) {
                        return Err("this model is loaded without a drafter: it runs at K=0".into());
                    }
                    p.draft_tokens.check(0)?;
                    widths.clear();
                } else if !widths.is_empty() && p.draft_tokens != DraftTokens::Auto {
                    // (a load of one width, or of the learned head, has no other)
                    widths = p.draft_tokens.widths(&self.widths)?;
                }
                if self.seed && !self.widths.is_empty() {
                    if !p.dfusion.as_ref().is_some_and(|tap| tap.active) {
                        widths.clear();
                    } else if !widths.is_empty() {
                        if !widths.contains(&self.widths[0]) {
                            return Err(
                                "requested width differs from the loaded DFusion seed".into()
                            );
                        }
                        widths.clone_from(&self.widths);
                    }
                }
                (widths, limit)
            }
        };
        let pin = match widths.as_slice() {
            [] => 0,
            [k] => *k,
            _ => u64::MAX,
        };
        *state = State::Busy;
        live.begin_request(
            prompt.len() as u64,
            if self.kind == Kind::DFlash2 {
                "Qwen4 Direct-SCAL"
            } else {
                ds::label(self.family)
            },
            if pin == 0 {
                "K=0"
            } else if self.seed {
                "DFusion seed"
            } else if matches!(self.source, Source::Block { method: "dflash2", .. }) {
                "DFlash2"
            } else {
                "DSpine"
            },
        );
        let stop = || {
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) || crate::signals::term_requested()
            {
                CANCEL
            } else {
                CONTINUE
            }
        };
        let result = self.exchange(w, live, prompt, p, images, limit, pin, init_steer, &stop, emit);
        live.end_request_with(match &result {
            Ok((Ok(r), _)) if r.stopped_by_cancel => "cancelled",
            Ok((Ok(_), _)) => "done",
            _ => "error",
        });
        if !matches!(&result, Ok((_, State::Idle))) {
            if let Some(t) = &p.insight {
                t.no_readout("Direct worker failed")
            }
        }
        let (reply, next) = result.map_err(|e| format!("Direct block protocol: {e}"))?;
        *state = next;
        reply
    }

    #[allow(clippy::too_many_arguments)]
    fn exchange(
        &mut self,
        w: &mut Link,
        live: &LiveReporter,
        prompt: &[i32],
        p: &GenParams,
        images: Vec<PreparedImage>,
        limit: usize,
        pin: u64,
        init_steer: Option<(bool, u64, crate::engine::direct_steer::SteerStart, f32, u8, Option<bool>, bool)>,
        control: &dyn Fn() -> u8,
        emit: &mut dyn FnMut(i32),
    ) -> io::Result<(Result<GenReport, String>, State)> {
        let mut steer_state = init_steer;
        let send_ack = |w: &mut Link, ctl: u8, st: &Option<Arc<crate::steer::Steering>>, state: &mut Option<(bool, u64, crate::engine::direct_steer::SteerStart, f32, u8, Option<bool>, bool)>| -> io::Result<()> {
            if ctl != CANCEL {
                if let (Some(st), Some((true, last_ver, _, last_dose, last_mode, armed, probing))) = (st, state.as_mut()) {
                    let cur = st.version();
                    if cur != *last_ver {
                        *last_ver = cur;
                        let live = st.control();
                        let leave_probe = *probing && !(live.enabled && live.mode == crate::steer::Mode::Auto);
                        if leave_probe {
                            *probing = false;
                        }
                        let next = crate::engine::direct_steer::resolve_live_dose(st, *armed);
                        let next_mode = crate::engine::direct_steer::wire_mode_live(st, *armed);
                        if leave_probe || next.to_bits() != last_dose.to_bits() || next_mode != *last_mode {
                            *last_dose = next;
                            *last_mode = next_mode;
                            w.tag(GO_DOSE)?;
                            w.send(u64::from(next.to_bits()))?;
                            w.tag(next_mode)?;
                            return w.flush();
                        }
                    }
                }
            }
            w.respond(ctl)
        };
        let sampled = self.kind == Kind::DSpine && ds::sampler::supported(p);
        let mut reader =
            (self.kind == Kind::DSpine).then(|| ds::Readout::new(p, prompt.len(), w.vocab() as u64));
        let mut q4 = (self.kind == Kind::DFlash2).then(|| Picker::begin(p, prompt.len()));
        let rows = reader
            .as_ref()
            .map_or_else(|| q4_needs_row(p), ds::Readout::needs_logits)
            && !sampled;
        // Qwen4 proves tokens from its own list, the Qwen3 family from the shared one.
        let shortlist_ok = self.kind == Kind::DFlash2
            && rows
            && crate::engine::qwen4::direct::shortlist::proves(p, VOCAB as u64);
        let lists_ok = self.kind == Kind::DSpine && rows && listed_pick::serves(p, w.vocab() as u64);
        w.stay_awake(rows);
        let base = p.insight.as_ref().map_or(0, InsightTap::base);
        let mut r = GenReport {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let start = Instant::now();
        // Preserve the ordinary DSpine and DFlash2 wire format, including
        // observation of committed blocks without candidate readbacks.
        if let Some((_, _, start, _, mode, _, _)) = steer_state {
            match start {
                crate::engine::direct_steer::SteerStart::Fixed(dose) => {
                    w.tag(STEER_DOSE)?;
                    w.send(u64::from(dose.to_bits()))?;
                    w.tag(mode)?;
                }
                crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                    w.tag(STEER_AUTO)?;
                    crate::engine::direct_steer::write_steer_auto(w, reading, verdict_row, |l, v| l.send(v))?;
                }
            }
        }
        let fusion = p.dfusion.as_ref().filter(|_| pin != 0);
        let capture = fusion.filter(|tap| tap.active || tap.stride != 0);
        w.tag(if capture.is_some() {
            GENERATE_DFUSION
        } else {
            GENERATE
        })?;
        w.ids(prompt)?;
        w.send(p.max_new)?;
        w.tag(p.stop_on_eos as u8)?;
        w.ids(&p.extra_eos_ids)?;
        w.tag(p.reuse().word())?;
        w.tag(rows as u8)?;
        w.tag((shortlist_ok || lists_ok) as u8)?;
        w.tag(sampled as u8)?;
        if sampled {
            for x in [p.temperature, p.top_p, p.min_p] {
                w.send(u64::from(x.to_bits()))?;
            }
            w.send(p.top_k)?;
            w.send(p.seed)?;
            w.tag(p.coupled as u8)?;
            w.tag(p.draft_trunc as u8)?;
        }
        w.tag((p.ghost.is_some() && pin != 0) as u8)?;
        w.tag(p.insight.is_some() as u8)?;
        w.send(base)?;
        w.send(pin)?;
        w.send(p.draft_tokens.word())?;
        w.tag(p.together.is_some() as u8)?;
        if let Some(t) = p.together {
            w.send(t.home as u64)?;
            w.tag(t.goes_on as u8)?;
            w.send(t.number)?;
        }
        if let Some(tap) = capture {
            w.send(u64::from(tap.stride))?;
            w.tag(tap.active as u8)?;
            w.send(u64::from(tap.limit()))?;
        }
        send_images(w, images)?;
        w.respond((control() == CANCEL) as u8)?;
        let mut rejected = None;
        let mut picked = VecDeque::new();
        let mut pending_row = None;
        let mut step = 0;
        let mut total_drafted = 0;
        // The drafts of a block that may count.
        let most = p.draft_tokens.most();
        let mut preview_width = None;
        let mut received_lattice = false;
        // The chain this parent supplied for the seed step now in flight.
        let mut chain: Option<Vec<i32>> = None;
        let mut progress = None;
        loop {
            let pos = r.generated_tokens.len();
            match w.response(pending_row)? {
                OBSERVATION => {
                    if let Some(block) = w.observation()? {
                        live.set_profile(block);
                    }
                }
                STEER_VERDICT => {
                    let verdict = crate::engine::direct_steer::read_steer_verdict(&mut w.read)?;
                    let armed = verdict.armed;
                    if let Some(st) = &self.steer {
                        crate::engine::direct_steer::record_prompt_verdict(
                            st,
                            p.steer.as_ref(),
                            p.insight.as_ref(),
                            verdict,
                        );
                    } else if let Some(req) = &p.steer {
                        req.set_verdict(armed);
                    }
                    let mut restart = false;
                    if let (Some(st), Some((_, _, _, last_dose, last_mode, armed_slot, probing))) = (&self.steer, steer_state.as_mut()) {
                        *armed_slot = Some(armed);
                        *probing = false;
                        *last_dose = crate::steer::verdict_dose(&st.patch.rule, armed);
                        *last_mode = if armed {
                            crate::engine::direct_steer::WIRE_MODE_AUTO_ARMED
                        } else {
                            crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED
                        };
                        restart = armed && *last_dose != 0.0;
                    }
                    if restart {
                        // Armed Phase 2 restarts prefill from row 0 with the steered prefix mark.
                        progress = None;
                    }
                }
                fusion::REFINE
                    if !self.seed
                        && self.kind == Kind::DFlash2
                        && pos > 0
                        && pos < limit
                        && chain.is_none()
                        && picked.is_empty()
                        && preview_width.is_none()
                        && rejected.is_none() =>
                {
                    let tap = capture.ok_or_else(|| bad("unsolicited DFusion refinement"))?;
                    chain = Some(fusion::respond(
                        w,
                        tap,
                        step,
                        pin,
                        r.generated_tokens.last(),
                    )?);
                }
                DFUSION
                    if self.kind == Kind::DSpine
                        && !self.seed
                        && pos > 0
                        && pos < limit
                        && !received_lattice
                        && picked.is_empty()
                        && preview_width.is_none()
                        && rejected.is_none() =>
                {
                    let tap = fusion
                        .filter(|tap| tap.wants(step))
                        .ok_or_else(|| bad("unsolicited DFusion lattice"))?;
                    let began = Instant::now();
                    let readout = std::time::Duration::from_nanos(w.recv()?);
                    let mut ids = w.recv_words(MAX_WIDTH)?;
                    let candidates = w.recv_words(CANDIDATES)?;
                    let scores = w.recv_words(SCORES)?;
                    let scales = w.recv_words(SCALES)?;
                    tap.lattice(&mut ids, &candidates, &scores, &scales, VOCAB as u32, step)
                        .map_err(|_| bad("invalid DFusion lattice"))?;
                    w.words(&ids)?;
                    w.flush()?;
                    tap.charge(readout.saturating_add(began.elapsed()));
                    received_lattice = true;
                }
                // TODO(proof #1217): one chain per verify step, built
                // from the committed prefix, before any of its rows is picked.
                SEED if self.seed
                    && pin != 0
                    && pos > 0
                    && pos < limit
                    && chain.is_none()
                    && picked.is_empty()
                    && preview_width.is_none()
                    && rejected.is_none() =>
                {
                    let rows = w.count(MAX_WIDTH)?;
                    if pin.checked_add(1) != Some(rows as u64) {
                        return Err(bad("unexpected DFusion seed width"));
                    }
                    // Qwen3's first verified block starts a replay chain.
                    // Qwen4 can resume one-row decoding at any boundary.
                    let can_skip = self.kind == Kind::DFlash2 || total_drafted == 0;
                    let proposed = fusion
                        .filter(|tap| tap.active)
                        .ok_or_else(|| "missing DFusion seed head".to_string())
                        .and_then(|tap| {
                            if can_skip {
                                tap.seed_or_anchor(&r.generated_tokens, rows)
                            } else {
                                tap.seed_chain(&r.generated_tokens, rows)
                            }
                        })
                        .and_then(|ids| {
                            let single = can_skip && ids.len() == 1;
                            if (!single && ids.len() != rows)
                                || ids.first() != r.generated_tokens.last()
                                || ids.iter().any(|&id| id < 0 || id as usize >= w.vocab())
                            {
                                return Err("invalid DFusion seed chain".to_string());
                            }
                            Ok(ids)
                        });
                    match proposed {
                        Ok(ids) => {
                            if ids.len() == 1 {
                                w.tag(SEED_ANCHOR)?;
                                w.send(ids[0] as u64)?;
                            } else {
                                w.tag(SEED)?;
                                w.ids(&ids)?;
                            }
                            w.flush()?;
                            chain = Some(ids);
                        }
                        Err(reason) => {
                            rejected = Some(reason);
                            w.respond(REJECTED)?;
                        }
                    }
                }
                PREFILL if pos == 0 => {
                    // TODO(proof #1217): cached rows are a fixed prefix of
                    // every monotonically advancing progress event in this job.
                    let n = w.count(prompt.len())?;
                    let cached = w.count(n)?;
                    if let Some((done, reused)) = progress {
                        if done > n || cached != reused {
                            return Err(bad("inconsistent Direct prefill progress"));
                        }
                    } else if cached > 0 {
                        live.set_cached(cached as u64);
                    }
                    progress = Some((n, cached));
                    live.prefill_progress(n as u64);
                    send_ack(w, control(), &self.steer, &mut steer_state)?;
                }
                PREVIEW
                    if pos > 0
                        && pos < limit
                        && preview_width.is_none()
                        && picked.is_empty()
                        && pending_row.is_none()
                        && pin != 0 =>
                {
                    let tap = p
                        .ghost
                        .as_ref()
                        .ok_or_else(|| bad("unsolicited Direct preview"))?;
                    let inputs = w.recv_ids(MAX_WIDTH)?;
                    // TODO(proof #1217): a preview is a whole verify block
                    // beginning at the last committed token of this request.
                    let k = inputs.len().saturating_sub(1) as u64;
                    if !self.kind.valid_block(pos, pin, k, 1)
                        || inputs.first() != r.generated_tokens.last()
                        || inputs.iter().any(|&i| i < 0 || i as usize >= w.vocab())
                        || ((self.seed || chain.is_some()) && chain.as_ref() != Some(&inputs))
                    {
                        return Err(bad("invalid Direct preview"));
                    }
                    tap.preview_inputs(&inputs[..inputs.len().min(most.saturating_add(1))], (limit - pos) as u64);
                    preview_width = Some(k);
                }
                SHORTLIST
                    if shortlist_ok
                        && rejected.is_none()
                        && pending_row.is_none()
                        && picked.len() < MAX_WIDTH =>
                {
                    let i = pos + picked.len();
                    if i >= limit {
                        return Err(bad("Direct host pick beyond budget"));
                    }
                    let picker = q4.as_mut().ok_or_else(|| bad("missing Qwen4 picker"))?;
                    match w.compact_reply(p, prompt.len(), i, &mut r, picker)? {
                        CompactReply::Token(id) => picked.push_back((id, None)),
                        CompactReply::NeedRow(id) => pending_row = Some(id),
                        CompactReply::Rejected(reason) => rejected = Some(reason),
                    }
                }
                LIST if lists_ok
                    && rejected.is_none()
                    && pending_row.is_none()
                    && picked.len() < MAX_WIDTH =>
                {
                    let i = pos + picked.len();
                    if i >= limit {
                        return Err(bad("Direct host pick beyond budget"));
                    }
                    let greedy = w.id()?;
                    let list = w.recv_list()?;
                    let vocab = w.vocab();
                    let reader = reader.as_mut().ok_or_else(|| bad("missing Direct reader"))?;
                    match reader.pick_list((prompt.len() + i) as u32, vocab, &list) {
                        Ok(Some(id)) => {
                            r.shortlist_rows += 1;
                            w.tag(TOKEN)?;
                            w.send(id as u64)?;
                            w.flush()?;
                            picked.push_back((id, None));
                        }
                        Ok(None) => {
                            pending_row = Some(greedy);
                            w.respond(NEED_ROW)?;
                        }
                        Err(reason) => {
                            rejected = Some(reason);
                            w.respond(REJECTED)?;
                        }
                    }
                }
                ROW if rows && rejected.is_none() && picked.len() < MAX_WIDTH => {
                    let greedy = w.row_prediction(&mut pending_row, &mut r)?;
                    let mut row = w.recv_row()?;
                    let i = pos + picked.len();
                    if i >= limit {
                        return Err(bad("Direct host pick beyond budget"));
                    }
                    let next = if let Some(reader) = &mut reader {
                        reader
                            .pick(
                                &mut r,
                                i,
                                (prompt.len() + i) as u32,
                                greedy as u32,
                                &mut row,
                            )
                            .map(|pick| (pick.token, pick.probabilities))
                    } else {
                        // Qwen4 draws at the input cursor. Its picker separately
                        // advances penalties and grammar at the output position.
                        let picker = q4.as_mut().ok_or_else(|| bad("missing Qwen4 picker"))?;
                        let id = if p.host_picked() || p.temperature > 0. {
                            picker.pick(p, &mut row, (prompt.len() + i - 1) as u64)
                        } else {
                            Ok(greedy)
                        };
                        id.map(|id| {
                            (
                                record_pick(
                                    p,
                                    VOCAB as u64,
                                    i,
                                    id,
                                    Some(&row),
                                    &mut r.forks,
                                    false,
                                ),
                                None,
                            )
                        })
                    };
                    match next {
                        Ok(choice) => {
                            w.tag(TOKEN)?;
                            w.send(choice.0 as u64)?;
                            w.flush()?;
                            picked.push_back(choice);
                        }
                        Err(reason) => {
                            rejected = Some(reason);
                            w.respond(REJECTED)?;
                        }
                    }
                }
                BLOCK if rejected.is_none() && pending_row.is_none() => {
                    let drafted = w.recv()?;
                    let ids = w.recv_ids(MAX_WIDTH)?;
                    let emitted = ids.len() as u64;
                    // The last few context slots may only admit a T=1 fallback.
                    let tail = self.kind == Kind::DFlash2
                        && pin != 0
                        && pos > 0
                        && prompt.len() as u64 + pos as u64 - 1 + pin.min(7) >= self.max_ctx;
                    // TODO(proof #1217): a single-row seed step
                    // needs the parent's explicit decision, never a missing
                    // preview, and can commit just one target token.
                    let single = self.seed && chain.as_ref().is_some_and(|ids| ids.len() == 1);
                    let end = pos > 0
                        && !self.seed
                        && self.kind.plain_end(pin, limit - pos.min(limit), drafted, preview_width.is_some());
                    let expected = if tail || single || end { 0 } else { pin };
                    if p.ghost.is_some()
                        && pos > 0
                        && expected != 0
                        && preview_width.take() != Some(drafted)
                    {
                        return Err(bad("Direct preview disagrees with verified width"));
                    }
                    if !self.kind.valid_block(pos, expected, drafted, emitted)
                        || pos > 0 && ids.len() > most.saturating_add(1)
                        || pos + ids.len() > limit
                        || ids.iter().any(|&i| i < 0 || i as usize >= w.vocab())
                        || rows && picked.len() != ids.len()
                    {
                        return Err(bad("unexpected committed row count"));
                    }
                    // TODO(proof #1217): a seed owner verifies only the
                    // chain this parent supplied. Each committed row before the
                    // last is one of its accepted proposals, in order.
                    let needs_chain = self.seed
                        || self.kind == Kind::DFlash2 && capture.is_some_and(|tap| tap.active);
                    if chain.is_some() || (needs_chain && pos > 0 && expected != 0) {
                        let supplied = chain
                            .take()
                            .ok_or_else(|| bad("verified block without its DFusion proposals"))?;
                        if supplied.len() as u64 != drafted + 1
                            || supplied[1..ids.len()] != ids[..ids.len() - 1]
                        {
                            return Err(bad("verified block disagrees with its DFusion proposals"));
                        }
                    }
                    let mut seen = 0;
                    loop {
                        let code = w.code()?;
                        if code == END {
                            break;
                        }
                        let bit = match code {
                            RADAR => 1,
                            PROBES => 2,
                            STEER => 4,
                            _ => return Err(bad("unknown Direct block frame")),
                        };
                        let Some(tap) = p.insight.as_ref().filter(|_| pos > 0 && seen & bit == 0)
                        else {
                            return Err(bad("unsolicited Direct block frame"));
                        };
                        seen |= bit;
                        let frame =
                            w.receive(code, base, step, (pos - 1) as u64, ids.len(), true)?;
                        tap.push(frame)
                    }
                    if pos == 0 {
                        live.first_token(Some(start.elapsed().as_secs_f64() * 1000.), 1)
                    } else {
                        step += 1
                    }
                    for id in ids {
                        if rows {
                            let pick = picked
                                .pop_front()
                                .filter(|q| q.0 == id)
                                .ok_or_else(|| bad("target pick disagrees with worker"))?;
                            if let (Some(lp), Some(tap)) = (pick.1, &p.logprobs) {
                                tap.push(lp)
                            }
                        }
                        r.generated_tokens.push(id);
                        emit(id)
                    }
                    if let Some(tap) = fusion {
                        if !self.seed {
                            tap.committed(&r.generated_tokens[pos..], drafted as usize);
                        } else if pos > 0 {
                            // The committed prefix is the only supervision.
                            tap.seed_progress(
                                &r.generated_tokens,
                                drafted as usize,
                                emitted as usize - 1,
                            );
                        }
                    }
                    received_lattice = false;
                    // The stream commits all rows of one verified launch at once.
                    // Publish after its probes and token callbacks, before the
                    // next launch can replace the pending Radar map.
                    if pos != 0 {
                        let counted = drafted.min(most as u64);
                        total_drafted += counted;
                        live.step(emitted, counted, emitted - 1);
                    }
                    send_ack(w, control(), &self.steer, &mut steer_state)?;
                }
                DONE if rejected.is_none() && picked.is_empty() && pending_row.is_none() => {
                    (self.last, self.prefix) = recv_report(w, &mut r, step)?;
                    if self.kind == Kind::DFlash2
                        && pin == 0
                        && (p.temperature > 0.0 || p.host_picked())
                    {
                        // (the worker names the weight format, only the parent knows the temperature)
                        if let Some(head) = r.method.strip_suffix("readout") {
                            r.method = format!("{head}T={:.2}", p.temperature);
                        }
                    }
                    if progress.is_some_and(|(_, cached)| r.reused_tokens != cached as u64) {
                        return Err(bad("Direct prefix reuse disagrees with prefill"));
                    }
                    if r.drafted != total_drafted {
                        return Err(bad("Direct drafted count disagrees with blocks"));
                    }
                    return Ok((Ok(r), State::Idle));
                }
                code @ (REJECTED | ERROR) => {
                    let why = w.reason()?;
                    return Ok((
                        Err(rejected.unwrap_or(why)),
                        if code == ERROR {
                            State::Closing
                        } else {
                            State::Idle
                        },
                    ));
                }
                _ => return Err(bad("unexpected Direct block worker response")),
            }
        }
    }
}

fn q4_needs_row(p: &GenParams) -> bool {
    p.temperature > 0. || p.host_picked() || p.logprobs.is_some() || p.force_tokens.is_some()
}

// TODO(proof #1217): ordinary seeded sampling can verify a block
// in order. Never advance grammar, penalties or forced-token state past a pick.
#[cfg(test)]
fn dflash_widths(prompt: &[i32], p: &GenParams) -> Result<(Vec<u64>, usize), String> {
    dflash_widths_at(prompt, p, 4096)
}
fn dflash_widths_at(
    prompt: &[i32],
    p: &GenParams,
    max_ctx: u64,
) -> Result<(Vec<u64>, usize), String> {
    if p.sample_check || matches!((p.spec_k, p.force_draft_k), (Some(x), Some(y)) if x != y) {
        return Err("unsupported sample check or conflicting Direct DFlash2 widths".into());
    }
    let pin = p.force_draft_k.or(p.spec_k);
    // A host-picked request (penalties, logit_bias, a grammar) keeps the drafter, and so does one
    // that asks for log probabilities: the parent picks and scores each verified row in order
    // with the request's picker, and the block stops at the first draft that differs from its pick.
    let named = p.draft_tokens != DraftTokens::Auto;
    if named && pin.is_some() {
        return Err("a pinned Direct DFlash2 width beside a number of draft tokens".into());
    }
    let plain = p.force_tokens.is_some()
        || p.non_speculative
        || p.draft_tokens == DraftTokens::Off
        || p.k0_plain
        || pin == Some(0);
    if pin.is_some_and(|k| k != 0 && (plain || !Kind::DFlash2.supports(k))) {
        return Err("Direct DFlash2 needs an unconstrained request at K=1, 3 or 7".into());
    }
    let mut base = p.clone();
    base.ghost = None;
    base.spec_k = None;
    base.force_draft_k = None;
    // TODO(proof #1217): parent-side DFlash2 width selection accepts steering after
    // Client::generate validates that this load was started with --steer.
    base.steer = None;
    let budget = decode::step::admit_at(prompt, &base, max_ctx)?;
    let widths = if plain {
        vec![]
    } else if let Some(k) = pin {
        vec![k]
    } else {
        p.draft_tokens.widths(&[1, 3, 7])?
    };
    Ok((widths, budget.max_new() as usize))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::prompt_store::{self, SaveAt};

    #[test]
    fn memory_search_skips_smaller_pools_and_checks_the_full_ledger() {
        use crate::decisions::HbmCat::{CatOther, CatScratch};
        let plans = [1, 4].map(|pages| {
            let mut r = MemReport::new();
            r.add(CatScratch, "step", "values", 4096);
            r.add(CatOther, "commands", "pool", pages * 4096);
            r
        });
        let ledger = plans[1].totals();
        assert!(allocated_plan(&plans, ledger, 20480).is_some());
        assert!(allocated_plan(&plans, ledger, 8192).is_none());
        let mut different = ledger;
        different.swap(3, 4);
        assert!(allocated_plan(&plans, different, 20480).is_none());
    }

    #[test]
    fn dflash_admission_keeps_the_drafter_for_every_row_the_parent_picks() {
        let mut p = GenParams::default();
        assert_eq!(dflash_widths(&[3], &p).unwrap().0, [1, 3, 7]);
        for (named, widths) in [(DraftTokens::Fixed(2), &[3][..]), (DraftTokens::UpTo(4), &[1, 3, 7]), (DraftTokens::UpTo(2), &[1, 3]), (DraftTokens::Off, &[])] {
            p.draft_tokens = named;
            assert_eq!(dflash_widths(&[3], &p).unwrap().0, widths, "{named}");
        }
        p.draft_tokens = DraftTokens::Fixed(8);
        assert!(dflash_widths(&[3], &p).is_err());
        p.draft_tokens = DraftTokens::Auto;
        for k in [1, 3, 7] {
            p.spec_k = Some(k);
            assert_eq!(dflash_widths(&[3], &p).unwrap().0, [k]);
            for n in 1..=k + 1 {
                assert!(Kind::DFlash2.valid_block(1, k, k, n));
                assert!(Kind::DFlash2.valid_block(1, u64::MAX, k, n));
            }
            assert!(!Kind::DFlash2.valid_block(1, k, k, k + 2));
        }
        // penalties, logit_bias, a grammar: the drafter stays, the parent picks the rows
        let mut q = p.clone();
        q.penalties.presence = 0.5;
        assert!(q.host_picked() && q4_needs_row(&q));
        assert_eq!(dflash_widths(&[3], &q).unwrap().0, [7]);
        q.spec_k = None;
        assert_eq!(dflash_widths(&[3], &q).unwrap().0, [1, 3, 7]);
        // log probabilities: read off the rows the parent picks
        q.logprobs = Some(crate::logprobs::LogprobTap::new(3));
        assert_eq!(dflash_widths(&[3], &q).unwrap().0, [1, 3, 7]);
        q.penalties = Default::default();
        assert!(!q.host_picked() && q4_needs_row(&q));
        assert_eq!(dflash_widths(&[3], &q).unwrap().0, [1, 3, 7]);
        q.non_speculative = true;
        assert!(dflash_widths(&[3], &q).unwrap().0.is_empty());
        p.temperature = 0.6;
        assert!(q4_needs_row(&p));
        assert_eq!(dflash_widths(&[3], &p).unwrap().0, [7]);
        p.spec_k = None;
        assert_eq!(dflash_widths(&[3], &p).unwrap().0, [1, 3, 7]);
        p.non_speculative = true;
        assert!(dflash_widths(&[3], &p).unwrap().0.is_empty());
        p.non_speculative = false;
        p.spec_k = Some(0);
        assert!(dflash_widths(&[3], &p).unwrap().0.is_empty());
        p.spec_k = None;
        p.force_tokens = Some(vec![4]);
        assert!(dflash_widths(&[3], &p).unwrap().0.is_empty());
        p.temperature = 0.;
        p.force_tokens = Some(vec![5]);
        assert!(dflash_widths(&[3], &p).unwrap().0.is_empty());
        p.force_tokens = None;
        for k in [2, 4, 8, 15, u64::MAX] {
            p.spec_k = Some(k);
            assert!(dflash_widths(&[3], &p).is_err());
            assert!(!Kind::DFlash2.valid_block(1, u64::MAX, k, 1));
        }
    }

    #[test]
    fn only_a_matching_offer_can_commit_a_prefix() {
        assert!(Kind::DSpine.valid_block(0, 7, 0, 1));
        assert!(Kind::DSpine.valid_block(1, 0, 0, 1));
        assert!(Kind::DSpine.valid_block(1, 7, 7, 8));
        assert!(Kind::DSpine.valid_block(2, u64::MAX, 15, 16));
        for (pos, pin, k, n) in [
            (0, 15, 15, 1),
            (0, 15, 0, 2),
            (1, 0, 7, 1),
            (1, 7, 15, 1),
            (1, 7, 7, 0),
            (1, 7, 7, 9),
            (1, u64::MAX, 8, 3),
            (1, u64::MAX, u64::MAX, 1),
        ] {
            assert!(!Kind::DSpine.valid_block(pos, pin, k, n));
        }
    }

    #[test]
    fn reports_each_block_before_acknowledging_the_next_launch() {
        block_round_trip(false);
    }

    #[test]
    fn dfusion_frames_keep_the_anchor_and_precede_the_matching_preview() {
        block_round_trip(true);
    }

    fn block_round_trip(capture: bool) {
        let (a, b) = UnixStream::pair().unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let live = LiveReporter::in_memory("test", "0", "ds");
        let observed = events.clone();
        let observed_progress = Arc::new(Mutex::new(Vec::new()));
        let prefill = observed_progress.clone();
        live.profile_handle()
            .set_launch_sink(Some(Box::new(move |ev| {
                if ev.kind == crate::live_report::LaunchKind::Prefill {
                    prefill
                        .lock()
                        .unwrap()
                        .push((ev.prefill_pos, ev.prompt_cached));
                }
                observed.lock().unwrap().push((
                    ev.gen_tokens,
                    ev.launch_drafted,
                    ev.launch_accepted,
                ))
            })));
        let peer = std::thread::spawn(move || {
            let mut w = Link::new(b).unwrap();
            let command = if capture { GENERATE_DFUSION } else { GENERATE };
            assert_eq!(w.code().unwrap(), command);
            assert_eq!(w.recv_ids(MAX_CTX).unwrap(), [42]);
            assert_eq!(w.recv().unwrap(), 6);
            let _ = w.flag().unwrap();
            assert!(w.recv_ids(VOCAB).unwrap().is_empty());
            assert!(w.flag().unwrap()); // allow prefix reuse
            assert!(!w.flag().unwrap()); // no host picks
            assert!(!w.flag().unwrap()); // no shortlist
            assert!(!w.flag().unwrap()); // greedy, no sampler parameters
            assert!(w.flag().unwrap()); // previews
            assert!(!w.flag().unwrap()); // no taps
            assert_eq!(w.recv().unwrap(), 0);
            assert_eq!(w.recv().unwrap(), u64::MAX);
            assert_eq!(w.recv().unwrap(), 0); // draft tokens: auto
            assert!(!w.flag().unwrap()); // read by this card alone
            if capture {
                assert_eq!(w.recv().unwrap(), 1);
                assert!(!w.flag().unwrap());
                assert_eq!(w.recv().unwrap(), 10_000);
            }
            assert_eq!(w.recv().unwrap(), 0);
            assert!(!w.flag().unwrap());
            w.tag(PREFILL).unwrap();
            w.send(1).unwrap();
            w.send(1).unwrap();
            w.flush().unwrap();
            assert!(!w.cancelled().unwrap());
            assert_eq!(observed_progress.lock().unwrap().as_slice(), &[(1, 1)]);
            let mut r = GenReport {
                method: "DSpine".into(),
                prefix_common: 1,
                reused_tokens: 1,
                prompt_tokens: 1,
                ..Default::default()
            };
            for (k, ids) in [(0, &[1][..]), (7, &[2, 3, 4][..]), (15, &[5, 6][..])] {
                if k != 0 {
                    if capture {
                        let mut proposed = [10; MAX_WIDTH];
                        proposed[0] = *r.generated_tokens.last().unwrap() as u32;
                        let candidates: Vec<u32> =
                            (0..CANDIDATES).map(|i| (i % MAX_WIDTH) as u32).collect();
                        w.tag(DFUSION).unwrap();
                        w.send(100).unwrap();
                        w.words(&proposed).unwrap();
                        w.words(&candidates).unwrap();
                        w.words(&[0; SCORES]).unwrap();
                        w.words(&[1f32.to_bits(); SCALES]).unwrap();
                        w.flush().unwrap();
                        assert_eq!(w.recv_words(MAX_WIDTH).unwrap(), proposed);
                    }
                    let mut inputs = vec![10; k as usize + 1];
                    inputs[0] = *r.generated_tokens.last().unwrap();
                    w.tag(PREVIEW).unwrap();
                    w.ids(&inputs).unwrap();
                    w.flush().unwrap();
                }
                w.tag(BLOCK).unwrap();
                w.send(k).unwrap();
                w.ids(ids).unwrap();
                w.respond(END).unwrap();
                assert!(!w.cancelled().unwrap());
                r.generated_tokens.extend_from_slice(ids);
                assert_eq!(
                    events.lock().unwrap().last().copied(),
                    Some((r.generated_tokens.len() as u64, k, ids.len() as u64 - 1))
                );
            }
            r.drafted = 22;
            r.launches = 2;
            r.draft_accepted = 3;
            send_report(&mut w, &r, None, None).unwrap();
            assert_eq!(
                &*events.lock().unwrap(),
                &[(0, 0, 0), (1, 0, 0), (4, 7, 2), (6, 15, 1)]
            );
        });
        let mut client = Client {
            family: crate::model_spec::ModelFamily::Qwen35Dense,
            kind: Kind::DSpine,
            max_ctx: 4096,
            fp8: true,
            kv: 0,
            widths: vec![15, 7],
            draft: PathBuf::new(),
            source: Source::Block { method: "dspine", fp8: true },
            seed: false,
            embeds: false,
            vision: None,
            max_patches: 0,
            steer: None,
            tapped: false,
            pending: Vec::new(),
            pending_texts: Vec::new(),
            last: None,
            prefix: None,
            park: (0, 0),
        };
        let mut ids = Vec::new();
        let mut state = State::Idle;
        let (tx, rx) = std::sync::mpsc::channel();
        let tap = crate::ghost::GhostTap::new(move |d| tx.send((d.width, d.ids.clone())).unwrap());
        let p = GenParams {
            max_new: 6,
            temperature: 0.,
            cache_prompt: true,
            ghost: Some(tap),
            dfusion: capture.then(|| {
                crate::dfusion::Tap::new(None, None, 1, Default::default()).with_limit(10_000)
            }),
            ..Default::default()
        };
        let result = client.generate(
            &mut state,
            &mut Link::new(a).unwrap(),
            &live,
            &[42],
            &p,
            None,
            &mut |id| ids.push(id),
        );
        peer.join().unwrap();
        assert_eq!(result.unwrap().generated_tokens, ids);
        if let Some(tap) = &p.dfusion {
            assert_eq!(tap.observed().frames, 2);
        }
        assert_eq!(ids, [1, 2, 3, 4, 5, 6]);
        assert_eq!(
            rx.try_iter().collect::<Vec<_>>(),
            [(7, vec![10; 5]), (15, vec![10; 2])]
        );
        assert!(state == State::Idle);
    }

    // One token left: an adaptive DFlash2 owner commits it with a plain target
    // step, without drafts and without a preview.
    #[test]
    fn the_last_token_of_a_dflash_request_may_come_without_drafts() {
        let run = |drafted: u64, preview: bool, max_new: u64| {
            let (a, b) = UnixStream::pair().unwrap();
            let peer = std::thread::spawn(move || -> io::Result<()> {
                let mut w = Link::new(b)?;
                assert_eq!(w.code()?, GENERATE);
                w.recv_ids(MAX_CTX)?;
                w.recv()?;
                w.flag()?;
                w.recv_ids(VOCAB)?;
                for _ in 0..6 {
                    w.flag()?; // cache, rows, shortlist, sampler, previews, taps
                }
                assert_eq!((w.recv()?, w.recv()?), (0, u64::MAX));
                assert_eq!(w.recv()?, 0); // draft tokens: auto
                assert!(!w.flag()?); // read by this card alone
                assert_eq!(w.recv()?, 0);
                w.flag()?;
                for (k, id) in [(0, 1), (drafted, 2)] {
                    if preview && id == 2 {
                        w.tag(PREVIEW)?;
                        w.ids(&[1, 9])?;
                    }
                    w.tag(BLOCK)?;
                    w.send(k)?;
                    w.ids(&[id])?;
                    w.respond(END)?;
                    w.cancelled()?;
                }
                let r = GenReport {
                    prompt_tokens: 1,
                    generated_tokens: vec![1, 2],
                    drafted,
                    launches: 1,
                    ..Default::default()
                };
                send_report(&mut w, &r, None, None)
            });
            let mut client = seed_client();
            (client.kind, client.seed, client.widths) = (Kind::DFlash2, false, vec![1, 3, 7]);
            let p = GenParams {
                max_new,
                temperature: 0.,
                ghost: Some(crate::ghost::GhostTap::new(|_| ())),
                ..Default::default()
            };
            let live = LiveReporter::in_memory("test", "0", "df");
            let mut link = Link::new(a).unwrap();
            let r = client.generate(&mut State::Idle, &mut link, &live, &[42], &p, None, &mut |_| ());
            drop(link);
            let _ = peer.join().unwrap();
            r.map(|r| r.generated_tokens)
        };
        assert_eq!(run(0, false, 2).unwrap(), [1, 2]);
        assert_eq!(run(1, true, 2).unwrap(), [1, 2]);
        assert!(run(0, true, 2).is_err(), "a preview promises its drafts");
        assert!(run(0, false, 3).is_err(), "an earlier step always drafts");
        assert!(!Kind::DFlash2.plain_end(7, 1, 0, false) && !Kind::DSpine.plain_end(u64::MAX, 1, 0, false));
    }

    pub(in crate::engine) fn told(cfg: &EngineConfig) -> Result<EngineConfig, String> {
        let (seed, draft, widths, model, source) = drafting(cfg)?;
        let (fp8, kv) = (model.fp8_weights, crate::engine::kv_word(&model));
        let client = Client { family: model.family, max_ctx: cfg.max_ctx, fp8, kv, widths, draft, source, seed, ..seed_client() };
        let (a, b) = UnixStream::pair().map_err(|e| e.to_string())?;
        let mut w = Link::new(a).map_err(|e| e.to_string())?;
        client.open(&mut w, cfg).and_then(|()| w.flush()).map_err(|e| e.to_string())?;
        // (the two folders go ahead of these words)
        let mut child = EngineConfig::new(cfg.model_dir.clone(), cfg.kernels_dir.clone());
        configure(&mut Link::new(b).map_err(|e| e.to_string())?, &mut child).map_err(|e| e.to_string())?;
        Ok(child)
    }

    fn seed_client() -> Client {
        Client {
            family: crate::model_spec::ModelFamily::Qwen35Dense,
            kind: Kind::DSpine,
            max_ctx: 4096,
            fp8: false,
            kv: 0,
            widths: vec![7],
            draft: PathBuf::new(),
            source: Source::Seed,
            seed: true,
            embeds: false,
            vision: None,
            max_patches: 0,
            steer: None,
            tapped: false,
            pending: Vec::new(),
            pending_texts: Vec::new(),
            last: None,
            prefix: None,
            park: (0, 0),
        }
    }

    #[test]
    fn a_worker_of_one_lane_receives_the_requested_readout() {
        use crate::engine::lm_head::LmHeadPrecision;
        let mut plain = seed_client();
        (plain.seed, plain.widths) = (false, vec![]);
        plain.fp8 = true;
        for family in [crate::model_spec::ModelFamily::Qwen35Dense, crate::model_spec::ModelFamily::Qwen35Moe] {
            plain.family = family;
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.lm_head = LmHeadPrecision::Fp8;
            plain.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut Link::new(b).unwrap(), &mut child).unwrap();
            assert_eq!((child.lm_head, child.precision), (cfg.lm_head, crate::engine::fp8_graph::WeightPrecision::Fp8));
        }
    }

    #[test]
    fn a_report_carries_what_parking_did() {
        use crate::engine::shared::park::ParkReport;
        for park in [None, Some(ParkReport { parked: true, park_bytes: 7 << 30, restored: true, restore_rows: 99_840, ..Default::default() })] {
            let (a, b) = UnixStream::pair().unwrap();
            let (mut w, mut r) = (Link::new(a).unwrap(), Link::new(b).unwrap());
            let sent = GenReport { generated_tokens: vec![5], prompt_tokens: 9, park, ..GenReport::default() };
            let stats = park.map(|_| PrefixStats { slots: 2, requests: 3, hits: 1, reused_rows: 99_840, ..Default::default() });
            send_report(&mut w, &sent, None, stats).unwrap();
            assert_eq!(r.code().unwrap(), DONE);
            let mut got = GenReport { generated_tokens: vec![5], prompt_tokens: 9, ..GenReport::default() };
            let (_, prefix) = recv_report(&mut r, &mut got, 0).unwrap();
            assert_eq!((got.park, prefix), (park, stats));
        }
    }

    // A Qwen4 owner without a drafter offers no speculation, and refuses a pinned width before
    // anything reaches its worker.
    #[test]
    fn a_qwen4_owner_without_a_drafter_refuses_a_width() {
        let cfg = EngineConfig::new("model".into(), "kernels".into());
        let mut client = Client::qwen4(&cfg, &crate::engine::qwen4::tests::spec_35b(), None, false).unwrap();
        assert!(client.widths.is_empty() && !client.seed && client.spec_info().is_none());
        let live = LiveReporter::in_memory("test", "0", "q4-direct");
        let (a, _b) = UnixStream::pair().unwrap();
        let mut w = Link::new(a).unwrap();
        for k in [1, 3, 7] {
            let mut state = State::Idle;
            let mut p = GenParams { spec_k: Some(k), ..Default::default() };
            for _ in 0..2 {
                let e = client.generate(&mut state, &mut w, &live, &[1, 2], &p, None, &mut |_| ()).unwrap_err();
                assert_eq!(e, "this model is loaded without a drafter: it runs at K=0");
                assert!(state == State::Idle);
                (p.spec_k, p.force_draft_k) = (None, Some(k));
            }
        }
    }

    #[test]
    fn a_seed_owner_opens_with_one_width_and_no_drafter() {
        let scaled = |client: &Client, rope: RopeScaling| -> io::Result<EngineConfig> {
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.rope_scaling = rope;
            client.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut Link::new(b).unwrap(), &mut child)?;
            Ok(child)
        };
        let round = |client: &Client| scaled(client, RopeScaling::Auto);
        // the positions the parent planned reach the worker
        for rope in [RopeScaling::Auto, RopeScaling::Off, RopeScaling::Yarn(None), RopeScaling::Yarn(Some(2.5))] {
            assert_eq!(scaled(&seed_client(), rope).unwrap().rope_scaling, rope);
        }
        let spec = round(&seed_client()).unwrap().spec.unwrap();
        assert!(matches!(spec.method, SpecMethod::DFusion));
        assert_eq!(spec.draft_k, [7]);
        let info = seed_client().spec_info().unwrap();
        assert_eq!(
            (info.method, info.draft_k, info.drafter_matrix),
            ("dfusion", vec![7], None)
        );
        // The DSpine form is unchanged.
        let mut dspine = seed_client();
        dspine.seed = false;
        dspine.source = Source::Block { method: "dspine", fp8: true };
        dspine.draft = "draft".into();
        dspine.widths = vec![15, 7];
        let spec = round(&dspine).unwrap().spec.unwrap();
        assert!(
            matches!(&spec.method, SpecMethod::DSpine { draft_model } if draft_model == Path::new("draft"))
        );
        assert_eq!(spec.draft_k, [15, 7]);
        assert_eq!(dspine.spec_info().unwrap().method, "dspine");
        for fp8 in [false, true] {
            dspine.source = Source::Block { method: "dspine", fp8 };
            assert_eq!(round(&dspine).unwrap().step.draft_fp8, Some(fp8));
        }
        assert!(dspine.spec_info().unwrap().drafter_matrix.is_some());
        // A DFlash2 drafter keeps its kind, its path and its one width.
        let mut dflash2 = seed_client();
        (dflash2.seed, dflash2.draft, dflash2.widths) = (false, "draft".into(), vec![7]);
        dflash2.source = Source::Block { method: "dflash2", fp8: false };
        let opened = round(&dflash2).unwrap();
        assert_eq!(opened.step.draft_fp8, Some(false));
        let spec = opened.spec.unwrap();
        // the format the parent planned reaches the worker
        dflash2.source = Source::Block { method: "dflash2", fp8: true };
        assert_eq!(round(&dflash2).unwrap().step.draft_fp8, Some(true));
        dflash2.source = Source::Block { method: "dflash2", fp8: false };
        assert!(matches!(&spec.method, SpecMethod::DFlash2 { draft_model } if draft_model == Path::new("draft")));
        assert_eq!(spec.draft_k, [7]);
        let info = dflash2.spec_info().unwrap();
        assert_eq!((info.method, info.drafter_matrix.is_some()), ("dflash2", true));
        // Without a drafter: no width, no path, no speculation in the child or the properties.
        let mut plain = seed_client();
        (plain.seed, plain.widths) = (false, vec![]);
        assert!(round(&plain).unwrap().spec.is_none() && plain.spec_info().is_none());
        plain.draft = "draft".into();
        assert!(round(&plain).is_err());
        (plain.seed, plain.draft) = (true, PathBuf::new());
        assert!(round(&plain).is_err());
        // A seed never carries two widths or a drafter checkpoint.
        let mut wrong = seed_client();
        wrong.widths = vec![15, 7];
        assert!(round(&wrong).is_err());
        let mut wrong = seed_client();
        wrong.draft = "draft".into();
        assert!(round(&wrong).is_err());
        // the K/V format of the parent's plan reaches the worker
        for (word, name, asked) in [(1, "fp8", None), (0, "bf16", None), (2, "bf16", Some(false)), (3, "bf16", Some(true))] {
            dspine.kv = word;
            let cfg = round(&dspine).unwrap();
            assert_eq!((crate::core::kv_cache::kv_dtype_name(cfg.kv_dtype), cfg.kv_fp8_values), (name, asked));
        }
        dspine.kv = 0;
        // so do the prompt tiles it settled on, as a settled choice
        for asked in [None, Some(false), Some(true)] {
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.direct_tall = asked;
            dspine.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut Link::new(b).unwrap(), &mut child).unwrap();
            assert_eq!(child.direct_tall, Some(asked == Some(true)));
        }
        // so do the prompts on disk
        for save in [None, Some(SaveAt::Last), Some(SaveAt::Row(4096))] {
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.prompt_store = Some(prompt_store::Config { dir: "/prompts".into(), save, limit: 7 << 30, any_build: save.is_some(), ends: false });
            dspine.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut Link::new(b).unwrap(), &mut child).unwrap();
            assert_eq!(child.prompt_store, cfg.prompt_store);
        }
        assert_eq!(round(&dspine).unwrap().prompt_store, None);
        // an explicit DSpine FP8 activation-scale table reaches the worker, and non-DSpine loads refuse one
        {
            let mut plain_client = seed_client();
            (plain_client.seed, plain_client.widths) = (false, vec![]);
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.step.draft_fp8_act = Some(PathBuf::from("/tmp/dspine-act.txt"));
            dspine.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut Link::new(b).unwrap(), &mut child).unwrap();
            assert_eq!(child.step.draft_fp8_act.as_deref(), Some(Path::new("/tmp/dspine-act.txt")));
            for bad_client in [&plain_client, &seed_client(), &dflash2] {
                let (a, b) = UnixStream::pair().unwrap();
                let mut w = Link::new(a).unwrap();
                bad_client.open(&mut w, &cfg).unwrap();
                w.flush().unwrap();
                let mut child = EngineConfig::new("model".into(), "kernels".into());
                assert!(configure(&mut Link::new(b).unwrap(), &mut child).is_err());
            }
        }
        // the parent's parking plan reaches the worker, and nothing else is parked there
        let child = round(&dspine).unwrap();
        assert_eq!((child.park_told, child.park), (Some((0, 0)), None));
        dspine.park = (2, 114_688);
        assert_eq!(round(&dspine).unwrap().park_told, Some((2, 114_688)));
        dspine.park = (2, 0);
        assert!(round(&dspine).is_err());
        dspine.park = (0, 0);
        // the resolved HBM cap survives the open frame, and the worker never inherits parent cards
        for cap in [None, Some(48 << 30)] {
            let (a, b) = UnixStream::pair().unwrap();
            let mut w = Link::new(a).unwrap();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.cards = Some("02:00.0".into());
            cfg.hbm_limit_bytes = cap;
            dspine.open(&mut w, &cfg).unwrap();
            w.flush().unwrap();
            let mut child = EngineConfig::new("model".into(), "kernels".into());
            child.cards = Some("01:00.0".into());
            configure(&mut Link::new(b).unwrap(), &mut child).unwrap();
            assert_eq!(child.hbm_limit_bytes, cap);
            assert_eq!(child.cards, None);
        }
    }

    #[test]
    fn a_seed_owner_takes_exactly_the_requested_chain() {
        let ask = |rows: usize, answer: &dyn Fn(&mut Link)| {
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(b).unwrap();
            answer(&mut parent);
            parent.flush().unwrap();
            let got = request_seed(&mut Link::new(a).unwrap(), rows);
            if (2..=MAX_WIDTH).contains(&rows) {
                assert_eq!(parent.code().unwrap(), SEED);
                assert_eq!(parent.recv().unwrap(), rows as u64);
            }
            got
        };
        let chain = |ids: Vec<i32>| {
            move |w: &mut Link| {
                w.tag(SEED).unwrap();
                w.ids(&ids).unwrap();
            }
        };
        assert_eq!(ask(8, &chain(vec![3; 8])).unwrap(), Some(vec![3; 8]));
        assert_eq!(
            ask(16, &chain((0..16).collect())).unwrap(),
            Some((0..16).collect())
        );
        assert_eq!(ask(2, &chain(vec![1, 2])).unwrap(), Some(vec![1, 2]));
        assert_eq!(ask(8, &|w| w.tag(REJECTED).unwrap()).unwrap(), None);
        let single = |id| {
            move |w: &mut Link| {
                w.tag(SEED_ANCHOR).unwrap();
                w.send(id).unwrap();
            }
        };
        assert_eq!(ask(8, &single(3)).unwrap(), Some(vec![3]));
        assert!(ask(8, &single(VOCAB as u64)).is_err());
        assert!(ask(8, &chain(vec![3])).is_err());
        // Wrong height, an ID outside the vocabulary, or any other frame.
        assert!(ask(8, &chain(vec![3; 7])).is_err());
        assert!(ask(8, &chain(vec![3; 16])).is_err());
        assert!(ask(8, &chain(vec![-1; 8])).is_err());
        assert!(ask(8, &chain(vec![VOCAB as i32; 8])).is_err());
        assert!(ask(8, &|w| w.tag(TOKEN).unwrap()).is_err());
        for rows in [0, 1, MAX_WIDTH + 1] {
            assert!(ask(rows, &|_| ()).is_err());
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Fault {
        None,
        CancelAfterPick,
        UncommittedPick,
        Unsolicited,
        Height,
        Twice,
        Skipped,
        Rewritten,
        Preview,
        Refused,
    }

    fn seed_round_trip(fault: Fault, hot: bool) -> (Result<GenReport, String>, State, Vec<i32>) {
        seed_owner_exchange(Kind::DSpine, fault, hot, false)
    }

    // The peer requests one chain before each step. The delayed test
    // knows only [1, 2] -> 3, the immediate one starts with [1] -> 1.
    fn seed_owner_exchange(
        kind: Kind,
        fault: Fault,
        hot: bool,
        delayed: bool,
    ) -> (Result<GenReport, String>, State, Vec<i32>) {
        let (a, b) = UnixStream::pair().unwrap();
        let sampled = matches!(fault, Fault::CancelAfterPick | Fault::UncommittedPick);
        let live = LiveReporter::in_memory("test", "0", "ds");
        let peer = std::thread::spawn(move || -> io::Result<()> {
            let mut w = Link::new(b)?;
            assert_eq!(w.code()?, if hot { GENERATE_DFUSION } else { GENERATE });
            assert_eq!(w.recv_ids(MAX_CTX)?, [42]);
            assert_eq!(w.recv()?, 6);
            let _ = w.flag()?;
            assert!(w.recv_ids(VOCAB)?.is_empty());
            assert!(w.flag()?);
            assert_eq!(w.flag()?, sampled);
            assert!(!w.flag()?); // no shortlist
            assert!(!w.flag()?);
            assert_eq!(w.flag()?, hot); // previews only with a verified chain
            assert!(!w.flag()?);
            assert_eq!(w.recv()?, 0);
            assert_eq!(w.recv()?, if hot { 7 } else { 0 });
            assert_eq!(w.recv()?, 0); // draft tokens: auto
            assert!(!w.flag()?); // read by this card alone
            if hot {
                assert_eq!(w.recv()?, 0); // no capture stride
                assert!(w.flag()?); // promoted head
                assert_eq!(w.recv()?, 0);
            }
            assert_eq!(w.recv()?, 0);
            assert!(!w.flag()?);
            let block = |w: &mut Link, k: u64, ids: &[i32]| -> io::Result<()> {
                w.tag(BLOCK)?;
                w.send(k)?;
                w.ids(ids)?;
                w.respond(END)?;
                assert!(!w.cancelled()?);
                Ok(())
            };
            if sampled {
                let mut scores = vec![0; VOCAB];
                scores[1] = 0x42c8; // BF16 100, one unambiguous draw
                w.row(1, &scores)?;
                assert_eq!(w.code()?, TOKEN);
                assert_eq!(w.id()?, 1);
                if fault == Fault::UncommittedPick {
                    return send_report(
                        &mut w,
                        &GenReport {
                            stopped_by_cancel: true,
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                }
            }
            block(&mut w, 0, &[1])?;
            let mut r = GenReport {
                method: if hot { "dfusion seed" } else { "K=0 FP8 Direct-SCAL host readout" }.into(),
                prompt_tokens: 1,
                generated_tokens: vec![1],
                ..Default::default()
            };
            if sampled {
                r.stopped_by_cancel = true;
                return send_report(&mut w, &r, None, None);
            }
            if !hot {
                if fault == Fault::Unsolicited {
                    w.tag(SEED)?;
                    w.send(8)?;
                    w.flush()?;
                    let _ = w.code();
                    return Ok(());
                }
                for id in [2, 3] {
                    block(&mut w, 0, &[id])?;
                    r.generated_tokens.push(id);
                    r.launches += 1;
                }
                return send_report(&mut w, &r, None, None);
            }
            if fault == Fault::Refused {
                // A parent without a usable head refuses at the drained
                // boundary. The owner rejects the request and stays up.
                assert!(request_seed(&mut w, 8)?.is_none());
                return w.error(REJECTED, "the DFusion seed head refused the request");
            }
            if delayed {
                assert_eq!(request_seed(&mut w, 8)?.unwrap(), [1]);
                if fault == Fault::Rewritten {
                    return block(&mut w, 7, &[2]);
                }
                block(&mut w, 0, &[2])?;
                let chain = request_seed(&mut w, 8)?.unwrap();
                assert_eq!(chain.len(), 8);
                assert_eq!(chain[..2], [2, 3]);
                w.tag(PREVIEW)?;
                w.ids(&chain)?;
                w.flush()?;
                block(&mut w, 7, &[3, 4])?;
                let last = request_seed(&mut w, 8)?.unwrap();
                let k = if kind == Kind::DFlash2 {
                    assert_eq!(last, [4]);
                    0
                } else {
                    assert_eq!(last, [4; 8]);
                    w.tag(PREVIEW)?;
                    w.ids(&last)?;
                    w.flush()?;
                    7
                };
                block(&mut w, k, &[5])?;
                r.generated_tokens.extend([2, 3, 4, 5]);
                r.launches = 3;
                r.drafted = 7 + k;
                r.draft_accepted = 1;
                return send_report(&mut w, &r, None, None);
            }
            // Two accepted proposals and a correction, then a full miss.
            for (step, ids) in [&[1, 1, 9][..], &[4][..]].into_iter().enumerate() {
                let anchor = *r.generated_tokens.last().unwrap();
                if fault != Fault::Skipped {
                    let rows = if fault == Fault::Height { 16 } else { 8 };
                    let chain = request_seed(&mut w, rows)?.expect("expected a seed chain");
                    assert_eq!(chain, [anchor; 8]);
                    if fault == Fault::Twice {
                        request_seed(&mut w, 8)?;
                    }
                }
                let mut inputs = vec![anchor; 8];
                if fault == Fault::Preview {
                    inputs[7] = 5;
                }
                w.tag(PREVIEW)?;
                w.ids(&inputs)?;
                w.flush()?;
                let mut committed = ids.to_vec();
                if fault == Fault::Rewritten && step == 0 {
                    committed[0] = 7;
                }
                block(&mut w, 7, &committed)?;
                r.generated_tokens.extend_from_slice(ids);
                r.launches += 1;
                r.drafted += 7;
                r.draft_accepted += ids.len() as u64 - 1;
            }
            send_report(&mut w, &r, None, None)
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let ghost = crate::ghost::GhostTap::new(move |d| tx.send(d.width).unwrap());
        let tap = if fault == Fault::Refused {
            // Promoted on the wire, but with no head behind it.
            crate::dfusion::Tap::remote(0, true)
        } else if delayed {
            crate::dfusion::Tap::test_seed(&[(&[1, 2], 3)])
        } else {
            crate::dfusion::Tap::test_seed(&[(&[1], 1)])
        };
        let p = GenParams {
            max_new: 6,
            temperature: if sampled { 0.6 } else { 0. },
            cache_prompt: true,
            ghost: Some(ghost),
            dfusion: hot.then_some(tap),
            ..Default::default()
        };
        let mut ids = Vec::new();
        let mut state = State::Idle;
        let mut client = seed_client();
        client.kind = kind;
        let result = client.generate(
            &mut state,
            &mut Link::new(a).unwrap(),
            &live,
            &[42],
            &p,
            None,
            &mut |id| ids.push(id),
        );
        let _ = peer.join().unwrap();
        if fault == Fault::None && hot {
            let previews = rx.try_iter().collect::<Vec<_>>();
            if kind == Kind::DFlash2 {
                assert_eq!(previews, [7]);
            } else {
                assert_eq!(previews, [7, 7]);
            }
        }
        (result, state, ids)
    }

    #[test]
    fn a_cancelled_qwen4_seed_must_account_for_its_first_host_pick() {
        for hot in [false, true] {
            let exchange = |fault| seed_owner_exchange(Kind::DFlash2, fault, hot, false);
            let (result, state, ids) = exchange(Fault::CancelAfterPick);
            let report = result.unwrap();
            assert!(state == State::Idle && report.stopped_by_cancel);
            assert_eq!(report.generated_tokens, [1]);
            assert_eq!(ids, [1]);
            assert_eq!((report.launches, report.drafted), (0, 0));
            // (without a chain the report gets the temperature, and keeps the format it came with)
            assert_eq!(report.method, if hot { "dfusion seed" } else { "K=0 FP8 Direct-SCAL host T=0.60" });
            let (result, state, ids) = exchange(Fault::UncommittedPick);
            assert!(result.is_err() && state != State::Idle);
            assert!(ids.is_empty());
        }
    }

    #[test]
    fn a_seed_only_previews_and_counts_blocks_the_parent_actually_proposed() {
        for (kind, total) in [(Kind::DFlash2, 7), (Kind::DSpine, 14)] {
            let (result, state, ids) = seed_owner_exchange(kind, Fault::None, true, true);
            let report = result.unwrap();
            assert!(state == State::Idle);
            assert_eq!(ids, [1, 2, 3, 4, 5]);
            assert_eq!(report.generated_tokens, ids);
            assert_eq!(
                (report.launches, report.drafted, report.draft_accepted),
                (3, total, 1)
            );
            let (result, state, ids) = seed_owner_exchange(kind, Fault::Rewritten, true, true);
            assert!(result.is_err() && state != State::Idle);
            assert_eq!(ids, [1]);
        }
    }

    #[test]
    fn the_parent_head_supplies_every_seed_chain_and_checks_its_block() {
        let (result, state, ids) = seed_round_trip(Fault::None, true);
        let r = result.unwrap();
        assert!(state == State::Idle);
        assert_eq!(ids, [1, 1, 1, 9, 4]);
        assert_eq!(r.generated_tokens, ids);
        assert_eq!((r.launches, r.drafted, r.draft_accepted), (2, 14, 2));
        // Any departure from one chain per verified block ends the worker.
        for fault in [
            Fault::Height,
            Fault::Twice,
            Fault::Skipped,
            Fault::Rewritten,
            Fault::Preview,
        ] {
            let (result, state, _) = seed_round_trip(fault, true);
            assert!(result.is_err(), "{fault:?}");
            assert!(state != State::Idle, "{fault:?}");
        }
        // A head that cannot propose fails the request alone.
        let (result, state, ids) = seed_round_trip(Fault::Refused, true);
        assert_eq!(result.unwrap_err(), "missing DFusion seed state");
        assert!(state == State::Idle);
        assert_eq!(ids, [1]);
    }

    #[test]
    fn a_cold_seed_request_is_plain_and_never_serves_a_chain() {
        let (result, state, ids) = seed_round_trip(Fault::None, false);
        let r = result.unwrap();
        assert!(state == State::Idle);
        assert_eq!(ids, [1, 2, 3]);
        assert_eq!((r.launches, r.drafted, r.draft_accepted), (2, 0, 0));
        let (result, state, _) = seed_round_trip(Fault::Unsolicited, false);
        assert!(result.is_err() && state != State::Idle);
    }

    #[test]
    fn dflash2_worker_shortlist_and_need_row_fallback_match_full_row_sampling() {
        use crate::engine::qwen4::direct::shortlist::{extract_shortlist_cpu, SHORTLIST_CH};
        use crate::sampler::{sample_row, SampleParams};

        let make_row = |tied: bool| {
            let mut row = vec![0xC1A0u16; VOCAB]; // -20.0 lies beyond the sampling window
            if tied {
                for k in 0..80 {
                    row[k * 2000 + 5] = 0x4060; // 3.5 -> 80-way tie spills past 64
                }
            } else {
                row[11] = 0x4080; // 4.0
                row[22] = 0x4060; // 3.5
                row[33] = 0x4040; // 3.0
            }
            row
        };

        let p = GenParams {
            max_new: 4,
            temperature: 0.75,
            top_k: 32,
            top_p: 0.93,
            seed: 9001,
            spec_k: Some(3),
            ..Default::default()
        };
        let dev = SampleParams {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            seed: p.seed,
            ..SampleParams::default()
        }
        .to_dev(VOCAB as u64);

        let rows_data = [
            make_row(false), // pos 0 (prompt anchor): SHORTLIST exact
            make_row(false), // pos 1 (block row 0): SHORTLIST exact
            make_row(true),  // pos 2 (block row 1): SHORTLIST -> NEED_ROW -> ROW fallback
            make_row(false), // pos 3 (block row 2): SHORTLIST exact
        ];
        let expected: Vec<i32> = (0..4)
            .map(|i| sample_row(&rows_data[i], &dev, 0, i as u32, true).token as i32)
            .collect();

        let (a, b) = UnixStream::pair().unwrap();
        let rows_clone = rows_data.clone();
        let peer = std::thread::spawn(move || {
            let mut w = Link::new(b).unwrap();
            assert_eq!(w.code().unwrap(), GENERATE);
            assert_eq!(w.recv_ids(MAX_CTX).unwrap(), [7]);
            assert_eq!(w.recv().unwrap(), 4);
            let _ = w.flag().unwrap(); // stop_on_eos
            assert!(w.recv_ids(VOCAB).unwrap().is_empty());
            let _ = w.flag().unwrap(); // cache_prompt
            assert!(w.flag().unwrap()); // rows = true
            assert!(w.flag().unwrap()); // shortlist_ok = true
            assert!(!w.flag().unwrap()); // sampled (DSpine on-card) = false
            assert!(!w.flag().unwrap()); // previews = false
            assert!(!w.flag().unwrap()); // insight = false
            assert_eq!(w.recv().unwrap(), 0); // base
            assert_eq!(w.recv().unwrap(), 3); // pin K=3
            assert_eq!(w.recv().unwrap(), 0); // draft tokens: auto
            assert!(!w.flag().unwrap()); // read by this card alone
            assert_eq!(w.recv().unwrap(), 0); // images = 0
            assert!(!w.flag().unwrap()); // cancelled = false

            // Prefill anchor (pos 0): SHORTLIST -> TOKEN
            let sl0 = extract_shortlist_cpu(&rows_clone[0], SHORTLIST_CH);
            w.shortlist(11, &sl0).unwrap();
            assert_eq!(w.code().unwrap(), TOKEN);
            let t0 = w.id().unwrap();
            w.tag(BLOCK).unwrap();
            w.send(0).unwrap();
            w.ids(&[t0]).unwrap();
            w.respond(END).unwrap();
            assert!(!w.cancelled().unwrap());

            // Verify block (K=3 -> 3 committed tokens):
            // row 0: SHORTLIST -> TOKEN
            let sl1 = extract_shortlist_cpu(&rows_clone[1], SHORTLIST_CH);
            w.shortlist(11, &sl1).unwrap();
            assert_eq!(w.code().unwrap(), TOKEN);
            let t1 = w.id().unwrap();

            // row 1: 80-way tie SHORTLIST -> NEED_ROW -> full ROW -> TOKEN
            let sl2 = extract_shortlist_cpu(&rows_clone[2], SHORTLIST_CH);
            w.shortlist(5, &sl2).unwrap();
            assert_eq!(w.code().unwrap(), NEED_ROW);
            w.row(5, &rows_clone[2]).unwrap();
            assert_eq!(w.code().unwrap(), TOKEN);
            let t2 = w.id().unwrap();

            // row 2: SHORTLIST -> TOKEN
            let sl3 = extract_shortlist_cpu(&rows_clone[3], SHORTLIST_CH);
            w.shortlist(11, &sl3).unwrap();
            assert_eq!(w.code().unwrap(), TOKEN);
            let t3 = w.id().unwrap();

            let committed = vec![t1, t2, t3];
            w.tag(BLOCK).unwrap();
            w.send(3).unwrap();
            w.ids(&committed).unwrap();
            w.respond(END).unwrap();
            assert!(!w.cancelled().unwrap());

            let report = GenReport {
                method: "dflash2 K=3 BF16 Direct-SCAL sampled".into(),
                prompt_tokens: 1,
                generated_tokens: vec![t0, t1, t2, t3],
                launches: 1,
                drafted: 3,
                draft_accepted: 2,
                ..Default::default()
            };
            send_report(&mut w, &report, None, None).unwrap();
        });

        let live = LiveReporter::in_memory("test", "0", "df");
        let mut client = seed_client();
        (client.kind, client.seed, client.widths) = (Kind::DFlash2, false, vec![1, 3, 7]);
        let mut state = State::Idle;
        let mut streamed = Vec::new();
        let r = client
            .generate(
                &mut state,
                &mut Link::new(a).unwrap(),
                &live,
                &[7],
                &p,
                None,
                &mut |id| streamed.push(id),
            )
            .unwrap();
        peer.join().unwrap();
        assert_eq!(r.generated_tokens, expected);
        assert_eq!(streamed, expected);
        // three rows drawn from the shortlist, the tie read in full
        assert_eq!((r.shortlist_rows, r.full_rows), (3, 1));
        assert!(state == State::Idle);
    }

    /// [host picks] A toy target behind the DFlash2 wire: the logits row that follows a
    /// history (prompt and every committed token), JSON bytes and a few other tokens on top of
    /// a random background, the end token low until the grammar lets the reply end.
    const TOY_END: i32 = 200_000;
    fn toy_row(history: &[i32]) -> Vec<u16> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in history {
            h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut next = || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            h
        };
        let mut row: Vec<u16> = (0..VOCAB)
            .map(|_| crate::fp8::f32_to_bf16_rne(-12.0 + (next() % 1000) as f32 / 100.0))
            .collect();
        // one row in four keeps the JSON bytes in the background: the admitted best is not
        // in the top 64
        let quiet = next() % 4 == 0;
        for &b in b"{}\":,ab0123456789x" {
            let v = if quiet { -9.0 } else { (next() % 600) as f32 / 100.0 - 1.0 };
            row[b as usize] = crate::fp8::f32_to_bf16_rne(v);
        }
        // a few tokens the grammar refuses, often above the JSON bytes
        for _ in 0..3 {
            let id = 1000 + (next() % 5000) as usize;
            row[id] = crate::fp8::f32_to_bf16_rne(3.0 + (next() % 400) as f32 / 100.0);
        }
        row[TOY_END as usize] = crate::fp8::f32_to_bf16_rne(0.5);
        row
    }

    /// The request of the toy target: a JSON schema over a vocabulary whose first 128 ids are
    /// bytes and whose `TOY_END` is the end token.
    fn toy_request(temperature: f32, penalties: crate::sampler_penalty::Penalties) -> GenParams {
        use crate::grammar::vocab::{Kind, TokenTable};
        let mut bytes: Vec<Vec<u8>> = (0..VOCAB)
            .map(|i| if i < 128 { vec![i as u8] } else { format!("~{i}").into_bytes() })
            .collect();
        let mut kinds = vec![Kind::Text; VOCAB];
        bytes[TOY_END as usize] = Vec::new();
        kinds[TOY_END as usize] = Kind::End;
        let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
        let schema = crate::json::parse_json(
            r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string","maxLength":3}},
                "required":["a","b"],"additionalProperties":false}"#,
        )
        .unwrap();
        let g = crate::grammar::build::schema_doc(&schema).unwrap();
        let start = g.start().unwrap();
        let plan = crate::grammar::constraint::Plan::new(g, table, None, start, "toy".into());
        GenParams {
            max_new: 28,
            temperature,
            top_k: 20,
            seed: 41,
            spec_k: Some(3),
            grammar: Some(std::sync::Arc::new(plan)),
            penalties,
            ..Default::default()
        }
    }

    /// The `K = 0` stream of a toy request: one whole row at a time, each picked by the
    /// request's picker, to the end token or the budget.
    fn toy_k0(p: &GenParams, prompt: &[i32]) -> Vec<i32> {
        let mut picker = Picker::begin(p, prompt.len());
        let mut history = prompt.to_vec();
        let mut out = Vec::new();
        while out.len() < p.max_new as usize && out.last() != Some(&TOY_END) {
            let mut row = toy_row(&history);
            let pos = (prompt.len() + out.len() - 1) as u64;
            let id = picker.pick(p, &mut row, pos).unwrap();
            out.push(id);
            history.push(id);
        }
        out
    }

    /// The worker of a toy request: each verified row goes to the parent as a shortlist (and
    /// as the whole row when the parent asks for it); the drafts are the `K = 0` stream with a
    /// wrong token at every fourth position; a block stops at the first pick that differs from
    /// its draft, at the end token or at the budget.
    /// (The Qwen3 family sends the shared list instead, and decodes one row at a time here.)
    fn toy_worker(mut w: Link, kind: Kind, prompt: Vec<i32>, k0: Vec<i32>, max_new: usize) {
        let k = if kind == Kind::DSpine { 0 } else { 3 };
        use crate::engine::qwen4::direct::shortlist::{extract_shortlist_cpu, SHORTLIST_CH};
        assert_eq!(w.code().unwrap(), GENERATE);
        assert_eq!(w.recv_ids(MAX_CTX).unwrap(), prompt);
        assert_eq!(w.recv().unwrap(), max_new as u64);
        let _ = w.flag().unwrap(); // stop_on_eos
        let _ = w.recv_ids(VOCAB).unwrap();
        let _ = w.flag().unwrap(); // cache_prompt
        assert!(w.flag().unwrap()); // rows
        assert!(w.flag().unwrap()); // shortlists
        assert!(!w.flag().unwrap()); // on-card sampling
        assert!(!w.flag().unwrap()); // previews
        assert!(!w.flag().unwrap()); // insight
        assert_eq!(w.recv().unwrap(), 0); // base
        assert_eq!(w.recv().unwrap(), k as u64); // the drafter keeps its K
        assert_eq!(w.recv().unwrap(), 0); // draft tokens: auto
        assert!(!w.flag().unwrap()); // read by this card alone
        assert_eq!(w.recv().unwrap(), 0); // images
        assert!(!w.flag().unwrap()); // cancelled
        let pick = |w: &mut Link, history: &[i32]| -> i32 {
            let row = toy_row(history);
            let key = |i: usize| (crate::sampler::key_of_bits(row[i] as u32), std::cmp::Reverse(i));
            let greedy = (0..VOCAB).max_by_key(|&i| key(i)).unwrap() as i32;
            match kind {
                Kind::DSpine => w.list(greedy, &crate::engine::direct_row_list::list_of(&row)).unwrap(),
                Kind::DFlash2 => w.shortlist(greedy, &extract_shortlist_cpu(&row, SHORTLIST_CH)).unwrap(),
            }
            match w.code().unwrap() {
                TOKEN => w.id().unwrap(),
                NEED_ROW => {
                    w.row(greedy, &row).unwrap();
                    assert_eq!(w.code().unwrap(), TOKEN);
                    w.id().unwrap()
                }
                code => panic!("unexpected parent reply {code}"),
            }
        };
        let mut history = prompt.clone();
        let mut done = vec![pick(&mut w, &history)];
        history.push(done[0]);
        w.tag(BLOCK).unwrap();
        w.send(0).unwrap();
        w.ids(&done).unwrap();
        w.respond(END).unwrap();
        assert!(!w.cancelled().unwrap());
        let mut steps = 0;
        while done.len() < max_new && done.last() != Some(&TOY_END) {
            let at = done.len();
            let drafts: Vec<i32> = (0..k)
                .map(|j| if (at + j) % 4 == 2 { b'x' as i32 } else { k0.get(at + j).copied().unwrap_or(0) })
                .collect();
            let mut block = Vec::new();
            for i in 0..=k {
                let id = pick(&mut w, &history);
                block.push(id);
                history.push(id);
                if id == TOY_END || done.len() + block.len() == max_new || i == k || drafts[i] != id {
                    break;
                }
            }
            w.tag(BLOCK).unwrap();
            w.send(k as u64).unwrap();
            w.ids(&block).unwrap();
            w.respond(END).unwrap();
            assert!(!w.cancelled().unwrap());
            done.extend(block);
            steps += 1;
        }
        let report = GenReport {
            method: if k == 0 { "K=0 BF16 Direct-SCAL host readout" } else { "dflash2 K=3 BF16 Direct-SCAL sampled" }.into(),
            prompt_tokens: prompt.len(),
            generated_tokens: done.clone(),
            launches: steps,
            drafted: k as u64 * steps,
            draft_accepted: done.len() as u64 - 1 - steps,
            stopped_by_eos: done.last() == Some(&TOY_END),
            ..Default::default()
        };
        send_report(&mut w, &report, None, None).unwrap();
    }

    /// A request of the Qwen3 family with a grammar and penalties takes its tokens from the card's lists where
    /// they decide them, from whole rows elsewhere, and its reply is the one of whole rows alone.
    #[test]
    fn a_host_picked_qwen3_request_takes_the_tokens_of_whole_rows_from_lists() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let penalties = Penalties {
            presence: 0.6,
            bias: TokenMask::new(vec![(b'1' as u32, Bias::Ban), (b'7' as u32, Bias::Add(2.0))]),
            ..Penalties::for_vocab(VOCAB as u64)
        };
        let prompt = vec![7, 9, 11];
        for temperature in [0.0, 0.8] {
            let p = GenParams { spec_k: Some(0), ..toy_request(temperature, penalties.clone()) };
            let (mut whole, mut k0) = (ds::Readout::new(&p, prompt.len(), VOCAB as u64), Vec::<i32>::new());
            while k0.len() < p.max_new as usize && k0.last() != Some(&TOY_END) {
                let mut row = toy_row(&[&prompt[..], &k0].concat());
                let at = (prompt.len() + k0.len()) as u32;
                k0.push(whole.pick(&mut GenReport::default(), k0.len(), at, 0, &mut row).unwrap().token);
            }
            let (a, b) = UnixStream::pair().unwrap();
            let worker = {
                let (prompt, k0, n) = (prompt.clone(), k0.clone(), p.max_new as usize);
                std::thread::spawn(move || toy_worker(Link::new(b).unwrap(), Kind::DSpine, prompt, k0, n))
            };
            let live = LiveReporter::in_memory("test", "0", "ds");
            let mut client = seed_client();
            (client.kind, client.seed) = (Kind::DSpine, false);
            let mut state = State::Idle;
            let r = client.generate(&mut state, &mut Link::new(a).unwrap(), &live, &prompt, &p, None, &mut |_| ()).unwrap();
            worker.join().unwrap();
            assert_eq!(r.generated_tokens, k0, "T={temperature}");
            assert!(r.shortlist_rows > 0 && r.shortlist_rows + r.full_rows == k0.len() as u64, "T={temperature}: {} {}", r.shortlist_rows, r.full_rows);
        }
    }

    /// [host picks] A DFlash2 request with a grammar and penalties keeps the drafter: the
    /// parent picks every verified row with the request's picker (from the shortlist when it
    /// proves the pick, from the whole row otherwise), the block stops at the first draft that
    /// differs, and the stream equals the request's `K = 0` stream, greedy and seeded.
    #[test]
    fn a_host_picked_dflash2_request_keeps_the_drafter_and_its_k0_stream() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let penalties = Penalties {
            presence: 0.6,
            bias: TokenMask::new(vec![(b'1' as u32, Bias::Ban), (b'7' as u32, Bias::Add(2.0))]),
            ..Penalties::for_vocab(VOCAB as u64)
        };
        let prompt = vec![7, 9, 11];
        for temperature in [0.0, 0.8] {
            let p = toy_request(temperature, penalties.clone());
            assert!(p.host_picked());
            assert_eq!(dflash_widths(&prompt, &p).unwrap().0, [3]);
            let k0 = toy_k0(&p, &prompt);
            assert_eq!(k0.last(), Some(&TOY_END), "T={temperature}: {k0:?}");
            let (a, b) = UnixStream::pair().unwrap();
            let worker = {
                let (prompt, k0, n) = (prompt.clone(), k0.clone(), p.max_new as usize);
                std::thread::spawn(move || toy_worker(Link::new(b).unwrap(), Kind::DFlash2, prompt, k0, n))
            };
            let live = LiveReporter::in_memory("test", "0", "df");
            let mut client = seed_client();
            (client.kind, client.seed, client.widths) = (Kind::DFlash2, false, vec![1, 3, 7]);
            let mut state = State::Idle;
            let mut streamed = Vec::new();
            let r = client
                .generate(&mut state, &mut Link::new(a).unwrap(), &live, &prompt, &p, None, &mut |id| {
                    streamed.push(id)
                })
                .unwrap();
            worker.join().unwrap();
            assert_eq!(r.generated_tokens, k0, "T={temperature}");
            assert_eq!(streamed, k0, "T={temperature}");
            // drafts were taken and refused, rows proven by the shortlist and read whole
            assert!(r.launches > 0 && r.draft_accepted > 0 && r.draft_accepted < r.drafted, "{r:?}");
            assert!(r.shortlist_rows > 0 && r.full_rows > 0, "T={temperature}: {} {}", r.shortlist_rows, r.full_rows);
            assert!(state == State::Idle);
        }
    }

    #[test]
    fn dflash2_worker_rejects_unsolicited_shortlist_on_ineligible_request() {
        use crate::engine::qwen4::direct::shortlist::{extract_shortlist_cpu, SHORTLIST_CH};

        let p = GenParams {
            max_new: 1,
            temperature: 0.75,
            top_k: 0, // ineligible for shortlist!
            top_p: 0.93,
            seed: 1,
            spec_k: Some(3),
            ..Default::default()
        };
        let (a, b) = UnixStream::pair().unwrap();
        let peer = std::thread::spawn(move || {
            let mut w = Link::new(b).unwrap();
            assert_eq!(w.code().unwrap(), GENERATE);
            let _ = w.recv_ids(MAX_CTX).unwrap();
            let _ = w.recv().unwrap();
            let _ = w.flag().unwrap();
            let _ = w.recv_ids(VOCAB).unwrap();
            let _ = w.flag().unwrap();
            assert!(w.flag().unwrap()); // rows = true
            assert!(!w.flag().unwrap()); // shortlist_ok = false!
            let _ = w.flag().unwrap();
            let _ = w.flag().unwrap();
            let _ = w.flag().unwrap();
            let _ = w.recv().unwrap();
            let _ = w.recv().unwrap();
            assert_eq!(w.recv().unwrap(), 0); // draft tokens: auto
            assert!(!w.flag().unwrap()); // read by this card alone
            let _ = w.recv().unwrap();
            let _ = w.flag().unwrap();

            // Send unsolicited SHORTLIST anyway -> parent MUST fail closed.
            let sl = extract_shortlist_cpu(&vec![0x3F80u16; VOCAB], SHORTLIST_CH);
            let _ = w.shortlist(0, &sl);
        });
        let live = LiveReporter::in_memory("test", "0", "df");
        let mut client = seed_client();
        (client.kind, client.seed, client.widths) = (Kind::DFlash2, false, vec![1, 3, 7]);
        let mut state = State::Idle;
        let err = client
            .generate(
                &mut state,
                &mut Link::new(a).unwrap(),
                &live,
                &[7],
                &p,
                None,
                &mut |_| {},
            )
            .unwrap_err();
        peer.join().unwrap();
        assert!(err.contains("unexpected Direct block worker response"), "{err}");
    }

    #[test]
    fn dflash_widths_accepts_per_request_steer_and_preserves_draft_widths() {
        let mut p = GenParams::default();
        p.steer = Some(crate::steer::Request::new(Some(crate::steer::Ask {
            enabled: Some(true),
            mode: Some(crate::steer::Mode::Manual),
            alpha: Some(3.5),
        })));
        assert_eq!(dflash_widths(&[7, 9], &p).unwrap().0, vec![1, 3, 7]);
        p.non_speculative = true;
        assert!(dflash_widths(&[7, 9], &p).unwrap().0.is_empty());
    }
}
