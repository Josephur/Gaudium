//! What a Direct model is loaded in, as the model screen offers it and changes it: the formats of its
//! weights, output layer and cache, its drafter and that one's format.
//!
//! What a family can do at all is one table ([`crate::engine::load_formats`]). What is possible here is
//! what a server start would take: every choice on offer has passed the start's own checks for this
//! checkpoint, these files and this card, and the formats it shows are those the admitted load runs. A
//! choice is kept in the model registry and applied at the next start, before anything is planned from the
//! options, so admission, memory plan, worker, `/props` and the names of kept prompts all follow it.
use super::direct::Refusal;
use super::*;
use crate::engine::load_formats::{self as table, Cache, Kind, Loaded, Shape, Support, Weights};
use crate::json::JsonValue;
use crate::engine::lm_head::LmHeadPrecision;
use crate::engine::part_formats::{LoadedParts, PartFormat, SCREEN};

/// Where a drafter comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Drafter {
    None,
    /// The checkpoint's own MTP head.
    Own,
    File(PathBuf),
}

/// One complete choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Choice {
    pub head_fp8: bool,
    pub weights: Weights,
    pub cache: Cache,
    pub drafter: Drafter,
    /// The drafter's weights are FP8 (`None`: no drafter).
    pub draft_fp8: Option<bool>,
    /// The parts with an option of their own, where the engine has a format for each (none named: the engine's own).
    pub parts: LoadedParts,
}

/// The options of a model that a choice replaces, as the server was started with them.
#[derive(Debug, Clone)]
pub(crate) struct Started {
    lm_head: Option<LmHeadPrecision>,
    precision: Option<crate::engine::fp8_graph::WeightPrecision>,
    parts: crate::engine::part_formats::PartFormats,
    kv: (Option<crate::decisions::KvDtype>, Option<bool>, Option<PathBuf>),
    drafter: (Option<PathBuf>, bool, Option<bool>, Option<crate::engine::step_opts::DraftHead>, Option<PathBuf>),
    fp8: (Option<PathBuf>, Option<PathBuf>),
}

impl Started {
    fn of(o: &ModelRunOptions) -> Self {
        Self {
            lm_head: o.lm_head,
            precision: o.precision,
            parts: o.parts,
            kv: (o.kv_dtype, o.kv_fp8_values, o.kv_scales.clone()),
            drafter: (o.draft_model.clone(), o.own_mtp, o.draft_fp8, o.draft_head, o.draft_beside.clone()),
            fp8: (o.fp8_act.clone(), o.fp8_cache.clone()),
        }
    }

    fn restore(self, o: &mut ModelRunOptions) {
        (o.precision, o.parts) = (self.precision, self.parts);
        o.lm_head = self.lm_head;
        (o.kv_dtype, o.kv_fp8_values, o.kv_scales) = self.kv;
        (o.draft_model, o.own_mtp, o.draft_fp8, o.draft_head, o.draft_beside) = self.drafter;
        (o.fp8_act, o.fp8_cache) = self.fp8;
    }
}

fn options_of<'a>(cfg: &'a mut ServerConfig, id: &str) -> &'a mut ModelRunOptions {
    let i = cfg.per_model.iter().position(|(k, _)| k == id).unwrap_or_else(|| {
        cfg.per_model.push((id.into(), Default::default()));
        cfg.per_model.len() - 1
    });
    &mut cfg.per_model[i].1
}

fn own<'a>(cfg: &'a ServerConfig, id: &str) -> Option<&'a ModelRunOptions> {
    cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o)
}

fn dir_of(cfg: &ServerConfig, id: &str) -> Result<PathBuf, String> {
    Ok(cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone())
}

/// `cfg` with model `id` as the server was started with it.
fn started(cfg: &ServerConfig, id: &str) -> ServerConfig {
    let mut cfg = cfg.clone();
    let o = options_of(&mut cfg, id);
    if let Some(s) = o.started.take() {
        s.restore(o);
    }
    cfg
}

/// Whether model `id` runs without the formats that were kept for it.
pub(super) fn are_lost(cfg: &ServerConfig, id: &str) -> bool {
    own(cfg, id).is_some_and(|o| o.formats_lost.is_some())
}

/// Notes why model `id` starts without the formats kept for it.
pub(super) fn lost(cfg: &mut ServerConfig, id: &str, why: String) {
    options_of(cfg, id).formats_lost = Some(plain(why));
}

/// What each Direct model loads, as this server was started.
static SERVED: std::sync::OnceLock<HashMap<String, (Choice, Option<Kind>)>> = std::sync::OnceLock::new();

/// Collect the served formats of every Direct model in `cfg` under the active selection.
pub(super) fn collect_served(cfg: &ServerConfig) -> HashMap<String, (Choice, Option<Kind>)> {
    let ids: Vec<&str> = cfg.models.iter().map(|m| m.id.as_str()).filter(|id| direct::family_of(id).is_some()).collect();
    let all = each(&ids, |id| Some((id.to_string(), current(cfg, id)?)));
    all.into_iter().flatten().collect()
}

/// Notes [`SERVED`] of `cfg`. (Asked at the start, not later: the checks of a load also note which features
/// a model can take, so they never run beside one.)
pub(super) fn note_served(cfg: &ServerConfig) {
    let _ = SERVED.set(collect_served(cfg));
}

/// The formats model `id` loads on this server; `None` for a model that no Direct selection names.
pub(super) fn served(id: &str) -> Option<&'static (Choice, Option<Kind>)> {
    SERVED.get()?.get(id)
}

/// The fields of model `id` in the catalog of the model screen.
pub(super) fn catalog(base: &ServerConfig, id: &str) -> String {
    catalog_with(base, id, served(id))
}

pub(super) fn catalog_with(base: &ServerConfig, id: &str, served: Option<&(Choice, Option<Kind>)>) -> String {
    let lost = own(base, id).and_then(|o| o.formats_lost.as_deref());
    let (set, name) = served.map_or(("null".into(), "null".into()), |(c, kind)| (json_of(c), jq(&label(c, *kind))));
    format!(r#""formats":{set},"formatsLabel":{name},"formatsChanged":{},"formatsLost":{}"#, changed(base, id), lost.map_or("null".into(), jq))
}

/// Whether model `id` runs a choice of the model screen instead of the options of the start.
pub(super) fn changed(cfg: &ServerConfig, id: &str) -> bool {
    own(cfg, id).is_some_and(|o| o.started.is_some())
}

pub(super) fn shape_of(cfg: &ServerConfig, id: &str) -> Result<(ModelSpec, Shape), String> {
    let spec = crate::engine::model_spec(&dir_of(cfg, id)?)?;
    let embeds = embed_settings_of(cfg, id, &spec).is_ok_and(|(on, ..)| on);
    let lanes = own(cfg, id).and_then(|o| o.parallel).unwrap_or(cfg.parallel);
    let shape = Shape::of(&spec, lanes, embeds);
    Ok((spec, shape))
}

/// Whether two served models read one checkpoint for the same work: a choice of one may be served by the other.
fn alike(cfg: &ServerConfig, a: &str, b: &str) -> bool {
    let lanes = |id: &str| shape_of(cfg, id).map(|(_, s)| s.lanes).ok();
    same_files(cfg, a, b) && lanes(a) == lanes(b)
}

/// [`alike`], with any number of slots: what was measured of the matrices of one holds for the other.
fn same_files(cfg: &ServerConfig, a: &str, b: &str) -> bool {
    let of = |id: &str| {
        let dir = dir_of(cfg, id).ok()?;
        Some((dir.canonicalize().unwrap_or(dir), Shape { lanes: 1, ..shape_of(cfg, id).ok()?.1 }))
    };
    direct::family_of(a).is_some() && direct::family_of(b).is_some() && of(a).is_some_and(|x| Some(x) == of(b))
}

/// The formats of this alias, by the family's format check alone: the load can still fail its placement, which
/// changes no format.
pub(super) fn judged(cfg: &ServerConfig, id: &str) -> Result<(Choice, Option<Kind>), String> {
    let mut cfg = cfg.clone();
    let engine = direct::settings(&mut cfg, id).ok_or("This server has no Direct engine for this model.")??;
    let l = loaded_at_start(&cfg, &engine)?;
    Ok((choice_of(&cfg, id, &l), l.drafter))
}

/// [`loaded`] behind the calibration that a start of `cfg` runs first, where it runs one.
fn loaded_at_start(cfg: &ServerConfig, engine: &crate::engine::EngineConfig) -> Result<Loaded, String> {
    crate::engine::fp8_pack::with_tables_to_come(direct::scales_to_come(cfg, engine), || loaded(engine))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use table::loaded;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn loaded(_: &crate::engine::EngineConfig) -> Result<Loaded, String> {
    Err("Direct workers require Linux x86-64".into())
}

/// Ensures a server-discovered drafter path is absolute so `json_of` / `parse` round-trips
/// cleanly in the registry and model screen without touching already-absolute symlink spellings.
// TODO(proof #1217): every persisted or offered `Drafter::File` path is absolute and
// accepted by `parse`, while already-absolute paths incur no filesystem I/O.
fn persistable_drafter(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        path.canonicalize()
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(&path)))
            .unwrap_or(path)
    }
}

/// `l` as a choice, with the drafter that `cfg` names.
fn choice_of(cfg: &ServerConfig, id: &str, l: &Loaded) -> Choice {
    let drafter = match own(cfg, id) {
        _ if l.drafter.is_none() => Drafter::None,
        Some(o) if o.own_mtp => Drafter::Own,
        o => o
            .and_then(|o| o.draft_model.clone())
            .map_or(Drafter::None, |p| Drafter::File(persistable_drafter(p))),
    };
    Choice { head_fp8: l.head_fp8, weights: l.weights, cache: l.cache, drafter, draft_fp8: l.draft_fp8, parts: l.parts }
}

/// Whether two drafter selections refer to the same drafter, resolving symlinks and relative
/// spellings only when raw path equality differs (so equal paths incur no filesystem I/O).
// TODO(proof #1217): equivalent canonical drafter paths compare equal everywhere in
// format resolution and admission, while distinct files or missing paths never conflate.
fn same_drafter(a: &Drafter, b: &Drafter) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (Drafter::File(pa), Drafter::File(pb)) => {
            pa.canonicalize().ok().is_some_and(|ca| pb.canonicalize().ok() == Some(ca))
        }
        _ => false,
    }
}

/// Whether `a` runs what `b` asks for, comparing drafter paths by [`same_drafter`]. A part that `b` leaves out
/// (one stored before the parts had options, or a drafter's just after it was chosen) is not asked for.
// TODO(proof #1217): every part that `b` names has that format in `a`.
fn choices_match(a: &Choice, b: &Choice) -> bool {
    a.head_fp8 == b.head_fp8
        && a.weights == b.weights
        && a.cache == b.cache
        && a.draft_fp8 == b.draft_fp8
        && same_drafter(&a.drafter, &b.drafter)
        && a.parts.all().iter().zip(b.parts.all()).all(|(a, b)| b.is_none() || *a == b)
}

/// `cfg` with model `id` in the formats of `choice`. Only what differs from the start's own options is
/// changed, so the formats of the start leave them exactly as they were. When the start's own options are
/// not loadable on their own (for example FP8 without a scale table under a card queue), `choice` is still
/// applied in full so a supported saved or requested format can override the unusable default.
// TODO(proof #1217): a choice is applied to the options of the start, never to another choice;
// `with(cfg, id, start's own choice)` keeps the options of the start, and an unusable default never blocks
// applying a supported explicit choice.
pub(super) fn with(cfg: &ServerConfig, id: &str, choice: &Choice) -> Result<ServerConfig, String> {
    if direct::family_of(id).is_none() {
        return Err("This server has no Direct engine for this model.".into());
    }
    let mut cfg = started(cfg, id);
    // (a start that its family's check alone does not take may still be one its plan takes; if
    // the default is unusable for a missing scale table or neither loads, apply `choice` in full
    // rather than probing the unusable default or blocking a supported explicit choice)
    let from = judged(&cfg, id)
        .map(|(c, _)| c)
        .or_else(|e| {
            if missing_scale_table(&e) {
                Err(e)
            } else {
                loaded_as(&cfg, id, None).map(|a| a.choice).map_err(Refusal::text)
            }
        })
        .ok();
    if from.as_ref().is_some_and(|f| choices_match(f, choice)) {
        return Ok(cfg);
    }
    let (_, shape) = shape_of(&cfg, id)?;
    // FP8 weights need a table of scales. Another served name of this checkpoint may have it.
    let lender = cfg.models.iter().map(|m| m.id.clone()).filter(|other| other != id && same_files(&cfg, id, other))
        .find_map(|other| {
            // (a choice for that name may have put its own table aside)
            let o = own(&cfg, &other)?;
            let first = o.started.as_ref().map(|s| s.fp8.clone());
            first.into_iter().chain([(o.fp8_act.clone(), o.fp8_cache.clone())]).find(|(act, cache)| act.is_some() || cache.is_some())
        });
    let o = options_of(&mut cfg, id);
    o.started = Some(Box::new(Started::of(o)));
    if from.as_ref().is_none_or(|f| f.head_fp8 != choice.head_fp8) {
        o.lm_head = Some(if choice.head_fp8 { LmHeadPrecision::Fp8 } else { LmHeadPrecision::Bf16 });
    }
    if from.as_ref().is_none_or(|f| f.weights != choice.weights) {
        o.precision = Some(choice.weights.precision().ok_or("Low-bit files are models of their own.")?);
        // (the choice names the format of all layers and experts, in place of an option for one of them)
        o.parts = crate::engine::part_formats::PartFormats { draft_experts: o.parts.draft_experts, ..Default::default() };
    }
    let fp8 = choice.weights.precision().is_some_and(|p| p.converts());
    if (fp8 || choice.draft_fp8 == Some(true)) && o.fp8_act.is_none() && o.fp8_cache.is_none() {
        (o.fp8_act, o.fp8_cache) = lender.unwrap_or_default();
    }
    if !fp8 {
        o.fp8_act = None;
        o.fp8_cache = o.fp8_cache.take().filter(|_| choice.draft_fp8 == Some(true));
    }
    if from.as_ref().is_none_or(|f| (f.weights, f.cache) != (choice.weights, choice.cache)) {
        let (dtype, values) = crate::core::kv_cache::parse_kv_cache(choice.cache.word()).ok_or("Unknown cache format")?;
        (o.kv_dtype, o.kv_fp8_values) = (Some(dtype), values);
        if from.as_ref().is_none_or(|f| f.cache.keys() != choice.cache.keys()) {
            o.kv_scales = None;
        }
    }
    let start_drafter = if o.own_mtp {
        Drafter::Own
    } else if let Some(path) = o.draft_model.as_ref().filter(|p| p.as_os_str() != "off") {
        Drafter::File(path.clone())
    } else {
        Drafter::None
    };
    // Explicit K=0 on NemoChonk must record `"off"` so `direct::prepare` does not auto-enable
    // built-in MTP again across pre-`prepare` checks and reload.
    // TODO(proof #1217): an explicit NemoChonk `Drafter::None` choice preserves K=0
    // across `formats::with`, `direct::prepare`, and registry reload.
    let none_drafter = (shape.family == ModelFamily::NemoChonk).then(|| PathBuf::from("off"));
    let unchanged_drafter = same_drafter(from.as_ref().map_or(&start_drafter, |f| &f.drafter), &choice.drafter);
    if !unchanged_drafter {
        (o.draft_model, o.own_mtp) = match &choice.drafter {
            Drafter::None => (none_drafter, false),
            Drafter::Own => (None, true),
            Drafter::File(path) => (Some(path.clone()), false),
        };
        (o.draft_fp8, o.draft_head) = (None, None);
        // (the second drafter was asked for beside the first one)
        o.draft_beside = None;
    } else if from.is_none() && choice.drafter == Drafter::None {
        o.draft_model = none_drafter;
        o.own_mtp = false;
    }
    let mut probe = cfg.clone();
    let probe_own = options_of(&mut probe, id);
    probe_own.direct_family = probe_own.direct_family.or_else(|| direct::family_of(id));
    // A NemoChonk checkpoint can select its built-in MTP during Direct admission, before the
    // original server options carry own_mtp. Check the requested head against that drafter.
    if shape.family == ModelFamily::NemoChonk && choice.drafter == Drafter::Own {
        probe_own.own_mtp = true;
    }
    let kind = planned_drafter_of(&probe, id).and_then(|(_, word, _)| Kind::ALL.into_iter().find(|k| k.word() == word));
    // (a drafter with one format has no option for it. FP8 stays named where it is not built: the load says why)
    let chosen = kind.and_then(|k| table::draft_format(&shape, k, true, choice.weights)).is_some_and(|s| s == Support::Built || choice.draft_fp8 == Some(true));
    let o = options_of(&mut cfg, id);
    if !chosen {
        (o.draft_fp8, o.draft_head) = (None, None);
    } else if from.as_ref().is_none_or(|f| (f.weights, f.draft_fp8) != (choice.weights, choice.draft_fp8) || !same_drafter(&f.drafter, &choice.drafter)) {
        // (the part of a NemoChonk drafter that has a choice here is its head)
        if shape.family == ModelFamily::NemoChonk {
            use crate::engine::step_opts::DraftHead;
            let named = o.draft_head.filter(|h| h.fp8()).unwrap_or(DraftHead::Fp8);
            o.draft_head = choice.draft_fp8.map(|fp8| if fp8 { named } else { DraftHead::Bf16 });
        } else {
            o.draft_fp8 = choice.draft_fp8;
        }
    }
    // TODO(proof #1217): each part the choice names is an option of the load, and no part of a drafter
    // is named without one.
    if shape.family == ModelFamily::NemoChonk {
        let named = choice.parts;
        if named != LoadedParts::default() && from.as_ref().is_none_or(|f| f.parts != named) {
            o.parts = named.formats;
            o.draft_fp8 = named.draft_layers.map(|f| f == PartFormat::Fp8);
        }
        if choice.drafter == Drafter::None {
            (o.parts.draft_experts, o.draft_fp8) = (None, None);
        }
    }
    Ok(cfg)
}

/// An admitted load.
#[derive(Debug, Clone)]
pub(super) struct Admitted {
    pub choice: Choice,
    pub kind: Option<Kind>,
    pub bytes: u64,
    pub images_left_out: Option<String>,
}

/// Room for the plans made side by side: each holds the whole layout of a model in memory, and the screens
/// of several people ask at once.
pub(super) struct Gate(pub(super) Mutex<usize>, pub(super) std::sync::Condvar);

static PLANS: Gate = Gate(Mutex::new(0), std::sync::Condvar::new());

impl Gate {
    // TODO(proof #1217): never more than `most` guards are held, and each frees its place once.
    pub(super) fn enter(&self, most: usize) -> impl Drop + '_ {
        struct Place<'a>(&'a Gate);
        impl Drop for Place<'_> {
            fn drop(&mut self) {
                *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
                self.0.1.notify_one();
            }
        }
        let held = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *self.1.wait_while(held, |n| *n >= most).unwrap_or_else(|e| e.into_inner()) += 1;
        Place(self)
    }
}

/// Plans at once on this host: half its processors, eight at most.
fn plans_at_once() -> usize {
    let most = if cfg!(test) { 24 } else { 8 };
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, most))
}

/// The formats model `id` runs with the options of `cfg`, by the checks of a server start on a card of
/// `capacity` bytes. Without a capacity the size of the plan refuses nothing.
pub(super) fn loaded_as(cfg: &ServerConfig, id: &str, capacity: Option<u64>) -> Result<Admitted, Refusal> {
    let _place = PLANS.enter(plans_at_once());
    let mut cfg = cfg.clone();
    let plan = direct::plan(&mut cfg, id, capacity).ok_or_else(|| Refusal::Other("This server has no Direct engine for this model.".into()))??;
    let l = loaded_at_start(&cfg, &plan.engine).map_err(Refusal::Other)?;
    Ok(Admitted {
        choice: choice_of(&cfg, id, &l),
        kind: l.drafter,
        bytes: plan.bytes,
        images_left_out: own(&cfg, id).and_then(|o| o.images_left_out.clone()),
    })
}

fn same_choice(got: &Choice, kind: Option<Kind>, choice: &Choice) -> Result<(), Refusal> {
    if choices_match(got, choice) {
        Ok(())
    } else {
        Err(Refusal::Other(format!("The engine would load {} instead.", label(got, kind))))
    }
}

/// Fast format check on `next` (already produced by [`with`]) that requires no card probe.
fn check_judged_refusal(next: &ServerConfig, id: &str, choice: &Choice) -> Result<(), Refusal> {
    match judged(next, id) {
        Ok((got, kind)) => same_choice(&got, kind, choice),
        Err(e) if missing_scale_table(&e) => Err(Refusal::Other(e)),
        Err(_) => Ok(()),
    }
}

/// [`check_judged_refusal`] formatted in the owner's words, for callers that reject invalid choices
/// before probing card capacity.
pub(super) fn check_judged(next: &ServerConfig, id: &str, choice: &Choice) -> Result<(), String> {
    check_judged_refusal(next, id, choice).map_err(|e| plain(e.text()))
}

fn admit_loaded(next: &ServerConfig, id: &str, choice: &Choice, capacity: Option<u64>) -> Result<Admitted, Refusal> {
    let got = loaded_as(next, id, capacity)?;
    same_choice(&got.choice, got.kind, choice)?;
    Ok(got)
}

/// [`loaded_as`] with `choice`, which must be what the load runs in every part, including drafter format.
// TODO(proof #1217): an admitted choice matches the resolved load in every part, never silently rewriting drafter format.
pub(super) fn admit(cfg: &ServerConfig, id: &str, choice: &Choice, capacity: Option<u64>) -> Result<Admitted, Refusal> {
    let next = with(cfg, id, choice).map_err(Refusal::Other)?;
    check_judged_refusal(&next, id, choice)?;
    admit_loaded(&next, id, choice, capacity)
}

/// The formats model `id` runs with the options of `cfg`, whatever they need of the card.
pub(super) fn current(cfg: &ServerConfig, id: &str) -> Option<(Choice, Option<Kind>)> {
    crate::engine::quietly(|| judged(cfg, id).ok().or_else(|| loaded_as(cfg, id, None).ok().map(|a| (a.choice, a.kind))))
}

fn format_word(fp8: bool) -> &'static str {
    if fp8 { "fp8" } else { "bf16" }
}

fn part_options(key: &str) -> &'static [PartFormat] {
    use PartFormat::{Bf16, File, Fp8};
    match key {
        "experts" | "draftExperts" => &[File, Bf16, Fp8],
        _ => &[Bf16, Fp8],
    }
}

fn part_label(f: PartFormat) -> &'static str {
    match f {
        PartFormat::Bf16 => "BF16",
        PartFormat::Fp8 => "FP8",
        PartFormat::File => "as in the file",
    }
}

/// The formats in one line.
pub(super) fn label(c: &Choice, kind: Option<Kind>) -> String {
    let cache = match c.cache {
        Cache::Bf16 => "BF16 cache",
        Cache::Bf16Fp8 => "BF16 keys and FP8 values",
        Cache::Fp8 => "FP8 cache",
        Cache::Fp8Int4 => "FP8 keys and INT4 values",
    };
    // An aggregate word cannot describe a mixed target or a drafter with independent layers.
    if c.parts.formats.experts.is_some() {
        let mut names: Vec<_> = SCREEN.iter().zip(c.parts.all())
            .filter_map(|((_, name), f)| Some(format!("{} {}", name.to_lowercase(), part_label(f?))))
            .collect();
        names.push(format!("{} output layer", format_word(c.head_fp8).to_uppercase()));
        names.push(cache.into());
        names.push(match c.draft_fp8 {
            Some(fp8) => format!("{} output layer {}", kind.map_or("drafter", Kind::label), format_word(fp8).to_uppercase()),
            None => "no drafter".into(),
        });
        return names.join(", ");
    }
    let drafter = match (&c.drafter, c.draft_fp8) {
        (Drafter::None, _) | (_, None) => "no drafter".into(),
        (_, Some(fp8)) => format!("{} in {}", kind.map_or("drafter", Kind::label), format_word(fp8).to_uppercase()),
    };
    let head = if c.head_fp8 { ", FP8 output layer" } else { "" };
    format!("{} weights{head}, {cache}, {drafter}", c.weights.label())
}

/// A choice as the page gets it and sends it back.
pub(super) fn json_of(c: &Choice) -> String {
    let drafter = match &c.drafter {
        Drafter::None => "none".into(),
        Drafter::Own => "own".into(),
        Drafter::File(path) => path.to_string_lossy().into_owned(),
    };
    let parts: String = SCREEN.iter().zip(c.parts.all()).filter_map(|((key, _), f)| Some(format!(",{}:{}", jq(key), jq(f?.word())))).collect();
    format!(
        r#"{{"weights":{},"keys":{},"values":{},"drafter":{},"draft":{},"head":{}{parts}}}"#,
        jq(c.weights.word()), jq(c.cache.keys()), jq(c.cache.values()), jq(&drafter),
        c.draft_fp8.map_or("null".into(), |fp8| jq(format_word(fp8))), jq(format_word(c.head_fp8))
    )
}

/// Reads [`json_of`].
pub(super) fn parse(v: &JsonValue) -> Result<Choice, String> {
    let field = |k: &str| v.get(k).and_then(JsonValue::as_str).unwrap_or("");
    let weights = Weights::ALL.into_iter().find(|w| w.word() == field("weights")).ok_or("Unknown format of the weights.")?;
    let cache = Cache::ALL.into_iter().find(|c| (c.keys(), c.values()) == (field("keys"), field("values"))).ok_or("No engine has this pair of cache formats.")?;
    let drafter = match field("drafter") {
        "none" => Drafter::None,
        "own" => Drafter::Own,
        path if path.starts_with('/') => Drafter::File(path.into()),
        _ => return Err("Unknown drafter.".into()),
    };
    let draft_fp8 = match (field("draft"), &drafter) {
        (_, Drafter::None) => None,
        ("fp8", _) => Some(true),
        ("bf16", _) => Some(false),
        _ => return Err("Unknown format of the drafter.".into()),
    };
    // A stored choice names the output layer it ran; one from before there was a
    // choice ran BF16.
    let head_fp8 = match v.get("head") {
        None => false,
        Some(word) => match word.as_str() {
            Some("bf16") => false,
            Some("fp8") => true,
            _ => return Err("Unknown format of the output layer.".into()),
        },
    };
    // TODO(proof #1217): `parse(json_of(c)) == c`: a part is read as it was written or refused.
    let mut parts = LoadedParts::default();
    for (i, (key, name)) in SCREEN.iter().enumerate() {
        let Some(word) = v.get(key) else { continue };
        let format = part_options(key).iter().copied().find(|f| word.as_str() == Some(f.word()));
        parts = parts.with(i, format.ok_or_else(|| format!("Unknown format of a part: {}.", name.to_lowercase()))?);
    }
    Ok(Choice { weights, cache, drafter, draft_fp8, head_fp8, parts })
}

/// The drafters that can be offered for model `id`: those of the served models of its checkpoint, the
/// checkpoint's own, and the ones beside it on this machine that were made for it. Every one is a folder this
/// server found itself.
fn drafters(cfg: &ServerConfig, id: &str, folders: &[PathBuf]) -> Vec<Drafter> {
    let Ok((spec, shape)) = shape_of(cfg, id) else { return Vec::new() };
    let mut found = vec![Drafter::None];
    let mut add = |d: Drafter| if !found.iter().any(|old| same_drafter(old, &d)) { found.push(d) };
    if let Some(nc) = &spec.nemochonk {
        if nc.mtp.is_some() {
            add(Drafter::Own);
        }
        return found;
    }
    if shape.family == ModelFamily::Inkling2 {
        add(Drafter::Own);
    }
    let same = |other: &str| other == id || alike(cfg, id, other);
    for (_, o) in cfg.per_model.iter().filter(|(k, _)| same(k)) {
        let first = o
            .started
            .as_ref()
            .and_then(|s| s.drafter.0.clone())
            .filter(|d| d.exists());
        first
            .into_iter()
            .chain(o.draft_model.clone())
            .filter(|d| d.as_os_str() != "off")
            .for_each(|d| add(Drafter::File(persistable_drafter(d))));
    }
    let known: std::collections::BTreeSet<_> = found.iter().filter_map(|d| match d { Drafter::File(p) => p.canonicalize().ok(), _ => None }).collect();
    let mut beside: Vec<PathBuf> = folders.iter().filter(|p| drafts_for(p, &spec) && p.canonicalize().is_ok_and(|p| !known.contains(&p))).cloned().collect();
    beside.sort();
    found.extend(beside.into_iter().map(Drafter::File));
    found
}

fn config_of(dir: &Path) -> Option<JsonValue> {
    json::parse_json(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()
}

/// A Qwen3.5-family export can drop the head without changing the layer count.
pub(super) fn has_mtp_head(dir: &Path, family: ModelFamily) -> bool {
    if matches!(family, ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe) {
        return crate::engine::qwen3::spec::mtp::check_checkpoint(dir).is_ok();
    }
    if let Some(v) = config_of(dir) {
        let layers = |v: &JsonValue| {
            ["num_mtp_layers", "mtp_num_hidden_layers", "num_nextn_predict_layers"]
                .iter()
                .any(|k| v.get(k).and_then(JsonValue::as_u64).is_some_and(|n| n > 0))
        };
        if layers(&v) || v.get("text_config").is_some_and(layers) {
            return true;
        }
    }
    std::fs::read_to_string(dir.join("params.json"))
        .ok()
        .and_then(|s| json::parse_json(&s).ok())
        .is_some_and(|v| v.get("mtp").and_then(JsonValue::as_object).is_some())
}

/// Whether the checkpoint at `dir` says it drafts for a model of these sizes. (The checks of a load have the
/// last word; this keeps the drafters of other models off the screen.)
fn drafts_for(dir: &Path, target: &ModelSpec) -> bool {
    let Some(v) = config_of(dir) else { return false };
    let named = v.get("architectures").and_then(JsonValue::as_array).is_some_and(|a| a.iter().filter_map(JsonValue::as_str).any(|a| a.contains("Draft") || a.contains("DSpine") || a.contains("Assistant")));
    let text = v.get("text_config");
    let num = |k: &str| v.get(k).or_else(|| text?.get(k)).and_then(JsonValue::as_u64);
    named && num("vocab_size").is_none_or(|n| n == target.vocab) && num("backbone_hidden_size").or_else(|| num("hidden_size")) == Some(target.hidden)
}

/// The folders beside the served checkpoints and in the registry's `roots`.
fn folders(cfg: &ServerConfig, id: &str, roots: &[PathBuf]) -> Vec<PathBuf> {
    let parent = dir_of(cfg, id).ok().and_then(|d| d.parent().map(Path::to_path_buf));
    let mut all = Vec::new();
    for dir in parent.iter().chain(roots) {
        all.extend(std::fs::read_dir(dir).into_iter().flatten().flatten().take(512).map(|e| e.path()).filter(|p| p.is_dir()));
    }
    all.sort();
    all.dedup();
    all
}

/// The parts of the screen, in its order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Weights,
    Keys,
    Values,
    Drafter,
    DraftFormat,
    Head,
    /// A part with an option of its own: its place in [`SCREEN`].
    Single(usize),
}

const PARTS: [(Part, &str, &str); 6] = [
    (Part::Weights, "weights", "Weights"),
    (Part::Keys, "keys", "Cache: keys"),
    (Part::Values, "values", "Cache: values"),
    (Part::Drafter, "drafter", "Drafter"),
    (Part::DraftFormat, "draft", "Drafter format"),
    (Part::Head, "head", "Output layer"),
];

/// What an option of the screen leads to.
#[derive(Debug, Clone)]
enum State {
    /// It can be chosen: the served model it belongs to, and the whole choice. `smaller`: only with a smaller context.
    Ok { entry: String, choice: Choice, smaller: Option<String> },
    NotBuilt(u32, String),
    NotPossible(String),
}

struct Opt {
    value: String,
    label: String,
    detail: String,
    state: State,
}

/// What the screen asks about.
struct Screen<'a> {
    base: &'a ServerConfig,
    id: &'a str,
    shape: Shape,
    own_mtp: bool,
    choice: Choice,
    /// The context asked for, over all slots (`None`: the one the model is set to).
    ctx: Option<u64>,
    /// Per-alias resolved stated card DRAM capacity (bytes), keyed by alias id for `self.id` and
    /// every redirected sibling alias in `self.names`.
    capacities: HashMap<String, Result<Option<u64>, String>>,
    drafters: Vec<Drafter>,
    /// The served models of this checkpoint, this one first: what each runs, and the weights it was started with.
    names: Vec<(String, Option<Choice>, Option<Weights>)>,
    /// The checks made for this screen: many options lead to the same choice.
    asked: Mutex<HashMap<String, Arc<std::sync::OnceLock<Result<Admitted, Refusal>>>>>,
}

/// [`Screen::names`].
fn names(base: &ServerConfig, id: &str) -> Vec<(String, Option<Choice>, Option<Weights>)> {
    let others = base.models.iter().map(|m| m.id.as_str()).filter(|other| *other != id && alike(base, id, other));
    let all: Vec<&str> = std::iter::once(id).chain(others).collect();
    let runs = |cfg: &ServerConfig, id: &str| current(cfg, id).map(|(c, _)| c);
    each(&all, |id| (id.to_string(), runs(base, id), runs(&started(base, id), id).map(|c| c.weights)))
}

/// [`Screen::entry_of`] among `names`.
fn entry_of(names: &[(String, Option<Choice>, Option<Weights>)], c: &Choice) -> Option<String> {
    let find = |want: &dyn Fn(&(String, Option<Choice>, Option<Weights>)) -> bool| names.iter().find(|n| want(n)).map(|n| n.0.clone());
    find(&|(_, runs, _)| runs.as_ref() == Some(c))
        .or_else(|| find(&|(_, _, own)| *own == Some(c.weights)))
        .or_else(|| find(&|(_, _, own)| *own == Some(Weights::Bf16)))
}

/// Whether the checkpoint of model `id` holds an MTP head to draft with.
fn own_mtp(cfg: &ServerConfig, id: &str, spec: &ModelSpec) -> Result<bool, String> {
    Ok(match &spec.nemochonk {
        Some(nc) => nc.mtp.is_some(),
        None => spec.family == ModelFamily::Inkling2 || has_mtp_head(&dir_of(cfg, id)?, spec.family),
    })
}

/// The first part of `c`, whose drafter is a `kind`, that a family does not run, by the table.
fn unbuilt(shape: &Shape, own_mtp: bool, kind: Option<Kind>, c: &Choice) -> Option<Support> {
    let drafter = kind.map(|k| table::drafter(shape, k, own_mtp));
    let draft = kind.zip(c.draft_fp8).and_then(|(k, fp8)| table::draft_format(shape, k, fp8, c.weights));
    let head = c.head_fp8.then(|| table::fp8_head(shape));
    [Some(table::weights(shape, c.weights)), Some(table::cache(shape, c.cache, c.weights)), drafter, draft, head]
        .into_iter().flatten().find(|s| *s != Support::Built)
}

impl Screen<'_> {
    fn kind_of(&self, d: &Drafter) -> Option<Kind> {
        let mut cfg = started(self.base, self.id);
        let o = options_of(&mut cfg, self.id);
        o.direct_family = direct::family_of(self.id);
        (o.draft_model, o.own_mtp) = match d {
            Drafter::None => return None,
            Drafter::Own => (None, true),
            Drafter::File(p) => (Some(p.clone()), false),
        };
        let word = planned_drafter_of(&cfg, self.id)?.1;
        Kind::ALL.into_iter().find(|k| k.word() == word)
    }

    /// The first part of `c` this family does not run, by the table.
    fn unbuilt(&self, c: &Choice) -> Option<Support> {
        unbuilt(&self.shape, self.own_mtp, self.kind_of(&c.drafter), c)
    }

    /// The served model a choice belongs to: one that runs it already, else the one whose own weights are
    /// these, so that a name with a format in it keeps meaning that format where the server has such names.
    fn entry_of(&self, c: &Choice) -> String {
        entry_of(&self.names, c).unwrap_or_else(|| self.id.into())
    }

    /// The load of `c` at the context asked for (`least`: at the smallest one).
    fn at(&self, id: &str, c: &Choice, least: bool) -> Result<Admitted, Refusal> {
        let key = format!("{id} {} {least}", json_of(c));
        let answer = Arc::clone(self.asked.lock().unwrap().entry(key).or_default());
        answer.get_or_init(|| self.check(id, c, least)).clone()
    }

    fn check(&self, id: &str, c: &Choice, least: bool) -> Result<Admitted, Refusal> {
        let base = match self.ctx.filter(|_| !least && id == self.id) {
            _ if least => {
                let slots = ctx_budget::CtxBudget::of(self.base, id).slots;
                context::with(self.base, id, KV_CHUNK * slots).map_err(Refusal::Other)?.0
            }
            Some(n) => context::with(self.base, id, n).map_err(Refusal::Other)?.0,
            None => self.base.clone(),
        };
        // Resolve against the target alias's own card capacity (never the requesting screen's
        // alias when `entry_of` redirects to another served alias), failing closed if broken.
        let capacity = match self.capacities.get(id) {
            Some(Ok(cap)) => *cap,
            Some(Err(why)) => return Err(Refusal::Other(format!("Direct alias {id}: {why}"))),
            None => return Err(Refusal::Other(format!("Direct alias {id}: card capacity was not resolved"))),
        };
        crate::engine::quietly(|| admit(&base, id, c, capacity))
    }

    /// Tries the choices in turn: the first one a start would take, or why the first of them is not.
    // TODO(proof #1217): an option is `Ok` only with a choice that passed the checks of a start.
    fn first(&self, tries: Vec<Choice>) -> State {
        let mut refused = None;
        for c in tries {
            let why = match self.unbuilt(&c) {
                Some(Support::NotYet(issue, why)) => State::NotBuilt(issue, why.into()),
                Some(Support::Never(why)) => State::NotPossible(why.into()),
                _ => {
                    let entry = self.entry_of(&c);
                    match self.at(&entry, &c, false) {
                        Ok(a) => return State::Ok { entry, choice: a.choice, smaller: None },
                        Err(Refusal::Room(why)) => match self.at(&entry, &c, true) {
                            Ok(a) => return State::Ok { entry, choice: a.choice, smaller: Some(why) },
                            Err(e) => State::NotPossible(e.text()),
                        },
                        Err(Refusal::Other(why)) => State::NotPossible(plain(why)),
                    }
                }
            };
            refused.get_or_insert(why);
        }
        refused.unwrap_or_else(|| State::NotPossible("Nothing here can be combined with it.".into()))
    }

    /// Whether the output layer stays FP8 beside weights in `w`: NemoChonk selects it independently of the layers.
    fn head_beside(&self, w: Weights) -> bool {
        self.choice.head_fp8 && (w == Weights::Fp8 || self.shape.family == ModelFamily::NemoChonk)
    }

    /// The formats a load with these weights and this drafter has unasked.
    fn unasked(&self, weights: Weights, drafter: &Drafter) -> Option<Choice> {
        let mut cfg = started(self.base, self.id);
        let act = with(&cfg, self.id, &Choice { weights, head_fp8: self.head_beside(weights), parts: table::parts_of(weights, self.choice.parts), ..self.choice.clone() }).ok()?;
        let files = own(&act, self.id).map(|o| (o.fp8_act.clone(), o.fp8_cache.clone()))?;
        let o = options_of(&mut cfg, self.id);
        (o.precision, o.kv_dtype, o.kv_fp8_values, o.draft_fp8, o.draft_head) = (weights.precision(), None, None, None, None);
        o.parts = Default::default();
        o.lm_head = own(&act, self.id).and_then(|o| o.lm_head);
        (o.fp8_act, o.fp8_cache) = files;
        (o.draft_model, o.own_mtp) = match drafter {
            Drafter::None if self.shape.family == ModelFamily::NemoChonk => (Some(PathBuf::from("off")), false),
            Drafter::None => (None, false),
            Drafter::Own => (None, true),
            Drafter::File(p) => (Some(p.clone()), false),
        };
        current(&cfg, self.id).map(|(c, _)| c)
    }

    /// The choices that a click on `value` of a part may lead to, the smallest change first. Only what hangs
    /// on that part goes with it: the cache and the drafter's format on the weights, keys and values on each
    /// other, a drafter's format on the drafter.
    fn weights_to(&self, w: Weights) -> Vec<Choice> {
        let now = &self.choice;
        let usual = |c: &Choice| self.unasked(c.weights, &c.drafter).is_some_and(|u| u.cache == c.cache && u.draft_fp8 == c.draft_fp8 && u.parts == c.parts);
        let same = Choice { weights: w, head_fp8: self.head_beside(w), parts: table::parts_of(w, now.parts), ..now.clone() };
        if now.parts.formats.experts.is_some() {
            // The independent target head, cache and drafter survive a change of preset.
            return vec![same];
        }
        let mut all = Vec::new();
        // (formats nobody chose follow the weights, as they do at a start)
        if usual(now) {
            all.extend(self.unasked(w, &now.drafter));
        }
        for cache in std::iter::once(now.cache).chain(Cache::ALL) {
            for draft_fp8 in [now.draft_fp8, now.draft_fp8.map(|_| false), now.draft_fp8.map(|_| true)] {
                let c = Choice { cache, draft_fp8, ..same.clone() };
                if !all.contains(&c) {
                    all.push(c);
                }
            }
        }
        // (what this family does not run comes last; its reason is told where nothing else is left)
        all.sort_by_key(|c| self.unbuilt(c).is_some());
        all.truncate(3);
        all
    }

    fn cache_to(&self, fits: impl Fn(&Cache) -> bool) -> Vec<Choice> {
        let near = |c: &Cache| u8::from(c.keys() != self.choice.cache.keys()) + u8::from(c.values() != self.choice.cache.values());
        let mut all: Vec<Cache> = Cache::ALL.into_iter().filter(|c| fits(c)).collect();
        all.sort_by_key(near);
        all.into_iter().map(|cache| Choice { cache, ..self.choice.clone() }).collect()
    }

    fn drafter_to(&self, d: &Drafter) -> Vec<Choice> {
        let with = |draft_fp8| Choice { drafter: d.clone(), draft_fp8, ..self.choice.clone() };
        if *d == Drafter::None {
            return vec![Choice { parts: self.choice.parts.without_drafter(), ..with(None) }];
        }
        // (an FP8 drafter is off where the family leaves it off at a start)
        let usual = self.unasked(self.choice.weights, d).and_then(|c| c.draft_fp8).unwrap_or(false);
        let mut all = vec![with(Some(self.choice.draft_fp8.unwrap_or(usual))), with(Some(usual)), with(Some(!usual))];
        all.dedup();
        // (a drafter with one format has it unasked)
        all.sort_by_key(|c| self.unbuilt(c).is_some());
        all
    }

    fn options(&self, part: Part) -> Vec<Opt> {
        let of = |value: &str, label: &str, detail: &str, state| Opt { value: value.into(), label: label.into(), detail: detail.into(), state };
        match part {
            Part::Weights => each(&Weights::ALL, |w| of(w.word(), w.label(), "", self.first(self.weights_to(*w)))),
            Part::Keys => each(&["bf16", "fp8"], |k| of(k, &k.to_uppercase(), "", self.first(self.cache_to(|c| c.keys() == *k)))),
            Part::Values => each(&["bf16", "fp8", "int4"], |v| of(v, &v.to_uppercase(), "", self.first(self.cache_to(|c| c.values() == *v)))),
            Part::Drafter => {
                let mut all = each(&self.drafters, |d| {
                    let kind = self.kind_of(d).map_or("None", Kind::label);
                    let (value, detail) = match d {
                        Drafter::None => ("none".into(), String::new()),
                        Drafter::Own => ("own".into(), "in the model's own file".into()),
                        Drafter::File(p) => (p.to_string_lossy().into_owned(), dir_name(p).unwrap_or_default()),
                    };
                    of(&value, kind, &detail, self.first(self.drafter_to(d)))
                });
                // (one that only lies beside the checkpoint and that no start takes was made for another model)
                let (known, mut i) = (drafters(self.base, self.id, &[]), 0);
                all.retain(|o| {
                    let d = &self.drafters[i];
                    i += 1;
                    known.contains(d) || *d == self.choice.drafter || !matches!(&o.state, State::NotPossible(_)) && self.kind_of(d).is_some()
                });
                // a kind without a file here is shown too, with what is missing: the engine's part or the file
                for kind in Kind::ALL {
                    if all.iter().any(|o| o.label == kind.label()) {
                        continue;
                    }
                    let state = match table::drafter(&self.shape, kind, self.own_mtp) {
                        Support::Built => State::NotPossible(format!("There is no {} drafter for this model on this machine.", kind.label())),
                        Support::NotYet(issue, why) => State::NotBuilt(issue, why.into()),
                        Support::Never(why) => State::NotPossible(why.into()),
                    };
                    all.push(of(kind.word(), kind.label(), "", state));
                }
                all
            }
            Part::DraftFormat => each(&[false, true], |&fp8| of(format_word(fp8), &format_word(fp8).to_uppercase(), "", self.draft_format(fp8))),
            Part::Head => each(&[false, true], |&head_fp8| {
                let word = format_word(head_fp8);
                of(word, &word.to_uppercase(), "", self.first(vec![Choice { head_fp8, ..self.choice.clone() }]))
            }),
            Part::Single(i) => {
                each(part_options(SCREEN[i].0), |&f| {
                    let name = if f == PartFormat::File { "As in the file" } else { part_label(f) };
                    of(f.word(), name, "", self.first(vec![self.part_to(i, f)]))
                })
            }
        }
    }

    /// The choice with part `i` of [`SCREEN`] in `format` and nothing else changed.
    fn part_to(&self, i: usize, format: PartFormat) -> Choice {
        let parts = self.choice.parts.with(i, format);
        Choice { parts, weights: table::word_of(&parts).unwrap_or(self.choice.weights), ..self.choice.clone() }
    }

    fn draft_format(&self, fp8: bool) -> State {
        let Some(kind) = self.kind_of(&self.choice.drafter) else {
            return State::NotPossible("No drafter is chosen.".into());
        };
        let next = Choice { draft_fp8: Some(fp8), ..self.choice.clone() };
        if table::draft_format(&self.shape, kind, fp8, self.choice.weights).is_some() || self.choice.draft_fp8 == Some(fp8) {
            return self.first(vec![next]);
        }
        // the engine settles it: the other format is told apart by what decides it
        State::NotBuilt(447, format!("This drafter takes the format of the model's weights, {}.", self.choice.weights.label()))
    }
}

/// `make` of every item, side by side: each asks the checks of a start.
// TODO(proof #1217): worker threads inherit any thread-local Direct selection scope
// without mutating process-wide `SELECTION`, preserving nested scopes and concurrent isolation.
pub(super) fn each<T: Sync, R: Send>(items: &[T], make: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let scoped = direct::scoped_selection_snapshot();
    #[cfg(test)]
    let test_probes = crate::engine::direct_hbm::snapshot_test_probes();
    std::thread::scope(|scope| {
        let all: Vec<_> = items
            .iter()
            .map(|item| {
                let make = &make;
                let scoped = scoped.clone();
                #[cfg(test)]
                let probes = test_probes.clone();
                scope.spawn(move || {
                    let _selection = scoped.as_ref().map(direct::scope_selection);
                    #[cfg(test)]
                    if let Some(fixture) = probes {
                        return crate::engine::direct_hbm::with_test_probes(fixture, || make(item));
                    }
                    make(item)
                })
            })
            .collect();
        all.into_iter().map(|t| crate::joined(t.join())).collect()
    })
}

fn missing_scale_table(why: &str) -> bool {
    why.contains("activation-scale table") || why.contains("activation scale table")
}

/// The refusal of a load in the owner's words where it is only a missing file.
fn plain(why: String) -> String {
    if missing_scale_table(&why) {
        return "FP8 needs a table of scales made for this model, and it is not on this machine.".into();
    }
    why
}

/// The choices of model `id` for the model screen. `v`: the choice and the context the screen has now, both
/// optional. Resolves physical card capacity per alias (including any sibling alias that a choice redirects to).
pub(super) fn describe(base: &ServerConfig, id: &str, v: &JsonValue, roots: &[PathBuf]) -> Result<String, String> {
    describe_with_capacity(base, id, v, &context::capacity_for, roots)
}

/// [`describe`] with an injectable per-alias capacity resolver (`cap_of`).
// TODO(proof #1217): every alias evaluated by the screen (both `id` and any redirected
// sibling alias in `names`) is checked against its own resolved card capacity, failing closed on
// missing or unreadable cards without falling back to another alias's capacity.
pub(super) fn describe_with_capacity(
    base: &ServerConfig,
    id: &str,
    v: &JsonValue,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
    roots: &[PathBuf],
) -> Result<String, String> {
    let id = &base.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.id;
    if direct::family_of(id).is_none() {
        return Err("The formats of this entry are fixed when the server starts.".into());
    }
    let (spec, shape) = shape_of(base, id)?;
    let set = crate::engine::quietly(|| loaded_as(base, id, None)).map_err(Refusal::text)?;
    let drafters = drafters(base, id, &folders(base, id, roots));
    let asked = v.get("formats").filter(|f| !matches!(f, JsonValue::Null)).map(|f| offered(parse(f)?, &drafters)).transpose()?;
    let names = names(base, id);
    let capacities: HashMap<String, Result<Option<u64>, String>> = names
        .iter()
        .map(|(alias, _, _)| (alias.clone(), cap_of(base, alias)))
        .collect();
    let own_capacity = capacities
        .get(id)
        .cloned()
        .unwrap_or_else(|| cap_of(base, id))
        .map_err(|e| format!("Direct alias {id}: {e}"))?;
    let screen = Screen {
        base, id, shape, own_mtp: own_mtp(base, id, &spec)?,
        choice: asked.unwrap_or_else(|| set.choice.clone()),
        ctx: v.get("context").and_then(JsonValue::as_u64), capacities, drafters, names, asked: Default::default(),
    };
    // (single parts stand below what speaks for all of them: the trunk's below the weights, the drafter's last)
    let single: Vec<_> = SCREEN.iter().enumerate().filter(|(i, _)| screen.choice.parts.all()[*i].is_some())
        .map(|(i, (key, label))| (Part::Single(i), *key, *label)).collect();
    let (trunk, drafts): (Vec<_>, Vec<_>) = single.into_iter().partition(|(_, key, _)| !key.starts_with("draft"));
    let own_head = !drafts.is_empty();
    let shown: Vec<_> = PARTS[..1].iter().copied().chain(trunk).chain(PARTS[1..].iter().copied()).chain(drafts)
        .filter(|(part, _, _)| *part != Part::DraftFormat || screen.choice.parts.formats.experts.is_none() || own_head)
        .map(|(part, key, label)| (part, key, if own_head && part == Part::DraftFormat { "Drafter output layer" } else { label })).collect();
    let parts = each(&shown, |(part, key, label)| {
        let now = match *part {
            // (a mix of parts is none of the words)
            Part::Weights if table::parts_of(screen.choice.weights, screen.choice.parts) != screen.choice.parts => "mixed".into(),
            Part::Weights => screen.choice.weights.word().to_string(),
            Part::Keys => screen.choice.cache.keys().into(),
            Part::Values => screen.choice.cache.values().into(),
            Part::Drafter => match &screen.choice.drafter { Drafter::None => "none".into(), Drafter::Own => "own".into(), Drafter::File(p) => p.to_string_lossy().into_owned() },
            Part::DraftFormat => screen.choice.draft_fp8.map(format_word).unwrap_or_default().into(),
            Part::Head => format_word(screen.choice.head_fp8).into(),
            Part::Single(i) => screen.choice.parts.all()[i].map_or("", PartFormat::word).into(),
        };
        let weights = screen.choice.weights;
        let note = (*part == Part::Weights).then(|| match now.as_str() {
            "mixed" => "Mixed weights. Choose a preset to set all five target parts together.".into(),
            _ if screen.choice.parts.formats.experts.is_some() => "Presets set the five target parts below. Output layers, cache and drafter settings stay unchanged.".into(),
            _ => format!("{}: {}.", weights.label(), weights.covers(&screen.shape)),
        });
        let options: Vec<_> = screen.options(*part).iter().map(|o| option_json(o, *part, &screen)).collect();
        format!(r#"{{"key":{},"label":{},"note":{},"value":{},"options":[{}]}}"#, jq(key), jq(label), note.as_deref().map_or("null".into(), jq), jq(&now), options.join(","))
    });
    let plan = match screen.at(id, &screen.choice, false) {
        Ok(a) => format!(r#"{{"bytes":{},"refused":null,"images":{}}}"#, a.bytes, a.images_left_out.as_deref().map_or("null".into(), jq)),
        Err(e) => format!(r#"{{"bytes":null,"refused":{},"images":null}}"#, jq(&plain(e.text()))),
    };
    let kind = screen.kind_of(&screen.choice.drafter);
    let untested = (!table::ran_on_card(&screen.shape, &table::Loaded { parts: screen.choice.parts, head_fp8: screen.choice.head_fp8, weights: screen.choice.weights, cache: screen.choice.cache, drafter: kind, draft_fp8: screen.choice.draft_fp8 }))
        .then_some("No card run of this combination is on record for this model family.");
    Ok(format!(
        r#"{{"id":{},"formats":{},"set":{},"changed":{},"label":{},"limit":{},"plan":{plan},"untested":{},"parts":[{}]}}"#,
        jq(id), json_of(&screen.choice), json_of(&set.choice), changed(base, id), jq(&label(&screen.choice, kind)),
        own_capacity.map_or("null".into(), |n| crate::engine::direct_hbm::limit_of(n).to_string()),
        untested.map_or("null".into(), jq), parts.join(",")
    ))
}

fn option_json(o: &Opt, part: Part, screen: &Screen) -> String {
    let state = match &o.state {
        State::Ok { entry, choice, smaller } => {
            // the parts that go with the click, besides the one clicked
            let (now, mut also) = (&screen.choice, Vec::new());
            let mut say = |own: Part, moved: bool, what: String| if moved && own != part { also.push(jq(&what)) };
            say(Part::Head, now.head_fp8 != choice.head_fp8, format!("output layer {}", format_word(choice.head_fp8).to_uppercase()));
            // (the word for all weights follows from the single parts; what it does not speak for is told)
            if part == Part::Weights {
                for (i, (_, name)) in SCREEN.iter().enumerate() {
                    if let Some(f) = choice.parts.all()[i] {
                        say(Part::Single(i), now.parts.all()[i] != Some(f), format!("{} {}", name.to_lowercase(), part_label(f)));
                    }
                }
            }
            say(Part::Weights, !matches!(part, Part::Single(_)) && now.weights != choice.weights, format!("weights {}", choice.weights.label()));
            say(Part::Keys, now.cache.keys() != choice.cache.keys(), format!("keys {}", choice.cache.keys().to_uppercase()));
            say(Part::Values, now.cache.values() != choice.cache.values(), format!("values {}", choice.cache.values().to_uppercase()));
            if let (Some(a), Some(b)) = (now.draft_fp8, choice.draft_fp8) {
                say(Part::DraftFormat, a != b, format!("drafter {}", format_word(b).to_uppercase()));
            }
            format!(r#""state":"ok","entry":{},"formats":{},"also":[{}],"why":{}"#, jq(entry), json_of(choice), also.join(","), smaller.as_deref().map_or("null".into(), jq))
        }
        State::NotBuilt(issue, why) => format!(r#""state":"later","issue":{},"why":{}"#, if *issue == 0 { "null".into() } else { issue.to_string() }, jq(why)),
        State::NotPossible(why) => format!(r#""state":"never","why":{}"#, jq(why)),
    };
    format!(r#"{{"value":{},"label":{},"detail":{},{state}}}"#, jq(&o.value), jq(&o.label), jq(&o.detail))
}

/// `choice`, when its drafter is one of `drafters`: a path of the client's is read only when this server found
/// that folder itself. Always returns an absolute path for [`Drafter::File`] so persisted registry lines
/// round-trip through [`parse`].
fn offered(choice: Choice, drafters: &[Drafter]) -> Result<Choice, String> {
    if let Some(found) = drafters.iter().find(|d| same_drafter(d, &choice.drafter)) {
        let drafter = match found {
            Drafter::File(p) if !p.is_absolute() => Drafter::File(persistable_drafter(p.clone())),
            _ => found.clone(),
        };
        Ok(Choice { drafter, ..choice })
    } else {
        Err("This drafter is not one of this model's. Choose one of the drafters shown.".into())
    }
}

/// The formats nearest to `now` (without: those model `id` is set to) that a DFusion file with `needs` was
/// made for, when a start would take them, and the served model they belong to. The caller holds the file against them: names alone prove nothing.
// TODO(proof #1217): only a part that a file is tied to changes, and the result is admitted.
pub(super) fn matching(cfg: &ServerConfig, id: &str, now: Option<&Choice>, needs: &crate::dfusion::Needs, roots: &[PathBuf]) -> Option<(String, Choice)> {
    let now = now.cloned().or_else(|| current(cfg, id).map(|(c, _)| c))?;
    // (the two hold the same numbers)
    let plain = |w: Weights| if w == Weights::Lbf16 { Weights::Bf16 } else { w };
    let folder = |d: &Drafter| match d {
        Drafter::File(p) => dir_name(p),
        Drafter::None => Some(String::new()),
        Drafter::Own => None,
    };
    // (a served name that runs these formats already is the nearest there is)
    let names = names(cfg, id);
    let runs = |c: &Choice| plain(c.weights).word() == needs.weights && c.cache.keys() == needs.keys && folder(&c.drafter).as_deref() == Some(&needs.drafter);
    if let Some((entry, Some(own), _)) = names.iter().find(|(_, own, _)| own.as_ref().is_some_and(runs)) {
        return Some((entry.clone(), own.clone()));
    }
    let weights = std::iter::once(now.weights).chain(Weights::ALL).find(|w| plain(*w).word() == needs.weights)?;
    // (the values follow the weights in some families, and no file is tied to them)
    let mut caches: Vec<_> = std::iter::once(now.cache).chain(Cache::ALL).filter(|c| c.keys() == needs.keys).collect();
    caches.dedup();
    let drafter = std::iter::once(now.drafter.clone()).chain(drafters(cfg, id, &folders(cfg, id, roots)))
        .find(|d| folder(d).as_deref() == Some(&needs.drafter))?;
    let mut formats = match drafter {
        Drafter::None => vec![None],
        _ => vec![now.draft_fp8.or(Some(false)), Some(false), Some(true)],
    };
    formats.dedup();
    let head_fp8 = now.head_fp8 && (weights == Weights::Fp8 || shape_of(cfg, id).ok()?.1.family == ModelFamily::NemoChonk);
    let mut parts = if weights == now.weights { now.parts } else { table::parts_of(weights, now.parts) };
    if drafter == Drafter::None { parts = parts.without_drafter(); }
    caches.iter().flat_map(|&cache| formats.iter().map(move |&draft_fp8| (cache, draft_fp8)))
        .map(|(cache, draft_fp8)| Choice { parts, head_fp8, weights, cache, drafter: drafter.clone(), draft_fp8 })
        .find_map(|c| {
            let entry = entry_of(&names, &c).unwrap_or_else(|| id.into());
            crate::engine::quietly(|| admit(cfg, &entry, &c, None)).ok().map(|_| (entry, c))
        })
}

/// The choice in a request for model `id`. Every use of a client's choice starts here.
// TODO(proof #1217): a choice from here names no folder that this server did not find itself.
pub(super) fn asked(cfg: &ServerConfig, id: &str, v: &JsonValue, roots: &[PathBuf]) -> Result<Choice, String> {
    offered(parse(v)?, &drafters(cfg, id, &folders(cfg, id, roots)))
}

/// Refuses a choice with a part that the family of model `id` does not run, in the words of the table and
/// before anything is planned: a plan of it could only be one of other formats.
// TODO(proof #1217): no context is told for formats other than the ones that were asked for.
pub(super) fn refuse_unbuilt(cfg: &ServerConfig, id: &str, choice: &Choice) -> Result<(), String> {
    let (spec, shape) = shape_of(cfg, id)?;
    let mut next = with(cfg, id, choice)?;
    let probe_own = options_of(&mut next, id);
    probe_own.direct_family = probe_own.direct_family.or_else(|| direct::family_of(id)).or(Some(shape.family));
    if shape.family == ModelFamily::NemoChonk && choice.drafter == Drafter::Own {
        probe_own.own_mtp = true;
    }
    let kind = (choice.drafter != Drafter::None).then(|| planned_drafter_of(&next, id)).flatten()
        .and_then(|(_, word, _)| Kind::ALL.into_iter().find(|k| k.word() == word));
    match unbuilt(&shape, own_mtp(cfg, id, &spec)?, kind, choice) {
        Some(Support::NotYet(_, why) | Support::Never(why)) => Err(why.into()),
        _ => Ok(()),
    }
}

/// The registry's line for `choice` ([`asked`]) of model `id`, after the checks of a start: at `cfg`, which has the
/// context it is loaded with. `None`: the start's own formats, which need no line. With it the configuration.
pub(super) fn record(cfg: &ServerConfig, id: &str, choice: &Choice) -> Result<(Option<String>, ServerConfig), String> {
    record_with_capacity(cfg, id, choice, &context::capacity_for)
}

/// [`record`] with a capacity prober invoked on the effective configuration (`with(cfg, id, choice)`)
/// after fast format checks, so wrong options and unusable defaults never trigger a card probe before
/// effective selection.
fn record_with_capacity(
    cfg: &ServerConfig,
    id: &str,
    choice: &Choice,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<(Option<String>, ServerConfig), String> {
    let chosen = with(cfg, id, choice)?;
    check_judged(&chosen, id, choice)?;
    let cap = cap_of(&chosen, id);
    let line = record_chosen(&chosen, id, choice, cap.clone().ok().flatten())?;
    // (a wrong option is told first: it needs no card)
    cap?;
    Ok((line, chosen))
}

/// Runs the full load admission and produces the persisted registry line for `chosen` (already
/// produced by [`with`] and passed [`check_judged`]).
pub(super) fn record_chosen(
    chosen: &ServerConfig,
    id: &str,
    choice: &Choice,
    capacity: Option<u64>,
) -> Result<Option<String>, String> {
    admit_loaded(chosen, id, choice, capacity).map_err(|e| plain(e.text()))?;
    Ok(changed(chosen, id).then(|| format!(r#"{{"formats":{},"id":{}}}"#, json_of(choice), jq(id))))
}

/// Applies a registry line of [`record`] at a start. The checks of the whole configuration follow.
pub(super) fn apply(cfg: &ServerConfig, id: &str, formats: &JsonValue) -> Result<ServerConfig, String> {
    if direct::family_of(id).is_none() {
        return Err("formats are chosen for a Direct model only".into());
    }
    let choice = parse(formats)?;
    admit(cfg, id, &choice, None).map_err(Refusal::text)?;
    with(cfg, id, &choice)
}
