//! The room a model is loaded with, as the model screen changes it: its context, the parallel slots that share
//! it, its default number of draft tokens, whether and where its images are read, its kept prompt positions and its
//! Qwen4 lookup table. One record of the registry holds them: a change of one is checked with the rest.
use super::*;
use crate::decisions::VisDevice;
use crate::json::JsonValue;

/// Whether and where a model reads images, as chosen on the model screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Images {
    Off,
    Card,
    Host,
    /// A word no choice has. It is refused, never taken for another one.
    Unknown,
}

impl Images {
    const CHOICES: [Self; 3] = [Self::Card, Self::Host, Self::Off];

    fn word(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Card => "on",
            Self::Host => "host",
            Self::Unknown => "",
        }
    }

    fn of(v: &JsonValue) -> Self {
        let word = v.as_str().unwrap_or_default();
        Self::CHOICES.into_iter().find(|c| c.word() == word).unwrap_or(Self::Unknown)
    }
}

/// Prompt positions a model keeps on the card (`--prefix-cache`), as chosen on the model screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kept {
    Auto,
    Off,
    Count(u64),
    /// A value no choice has. It is refused, never taken for another one.
    Unknown,
}

impl Kept {
    fn json(self) -> String {
        match self {
            Self::Auto => jq("auto"),
            Self::Off => jq("off"),
            Self::Count(n) => n.to_string(),
            Self::Unknown => jq(""),
        }
    }

    fn of(v: &JsonValue) -> Self {
        match v {
            JsonValue::Str(s) if s == "auto" => Self::Auto,
            JsonValue::Str(s) if s == "off" => Self::Off,
            _ => match v.as_u64() {
                Some(n) if n >= 1 => Self::Count(n),
                _ => Self::Unknown,
            },
        }
    }
}

/// Where a Qwen4 model's per-layer lookup table lives (`--ple-tier`), as chosen on the model screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ple {
    Auto,
    Host,
    Disk,
    Card,
    /// A word no choice has. It is refused, never taken for another one.
    Unknown,
}

impl Ple {
    const CHOICES: [Self; 4] = [Self::Auto, Self::Host, Self::Disk, Self::Card];

    fn word(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Host => "ram",
            Self::Disk => "nvme",
            Self::Card => "hbm",
            Self::Unknown => "",
        }
    }

    fn of(v: &JsonValue) -> Self {
        let word = v.as_str().unwrap_or_default();
        Self::CHOICES.into_iter().find(|c| c.word() == word).unwrap_or(Self::Unknown)
    }
}

/// Default number of draft tokens (`--draft-tokens`), as chosen on the model screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DraftChoice {
    Known(crate::engine::shared::spec::DraftTokens),
    /// A value no choice has. It is refused, never taken for another one.
    Unknown,
}

impl DraftChoice {
    fn json(self) -> String {
        match self {
            Self::Known(d) => jq(&d.to_string()),
            Self::Unknown => jq(""),
        }
    }

    fn of(v: &JsonValue) -> Self {
        let parse = |s: &str| crate::engine::shared::spec::DraftTokens::parse(s).map_or(Self::Unknown, Self::Known);
        match v {
            JsonValue::Str(s) => parse(s),
            _ => match v.as_u64() {
                Some(n) => parse(&n.to_string()),
                None => Self::Unknown,
            },
        }
    }
}

/// What the registry keeps for a model. Without an optional field the model has what the server's start gave it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Room {
    /// The total of all slots.
    pub context: u64,
    pub slots: Option<u64>,
    pub images: Option<Images>,
    pub kept: Option<Kept>,
    pub ple: Option<Ple>,
    pub drafts: Option<DraftChoice>,
}

impl Room {
    /// The room of a record. A wrong value stays wrong: [`with`] refuses it.
    pub(super) fn of_record(v: &JsonValue) -> Option<Self> {
        Some(Self {
            context: v.get("context")?.as_u64()?,
            slots: v.get("slots").map(|n| n.as_u64().unwrap_or(0)),
            images: v.get("images").map(Images::of),
            kept: v.get("kept").map(Kept::of),
            ple: v.get("ple").map(Ple::of),
            drafts: v.get("drafts").map(DraftChoice::of),
        })
    }

    pub(super) fn record(&self, id: &str) -> String {
        let slots = self.slots.map(|n| format!(r#","slots":{n}"#)).unwrap_or_default();
        let images = self.images.map(|i| format!(r#","images":{}"#, jq(i.word()))).unwrap_or_default();
        let kept = self.kept.map(|k| format!(r#","kept":{}"#, k.json())).unwrap_or_default();
        let ple = self.ple.map(|p| format!(r#","ple":{}"#, jq(p.word()))).unwrap_or_default();
        let drafts = self.drafts.map(|d| format!(r#","drafts":{}"#, d.json())).unwrap_or_default();
        format!(r#"{{"context":{}{slots}{images}{kept}{ple}{drafts},"id":{}}}"#, self.context, jq(id))
    }
}

#[derive(Debug, Clone, Copy)]
struct Start {
    parallel: Option<u64>,
    vision_patches: Option<u64>,
    vision_device: Option<VisDevice>,
    images_by_default: bool,
    prefix_cache: Option<(u64, bool)>,
    ple_tier: Option<crate::engine::qwen4_ple_tier::PleTier>,
    draft_tokens: Option<crate::engine::shared::spec::DraftTokens>,
}

/// The choice a model runs with and the options of the start that it replaced.
#[derive(Debug, Clone)]
pub(crate) struct Chosen {
    slots: Option<u64>,
    images: Option<Images>,
    kept: Option<Kept>,
    ple: Option<Ple>,
    drafts: Option<DraftChoice>,
    start: Start,
}

type Picks = (Option<u64>, Option<Images>, Option<Kept>, Option<Ple>, Option<DraftChoice>);

fn chosen(cfg: &ServerConfig, id: &str) -> Picks {
    cfg.per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, o)| o.room.as_deref())
        .map_or((None, None, None, None, None), |c| (c.slots, c.images, c.kept, c.ple, c.drafts))
}

fn start_drafts_of(cfg: &ServerConfig, id: &str) -> crate::engine::shared::spec::DraftTokens {
    cfg.per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, o)| match o.room.as_deref() {
            Some(c) => c.start.draft_tokens,
            None => o.draft_tokens,
        })
        .or(cfg.draft_tokens)
        .unwrap_or_default()
}

fn start_kept_of(cfg: &ServerConfig, id: &str) -> Kept {
    let default = crate::engine::qwen3::prefix_cache::DEFAULT_SLOTS;
    let pair = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, o)| match o.room.as_deref() {
            Some(c) => c.start.prefix_cache,
            None => o.prefix_cache,
        })
        .unwrap_or((cfg.prefix_slots, cfg.prefix_cache_asked));
    match pair {
        (0, _) => Kept::Off,
        (n, false) if n == default => Kept::Auto,
        (n, _) => Kept::Count(n),
    }
}

fn ple_table_bytes(cfg: &ServerConfig, id: &str) -> Option<u64> {
    let dir = &cfg.models.iter().find(|m| m.id == id)?.dir;
    let bytes = crate::engine::qwen4_ple::direct_ple_requested_bytes(dir, None);
    (bytes > 0).then_some(bytes)
}

fn ple_start_word(tier: Option<crate::engine::qwen4_ple_tier::PleTier>) -> &'static str {
    let Some(t) = tier else { return "auto" };
    if t.is_auto() {
        "auto"
    } else if t.requests_hbm() {
        "hbm"
    } else if t.is_nvme_only() {
        "nvme"
    } else if Ok(t) == "ram".parse() {
        "ram"
    } else {
        "ram,nvme"
    }
}

/// The room fields that a request names, over those chosen before: left out keeps, `null` goes back to the start.
fn named(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<Picks, String> {
    let (slots, images, kept, ple, drafts) = chosen(cfg, id);
    let slots = match v.get("slots") {
        None => slots,
        Some(JsonValue::Null) => None,
        Some(n) => Some(n.as_u64().ok_or("Enter a whole number of slots.")?),
    };
    let images = match v.get("images") {
        None => images,
        Some(JsonValue::Null) => None,
        Some(word) => Some(Images::of(word)),
    };
    let kept = match v.get("kept") {
        None => kept,
        Some(JsonValue::Null) => None,
        Some(val) => Some(Kept::of(val)),
    };
    let ple = match v.get("ple") {
        None => ple,
        Some(JsonValue::Null) => None,
        Some(word) => Some(Ple::of(word)),
    };
    let drafts = match v.get("drafts") {
        None => drafts,
        Some(JsonValue::Null) => None,
        Some(val) => Some(DraftChoice::of(val)),
    };
    Ok((slots, images, kept, ple, drafts))
}

/// Whether a request changes the room.
pub(super) fn changes(v: &JsonValue) -> bool {
    ["context", "slots", "images", "kept", "ple", "drafts"].iter().any(|k| v.get(k).is_some())
}

/// The room a request asks for.
pub(super) fn asked(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<Room, String> {
    let (slots, images, kept, ple, drafts) = named(cfg, id, v)?;
    let context = v.get("context").and_then(JsonValue::as_u64).ok_or("Enter a context length in tokens.")?;
    Ok(Room { context, slots, images, kept, ple, drafts })
}

/// `cfg` with the room settings that a request names, its context as it is: what the model screen asks about.
pub(super) fn on_screen(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<ServerConfig, String> {
    let picks = named(cfg, id, v)?;
    seated(cfg, id, picks)
}

/// `cfg` with these room choices for model `id`, over the options of the start.
// TODO(proof #1217): a second choice replaces the first one: whatever was chosen between, no choice at all gives the
// options of the start again.
fn seated(cfg: &ServerConfig, id: &str, picks: Picks) -> Result<ServerConfig, String> {
    let (slots, images, kept, ple, drafts) = picks;
    if chosen(cfg, id) == picks {
        return Ok(cfg.clone());
    }
    // (how many slots there can be is a question of the context and the memory, which the plan of the load answers)
    if slots == Some(0) {
        return Err("Choose at least one slot.".into());
    }
    let has_ple = ple_table_bytes(cfg, id).is_some();
    let mut cfg = cfg.clone();
    let i = cfg.per_model.iter().position(|(k, _)| k == id).unwrap_or_else(|| {
        cfg.per_model.push((id.into(), ModelRunOptions::default()));
        cfg.per_model.len() - 1
    });
    let own = &mut cfg.per_model[i].1;
    let start = match own.room.take() {
        Some(c) => c.start,
        // (images left out at the start are planned anew with it)
        None => Start {
            parallel: own.parallel,
            vision_patches: own.vision_patches.filter(|_| own.images_left_out.is_none()),
            vision_device: own.vision_device,
            images_by_default: own.images_by_default,
            prefix_cache: own.prefix_cache,
            ple_tier: own.ple_tier,
            draft_tokens: own.draft_tokens,
        },
    };
    (
        own.parallel,
        own.vision_patches,
        own.vision_device,
        own.images_by_default,
        own.prefix_cache,
        own.ple_tier,
        own.draft_tokens,
    ) = (
        start.parallel,
        start.vision_patches,
        start.vision_device,
        start.images_by_default,
        start.prefix_cache,
        start.ple_tier,
        start.draft_tokens,
    );
    own.parallel = slots.or(own.parallel);
    if let Some(images) = images {
        // (what is asked for by name is loaded or refused, it is no default that may be left out)
        (own.images_by_default, own.images_left_out) = (false, None);
        // (the largest image that the start names for this model stays, wherever images are read)
        let largest = own.vision_patches.filter(|&n| n > 0);
        (own.vision_patches, own.vision_device) = match images {
            Images::Off => (Some(0), None),
            Images::Card => (largest, Some(VisDevice::VisCard)),
            Images::Host => (largest, Some(VisDevice::VisHost)),
            Images::Unknown => return Err("Choose images on, off or in the memory of the server.".into()),
        };
    }
    if let Some(kept) = kept {
        let most = crate::engine::direct_prefix::MAX_SLOTS;
        let default = crate::engine::qwen3::prefix_cache::DEFAULT_SLOTS;
        own.prefix_cache = Some(match kept {
            Kept::Auto => (default, false),
            Kept::Off => (0, false),
            Kept::Count(n) if n <= most => (n, true),
            Kept::Count(_) => return Err(format!("Choose at most {most} kept prompt positions.")),
            Kept::Unknown => return Err("Choose automatic, off or a whole number of kept prompt positions.".into()),
        });
    }
    if let Some(ple) = ple {
        if ple == Ple::Unknown {
            return Err("Choose automatic, host memory or disk for the lookup table.".into());
        }
        if !has_ple {
            return Err("This model has no Qwen4 lookup table.".into());
        }
        own.ple_tier = Some(ple.word().parse()?);
    }
    if let Some(drafts) = drafts {
        match drafts {
            DraftChoice::Known(d) => own.draft_tokens = Some(d),
            DraftChoice::Unknown => return Err("Choose automatic, off, a number of draft tokens or max:<n>.".into()),
        }
    }
    if slots.is_some() || images.is_some() || kept.is_some() || ple.is_some() || drafts.is_some() {
        own.room = Some(Box::new(Chosen { slots, images, kept, ple, drafts, start }));
    }
    Ok(cfg)
}

/// `cfg` with model `id` in `room`, whose context is made whole chunks.
pub(super) fn with(cfg: &ServerConfig, id: &str, room: Room) -> Result<(ServerConfig, Room), String> {
    // (the limit of the context is one per slot)
    let (next, context) = context::with(
        &seated(cfg, id, (room.slots, room.images, room.kept, room.ple, room.drafts))?,
        id,
        room.context,
    )?;
    Ok((next, Room { context, ..room }))
}

/// Refuses a load that would read no images though they were chosen on the model screen.
// TODO(proof #1217): images that were chosen are loaded or refused, never left out.
pub(super) fn has_its_images(cfg: &ServerConfig, id: &str, dir: &Path, ctx: u64) -> Result<(), String> {
    match chosen(cfg, id).1 {
        Some(Images::Card | Images::Host) if vision_plan_of(cfg, id, dir, ctx).is_none() => {
            Err("With these settings the model reads no images. Choose another drafter, or images off.".into())
        }
        _ => Ok(()),
    }
}

/// Refuses a load that keeps fewer prompt positions than an explicit number chosen on the model screen.
pub(super) fn has_its_kept(cfg: &ServerConfig, id: &str, planned: Option<(u64, u64)>) -> Result<(), String> {
    let (Some(Kept::Count(asked)), Some((kept, most))) = (chosen(cfg, id).2, planned) else {
        return Ok(());
    };
    if most == 0 {
        return Err("With these settings this model keeps no prompt positions. Choose automatic or off.".into());
    }
    if asked > most {
        return Err(format!(
            "This model keeps at most {most} prompt position{}.",
            if most == 1 { "" } else { "s" }
        ));
    }
    if kept < asked {
        return Err(if kept == 0 {
            "No kept prompt positions fit beside this context, these slots and images. Choose automatic or off, or a smaller context.".into()
        } else {
            format!(
                "At most {kept} kept prompt position{} fit{} beside this context, these slots and images.",
                if kept == 1 { "" } else { "s" },
                if kept == 1 { "s" } else { "" }
            )
        });
    }
    Ok(())
}

/// Whether and where model `id` reads images with the options of `cfg`.
fn images_of(cfg: &ServerConfig, id: &str, dir: &Path) -> Images {
    vision_plan_of(cfg, id, dir, served_max_ctx(cfg, id, dir)).map_or(Images::Off, |(_, _, device)| match device {
        VisDevice::VisHost => Images::Host,
        _ => Images::Card,
    })
}

fn fallback_most_kept(cfg: &ServerConfig, id: &str, is_embedding: bool) -> u64 {
    if is_embedding {
        return 0;
    }
    let slots = ctx_budget::CtxBudget::of(cfg, id).slots;
    match direct::family_of(id) {
        Some(ModelFamily::NemoChonk) => 1,
        Some(ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe) => {
            if slots > 1 { crate::engine::qwen3::direct::LANE_KEPT } else { 1 }
        }
        _ => crate::engine::direct_prefix::MAX_SLOTS,
    }
}

/// The choices of a model in the list of the models, null where the server's start decides.
pub(super) fn catalog(cfg: &ServerConfig, id: &str) -> String {
    let (slots, images, kept, ple, drafts) = chosen(cfg, id);
    format!(
        r#""slotsSet":{},"imagesSet":{},"keptStart":{},"keptSet":{},"pleSet":{},"draftsStart":{},"draftsSet":{}"#,
        slots.map_or("null".into(), |n| n.to_string()),
        images.map_or("null".into(), |i| jq(i.word())),
        start_kept_of(cfg, id).json(),
        kept.map_or("null".into(), Kept::json),
        ple.map_or("null".into(), |p| jq(p.word())),
        jq(&start_drafts_of(cfg, id).to_string()),
        drafts.map_or("null".into(), DraftChoice::json),
    )
}

/// What the model screen needs to offer slots, default draft tokens, images, tiers and caches beside a context of `ctx` tokens (`None`: the one of `base`).
pub(super) fn describe(state: &AppState, base: &ServerConfig, id: &str, ctx: Option<u64>) -> Result<String, String> {
    let m = &state.models[state.model_named(id).ok_or("Unknown model")?];
    let (id, hbm) = (m.id.as_str(), context::capacity_for(base, &m.id)?);
    let total = ctx.unwrap_or_else(|| ctx_budget::CtxBudget::of(base, id).total);
    let (slots, images, kept, ple, drafts) = chosen(base, id);
    let admit = |slots, images, kept, ple| crate::engine::quietly(|| {
        let next = seated(base, id, (slots, images, kept, ple, drafts))?;
        // (fewer slots can reach less in total)
        let cap = context::cap_of(&next, id, context::offered(&next, id, &m.dir));
        context::check_with(&context::with(&next, id, total.min(cap))?.0, id, Ok(hbm)).map(drop)
    });
    let start = seated(base, id, (None, images, kept, ple, drafts)).map_or(1, |c| ctx_budget::CtxBudget::of(&c, id).slots);
    // (each slot has at least one chunk of the context, so the slots are searched for as a context of that many chunks is)
    let most = (total / KV_CHUNK).max(1);
    let l = context::limits(most * KV_CHUNK, |tokens| admit(Some(tokens / KV_CHUNK), images, kept, ple));
    let (fits, why) = (l.fits / KV_CHUNK, l.reason);
    let text = |why: Option<String>| why.as_deref().map_or("null".into(), jq);
    let tower = crate::vision::model_with_tower(&m.dir).is_some_and(|s| engine_runs_tower(s.family));
    let vision = if tower {
        let choices: Vec<Option<Images>> = std::iter::once(None).chain(Images::CHOICES.map(Some)).collect();
        let rows = formats::each(&choices, |&c| {
            let value = c.map_or("null".into(), |c| jq(c.word()));
            format!(r#"{{"value":{value},"refused":{}}}"#, text(admit(slots, c, kept, ple).err()))
        });
        let start = seated(base, id, (slots, None, kept, ple, drafts)).map_or(Images::Off, |c| images_of(&c, id, &m.dir));
        format!(r#"{{"start":{},"value":{},"options":[{}]}}"#, jq(start.word()), images.map_or("null".into(), |c| jq(c.word())), rows.join(","))
    } else {
        "null".into()
    };

    let max_slots = crate::engine::direct_prefix::MAX_SLOTS;
    let default_slots = crate::engine::qwen3::prefix_cache::DEFAULT_SLOTS;
    let probe_kept = |choice: Kept| -> Option<(u64, u64)> {
        crate::engine::quietly(|| {
            let next = seated(base, id, (slots, images, Some(choice), ple, drafts)).ok()?;
            let cap = context::cap_of(&next, id, context::offered(&next, id, &m.dir));
            let mut at = context::with(&next, id, total.min(cap)).ok()?.0;
            match direct::plan(&mut at, id, hbm) {
                None => Some({
                    let m_most = fallback_most_kept(&at, id, m.is_embedding);
                    let want = match choice {
                        Kept::Auto => default_slots.min(m_most),
                        Kept::Off => 0,
                        Kept::Count(n) => n.min(m_most),
                        Kept::Unknown => 0,
                    };
                    (want, m_most)
                }),
                Some(Ok(p)) => Some(p.kept),
                Some(Err(_)) => None,
            }
        })
    };
    let (kept_fits, kept_most) = probe_kept(Kept::Count(max_slots)).unwrap_or_else(|| (0, fallback_most_kept(base, id, m.is_embedding)));
    let kept_default = default_slots.min(kept_most);
    let kept_auto = if direct::family_of(id) == Some(ModelFamily::Qwen35Dense) && kept_fits > 0 {
        probe_kept(Kept::Auto).map_or(0, |(k, _)| k)
    } else {
        kept_fits.min(kept_default)
    };
    let kept_json = format!(
        r#"{{"value":{},"start":{},"default":{kept_default},"most":{kept_most},"fits":{kept_fits},"auto":{kept_auto}}}"#,
        kept.map_or("null".into(), Kept::json),
        start_kept_of(base, id).json(),
    );

    let ple_json = if let Some(ple_bytes) = ple_table_bytes(base, id) {
        let choices: Vec<Option<Ple>> = std::iter::once(None).chain(Ple::CHOICES.map(Some)).collect();
        let rows = formats::each(&choices, |&c| {
            let value = c.map_or("null".into(), |c| jq(c.word()));
            format!(r#"{{"value":{value},"refused":{}}}"#, text(admit(slots, images, kept, c).err()))
        });
        let start = seated(base, id, (slots, images, kept, None, drafts))
            .ok()
            .and_then(|c| c.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.ple_tier).or(c.ple_tier));
        format!(
            r#"{{"start":{},"value":{},"bytes":{ple_bytes},"options":[{}]}}"#,
            jq(ple_start_word(start)),
            ple.map_or("null".into(), |c| jq(c.word())),
            rows.join(","),
        )
    } else {
        "null".into()
    };

    let cache_ram = match state.host_cache.as_ref() {
        None => r#"{"budget":0,"used":0,"entries":0,"named":false}"#.to_string(),
        Some(c) => {
            let st = c.stats();
            let worker = {
                let s = state.slot.lock().unwrap();
                s.prefix
                    .filter(|_| matches!(s.lifecycle, Lifecycle::Ready(_)))
                    .and_then(|p| p.host)
                    .map(|own| own.get().0)
            };
            let used = st.held_bytes.saturating_add(worker.map_or(0, |w| w.held_bytes)).min(st.budget_bytes);
            let entries = st.entries.saturating_add(worker.map_or(0, |w| w.entries));
            format!(
                r#"{{"budget":{},"used":{used},"entries":{entries},"named":{}}}"#,
                st.budget_bytes,
                c.is_budget_named(),
            )
        }
    };

    let draft_json = if m.is_embedding {
        "null".into()
    } else {
        let start_drafts = start_drafts_of(base, id);
        let planned = super::draft_tokens::planned_for(base, id, true);
        let slots_now = ctx_budget::CtxBudget::asked(base, id).slots;
        let prefix = format!("{} for {id}: ", super::draft_tokens::FLAG);
        let refused = super::draft_tokens::check_model(base, id)
            .err()
            .map(|e| e.strip_prefix(&prefix).unwrap_or(&e).to_string())
            .or_else(|| super::draft_tokens::check_start(base).err().filter(|e| !e.contains(" for ")));
        match planned {
            Some(p) => {
                let widths: Vec<String> = p.widths.iter().map(u64::to_string).collect();
                let lookup = if p.widths.iter().all(|&k| k < p.lookup) {
                    p.lookup.to_string()
                } else {
                    "null".into()
                };
                format!(
                    r#"{{"value":{},"start":{},"max":{},"drafter":{},"widths":[{}],"sampled":{},"lookup":{lookup},"reason":null,"refused":{}}}"#,
                    drafts.map_or("null".into(), DraftChoice::json),
                    jq(&start_drafts.to_string()),
                    p.max,
                    jq(p.kind),
                    widths.join(","),
                    p.sampled,
                    text(refused),
                )
            }
            None => {
                let single_has_drafter = slots_now > 1
                    && seated(base, id, (Some(1), images, kept, ple, drafts))
                        .ok()
                        .and_then(|one| super::draft_tokens::planned_for(&one, id, true))
                        .is_some();
                let reason = if single_has_drafter {
                    format!("With {slots_now} slots this model runs without a drafter.")
                } else {
                    "This model has no drafter selected.".into()
                };
                format!(
                    r#"{{"value":{},"start":{},"max":0,"drafter":null,"widths":[],"sampled":false,"lookup":null,"reason":{},"refused":{}}}"#,
                    drafts.map_or("null".into(), DraftChoice::json),
                    jq(&start_drafts.to_string()),
                    jq(&reason),
                    text(refused),
                )
            }
        }
    };

    Ok(format!(
        r#""slots":{{"value":{},"start":{start},"most":{most},"fits":{fits},"reason":{}}},"draftTokens":{draft_json},"vision":{vision},"kept":{kept_json},"ple":{ple_json},"cacheRam":{cache_ram}"#,
        slots.map_or("null".into(), |n| n.to_string()),
        text(why)
    ))
}

#[test]
fn a_record_keeps_its_room_and_old_ones_stay_as_they_were() {
    use crate::engine::shared::spec::DraftTokens::{Auto, Fixed, Off, UpTo};
    let room = |text: &str| Room::of_record(&json::parse_json(text).unwrap());
    let old = Room { context: 8192, slots: None, images: None, kept: None, ple: None, drafts: None };
    assert_eq!(old.record("m"), r#"{"context":8192,"id":"m"}"#);
    for images in [None, Some(Images::Off), Some(Images::Card), Some(Images::Host)] {
        for slots in [None, Some(3)] {
            for kept in [None, Some(Kept::Auto), Some(Kept::Off), Some(Kept::Count(4))] {
                for ple in [None, Some(Ple::Auto), Some(Ple::Host), Some(Ple::Disk), Some(Ple::Card)] {
                    for drafts in [None, Some(DraftChoice::Known(Auto)), Some(DraftChoice::Known(Off)), Some(DraftChoice::Known(Fixed(5))), Some(DraftChoice::Known(UpTo(7)))] {
                        let r = Room { slots, images, kept, ple, drafts, ..old };
                        assert_eq!(room(&r.record("m")), Some(r));
                    }
                }
            }
        }
    }
    assert_eq!(
        room(r#"{"context":8192,"drafts":5,"id":"m"}"#).unwrap().drafts,
        Some(DraftChoice::Known(Fixed(5)))
    );
    // a wrong value is not read as "nothing chosen"
    let wrong = room(r#"{"context":8192,"slots":"many","images":"maybe","kept":0,"ple":"tape","drafts":"many","id":"m"}"#).unwrap();
    assert_eq!(
        (wrong.slots, wrong.images, wrong.kept, wrong.ple, wrong.drafts),
        (Some(0), Some(Images::Unknown), Some(Kept::Unknown), Some(Ple::Unknown), Some(DraftChoice::Unknown))
    );
}
