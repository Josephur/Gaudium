//! The room a model is loaded with, as the model screen changes it: its context, the parallel slots that share
//! it, and whether and where its images are read. One record of the registry holds the three, because they are
//! planned from the same memory: a change of one is checked with the other two.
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

/// What the registry keeps for a model. Without `slots` or `images` the model has those of the server's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Room {
    /// The total of all slots.
    pub context: u64,
    pub slots: Option<u64>,
    pub images: Option<Images>,
}

impl Room {
    /// The room of a record. A wrong value stays wrong: [`with`] refuses it.
    pub(super) fn of_record(v: &JsonValue) -> Option<Self> {
        Some(Self {
            context: v.get("context")?.as_u64()?,
            slots: v.get("slots").map(|n| n.as_u64().unwrap_or(0)),
            images: v.get("images").map(Images::of),
        })
    }

    pub(super) fn record(&self, id: &str) -> String {
        let slots = self.slots.map(|n| format!(r#","slots":{n}"#)).unwrap_or_default();
        let images = self.images.map(|i| format!(r#","images":{}"#, jq(i.word()))).unwrap_or_default();
        format!(r#"{{"context":{}{slots}{images},"id":{}}}"#, self.context, jq(id))
    }
}

/// The choice a model runs with and the options of the start that it replaced.
#[derive(Debug, Clone)]
pub(crate) struct Chosen {
    slots: Option<u64>,
    images: Option<Images>,
    start: (Option<u64>, Option<u64>, Option<VisDevice>, bool),
}

fn chosen(cfg: &ServerConfig, id: &str) -> (Option<u64>, Option<Images>) {
    cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.room.as_deref()).map_or((None, None), |c| (c.slots, c.images))
}

/// The slots and the images that a request names, over those chosen before: left out keeps, `null` goes back to the start.
fn named(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<(Option<u64>, Option<Images>), String> {
    let (slots, images) = chosen(cfg, id);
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
    Ok((slots, images))
}

/// Whether a request changes the room.
pub(super) fn changes(v: &JsonValue) -> bool {
    ["context", "slots", "images"].iter().any(|k| v.get(k).is_some())
}

/// The room a request asks for.
pub(super) fn asked(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<Room, String> {
    let (slots, images) = named(cfg, id, v)?;
    let context = v.get("context").and_then(JsonValue::as_u64).ok_or("Enter a context length in tokens.")?;
    Ok(Room { context, slots, images })
}

/// `cfg` with the slots and the images that a request names, its context as it is: what the model screen asks about.
pub(super) fn on_screen(cfg: &ServerConfig, id: &str, v: &JsonValue) -> Result<ServerConfig, String> {
    let (slots, images) = named(cfg, id, v)?;
    seated(cfg, id, slots, images)
}

/// `cfg` with these slots and images for model `id`, over the options of the start.
// TODO(proof #1217): a second choice replaces the first one: whatever was chosen between, no choice at all gives the
// options of the start again.
fn seated(cfg: &ServerConfig, id: &str, slots: Option<u64>, images: Option<Images>) -> Result<ServerConfig, String> {
    if chosen(cfg, id) == (slots, images) {
        return Ok(cfg.clone());
    }
    let most = crate::engine::MAX_EMBED_LANES;
    if slots.is_some_and(|n| !crate::decisions::ln_lanes_arg_ok(n, most)) {
        return Err(format!("Choose between 1 and {most} slots."));
    }
    let mut cfg = cfg.clone();
    let i = cfg.per_model.iter().position(|(k, _)| k == id).unwrap_or_else(|| {
        cfg.per_model.push((id.into(), ModelRunOptions::default()));
        cfg.per_model.len() - 1
    });
    let own = &mut cfg.per_model[i].1;
    let start = match own.room.take() {
        Some(c) => c.start,
        // (images left out at the start are planned anew with it)
        None => (own.parallel, own.vision_patches.filter(|_| own.images_left_out.is_none()), own.vision_device, own.images_by_default),
    };
    (own.parallel, own.vision_patches, own.vision_device, own.images_by_default) = start;
    own.parallel = slots.or(own.parallel);
    if let Some(images) = images {
        // (what is asked for by name is loaded or refused, it is no default that may be left out)
        (own.images_by_default, own.images_left_out) = (false, None);
        (own.vision_patches, own.vision_device) = match images {
            Images::Off => (Some(0), None),
            Images::Card => (None, Some(VisDevice::VisCard)),
            Images::Host => (None, Some(VisDevice::VisHost)),
            Images::Unknown => return Err("Choose images on, off or in the memory of the server.".into()),
        };
    }
    if slots.is_some() || images.is_some() {
        own.room = Some(Box::new(Chosen { slots, images, start }));
    }
    Ok(cfg)
}

/// `cfg` with model `id` in `room`, whose context is made whole chunks.
pub(super) fn with(cfg: &ServerConfig, id: &str, room: Room) -> Result<(ServerConfig, Room), String> {
    // (the limit of the context is one per slot)
    let (next, context) = context::with(&seated(cfg, id, room.slots, room.images)?, id, room.context)?;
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

/// Whether and where model `id` reads images with the options of `cfg`.
fn images_of(cfg: &ServerConfig, id: &str, dir: &Path) -> Images {
    vision_plan_of(cfg, id, dir, served_max_ctx(cfg, id, dir)).map_or(Images::Off, |(_, _, device)| match device {
        VisDevice::VisHost => Images::Host,
        _ => Images::Card,
    })
}

/// The choices of a model in the list of the models, null where the server's start decides.
pub(super) fn catalog(cfg: &ServerConfig, id: &str) -> String {
    let (slots, images) = chosen(cfg, id);
    format!(r#""slotsSet":{},"imagesSet":{}"#, slots.map_or("null".into(), |n| n.to_string()), images.map_or("null".into(), |i| jq(i.word())))
}

/// The largest number from 1 to `most` that `admit` takes, and why the next one is refused (0: not even one).
// TODO(proof #1217): the number was admitted, and its successor was refused or is past `most`.
fn largest(most: u64, admit: impl Fn(u64) -> Result<(), String>) -> (u64, Option<String>) {
    let (mut fits, mut next, mut why) = (0, 1, None);
    let mut past = most.saturating_add(1);
    while next < past {
        match admit(next) {
            Ok(()) => fits = next,
            Err(e) => (past, why) = (next, Some(e)),
        }
        next = if why.is_none() { next.saturating_mul(2).min(most).max(fits + 1) } else { fits + (past - fits).div_ceil(2) };
        if past - fits <= 1 {
            break;
        }
    }
    (fits, why)
}

/// What the model screen needs to offer slots and images beside a context of `ctx` tokens (`None`: the one of `base`).
pub(super) fn describe(state: &AppState, base: &ServerConfig, id: &str, ctx: Option<u64>) -> Result<String, String> {
    let m = &state.models[state.model_named(id).ok_or("Unknown model")?];
    let (id, hbm) = (m.id.as_str(), context::capacity_for(base, &m.id)?);
    let total = ctx.unwrap_or_else(|| ctx_budget::CtxBudget::of(base, id).total);
    let (slots, images) = chosen(base, id);
    let admit = |slots, images| crate::engine::quietly(|| {
        let next = seated(base, id, slots, images)?;
        // (fewer slots can reach less in total)
        let cap = context::cap_of(&next, id, context::offered(&next, id, &m.dir));
        context::check_with(&context::with(&next, id, total.min(cap))?.0, id, Ok(hbm)).map(drop)
    });
    let start = seated(base, id, None, images).map_or(1, |c| ctx_budget::CtxBudget::of(&c, id).slots);
    let most = (total / KV_CHUNK).clamp(1, crate::engine::MAX_EMBED_LANES);
    let (fits, why) = largest(most, |n| admit(Some(n), images));
    let text = |why: Option<String>| why.as_deref().map_or("null".into(), jq);
    let tower = crate::vision::model_with_tower(&m.dir).is_some_and(|s| engine_runs_tower(s.family));
    let vision = if tower {
        let choices: Vec<Option<Images>> = std::iter::once(None).chain(Images::CHOICES.map(Some)).collect();
        let rows = formats::each(&choices, |&c| {
            let value = c.map_or("null".into(), |c| jq(c.word()));
            format!(r#"{{"value":{value},"refused":{}}}"#, text(admit(slots, c).err()))
        });
        let start = seated(base, id, slots, None).map_or(Images::Off, |c| images_of(&c, id, &m.dir));
        format!(r#"{{"start":{},"value":{},"options":[{}]}}"#, jq(start.word()), images.map_or("null".into(), |c| jq(c.word())), rows.join(","))
    } else {
        "null".into()
    };
    Ok(format!(
        r#""slots":{{"value":{},"start":{start},"most":{most},"fits":{fits},"reason":{}}},"vision":{vision}"#,
        slots.map_or("null".into(), |n| n.to_string()),
        text(why)
    ))
}

#[test]
fn the_largest_number_of_slots_is_found_whatever_it_is() {
    for most in 1..=70 {
        for top in 0..=most + 1 {
            let (fits, why) = largest(most, |n| {
                assert!((1..=most).contains(&n));
                if n <= top { Ok(()) } else { Err(n.to_string()) }
            });
            assert_eq!(fits, top.min(most), "{most} {top}");
            assert_eq!(why, (top < most).then(|| (top + 1).to_string()));
        }
    }
}

#[test]
fn a_record_keeps_its_room_and_old_ones_stay_as_they_were() {
    let room = |text: &str| Room::of_record(&json::parse_json(text).unwrap());
    let old = Room { context: 8192, slots: None, images: None };
    assert_eq!(old.record("m"), r#"{"context":8192,"id":"m"}"#);
    for images in [None, Some(Images::Off), Some(Images::Card), Some(Images::Host)] {
        for slots in [None, Some(3)] {
            let r = Room { slots, images, ..old };
            assert_eq!(room(&r.record("m")), Some(r));
        }
    }
    // a wrong value is not read as "nothing chosen"
    let wrong = room(r#"{"context":8192,"slots":"many","images":"maybe","id":"m"}"#).unwrap();
    assert_eq!((wrong.slots, wrong.images), (Some(0), Some(Images::Unknown)));
}
