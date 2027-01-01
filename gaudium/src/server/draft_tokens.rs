//! The number of draft tokens as the server offers it: the start option `--draft-tokens`, the request field
//! `gaudium_draft_tokens` and the range a client may choose from.

use super::admission::{planned_drafter_of, planned_widths};
use super::readout::{jq, DrafterFacts, METHOD_OFF};
use super::ServerConfig;
use crate::json::JsonValue;
use crate::engine::direct_target::DirectTarget;
use crate::engine::shared::spec::DraftTokens;
use crate::model_spec::ModelFamily;
use crate::model_text::ModelText;

/// The request field.
pub(super) const FIELD: &str = "gaudium_draft_tokens";
/// The start option.
pub const FLAG: &str = "--draft-tokens";

/// The number a request names (`None`: it leaves the choice to the server's default).
pub(super) fn asked(body: &JsonValue) -> Result<Option<DraftTokens>, String> {
    let read = |text: &str| DraftTokens::parse(text).map(Some).map_err(|e| format!("'{FIELD}': {e}"));
    match body.get(FIELD) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Str(text)) => read(text),
        Some(v) => match v.as_u64() {
            Some(n) => read(&n.to_string()),
            None => read(&v.dump()),
        },
    }
}

/// The default of model `id` as the start names it, whether or not the model has a drafter.
fn named(cfg: &ServerConfig, id: &str) -> Option<DraftTokens> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.draft_tokens);
    own.or(cfg.draft_tokens)
}

/// What a request of model `id` gets when it names no number. A model without a drafter has nothing to set.
pub(super) fn default_of(cfg: &ServerConfig, id: &str, drafter: Option<&DrafterFacts>) -> DraftTokens {
    drafter.and_then(|_| named(cfg, id)).unwrap_or_default()
}

/// The most drafts a prompt lookup puts in a step of a `family` model beside its drafter (0: none).
pub(super) fn lookup_of(family: ModelFamily, drafter: Option<&DrafterFacts>) -> u64 {
    drafter.map_or(0, |d| DirectTarget::lookup_drafts(family, &d.kind))
}

/// The most drafts a step verifies, of `drafter` or of a prompt lookup of `lookup` drafts beside it (0: there is no drafter).
fn most(drafter: Option<&DrafterFacts>, lookup: u64) -> u64 {
    drafter.and_then(|d| d.draft_k.iter().copied().max()).map_or(0, |own| own.max(lookup))
}

/// What a model's planned load drafts with before any worker is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlannedDrafts {
    pub kind: &'static str,
    pub widths: Vec<u64>,
    pub sampled: bool,
    pub lookup: u64,
    pub max: u64,
}

/// The planned drafter range of model `id` under `cfg` (`None`: the load runs without a drafter).
/// When `read_disk` is false and the family is not already known in memory, no checkpoint is opened.
pub(super) fn planned_for(cfg: &ServerConfig, id: &str, read_disk: bool) -> Option<PlannedDrafts> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let family = own
        .and_then(|o| o.direct_family)
        .or_else(|| super::direct::family_of(id))
        .or_else(|| {
            if !read_disk {
                return None;
            }
            let dir = &cfg.models.iter().find(|m| m.id == id)?.dir;
            Some(ModelText::open(dir).ok()?.spec().ok()?.family)
        });
    let lanes = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel).max(1) as usize;
    let copies = super::admission::cards_of(cfg, id).unwrap_or(1).max(1);
    let card_lanes = (lanes / copies).max(1);
    if let Some(family) = family {
        let mut with_family;
        let cfg = if own.and_then(|o| o.direct_family).is_some() {
            cfg
        } else {
            with_family = cfg.clone();
            if let Some((_, o)) = with_family.per_model.iter_mut().find(|(k, _)| k == id) {
                o.direct_family = Some(family);
            } else {
                with_family.per_model.push((
                    id.to_string(),
                    super::ModelRunOptions { direct_family: Some(family), ..Default::default() },
                ));
            }
            &with_family
        };
        let (_, kind, mut widths, sampled) = planned_widths(cfg, id, family, card_lanes)?;
        let max_own = widths.iter().copied().max()?;
        widths.sort_unstable();
        let lookup = DirectTarget::lookup_drafts(family, kind);
        let max = max_own.max(lookup);
        return (max > 0).then_some(PlannedDrafts { kind, widths, sampled, lookup, max });
    }
    let (_, kind, mut widths) = planned_drafter_of(cfg, id)?;
    let max = widths.iter().copied().max()?;
    widths.sort_unstable();
    (max > 0).then_some(PlannedDrafts { kind, widths, sampled: true, lookup: 0, max })
}

fn check_entry(cfg: &ServerConfig, id: &str, waits: bool) -> Result<bool, String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let wish = named(cfg, id);
    // (without a default to check, no checkpoint is read)
    let widest = planned_for(cfg, id, wish.is_some()).map(|p| p.max);
    match (wish, widest) {
        (Some(wish), Some(widest)) => wish.check(widest).map_err(|e| format!("{FLAG} for {id}: {e}"))?,
        (Some(wish), None) if !waits && own.is_some_and(|o| o.draft_tokens.is_some()) => {
            wish.check(0).map_err(|e| format!("{FLAG} for {id}: {e}"))?
        }
        _ => {}
    }
    Ok(widest.is_some())
}

/// Refuses a default that model `id` cannot do with its planned load options.
pub(super) fn check_model(cfg: &ServerConfig, id: &str) -> Result<(), String> {
    let waits = cfg.dfusion.as_ref().is_some_and(|o| o.off.is_some());
    check_entry(cfg, id, waits).map(drop)
}

/// Refuses a default that a served model cannot do: a start that takes it would refuse every request.
// TODO(proof #1217): an accepted default is one that every model it applies to can run.
pub(super) fn check_start(cfg: &ServerConfig) -> Result<(), String> {
    // (a drafter that is left out of this load may be what the number is for)
    let waits = cfg.dfusion.as_ref().is_some_and(|o| o.off.is_some());
    let mut used = waits || cfg.models.is_empty();
    for m in &cfg.models {
        used |= check_entry(cfg, &m.id, waits)?;
    }
    match cfg.draft_tokens {
        Some(wish) if !used => wish.check(0).map_err(|_| format!("{FLAG} {wish}: no served model has a drafter")),
        _ => Ok(()),
    }
}

/// What a request's steps do, from what it `named`, the method it names and the model's `default`.
/// `Err`: the two contradict each other, or the drafter cannot do the number.
pub(super) fn settle(
    named: Option<DraftTokens>,
    method: Option<&str>,
    default: DraftTokens,
    drafter: Option<&DrafterFacts>,
    lookup: u64,
) -> Result<DraftTokens, String> {
    if method == Some(METHOD_OFF) {
        return match named {
            Some(n @ (DraftTokens::Fixed(_) | DraftTokens::UpTo(_))) => {
                Err(format!("'{FIELD}' asks for {n} and 'gaudium_method' for no drafts: name one of the two"))
            }
            _ => Ok(DraftTokens::Off),
        };
    }
    if let (Some(DraftTokens::Off), Some(m)) = (named, method) {
        return Err(format!("'{FIELD}' turns drafts off and 'gaudium_method' asks for '{m}': name one of the two"));
    }
    // (a request that names a drafting method wants drafts, whatever the default says)
    let wish = named.unwrap_or(if method.is_some() && default == DraftTokens::Off { DraftTokens::Auto } else { default });
    wish.check(most(drafter, lookup)).map_err(|e| format!("'{FIELD}': {e}"))?;
    Ok(wish)
}

/// Why a request that asks for exactly `n` drafts gets none.
pub(super) fn cannot_draft(n: DraftTokens, sampled: bool, ready: bool) -> String {
    let why = if !ready {
        "its drafter is switched off or has not learned enough yet"
    } else if sampled {
        "the drafter of this model cannot be combined with the sampling, penalties, output format or probabilities that it asks for"
    } else {
        "the drafter of this model cannot be combined with the penalties, output format or probabilities that it asks for"
    };
    format!("'{FIELD}': this request cannot use {n} draft tokens: {why}. Send \"auto\", \"max:{n}\" or \"off\"")
}

/// The range a client may choose from: `max` 0 and a `reason` when there is nothing to choose.
/// `lookup`: the numbers above the widest of `widths` are for a prompt lookup alone.
pub(super) fn range_json(default: DraftTokens, drafter: Option<&DrafterFacts>, lookup: u64) -> String {
    let most = most(drafter, lookup);
    let mut out = format!("{{\"min\":{},\"max\":{most},\"default\":{}", most.min(1), jq(&default.to_string()));
    match drafter.filter(|_| most > 0) {
        Some(d) => {
            let mut widths = d.draft_k.clone();
            widths.sort_unstable();
            let widths: Vec<String> = widths.iter().map(u64::to_string).collect();
            out.push_str(&format!(",\"drafter\":{},\"widths\":[{}],\"sampled\":{}", jq(&d.kind), widths.join(","), d.samples));
            if d.draft_k.iter().all(|&k| k < lookup) {
                out.push_str(&format!(",\"lookup\":{lookup}"));
            }
        }
        None => out.push_str(&format!(",\"reason\":{}", jq("This model is loaded without a drafter."))),
    }
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn drafter(widths: &[u64]) -> DrafterFacts {
        DrafterFacts { kind: "dspine".into(), draft_k: widths.to_vec(), samples: true, tree: None, matrix: None, checkpoint: None }
    }

    #[test]
    fn a_request_names_a_number_as_text_or_as_a_number() {
        let read = |v: &str| asked(&parse_json(&format!("{{\"{FIELD}\":{v}}}")).unwrap());
        for (v, want) in [
            ("null", None),
            ("\"auto\"", Some(DraftTokens::Auto)),
            ("\"off\"", Some(DraftTokens::Off)),
            ("0", Some(DraftTokens::Off)),
            ("3", Some(DraftTokens::Fixed(3))),
            ("\"3\"", Some(DraftTokens::Fixed(3))),
            ("\"max:7\"", Some(DraftTokens::UpTo(7))),
        ] {
            assert_eq!(read(v), Ok(want), "{v}");
        }
        for bad in ["-1", "2.5", "true", "[3]", "{}", "\"\"", "\"three\"", "\"max:0\"", "1000"] {
            assert!(read(bad).unwrap_err().contains(FIELD), "{bad}");
        }
        assert_eq!(asked(&parse_json("{}").unwrap()), Ok(None));
    }

    #[test]
    fn the_request_comes_before_the_default_and_a_contradiction_is_refused() {
        use DraftTokens::{Auto, Fixed, Off, UpTo};
        let d = drafter(&[7, 15]);
        let go = |named, method, default| settle(named, method, default, Some(&d), 0);
        assert_eq!(go(None, None, Auto), Ok(Auto));
        assert_eq!(go(None, None, Fixed(3)), Ok(Fixed(3)));
        assert_eq!(go(Some(Auto), None, Fixed(3)), Ok(Auto));
        assert_eq!(go(Some(UpTo(15)), None, Off), Ok(UpTo(15)));
        assert_eq!(go(None, Some(METHOD_OFF), Fixed(3)), Ok(Off));
        assert_eq!(go(Some(Off), Some(METHOD_OFF), Auto), Ok(Off));
        assert_eq!(go(None, Some("ds-ap"), Off), Ok(Auto), "a named drafting method wants drafts");
        assert_eq!(go(None, Some("ds-ap"), Fixed(3)), Ok(Fixed(3)));
        assert!(go(Some(Fixed(3)), Some(METHOD_OFF), Auto).is_err());
        assert!(go(Some(Off), Some("ds-ap"), Auto).is_err());
        assert!(go(Some(Fixed(16)), None, Auto).unwrap_err().contains("1 to 15"));
        assert!(settle(Some(Fixed(1)), None, Auto, None, 15).unwrap_err().contains("without a drafter"));
        assert_eq!(settle(Some(Off), None, Auto, None, 0), Ok(Off));
    }

    /// A lookup that drafts further than the drafter lengthens the range everywhere, and a shorter one changes nothing.
    #[test]
    fn a_longer_prompt_lookup_lengthens_the_range() {
        use DraftTokens::{Auto, Fixed, UpTo};
        let d = drafter(&[3]);
        for n in [Fixed(8), UpTo(8), Fixed(15)] {
            assert_eq!(settle(Some(n), None, Auto, Some(&d), 15), Ok(n));
            assert!(settle(Some(n), None, Auto, Some(&d), 2).unwrap_err().contains("1 to 3"));
        }
        assert!(settle(Some(Fixed(16)), None, Auto, Some(&d), 15).unwrap_err().contains("1 to 15"));
        let range = |lookup| parse_json(&range_json(Auto, Some(&d), lookup)).unwrap();
        let field = |lookup, key: &str| range(lookup).get(key).and_then(JsonValue::as_u64);
        assert_eq!((field(15, "max"), field(15, "lookup")), (Some(15), Some(15)));
        assert_eq!((field(2, "max"), field(2, "lookup")), (Some(3), None));
    }
}
