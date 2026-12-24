//! Which load options and request pins each engine family honours, in one place.
//!
//! An option an engine cannot honour is never dropped silently: a process that serves one model
//! refuses it at the start with the reason, and a server of several models serves the model
//! without it and says so (`/props` and the start log, through the load notes of
//! `nic::options`). Every family answers for every option in [`honours`], an exhaustive match,
//! so a new family cannot be added without an answer; `tests` checks every answer is given.

use crate::engine::qwen3::Qwen3GenParams as GenParams;
use crate::engine::EngineConfig;
use crate::model_spec::ModelFamily;

/// A load option (command-line flag or its environment form) some engine families honour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOption {
    /// `--prefix-cache N` asked for on the command line (a server's default is not asked).
    PrefixCache,
    /// `--cache-ram`: the host-RAM tier of prefix reuse.
    CacheRam,
    /// `--prefix-park-*`: prefix rows parked in device memory.
    PrefixPark,
    /// `--prompt-store`: prompts kept on disk.
    PromptStore,
    /// `--prefill tile=N` (or `GAUDIUM_PREFILL`).
    PrefillTile,
    /// `--prefill` levers other than `tile` (`mme`, `rows`, `fastexp`, `groups`, `s16`, `wave`,
    /// `plain`, `profile`, `stats`, `halfprobe`).
    PrefillLevers,
    /// `--profile-steps`: device traces of decode launches.
    ProfileSteps,
    /// `--kv-scales`: the calibration of FP8 K/V.
    KvScales,
    /// `--draft-vocab` (`GAUDIUM_DRAFT_VOCAB`): the drafter's readout rows.
    DraftVocab,
    /// `--draft-ring` (`GAUDIUM_DRAFT_RING`).
    DraftRing,
    /// `--vision-gelu-bf16`.
    VisionGeluBf16,
    /// `--mtp-gate` (`GAUDIUM_MTP_GATE=1`).
    MtpGate,
    /// `--moe-cache-mb`: an HBM cap of the routed experts.
    MoeCache,
    /// `--moe-cache-host-mb`, `--moe-cache-tier`: where experts past the cap live.
    MoeCacheHost,
    /// `--ghost-drafts`: the drafts of each speculative step streamed beside the reply.
    GhostDrafts,
}

impl LoadOption {
    pub const ALL: [LoadOption; 15] = [
        LoadOption::PrefixCache,
        LoadOption::CacheRam,
        LoadOption::PrefixPark,
        LoadOption::PromptStore,
        LoadOption::PrefillTile,
        LoadOption::PrefillLevers,
        LoadOption::ProfileSteps,
        LoadOption::KvScales,
        LoadOption::DraftVocab,
        LoadOption::DraftRing,
        LoadOption::VisionGeluBf16,
        LoadOption::MtpGate,
        LoadOption::MoeCache,
        LoadOption::MoeCacheHost,
        LoadOption::GhostDrafts,
    ];

    /// The flag as the user writes it.
    pub fn flag(self) -> &'static str {
        match self {
            LoadOption::PrefixCache => "--prefix-cache",
            LoadOption::CacheRam => "--cache-ram",
            LoadOption::PrefixPark => "--prefix-park-gb",
            LoadOption::PromptStore => crate::prompt_store::FLAG_DIR,
            LoadOption::PrefillTile => "--prefill tile=",
            LoadOption::PrefillLevers => "--prefill",
            LoadOption::ProfileSteps => "--profile-steps",
            LoadOption::KvScales => "--kv-scales",
            LoadOption::DraftVocab => "--draft-vocab",
            LoadOption::DraftRing => "--draft-ring",
            LoadOption::VisionGeluBf16 => "--vision-gelu-bf16",
            LoadOption::MtpGate => "--mtp-gate",
            LoadOption::MoeCache => "--moe-cache-mb",
            LoadOption::MoeCacheHost => "--moe-cache-host-mb",
            LoadOption::GhostDrafts => "--ghost-drafts",
        }
    }
}

/// Every model family, for the contract test and for callers that list answers.
pub const FAMILIES: [ModelFamily; 9] = [
    ModelFamily::Qwen3,
    ModelFamily::Qwen3Moe,
    ModelFamily::Qwen35Dense,
    ModelFamily::Qwen35Moe,
    ModelFamily::Qwen4Moe,
    ModelFamily::Gemma4,
    ModelFamily::Gemma4Assistant,
    ModelFamily::Inkling2,
    ModelFamily::MuseGlimmer,
];

const NO_STORE: &str = "only Direct Qwen3.8, Direct Muse Glimmer, Direct Gemma 4, and one lane of Direct Inkling 2 or of Direct Qwen4 with a drafter or DFusion keep prompts on disk";

/// Whether the graph-path engine of `family` honours `opt`: `Ok(())`, or `Err(why)` naming
/// what is missing. Exhaustive over families and options: a new family or option must answer.
pub fn honours(family: ModelFamily, opt: LoadOption) -> Result<(), &'static str> {
    use LoadOption as O;
    const NO_REUSE: &str = "this engine keeps no prompt prefix between requests";
    const NO_PREFILL_LEVERS: &str = "this engine's prefill has none of the --prefill levers";
    const NO_TRACE: &str = "this engine records no device traces of its decode launches";
    const NO_KV8: &str = "this engine has no FP8 K/V, so it reads no K/V scales";
    const NO_DRAFT_OPTS: &str = "this engine's drafters take neither the vocabulary cut nor the ring option";
    const NO_GATE: &str = "the MTP gate is a Qwen4 DFlash2 drafter's option";
    const NO_MOE_CACHE: &str = "this engine has no routed-expert cache";
    const NO_HOST_EXPERTS: &str = "this engine keeps no experts in host memory";
    const NO_GHOSTS: &str = "this engine's speculative steps report no drafts";
    const NO_GELU: &str = "this engine's vision tower has no BF16 GELU form";
    match family {
        // the Qwen3 / Qwen3.5 / Qwen3.8 engine (and Qwen3 MoE, which loads it)
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => {
            match opt {
                O::MtpGate => Err(NO_GATE),
                O::PromptStore => Err(NO_STORE),
                O::PrefixCache
                | O::CacheRam
                | O::PrefixPark
                | O::PrefillTile
                | O::PrefillLevers
                | O::ProfileSteps
                | O::KvScales
                | O::DraftVocab
                | O::DraftRing
                | O::VisionGeluBf16
                | O::MoeCache
                | O::MoeCacheHost
                | O::GhostDrafts => Ok(()),
            }
        }
        ModelFamily::Qwen4Moe => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark => Err(NO_REUSE),
            O::PromptStore => Err(NO_STORE),
            O::PrefillLevers => Err("this engine's prefill takes only the tile= lever"),
            O::KvScales => Err(NO_KV8),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::PrefillTile
            | O::ProfileSteps
            | O::DraftVocab
            | O::DraftRing
            | O::VisionGeluBf16
            | O::MtpGate
            | O::MoeCache
            | O::GhostDrafts => Ok(()),
        },
        ModelFamily::Gemma4 => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark => Err(NO_REUSE),
            O::PromptStore => Err(NO_STORE),
            O::PrefillTile | O::PrefillLevers => Err(NO_PREFILL_LEVERS),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(NO_KV8),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::GhostDrafts => Err(NO_GHOSTS),
        },
        ModelFamily::Inkling2 => match opt {
            // `--profile-steps`: prefill windows only (the load refuses decode windows)
            O::PrefixCache | O::ProfileSteps => Ok(()),
            O::PromptStore => Err(NO_STORE),
            O::CacheRam | O::PrefixPark => Err("this engine keeps its prompt prefixes on the card only"),
            O::PrefillTile | O::PrefillLevers => Err(NO_PREFILL_LEVERS),
            O::KvScales => Err("this engine's FP8 K/V needs no calibration"),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::GhostDrafts => Err(NO_GHOSTS),
        },
        // a drafter checkpoint and a model served only by its Direct engine have no graph-path
        // engine of their own: `load_engine` refuses them before any option matters
        ModelFamily::Gemma4Assistant | ModelFamily::MuseGlimmer => {
            Err("no graph-path engine loads this model family")
        }
    }
}

/// The load options `cfg` asks for (options at their default are not asked).
pub fn asked(cfg: &EngineConfig) -> Result<Vec<LoadOption>, String> {
    use crate::engine::qwen3::prefill::PrefillOpts;
    let prefill = match &cfg.prefill {
        Some(s) => Some(PrefillOpts::parse(s)?),
        None => match std::env::var("GAUDIUM_PREFILL") {
            Ok(s) if !s.trim().is_empty() => {
                Some(PrefillOpts::parse(&s).map_err(|e| format!("GAUDIUM_PREFILL: {e}"))?)
            }
            _ => None,
        },
    };
    let levers = prefill.is_some_and(|o| PrefillOpts { tile: 0, ..o } != PrefillOpts::default());
    let on = [
        (LoadOption::PrefixCache, cfg.prefix_cache_asked && cfg.prefix_slots > 0),
        (LoadOption::CacheRam, cfg.cache_ram_asked && cfg.host_cache.is_some()),
        (LoadOption::PrefixPark, cfg.park.is_some()),
        (LoadOption::PromptStore, cfg.prompt_store.is_some()),
        (LoadOption::PrefillTile, prefill.is_some_and(|o| o.tile != 0)),
        (LoadOption::PrefillLevers, levers),
        (LoadOption::ProfileSteps, !cfg.step.profile.is_empty()),
        (LoadOption::KvScales, cfg.kv_scales.is_some()),
        (LoadOption::DraftVocab, cfg.step.draft_vocab.is_some()),
        (LoadOption::DraftRing, cfg.step.draft_ring.is_some()),
        (LoadOption::VisionGeluBf16, cfg.vision_gelu_bf16),
        (LoadOption::MtpGate, cfg.step.mtp_gate),
        (LoadOption::MoeCache, cfg.moe_cache_mb > 0),
        (
            LoadOption::MoeCacheHost,
            cfg.moe_cache_host_mb > 0 || cfg.moe_cache_tier != crate::engine::qwen3::MoeCacheTier::default(),
        ),
    ];
    Ok(on.into_iter().filter(|&(_, a)| a).map(|(o, _)| o).collect())
}

/// What a load of `family` does with the options asked of it: `Ok(off)` lists the options the
/// model is served without (beside other models, `several`), `Err` refuses the load (a process
/// that serves this model alone).
fn decide(family: ModelFamily, asked: &[LoadOption], several: bool) -> Result<Vec<(LoadOption, &'static str)>, String> {
    let off: Vec<(LoadOption, &'static str)> = asked
        .iter()
        .filter_map(|&o| honours(family, o).err().map(|why| (o, why)))
        .collect();
    if !several {
        if let Some(&(o, why)) = off.first() {
            return Err(format!("{} is not honoured for this model ({family:?}): {why}", o.flag()));
        }
    }
    Ok(off)
}

/// The load check of `load_engine`: refuses an option this model's engine cannot honour in a
/// process that serves it alone, and otherwise records it off for this model (the load notes
/// `/props` shows).
pub fn check_load(cfg: &EngineConfig, family: ModelFamily) -> Result<(), String> {
    crate::core::kv_cache::check_values(cfg.kv_fp8_values, "the SynapseAI engine")?;
    let asked = asked(cfg)?;
    for (o, why) in decide(family, &asked, crate::nic::options::several_models())? {
        crate::nic::options::note_off(o.flag(), why.to_string());
    }
    Ok(())
}

/// The same for a load of a Direct engine that keeps no prompt on disk yet: `check_load` never
/// sees those.
pub fn check_direct(cfg: &EngineConfig, name: &str) -> Result<(), String> {
    if cfg.prompt_store.is_none() {
        return Ok(());
    }
    let (flag, why) = (LoadOption::PromptStore.flag(), NO_STORE);
    if !crate::nic::options::several_models() {
        return Err(format!("{flag} is not honoured for {name}: {why}"));
    }
    crate::nic::options::note_off(flag, why.into());
    Ok(())
}

/// The `options_off` member of `/props` (led by a comma) for a model whose load left `off`:
/// each load option asked for, and the observatory, that the model is served without, with the
/// reason; nothing when there is none or the model has not been loaded yet. (`insight` has the
/// other taps.)
pub fn props_member(off: Option<&[crate::nic::options::Unavailable]>) -> String {
    let items: Vec<String> = off
        .unwrap_or(&[])
        .iter()
        .filter(|u| u.flag == crate::nic::options::OBSERVATORY_FLAG || LoadOption::ALL.iter().any(|o| o.flag() == u.flag))
        .map(|u| {
            format!(
                "{{\"flag\":{},\"why\":{}}}",
                crate::json::quote_json(u.flag),
                crate::json::quote_json(&u.why)
            )
        })
        .collect();
    if items.is_empty() {
        String::new()
    } else {
        format!(",\"options_off\":[{}]", items.join(","))
    }
}

/// The draft widths a speculative request of an engine loaded with widths `ks` lets its width
/// policy choose from: `ks`, or the one width the request pins (`spec_k` / `force_draft_k`,
/// measurement runs). A pinned width the engine was not loaded with is refused, never served by
/// the policy under the pinned label.
// TODO(rusty-bends-overhaul): Ok(w) => w == ks when unpinned, else w == [k] with k in ks.
pub fn pinned_widths(ks: &[u64], params: &GenParams) -> Result<Vec<u64>, String> {
    let pin = match (params.spec_k, params.force_draft_k) {
        (Some(a), Some(b)) if a != b => {
            return Err(format!("conflicting pinned draft widths: spec_k {a}, force_draft_k {b}"))
        }
        (a, b) => a.or(b),
    };
    match pin {
        None => Ok(ks.to_vec()),
        Some(k) if ks.contains(&k) => Ok(vec![k]),
        Some(k) => Err(format!(
            "draft width {k} is not one this engine was loaded with ({ks:?})"
        )),
    }
}

const PINNED: &str = "a pinned draft width (spec_k / force_draft_k) is only available on one lane (without --parallel)";

/// Why a request that pins its draft width cannot run in a lane (`None`: it pins none). Lanes choose
/// the width of a step they share by the room and the time of all of them, so no pinned width is sure
/// to run. K=0, which every lane can do, is no such width.
// TODO(rusty-bends-overhaul): a request a lane takes has no pinned width but 0.
pub fn lane_pin(params: &GenParams) -> Option<&'static str> {
    let pinned = [params.spec_k, params.force_draft_k].into_iter().flatten().any(|k| k > 0);
    (pinned && !params.non_speculative).then_some(PINNED)
}

/// Why a request cannot run in a lane of an engine whose batched steps have no teacher forcing
/// and no pinned widths (`None`: it can).
pub fn lane_refusal(params: &GenParams) -> Option<&'static str> {
    if params.force_tokens.is_some() {
        Some("teacher forcing (force_tokens) is only available on one lane (without --parallel)")
    } else if params.spec_k.is_some() || params.force_draft_k.is_some() {
        Some(PINNED)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The contract: every family answers for every option, with a reason when it does not
    /// honour it. (A family missing from `FAMILIES` is caught by `families_are_complete`.)
    #[test]
    fn every_family_answers_every_option() {
        for f in FAMILIES {
            for o in LoadOption::ALL {
                if let Err(why) = honours(f, o) {
                    assert!(!why.is_empty(), "{f:?} {o:?}");
                }
            }
        }
    }

    #[test]
    fn families_are_complete() {
        // an exhaustive match: adding a family fails to compile here until it is listed
        for f in FAMILIES {
            match f {
                ModelFamily::Qwen3
                | ModelFamily::Qwen3Moe
                | ModelFamily::Qwen35Dense
                | ModelFamily::Qwen35Moe
                | ModelFamily::Qwen4Moe
                | ModelFamily::Gemma4
                | ModelFamily::Gemma4Assistant
                | ModelFamily::Inkling2
                | ModelFamily::MuseGlimmer => {}
            }
        }
        let distinct: std::collections::HashSet<String> = FAMILIES.iter().map(|f| format!("{f:?}")).collect();
        assert_eq!(distinct.len(), FAMILIES.len());
    }

    #[test]
    fn options_are_complete_and_flags_distinct() {
        for o in LoadOption::ALL {
            match o {
                LoadOption::PrefixCache
                | LoadOption::CacheRam
                | LoadOption::PrefixPark
                | LoadOption::PromptStore
                | LoadOption::PrefillTile
                | LoadOption::PrefillLevers
                | LoadOption::ProfileSteps
                | LoadOption::KvScales
                | LoadOption::DraftVocab
                | LoadOption::DraftRing
                | LoadOption::VisionGeluBf16
                | LoadOption::MtpGate
                | LoadOption::MoeCache
                | LoadOption::MoeCacheHost
                | LoadOption::GhostDrafts => {}
            }
        }
        let flags: std::collections::HashSet<&str> = LoadOption::ALL.iter().map(|o| o.flag()).collect();
        assert_eq!(flags.len(), LoadOption::ALL.len());
    }

    #[test]
    fn an_option_not_honoured_is_refused_alone_and_off_beside_others() {
        let asked = [LoadOption::MoeCache, LoadOption::PrefixCache];
        // Inkling 2 keeps prefixes but has no expert cache
        let e = decide(ModelFamily::Inkling2, &asked, false).unwrap_err();
        assert!(e.contains("--moe-cache-mb"), "{e}");
        let off = decide(ModelFamily::Inkling2, &asked, true).unwrap();
        assert_eq!(off.iter().map(|&(o, _)| o).collect::<Vec<_>>(), vec![LoadOption::MoeCache]);
        // the Qwen engine honours both
        assert!(decide(ModelFamily::Qwen35Dense, &asked, false).unwrap().is_empty());
        assert!(decide(ModelFamily::Qwen3Moe, &asked, false).unwrap().is_empty());
        // nothing asked: nothing refused
        assert!(decide(ModelFamily::Gemma4, &[], false).unwrap().is_empty());
    }

    #[test]
    fn a_default_config_asks_for_nothing() {
        let cfg = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        if std::env::var_os("GAUDIUM_PREFILL").is_none() && cfg.park.is_none() {
            let a = asked(&cfg).unwrap();
            // (the environment may set the drafter options of `StepOpts::from_env`)
            assert!(
                a.iter().all(|o| matches!(o, LoadOption::DraftVocab | LoadOption::DraftRing | LoadOption::MtpGate)),
                "{a:?}"
            );
        }
        let mut cfg = cfg;
        cfg.prefill = Some("tile=512".into());
        cfg.moe_cache_mb = 1;
        cfg.prefix_slots = 4;
        let a = asked(&cfg).unwrap();
        assert!(a.contains(&LoadOption::PrefillTile) && !a.contains(&LoadOption::PrefillLevers));
        assert!(a.contains(&LoadOption::MoeCache));
        // a prefix cache the command line did not ask for (a server's default) is not asked
        assert!(!a.contains(&LoadOption::PrefixCache));
        cfg.prefix_cache_asked = true;
        cfg.prefill = Some("tile=512,mme=0".into());
        let a = asked(&cfg).unwrap();
        assert!(a.contains(&LoadOption::PrefixCache) && a.contains(&LoadOption::PrefillLevers));
    }

    #[test]
    fn props_list_only_load_options() {
        use crate::nic::options::Unavailable;
        assert_eq!(props_member(None), "");
        let off = [
            Unavailable { flag: "--context-radar", why: "x".into() },
            Unavailable { flag: "--cache-ram", why: "no \"tier\"".into() },
            Unavailable { flag: "--observatory", why: "no taps".into() },
        ];
        let j = props_member(Some(&off));
        assert_eq!(j, ",\"options_off\":[{\"flag\":\"--cache-ram\",\"why\":\"no \\\"tier\\\"\"},{\"flag\":\"--observatory\",\"why\":\"no taps\"}]");
    }

    #[test]
    fn pinned_widths_take_a_loaded_width_or_refuse() {
        let p = |s: Option<u64>, f: Option<u64>| GenParams { spec_k: s, force_draft_k: f, ..GenParams::default() };
        assert_eq!(pinned_widths(&[6, 2], &p(None, None)).unwrap(), vec![6, 2]);
        assert_eq!(pinned_widths(&[6, 2], &p(Some(2), None)).unwrap(), vec![2]);
        assert_eq!(pinned_widths(&[6, 2], &p(None, Some(6))).unwrap(), vec![6]);
        assert_eq!(pinned_widths(&[6, 2], &p(Some(6), Some(6))).unwrap(), vec![6]);
        assert!(pinned_widths(&[6, 2], &p(Some(4), None)).unwrap_err().contains("width 4"));
        assert!(pinned_widths(&[6, 2], &p(Some(6), Some(2))).unwrap_err().contains("conflicting"));
        assert!(lane_refusal(&p(Some(2), None)).is_some());
        assert!(lane_refusal(&p(None, None)).is_none());
        // Direct lanes: every width but 0 is refused, unless the request drafts nothing at all
        for (s, f) in [(Some(4), None), (None, Some(4)), (Some(0), Some(4)), (Some(4), Some(4))] {
            assert!(lane_pin(&p(s, f)).unwrap().contains("only available on one lane"), "{s:?} {f:?}");
            assert_eq!(lane_pin(&GenParams { non_speculative: true, ..p(s, f) }), None);
        }
        for (s, f) in [(None, None), (Some(0), None), (Some(0), Some(0))] {
            assert_eq!(lane_pin(&p(s, f)), None, "{s:?} {f:?}");
        }
        let forced = GenParams { force_tokens: Some(vec![1]), ..GenParams::default() };
        assert!(lane_refusal(&forced).unwrap().contains("teacher forcing"));
    }
}
