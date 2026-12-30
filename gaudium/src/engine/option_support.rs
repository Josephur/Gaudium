//! Which load options and request pins each Direct engine honours, in one place.
//!
//! An option an engine cannot honour is never dropped silently: a process that serves one model
//! refuses it at the start with the reason, and a server of several models serves the model
//! without it and says so (`/props` and the start log, through the load notes of
//! `nic::options`). Every engine answers for every option in [`direct_honours`], an exhaustive match,
//! so a new engine cannot be added without an answer; `tests` checks every answer is given.

use crate::engine::qwen3::Qwen3GenParams as GenParams;
use crate::engine::EngineConfig;

/// A load option (command-line flag or its environment form) some engines honour.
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
    /// `--q4-save-prefill`: save a private Qwen4 Direct prefill snapshot.
    Q4SavePrefill,
    /// `--q4-resume-prefill`: restore a private Qwen4 Direct prefill snapshot.
    Q4ResumePrefill,
}

impl LoadOption {
    pub const ALL: [LoadOption; 15] = [
        LoadOption::PrefixCache,
        LoadOption::CacheRam,
        LoadOption::PrefixPark,
        LoadOption::PromptStore,
        LoadOption::ProfileSteps,
        LoadOption::KvScales,
        LoadOption::DraftVocab,
        LoadOption::DraftRing,
        LoadOption::VisionGeluBf16,
        LoadOption::MtpGate,
        LoadOption::MoeCache,
        LoadOption::MoeCacheHost,
        LoadOption::GhostDrafts,
        LoadOption::Q4SavePrefill,
        LoadOption::Q4ResumePrefill,
    ];

    /// The flag as the user writes it.
    pub fn flag(self) -> &'static str {
        match self {
            LoadOption::PrefixCache => "--prefix-cache",
            LoadOption::CacheRam => "--cache-ram",
            LoadOption::PrefixPark => "--prefix-park-gb",
            LoadOption::PromptStore => crate::prompt_store::FLAG_DIR,
            LoadOption::ProfileSteps => "--profile-steps",
            LoadOption::KvScales => "--kv-scales",
            LoadOption::DraftVocab => "--draft-vocab",
            LoadOption::DraftRing => "--draft-ring",
            LoadOption::VisionGeluBf16 => "--vision-gelu-bf16",
            LoadOption::MtpGate => "--mtp-gate",
            LoadOption::MoeCache => "--moe-cache-mb",
            LoadOption::MoeCacheHost => "--moe-cache-host-mb",
            LoadOption::GhostDrafts => "--ghost-drafts",
            LoadOption::Q4SavePrefill => "--q4-save-prefill",
            LoadOption::Q4ResumePrefill => "--q4-resume-prefill",
        }
    }
}

const NO_STORE: &str = "only Direct generation engines (Qwen3/3.6/3.8, Gemma 4, Inkling 2, Muse Glimmer, NemoChonk, and block-verifier Qwen4, without GAUDIUM_LANE_STORES=0) keep prompts on disk";
const NO_REUSE: &str = "this engine keeps no prompt prefix between requests";
const NO_TRACE: &str = "this engine records no device traces of its decode launches";
const NO_KV8: &str = "this engine has no FP8 K/V, so it reads no K/V scales";
const NO_KV_CAL: &str = "this engine's FP8 K/V needs no calibration";
const NO_DRAFT_OPTS: &str = "this engine's drafters take neither the vocabulary cut nor the ring option";
const NO_GATE: &str = "no Direct engine has the MTP gate";
const NO_MOE_CACHE: &str = "this engine has no routed-expert cache";
const NO_HOST_EXPERTS: &str = "this engine keeps no experts in host memory";
const NO_GHOSTS: &str = "this engine's speculative steps report no drafts";
const NO_NEMO_PARK: &str = "Direct NemoChonk does not support --prefix-park-gb";
const NO_LANE_DRAFTS: &str = "Direct NemoChonk drafts, but does not report its drafts yet";
const NO_GELU: &str = "this engine's vision tower has no BF16 GELU form";
const NO_Q4_PREFILL: &str = "prefill snapshots require Qwen4 Direct";
const NO_CAL_PREFILL: &str = "FP8 calibration runs without prefill snapshots";
const NO_G4_CHECK_NIC: &str = "Direct Gemma 4 check runs without staged NIC profiles";

/// A Direct-SCAL engine whose load options are validated before opening the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectEngine {
    /// `--q3-direct`: Qwen3 / Qwen3.6 / Qwen3.8 Direct text generation.
    Qwen3,
    /// `--q3-direct` in embedding mode (`--embed` or `--embed-mode`).
    Qwen3Embed,
    /// `--g4-direct`: Gemma 4 Direct generation.
    Gemma4,
    /// `--g4-direct --g4-direct-check`: Gemma 4 Direct layer and greedy self-check.
    Gemma4Check,
    /// `--ik2-direct`: Inkling 2 Direct generation.
    Inkling2,
    /// `--mg-direct`: Muse Glimmer Direct generation.
    MuseGlimmer,
    /// `--q4-direct`: Qwen4 Direct generation.
    Qwen4,
    /// `--nemochonk-direct`: NemoChonk (1..=N card) Direct generation.
    NemoChonk,
}

impl DirectEngine {
    /// Human-readable engine label used in refusal diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen3 => "Direct Qwen3",
            Self::Qwen3Embed => "Direct Qwen3 embeddings",
            Self::Gemma4 => "Direct Gemma 4",
            Self::Gemma4Check => "Direct Gemma 4 check (--g4-direct-check)",
            Self::Inkling2 => "Direct Inkling 2",
            Self::MuseGlimmer => "Direct Muse Glimmer",
            Self::Qwen4 => "Direct Qwen4",
            Self::NemoChonk => "Direct NemoChonk",
        }
    }
}

/// Every Direct engine, for the contract test and callers that enumerate them.
pub const DIRECT_ENGINES: [DirectEngine; 8] = [
    DirectEngine::Qwen3,
    DirectEngine::Qwen3Embed,
    DirectEngine::Gemma4,
    DirectEngine::Gemma4Check,
    DirectEngine::Inkling2,
    DirectEngine::MuseGlimmer,
    DirectEngine::Qwen4,
    DirectEngine::NemoChonk,
];

/// Whether Direct engine `engine` honours `opt`: `Ok(())`, or `Err(why)` naming what is missing.
/// Exhaustive over Direct engines and options: a new Direct engine or option must answer.
pub fn direct_honours(engine: DirectEngine, opt: LoadOption) -> Result<(), &'static str> {
    use DirectEngine as D;
    use LoadOption as O;
    const NO_Q3_KV_SCALES: &str =
        "Direct Qwen3 computes FP8 K/V scales analytically and reads no K/V scale table";
    match engine {
        D::Qwen3 => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark | O::PromptStore | O::GhostDrafts => Ok(()),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(NO_Q3_KV_SCALES),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::Q4SavePrefill | O::Q4ResumePrefill => Err(NO_Q4_PREFILL),
        },
        // TODO(rusty-bends-overhaul): an option is honoured here only when the engine reads it.
        D::NemoChonk => match opt {
            O::PrefixCache | O::CacheRam | O::PromptStore => Ok(()),
            O::PrefixPark => Err(NO_NEMO_PARK),
            O::GhostDrafts => Err(NO_LANE_DRAFTS),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(NO_KV_CAL),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::Q4SavePrefill | O::Q4ResumePrefill => Err(NO_Q4_PREFILL),
        },
        D::Gemma4 | D::Inkling2 => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark | O::PromptStore | O::GhostDrafts => Ok(()),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(NO_KV_CAL),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::Q4SavePrefill | O::Q4ResumePrefill => Err(NO_Q4_PREFILL),
        },
        D::MuseGlimmer => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark | O::PromptStore | O::GhostDrafts => Ok(()),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(NO_KV_CAL),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::Q4SavePrefill | O::Q4ResumePrefill => Err(NO_Q4_PREFILL),
        },
        D::Qwen4 => match opt {
            O::PrefixCache
            | O::CacheRam
            | O::PrefixPark
            | O::PromptStore
            | O::ProfileSteps
            | O::GhostDrafts
            | O::Q4SavePrefill
            | O::Q4ResumePrefill => Ok(()),
            O::KvScales => Err(NO_KV8),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
        },
        D::Qwen3Embed | D::Gemma4Check => match opt {
            O::PrefixCache | O::CacheRam | O::PrefixPark => Err(NO_REUSE),
            O::PromptStore => Err(NO_STORE),
            O::ProfileSteps => Err(NO_TRACE),
            O::KvScales => Err(if matches!(engine, D::Gemma4Check) { NO_KV_CAL } else { NO_KV8 }),
            O::DraftVocab | O::DraftRing => Err(NO_DRAFT_OPTS),
            O::VisionGeluBf16 => Err(NO_GELU),
            O::MtpGate => Err(NO_GATE),
            O::MoeCache => Err(NO_MOE_CACHE),
            O::MoeCacheHost => Err(NO_HOST_EXPERTS),
            O::GhostDrafts => Err(NO_GHOSTS),
            O::Q4SavePrefill | O::Q4ResumePrefill => Err(NO_Q4_PREFILL),
        },
    }
}

/// Whether Direct engine `engine` consumes a staged NIC profile directory (`--direct-nic` /
/// `--q3-direct-nic` / `--q4-direct-nic`). Exhaustive over [`DirectEngine`].
// TODO(rusty-bends-overhaul): every DirectEngine answers whether it honours a staged NIC profile.
pub fn direct_honours_nic(engine: DirectEngine) -> Result<(), &'static str> {
    match engine {
        DirectEngine::Gemma4Check => Err(NO_G4_CHECK_NIC),
        DirectEngine::Qwen3
        | DirectEngine::Qwen3Embed
        | DirectEngine::Gemma4
        | DirectEngine::Inkling2
        | DirectEngine::MuseGlimmer
        | DirectEngine::Qwen4
        | DirectEngine::NemoChonk => Ok(()),
    }
}

/// Refuses a staged NIC profile directory when `engine` disables NIC sizing and execution.
// TODO(rusty-bends-overhaul): no Direct preflight accepts a NIC profile that its engine ignores.
pub fn check_direct_nic(engine: DirectEngine, has_nic: bool) -> Result<(), String> {
    if !has_nic {
        return Ok(());
    }
    direct_honours_nic(engine).map_err(|why| {
        format!(
            "staged NIC profile is not honoured for {}: {why}",
            engine.label()
        )
    })
}

/// The load options `cfg` asks for (options at their default are not asked).
pub fn asked(cfg: &EngineConfig) -> Result<Vec<LoadOption>, String> {
    let on = [
        (LoadOption::PrefixCache, cfg.prefix_cache_asked && cfg.prefix_slots > 0),
        (LoadOption::CacheRam, cfg.cache_ram_asked && cfg.host_cache.is_some()),
        (LoadOption::PrefixPark, cfg.park.is_some()),
        (LoadOption::PromptStore, cfg.prompt_store.is_some()),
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
        (LoadOption::Q4SavePrefill, cfg.q4_save_prefill.is_some()),
        (LoadOption::Q4ResumePrefill, cfg.q4_resume_prefill.is_some()),
    ];
    Ok(on.into_iter().filter(|&(_, a)| a).map(|(o, _)| o).collect())
}

/// The same for a Direct mode that keeps no prompts on disk (such as one-row diagnostic Direct
/// Qwen4 or multi-lane loads with `GAUDIUM_LANE_STORES=0`): `check_load` never sees those.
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

/// What a Direct load of `engine` does with the options asked of it: `Ok(off)` lists the options
/// the model is served without (beside other models, `several`), `Err` refuses the load (a process
/// that serves this model alone).
// TODO(rusty-bends-overhaul): every LoadOption asked of a Direct load is either honoured by
// `direct_honours` (or `--kv-scales auto` on Direct Qwen3) or refused before the card is opened.
fn decide_direct(
    engine: DirectEngine,
    cfg: &EngineConfig,
    asked: &[LoadOption],
    several: bool,
) -> Result<Vec<(LoadOption, &'static str)>, String> {
    let kv_auto = engine == DirectEngine::Qwen3
        && cfg.kv_scales.as_deref().is_some_and(|p| p.as_os_str() == "auto");
    let off: Vec<(LoadOption, &'static str)> = asked
        .iter()
        .filter(|&&o| !(o == LoadOption::KvScales && kv_auto))
        .filter_map(|&o| {
            if cfg.fp8_calibrate
                && matches!(o, LoadOption::Q4SavePrefill | LoadOption::Q4ResumePrefill)
            {
                return Some((o, NO_CAL_PREFILL));
            }
            direct_honours(engine, o).err().map(|why| (o, why))
        })
        .collect();
    if !several {
        if let Some(&(o, why)) = off.first() {
            return Err(format!("{} is not honoured for {}: {why}", o.flag(), engine.label()));
        }
    }
    Ok(off)
}

/// Pre-card load-option check for a standalone Direct engine (`--*-direct` CLI / `DirectLoad`
/// loads): always refuses unsupported Wave/graph-only options upfront before acquiring the card
/// (multi-model server routes use [`check_direct_served`]).
// TODO(rusty-bends-overhaul): standalone Direct loads never open the card with an unsupported
// LoadOption silently ignored, regardless of process-global multi-model server state.
pub fn check_direct_load(cfg: &EngineConfig, engine: DirectEngine) -> Result<(), String> {
    let asked = asked(cfg)?;
    let _ = decide_direct(engine, cfg, &asked, false)?;
    cfg.step.check_direct_step_flags(engine.label())?;
    Ok(())
}

/// The same check when a server plans a Direct model, before a card is opened: refuses an option the
/// engine cannot honour where the server serves this model alone, and otherwise returns what it is
/// served without, for the start log and `/props`. `server`: options a server holds outside `cfg` (a
/// `--cache-ram` budget, `--ghost-drafts`).
// TODO(rusty-bends-overhaul): an option asked of a server's Direct model is honoured, refused or listed.
pub fn check_direct_served(
    cfg: &EngineConfig,
    engine: DirectEngine,
    server: &[LoadOption],
    several: bool,
) -> Result<Vec<crate::nic::options::Unavailable>, String> {
    let mut asked = asked(cfg)?;
    asked.extend(server.iter().filter(|&o| !asked.contains(o)).copied().collect::<Vec<_>>());
    let off = decide_direct(engine, cfg, &asked, several)?;
    Ok(off.into_iter().map(|(o, why)| crate::nic::options::Unavailable { flag: o.flag(), why: why.to_string() }).collect())
}

/// The `options_off` member of `/props` (led by a comma) for a model whose load left `off`:
/// each load option asked for, and the observatory, that the model is served without, with the
/// reason; nothing when there is none or the model has not been loaded yet. (`insight` has the
/// other taps.)
pub fn props_member(off: Option<&[crate::nic::options::Unavailable]>) -> String {
    let items: Vec<String> = off
        .unwrap_or(&[])
        .iter()
        .filter(|u| {
            u.flag == crate::nic::options::OBSERVATORY_FLAG
                || LoadOption::ALL.iter().any(|o| o.flag() == u.flag)
                || (u.flag != crate::nic::options::RADAR_FLAG
                    && u.flag != crate::nic::options::PROBES_FLAG
                    && u.flag != crate::nic::options::STEER_FLAG
                    && crate::engine::multi_card::nic_policy::NicCoreFeature::ALL
                        .iter()
                        .any(|f| f.flag() == u.flag))
        })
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
/// policy choose from: `ks`, those for the number of drafts it names (`DraftTokens::widths`), or the
/// one width it pins (`spec_k` / `force_draft_k`, measurement runs). What the engine was not loaded
/// with is refused, never served by the policy under the pinned label.
// TODO(rusty-bends-overhaul): Ok(w) => w is a part of ks, all of it when nothing is named, and [k] for a pin k.
pub fn pinned_widths(ks: &[u64], params: &GenParams) -> Result<Vec<u64>, String> {
    let pin = match (params.spec_k, params.force_draft_k) {
        (Some(a), Some(b)) if a != b => {
            return Err(format!("conflicting pinned draft widths: spec_k {a}, force_draft_k {b}"))
        }
        (a, b) => a.or(b),
    };
    match pin {
        None => params.draft_tokens.widths(ks),
        Some(_) if params.draft_tokens != Default::default() => Err("a pinned draft width beside a number of draft tokens".into()),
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
    use crate::engine::shared::spec::DraftTokens;

    #[test]
    fn options_are_complete_and_flags_distinct() {
        for o in LoadOption::ALL {
            match o {
                LoadOption::PrefixCache
                | LoadOption::CacheRam
                | LoadOption::PrefixPark
                | LoadOption::PromptStore
                | LoadOption::ProfileSteps
                | LoadOption::KvScales
                | LoadOption::DraftVocab
                | LoadOption::DraftRing
                | LoadOption::VisionGeluBf16
                | LoadOption::MtpGate
                | LoadOption::MoeCache
                | LoadOption::MoeCacheHost
                | LoadOption::GhostDrafts
                | LoadOption::Q4SavePrefill
                | LoadOption::Q4ResumePrefill => {}
            }
        }
        let flags: std::collections::HashSet<&str> = LoadOption::ALL.iter().map(|o| o.flag()).collect();
        assert_eq!(flags.len(), LoadOption::ALL.len());
    }

    #[test]
    fn a_default_config_asks_for_nothing() {
        let cfg = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        if cfg.park.is_none() {
            let a = asked(&cfg).unwrap();
            // (the environment may set the drafter options of `StepOpts::from_env`)
            assert!(
                a.iter().all(|o| matches!(o, LoadOption::DraftVocab | LoadOption::DraftRing | LoadOption::MtpGate)),
                "{a:?}"
            );
        }
        let mut cfg = cfg;
        cfg.moe_cache_mb = 1;
        cfg.prefix_slots = 4;
        let a = asked(&cfg).unwrap();
        assert!(a.contains(&LoadOption::MoeCache));
        // a prefix cache the command line did not ask for (a server's default) is not asked
        assert!(!a.contains(&LoadOption::PrefixCache));
        cfg.prefix_cache_asked = true;
        let a = asked(&cfg).unwrap();
        assert!(a.contains(&LoadOption::PrefixCache));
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
        let named = |draft_tokens| GenParams { draft_tokens, ..GenParams::default() };
        assert_eq!(pinned_widths(&[6, 2], &named(DraftTokens::Fixed(4))).unwrap(), vec![6]);
        assert_eq!(pinned_widths(&[6, 2], &named(DraftTokens::UpTo(4))).unwrap(), vec![6, 2]);
        assert!(pinned_widths(&[6, 2], &named(DraftTokens::Fixed(7))).unwrap_err().contains("1 to 6"));
        assert!(pinned_widths(&[6, 2], &GenParams { draft_tokens: DraftTokens::Fixed(2), ..p(Some(2), None) }).is_err());
        // (a lane takes a number of drafts: it is a limit, no width)
        assert!(lane_refusal(&named(DraftTokens::Fixed(4))).is_none() && lane_pin(&named(DraftTokens::Fixed(4))).is_none());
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

    #[test]
    fn every_direct_engine_answers_every_option() {
        for e in DIRECT_ENGINES {
            for o in LoadOption::ALL {
                if let Err(why) = direct_honours(e, o) {
                    assert!(!why.is_empty(), "{e:?} {o:?}");
                }
            }
        }
    }

    #[test]
    fn direct_engines_are_complete() {
        for e in DIRECT_ENGINES {
            match e {
                DirectEngine::Qwen3
                | DirectEngine::Qwen3Embed
                | DirectEngine::Gemma4
                | DirectEngine::Gemma4Check
                | DirectEngine::Inkling2
                | DirectEngine::MuseGlimmer
                | DirectEngine::Qwen4
                | DirectEngine::NemoChonk => {}
            }
        }
        let labels: std::collections::HashSet<&str> =
            DIRECT_ENGINES.iter().map(|e| e.label()).collect();
        assert_eq!(labels.len(), DIRECT_ENGINES.len());
    }

    /// Direct NemoChonk accepts the shared RAM tier. For unsupported options, alone
    /// it refuses each before a card is opened, beside other models the server lists each once.
    #[test]
    fn a_served_direct_model_refuses_or_lists_what_its_engine_does_not_read() {
        let plain = || EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        let nc = DirectEngine::NemoChonk;
        let mut park = plain();
        park.park = Some(crate::prefix_park::Config { bytes: 1 << 30, rows: 4096, copy: Default::default() });
        let mut store = plain();
        store.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), u64::MAX, 1 << 30, 2));
        assert_eq!(check_direct_served(&plain(), nc, &[LoadOption::CacheRam], false), Ok(vec![]));
        assert_eq!(check_direct_served(&store, nc, &[], false), Ok(vec![]));
        assert_eq!(check_direct_load(&store, nc), Ok(()));
        let cases: [(&str, EngineConfig, &[LoadOption]); 2] = [
            ("--prefix-park-gb", park, &[]),
            ("--ghost-drafts", plain(), &[LoadOption::GhostDrafts]),
        ];
        for (flag, cfg, server) in &cases {
            let err = check_direct_served(cfg, nc, server, false).unwrap_err();
            assert!(err.contains(flag) && err.contains("NemoChonk"), "{flag}: {err}");
            let off = check_direct_served(cfg, nc, server, true).unwrap();
            assert_eq!(off.iter().map(|u| u.flag).collect::<Vec<_>>(), [*flag]);
            assert!(!off[0].why.is_empty());
            // an engine that reads them serves with them
            assert_eq!(check_direct_served(cfg, DirectEngine::Gemma4, server, false), Ok(vec![]), "{flag}");
        }
        // positions kept on the lane are the engine's own, and nothing asked for is nothing refused
        let mut kept = plain();
        kept.prefix_slots = 2;
        kept.prefix_cache_asked = true;
        for cfg in [kept, plain()] {
            assert_eq!(check_direct_served(&cfg, nc, &[], false), Ok(vec![]));
        }
    }

    #[test]
    fn direct_cli_prompt_store_and_reuse_support_matches_backends() {
        let mut cfg = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        cfg.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), u64::MAX, 1 << 30, 2));
        cfg.prefix_slots = 1;
        cfg.prefix_cache_asked = true;
        cfg.park = Some(crate::prefix_park::Config {
            bytes: 1 << 30,
            rows: 4096,
            copy: Default::default(),
        });
        let asked_opts = [
            LoadOption::PromptStore,
            LoadOption::PrefixCache,
            LoadOption::CacheRam,
            LoadOption::PrefixPark,
        ];
        // Every Direct generation engine honours prompt-store and prefix reuse
        for e in [
            DirectEngine::Qwen3,
            DirectEngine::Gemma4,
            DirectEngine::Inkling2,
            DirectEngine::MuseGlimmer,
            DirectEngine::Qwen4,
        ] {
            assert!(
                decide_direct(e, &cfg, &asked_opts, false).unwrap().is_empty(),
                "{e:?} should honour prompt store and prefix reuse"
            );
        }
        // Self-check and embedding modes keep no prompts on card or disk
        for e in [DirectEngine::Gemma4Check, DirectEngine::Qwen3Embed] {
            for o in asked_opts {
                let err = decide_direct(e, &cfg, &[o], false).unwrap_err();
                assert!(err.contains(o.flag()) && err.contains(e.label()), "{e:?} {o:?}: {err}");
            }
            let off = decide_direct(e, &cfg, &asked_opts, true).unwrap();
            assert_eq!(off.len(), asked_opts.len(), "{e:?}");
        }
        // NO_STORE accurately names Direct Gemma 4, Inkling 2, Muse Glimmer, Qwen3, and Qwen4
        for needle in ["Gemma 4", "Inkling 2", "Muse Glimmer", "Qwen3", "Qwen4"] {
            assert!(NO_STORE.contains(needle), "NO_STORE missing {needle}: {NO_STORE}");
        }
    }

    #[test]
    fn direct_cli_refuses_wave_only_options_and_handles_engine_specific_ones() {
        let base = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        let wave_only = [
            LoadOption::DraftVocab,
            LoadOption::DraftRing,
            LoadOption::VisionGeluBf16,
            LoadOption::MtpGate,
            LoadOption::MoeCache,
            LoadOption::MoeCacheHost,
        ];
        for e in DIRECT_ENGINES {
            // Default (no options asked) passes every Direct engine
            assert!(decide_direct(e, &base, &[], false).unwrap().is_empty(), "{e:?}");
            // Every Wave/graph-only option is refused upfront when alone, and noted off beside others
            for o in wave_only {
                let err = decide_direct(e, &base, &[o], false).unwrap_err();
                assert!(err.contains(o.flag()) && err.contains(e.label()), "{e:?} {o:?}: {err}");
                let off = decide_direct(e, &base, &[o], true).unwrap();
                assert_eq!(off.len(), 1);
                assert_eq!(off[0].0, o);
            }
            // --profile-steps is honoured only on Direct Qwen4 (diagnostic one-row path)
            let prof = decide_direct(e, &base, &[LoadOption::ProfileSteps], false);
            if e == DirectEngine::Qwen4 {
                assert!(prof.unwrap().is_empty());
            } else {
                let err = prof.unwrap_err();
                assert!(err.contains("--profile-steps") && err.contains(e.label()), "{e:?}: {err}");
            }
            // --kv-scales <file> is refused on every Direct engine
            let mut with_table = base.clone();
            with_table.kv_scales = Some("/tmp/kv_scales.txt".into());
            let err = decide_direct(e, &with_table, &[LoadOption::KvScales], false).unwrap_err();
            assert!(err.contains("--kv-scales") && err.contains(e.label()), "{e:?}: {err}");
            if e == DirectEngine::MuseGlimmer {
                assert_eq!(direct_honours(e, LoadOption::KvScales), Err(NO_KV_CAL));
                assert!(err.contains(NO_KV_CAL), "{err}");
            }
            // --kv-scales auto is allowed only on Direct Qwen3 (analytical norm-based scales)
            let mut with_auto = base.clone();
            with_auto.kv_scales = Some("auto".into());
            let auto_res = decide_direct(e, &with_auto, &[LoadOption::KvScales], false);
            if e == DirectEngine::Qwen3 {
                assert!(auto_res.unwrap().is_empty());
            } else {
                let err = auto_res.unwrap_err();
                assert!(err.contains("--kv-scales") && err.contains(e.label()), "{e:?}: {err}");
            }
        }
    }

    #[test]
    fn check_direct_load_extracts_asked_options_from_engine_config() {
        let mut cfg = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        // Clear any ambient env vars in step so test is deterministic
        cfg.step.draft_vocab = None;
        cfg.step.draft_ring = None;
        cfg.step.mtp_gate = false;
        cfg.park = None;
        cfg.prompt_store = None;

        // Clean config passes
        for e in DIRECT_ENGINES {
            assert!(check_direct_load(&cfg, e).is_ok(), "{e:?}");
        }

        // --prompt-store passes on Direct Gemma 4, fails on --g4-direct-check and Direct Qwen3 embeddings
        let mut ps = cfg.clone();
        ps.prompt_store = crate::prompt_store::from_frame(("/tmp/ps".into(), u64::MAX, 1 << 30, 2));
        assert!(check_direct_load(&ps, DirectEngine::Gemma4).is_ok());
        assert!(check_direct_load(&ps, DirectEngine::Gemma4Check).unwrap_err().contains("--prompt-store"));
        assert!(check_direct_load(&ps, DirectEngine::Qwen3Embed).unwrap_err().contains("--prompt-store"));

        // Individual unsupported options set directly on EngineConfig are rejected before the card
        let cases: Vec<(&str, fn(&mut EngineConfig))> = vec![
            ("--moe-cache-mb", |c| c.moe_cache_mb = 1024),
            ("--moe-cache-host-mb", |c| c.moe_cache_host_mb = 2048),
            ("--moe-cache-host-mb", |c| c.moe_cache_tier = crate::engine::qwen3::MoeCacheTier::Slots),
            ("--vision-gelu-bf16", |c| c.vision_gelu_bf16 = true),
            ("--mtp-gate", |c| c.step.mtp_gate = true),
            ("--draft-vocab", |c| c.step.draft_vocab = Some(8192)),
            ("--draft-ring", |c| c.step.draft_ring = Some(true)),
            ("--kv-scales", |c| c.kv_scales = Some("/tmp/kv.txt".into())),
        ];
        for (flag, mutate) in cases {
            let mut c = cfg.clone();
            mutate(&mut c);
            for e in [
                DirectEngine::Qwen3,
                DirectEngine::Gemma4,
                DirectEngine::Inkling2,
                DirectEngine::MuseGlimmer,
                DirectEngine::Qwen4,
            ] {
                let err = check_direct_load(&c, e).unwrap_err();
                assert!(err.contains(flag) && err.contains(e.label()), "{e:?} {flag}: {err}");
            }
        }
    }

    #[test]
    fn direct_load_refuses_q4_prefill_snapshots_on_non_qwen4_and_calibration() {
        let mut base = EngineConfig::new("/nonexistent".into(), "/nonexistent".into());
        base.step.draft_vocab = None;
        base.step.draft_ring = None;
        base.step.mtp_gate = false;
        base.park = None;
        base.prompt_store = None;
        for (flag, mutate) in [
            ("--q4-save-prefill", (|c: &mut EngineConfig| c.q4_save_prefill = Some("/tmp/save".into())) as fn(&mut EngineConfig)),
            ("--q4-resume-prefill", (|c: &mut EngineConfig| c.q4_resume_prefill = Some("/tmp/resume".into())) as fn(&mut EngineConfig)),
        ] {
            let mut c = base.clone();
            mutate(&mut c);
            assert!(check_direct_load(&c, DirectEngine::Qwen4).is_ok(), "ordinary Qwen4 {flag}");
            for e in [
                DirectEngine::Qwen3,
                DirectEngine::Qwen3Embed,
                DirectEngine::Gemma4,
                DirectEngine::Gemma4Check,
                DirectEngine::Inkling2,
                DirectEngine::MuseGlimmer,
                DirectEngine::NemoChonk,
            ] {
                let err = check_direct_load(&c, e).unwrap_err();
                assert!(err.contains(flag) && err.contains(e.label()), "{e:?} {flag}: {err}");
            }
            let mut cal = c.clone();
            cal.fp8_calibrate = true;
            let err = check_direct_load(&cal, DirectEngine::Qwen4).unwrap_err();
            assert!(err.contains(flag), "Qwen4 calibration {flag}: {err}");
        }
    }

    #[test]
    fn direct_nic_support_is_exhaustive_and_rejects_gemma4_check() {
        for e in DIRECT_ENGINES {
            assert!(check_direct_nic(e, false).is_ok(), "{e:?} without NIC");
            let with_nic = check_direct_nic(e, true);
            if e == DirectEngine::Gemma4Check {
                let err = with_nic.unwrap_err();
                assert!(err.contains("staged NIC profile") && err.contains(e.label()), "{err}");
            } else {
                assert!(with_nic.is_ok(), "{e:?} with NIC");
            }
        }
    }
}
