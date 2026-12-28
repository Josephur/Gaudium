//! Resolve the command area and the formats that fit beside it in one placement.
use super::*;
use crate::engine::direct_owner::{nemo_area, CommandArea, NemoArea};
use crate::engine::nemochonk::cards::prefill_cache::LANE_TILES;
use crate::engine::nemochonk::cards::stage_loader::BF16_JOIN_ENV;
use crate::engine::nemochonk::spec::KvCacheFormat;
use crate::engine::shared::nic_profile::Wide;

type Formats = (StageFormats, FormatSettings);

/// Keep the profile and the planning scope alive until the last worker reports Ready.
pub(crate) struct Commands<T> {
    pub area: Option<CommandArea>,
    pub copy: Option<Wide>,
    pub plan: T,
}

// TODO(rusty-bends-overhaul): an automatic target and full draft head travel together and never override an explicit format.
fn lane_formats(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, original: &Formats, mtp: bool,
    get: impl Fn(&str) -> Option<String>,
) -> Option<Formats> {
    use crate::verified::KvDtype;
    if !(2..=4).contains(&cfg.lanes) || !mtp || spec.mtp.is_none()
        || (spec.dim, spec.num_blocks, spec.num_moe_blocks()) != (3072, 40, 28)
        || cfg.indexer_kv_dtype == Some(KvDtype::KvBf16)
        || get(BF16_JOIN_ENV).as_deref() == Some("1")
        || LANE_TILES.iter().copied().chain([(PREFILL_ROWS_ENV, "1024")]).any(|(key, word)| {
            get(key).is_some_and(|s| !s.trim().is_empty() && s.trim() != word)
        })
    {
        return None;
    }
    let settings = FormatSettings {
        moe_v2: Some("1".into()),
        draft_head: Some("full-fp8".into()),
        ..FormatSettings::default()
    };
    let candidate = StageFormats::resolve(spec, settings.vars()).ok()?;
    if cfg.precision == WeightPrecision::Auto && original.1 == FormatSettings::default() {
        Some((candidate, settings))
    } else {
        // An explicit load of the measured pair may use the larger pool unchanged.
        (original.0 == candidate).then(|| original.clone())
    }
}

/// Admission and launch try the same pair. If either the area or the full head
/// cannot be placed, start over with the original settings in the common area.
// TODO(rusty-bends-overhaul): no common-area fallback retains the extra head or the wide command reservation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_commands<T>(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, cards: usize, reader: bool, mtp: bool,
    kv: KvCacheFormat, original: Formats, launch: bool,
    plan: impl Fn(StageFormats, FormatSettings) -> Result<T, String>,
) -> Result<Commands<T>, String> {
    let lanes = cfg.lanes as usize;
    let candidate = lane_formats(cfg, spec, &original, mtp, |key| {
        std::env::var_os(key).map(|s| s.to_string_lossy().into_owned())
    });
    let measured = wide_tiles_measured(cfg, &candidate.as_ref().unwrap_or(&original).0, kv)?
        && (lanes == 1 || candidate.is_some());
    let choice = nemo_area(reader, cards, lanes, measured)?;
    let (available, copy) = match choice {
        NemoArea::Inherited => {
            return Ok(Commands { area: None, copy: None, plan: plan(original.0, original.1)? });
        }
        NemoArea::Common => (false, None),
        NemoArea::Offered(_) if !launch && lanes == 1 => (true, None),
        NemoArea::Offered(root) => match Wide::of_reports(&root) {
            Ok(copy) => (true, Some(copy)),
            Err(e) => {
                eprintln!("[gaudium] common command area: no copy of {} with more room for commands ({e})", root.display());
                (false, None)
            }
        },
    };
    let (area, plan) = place(available, lanes, original, candidate, plan)?;
    let copy = copy.filter(|_| area.wide() > 0);
    Ok(Commands { area: Some(area), copy, plan })
}

fn place<T>(
    available: bool, lanes: usize, original: Formats, candidate: Option<Formats>,
    plan: impl Fn(StageFormats, FormatSettings) -> Result<T, String>,
) -> Result<(CommandArea, T), String> {
    CommandArea::choose_for_lanes(available, lanes, || {
        let (formats, settings) = if CommandArea::wide_for_lanes() {
            candidate.as_ref().ok_or("missing multi-lane command plan")?
        } else {
            &original
        };
        plan(*formats, settings.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::prefill_cache::MixerSplit;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};

    fn config(lanes: u64) -> Qwen3Config {
        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        cfg.precision = WeightPrecision::Auto;
        cfg.lanes = lanes;
        cfg.max_ctx = 262_144;
        cfg
    }

    #[test]
    fn lane_command_formats_follow_the_geometry_and_explicit_requests() {
        let nano = nano_spec_for_tests();
        let file = (StageFormats::BF16, FormatSettings::default());
        for lanes in 1..=5 {
            let cfg = config(lanes);
            let chosen = lane_formats(&cfg, &nano, &file, true, |_| None);
            assert_eq!(chosen.is_some(), (2..=4).contains(&lanes));
            let Some((f, settings)) = chosen else { continue };
            assert!(f.v2_experts && f.draft_head.groups.is_none() && f.draft_head.has_fp8_head());
            assert_eq!(f.draft_head.shortlist_vocab as u64, nano.vocab_size);
            let wire = FormatSettings::from_fields(settings.fields().map(String::from));
            assert_eq!(StageFormats::resolve(&nano, wire.vars()).unwrap(), f);
            assert_eq!(lane_formats(&cfg, &nano, &(f, settings.clone()), true, |_| None), Some((f, settings)));
            assert!(wide_tiles_measured(&cfg, &f, KvCacheFormat::Bf16).unwrap());
            assert!(!wide_tiles_measured(&cfg, &f, KvCacheFormat::Fp8Group128F32Scale).unwrap());
        }
        let mut cfg = config(4);
        assert!(lane_formats(&cfg, &flash_spec_for_tests(), &file, true, |_| None).is_none());
        assert!(lane_formats(&cfg, &nano, &file, false, |_| None).is_none());
        for (name, value) in [(PREFILL_TILE_ENV, "4096"), (PREFILL_ROWS_ENV, "auto"),
            (PREFILL_SLOT_H_ENV, "64"), (PREFILL_POOL_PIN_ENV, "1"),
            ("GAUDIUM_NEMO_PREFILL_SPLIT_MIXER", "1"), (BF16_JOIN_ENV, "1")]
        {
            assert!(lane_formats(&cfg, &nano, &file, true, |k| (name == k).then(|| value.into())).is_none());
        }
        for settings in [
            FormatSettings { draft_head: Some("0".into()), ..Default::default() },
            FormatSettings { moe_v2: Some("0".into()), ..Default::default() },
            FormatSettings { moe_v2: Some("1".into()), ..Default::default() },
        ] {
            let explicit = StageFormats::of_load(&nano, WeightPrecision::Auto, settings).unwrap();
            assert!(lane_formats(&cfg, &nano, &explicit, true, |_| None).is_none());
        }
        cfg.indexer_kv_dtype = Some(crate::verified::KvDtype::KvBf16);
        assert!(lane_formats(&cfg, &nano, &file, true, |_| None).is_none());
        cfg.indexer_kv_dtype = None;
        cfg.precision = WeightPrecision::Bf16;
        assert!(lane_formats(&cfg, &nano, &file, true, |_| None).is_none());
    }

    #[test]
    fn lane_command_fallback_restores_both_formats_and_the_command_budget() {
        let nano = nano_spec_for_tests();
        let file = (StageFormats::BF16, FormatSettings::default());
        for lanes in 2..=4 {
            let pair = lane_formats(&config(lanes), &nano, &file, true, |_| None).unwrap();
            for (offer, fits) in [(true, false), (false, true), (true, true)] {
                let (area, actual) = place(offer, lanes as usize, file.clone(), Some(pair.clone()), |f, s| {
                    if CommandArea::chosen() == Some(CommandArea::WIDE) {
                        assert_eq!((f, &s), (pair.0, &pair.1));
                        if !fits { return Err("no room".into()); }
                    }
                    Ok((f, s))
                }).unwrap();
                assert_eq!(area.wide() != 0, offer && fits);
                assert_eq!(&actual, if offer && fits { &pair } else { &file });
            }
        }
    }

    #[test]
    fn lane_command_area_preserves_tiles_and_restores_the_previous_scope() {
        for lanes in 1..=4 {
            let (area, t) = CommandArea::choose_for_lanes(true, lanes, || Ok(PrefillOptions::from_env()?.tiles)).unwrap();
            assert_eq!(area.wide(), 96 << 20);
            assert_eq!(t.wide_commands(), area.wide());
            if lanes == 1 {
                assert_eq!((t.split, t.slot_h, t.pool_pin), (MixerSplit::Loop, 64, true));
                assert_eq!(tile_policy_of(None, t), Ok(PrefillTilePolicy::Auto));
            } else {
                assert_eq!((t.split, t.slot_h, t.pool_pin), (MixerSplit::Off, 32, false));
                assert_eq!(tile_policy_of(None, t), Ok(PrefillTilePolicy::Fixed(1024)));
            }
            let (fallback, common) = CommandArea::choose_for_lanes(true, lanes, || {
                let tiles = PrefillOptions::from_env()?.tiles;
                if tiles.wide_commands() > 0 { Err("no room".into()) } else { Ok(tiles) }
            }).unwrap();
            assert_eq!(fallback.wide(), 0);
            assert_eq!(common.wide_commands(), 0);
            assert!(!CommandArea::wide_for_lanes());
            drop(fallback);
            assert_eq!(CommandArea::wide_for_lanes(), lanes > 1);
        }
        assert_eq!(CommandArea::chosen(), None);
    }
}
