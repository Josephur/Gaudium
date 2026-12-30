//! Resolve the command area of a load. Its formats are settled before: no area changes one.
use super::*;
use crate::engine::direct_owner::{nemo_area, CommandArea, NemoArea};
use crate::engine::nemochonk::cards::prefill_cache::LANE_TILES;
use crate::engine::nemochonk::cards::stage_loader::{BF16_JOIN_ENV, WIDE_TILES_MEASURED_CTX};
use crate::engine::nemochonk::spec::KvCacheFormat;
use crate::engine::shared::nic_profile::Wide;

/// Keep the profile and the planning scope alive until the last worker reports Ready.
pub(crate) struct Commands<T> {
    pub area: Option<CommandArea>,
    pub copy: Option<Wide>,
    pub plan: T,
}

// The engine sees the context per lane after the server has divided the total.
// TODO(proof #1217): neither overflow nor a total above the measured limit may enable a multi-lane plan.
fn measured_total(cfg: &Qwen3Config) -> bool {
    cfg.max_ctx.checked_mul(cfg.lanes).is_some_and(|total| total <= WIDE_TILES_MEASURED_CTX)
}

fn conflicting_tiles(get: impl Fn(&str) -> Option<String>) -> bool {
    LANE_TILES.iter().copied().chain([(PREFILL_ROWS_ENV, "1024")]).any(|(key, word)| {
        get(key).is_some_and(|s| !s.trim().is_empty() && s.trim() != word)
    })
}

pub(super) fn common_reason(cfg: &Qwen3Config) -> &'static str {
    if std::env::var_os(crate::engine::direct_owner::NEMO_WIDE).is_some() {
        "disabled by GAUDIUM_NEMO_WIDE_COMMANDS=0"
    } else if !measured_total(cfg) {
        "total context across lanes exceeds 262144"
    } else if conflicting_tiles(|key| std::env::var(key).ok()) {
        "explicit tile settings"
    } else {
        "load, profile or placement outside the wide plan"
    }
}

/// Whether several lanes may take the larger command area: a load of the formats it was measured with, FP8
/// experts and a full FP8 draft head, on that model.
// TODO(proof #1217): the answer depends on the formats of the load and never changes them.
fn lanes_measured(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, formats: &StageFormats, mtp: bool,
    get: impl Fn(&str) -> Option<String>,
) -> bool {
    use crate::engine::step_opts::DraftHead;
    use crate::decisions::KvDtype;
    if !(2..=4).contains(&cfg.lanes) || !measured_total(cfg) || !mtp || spec.mtp.is_none()
        || (spec.dim, spec.num_blocks, spec.num_moe_blocks()) != (3072, 40, 28)
        || cfg.indexer_kv_dtype == Some(KvDtype::KvBf16)
        || get(BF16_JOIN_ENV).as_deref() == Some("1")
        || conflicting_tiles(get)
    {
        return false;
    }
    let settings = FormatSettings { moe_v2: Some("1".into()), ..FormatSettings::default() };
    settings.with_draft_head(Some(DraftHead::Fp8), spec.vocab_size)
        .and_then(|s| StageFormats::resolve(spec, s.vars()))
        // (`fp8_mode` says which word asked for the experts, not what runs)
        .is_ok_and(|measured| StageFormats { fp8_mode: false, ..*formats } == measured)
}

/// Admission and launch try the same areas: the larger one where it was measured and fits, else the common one.
// TODO(proof #1217): no common-area fallback retains the wide command reservation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_commands<T>(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, cards: usize, reader: bool, mtp: bool,
    kv: KvCacheFormat, formats: &StageFormats, launch: bool,
    plan: impl Fn() -> Result<T, String>,
) -> Result<Commands<T>, String> {
    let lanes = cfg.lanes as usize;
    let measured = wide_tiles_measured(cfg, formats, kv)?
        && (lanes == 1 || lanes_measured(cfg, spec, formats, mtp, |key| {
            std::env::var_os(key).map(|s| s.to_string_lossy().into_owned())
        }));
    let choice = nemo_area(reader, cards, lanes, measured)?;
    let (available, copy) = match choice {
        NemoArea::Inherited => return Ok(Commands { area: None, copy: None, plan: plan()? }),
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
    let (area, plan) = CommandArea::choose_for_lanes(available, lanes, plan)?;
    let copy = copy.filter(|_| area.wide() > 0);
    Ok(Commands { area: Some(area), copy, plan })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::prefill_cache::MixerSplit;
    use crate::engine::step_opts::DraftHead;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};

    fn config(lanes: u64) -> Qwen3Config {
        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        cfg.precision = WeightPrecision::Auto;
        cfg.lanes = lanes;
        cfg.max_ctx = WIDE_TILES_MEASURED_CTX / lanes;
        cfg
    }

    /// The formats that were measured on several lanes, as the options name them.
    fn pair(precision: WeightPrecision, head: DraftHead) -> StageFormats {
        let spec = nano_spec_for_tests();
        let settings = FormatSettings::default().with_draft_head(Some(head), spec.vocab_size).unwrap();
        StageFormats::of_load(&spec, precision, settings).unwrap().0
    }

    #[test]
    fn several_lanes_take_the_larger_area_with_the_measured_formats_only() {
        let nano = nano_spec_for_tests();
        let pair = pair(WeightPrecision::HybridMoeFp8, DraftHead::Fp8);
        for lanes in 1..=5 {
            let mut cfg = config(lanes);
            assert_eq!(lanes_measured(&cfg, &nano, &pair, true, |_| None), (2..=4).contains(&lanes));
            assert!(wide_tiles_measured(&cfg, &pair, KvCacheFormat::Bf16).unwrap());
            assert!(!wide_tiles_measured(&cfg, &pair, KvCacheFormat::Fp8Group128F32Scale).unwrap());
            cfg.max_ctx += 1;
            assert!(!lanes_measured(&cfg, &nano, &pair, true, |_| None));
            cfg.max_ctx = u64::MAX;
            assert!(!measured_total(&cfg));
        }
        let mut cfg = config(4);
        for other in [
            StageFormats::BF16,
            super::tests::pair(WeightPrecision::HybridMoeFp8, DraftHead::Bf16),
            super::tests::pair(WeightPrecision::HybridMoeFp8, DraftHead::Fp8Groups),
            super::tests::pair(WeightPrecision::Bf16, DraftHead::Fp8),
            super::tests::pair(WeightPrecision::Fp8, DraftHead::Fp8),
        ] {
            assert!(!lanes_measured(&cfg, &nano, &other, true, |_| None), "{other:?}");
        }
        assert!(!lanes_measured(&cfg, &flash_spec_for_tests(), &pair, true, |_| None));
        assert!(!lanes_measured(&cfg, &nano, &pair, false, |_| None));
        for (name, value) in [(PREFILL_TILE_ENV, "4096"), (PREFILL_ROWS_ENV, "auto"),
            (PREFILL_SLOT_H_ENV, "64"), (PREFILL_POOL_PIN_ENV, "1"),
            ("GAUDIUM_NEMO_PREFILL_SPLIT_MIXER", "1"), (BF16_JOIN_ENV, "1")]
        {
            assert!(!lanes_measured(&cfg, &nano, &pair, true, |k| (name == k).then(|| value.into())));
        }
        cfg.indexer_kv_dtype = Some(crate::decisions::KvDtype::KvBf16);
        assert!(!lanes_measured(&cfg, &nano, &pair, true, |_| None));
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
