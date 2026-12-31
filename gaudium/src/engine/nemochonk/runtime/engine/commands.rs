//! Resolve the command area of a load. Its formats are settled before: no area changes one.
use super::*;
use crate::engine::direct_owner::{nemo_area, CommandArea, NemoArea};
use crate::engine::nemochonk::cards::prefill_cache::{ADAPTIVE_ENV, LANE_TILES, SPLIT_ENV};
use crate::engine::nemochonk::cards::stage_loader::{BF16_JOIN_ENV, WIDE_TILES_MEASURED_CTX};
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
use crate::engine::shared::nic_profile::Wide;

/// Keep the profile and the planning scope alive until the last worker reports Ready.
pub(crate) struct Commands<T> {
    pub area: Option<CommandArea>,
    pub copy: Option<Wide>,
    pub preserve_sram_b: bool,
    pub plan: T,
}

// The engine sees the context per lane after the server has divided the total.
// TODO(proof #1217): neither overflow nor a per-slot or total context above the measured limit may enable a multi-lane plan.
fn measured_total(cfg: &Qwen3Config, cards: usize) -> bool {
    let limit = WIDE_TILES_MEASURED_CTX.saturating_mul((cards.max(1)) as u64);
    cfg.max_ctx <= WIDE_TILES_MEASURED_CTX
        && cfg.max_ctx.checked_mul(cfg.lanes).is_some_and(|total| total <= limit)
}

fn conflicting_tiles(cards: usize, get: impl Fn(&str) -> Option<String>) -> bool {
    LANE_TILES
        .iter()
        .copied()
        .chain([(PREFILL_ROWS_ENV, "1024")])
        .chain((cards > 1).then_some((ADAPTIVE_ENV, "0")))
        .any(|(key, word)| get(key).is_some_and(|s| !s.trim().is_empty() && s.trim() != word))
}

fn conflicting_single_4card_tiles(get: impl Fn(&str) -> Option<String>) -> bool {
    let non_empty_ne = |key: &str, allowed: &[&str]| {
        get(key).is_some_and(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty() && !allowed.iter().any(|w| trimmed.eq_ignore_ascii_case(w))
        })
    };
    non_empty_ne(PREFILL_TILE_ENV, &[])
        || non_empty_ne(PREFILL_ROWS_ENV, &[])
        || non_empty_ne(PREFILL_SLOT_H_ENV, &[])
        || non_empty_ne(PREFILL_POOL_PIN_ENV, &[])
        || non_empty_ne(SPLIT_ENV, &[])
        || non_empty_ne(ADAPTIVE_ENV, &["0"])
        || non_empty_ne(PREFILL_BUCKETS_ENV, &["0", "false"])
        || non_empty_ne(MASK_TAIL_ENV, &["0", "false"])
}

fn flash_single_ctx_measured(cfg: &Qwen3Config) -> bool {
    cfg.lanes == 1 && cfg.max_ctx <= WIDE_TILES_MEASURED_CTX.saturating_mul(4)
}

pub(super) fn common_reason(cfg: &Qwen3Config, cards: usize) -> &'static str {
    let ctx_ok = if cards == 4 && cfg.lanes == 1 {
        flash_single_ctx_measured(cfg)
    } else {
        measured_total(cfg, cards)
    };
    if std::env::var_os(crate::engine::direct_owner::NEMO_WIDE).is_some() {
        "disabled by GAUDIUM_NEMO_WIDE_COMMANDS=0"
    } else if !ctx_ok {
        if cards <= 1 {
            "total context across lanes exceeds 262144"
        } else if cfg.lanes == 1 && cards == 4 {
            "per-slot context exceeds 1048576"
        } else if cfg.max_ctx > WIDE_TILES_MEASURED_CTX {
            "per-slot context exceeds 262144"
        } else {
            "total context across lanes exceeds 262144 per card"
        }
    } else if (cfg.lanes == 1 && cards == 4 && conflicting_single_4card_tiles(|key| std::env::var(key).ok()))
        || (cfg.lanes > 1 && conflicting_tiles(cards, |key| std::env::var(key).ok()))
    {
        "explicit tile settings"
    } else {
        "load, profile or placement outside the wide plan"
    }
}

/// Shared four-card Flash geometry, static V2 FP8 hybrid route, MTP full-FP8 draft head, BF16 KV,
/// and FP8 trunk+MTP indexer check used by both multi-lane (`#1519`) and single-lane (`#1245`)
/// wide command-area admission. Never alters any format.
fn flash_formats_measured(
    cfg: &Qwen3Config,
    spec: &NemoChonkSpec,
    formats: &StageFormats,
    mtp: bool,
    kv: KvCacheFormat,
    indexer: Option<IndexerCacheFormat>,
    get: &impl Fn(&str) -> Option<String>,
) -> Result<bool, String> {
    if kv != KvCacheFormat::Bf16
        || !mtp
        || spec.mtp.is_none()
        || cfg.prompt_store.is_some()
        || scheduler_switch(
            PREFIX_CHECKPOINTS_ENV,
            get(PREFIX_CHECKPOINTS_ENV).as_deref().map(std::ffi::OsStr::new),
        )?
        || get(BF16_JOIN_ENV).as_deref() == Some("1")
        || !formats.flash_v2_hybrid_measured(spec, true)
    {
        return Ok(false);
    }
    let state = spec
        .default_state_opts(cfg.max_ctx, cfg.lanes)
        .with_cache_formats(Some(kv), indexer);
    Ok([state.indexer_format, state.mtp_indexer_format] == [IndexerCacheFormat::Fp8Group128; 2])
}

/// Whether one lane on `cards` cards may take the larger command area and co-resident wide tiles:
/// one-card loads under [`wide_tiles_measured`], or four-card Flash up to `1,048,576` context
/// under [`flash_formats_measured`] with no explicit tile overrides.
// TODO(proof #1217): single-lane command-area eligibility never alters any format, leaves
// one-card Nano unchanged, and admits four cards only on measured Flash settings.
#[allow(clippy::too_many_arguments)]
fn single_lane_measured(
    cfg: &Qwen3Config,
    spec: &NemoChonkSpec,
    cards: usize,
    formats: &StageFormats,
    mtp: bool,
    kv: KvCacheFormat,
    indexer: Option<IndexerCacheFormat>,
    get: impl Fn(&str) -> Option<String>,
) -> Result<bool, String> {
    if cfg.lanes != 1 {
        return Ok(false);
    }
    match cards {
        1 => wide_tiles_measured(cfg, formats, kv),
        4 => Ok(flash_single_ctx_measured(cfg)
            && !conflicting_single_4card_tiles(&get)
            && flash_formats_measured(cfg, spec, formats, mtp, kv, indexer, &get)?),
        _ => Ok(false),
    }
}

/// Whether several lanes may take the larger command area: a load of the formats it was measured with, FP8
/// experts, a full FP8 draft head, and FP8 trunk and MTP indexers, on one-card Nano (`2..=4` lanes) or
/// four-card Flash (`>= 2` lanes without a hardcoded slot cap).
// The answer depends on the formats of the load and never changes them.
fn lanes_measured(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, cards: usize, formats: &StageFormats, mtp: bool,
    indexer: Option<IndexerCacheFormat>,
    get: impl Fn(&str) -> Option<String>,
) -> bool {
    use crate::engine::step_opts::DraftHead;
    if !measured_total(cfg, cards) || conflicting_tiles(cards, &get) {
        return false;
    }
    match cards {
        1 => {
            if !(2..=4).contains(&cfg.lanes)
                || (spec.dim, spec.num_blocks, spec.num_moe_blocks()) != (3072, 40, 28)
                || !mtp
                || spec.mtp.is_none()
                || get(BF16_JOIN_ENV).as_deref() == Some("1")
            {
                return false;
            }
            let state = spec
                .default_state_opts(cfg.max_ctx, cfg.lanes)
                .with_cache_formats(None, indexer);
            if [state.indexer_format, state.mtp_indexer_format]
                != [IndexerCacheFormat::Fp8Group128; 2]
            {
                return false;
            }
            let settings = FormatSettings { moe_v2: Some("1".into()), ..FormatSettings::default() };
            settings.with_draft_head(Some(DraftHead::Fp8), spec.vocab_size)
                .and_then(|s| StageFormats::resolve(spec, s.vars()))
                // (`fp8_mode` says which word asked for the experts, not what runs)
                .is_ok_and(|measured| StageFormats { fp8_mode: false, ..*formats } == measured)
        }
        4 => cfg.lanes >= 2
            && flash_formats_measured(cfg, spec, formats, mtp, KvCacheFormat::Bf16, indexer, &get)
                .unwrap_or(false),
        _ => false,
    }
}

/// Admission and launch try the same areas: the larger one where it was measured and fits, else the common one.
// TODO(proof #1217): no common-area fallback retains the wide command reservation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_commands<T>(
    cfg: &Qwen3Config, spec: &NemoChonkSpec, cards: usize, reader: bool, mtp: bool,
    kv: KvCacheFormat, indexer: Option<IndexerCacheFormat>, formats: &StageFormats, launch: bool,
    plan: impl Fn() -> Result<T, String>,
) -> Result<Commands<T>, String> {
    let lanes = cfg.lanes as usize;
    let get = |key: &str| std::env::var_os(key).map(|s| s.to_string_lossy().into_owned());
    let measured = if lanes == 1 {
        single_lane_measured(cfg, spec, cards, formats, mtp, kv, indexer, get)?
    } else {
        wide_tiles_measured(cfg, formats, kv)?
            && lanes_measured(cfg, spec, cards, formats, mtp, indexer, get)
    };
    let choice = nemo_area(reader, cards, lanes, measured)?;
    plan_commands_with_choice(choice, lanes, launch, Wide::of_reports, plan)
}

fn plan_commands_with_choice<T, E: std::fmt::Display>(
    choice: NemoArea,
    lanes: usize,
    launch: bool,
    make_wide: impl FnOnce(&Path) -> std::result::Result<Wide, E>,
    plan: impl Fn() -> Result<T, String>,
) -> Result<Commands<T>, String> {
    let (available, copy, sram_b) = match choice {
        NemoArea::Inherited => {
            return Ok(Commands { area: None, copy: None, preserve_sram_b: false, plan: plan()? });
        }
        NemoArea::InheritedSramB => {
            return Ok(Commands { area: None, copy: None, preserve_sram_b: true, plan: plan()? });
        }
        NemoArea::Common => (false, None, false),
        NemoArea::Offered { sram_b, .. } if !launch && lanes == 1 => (true, None, sram_b),
        NemoArea::Offered { root, sram_b } => match make_wide(&root) {
            Ok(copy) => (true, Some(copy), sram_b),
            Err(e) => {
                eprintln!("[gaudium] common command area: no copy of {} with more room for commands ({e})", root.display());
                (false, None, sram_b)
            }
        },
    };
    let (area, plan) = CommandArea::choose_for_lanes(available, lanes, plan)?;
    let copy = copy.filter(|_| area.wide() > 0);
    let preserve_sram_b = sram_b && copy.is_none();
    Ok(Commands { area: Some(area), copy, preserve_sram_b, plan })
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
            assert_eq!(lanes_measured(&cfg, &nano, 1, &pair, true, None, |_| None), (2..=4).contains(&lanes));
            assert!(wide_tiles_measured(&cfg, &pair, KvCacheFormat::Bf16).unwrap());
            assert!(!wide_tiles_measured(&cfg, &pair, KvCacheFormat::Fp8Group128F32Scale).unwrap());
            cfg.max_ctx += 1;
            assert!(!lanes_measured(&cfg, &nano, 1, &pair, true, None, |_| None));
            cfg.max_ctx = u64::MAX;
            assert!(!measured_total(&cfg, 1));
            assert!(!measured_total(&cfg, 4));
        }
        let cfg = config(4);
        for other in [
            StageFormats::BF16,
            super::tests::pair(WeightPrecision::HybridMoeFp8, DraftHead::Bf16),
            super::tests::pair(WeightPrecision::HybridMoeFp8, DraftHead::Fp8Groups),
            super::tests::pair(WeightPrecision::Bf16, DraftHead::Fp8),
            super::tests::pair(WeightPrecision::Fp8, DraftHead::Fp8),
        ] {
            assert!(!lanes_measured(&cfg, &nano, 1, &other, true, None, |_| None), "{other:?}");
        }
        assert!(!lanes_measured(&cfg, &flash_spec_for_tests(), 1, &pair, true, None, |_| None));
        assert!(!lanes_measured(&cfg, &nano, 1, &pair, false, None, |_| None));
        for (name, value) in [(PREFILL_TILE_ENV, "4096"), (PREFILL_ROWS_ENV, "auto"),
            (PREFILL_SLOT_H_ENV, "64"), (PREFILL_POOL_PIN_ENV, "1"),
            ("GAUDIUM_NEMO_PREFILL_SPLIT_MIXER", "1"), (BF16_JOIN_ENV, "1")]
        {
            assert!(!lanes_measured(&cfg, &nano, 1, &pair, true, None, |k| (name == k).then(|| value.into())));
        }
        assert!(!lanes_measured(&cfg, &nano, 1, &pair, true, Some(IndexerCacheFormat::Bf16), |_| None));

        // Four-card Flash admits any lanes >= 2 within 262,144 context per slot and 1,048,576 total context.
        let flash = flash_spec_for_tests();
        let flash_settings = FormatSettings::default().with_draft_head(Some(DraftHead::Fp8), flash.vocab_size).unwrap();
        let flash_pair = StageFormats::of_load(&flash, WeightPrecision::HybridMoeFp8, flash_settings).unwrap().0;
        for bad_cards in [2usize, 3, 8] {
            let mut fcfg = Qwen3Config::new("model".into(), "kernels".into());
            fcfg.precision = WeightPrecision::HybridMoeFp8;
            fcfg.lanes = 8;
            fcfg.max_ctx = 16_384;
            assert!(!lanes_measured(&fcfg, &flash, bad_cards, &flash_pair, true, None, |_| None), "cards={bad_cards}");
        }
        let mut nano4 = Qwen3Config::new("model".into(), "kernels".into());
        nano4.precision = WeightPrecision::HybridMoeFp8;
        nano4.lanes = 8;
        nano4.max_ctx = 16_384;
        assert!(!lanes_measured(&nano4, &nano, 4, &pair, true, None, |_| None), "4-card Nano is unmeasured");

        // Adaptive multi-card prefill tile (512-row short tiles) stays on the common area until separately qualified.
        let mut fcfg_adapt = Qwen3Config::new("model".into(), "kernels".into());
        fcfg_adapt.precision = WeightPrecision::HybridMoeFp8;
        fcfg_adapt.lanes = 16;
        fcfg_adapt.max_ctx = 16_384;
        assert!(conflicting_tiles(4, |k| (k == ADAPTIVE_ENV).then(|| "1".into())));
        assert!(!conflicting_tiles(4, |k| (k == ADAPTIVE_ENV).then(|| "0".into())));
        assert!(!lanes_measured(&fcfg_adapt, &flash, 4, &flash_pair, true, None, |k| (k == ADAPTIVE_ENV).then(|| "1".into())));
        assert!(lanes_measured(&fcfg_adapt, &flash, 4, &flash_pair, true, None, |k| (k == ADAPTIVE_ENV).then(|| "0".into())));

        // Checkpoint defaults with BF16 trunk or BF16 MTP indexers (without explicit override) stay on the common area
        // and preserve their selected BF16 indexer formats untouched.
        let mut flash_bf16_trunk_idx = flash.clone();
        flash_bf16_trunk_idx.dsa.fp8_indexer = false;
        assert!(!lanes_measured(&fcfg_adapt, &flash_bf16_trunk_idx, 4, &flash_pair, true, None, |_| None));
        let trunk_state = flash_bf16_trunk_idx.default_state_opts(16_384, 16).with_cache_formats(None, None);
        assert_eq!((trunk_state.indexer_format, trunk_state.mtp_indexer_format), (IndexerCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128));

        let mut flash_bf16_mtp_idx = flash.clone();
        flash_bf16_mtp_idx.mtp.as_mut().unwrap().dsa.fp8_indexer = false;
        assert!(!lanes_measured(&fcfg_adapt, &flash_bf16_mtp_idx, 4, &flash_pair, true, None, |_| None));
        let mtp_state = flash_bf16_mtp_idx.default_state_opts(16_384, 16).with_cache_formats(None, None);
        assert_eq!((mtp_state.indexer_format, mtp_state.mtp_indexer_format), (IndexerCacheFormat::Fp8Group128, IndexerCacheFormat::Bf16));
        assert!(!lanes_measured(&fcfg_adapt, &flash, 4, &flash_pair, true, Some(IndexerCacheFormat::Bf16), |_| None));

        for lanes in [2u64, 3] {
            let mut fcfg = Qwen3Config::new("model".into(), "kernels".into());
            fcfg.precision = WeightPrecision::HybridMoeFp8;
            fcfg.lanes = lanes;
            fcfg.max_ctx = WIDE_TILES_MEASURED_CTX;
            assert!(lanes_measured(&fcfg, &flash, 4, &flash_pair, true, None, |_| None), "lanes={lanes} at 262K/slot");
            assert!(wide_tiles_measured(&fcfg, &flash_pair, KvCacheFormat::Bf16).unwrap());
            fcfg.max_ctx = (4 * WIDE_TILES_MEASURED_CTX) / lanes;
            assert!(!lanes_measured(&fcfg, &flash, 4, &flash_pair, true, None, |_| None), "lanes={lanes} over 262K/slot");
            assert!(!wide_tiles_measured(&fcfg, &flash_pair, KvCacheFormat::Bf16).unwrap());
        }
        for lanes in [1u64, 4, 5, 8, 16, 32] {
            let mut fcfg = Qwen3Config::new("model".into(), "kernels".into());
            fcfg.precision = WeightPrecision::HybridMoeFp8;
            fcfg.lanes = lanes;
            fcfg.max_ctx = (4 * WIDE_TILES_MEASURED_CTX) / lanes;
            assert_eq!(lanes_measured(&fcfg, &flash, 4, &flash_pair, true, None, |_| None), lanes >= 4, "lanes={lanes}");
            if lanes >= 4 {
                assert!(wide_tiles_measured(&fcfg, &flash_pair, KvCacheFormat::Bf16).unwrap(), "lanes={lanes}");
            }
            fcfg.max_ctx += 1;
            assert!(!lanes_measured(&fcfg, &flash, 4, &flash_pair, true, None, |_| None), "lanes={lanes} over limit");
        }
    }

    #[test]
    fn four_card_flash_fits_wide_command_area_across_full_context_splits() {
        use crate::engine::nemochonk::cards::{
            placement::{plan_direct, CardBudget, SpecPlacementOpts},
            prefill_cache::{pool_pages, TileOptions},
        };
        let flash = flash_spec_for_tests();
        let settings = FormatSettings::default().with_draft_head(Some(DraftHead::Fp8), flash.vocab_size).unwrap();
        let formats = StageFormats::of_load(&flash, WeightPrecision::HybridMoeFp8, settings).unwrap().0;
        let cards: Vec<_> = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0")
            .unwrap()
            .into_iter()
            .map(CardBudget::test_hl225)
            .collect();
        let wide = TileOptions { pool_pages: pool_pages(CommandArea::WIDE), ..TileOptions::default() };
        for (lanes, per_slot) in [(2u64, 262_144u64), (4, 262_144), (8, 131_072), (16, 65_536), (16, 16_384)] {
            let opts = SpecPlacementOpts {
                state: flash.default_state_opts(per_slot, lanes),
                max_step_rows: 16,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            };
            let plan = plan_direct(&flash, opts, cards.clone(), None, 0, &formats, wide).unwrap();
            assert_eq!(plan.stages.len(), 4);
            assert!(plan.stages.iter().all(|s| s.fits()), "lanes={lanes} per_slot={per_slot}");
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

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn live_probed_budgets_clamp_to_minimum_while_explicit_offline_budgets_stay_intact() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, SCAL_OVERHEAD};
        use crate::engine::direct_owner::WIDE_PATCH;
        use crate::engine::nemochonk::cards::placement::{plan_direct, CardBudget, SpecPlacementOpts};
        use crate::engine::nemochonk::spec::tests::{make_index_json, FLASH_PARAMS};
        use crate::engine::shared::spec::{SpecConfig, SpecMethod};
        use g2cf_exec::firmware::MmeImage;
        use std::cell::Cell;

        let flash = flash_spec_for_tests();
        let settings = FormatSettings::default().with_draft_head(Some(DraftHead::Fp8), flash.vocab_size).unwrap();
        let formats = StageFormats::of_load(&flash, WeightPrecision::HybridMoeFp8, settings).unwrap().0;
        let pcis = "01:00.0,02:00.0,03:00.0,04:00.0";
        let pci_addrs = parse_pci_list(pcis).unwrap();
        let full_cards: Vec<_> = pci_addrs.iter().cloned().map(CardBudget::test_hl225).collect();
        let drafter = DrafterKind::BuiltInMtp {
            depth: crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH,
        };
        let transport = TransportConfig::default();

        // Find the exact minimax uniform per-card HBM threshold for the 16-lane common (128 MiB)
        // plan (accounting for stage boundary recutting under tight HBM).
        let fits_common = |usable: u64| {
            let uniform: Vec<CardBudget> = full_cards
                .iter()
                .map(|b| CardBudget { usable_hbm_bytes: usable, ..b.clone() })
                .collect();
            plan_with_readers(
                &flash, pcis, 16_384, 16, 1024, 32, None, drafter, true,
                Some(KvCacheFormat::Bf16), None, &transport, Some(uniform), None, &formats,
            )
            .is_ok()
        };
        let (mut lo, mut hi) = (0u64, full_cards[0].usable_hbm_bytes / 4096);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if fits_common(mid * 4096) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let common_min = hi * 4096;
        let dram_of = |usable: u64| usable + SCAL_OVERHEAD;
        let fixture_of = |usables: [u64; 4]| {
            TestFixture::from_cards(
                &[
                    ("01:00.0", 0, Some(dram_of(usables[0]))),
                    ("02:00.0", 1, Some(dram_of(usables[1]))),
                    ("03:00.0", 2, Some(dram_of(usables[2]))),
                    ("04:00.0", 3, Some(dram_of(usables[3]))),
                ],
                Ok(None),
            )
        };

        let dir = std::env::temp_dir().join(format!("gaudium-flash-unequal-{}", std::process::id()));
        let sram_b_profile = dir.join("sram-b");
        std::fs::create_dir_all(sram_b_profile.join("images")).unwrap();
        std::fs::write(sram_b_profile.join("config.json"), "{}").unwrap();
        std::fs::write(sram_b_profile.join("images/eng_g2cf_mme.bin"), "sram-b-stub").unwrap();
        std::fs::write(dir.join("params.json"), FLASH_PARAMS).unwrap();
        std::fs::write(
            dir.join("consolidated.safetensors.index.json"),
            make_index_json(&flash.all_tensors(), None),
        )
        .unwrap();
        let mut cfg = Qwen3Config::new(dir.clone(), "kernels".into());
        cfg.cards = Some(pcis.into());
        cfg.precision = WeightPrecision::HybridMoeFp8;
        cfg.step.draft_head = Some(DraftHead::Fp8);
        cfg.lanes = 16;
        cfg.max_ctx = 16_384;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::Mtp { tree: None, reference: Vec::new(), draft_vocab: 0 },
            draft_k: vec![],
        });

        // 1. Offline explicit unequal budgets (`Some(b)`): preserved untouched where ONLY the
        // unequal vector fits (rank 2 is 2 GiB below `common_min`, compensated by +8 GiB on the
        // other three cards), while live probed DRAM (`budgets = None`) clamps to `dram_min` and
        // refuses cleanly when neither wide nor common fits `dram_min` (#1610).
        let below_uniform = common_min - (2 << 30);
        let generous = common_min + (8 << 30);
        let unequal_offline: Vec<CardBudget> = full_cards
            .iter()
            .enumerate()
            .map(|(i, b)| CardBudget {
                usable_hbm_bytes: if i == 2 { below_uniform } else { generous },
                ..b.clone()
            })
            .collect();
        let offline_placed = place_load(&cfg, None, "flash", false, Some(unequal_offline)).unwrap();
        assert_eq!(
            offline_placed.per_card_usable(),
            vec![generous, generous, below_uniform, generous],
            "explicit offline per-card budgets must be preserved untouched"
        );
        assert!(offline_placed.plan.placement.stages.iter().all(|s| s.fits()));

        with_test_probes(fixture_of([generous, generous, below_uniform, generous]), || {
            assert!(
                place_load(&cfg, None, "flash", false, None).is_err(),
                "live probed unequal DRAM below common_min must refuse cleanly before opening any device"
            );
            let offered = Cell::new(0usize);
            let err = plan_commands_with_choice(
                NemoArea::Offered { root: sram_b_profile.clone(), sram_b: true },
                16,
                true,
                |root| {
                    offered.set(offered.get() + 1);
                    Wide::plain(&root.join("images"), g2cf_exec::runtime::dag_override(MmeImage::SramB, true))
                },
                || {
                    plan_with_readers(
                        &flash, pcis, 16_384, 16, 1024, 32, None, drafter, true,
                        Some(KvCacheFormat::Bf16), None, &transport, None, None, &formats,
                    )
                },
            );
            assert!(err.is_err() && offered.get() == 1);
            assert_eq!(CommandArea::chosen(), None);
        });

        // 2. Live probed common-only fit (`budgets = None`) with a real `NemoArea::Offered` SramB
        // wide profile: wide (+96 MiB/card) is offered and staged, fails the uniform `common_min`,
        // drops the wide copy, falls back to common (`area.wide() == 0`, `preserve_sram_b == true`),
        // and matches `live_worker::spawn_with_readers` (`dram_min`) stage cuts byte-for-byte (#1610).
        let roomy = common_min + (4 << 30);
        with_test_probes(fixture_of([roomy, roomy, common_min, roomy]), || {
            let offered = Cell::new(0usize);
            let mut staged_copy_path = None;
            let cmds = plan_commands_with_choice(
                NemoArea::Offered { root: sram_b_profile.clone(), sram_b: true },
                16,
                true,
                |root| {
                    offered.set(offered.get() + 1);
                    let c = Wide::plain(&root.join("images"), g2cf_exec::runtime::dag_override(MmeImage::SramB, true))?;
                    staged_copy_path = Some(c.root().to_path_buf());
                    Ok::<_, Box<dyn std::error::Error>>(c)
                },
                || {
                    plan_with_readers(
                        &flash, pcis, 16_384, 16, 1024, 32, None, drafter, true,
                        Some(KvCacheFormat::Bf16), None, &transport, None, None, &formats,
                    )
                },
            )
            .unwrap();
            assert_eq!(offered.get(), 1, "wide profile must actually be offered and tried first");
            assert_eq!(cmds.area.as_ref().unwrap().wide(), 0, "must fall back to common 128 MiB area");
            assert!(cmds.copy.is_none(), "temporary wide profile copy must be dropped on fallback");
            assert!(!staged_copy_path.unwrap().exists(), "dropped wide copy directory must be cleaned up");
            assert!(cmds.preserve_sram_b, "common fallback on offered SramB must preserve inherited SramB");

            let worker_budgets: Vec<CardBudget> = pci_addrs
                .iter()
                .cloned()
                .map(|pci| CardBudget::from_dram_bytes(pci, dram_of(common_min), false))
                .collect();
            let worker_plan = plan_direct(
                &flash,
                SpecPlacementOpts {
                    state: flash.default_state_opts(16_384, 16).with_cache_formats(Some(KvCacheFormat::Bf16), None),
                    max_step_rows: cmds.plan.placement.stages[0].step_rows.max(4),
                    tile_rows: 1024,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: crate::engine::nemochonk::cards::direct_stage::border_buffers_from_env().unwrap(),
                },
                worker_budgets,
                None,
                0,
                &formats,
                PrefillOptions::from_env().unwrap().tiles,
            )
            .unwrap();
            let cuts = |p: &crate::engine::nemochonk::cards::placement::PlacementPlan| {
                p.stages
                    .iter()
                    .map(|s| (s.block_start, s.block_end, s.total_hbm_bytes, s.usable_hbm_bytes))
                    .collect::<Vec<_>>()
            };
            assert_eq!(cuts(&cmds.plan.placement), cuts(&worker_plan), "admission and worker stage cuts must match");
        });

        // 3. Live probed wide fit (`budgets = None`) once the tightest card holds `common_min + 96 MiB`:
        // retains `area.wide() == 96 MiB`, keeps the SramB `config-wide.json` copy alive, and matches worker cuts.
        let wide_min = common_min + CommandArea::WIDE;
        with_test_probes(fixture_of([roomy, roomy, wide_min, roomy]), || {
            let sram_b_wide_patch = g2cf_exec::runtime::dag_override(MmeImage::SramB, true);
            let cmds = plan_commands_with_choice(
                NemoArea::Offered { root: sram_b_profile.clone(), sram_b: true },
                16,
                true,
                |root| Wide::plain(&root.join("images"), sram_b_wide_patch),
                || {
                    plan_with_readers(
                        &flash, pcis, 16_384, 16, 1024, 32, None, drafter, true,
                        Some(KvCacheFormat::Bf16), None, &transport, None, None, &formats,
                    )
                },
            )
            .unwrap();
            assert_eq!(cmds.area.as_ref().unwrap().wide(), CommandArea::WIDE);
            assert!(!cmds.preserve_sram_b);
            let copy = cmds.copy.as_ref().expect("wide copy must stay alive when wide plan fits");
            assert_eq!(std::fs::read(copy.root().join(WIDE_PATCH)).unwrap(), sram_b_wide_patch);
            assert!(cmds.plan.placement.stages.iter().all(|s| s.usable_hbm_bytes == wide_min && s.fits()));
        });

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(CommandArea::chosen(), None);
    }

    #[test]
    fn four_card_flash_single_lane_gates_wide_tiles_strictly_to_measured_envelope() {
        let nano = nano_spec_for_tests();
        let flash = flash_spec_for_tests();
        let flash_fp8_head = StageFormats::of_load(
            &flash,
            WeightPrecision::HybridMoeFp8,
            FormatSettings::default()
                .with_draft_head(Some(DraftHead::Fp8), flash.vocab_size)
                .unwrap(),
        )
        .unwrap()
        .0;
        let flash_plain_head =
            StageFormats::of_load(&flash, WeightPrecision::HybridMoeFp8, FormatSettings::default())
                .unwrap()
                .0;
        let flash_groups_head = StageFormats::of_load(
            &flash,
            WeightPrecision::HybridMoeFp8,
            FormatSettings::default()
                .with_draft_head(Some(DraftHead::Fp8Groups), flash.vocab_size)
                .unwrap(),
        )
        .unwrap()
        .0;
        let flash_routed = StageFormats::resolve(
            &flash,
            crate::engine::nemochonk::cards::stage_loader::FormatVars {
                moe_v2: Some("1"),
                v2_compact: Some("1"),
                draft_head: Some("full-fp8"),
                ..Default::default()
            },
        )
        .unwrap();

        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        cfg.precision = WeightPrecision::HybridMoeFp8;
        cfg.lanes = 1;
        cfg.max_ctx = WIDE_TILES_MEASURED_CTX;

        // Eligible: 4-card Flash from 8,192 through 1,048,576 context with MTP + full FP8 draft head.
        for ctx in [8_192u64, WIDE_TILES_MEASURED_CTX, 524_288, 1_048_576] {
            let mut c = cfg.clone();
            c.max_ctx = ctx;
            assert!(
                single_lane_measured(&c, &flash, 4, &flash_fp8_head, true, KvCacheFormat::Bf16, None, |_| None)
                    .unwrap(),
                "ctx={ctx}"
            );
        }

        // Ineligible: !mtp (untested without MTP + full FP8 draft head), BF16/groups draft head,
        // routed compact MME, FP8 KV, non-Flash geometry, bad card counts, ctx > 1,048,576, and indexers.
        assert!(
            !single_lane_measured(&cfg, &flash, 4, &flash_fp8_head, false, KvCacheFormat::Bf16, None, |_| None)
                .unwrap(),
            "!mtp on 4-card Flash must stay on common area"
        );
        assert!(
            !single_lane_measured(&cfg, &flash, 4, &flash_plain_head, true, KvCacheFormat::Bf16, None, |_| None)
                .unwrap(),
            "MTP active with BF16 draft head must stay on common area"
        );
        assert!(
            !single_lane_measured(&cfg, &flash, 4, &flash_plain_head, false, KvCacheFormat::Bf16, None, |_| None)
                .unwrap()
        );
        for bad_fmt in [&StageFormats::BF16, &flash_groups_head, &flash_routed] {
            assert!(
                !single_lane_measured(&cfg, &flash, 4, bad_fmt, true, KvCacheFormat::Bf16, None, |_| None)
                    .unwrap()
            );
        }
        assert!(
            !single_lane_measured(
                &cfg,
                &flash,
                4,
                &flash_fp8_head,
                true,
                KvCacheFormat::Fp8Group128F32Scale,
                None,
                |_| None
            )
            .unwrap()
        );
        let nano_pair = pair(WeightPrecision::HybridMoeFp8, DraftHead::Fp8);
        assert!(
            single_lane_measured(&cfg, &nano, 1, &nano_pair, true, KvCacheFormat::Bf16, None, |_| None)
                .unwrap(),
            "1-card Nano single-lane stays eligible"
        );
        assert!(
            !single_lane_measured(&cfg, &nano, 4, &nano_pair, true, KvCacheFormat::Bf16, None, |_| None)
                .unwrap(),
            "4-card Nano single-lane stays on common area"
        );
        for bad_cards in [2usize, 3, 8] {
            assert!(
                !single_lane_measured(
                    &cfg,
                    &flash,
                    bad_cards,
                    &flash_fp8_head,
                    true,
                    KvCacheFormat::Bf16,
                    None,
                    |_| None
                )
                .unwrap()
            );
        }

        let mut nano_1m = cfg.clone();
        nano_1m.max_ctx = 1_048_576;
        assert!(
            !single_lane_measured(&nano_1m, &nano, 1, &nano_pair, true, KvCacheFormat::Bf16, None, |_| None)
                .unwrap(),
            "1-card Nano > 262,144 stays unchanged on common area"
        );
        let mut cfg_over = cfg.clone();
        cfg_over.max_ctx = 1_048_576 + 1;
        assert!(
            !single_lane_measured(
                &cfg_over,
                &flash,
                4,
                &flash_fp8_head,
                true,
                KvCacheFormat::Bf16,
                None,
                |_| None
            )
            .unwrap()
        );

        // BF16 trunk or MTP indexer (checkpoint default or explicit) stays on common area.
        assert!(
            !single_lane_measured(
                &cfg,
                &flash,
                4,
                &flash_fp8_head,
                true,
                KvCacheFormat::Bf16,
                Some(IndexerCacheFormat::Bf16),
                |_| None
            )
            .unwrap()
        );
        let mut flash_bf16_trunk = flash.clone();
        flash_bf16_trunk.dsa.fp8_indexer = false;
        assert!(
            !single_lane_measured(
                &cfg,
                &flash_bf16_trunk,
                4,
                &flash_fp8_head,
                true,
                KvCacheFormat::Bf16,
                None,
                |_| None
            )
            .unwrap()
        );
        let mut flash_bf16_mtp = flash.clone();
        flash_bf16_mtp.mtp.as_mut().unwrap().dsa.fp8_indexer = false;
        assert!(
            !single_lane_measured(
                &cfg,
                &flash_bf16_mtp,
                4,
                &flash_fp8_head,
                true,
                KvCacheFormat::Bf16,
                None,
                |_| None
            )
            .unwrap()
        );

        // Conflicting tile / tail / checkpoint overrides keep the common area.
        for (key, val) in [
            (PREFILL_TILE_ENV, "1024"),
            (PREFILL_TILE_ENV, "2048"),
            (PREFILL_TILE_ENV, "4096"),
            (PREFILL_TILE_ENV, "8192"),
            (PREFILL_TILE_ENV, "auto"),
            (PREFILL_ROWS_ENV, "2048"),
            (PREFILL_SLOT_H_ENV, "32"),
            (PREFILL_SLOT_H_ENV, "64"),
            (PREFILL_POOL_PIN_ENV, "0"),
            (PREFILL_POOL_PIN_ENV, "1"),
            (SPLIT_ENV, "0"),
            (SPLIT_ENV, "1"),
            (ADAPTIVE_ENV, "1"),
            (PREFILL_BUCKETS_ENV, "1"),
            (MASK_TAIL_ENV, "1"),
            (PREFIX_CHECKPOINTS_ENV, "1"),
            (BF16_JOIN_ENV, "1"),
        ] {
            assert!(
                !single_lane_measured(&cfg, &flash, 4, &flash_fp8_head, true, KvCacheFormat::Bf16, None, |k| {
                    (k == key).then(|| val.into())
                })
                .unwrap(),
                "{key}={val} must keep common area"
            );
        }
        // Explicit "0" on off-by-default switches matches the tested default settings.
        for (key, val) in [
            (ADAPTIVE_ENV, "0"),
            (PREFILL_BUCKETS_ENV, "0"),
            (MASK_TAIL_ENV, "0"),
        ] {
            assert!(
                single_lane_measured(&cfg, &flash, 4, &flash_fp8_head, true, KvCacheFormat::Bf16, None, |k| {
                    (k == key).then(|| val.into())
                })
                .unwrap(),
                "{key}={val} matches tested default"
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn four_card_flash_single_lane_plans_co_resident_4096_and_1024_with_worker_cut_parity_and_3tier_fallback() {
        use crate::engine::nemochonk::cards::{
            placement::{plan_direct, CardBudget, SpecPlacementOpts},
            prefill_cache::pool_pages,
        };

        let flash = flash_spec_for_tests();
        let settings = FormatSettings::default()
            .with_draft_head(Some(DraftHead::Fp8), flash.vocab_size)
            .unwrap();
        let formats = StageFormats::of_load(&flash, WeightPrecision::HybridMoeFp8, settings)
            .unwrap()
            .0;
        let pcis = "01:00.0,02:00.0,03:00.0,04:00.0";
        let pci_addrs = parse_pci_list(pcis).unwrap();
        let full_cards: Vec<_> = pci_addrs
            .iter()
            .cloned()
            .map(CardBudget::test_hl225)
            .collect();
        let drafter = DrafterKind::BuiltInMtp {
            depth: crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH,
        };
        let transport = TransportConfig::default();
        let dir = std::env::temp_dir().join(format!("gaudium-flash-1245-{}", std::process::id()));
        let sram_b_profile = dir.join("sram-b");
        std::fs::create_dir_all(sram_b_profile.join("images")).unwrap();
        std::fs::write(sram_b_profile.join("config.json"), "{}").unwrap();
        std::fs::write(sram_b_profile.join("images/eng_g2cf_mme.bin"), "sram-b-stub").unwrap();
        let sram_b_wide_patch =
            g2cf_exec::runtime::dag_override(g2cf_exec::firmware::MmeImage::SramB, true);

        let plan_u1 = |choice: NemoArea, max_ctx: u64, usable: u64| {
            let budgets: Vec<CardBudget> = full_cards
                .iter()
                .map(|b| CardBudget {
                    usable_hbm_bytes: usable,
                    ..b.clone()
                })
                .collect();
            plan_commands_with_choice(
                choice,
                1,
                true,
                |root| Wide::plain(&root.join("images"), sram_b_wide_patch),
                || {
                    let policy = resolve_prefill_tile_policy()?;
                    let slot_h = prefill_slot_h()?;
                    let (rows, why) =
                        resolve_arena_tile_choice(policy, &flash, 4, max_ctx, 1, slot_h)?;
                    let (admitted_rows, plan) = with_admitted_tiles(policy, rows, false, |r| {
                        plan_with_readers(
                            &flash,
                            pcis,
                            max_ctx,
                            1,
                            r,
                            slot_h,
                            None,
                            drafter,
                            true,
                            Some(KvCacheFormat::Bf16),
                            None,
                            &transport,
                            Some(budgets.clone()),
                            None,
                            &formats,
                        )
                    })?;
                    Ok((policy, why, admitted_rows, plan))
                },
            )
        };

        // 1. Standard HL-225 HBM at both 262,144 and 1,048,576 context: selects 224 MiB wide pool,
        // Auto policy, admitted tile_rows = 4,096, co-resident 4,096 + 1,024 pages fit every real
        // stage cut, and parent placement matches worker placement (with config-wide.json) byte-for-byte.
        let full_usable = full_cards[0].usable_hbm_bytes;
        let mut max_wide_4096_stage_262k = 0u64;
        for max_ctx in [262_144u64, 1_048_576] {
            let wide_fit = plan_u1(
                NemoArea::Offered {
                    root: sram_b_profile.clone(),
                    sram_b: true,
                },
                max_ctx,
                full_usable,
            )
            .unwrap();
            assert_eq!(wide_fit.area.as_ref().unwrap().wide(), CommandArea::WIDE);
            assert!(wide_fit.copy.is_some() && !wide_fit.preserve_sram_b);
            let (policy, ref narrow_why, tile_rows, ref launch_plan) = wide_fit.plan;
            assert_eq!(
                (policy, narrow_why.as_deref(), tile_rows),
                (PrefillTilePolicy::Auto, None, 4_096),
                "max_ctx={max_ctx}"
            );

            let wide_opts = CommandArea::choose_for_lanes(true, 1, || PrefillOptions::from_env())
                .unwrap()
                .1;
            assert_eq!(wide_opts.tiles.pool_pages, pool_pages(CommandArea::WIDE));
            assert!(wide_opts.tiles.two_resident());
            for s in &launch_plan.placement.stages {
                let need = two_width_stage_need(
                    &flash,
                    4,
                    s.block_start..s.block_end,
                    4_096,
                    max_ctx,
                    1,
                    wide_opts,
                )
                .unwrap();
                assert!(
                    need <= wide_opts.tiles.pool_pages,
                    "max_ctx={max_ctx} stage {} ({}..{}) co-resident need {need} > {}",
                    s.rank,
                    s.block_start,
                    s.block_end,
                    wide_opts.tiles.pool_pages
                );
            }

            let worker_plan = plan_direct(
                &flash,
                SpecPlacementOpts {
                    state: flash
                        .default_state_opts(max_ctx, 1)
                        .with_cache_formats(Some(KvCacheFormat::Bf16), None),
                    max_step_rows: launch_plan.placement.stages[0].step_rows.max(4),
                    tile_rows,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers:
                        crate::engine::nemochonk::cards::direct_stage::border_buffers_from_env()
                            .unwrap(),
                },
                full_cards.clone(),
                None,
                0,
                &formats,
                wide_opts.tiles,
            )
            .unwrap();
            let cuts = |p: &crate::engine::nemochonk::cards::placement::PlacementPlan| {
                p.stages
                    .iter()
                    .map(|s| (s.block_start, s.block_end, s.total_hbm_bytes, s.scratch_bytes))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                cuts(&launch_plan.placement),
                cuts(&worker_plan),
                "max_ctx={max_ctx}: parent and worker stage cuts and chained scratch bytes must match across all 4 ranks"
            );
            if max_ctx == 262_144 {
                max_wide_4096_stage_262k = launch_plan
                    .placement
                    .stages
                    .iter()
                    .map(|s| s.total_hbm_bytes + s.session_reserve_bytes)
                    .max()
                    .unwrap();
            }
        }
        let max_wide_4096_stage = max_wide_4096_stage_262k;

        // 2. 3-tier HBM fallback:
        // (a) Tight HBM below 4,096 chained scratch in 224 MiB wide pool steps down to 1,024 in wide pool,
        // or (b) tight HBM where only 128 MiB common pool fits falls back to 128 MiB common pool while
        // preserving `preserve_sram_b == true` and dropping the temporary wide copy!
        let common_262k = plan_u1(NemoArea::InheritedSramB, 262_144, full_usable).unwrap();
        assert!(common_262k.area.is_none() && common_262k.copy.is_none() && common_262k.preserve_sram_b);
        assert_eq!(common_262k.plan.2, 1_024);

        let (mut lo, mut hi) = (0u64, full_usable / 4096);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if plan_u1(NemoArea::Common, 262_144, mid * 4096).is_ok() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let common_1024_min = hi * 4096;
        assert!(common_1024_min < max_wide_4096_stage);

        // Budget strictly between `common_1024_min + 96 MiB` and `max_wide_4096_stage`:
        // wide 224 MiB area fits 1,024-row tiles after `with_admitted_tiles` steps down from 4,096!
        drop(common_262k);
        let wide_1024_usable = common_1024_min + CommandArea::WIDE + (512 << 20);
        assert!(
            wide_1024_usable + (512 << 20) < max_wide_4096_stage,
            "{wide_1024_usable} vs {max_wide_4096_stage}"
        );
        let stepped = plan_u1(
            NemoArea::Offered {
                root: sram_b_profile.clone(),
                sram_b: true,
            },
            262_144,
            wide_1024_usable,
        )
        .unwrap();
        assert_eq!(stepped.area.as_ref().unwrap().wide(), CommandArea::WIDE);
        assert_eq!(
            stepped.plan.2,
            1_024,
            "must step down from 4,096 to 1,024 when 4,096 scratch exceeds tight HBM"
        );
        drop(stepped);

        // Budget at `common_1024_min`: wide 224 MiB (+96 MiB reserve) fails even at 1,024, so
        // `CommandArea::choose_for_lanes` falls back to 128 MiB common area and preserves `sram-b`!
        let common_only = plan_u1(
            NemoArea::Offered {
                root: sram_b_profile.clone(),
                sram_b: true,
            },
            262_144,
            common_1024_min,
        )
        .unwrap();
        assert_eq!(common_only.area.as_ref().unwrap().wide(), 0);
        assert!(common_only.copy.is_none() && common_only.preserve_sram_b);
        assert_eq!(common_only.plan.2, 1_024);
        drop(common_only);

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(CommandArea::chosen(), None);
    }
}
