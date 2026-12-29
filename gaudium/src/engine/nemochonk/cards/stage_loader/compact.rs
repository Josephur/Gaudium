//! Exact packed V2 charges for the existing contiguous-stage planner.
use super::{MtpWeightsPlan, StageBlockPlan, StageFormats};
use crate::engine::nemochonk::cards::placement::{
    arena_budget, plan_placement_in, BlockWorkspace, CardStagePlan, PlacementPlan, PlacementRequest,
    DEFAULT_COMMAND_POOL_BYTES,
};
use crate::engine::nemochonk::experts::weights::{census::Census, HeadWeightsPlan};
use crate::engine::nemochonk::spec::{NemoChonkSpec, StatePlanOpts};

pub(crate) const ENV: &str = "GAUDIUM_NEMO_V2_COMPACT_HBM";

// TODO(rusty-bends-overhaul): reject invalid settings before any hardware discovery or open.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Mode {
    Off,
    Capacity,
    Speed,
    DecodeSpeed,
}

/// The mode of a setting's text. An empty value counts as not set.
pub(super) fn parse(raw: Option<&str>) -> Result<Mode, String> {
    match raw {
        None | Some("" | "0") => Ok(Mode::Off),
        Some("1") => Ok(Mode::Capacity),
        Some("speed") => Ok(Mode::Speed),
        Some("decode-speed") => Ok(Mode::DecodeSpeed),
        Some(other) => Err(format!("{ENV} must be 0, 1, speed or decode-speed, not {other:?}")),
    }
}

impl NemoChonkSpec {
    /// This model with the scan of its V2 experts, where `formats` place them by it. The parent can
    /// create a missing scan. Workers can only open a complete, verified one.
    pub(crate) fn with_scan(mut self, formats: &StageFormats, build: bool) -> Result<Self, String> {
        let census = if formats.v2_compact == Mode::Off {
            None
        } else {
            let dir = self.checkpoint_dir.as_deref().ok_or_else(|| format!("{ENV} needs a checkpoint"))?;
            Some(Census::load(&self, dir, [formats.dense, formats.moe_latent], build)?.into())
        };
        self.set_v2_census(census);
        Ok(self)
    }
}

// TODO(rusty-bends-overhaul): a plan by the scan exists only for a load that asked for it, and none without.
pub(super) fn require_scan(spec: &NemoChonkSpec, formats: &StageFormats) -> Result<(), String> {
    match (formats.v2_compact != Mode::Off, spec.v2_census().is_some()) {
        (true, false) => Err(format!("{ENV} requires a checkpoint-backed V2 scan")),
        (false, true) => Err(format!("a V2 scan without {ENV}")),
        _ => Ok(()),
    }
}

// TODO(rusty-bends-overhaul): every block uses the arena's aligned layout, including net expansion.
// The shared solver still enforces command, lane, scratch and session budgets for every cut.
pub(crate) fn charge(
    spec: &NemoChonkSpec,
    formats: &StageFormats,
    state: crate::engine::nemochonk::spec::StatePlanOpts,
    req: &mut PlacementRequest,
) -> Result<(), String> {
    require_scan(spec, formats)?;
    if spec.v2_census().is_none() {
        return Ok(());
    }
    // TODO(rusty-bends-overhaul): the opener uses the stock command pool even for multiple lanes.
    for card in &mut req.cards {
        card.command_pool_bytes = card.command_pool_bytes.min(DEFAULT_COMMAND_POOL_BYTES);
    }
    // TODO(rusty-bends-overhaul): the solver and arena count identical padded KV rows,
    // F32 convolution side slots and pending GDP grid storage for each lane.
    use crate::engine::nemochonk::state::{LaneStatePlan, StateLayoutConfig};
    let cfg = StateLayoutConfig {
        context_len: u32::try_from(state.context_len).map_err(|_| "compact context overflow")?,
        lanes: u32::try_from(state.lanes).map_err(|_| "compact lane count overflow")?,
        rollback_slots: 1,
        kv_format: state.kv_format,
        indexer_format: state.indexer_format,
        mtp_kv_format: state.mtp_kv_format,
        mtp_indexer_format: state.mtp_indexer_format,
        include_mtp: req.drafter.weights != 0,
        block_range: 0..spec.blocks.len(),
    };
    let lanes = LaneStatePlan::plan_with_conv_side(spec, &cfg, req.max_step_rows)
        .map_err(|e| e.to_string())?;
    for g in &lanes.gdp_blocks {
        let b = &mut req.blocks[g.block_idx].bytes;
        b.state_per_lane =
            g.state_total_bytes + g.conv_total_bytes + g.kp_total_bytes + g.p_total_bytes;
    }
    for a in &lanes.sparse_blocks {
        req.blocks[a.block_idx].bytes.kv_cache_per_lane =
            a.k_bytes + a.v_bytes + a.kv_scale_bytes + a.idx_k_bytes + a.idx_k_scale_bytes;
    }
    req.drafter.kv_cache_per_lane = lanes.summary.mtp_bytes_per_lane;
    for block in &mut req.blocks {
        let blk = spec
            .blocks
            .get(block.block_index)
            .ok_or("invalid compact block index")?;
        let (mixer, ffn) = StageBlockPlan::weights(spec, blk, formats)?;
        let weight = mixer
            .total_bytes()
            .checked_add(ffn.total_bytes())
            .ok_or("compact weight overflow")?;
        block.bytes.weights = weight;
        block.compute_cost = weight;
    }
    req.final_head.weights = HeadWeightsPlan::from_spec_with_precision(spec, formats.target_head)?.total_bytes;
    if req.drafter.weights != 0 {
        let extra = if req.cards.len() > 1 {
            req.embedding.weights
        } else {
            0
        };
        req.drafter.weights = MtpWeightsPlan::with_formats(spec, formats.draft_head, formats.drafter_layers)?
            .total_bytes
            .checked_add(extra)
            .ok_or("compact draft overflow")?;
    }
    for b in [
        &mut req.embedding,
        &mut req.vision,
        &mut req.final_head,
        &mut req.drafter,
    ] {
        b.step_cost = b.weights;
    }
    Ok(())
}

/// The cut of a load: the usual one, or the one its [`Mode`] asks for. The parent and every card
/// worker of a load come here with the same request.
pub(crate) fn place(
    spec: &NemoChonkSpec,
    req: &PlacementRequest,
    state: StatePlanOpts,
    formats: &StageFormats,
    beside: Option<BlockWorkspace>,
    wide: u64,
) -> Result<PlacementPlan, String> {
    require_scan(spec, formats)?;
    if spec.v2_census().is_some() {
        return place_compact(spec, req, state, formats, formats.v2_compact, beside, wide);
    }
    let placement = plan_placement_in(req, beside, None)?;
    charge_open(spec, req, state, formats, beside, wide, placement)
}

pub(crate) fn decode_placement(
    spec: &NemoChonkSpec,
    req: &PlacementRequest,
    formats: &StageFormats,
    beside: Option<BlockWorkspace>,
) -> Result<PlacementPlan, String> {
    // The drafter is session-resident. Plan for a full default speculation cycle
    // even if individual requests stop early or use fewer draft steps.
    let work = super::speed::Work::for_decode(spec, formats, req.drafter.weights != 0)?;
    let scan = spec.v2_census().ok_or("missing V2 census")?;
    // TODO(rusty-bends-overhaul): the orders of a V2 step need experts on every rank. The invalid
    // score exceeds every deviation and must never survive admission.
    let invalid = u64::MAX - 1;
    let plan = plan_placement_in(
        req,
        beside,
        Some(&|st| {
            if scan
                .plans
                .range(st.block_start..st.block_end)
                .next()
                .is_none()
            {
                invalid
            } else {
                work.decode_score(st, req.cards.len())
            }
        }),
    )?;
    if plan.stages.iter().any(|st| st.compute_cost == invalid) {
        return Err(format!("{ENV}=decode-speed requires a V2 expert block on each stage"));
    }
    Ok(plan)
}

pub(crate) fn place_compact(
    spec: &NemoChonkSpec,
    req: &PlacementRequest,
    state: StatePlanOpts,
    formats: &StageFormats,
    policy: Mode,
    beside: Option<BlockWorkspace>,
    wide: u64,
) -> Result<PlacementPlan, String> {
    let placement = if policy == Mode::DecodeSpeed {
        decode_placement(spec, req, formats, beside)
    } else if policy == Mode::Speed {
        let work = super::speed::Work::new(spec, formats, req.drafter.weights != 0)?;
        // The smallest feasible peak may be higher than an even split at long context.
        // TODO(rusty-bends-overhaul): the second pass admits at least the first partition,
        // and no oversized stage can beat a legal share (at most one billion).
        let even = plan_placement_in(req, beside, Some(&|s| s.block_count() as u64))?;
        let limit = even
            .stages
            .iter()
            .map(CardStagePlan::block_count)
            .max()
            .unwrap()
            .max(req.blocks.len().div_ceil(req.cards.len()) + 1);
        plan_placement_in(
            req,
            beside,
            Some(&|stage| {
                if stage.block_count() > limit {
                    u64::MAX - 1
                } else {
                    work.score(stage)
                }
            }),
        )
    } else {
        plan_placement_in(req, beside, None)
    }?;
    charge_open(spec, req, state, formats, beside, wide, placement)
}

fn charge_open(
    spec: &NemoChonkSpec,
    req: &PlacementRequest,
    state: StatePlanOpts,
    formats: &StageFormats,
    beside: Option<BlockWorkspace>,
    wide: u64,
    mut placement: PlacementPlan,
) -> Result<PlacementPlan, String> {
    for rank in 0..placement.stages.len() {
        let stage = &placement.stages[rank];
        let arena = super::StageArenaPlan::plan_with_formats(
            spec,
            &placement,
            &arena_budget(stage, req.vision.weights)?,
            state,
            req.tile_rows,
            2,
            req.max_step_rows,
            formats,
        )?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            // (the tower as the request counts it, and the readers on the stage of their block)
            // TODO(rusty-bends-overhaul): a stage is charged every allocation its session makes:
            // the arena, the transport buffers, the routes, the tower and the readers' memory.
            let vision = if stage.has_vision { req.vision.weights } else { 0 };
            let readers = beside
                .filter(|w| (stage.block_start..stage.block_end).contains(&w.block))
                .map_or(0, |w| w.bytes);
            let own = vision.checked_add(readers).ok_or("V2 session overflow")?;
            let (needed, banks) = session_bytes(&arena, own, wide, req.border_buffers)?;
            let extra = charge_session(&mut placement.stages[rank], needed, banks)?;
            placement.total_hbm_bytes = placement
                .total_hbm_bytes
                .checked_add(extra)
                .ok_or("session total overflow")?;
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = (&arena, beside, wide);
            if spec.v2_census().is_some() {
                return Err("compact V2 needs the Direct-SCAL session planner".into());
            }
        }
    }
    Ok(placement)
}

// TODO(rusty-bends-overhaul): each stage's refined demand bounds its open, including transport
// banks, vision, readers and the SDK's private storage. A stock open needs less than Compact.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn session_bytes(
    arena: &super::StageArenaPlan, beside: u64, wide: u64, border_buffers: u32,
) -> Result<(u64, u64), String> {
    use crate::engine::{nemochonk::cards::direct_stage::BorderBanksLayout, shared::session_size};
    let banks = BorderBanksLayout::plan(arena, border_buffers)?.map_or(0, |b| b.total_bytes);
    let bytes = arena
        .total_hbm_bytes
        .checked_add(banks)
        .and_then(|n| n.checked_add(beside))
        .ok_or("Direct stage session overflow")?;
    Ok((session_size::bytes(&session_size::routed_reservation(bytes, wide)?), banks))
}

// TODO(rusty-bends-overhaul): admission charges the greater of the placement and full open budgets, never their sum.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn charge_session(stage: &mut CardStagePlan, needed: u64, banks: u64) -> Result<u64, String> {
    use crate::engine::nemochonk::cards::direct_stage::ASYNC_BORDERS_ENV;
    let available = stage.usable_hbm_bytes;
    if needed > available {
        let missing = needed - available;
        let transport = if banks > 0 {
            format!(", including {banks} bytes for {ASYNC_BORDERS_ENV}=1")
        } else {
            String::new()
        };
        return Err(crate::engine::direct_hbm::no_room(format!(
            "Direct stage {} session requires {needed} bytes{transport}, available {available} ({missing} bytes short)",
            stage.rank
        )));
    }
    let extra = needed.saturating_sub(stage.total_hbm_bytes);
    stage.activation_bytes = stage
        .activation_bytes
        .checked_add(extra)
        .ok_or("V2 workspace overflow")?;
    stage.total_hbm_bytes += extra;
    Ok(extra)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_mode_is_literal_and_defaults_off() {
        assert_eq!((parse(None), parse(Some(""))), (Ok(Mode::Off), Ok(Mode::Off)));
        for (word, expected) in [
            ("0", Mode::Off),
            ("1", Mode::Capacity),
            ("speed", Mode::Speed),
            ("decode-speed", Mode::DecodeSpeed),
        ] {
            assert_eq!(parse(Some(word)), Ok(expected));
        }
        for bad in [
            "SPEED",
            "speed ",
            " speed",
            "true",
            "2",
            "decode",
            "decode-speed ",
            "DECODE-SPEED",
        ] {
            assert!(parse(Some(bad)).is_err());
        }
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn compact_session_requires_all_banks_and_routes_and_rejects_a_short_card() {
        use crate::engine::{
            nemochonk::{
                cards::{
                    direct_stage::BorderBanksLayout,
                    pci::parse_pci_list,
                    placement::{CardBudget, SpecPlacementOpts},
                },
                spec::tests::flash_spec_for_tests,
            },
        };
        let spec = flash_spec_for_tests();
        for lanes in [1, 8] {
            let state = spec.default_state_opts(8192, lanes);
            let req = PlacementRequest::from_spec_with_formats(
                &spec,
                SpecPlacementOpts {
                    state,
                    max_step_rows: 8,
                    tile_rows: 1024,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0")
                    .unwrap()
                    .into_iter()
                    .map(CardBudget::test_hl225)
                    .collect(),
                &StageFormats::BF16,
            )
            .unwrap();
            let plan = crate::engine::nemochonk::cards::placement::plan_placement(&req).unwrap();
            for st in &plan.stages {
                let arena = super::super::StageArenaPlan::plan_with_formats(
                    &spec,
                    &plan,
                    st,
                    state,
                    1024,
                    2,
                    8,
                    &StageFormats::BF16,
                )
                .unwrap();
                let banks = BorderBanksLayout::plan(&arena, 2)
                    .unwrap()
                    .unwrap()
                    .total_bytes;
                let (total, bank_bytes) = session_bytes(&arena, 4096, 0, 2).unwrap();
                assert_eq!(bank_bytes, banks);
                assert_eq!(session_bytes(&arena, 4096, 0, 1).unwrap(), (total - banks, 0));
                let wide = crate::engine::shared::session_size::MORE_COMMANDS;
                assert_eq!(session_bytes(&arena, 4096, wide, 2).unwrap(), (total + wide, banks));
                assert_eq!(
                    total,
                    arena.total_hbm_bytes
                        + banks
                        + (3 << 20)
                        + 4096
                        + crate::engine::shared::session_size::STOCK_RESERVE
                );
                assert!(session_bytes(&arena, u64::MAX, 0, 2).is_err());
                let mut stage = st.clone();
                stage.total_hbm_bytes = total - 141_070_336;
                stage.usable_hbm_bytes = total - 1;
                let before = stage.clone();
                let err = charge_session(&mut stage, total, banks).unwrap_err();
                assert!(err.contains(&format!("{banks} bytes for GAUDIUM_NEMO_ASYNC_BORDERS=1")));
                assert!(err.contains("(1 bytes short)"));
                assert_eq!(stage, before);
                stage.usable_hbm_bytes = total;
                assert_eq!(charge_session(&mut stage, total, banks).unwrap(), 141_070_336);
                assert_eq!(charge_session(&mut stage, total, banks).unwrap(), 0);
                assert!(stage.fits());
                assert_eq!(stage.headroom_bytes(), 0);
            }
        }
    }
}
