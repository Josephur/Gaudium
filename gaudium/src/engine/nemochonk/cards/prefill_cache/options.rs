//! What a prompt program may do differently. Every setting keeps each bit of the result.
use crate::engine::nemochonk::runtime::scheduler::{parse_mask_tail, MASK_TAIL_ENV, PREFILL_BUCKETS_ENV};

use super::super::stage_loader::StageFormats;
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
use super::layout::PrefillDagKind;
use super::order::{PrefillDagOrder, DAG_ORDER_ENV};
use super::tile_options::TileOptions;
use crate::engine::direct_schedule::in_time_order;
use crate::engine::nemochonk::cards::decode_stage_join::{order_shape, shape_digest};
use crate::engine::nemochonk::cards::dag_sched::{Schedule, ENV as SCHED_ENV};
use g2cf_exec::packets::dag::Node;
use std::ffi::OsStr;

const SPLIT_SCAN_ENV: &str = "GAUDIUM_NEMO_PREFILL_SCAN_SPLIT";
const HEAD_PINGPONG_ENV: &str = "GAUDIUM_NEMO_GDP_HEAD_PINGPONG";
const WAVE_ORDER_ENV: &str = "GAUDIUM_NEMO_PREFILL_DSA_ORDER";

/// The settings of every prompt program of a stage, fixed when the stage opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillOptions {
    /// Leave out the part of a long context bucket that the tile does not reach
    /// ([`StreamSplit`](crate::engine::nemochonk::sparse::StreamSplit)).
    pub split_scan: bool,
    pub mask_tail: bool,
    /// Smallest prepared width used for checkpoint-expert tails above 16 rows.
    /// Zero retains the canonical mask policy.
    pub resident_tail: u32,
    pub wave_order: WaveOrder,
    /// [`PrefillDagOrder::Time`] reorders every program, not only the attention waves.
    pub dag_order: PrefillDagOrder,
    /// Compute the heads of a recurrent layer in two halves, so that the matrix engine works on one
    /// while the vector cores finish the other.
    pub head_pingpong: bool,
    pub tiles: TileOptions,
}

#[test]
fn file_experts_require_warm_programs_and_the_measured_cache_layout() {
    let cache = (KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128);
    let fits = |cache, context, warm, bypass| PrefillOptions::file_tail(cache, context, 1024, warm, bypass);
    assert!(!fits(cache, 512, true, false));
    assert!(!fits(cache, 1023, true, false));
    assert!(fits(cache, 1024, true, false));
    assert!(fits(cache, 1_048_576, true, false));
    assert!(!fits(cache, 1024, false, false));
    assert!(!fits(cache, 1024, true, true));
    assert!(!fits((cache.0, IndexerCacheFormat::Bf16), 1024, true, false));
    assert!(!fits((KvCacheFormat::Fp8Group128F32Scale, cache.1), 1024, true, false));
}

impl PrefillOptions {
    /// Before the load is resolved, validate the switch without assuming a particular route.
    pub(crate) fn from_env() -> Result<Self, String> {
        Self::from_env_with_default(false)
    }

    // TODO(proof #1217): the coordinator and every stage agree on the masked suffix.
    // Wider V2 tiles need a resident narrow program. With checkpoint experts
    // the one measured width is already the full width of the load.
    pub(super) fn automatic_mask(cards: usize, lanes: usize, rows: u32, formats: &StageFormats, tiles: TileOptions) -> bool {
        if cards != 1 || lanes != 1 || formats.checked_tiles(rows) {
            return false;
        }
        if formats.v2_experts {
            return rows == 1024 || (rows <= tiles.auto_chain_rows(cards) && tiles.rest_rows(rows).is_some());
        }
        rows == 1024 && formats.runs_bf16() && !formats.lbf16_head && !formats.lbf16_drafter
    }

    pub(crate) fn bypass_cache() -> bool {
        std::env::var("GAUDIUM_NEMO_NO_DECODE_CACHE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    // TODO(proof #1217): the primary program must fit the lane before reserving its width.
    fn file_tail(
        cache: (KvCacheFormat, IndexerCacheFormat), context: u64, rows: u32, warm: bool, bypass: bool,
    ) -> bool {
        u64::from(rows) <= context && warm && !bypass && matches!(cache, (KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128))
    }

    pub(crate) fn for_load(
        cards: usize, lanes: usize, rows: u32, formats: &StageFormats,
        cache: (KvCacheFormat, IndexerCacheFormat), context: u64,
    ) -> Result<Self, String> {
        let mut options = Self::from_env_with_default(false)?;
        let automatic = Self::automatic_mask(cards, lanes, rows, formats, options.tiles);
        if automatic && std::env::var_os(MASK_TAIL_ENV).is_none() {
            if formats.v2_experts {
                options.mask_tail = true;
            } else if std::env::var_os(PREFILL_BUCKETS_ENV).is_none()
                && Self::file_tail(cache, context, rows, Self::prewarm_enabled(), Self::bypass_cache())
            {
                options.mask_tail = true;
                options.resident_tail = rows;
            }
        }
        Ok(options)
    }

    pub(crate) fn prewarm_enabled() -> bool {
        std::env::var("GAUDIUM_NEMO_PREWARM")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    }

    fn from_env_with_default(automatic: bool) -> Result<Self, String> {
        // (a parent that chose the command area of the load it is starting plans with its choice)
        let lanes = crate::engine::direct_owner::CommandArea::wide_for_lanes();
        Self::parse_in(
            |name| {
                if lanes {
                    if let Some((_, word)) = super::LANE_TILES.iter().find(|(key, _)| *key == name) {
                        return Some((*word).into());
                    }
                }
                std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
            },
            automatic,
            crate::engine::direct_owner::CommandArea::chosen(),
        )
    }

    #[cfg(test)]
    pub(super) fn parse(get: impl Fn(&str) -> Option<String>, automatic: bool) -> Result<Self, String> {
        Self::parse_in(get, automatic, None)
    }

    /// [`Self::parse`] for a load whose command area has `area` bytes beyond the common one, if chosen.
    fn parse_in(get: impl Fn(&str) -> Option<String>, automatic: bool, area: Option<u64>) -> Result<Self, String> {
        let on = |name: &str| match get(name).as_deref() {
            None | Some("0") => Ok(false),
            Some("1") => Ok(true),
            Some(other) => Err(format!("{name} is 0 or 1, not {other:?}")),
        };
        let split_scan = on(SPLIT_SCAN_ENV)?;
        let head_pingpong = on(HEAD_PINGPONG_ENV)?;
        let wave_order = match get(WAVE_ORDER_ENV).as_deref() {
            None | Some("listed") => WaveOrder::Listed,
            Some("time") => WaveOrder::Time,
            Some(other) => return Err(format!("{WAVE_ORDER_ENV} is listed or time, not {other:?}")),
        };
        let dag_order = PrefillDagOrder::parse(get(DAG_ORDER_ENV).as_deref())?
            .with_schedule(Schedule::parse(get(SCHED_ENV).as_deref().map(OsStr::new))?);
        let mask_tail = parse_mask_tail(get(MASK_TAIL_ENV).as_deref(), automatic)?;
        Ok(Self { split_scan, mask_tail, resident_tail: 0, wave_order, dag_order, head_pingpong, tiles: TileOptions::parse_in(&get, area)? })
    }

    /// Leave an explicit prefill policy alone when only the writing schedule was automatic.
    pub(in crate::engine::nemochonk::cards) fn apply_default_schedule(&mut self, schedule: Schedule) {
        if std::env::var_os(DAG_ORDER_ENV).is_none() && std::env::var_os(WAVE_ORDER_ENV).is_none() {
            self.dag_order = self.dag_order.with_schedule(schedule);
        }
    }

    /// The order of one program.
    pub(super) fn order_of(self, kind: &PrefillDagKind) -> WaveOrder {
        match (self.dag_order, kind) {
            (PrefillDagOrder::Time, _) => WaveOrder::Time,
            (PrefillDagOrder::Listed, PrefillDagKind::AttentionWave) => self.wave_order,
            (PrefillDagOrder::Listed, _) => WaveOrder::Listed,
            (order, _) => WaveOrder::Polished(order),
        }
    }
}

/// The order in which the steps of a prompt program are issued.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WaveOrder {
    /// As planned, one group of query rows after the other.
    #[default]
    Listed,
    /// By [`in_time_order`].
    Time,
    /// By a schedule of `GAUDIUM_NEMO_DAG_SCHED`.
    Polished(PrefillDagOrder),
}

/// What an order did to one program.
#[derive(Clone, Debug)]
pub(super) struct Reordered {
    pub steps: usize,
    /// Places that hold a step of another shape than before.
    pub moved: usize,
    pub digest: String,
    pub listed: String,
}

impl WaveOrder {
    /// `nodes`, whose edges are all written out, as this order issues them. Every order but
    /// the listed one adds a line to `done`.
    // TODO(proof #1217): the result holds each node once, with the same predecessors.
    pub(super) fn issue(self, nodes: Vec<Node>, done: &mut Vec<Reordered>) -> Result<Vec<Node>, String> {
        if self == Self::Listed {
            return Ok(nodes);
        }
        let listed = order_shape(&nodes);
        let nodes = match self {
            Self::Polished(order) => order.issue(nodes)?,
            _ => in_time_order(nodes)?,
        };
        let issued = order_shape(&nodes);
        done.push(Reordered {
            steps: issued.len(),
            moved: issued.iter().zip(&listed).filter(|(a, b)| a != b).count(),
            digest: shape_digest(&issued),
            listed: shape_digest(&listed),
        });
        Ok(nodes)
    }
}
