//! What a prompt program may do differently. Every setting keeps each bit of the result.
use crate::engine::nemochonk::runtime::scheduler::{parse_mask_tail, MASK_TAIL_ENV};

use super::super::stage_loader::StageFormats;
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
const SRAM_PANELS_ENV: &str = "GAUDIUM_NEMO_PREFILL_SRAM_PANELS";

/// The settings of every prompt program of a stage, fixed when the stage opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillOptions {
    /// Leave out the part of a long context bucket that the tile does not reach
    /// ([`StreamSplit`](crate::engine::nemochonk::sparse::StreamSplit)).
    pub split_scan: bool,
    pub mask_tail: bool,
    pub wave_order: WaveOrder,
    /// [`PrefillDagOrder::Time`] reorders every program, not only the attention waves.
    pub dag_order: PrefillDagOrder,
    /// Compute the heads of a recurrent layer in two halves, so that the matrix engine works on one
    /// while the vector cores finish the other.
    pub head_pingpong: bool,
    /// Keep eligible BF16 MME panel-A activations in the 46 MiB transient SRAM arena (`1` default,
    /// `0` off-switch via `GAUDIUM_NEMO_PREFILL_SRAM_PANELS=0`).
    pub sram_panels: bool,
    pub tiles: TileOptions,
}

impl Default for PrefillOptions {
    fn default() -> Self {
        Self {
            split_scan: false,
            mask_tail: false,
            wave_order: WaveOrder::Listed,
            dag_order: PrefillDagOrder::default(),
            head_pingpong: false,
            sram_panels: true,
            tiles: TileOptions::default(),
        }
    }
}

impl PrefillOptions {
    /// Before the load is resolved, validate the switch without assuming a particular route.
    pub(crate) fn from_env() -> Result<Self, String> {
        Self::from_env_with_default(false)
    }

    // TODO(proof #1217): only a single lane on one card with V2 experts defaults to
    // masking: with 1,024 rows, or with a wider tile the engine takes by itself (up to 4,096 rows)
    // that keeps 1,024 rows resident for the rest of a prompt. No such load builds a program for
    // the last rows of a prompt. The scheduler and each worker use the same formats and tiles.
    pub(super) fn automatic_mask(cards: usize, lanes: usize, rows: u32, formats: &StageFormats, tiles: TileOptions) -> bool {
        let measured = rows == 1024 || (rows <= tiles.auto_chain_rows(cards) && tiles.rest_rows(rows).is_some());
        cards == 1 && lanes == 1 && measured && formats.v2_experts && !formats.checked_tiles(rows)
    }

    pub(crate) fn for_load(cards: usize, lanes: usize, rows: u32, formats: &StageFormats) -> Result<Self, String> {
        // (the tiles of the load first: they say whether the rest of a prompt has a resident width)
        let tiles = Self::from_env_with_default(false)?.tiles;
        Self::from_env_with_default(Self::automatic_mask(cards, lanes, rows, formats, tiles))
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
        let sram_panels = match get(SRAM_PANELS_ENV).as_deref() {
            None | Some("1") => true,
            Some("0") => false,
            Some(other) => return Err(format!("{SRAM_PANELS_ENV} is 0 or 1, not {other:?}")),
        };
        let wave_order = match get(WAVE_ORDER_ENV).as_deref() {
            None | Some("listed") => WaveOrder::Listed,
            Some("time") => WaveOrder::Time,
            Some(other) => return Err(format!("{WAVE_ORDER_ENV} is listed or time, not {other:?}")),
        };
        let dag_order = PrefillDagOrder::parse(get(DAG_ORDER_ENV).as_deref())?
            .with_schedule(Schedule::parse(get(SCHED_ENV).as_deref().map(OsStr::new))?);
        let mask_tail = parse_mask_tail(get(MASK_TAIL_ENV).as_deref(), automatic)?;
        Ok(Self {
            split_scan,
            mask_tail,
            wave_order,
            dag_order,
            head_pingpong,
            sram_panels,
            tiles: TileOptions::parse_in(&get, area)?,
        })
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
