//! Put consecutive reading chunks in one tiled DAG. Every chunk already owns
//! its global rows except for the W1 product and the rotating weight banks.
use super::paired_v2::{v2_overlap, V2_OVERLAP_ENV};
use super::plan_v2::{V2ScratchLayout, V2_SRAM_BANK_MAX_BYTES};
use super::programs_v2::V2ChunkPart;
use super::steps_v2::V2Steps;
use super::{pieces::SubProg, MoeExecClass, WideMoeSchedule};
use crate::engine::nemochonk::experts::{
    direct_kernels::KernelLauncher, moe::MoeBlockConfig, weights::MoeWeightSpans,
};
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::{ffi::OsStr, ops::Range};

const ENV: &str = "GAUDIUM_NEMO_PREFILL_CHAIN";

/// The nodes of one chain at most, below the limit of a program in windows.
const MAX_CHAIN_NODES: usize = 4_080;

pub(crate) fn prefill_chain_from_env(v2: bool) -> Result<bool, String> {
    let chain = parse(std::env::var_os(ENV).as_deref(), v2)?;
    plain_chunks(chain, v2_overlap()?)
}

/// Automatic scheduling must honor both an explicit opt-out and a paired prefill.
pub(crate) fn allow_auto_chain() -> Result<bool, String> {
    Ok(std::env::var_os(ENV).is_none() && !v2_overlap()?)
}

/// A chain is made of plain chunks. Paired chunks already lay their own parts over each other.
fn plain_chunks(chain: bool, overlap: bool) -> Result<bool, String> {
    if chain && overlap {
        return Err(format!("{ENV}=1 and {V2_OVERLAP_ENV}=1 exclude each other"));
    }
    Ok(chain)
}

/// The scratch the chains of a stage need for tiles of up to `max_rows` rows.
// TODO(proof #1217): no canonical tile width up to max_rows needs more.
pub(crate) fn chained_scratch(cfg: &MoeBlockConfig, max_rows: u32, slot_h: u32) -> Result<u64, String> {
    let widths = [64u32, 128, 256, 512, 1_024, 2_048, 4_096].into_iter().filter(|&t| t < max_rows);
    widths.chain((max_rows >= 64).then_some(max_rows)).try_fold(0, |best: u64, t| {
        let dim = cfg.expert_hidden_dim;
        let plan = V2ScratchLayout::plan_as(cfg, t, true, dim, V2_SRAM_BANK_MAX_BYTES, false, slot_h)?;
        Ok(best.max(plan.chain_bytes()?))
    })
}

// TODO(proof #1217): only the exact value 1 enables chaining, and malformed values refuse launch.
fn parse(value: Option<&OsStr>, v2: bool) -> Result<bool, String> {
    match value {
        None => Ok(false),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" && v2 => Ok(true),
        Some(v) if v == "1" => Err(format!(
            "{ENV}=1 requires V2 experts (GAUDIUM_NEMO_MOE_V2=1)"
        )),
        Some(v) => Err(format!("{ENV} must be 0 or 1, got {v:?}")),
    }
}

impl V2ScratchLayout {
    // TODO(proof #1217): a chain gets one disjoint W1 result per chunk, charged once per stage.
    pub(crate) fn chain_bytes(&self) -> Result<u64, String> {
        let extra = u64::from(self.plan.n_chunks() - 1);
        extra
            .checked_mul(self.s_h.bytes)
            .and_then(|b| self.total_bytes.checked_add(b))
            .ok_or_else(|| "wide prefill chain scratch overflow".into())
    }
}

impl WideMoeSchedule {
    // TODO(proof #1217): partition the original programs once, joining post only with all its producers.
    pub(crate) fn prefill_groups(&self, chain: bool) -> impl Iterator<Item = Range<usize>> {
        let count = self.program_count();
        if let Some(vc) = self.v2_compact {
            if vc.staged_routes.is_some() {
                return (0..count).map(|i| i..i + 1).collect::<Vec<_>>().into_iter();
            }
            let can_chain = chain
                && self.exec_class == MoeExecClass::Reading
                && count > 2
                && self.v2.is_some_and(|(plan, sc, _)| {
                    plan.rows >= 64
                        && !plan.paired
                        && sc.chain_bytes().is_ok_and(|b| b <= self.scratch.bytes())
                });
            if !can_chain {
                return (0..count).map(|i| i..i + 1).collect::<Vec<_>>().into_iter();
            }
            let max_no_pre = crate::decisions::v2_moe_max_waves_per_dag(
                vc.runs_per_wave(),
                0,
                g2cf_proto::mme_indirect::COMPACT_MAX_RUNS,
            )
            .unwrap_or(vc.max_waves_per_dag);
            let chunk_end = count - 1;
            let mut groups = Vec::new();
            let mut start = 0usize;
            while start < chunk_end {
                let cap_waves = if start == 0 { vc.max_waves_per_dag } else { max_no_pre };
                let mut waves = 0u32;
                let mut nodes = if start == 0 { 16usize } else { 0usize };
                let mut end = start;
                while end < chunk_end {
                    let SubProg::V2Chunk(chunk) = self.subprogs[end] else { break };
                    let next_waves = waves + chunk.w_cnt;
                    let next_nodes = nodes + 2 + 4 * (chunk.w_cnt as usize);
                    if end > start && (next_waves > cap_waves || next_nodes > MAX_CHAIN_NODES) {
                        break;
                    }
                    waves = next_waves;
                    nodes = next_nodes;
                    end += 1;
                }
                groups.push(start..end);
                start = end;
            }
            groups.push(chunk_end..count);
            return groups.into_iter();
        }
        let join = chain
            && self.exec_class == MoeExecClass::Reading
            && self
                .v2
                .is_some_and(|(plan, sc, _)| {
                    plan.rows >= 64 && count > 1 && !plan.paired && sc.chain_bytes().is_ok_and(|b| b <= self.scratch.bytes())
                })
            && self.v2_estimated_nodes() <= MAX_CHAIN_NODES;
        // The combine kernel reads all rows. Include every contributing
        // chunk in its DAG or keep the original program boundaries.
        let width = if join { count } else { 1 };
        (0..count)
            .step_by(width)
            .map(move |i| i..i + width)
            .collect::<Vec<_>>()
            .into_iter()
    }

    // TODO(proof #1217): disjoint W1 results stay within scratch and each SRAM refill waits for its prior readers.
    pub(crate) fn emit_prefill_chain(
        &self,
        group: Range<usize>,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        [input, mixer, out]: [Span; 3],
    ) -> Result<Vec<Node>, String> {
        if mixer.overlaps(out) || group.len() < 2 || !self.prefill_groups(true).any(|g| g == group)
        {
            return Err("invalid wide prefill chain".into());
        }
        let (_, sc, _) = self.v2.ok_or("missing V2 scratch")?;
        if sc.chain_bytes()? > self.scratch.bytes() {
            return Err("wide prefill chain exceeds the stage scratch budget".into());
        }
        let mut local = self.clone();
        // (the banks of the chunks before it are still read when the shared expert of a chain runs)
        local.shared_activation = None;
        let mut readers = [Vec::new(), Vec::new()];
        let mut prev_compact_mme = None;
        let mut nodes = Vec::new();
        for (i, prog) in self.subprogs[group].iter().enumerate() {
            match *prog {
                SubProg::V2Chunk(chunk @ V2ChunkPart { with_post: false, .. }) => {
                    let (_, sc, _) = local.v2.as_mut().ok_or("missing V2 scratch")?;
                    if i > 0 {
                        // A slot store cannot retire the prior whole-chunk ReLU
                        // read under tiled reuse. Use the reserved tail instead.
                        sc.s_h.offset = sc.total_bytes + (i as u64 - 1) * sc.s_h.bytes;
                    }
                    local.emit_v2_chunk_with_prev(
                        launcher,
                        cfg,
                        w,
                        [input, mixer, out],
                        chunk,
                        None,
                        &mut readers,
                        &mut prev_compact_mme,
                        &mut nodes,
                    )?;
                }
                SubProg::V2Post => {
                    let steps = V2Steps::of(&local, launcher, cfg, w)?;
                    local.emit_v2_post(&steps, mixer, out, &readers.concat(), None, &mut nodes)?;
                }
                _ => return Err("unexpected wide prefill chain member".into()),
            }
        }
        Ok(nodes)
    }
}

#[test]
fn prefill_chain_is_strict_and_opt_in() {
    use std::os::unix::ffi::OsStrExt;
    assert_eq!(parse(None, false), Ok(false));
    assert_eq!(parse(None, true), Ok(false));
    assert_eq!(parse(Some("0".as_ref()), false), Ok(false));
    assert_eq!(parse(Some("1".as_ref()), true), Ok(true));
    assert!(parse(Some("1".as_ref()), false).unwrap_err().contains(ENV));
    assert_eq!([(false, false), (false, true), (true, false)].map(|(c, o)| plain_chunks(c, o)), [Ok(false), Ok(false), Ok(true)]);
    assert!(plain_chunks(true, true).unwrap_err().contains(V2_OVERLAP_ENV));
    for v in [
        "".as_ref(),
        " 1".as_ref(),
        "true".as_ref(),
        "01".as_ref(),
        OsStr::from_bytes(b"\xff"),
    ] {
        assert!(parse(Some(v), true).unwrap_err().contains(ENV));
    }
}
