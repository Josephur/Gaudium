//! The Qwen3 verify step with the DFlash2 block drafter appended (`engine::shared::drafts::dflash2` holds the
//! drafter sections; the trunk step is this family's).

use super::*;
use super::dflash2::*;

/// Neutral speculative step graph with DFlash2 drafter.
pub(crate) fn build_step_graph_ir(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
) -> NeutralGraph {
    build_step_graph_as_ir(spec, dc, lmax, nch, t, ns, elf_hashes, false)
}

/// The speculative step recipe with this drafter: the verify + accept graph of the core, then the
/// drafter section on the step's own tensors (taps = the verify rows' layer outputs).
#[cfg(test)]
pub fn build_step_graph(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_step_graph_as_ir(spec, dc, lmax, nch, t, ns, elf_hashes, false).into()
}

/// [`build_step_graph`], or (`sampled`) the step of a sampled request: the verify rows sample on
/// the card at their own positions (`g_spec_df2s_*`); the drafts stay the drafter's greedy walk.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn build_step_graph_as(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    build_step_graph_as_ir(spec, dc, lmax, nch, t, ns, elf_hashes, sampled).into()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_step_graph_as_ir(
    spec: &ModelSpec,
    dc: &DFlash2Cfg,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> NeutralGraph {
    let mut gb = super::build_spec_step_graph_as_ir(spec, lmax, nch, t, ns, None, elf_hashes, sampled);
    gb.set_recipe_name(if sampled {
        format!("g_spec_df2s_T{t}_C{nch}")
    } else {
        format!("g_spec_df2_T{t}_C{nch}")
    });
    let i32s = SynDataType::Int32;
    let taps: Vec<TensorId> = dc
        .taps
        .iter()
        .map(|&l| {
            gb.get_or_add_persistent_tensor(
                format!("L{l}_out"),
                SynDataType::Bf16,
                &[spec.hidden, t],
            )
        })
        .collect();
    let cursor = gb.get_or_add_persistent_tensor("cursor", i32s, &[1]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32s, &[t]);
    let tokens = gb.get_or_add_persistent_tensor("tokens", i32s, &[1, t]);
    let a_out = gb.get_or_add_persistent_tensor("a_out", i32s, &[1]);
    let cursor_out = gb.get_or_add_persistent_tensor("cursor_out", i32s, &[1]);
    append_step_drafter(
        &mut gb, spec, dc, &taps, t, cursor, depth, tokens, a_out, cursor_out, lmax,
    );
    if let Some(lt) = dc.lookup.tail(dc.block) {
        let ids = gb.get_or_add_persistent_tensor("ids", i32s, &[t]);
        super::dspine::append_lookup_tail(&mut gb, &lt, ids, cursor, a_out, lmax, false);
    }
    gb
}
