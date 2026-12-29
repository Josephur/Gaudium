//! Shared context cache writes and graph inputs for block drafters.
//! Projection storage and the order of the projection nodes stay with each drafter.
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use super::dspine::CtxSlot;

pub const ROPE_PAD: u64 = 256;
pub(super) fn rope_tables(gb: &mut GraphBuilder, lmax: u64) -> (TensorId, TensorId) {
    let n = lmax + ROPE_PAD;
    (
        gb.get_or_add_persistent_tensor("rope128_c", SynDataType::Float, &[128, n]),
        gb.get_or_add_persistent_tensor("rope128_s", SynDataType::Float, &[128, n]),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_slots(
    gb: &mut GraphBuilder,
    slots: &[CtxSlot],
    lp: &str,
    kcs: &[TensorId],
    vcs: &[TensorId],
    kn_w: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    depth: TensorId,
    rows: u64,
    nkv: u64,
    head_dim: u64,
    ring: bool,
) {
    for (j, s) in slots.iter().enumerate() {
        let pfx = &s.pfx;
        let kcache = gb.get_or_add_persistent_tensor(
            format!("{pfx}{lp}kcache"),
            SynDataType::Bf16,
            &[head_dim, rows, nkv],
        );
        let vcache = gb.get_or_add_persistent_tensor(
            format!("{pfx}{lp}vcache"),
            SynDataType::Bf16,
            &[head_dim, rows, nkv],
        );
        // the context write fills the rows at the cursor; the earlier rows are context
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        gb.add_node(
            if ring {
                "gaudium_ds_ctxr"
            } else {
                "gaudium_df_ctx"
            },
            format!("{pfx}ctx_{lp}kv"),
            &[kcs[j], vcs[j], kn_w, rope_c, rope_s, s.cursor, depth, s.fix],
            &[kcache, vcache],
            &[],
        );
    }
}

pub(super) fn context_inputs(
    name: String,
    hidden: u64,
    taps: usize,
    t: u64,
    lmax: u64,
    elf_hashes: &[(String, String)],
    append: impl FnOnce(
        &mut GraphBuilder,
        &[TensorId],
        TensorId,
        TensorId,
        TensorId,
        TensorId,
        TensorId,
    ),
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(name);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let hs: Vec<TensorId> = (0..taps)
        .map(|i| gb.add_persistent_tensor(format!("df_tap{i}"), SynDataType::Bf16, &[hidden, t]))
        .collect();
    let cursor = gb.add_persistent_tensor("ctx_cursor", SynDataType::Int32, &[1]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", SynDataType::Int32, &[t]);
    let nofix = gb.get_or_add_persistent_tensor("df_nofix", SynDataType::Int32, &[2]);
    let (rc, rs) = rope_tables(&mut gb, lmax);
    append(&mut gb, &hs, cursor, depth, nofix, rc, rs);
    gb
}
