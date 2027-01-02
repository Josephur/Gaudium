//! Names what each step of a prompt program does (index scan, selection, gather, recurrence), so that
//! [`super::super::direct_stage::mixer_timing`] can price them. Read only: no step, edge or order depends on a role.
use super::record::Recorded;
use g2cf_exec::packets::dag::{Node, Operation};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Role {
    /// Prepares the queries and keys of the index.
    Index,
    /// Scores index keys: the product and the kernel that turns it into scores.
    Scan,
    /// Keeps the best keys and packs their positions.
    Select,
    /// Brings the selected keys and values together.
    Gather,
    /// The rest of the sparse attention's kernels.
    Attention,
    /// The kernels of the recurrent mixer.
    Recurrent,
    /// A product of none of the parts above: projections, attention scores and sums.
    Matrix,
    Copy,
    /// Norms, residual writes, dense layers, heads.
    Other,
}

impl Role {
    pub(crate) const ALL: [Self; 9] = [
        Self::Index, Self::Scan, Self::Select, Self::Gather, Self::Attention, Self::Recurrent, Self::Matrix, Self::Copy,
        Self::Other,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Index => "index",
            Self::Scan => "scan",
            Self::Select => "select",
            Self::Gather => "gather",
            Self::Attention => "attention",
            Self::Recurrent => "recurrent",
            Self::Matrix => "matrix",
            Self::Copy => "copy",
            Self::Other => "other",
        }
    }

    /// The role of a kernel by its file. A sparse attention kernel nobody sorted has none.
    fn of_kernel(file: &str) -> Option<Self> {
        let name = file.trim_end_matches(".o").trim_end_matches("_gaudi2");
        Some(match name {
            "dsa_layernorm" | "dsa_idx_prep" | "dsa_idx_prep_bf16" => Self::Index,
            "dsa_idx_score" | "dsa_idx_score_raw16" | "dsa_idx_score_bf16" | "dsa_idx_stream_score" => Self::Scan,
            "dsa_idx_select" | "dsa_idx_stream_sel" | "dsa_idx_stream_pack" | "dsa_idx_pack0" | "dsa_idx_pack1"
            | "dsa_idx_pack2" => Self::Select,
            "dsa_gather_fp8" | "dsa_gather_bf16" | "dsa_gather_fp8_mme" => Self::Gather,
            "dsa_kv_write_fp8" | "dsa_kv_write_bf16" | "dsa_kv_unpack_bf16" | "dsa_kv_zero_tail_bf16"
            | "dsa_kv_repack_fp8" | "dsa_q_quant_fp8" | "dsa_softmax" | "dsa_softmax_linear" | "dsa_softmax_fp8"
            | "dsa_softmax_masked_bf16" | "dsa_softmax_masked_fp8" | "dsa_out" => Self::Attention,
            n if n.starts_with("gdp_") => Self::Recurrent,
            n if n.starts_with("dsa_") => return None,
            _ => Self::Other,
        })
    }
}

/// The roles of a program's steps in the order they are issued.
pub(crate) type Roles = Arc<[Role]>;

/// The roles of planned `nodes`, whose kernels are `launches` in order. A product belongs to the scan or
/// the index if every kernel that waits for it does.
pub(super) fn planned(nodes: &[Node], launches: &[Recorded]) -> Option<Vec<Role>> {
    let mut launches = launches.iter();
    let mut roles = nodes
        .iter()
        .map(|n| match n.op {
            Operation::Tpc(_) => launches.next().and_then(|l| Role::of_kernel(l.file())),
            Operation::Edma(_) => Some(Role::Copy),
            Operation::Gemm(_) | Operation::Fp32(_) | Operation::DenseF32(_) | Operation::Reduction(_) | Operation::CompactMme(_) => {
                Some(Role::Matrix)
            }
            Operation::ExternalSignal(_) | Operation::ExternalWait(_) => Some(Role::Other),
        })
        .collect::<Option<Vec<_>>>()?;
    if launches.next().is_some() {
        return None;
    }
    let mut readers: Vec<Option<Role>> = vec![None; nodes.len()];
    for (node, &role) in nodes.iter().zip(&roles).filter(|(n, _)| matches!(n.op, Operation::Tpc(_))) {
        for &p in &node.after {
            let seen = readers.get_mut(p)?;
            *seen = Some(if seen.is_none_or(|r| r == role) { role } else { Role::Matrix });
        }
    }
    for (role, reader) in roles.iter_mut().zip(readers) {
        if let (Role::Matrix, Some(r @ (Role::Scan | Role::Index))) = (*role, reader) {
            *role = r;
        }
    }
    Some(roles)
}

/// What tells a step from the others of its program, whatever place it has.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Mark {
    Kernel(Vec<u32>),
    Other(String),
}

impl Mark {
    fn of(op: &Operation) -> Self {
        match op {
            Operation::Tpc(l) => Self::Kernel(l.program().to_vec()),
            Operation::Gemm(g) => Self::Other(format!("bf16 {g:?}")),
            Operation::Fp32(g) => Self::Other(format!("{g:?}")),
            Operation::DenseF32(g) => Self::Other(format!("{g:?}")),
            Operation::Reduction(g) => Self::Other(format!("{g:?}")),
            Operation::Edma(g) => Self::Other(format!("{g:?}")),
            Operation::CompactMme(g) => Self::Other(format!("{g:?}")),
            Operation::ExternalSignal(g) => Self::Other(format!("{g:?}")),
            Operation::ExternalWait(g) => Self::Other(format!("{g:?}")),
        }
    }
}

/// The roles of a program's steps, found again after its steps were put in another order.
pub(super) struct Listed(BTreeMap<Mark, (Role, usize)>);

impl Listed {
    /// `nodes` hold their real kernels. Two equal steps of different roles cannot be told apart.
    pub(super) fn of(nodes: &[Node], launches: &[Recorded]) -> Option<Self> {
        let mut marks = BTreeMap::new();
        for (node, role) in nodes.iter().zip(planned(nodes, launches)?) {
            let (seen, count) = marks.entry(Mark::of(&node.op)).or_insert((role, 0));
            if *seen != role {
                return None;
            }
            *count += 1;
        }
        Some(Self(marks))
    }

    /// The roles of `issued`, or none unless it holds exactly the listed steps.
    pub(super) fn follow(mut self, issued: &[Node]) -> Option<Roles> {
        let roles = issued
            .iter()
            .map(|n| {
                let (role, left) = self.0.get_mut(&Mark::of(&n.op))?;
                *left = left.checked_sub(1)?;
                Some(*role)
            })
            .collect::<Option<Roles>>()?;
        self.0.values().all(|&(_, left)| left == 0).then_some(roles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(source: &str) -> impl Iterator<Item = &str> {
        source.lines().filter_map(|l| l.trim().strip_prefix("file: \"")?.strip_suffix("\","))
    }

    #[test]
    fn every_mixer_kernel_has_a_role() {
        let (sparse, recurrent) = (include_str!("../../sparse/kernels.rs"), include_str!("../../recurrent/mod.rs"));
        assert!(files(sparse).count() > 20 && files(recurrent).count() > 10);
        for file in files(sparse) {
            assert!(Role::of_kernel(file).is_some_and(|r| r != Role::Other), "{file} has no role");
        }
        for file in files(recurrent) {
            assert_eq!(Role::of_kernel(file), Some(Role::Recurrent), "{file}");
        }
        assert_eq!(Role::of_kernel("dsa_something_new"), None);
        assert_eq!(Role::of_kernel("nc_wres_wr_rn"), Some(Role::Other));
    }
}
