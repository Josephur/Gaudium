//! The groups an attention core over a long K/V cache is split into: `QK_g -> softmax_g -> PV_g`, so the MME
//! multiplies one group of chunks while the TPCs sweep another.

use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::TensorId;

pub use crate::engine::shared::kv::TILE_MAX;

/// Sizes of the chunk groups of an `nch`-chunk attention core split into at most `groups`.
pub fn chunk_groups(nch: u64, groups: u64) -> Vec<u64> {
    let ng = crate::decisions::attn_group_count(nch, groups);
    (0..ng)
        .map(|g| crate::decisions::attn_group_len(nch, groups, g))
        .collect()
}

/// Views of `src {d0, d1, NKV * nch}` per chunk group along the outermost axis (no copies).
#[allow(clippy::too_many_arguments)]
pub(super) fn group_views(
    gb: &mut crate::graph::GraphBuilder,
    src: TensorId,
    name: &str,
    dtype: SynDataType,
    d0: u64,
    d1: u64,
    nkv: u64,
    gsz: &[u64],
) -> Vec<TensorId> {
    if gsz.len() == 1 {
        return vec![src];
    }
    let parts: Vec<TensorId> = gsz
        .iter()
        .enumerate()
        .map(|(g, &n)| gb.add_intermediate(format!("{name}_v{g}"), dtype, &[d0, d1, nkv * n]))
        .collect();
    gb.op_split(format!("{name}_split"), src, &parts, 2);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_groups_cover_every_chunk_once() {
        assert_eq!(chunk_groups(1, 16), vec![1]);
        assert_eq!(chunk_groups(8, 16), vec![1; 8]);
        assert_eq!(chunk_groups(17, 16), vec![2, 2, 2, 2, 2, 2, 2, 2, 1]);
        assert_eq!(chunk_groups(20, 16), vec![2; 10]);
        assert_eq!(chunk_groups(64, 16), vec![4; 16]);
        assert_eq!(chunk_groups(64, 1), vec![64]);
        for nch in 1..=64u64 {
            for g in [1u64, 4, 8, 16] {
                let v = chunk_groups(nch, g);
                assert_eq!(v.iter().sum::<u64>(), nch);
                assert!(v.len() as u64 <= g);
            }
        }
    }
}
