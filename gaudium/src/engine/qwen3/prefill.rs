//! The groups an attention core over a long K/V cache is split into: `QK_g -> softmax_g -> PV_g`, so the MME
//! multiplies one group of chunks while the TPCs sweep another. With them the prefill options of a request file.

use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::TensorId;

pub use crate::engine::shared::kv::TILE_MAX;
pub use crate::engine::shared::prefill_opts::PrefillOpts;

/// Sizes of the chunk groups of an `nch`-chunk attention core split into at most `groups`.
pub fn chunk_groups(nch: u64, groups: u64) -> Vec<u64> {
    let ng = crate::verified::attn_group_count(nch, groups);
    (0..ng)
        .map(|g| crate::verified::attn_group_len(nch, groups, g))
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
    fn options_parse_and_reject() {
        assert_eq!(PrefillOpts::parse("").unwrap(), PrefillOpts::default());
        let o = PrefillOpts::parse("tile=256, groups=8,s16=1,profile").unwrap();
        assert_eq!(
            (o.tile, o.groups, o.s16, o.profile),
            (256, 8, Some(1), true)
        );
        let p = PrefillOpts::parse("stats,plain").unwrap();
        assert!(p.stats && !p.mme && !p.fastexp && p.tile == 256);
        assert!(PrefillOpts::parse("tile=100").is_err());
        assert_eq!(PrefillOpts::parse("tile=2048").unwrap().tile, 2048);
        assert!(PrefillOpts::parse("tile=4096").is_err());
        assert!(PrefillOpts::parse("s16=3").is_err());
        assert!(PrefillOpts::parse("warp=9").is_err());
    }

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

    #[test]
    fn wave_option_parses_and_plain_turns_it_off() {
        assert!(PrefillOpts::default().wave);
        assert!(!PrefillOpts::parse("wave=0").unwrap().wave);
        assert!(!PrefillOpts::parse("plain").unwrap().wave);
        assert!(PrefillOpts::parse("plain,wave=1").unwrap().wave);
    }
}
