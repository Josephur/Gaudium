//! Optional resident FP8 expert matrices on top of the ordinary checkpoint
//! placement. The selected plans drive both upload and schedule binding.

use super::moe::MoeBlockConfig;
use super::weights::{DensePrecision, MoeLiveScan, V2Fp8WeightsPlan};
use super::wide::WideMoeScratchLayout;
use crate::engine::direct_load::UPLOAD_CHUNK;
use crate::engine::nemochonk::cards::placement::{
    plan_weight_upgrades, PlacementPlan, PlacementRequest, WeightUpgrade,
};
use crate::engine::nemochonk::spec::{FfnSpec, NemoChonkSpec};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2Placement {
    pub placement: PlacementPlan,
    pub weights: BTreeMap<usize, V2Fp8WeightsPlan>,
}

/// Use a request with checkpoint weights, as produced by PlacementRequest::from_spec.
/// Each supplied scan names a V2 block, its shared expert precision and the estimated
/// nanoseconds saved per step by expanding it. Zero keeps that block packed.
/// Host headroom is the available concurrent staging budget after other reservations.
// TODO(rusty-bends-overhaul): only the scanned FFN charge changes, with all other reservations and the largest scratch retained.
pub fn plan_v2_storage<'a>(
    spec: &NemoChonkSpec,
    mut request: PlacementRequest,
    layers: impl IntoIterator<Item = (&'a MoeLiveScan, DensePrecision, u64)>,
    host_available: u64,
) -> Result<V2Placement, String> {
    if request.blocks.len() != spec.blocks.len() {
        return Err("V2 placement block count differs from checkpoint".into());
    }
    let mut weights = BTreeMap::new();
    let mut upgrades = Vec::new();
    for (scan, precision, saved_ns) in layers {
        let idx = scan.block_idx;
        let block = spec.blocks.get(idx).ok_or("invalid V2 block index")?;
        let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
            return Err(format!("V2 storage requires an expert block at {idx}"));
        };
        let item = &mut request.blocks[idx];
        let expected_label = if block.kind.is_sparse_mqa() {
            "sparse_moe"
        } else {
            "gdp_moe"
        };
        if item.kind_label != expected_label
            || item.bytes.weights < block.weight_bytes().map_err(|e| e.to_string())?
        {
            return Err(format!(
                "expected checkpoint weight charge for V2 block {idx}"
            ));
        }
        let cfg = MoeBlockConfig::from_block_with_precision(spec, block, precision)?;
        let packed = V2Fp8WeightsPlan::from_scan(&cfg.weights_plan, scan)?;
        let bytes = &mut item.bytes;
        // Retain the original mixer, residual, alignment and any caller reserves.
        let original = moe.total_bytes().map_err(|e| e.to_string())?;
        bytes.weights = bytes
            .weights
            .checked_sub(original)
            .and_then(|v| v.checked_add(packed.total_bytes))
            .ok_or("V2 block weight byte overflow")?;
        let scratch = WideMoeScratchLayout::max_bytes_for_v2(
            &cfg,
            request.tile_rows.max(request.max_step_rows),
            false,
            packed.d_exp_live,
        )?;
        bytes.tile_scratch = bytes.tile_scratch.max(scratch);
        // The packed uploader holds a half-layer of packed outputs, temporary
        // codes, staging vectors and the complete overflow tables. Charge a
        // conservative bound even when live channels cluster in one half.
        let staging = packed
            .total_bytes
            .checked_mul(4)
            .and_then(|v| v.checked_add(packed.w2_ovf_w.bytes.checked_mul(8)?))
            .and_then(|v| v.checked_add(UPLOAD_CHUNK as u64))
            .ok_or("V2 packed staging overflow")?;
        bytes.host_upload_scratch = bytes.host_upload_scratch.max(staging);
        if saved_ns > 0 {
            let expanded = packed.expanded()?;
            upgrades.push(WeightUpgrade {
                block: idx,
                extra_bytes: expanded
                    .total_bytes
                    .checked_sub(packed.total_bytes)
                    .ok_or("V2 expanded layout smaller than packed")?,
                saved_ns,
                host_staging: expanded.base.host_upload_scratch,
                // The CPU writes directly to the final slices via upload_range.
                upload_hbm: 0,
            });
        }
        if weights.insert(idx, packed).is_some() {
            return Err(format!("duplicate V2 scan for block {idx}"));
        }
    }
    let (placement, chosen) = plan_weight_upgrades(&request, upgrades, host_available)?;
    for idx in chosen {
        let plan = weights.get_mut(&idx).ok_or("missing V2 storage plan")?;
        *plan = plan.expanded()?;
    }
    Ok(V2Placement { placement, weights })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::{
        pci::parse_pci_list,
        placement::{CardBudget, SpecPlacementOpts},
    };
    use crate::engine::nemochonk::experts::weights::V2Matrices;
    use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
    use crate::engine::w4::LiveExpertScan;
    use g2cf_exec::arena::Arena;

    #[test]
    fn expanded_layout_reloads_and_binds_only_with_full_budget() {
        let spec = nano_spec_for_tests();
        let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        let idx = block.block_idx;
        let dim = spec.moe.expert_hidden_dim as u32;
        let scan = MoeLiveScan {
            block_idx: idx,
            d_exp_orig: dim,
            d_exp_live: dim,
            total_w1_tiles: 0,
            total_w2_pairs: 0,
            scales_normal: [true; 2],
            min_live: dim,
            max_live: dim,
            sum_live: u64::from(dim) * spec.moe.num_experts,
            experts: vec![
                LiveExpertScan {
                    live_j: (0..dim as u16).collect(),
                    tiles_live: dim / 256,
                    pairs_live: dim / 2,
                    blk_off: (0..=dim as i32).step_by(32).collect(),
                    l_live4: dim,
                    w2_ovf_entries: 1,
                    w1_scales_normal: true,
                    w2_scales_normal: true,
                };
                spec.moe.num_experts as usize
            ],
            worth_compacting: false,
        };
        let mut req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: spec.default_state_opts(262_144, 1),
                max_step_rows: 4,
                tile_rows: 256,
                prefix_slots: 2,
                include_vision: true,
                include_mtp: true,
                kernel_code_bytes_per_card: 6 << 20,
                border_buffers: 2,
            },
            vec![CardBudget::test_hl225(
                parse_pci_list("43:00.0").unwrap().remove(0),
            )],
        )
        .unwrap();
        let plan = |req, ns| {
            plan_v2_storage(&spec, req, [(&scan, DensePrecision::Bf16, ns)], u64::MAX).unwrap()
        };
        let packed = plan(req.clone(), 0);
        let expanded = plan(req.clone(), 100);
        let layout = &expanded.weights[&idx];
        assert_eq!(*layout, packed.weights[&idx].expanded().unwrap());
        let backing = Arena::hbm(0x1001_6008_0000_0000, layout.total_bytes)
            .unwrap()
            .backing();
        let (_, spans) = layout.bind(backing).unwrap();
        let V2Matrices::Expanded { w1, w2 } = spans.matrices else {
            panic!()
        };
        assert_eq!(
            w1.bytes(),
            u64::from(layout.w1_total_tiles) * 256 * spec.moe.expert_latent_dim
        );
        assert_eq!(w1.bytes(), w2.bytes());
        assert!(!w1.overlaps(w2));
        assert!(!w2.overlaps(spans.w1_r1_scale));
        assert!(layout
            .bind(backing.subspan(0, layout.exp_meta.offset).unwrap())
            .is_err());
        let mut oversized = packed.weights[&idx].clone();
        oversized.w1_total_tiles = u32::MAX;
        assert!(oversized.expanded().is_err());
        req.cards[0].usable_hbm_bytes = expanded.placement.total_hbm_bytes;
        assert_eq!(plan(req.clone(), 100).weights, expanded.weights);
        req.cards[0].usable_hbm_bytes -= 1;
        assert_eq!(plan(req, 100).weights, packed.weights);
    }
}
