//! Offline audit for Qwen4-35B-A3B, routed FP8 pack and BF16 KV.
//! Run with the pack directory, activation calibration file and optional decode recipes.

use gaudium::engine::fp8_graph::dense_bias_slot;
use gaudium::fp8::{cache_map_fp8, load_act_scales};
use gaudium::mme::recipe_map::parse_recipe_mme_activations;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let pack = args.next().ok_or("expected a pack directory")?;
    let act = load_act_scales(&args.next().ok_or("expected an activation scale file")?)?;
    let mut weights = BTreeMap::new();
    for (weight, k, n) in [
        ("W_qkvz", 2048, 12288),
        ("W_down", 512, 2048),
        ("W_qg", 2048, 8192),
        ("W_k", 2048, 512),
        ("W_v", 2048, 512),
    ] {
        let mut distinct = Vec::new();
        let (mut full, mut blocks, mut channels) = (0, 0, 0);
        for layer in 0..40 {
            let qsa = (layer + 1) % 4 == 0;
            match weight {
                "W_down" => {}
                "W_qkvz" if !qsa => {}
                "W_qg" | "W_k" | "W_v" if qsa => {}
                _ => continue,
            }
            let name = format!("L{layer}_{weight}");
            let (entry, site) = if weight == "W_down" {
                (format!("{name}_shared"), "ms")
            } else {
                (name.clone(), "h")
            };
            let site = format!("L{layer}_{site}");
            let scale = act.get(&site).ok_or_else(|| format!("missing {site}"))?;
            if !(-126..=126).contains(&scale.k) {
                return Err(format!("invalid cast scale for {site}").into());
            }
            let sa = scale.sa();
            let (_, sb) = cache_map_fp8(&pack, &entry, n, k)?
                .ok_or_else(|| format!("missing or mismatched cache entry {entry}"))?;
            if sb.len() != n || sb.iter().any(|x| !x.is_normal() || *x <= 0.0) {
                return Err(format!("invalid scales for {entry}").into());
            }
            let slot = dense_bias_slot(sa, &sb);
            full += usize::from(slot.is_some());
            if let Some(slot) = slot {
                println!("{name} candidate bias={:#x}", slot.fp8_bias);
            }
            let products = sb
                .iter()
                .map(|x| x.to_bits())
                .collect::<BTreeSet<_>>()
                .len();
            distinct.push(products);
            weights.insert(name, (weight, products));
            blocks += sb
                .chunks_exact(128)
                .filter(|s| dense_bias_slot(sa, s).is_some())
                .count();
            channels += sb
                .chunks_exact(1)
                .filter(|s| dense_bias_slot(sa, s).is_some())
                .count();
        }
        let total = distinct.len() * n;
        println!(
            "{weight} eligible {full}/{} matrices, {}..{} distinct scales, {blocks}/{} aligned groups of 128, {channels}/{total} channels",
            distinct.len(), distinct.iter().min().unwrap(), distinct.iter().max().unwrap(), total / 128,
        );
    }

    for path in args {
        let recipe = parse_recipe_mme_activations(&std::fs::read(&path)?)?;
        let mut counts = BTreeMap::new();
        for (name, _) in recipe.operand_b.iter().flatten() {
            *counts.entry(name.as_str()).or_insert(0) += 1;
        }
        // Each V2 slot supplies only one product scale, even on a split GEMM.
        // More distinct products than slots rules out replacing the scale op
        // independently of how the compiler partitions the output channels.
        let mut histogram = BTreeMap::new();
        let mut too_few = 0;
        for (name, &(kind, products)) in &weights {
            let &slots = counts
                .get(name.as_str())
                .ok_or_else(|| format!("missing {name}"))?;
            too_few += usize::from(slots < products);
            *histogram.entry((kind, slots)).or_insert(0) += 1;
        }
        println!(
            "{} insufficient slots {too_few}/{}, (weight, activations) counts {histogram:?}",
            path.display(),
            weights.len()
        );
    }
    Ok(())
}
