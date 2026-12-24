//! Duration estimates of one wide prompt section's calls for the shared list
//! schedule (`engine::direct_list`), which reissues them in a faster order.
use super::{abi::Texts, Call, NodeIoView, Operation, Result, Section};
pub(super) use crate::engine::direct_list::{merge_pair, schedule, schedule_timed};
use std::ops::Range;


// Microseconds per megabyte of operands, from queue traces of the 512-row
// FP8 layer, plus half a microsecond for every launch.
fn kernel(file: &str, bytes: u64) -> u64 {
    let per_mb = match file.trim_end_matches(".o").trim_end_matches("_gaudi2") {
        "direct_chscale" => 0.55,
        "direct_prompt_prepa" => 1.55,
        "gdn_prepb" => 0.86,
        "gdn_batch_gate" => 31.5,
        "gdn_relayout" => 0.33,
        "gdn_batch_coeff" => 0.46,
        "gdn_solve" => 0.62,
        "direct_f32_add" => 0.41,
        "direct_f32_state" => 0.40,
        "gdn_posta" => 0.95,
        "direct_prompt_postb" => 0.63,
        "add_norm_fp8" => 1.11,
        "direct_swiglu" => 0.99,
        "add_norm_fp8y" => 0.98,
        _ => 0.7,
    };
    5 + (per_mb * bytes as f64 / 1e5) as u64
}

// Dense FP32 products run faster on wider tiles.
fn dense(count: u32, [m, k, n]: [u32; 3]) -> u64 {
    let wide = [m, k, n].iter().filter(|&&d| d >= 128).count();
    let tflops = match wide {
        3 => 57.0,
        2 => 40.0,
        _ => 30.0,
    };
    let flops = 2.0 * f64::from(count) * f64::from(m) * f64::from(k) * f64::from(n);
    10 + (flops / (tflops * 1e12) * 1e7) as u64
}

/// Mark every section of at least `min` calls for a list schedule and
/// estimate each call. A fused call has several source nodes; charge it
/// only once. A section that routes experts keeps its order: its route words are placed by the
/// descriptors before each pass (`experts::place`).
// TODO(rusty-bends-overhaul): no product moves past a pass of experts once its words are placed.
pub(super) fn estimate(
    parts: &mut [Section],
    nodes: &[NodeIoView<'_>],
    bounds: &[(usize, Range<usize>)],
    texts: &Texts,
    min: usize,
) -> Result<()> {
    if nodes.len() != bounds.len() {
        return Err("incomplete prompt call map".into());
    }
    for p in parts.iter_mut().filter(|p| p.len() >= min && p.routed() == 0) {
        p.list = true;
        p.cost = vec![0; p.len()];
    }
    for (n, (i, range)) in nodes.iter().zip(bounds) {
        let part = &mut parts[*i];
        if !part.list {
            continue;
        }
        // One projection may lower to several products. Share its
        // arithmetic by descriptor count.
        let matrix = matches!(n.guid, "gemm" | "batch_gemm" | "fp8_gemm_bf16");
        let flops = match (matrix, n.inputs.first(), n.outputs.first()) {
            (true, Some(x), Some(y)) => {
                let k = *x.dims.first().ok_or("matrix rank")? as f64;
                let out: f64 = y.dims.iter().map(|&d| d as f64).product();
                2.0 * k * out
            }
            _ => 0.0,
        };
        let rate = if n.guid == "fp8_gemm_bf16" { 830e12 } else { 400e12 };
        let tiles: u32 = range.clone().map(|j| part.calls[j].tiles()).sum();
        for j in range.clone() {
            let us = match &part.calls[j] {
                Call::Project(Operation::DenseF32(d)) => dense(d.count(), d.dimensions()),
                Call::Project(Operation::Gemm(g)) if flops > 0.0 && tiles > 0 => {
                    let share = f64::from(g.tile_count()) / f64::from(tiles);
                    15 + (flops * share / rate * 1e7) as u64
                }
                Call::Project(_) => 20,
                Call::Kernel(slot, io) => {
                    let file = texts.programs.get(*slot).ok_or("unknown kernel")?.file;
                    kernel(file, io.iter().map(|t| t.buffer.bytes()).sum())
                }
                Call::Routed(..) | Call::Waiting(_) => 20,
                Call::Expert(_, io, _) => kernel("experts", io.iter().map(|t| t.buffer.bytes()).sum()),
                Call::Cast(_, _, io) => kernel("cast", io.iter().map(|t| t.buffer.bytes()).sum()),
            };
            let us = u32::try_from(us).map_err(|_| "estimate overflow")?;
            part.cost[j] = part.cost[j].max(us);
        }
    }
    for p in parts.iter_mut().filter(|p| p.list) {
        for c in &mut p.cost {
            *c = (*c).max(1);
        }
    }
    Ok(())
}

