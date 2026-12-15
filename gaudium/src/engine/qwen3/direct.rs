//! Synchronous Direct target and speculative programs for the dense engine.
mod abi;
mod checkpoint;
mod clear;
mod layout;
mod product;
mod stream;
type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;
mod catalog;
mod image;
mod nic;
mod step;
use super::{ModelSpec, KV_CHUNK};
use crate::engine::qwen3::spec::{self, dspine::DSpineCfg};
use crate::synapse::graph::GraphBuilder;
fn graphs(s: &ModelSpec, dc: &DSpineCfg) -> Vec<(u32, GraphBuilder)> {
    // Select the replay nodes by their registered kind. Each ELF is
    // authenticated separately against the Direct catalog before use.
    let hs = [(spec::replay::GDNR_ELF.to_string(), String::new())];
    let mut graphs = vec![(1, super::build_decode_step_graph(s, KV_CHUNK, 1, &hs))];
    for w in [8, 16] {
        graphs.push((
            w,
            spec::build_spec_step_graph(s, KV_CHUNK, 1, w.into(), 16, Some(dc), &hs),
        ));
    }
    graphs
}
const LANES: [u32; 5] = [4096, 2048, 1024, 512, 256];
const TPC_ENGINES: u32 = 24;

// TODO(rusty-bends-overhaul): the cast's complete vectors exactly cover the input.
/// How the site cast walks `{k, rows}`: as `vectors` dense rows of `lanes` elements, a box of
/// `box_rows` of them per TPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CastShape {
    pub lanes: u32,
    pub vectors: u32,
    pub box_rows: u32,
}

/// The widest cast vector that divides `k`. The cast scale is one value, so any division of
/// the activation into equal vectors gives the same codes.
fn cast_shape(rows: u32, k: u32) -> Result<CastShape> {
    let lanes = LANES
        .into_iter()
        .find(|&l| k != 0 && k.is_multiple_of(l))
        .ok_or_else(|| format!("activation width {k} is not a positive multiple of 256"))?;
    let vectors = (k / lanes)
        .checked_mul(rows)
        .filter(|&v| v != 0)
        .ok_or_else(|| format!("cast of {rows} rows of {k} is empty or too large"))?;
    Ok(CastShape {
        lanes,
        vectors,
        box_rows: vectors.div_ceil(TPC_ENGINES),
    })
}

mod engine;
mod runtime;
pub use engine::{load, serving_bytes};
use engine::{Event, Load, Prepared, Request};
mod readout;
pub(crate) use engine::{descriptor, load_with_transport, request_widths, serving_plan};
pub use nic::nic_profile;
pub(crate) use nic::preflight;
pub(crate) use readout::Readout;
#[cfg(test)]
mod tests;
