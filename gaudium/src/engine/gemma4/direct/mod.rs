//! Gemma 4 on Direct-SCAL: the family's decode and prompt passes as prepared Direct programs,
//! with no Synapse graph.
//!
//! The engine reuses the family's description ([`super::G4Dims`]), its weight packer
//! ([`crate::engine::gemma4_packer::Gemma4Packer`]) and the attention, norm and readout kernels
//! the graph path launches, so a Direct K=0 run can be compared token for token with it. What is
//! new here is the HBM layout of a load ([`plan`]); the programs and the runtime follow.
//!
//! Layer math (every pass, `t` rows):
//! - `h = rmsnorm(x) w_in`; `q, k[, v] = W h`; per-head q/k norm with weights, RoPE, V the
//!   unweighted norm (of the keys when a global layer shares K and V); cache write.
//! - scores at scale 1 (f32), softmax over a sliding ring or per global chunk with a final
//!   combine; `core = P V`.
//! - `x2 = x + norm_pa(W_o core)`; `x' = x2 + norm_pf(W_down(gelu(W_gate n) * W_up n))` with
//!   `n = norm_post(x2)`; the optional per-layer input block; `x'' = x' * layer_scalar`.
//! - embed `bf16(embed[id] * bf16(sqrt(hid)))`; final norm; readout through the tied embedding;
//!   soft cap; the lowest index on ties.

pub(crate) mod kernels;
pub(crate) mod plan;
pub(crate) mod program;
mod audio;
mod batch;
mod block;
mod image;
mod media;
mod reuse;
pub(crate) mod runtime;
mod calibrate;
mod check;
mod codes;
mod draft;
mod engine;
mod taps;
pub(crate) mod worker;

pub use calibrate::calibrate;
pub(crate) use calibrate::{admit_calibration, calibration_bytes};
pub use check::check;
pub use engine::serving_bytes;
pub(crate) use engine::{admit_load, admitted_spec, serving_lanes};
pub use worker::{load, serve_worker};

/// Standalone text batches use the same one-lane and multi-lane owners as the worker.
pub fn run_cli(args: &[String]) -> Result<(), String> {
    use crate::engine::direct_owner::command::batch::Batch;
    use crate::engine::shared::spec::{SpecConfig, SpecMethod};
    crate::signals::run_direct_command(|| {
        let (mut assistant, mut widths) = (None, None);
        let batch = Batch::new("g4", 1, 64).parse(args, |b, flag, value| {
            match flag {
                "--draft-model" => assistant = Some(value()?.into()),
                "--draft-k" => widths = Some(Batch::widths(&value()?)?),
                _ => return Err(b.unknown(flag)),
            }
            Ok(())
        })?;
        if widths.is_some() && assistant.is_none() {
            return Err("--g4-direct-batch --draft-k requires --draft-model".into());
        }
        let spec = assistant.map(|draft_model| SpecConfig {
            method: SpecMethod::Assistant { draft_model },
            draft_k: widths.unwrap_or_else(|| vec![4]),
        });
        batch.text(spec, |cfg, h6| load(cfg, h6, None))
    })
}

#[cfg(test)]
mod tests {
    use super::super::vision::{self, run::G4vGeo, G4vDims, G4vKind};

    /// The image input of a load of the 12B (no tower) or the 31B whose largest image takes
    /// `budget` soft tokens.
    pub(super) fn geo(kind: G4vKind, budget: u64) -> G4vGeo {
        let cfg = if kind == G4vKind::Unified { vision::tests::UNIFIED_12B } else { vision::tests::TOWER_31B };
        let spec = vision::vision_spec(cfg, None, None).unwrap();
        G4vGeo { d: G4vDims::from_config_json(cfg).unwrap(), spec, max_n: budget, budget, max_tokens: budget, feat_cols: 0, pad_cols: 0 }
    }
}
