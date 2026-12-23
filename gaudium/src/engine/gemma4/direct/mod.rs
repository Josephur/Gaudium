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
//!
//! The matrix engine's packed full-K walk needs K in `4096..=32768` and N a multiple of 512, so
//! hidden widths outside that (3,840 for 12B) run zero-padded: see [`plan::pad_k`].

pub(crate) mod kernels;
pub(crate) mod plan;
pub(crate) mod program;
mod image;
mod reuse;
pub(crate) mod runtime;
mod check;
mod engine;
mod taps;
pub(crate) mod worker;

pub use check::check;
pub use engine::serving_bytes;
pub use worker::{load, serve_worker};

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
