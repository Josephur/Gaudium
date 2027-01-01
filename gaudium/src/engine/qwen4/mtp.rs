//! Native Multi-Token Prediction (MTP) drafter for Qwen4-MoE (`--spec mtp`).
//!
//! Uses the target checkpoint's own `mtp.*` tensors (`mtp.layers.0.*`, `mtp.pre_fc_norm_*`,
//! `mtp.fc_*`, `mtp.hyper_connection_mixer.*`):
//!
//! ```text
//! row at position p:
//!   R_mtp = W_fc_h . hc_norm(R_last[p]) + broadcast_S(W_fc_e . rms_norm(embed(tok[p + 1])))
//!        -> mtp.layers.0 (4-stream HC + QSA full attention + routed MoE) -> R_mtp_out
//!        -> mtp.hyper_connection_mixer -> lm_head (or draft vocab) -> argmax = draft for tok[p + 2]
//! ```
//!
//! This module holds the limits and names both the server and the engine read: the checked
//! options ([`Q4MtpCfg`]) and which buffers belong to the head. The passes on the card are in
//! `direct/draft`. The drafter only proposes: the target verify decides every emitted token,
//! preserving token-identity to K=0.

use super::packer::is_q4_weight_or_table;
use crate::core::qwen4::{
    q4_mtp_slack_rows_checked, validate_q4_mtp_draft_vocab, validate_q4_mtp_drafts,
    validate_q4_mtp_layers,
};
use crate::model_spec::ModelSpec;

/// Maximum MTP layers wired by the Qwen4 engine (`mtp.layers.0`).
pub const Q4_MTP_MAX_LAYERS: u64 = 1;
/// Fresh-window slot count (`NF`, multiple of 256 for `gaudium_attn_softmax_fresh`).
pub const Q4_MTP_FRESH_SLOTS: u64 = 256;
/// Maximum drafts chained per step.
pub const Q4_MTP_MAX_DRAFTS: u64 = 15;
/// Default adaptive verify widths for Qwen4-MoE `--spec mtp`.
pub(crate) const Q4_MTP_DEFAULT_WIDTHS: [u64; 2] = [1, 2];

/// Exact Qwen4 MTP global weight / constant table names.
const Q4_MTP_GLOBALS: &[&str] = &[
    "mtp_w_e",
    "mtp_w_h",
    "mtp_W_fc_e",
    "mtp_W_fc_h",
    "mtp_F_hc_norm_w",
    "mtp_F_hc_W_dn",
    "mtp_F_hc_W_up",
    "mtp_fpos",
    "mtp_fz_k",
    "mtp_fz_v",
    "mtp_fz_ik",
    "mtp_W_lmd",
    "mtp_dv_ids",
    "mtp_zero",
];

/// Whether `name` is an MTP KV or QSA indexer cache tensor (`BufKind::Kv`).
pub(crate) fn is_q4_mtp_kv(name: &str) -> bool {
    matches!(name, "M_kcache" | "M_vcache" | "M_ikcache" | "M_ibcache")
}

/// Whether `name` is an MTP weight or constant table (`BufKind::Weight`).
pub(crate) fn is_q4_mtp_weight(name: &str) -> bool {
    if Q4_MTP_GLOBALS.contains(&name) {
        return true;
    }
    name.strip_prefix("M_")
        .is_some_and(|s| is_q4_weight_or_table(&format!("L0_{s}")))
}

/// Validated Qwen4 MTP configuration resolved before touching the card.
#[derive(Debug, Clone)]
pub struct Q4MtpCfg {
    /// Verify widths, narrowest first (every `k` passes `q4_mtp_drafts_fit`).
    pub widths: Vec<u64>,
    /// Drafts produced per step (`*widths.last()`, so any listed width can run next).
    pub kd: u64,
    /// Draft vocabulary rows (`0` = full `lm_head`).
    pub nvd: u64,
    /// Position slack rows past `max_ctx` (`decisions::q4_mtp_slack_rows(kd)`).
    pub slack_rows: u64,
}

impl Q4MtpCfg {
    /// Checks the checkpoint's MTP geometry, requested widths (`draft_k`), and draft vocabulary.
    pub fn validate(spec: &ModelSpec, draft_k: &[u64], nvd: u64) -> Result<Self, String> {
        let q4 = spec
            .qwen4
            .as_ref()
            .ok_or_else(|| "Qwen4-MoE --spec mtp: missing Qwen4Spec".to_owned())?;
        validate_q4_mtp_layers(q4.mtp_num_hidden_layers, Q4_MTP_MAX_LAYERS)?;
        if (q4.mtp_rope_theta - spec.rope_theta).abs() > 1e-6 * spec.rope_theta.abs().max(1.0) {
            return Err(format!(
                "Qwen4-MoE --spec mtp: MTP rope_theta ({}) differs from trunk rope_theta ({})",
                q4.mtp_rope_theta, spec.rope_theta
            ));
        }
        validate_q4_mtp_draft_vocab(nvd, spec.vocab)?;

        let mut widths: Vec<u64> = if draft_k.is_empty() {
            Q4_MTP_DEFAULT_WIDTHS.to_vec()
        } else {
            draft_k.to_vec()
        };
        for &k in &widths {
            validate_q4_mtp_drafts(k, Q4_MTP_MAX_DRAFTS, Q4_MTP_FRESH_SLOTS)?;
        }
        widths.sort_unstable();
        widths.dedup();
        let kd = *widths
            .last()
            .ok_or_else(|| "Qwen4-MoE --spec mtp: no verify width configured".to_owned())?;
        let slack_rows = q4_mtp_slack_rows_checked(kd)
            .ok_or_else(|| format!("Qwen4-MoE --spec mtp: position slack overflow for K={kd}"))?;
        // Normalize full-vocab nvd to 0 so the graph shares `W_lm` without copying it.
        let nvd = if nvd == spec.vocab { 0 } else { nvd };
        Ok(Self {
            widths,
            kd,
            nvd,
            slack_rows,
        })
    }
}
