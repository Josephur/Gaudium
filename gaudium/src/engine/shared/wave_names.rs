//! Names the Synapse (Wave) recipes of more than one family agree on: slots of a batched step, kernels and weights.

/// Name prefix of slot `j`'s own tensors in a batched step.
pub fn slot_pfx(j: u64) -> String {
    format!("s{j}_")
}

/// The name prefixes of a batched step's tensors with `n` slots: none (the tensors every slot's
/// rows share), then each slot's own.
pub fn tap_prefixes(n: usize) -> Vec<String> {
    std::iter::once(String::new()).chain((0..n as u64).map(slot_pfx)).collect()
}

/// Kernel of the replay recurrence (served by the step glue library).
pub const GDNR_ELF: &str = "GAUDIUM_GDNR_ELF";

pub(crate) fn is_weight_or_table(name: &str) -> bool {
    if matches!(
        name,
        "embed_table"
            | "W_lm"
            | "w_final"
            | "norm_ones"
            | "rope_c"
            | "rope_s"
            | "zero_slot"
            | crate::engine::moe::GATE_CTL
    ) || crate::engine::lm_head::is_fp8_tensor(name)
    {
        return true;
    }
    if let Some(rest) = name.strip_prefix('L') {
        if let Some(sep) = rest.find('_') {
            if rest[..sep].chars().all(|c| c.is_ascii_digit()) && !rest[..sep].is_empty() {
                // [moe/fp8 hook] router, shared gate, FP8 weight scales and site cast scales
                if crate::engine::moe::is_ext_layer_weight(&rest[sep + 1..]) {
                    return true;
                }
                return matches!(
                    &rest[sep + 1..],
                    "w_in"
                        | "w_post"
                        | "W_qg"
                        | "W_k"
                        | "W_v"
                        | "qn_w"
                        | "kn_w"
                        | "W_qkvz"
                        | "W_ba"
                        | "conv_w"
                        | "conv_b"
                        | "A_log"
                        | "dt_bias"
                        | "norm_w"
                        | "W_o"
                        | "W_gate"
                        | "W_up"
                        | "W_down"
                );
            }
        }
    }
    false
}
