//! Which matrices of a model are stored as FP8, by their names.

use std::collections::BTreeSet;

/// Weight-name suffixes of the matrices stored as FP8 when a graph runs FP8 weights.
pub const FP8_MATRIX_SUFFIXES: [&str; 8] = [
    "W_qkvz", "W_o", "W_gate", "W_up", "W_down", "W_qg", "W_k", "W_v",
];

/// The matrices of a layer's feed-forward block, and the sites they read.
pub const MLP_MATRICES: [&str; 3] = ["W_gate", "W_up", "W_down"];
pub const MLP_SITES: [&str; 3] = ["h2", "m", "ms"];

/// Splits a layer tensor name into its layer index and suffix: `"L12_W_o"` -> `(Some(12), "W_o")`,
/// the generic per-layer prefill form `"L_W_o"` -> `(None, "W_o")`. `None` for any other name.
pub fn split_layer_name(name: &str) -> Option<(Option<usize>, &str)> {
    // the second-half body of a two-body prefill recipe names its (generic) layer `G_`
    if let Some(suffix) = name.strip_prefix("G_") {
        return Some((None, suffix));
    }
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let (digits, suffix) = (&rest[..sep], &rest[sep + 1..]);
    if digits.is_empty() {
        return Some((None, suffix));
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok(), suffix))
}

/// Is `name` (`L<l>_<what>` or `L_<what>`) one of the matrices an FP8 graph stores as `fp8_143`?
pub fn is_fp8_matrix(name: &str) -> bool {
    split_layer_name(name).is_some_and(|(_, what)| FP8_MATRIX_SUFFIXES.contains(&what))
}

/// The site whose scale the matrices of `suffix` depend on, as a table that keeps matrices in BF16
/// is read: the feed-forward block is one unit, named by its input `h2`.
pub fn kept_site(suffix: &str) -> Option<&'static str> {
    match suffix {
        "W_qkvz" | "W_qg" | "W_k" | "W_v" => Some("h"),
        "W_o" => Some("core"),
        "W_gate" | "W_up" | "W_down" => Some("h2"),
        _ => None,
    }
}

/// Is matrix `name` (`L3_W_o`) one of those whose site is in `sites`?
// TODO(proof #1217): every FP8 matrix has exactly one such site.
pub fn kept_in_bf16(sites: &BTreeSet<String>, name: &str) -> bool {
    !sites.is_empty()
        && matches!(split_layer_name(name), Some((Some(l), s)) if kept_site(s).is_some_and(|k| sites.contains(&format!("L{l}_{k}"))))
}

/// Activation site suffix (`"h2"` or `"core"`) whose static dequant scale `sa` is pre-folded
/// into a matrix's effective per-channel scale `<W>_eff` (`sa * sb[n]` in 128-lane `lane256`
/// order), or `None` for matrices without a fused downstream consumer.
pub fn fp8_eff_site(matrix_suffix: &str) -> Option<&'static str> {
    match matrix_suffix {
        "W_gate" | "W_up" => Some("h2"),
        "W_o" => Some("core"),
        _ => None,
    }
}
