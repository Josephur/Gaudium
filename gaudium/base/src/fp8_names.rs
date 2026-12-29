//! Pure FP8 matrix name predicates and dense-bias slot selection.

use std::collections::BTreeSet;
use g2cf_proto::mme_indirect::{fp8_143_bias, G2cfMmeSlotV2};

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
// TODO(rusty-bends-overhaul): every FP8 matrix has exactly one such site.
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

/// Select the V2 dense slot for a complete FP8-143 descriptor with BF16 output.
/// Relative to bias 7 on each input, the product scales by 2^(14 - a - b).
/// The caller must also audit the recipe and the next static register reload.
// TODO(rusty-bends-overhaul): One bias represents every channel exactly or the scale op stays.
pub fn dense_bias_slot(sa: f32, sb: &[f32]) -> Option<G2cfMmeSlotV2> {
    fn exponent(x: f32) -> Option<i32> {
        (x.is_normal() && x > 0.0 && x.to_bits() & 0x7f_ffff == 0)
            .then_some((x.to_bits() >> 23) as i32 - 127)
    }
    let (&first, rest) = sb.split_first()?;
    let power = exponent(sa)? + exponent(first)?;
    if rest.iter().any(|&scale| scale != first) {
        return None;
    }
    // Prefer the default activation bias whenever the weight bias alone suffices.
    [7, 11, 15, 3].into_iter().find_map(|a| {
        let b = u32::try_from(14 - power - a).ok()?;
        fp8_143_bias(a as u32, b, 0).ok().map(G2cfMmeSlotV2::dense_bias)
    })
}
