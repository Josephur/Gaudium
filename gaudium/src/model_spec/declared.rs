//! The weight format a checkpoint declares in the `quantization_config` of its `config.json`.

use super::types::ModelFamily;
use crate::json::JsonValue;

/// What a checkpoint says about its weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeclaredWeights {
    /// Nothing to act on: BF16 weights, or codes the family's own loader knows (NVFP4 of Inkling 2).
    Plain,
    /// `F8_E4M3` codes with their scales, as the FP8 packer reads them.
    Fp8,
    /// A format no loader reads, by the name the checkpoint gives it.
    Unread(String),
}

impl DeclaredWeights {
    /// The name of a format no loader reads.
    pub(crate) fn unread(self) -> Option<String> {
        match self {
            Self::Unread(name) => Some(name),
            Self::Plain | Self::Fp8 => None,
        }
    }
}

/// Reads the declaration of `root`. AutoRound and GPTQ have a reader of their own
/// (`engine/moe_autoround.rs`), which is asked first.
// TODO(rusty-bends-overhaul): `Fp8` only for a declaration of E4M3 codes, and every declaration that
// is neither those nor the family's own is `Unread`.
pub(crate) fn declared_weights(family: ModelFamily, root: &JsonValue) -> DeclaredWeights {
    use DeclaredWeights::*;
    let Some(declared) = root.get("quantization_config").filter(|q| q.as_object().is_some()) else { return Plain };
    let word = |key: &str| declared.get(key).and_then(JsonValue::as_str).map(str::to_ascii_lowercase);
    let (method, detail) = match word("quant_method") {
        None => return Unread("quantized (no quant_method)".into()),
        // the detail that tells what the codes are, and the only one read
        Some(m) if family == ModelFamily::Inkling2 => (m, word("quant_algo").map(|d| (d, "nvfp4"))),
        Some(m) if m == "compressed-tensors" => (m, Some((word("format").unwrap_or_else(|| "no format".into()), "float-quantized"))),
        Some(m) => (m, word("fmt").map(|d| (d, "e4m3"))),
    };
    let known = match family {
        ModelFamily::Inkling2 => method == "modelopt",
        _ => matches!(method.as_str(), "fp8" | "compressed-tensors"),
    };
    match detail {
        _ if !known => Unread(method),
        Some((said, read)) if said != read => Unread(format!("{method} ({said})")),
        _ if family == ModelFamily::Inkling2 => Plain,
        _ => Fp8,
    }
}
