//! The FP8 matrices of a Gemma 4 Direct load: one power-of-two scale per matrix
//! ([`fp8_onescale`]), quantised from the rows the packer puts in lane order.
//!
//! No kernel runs only to undo the scales. The query, key and value heads and both sublayer
//! outputs go through norms that a power of two does not change; the two MLP factors go into the
//! activation kernel, and the cast factors into the kernels that write a product's input.
//! The embedding table, which is the readout, the norms, the image embedder and the drafter stay
//! in BF16.
use super::plan::Mat;
use crate::engine::fp8_onescale::{layer_table, load_matrix, Fp8Files, LayerKb};
use crate::engine::fp8_pack::layer_act;
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::fp8::ActScale;
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The command that writes the table an FP8 load needs.
pub(super) const CALIBRATE: &str = "Gemma 4 Direct: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --g4-direct <h6>`";

/// What a load with FP8 matrices says about their measured quality (`docs/quality.md`).
pub(super) fn quality_note(fp8: bool) -> Option<&'static str> {
    fp8.then_some("FP8 weights: perplexity on plain text is 9.9 % above BF16's on 12B, 1.1 % on E4B and 0.1 % on E2B, and on replies in the chat template 0.5 % above on 12B and not above on the other two; 31B is not measured. BF16 is the default")
}

/// The cast exponents of layer `l` (attention input and output, MLP input and output). A prompt's
/// merge programs serve every global layer, so those layers cast their attention output by the
/// least of their exponents.
// TODO(rusty-bends-overhaul): every global layer has one attention-output exponent, at most its own.
fn exponents(act: &BTreeMap<String, ActScale>, d: &G4Dims, l: usize) -> std::result::Result<[i32; 4], String> {
    let mut ka = layer_act(act, l)?;
    if d.is_global(l) {
        for g in (0..d.n_layers).filter(|&g| d.is_global(g)) {
            ka[1] = ka[1].min(layer_act(act, g)?[1]);
        }
    }
    Ok(ka)
}

/// The factors of a layer whose attention input has the exponent `ka`, before its matrices are known.
/// The heads' values are normed without a weight: their factor ends there, also for the layers that
/// read them from another one. Such a layer has no key matrix, and no factor on its keys.
// TODO(rusty-bends-overhaul): the key and value factors of a layer without those matrices are one.
fn own(ka: i32) -> LayerKb {
    LayerKb { k: -ka, v: -ka, ..Default::default() }
}

/// Hands the codes of layer `l`'s matrices to `put` and returns the layer's scale table.
pub(super) fn layer(files: &Fp8Files, d: &G4Dims, l: usize, mats: &[(Mat, &str)], pk: &Gemma4Packer<'_>, put: &mut dyn FnMut(Mat, &[u8]) -> Result<()>) -> Result<Vec<u8>> {
    let ka = exponents(&files.act, d, l)?;
    let mut kb = own(ka[0]);
    for &(m, x) in mats {
        let name = format!("L{l}_{x}");
        let [n, k] = m.src.map(|v| v as usize);
        let (w8, e) = load_matrix(files.cache.as_deref(), &name, n, k, || pk.pack_weight(&name))?;
        put(m, w8.as_bytes()).map_err(|e| format!("{name}: {e}"))?;
        match x {
            "W_qg" => kb.q = e,
            "W_k" => kb.k = e,
            "W_v" => {}
            "W_o" => kb.o = e,
            "W_gate" => kb.mlp_gate = e,
            "W_up" => kb.mlp_up = e,
            "W_down" => kb.mlp_down = e,
            _ => return Err(format!("{name} is no FP8 matrix").into()),
        }
    }
    Ok(layer_table(l, ka, kb)?.iter().flat_map(|v| v.to_le_bytes()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::tests::b12;

    #[test]
    fn a_load_with_fp8_matrices_names_its_perplexity() {
        assert!(quality_note(true).unwrap().contains("plain text is 9.9 % above BF16's on 12B"));
        assert_eq!(quality_note(false), None);
    }

    /// A layer that reads another one's keys and values has no factor of its own for them: whatever
    /// its input scale, its table stays admissible.
    #[test]
    fn a_layer_without_keys_has_no_key_factor() {
        for ka in [-5, 0, 7] {
            let kb = LayerKb { q: 8, o: 7, mlp_gate: 6, mlp_up: 6, mlp_down: 7, ..own(ka) };
            assert!(layer_table(20, [ka, 2, 0, 3], kb).is_ok());
        }
    }

    #[test]
    fn global_layers_cast_their_attention_output_by_one_exponent() {
        let d = super::super::plan::dims(&b12()).unwrap();
        let act: BTreeMap<String, ActScale> = (0..d.n_layers)
            .flat_map(|l| ["h", "core", "h2", "m"].map(|s| (format!("L{l}_{s}"), ActScale { k: (l % 7) as i32, ..Default::default() })))
            .collect();
        let of = |l| exponents(&act, &d, l).unwrap();
        let global: Vec<usize> = (0..d.n_layers).filter(|&l| d.is_global(l)).collect();
        let least = global.iter().map(|l| (l % 7) as i32).min().unwrap();
        for l in 0..d.n_layers {
            let own = (l % 7) as i32;
            assert_eq!(of(l), [own, if d.is_global(l) { least } else { own }, own, own], "layer {l}");
        }
    }
}
