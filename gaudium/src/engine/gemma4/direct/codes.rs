//! The FP8 matrices of a Gemma 4 Direct load: one power-of-two scale per matrix
//! ([`fp8_onescale`]), quantised from the rows the packer puts in lane order.
//!
//! No kernel runs only to undo the scales. The query, key and value heads and both sublayer
//! outputs go through norms that a power of two does not change; the two MLP factors go into the
//! activation kernel, and the cast factors into the kernels that write a product's input.
//! The embedding table, which is the readout, the norms, the image embedder and the drafter stay
//! in BF16.
use super::plan::Mat;
use crate::engine::fp8_onescale::{layer_table, load_matrix, Codes, Fp8Files, LayerKb};
use crate::engine::fp8_pack::layer_act;
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::fp8::ActScale;
use crate::model_spec::ModelSpec;
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The command that writes the table an FP8 load needs.
pub(super) const CALIBRATE: &str = "Gemma 4 Direct: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --g4-direct <h6>`";

/// Perplexity a load may add over BF16 weights, in percent (`docs/quality.md`).
const LIMIT: f64 = 3.0;

/// The measured perplexity of FP8 weights above BF16's, in percent, on the text where a model of
/// so many layers of such a width does worst, of those it was measured on (`docs/quality.md`).
const MEASURED: [(u64, u64, f64, &str); 4] = [
    (35, 1536, 0.1, "plain text"),
    (42, 2560, 1.1, "plain text"),
    (48, 3840, 9.9, "plain text; 0.5 % on replies in the chat template"),
    (60, 5376, 1.2, "prose in its chat template behind 30,000 tokens (plain text not measured)"),
];

/// What a load with FP8 matrices says about their measured quality.
// TODO(rusty-bends-overhaul): an FP8 load above LIMIT, or never measured, always recommends BF16.
pub(super) fn quality_note(spec: &ModelSpec) -> Option<String> {
    spec.fp8_weights.then(|| match MEASURED.iter().find(|m| (m.0, m.1) == (spec.n_layers, spec.hidden)) {
        Some((_, _, above, text)) if *above > LIMIT => format!(
            "WARNING: FP8 weights are below our accuracy limit on this model, BF16 is recommended: perplexity is {above} % above BF16's on {text} (limit {LIMIT} %)"
        ),
        Some((_, _, above, text)) => format!("FP8 weights: perplexity is {above} % above BF16's on {text}, within our limit of {LIMIT} %"),
        None => "FP8 weights: accuracy not measured on this model, BF16 is recommended".into(),
    })
}

/// A prompt's merge programs serve every global layer, so the output matrices of all of them have
/// one format: BF16 if the table keeps one of them in it.
// TODO(rusty-bends-overhaul): the output matrices of the global layers are all FP8 or all BF16.
pub(super) fn keep_whole_merges(d: &mut G4Dims) {
    let global: Vec<usize> = (0..d.n_layers).filter(|&l| d.is_global(l)).collect();
    if global.iter().any(|&l| d.fp8 && !d.fp8_matrix(l, "W_o")) {
        d.bf16_sites.extend(global.iter().map(|l| format!("L{l}_core")));
    }
}

/// The cast exponents of layer `l` (attention input and output, MLP input and output), 0 for an
/// input that is not cast. A prompt's merge programs serve every global layer, so those layers cast
/// their attention output by the least of their exponents.
// TODO(rusty-bends-overhaul): every global layer has one attention-output exponent, at most its own.
fn exponents(act: &BTreeMap<String, ActScale>, d: &G4Dims, l: usize) -> std::result::Result<[i32; 4], String> {
    let mut ka = layer_act(act, l)?;
    if d.is_global(l) {
        for g in (0..d.n_layers).filter(|&g| d.is_global(g)) {
            ka[1] = ka[1].min(layer_act(act, g)?[1]);
        }
    }
    for (k, what) in ka.iter_mut().zip(["W_qg", "W_o", "W_gate", "W_down"]) {
        if !d.fp8_matrix(l, what) {
            *k = 0;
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
pub(super) fn layer(files: &Fp8Files, d: &G4Dims, l: usize, mats: &[(Mat, &str)], pk: &Gemma4Packer<'_>, put: &mut dyn FnMut(&str, Mat, Codes) -> Result<()>) -> Result<Vec<u8>> {
    let ka = exponents(&files.act, d, l)?;
    let mut kb = own(ka[0]);
    for &(m, x) in mats {
        let name = format!("L{l}_{x}");
        let [n, k] = m.src.map(|v| v as usize);
        let (w8, e) = load_matrix(files.cache.as_deref(), &name, n, k, || pk.pack_weight(&name))?;
        put(&name, m, w8)?;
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
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    #[test]
    fn an_fp8_load_below_the_limit_recommends_bf16() {
        let note = |mut spec: ModelSpec| {
            assert_eq!(quality_note(&spec), None, "BF16 says nothing");
            spec.fp8_weights = true;
            quality_note(&spec).unwrap()
        };
        let text = note(b12());
        assert!(text.contains("below our accuracy limit") && text.contains("BF16 is recommended") && text.contains("9.9 %"), "{text}");
        for spec in [e2b(), e4b(), b31()] {
            let text = note(spec);
            assert!(text.contains("within our limit") && !text.contains("recommended"), "{text}");
        }
        let text = note(ModelSpec { n_layers: 7, ..b12() });
        assert!(text.contains("accuracy not measured") && text.contains("BF16 is recommended"), "{text}");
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
        let d = G4Dims { fp8: true, ..d };
        let of = |l| exponents(&act, &d, l).unwrap();
        let global: Vec<usize> = (0..d.n_layers).filter(|&l| d.is_global(l)).collect();
        let least = global.iter().map(|l| (l % 7) as i32).min().unwrap();
        for l in 0..d.n_layers {
            let own = (l % 7) as i32;
            assert_eq!(of(l), [own, if d.is_global(l) { least } else { own }, own, own], "layer {l}");
        }
        // Inputs of BF16 matrices are not cast, and the global layers keep one format between them.
        let mut d = G4Dims { fp8: true, bf16_sites: ["L2_h".into(), "L2_h2".into(), format!("L{}_core", global[1])].into(), ..d };
        keep_whole_merges(&mut d);
        assert_eq!(exponents(&act, &d, 2).unwrap(), [0, 2, 0, 0]);
        assert!(global.iter().all(|&l| !d.fp8_matrix(l, "W_o") && d.fp8_matrix(l, "W_qg") && exponents(&act, &d, l).unwrap()[1] == 0));
        assert!((0..d.n_layers).filter(|&l| !d.is_global(l)).all(|l| d.fp8_matrix(l, "W_o")));
    }
}
