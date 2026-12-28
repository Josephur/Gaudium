//! The FP8 matrices of a Gemma 4 Direct load: one power-of-two scale per matrix
//! ([`fp8_onescale`]), quantised from the rows the packer puts in lane order.
//!
//! No kernel runs only to undo the scales. The query, key and value heads and both sublayer
//! outputs go through norms that a power of two does not change; the two MLP factors go into the
//! activation kernel, and the cast factors into the kernels that write a product's input.
//! The embedding table, which is the readout, the norms and the image embedder stay in BF16, and so does the
//! size's own drafter unless FP8 is asked for ([`draft_layer`]).
use super::plan::Mat;
use crate::engine::fp8_onescale::{layer_table, load_matrix, Codes, Fp8Files, LayerKb};
use crate::engine::fp8_pack::layer_act;
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::fp8::ActScale;
use crate::model_spec::ModelSpec;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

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
    (48, 3840, 9.9, "plain text"),
    (60, 5376, 1.2, "prose in its chat template behind 30,000 tokens (plain text not measured)"),
];

/// What was measured in chat use on the size that is above [`LIMIT`] on plain text
/// (`docs/measurements/gemma4-direct-fp8`, `docs/measurements/fp8-tasks`).
const CHAT_12B: &str = "On replies in the chat template it is 0.5 % above, and on 1,910 chat tasks FP8 scored 99.72 % of BF16's score (95 % range 99.01 to 100.44 %)";

/// What a load with FP8 matrices says about their measured quality.
// TODO(rusty-bends-overhaul): an FP8 load above LIMIT always warns and recommends BF16 for the text it is
// above it on, and one never measured recommends BF16 for everything.
pub(super) fn quality_note(spec: &ModelSpec) -> Option<String> {
    spec.fp8_weights.then(|| match MEASURED.iter().find(|m| (m.0, m.1) == (spec.n_layers, spec.hidden)) {
        Some((_, _, above, text)) if *above > LIMIT => format!(
            "WARNING: FP8 weights miss our accuracy limit on {text} with this model, BF16 is recommended for it: perplexity there is {above} % above BF16's (limit {LIMIT} %). {CHAT_12B}"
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
    coded(files.cache.as_deref(), &format!("L{l}"), l, ka, mats, &|name| pk.pack_weight(name), put)
}

/// [`layer`] for layer `l` of the drafter, whose cast exponents come from its own weights
/// ([`draft_scales`](crate::engine::draft_scales)): no text is read for them, and nothing is kept.
/// `w` gives its weights by name.
pub(super) fn draft_layer(l: usize, mats: &[(Mat, &str)], w: &dyn Fn(&str) -> std::result::Result<Vec<u8>, String>, put: &mut dyn FnMut(&str, Mat, Codes) -> Result<()>) -> Result<Vec<u8>> {
    let [w_in, w_pf, gate, up] = ["w_in", "w_pf", "W_gate", "W_up"].map(|x| w(&format!("gd{l}_{x}")));
    let (w_in, w_pf, gate, up) = (w_in?, w_pf?, gate?, up?);
    // (it attends the target's values, which are normed)
    let sizes = crate::engine::draft_scales::Layer { attention: (&w_in, None), values: None, mlp: (&w_pf, None), gate: &gate, up: &up };
    let ka = sizes.scales().map_err(|e| format!("Gemma 4 drafter layer {l}: {e}"))?.map(|s| s.log2() as i32);
    coded(None, &format!("gd{l}"), l, ka, mats, &|name| w(name).map(Cow::Owned), put)
}

/// The codes of `mats`, matrices of the layer whose names start with `prefix`, and its scale table for the
/// cast exponents `ka`.
fn coded<'a>(
    cache: Option<&Path>,
    prefix: &str,
    l: usize,
    ka: [i32; 4],
    mats: &[(Mat, &str)],
    source: &dyn Fn(&str) -> std::result::Result<Cow<'a, [u8]>, String>,
    put: &mut dyn FnMut(&str, Mat, Codes) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut kb = own(ka[0]);
    for &(m, x) in mats {
        let name = format!("{prefix}_{x}");
        let [n, k] = m.src.map(|v| v as usize);
        let (w8, e) = load_matrix(cache, &name, n, k, || source(&name))?;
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
    fn an_fp8_load_that_misses_the_limit_recommends_bf16_for_that_text() {
        let note = |mut spec: ModelSpec| {
            assert_eq!(quality_note(&spec), None, "BF16 says nothing");
            spec.fp8_weights = true;
            quality_note(&spec).unwrap()
        };
        let text = note(b12());
        assert_eq!(text, "WARNING: FP8 weights miss our accuracy limit on plain text with this model, BF16 is recommended for it: \
            perplexity there is 9.9 % above BF16's (limit 3 %). On replies in the chat template it is 0.5 % above, and on 1,910 chat tasks \
            FP8 scored 99.72 % of BF16's score (95 % range 99.01 to 100.44 %)");
        // (the sentence on chat use is that of the only size above the limit)
        assert_eq!(MEASURED.iter().filter(|m| m.2 > LIMIT).map(|m| (m.0, m.1)).collect::<Vec<_>>(), [(b12().n_layers, b12().hidden)]);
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

    /// A drafter's codes and scale table come from its BF16 weights alone, and give them back.
    #[test]
    fn an_fp8_drafter_layer_is_made_from_its_own_weights() {
        use crate::fp8::{bf16_to_f32, e4m3_to_f32, f32_to_bf16_rne};
        use g2cf_exec::arena::Arena;
        let (hid, inter, heads) = (64u32, 256u32, 128u32);
        let bf16 = |n: u32, at: &dyn Fn(u32) -> f32| (0..n).flat_map(|i| f32_to_bf16_rne(at(i)).to_le_bytes()).collect::<Vec<u8>>();
        // powers of two, which FP8 holds as they are
        let entry = |i: u32| [0.5, -0.25, 0.125, -0.0625, 0.25][(i % 5) as usize];
        let sizes = |x: &str| match x {
            "W_qg" => [heads, hid],
            "W_o" => [hid, heads],
            "W_down" => [hid, inter],
            _ => [inter, hid],
        };
        let w = |name: &str| match name.strip_prefix("gd1_").ok_or("another layer")? {
            "w_in" => Ok(bf16(hid, &|_| 4.0)),
            "w_pf" => Ok(bf16(hid, &|_| 16.0)),
            x if x.starts_with("W_") => Ok(bf16(sizes(x).iter().product(), &entry)),
            x => Err(format!("{x} was asked for")),
        };
        let mats = ["W_qg", "W_o", "W_gate", "W_up", "W_down"].map(|x| {
            let [n, k] = sizes(x);
            (Mat { span: Arena::hbm(super::super::plan::PLAN_BASE, 1 << 20).unwrap().backing(), n, k, src: [n, k], fp8: true }, x)
        });
        let mut seen = Vec::new();
        let table = draft_layer(1, &mats, &w, &mut |name, _, codes| {
            seen.push(name.to_string());
            let held = w(name)?;
            let scale = codes.as_bytes().iter().zip(held.as_chunks::<2>().0).map(|(&c, &x)| e4m3_to_f32(c) / bf16_to_f32(u16::from_le_bytes(x)));
            let all: Vec<f32> = scale.collect();
            assert!(all[0].log2().fract() == 0.0 && all.iter().all(|s| *s == all[0]), "{name}");
            Ok(())
        });
        let table: Vec<f32> = table.unwrap().as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x)).collect();
        assert_eq!(seen, ["gd1_W_qg", "gd1_W_o", "gd1_W_gate", "gd1_W_up", "gd1_W_down"]);
        use crate::engine::fp8_onescale::sidx;
        // norms of 4 and of 16, and values of the usual size 1
        assert_eq!([sidx::ATTN_IN, sidx::AO, sidx::MLP_IN].map(|i| table[i as usize]), [0.125, 0.5, 0.03125]);
        assert!(draft_layer(0, &mats, &w, &mut |_, _, _| Ok(())).is_err());
    }
}
