//! The token ids a drafter with a reduced vocabulary can propose.

use crate::model_spec::ModelSpec;

/// Ids a block of control tokens is assumed to span from the lowest EOS id on.
pub(crate) const DV_TAIL: u64 = 128;

/// Token ids of the draft vocabulary of `nvd` rows: the lowest ids (the tokenizer's merge
/// order puts frequent tokens first) and, when `nvd` is a proper subset of `spec.vocab` and
/// the control-token block starting at the lowest EOS id extends past row `nvd`, that block
/// in the last `DV_TAIL` rows (end-of-turn and reasoning tags are drafted often). When `nvd`
/// covers the whole vocabulary, every row is already present in id order, whatever the EOS
/// ids are.
pub fn draft_vocab_ids(spec: &ModelSpec, nvd: u64) -> Vec<i32> {
    let tail = spec
        .eos_token_ids
        .iter()
        .min()
        .map(|&e| e as u64)
        .filter(|&e| nvd < spec.vocab && nvd >= DV_TAIL && e + DV_TAIL > nvd && e < spec.vocab);
    match tail {
        Some(e0) => (0..nvd - DV_TAIL)
            .chain((e0..e0 + DV_TAIL).map(|id| id.min(spec.vocab - 1)))
            .map(|id| id as i32)
            .collect(),
        None => (0..nvd as i32).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::{draft_vocab_ids, DV_TAIL};
    use crate::model_spec::ModelSpec;

    fn dummy_spec(vocab: u64, eos_token_ids: Vec<i32>) -> ModelSpec {
        let cfg = format!(
            r#"{{"model_type":"qwen3","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
            "head_dim":32,"vocab_size":{vocab},"rms_norm_eps":1e-6,
            "rope_theta":1000000.0,"tie_word_embeddings":false}}"#
        );
        let mut spec = ModelSpec::from_config_json(&cfg).unwrap();
        spec.eos_token_ids = eos_token_ids;
        spec
    }

    #[test]
    fn full_vocabulary_stays_in_id_order_even_when_eos_is_in_last_127() {
        let vocab = 151_936u64;
        for eos in [vec![151_809], vec![151_900], vec![151_935]] {
            let spec = dummy_spec(vocab, eos.clone());
            let ids = draft_vocab_ids(&spec, vocab);
            assert_eq!(ids.len(), vocab as usize, "{eos:?}");
            assert_eq!(ids, (0..vocab as i32).collect::<Vec<i32>>(), "{eos:?}");
        }
    }

    #[test]
    fn proper_subset_still_places_late_eos_block_at_tail_and_clamps_to_last_id() {
        let vocab = 151_936u64;
        let nvd = 98_304u64;
        let spec = dummy_spec(vocab, vec![151_900]);
        let ids = draft_vocab_ids(&spec, nvd);
        let split = (nvd - DV_TAIL) as usize;
        assert_eq!(ids.len(), nvd as usize);
        assert_eq!(ids[split - 1], (split - 1) as i32);
        assert_eq!(ids[split], 151_900);
        assert_eq!(ids[nvd as usize - 1], (vocab - 1) as i32);
        assert_eq!(ids.iter().filter(|&&i| i == (vocab - 1) as i32).count(), 93);
    }
}
