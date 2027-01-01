//! The token ids a drafter with a reduced vocabulary can propose.

use crate::decisions::{ds_draft_token, DS_DRAFT_TAIL};
use crate::model_spec::ModelSpec;

/// Ids a block of control tokens is assumed to span from the lowest EOS id on.
pub(crate) const DV_TAIL: u64 = DS_DRAFT_TAIL;

/// Token ids of the draft vocabulary of `nvd` rows: the lowest ids (the tokenizer's merge
/// order puts frequent tokens first) and, when it lies beyond them, the block of control tokens
/// that starts at the lowest EOS id (end-of-turn and reasoning tags are drafted often). A list of
/// the whole vocabulary is in id order: its readers take a row's number for its token.
pub fn draft_vocab_ids(spec: &ModelSpec, nvd: u64) -> Vec<i32> {
    let eos = spec.eos_token_ids.iter().min().map(|&e| e as u64);
    (0..nvd).map(|row| ds_draft_token(row, nvd, spec.vocab, eos) as i32).collect()
}

/// The name under which the FP8 form of a DSpine's readout is kept beside its checkpoint. Its key samples the matrix,
/// so it cannot tell two orders of the same rows apart. Up to #1518 a whole vocabulary whose lowest EOS id is among
/// the last 127 had its control tokens in the last rows: such an entry has the plain name, and a list in id order for
/// the same model has its own. Every other list is as it was and finds the entry it has.
pub(crate) fn readout_cache_name(spec: &ModelSpec, nvd: u64) -> &'static str {
    let last = |e: &i32| (spec.vocab.saturating_sub(DV_TAIL - 1)..spec.vocab).contains(&(*e as u64));
    if nvd == spec.vocab && nvd >= DV_TAIL && spec.eos_token_ids.iter().min().is_some_and(last) {
        "ds_W_lmd_in_order"
    } else {
        "ds_W_lmd"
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
