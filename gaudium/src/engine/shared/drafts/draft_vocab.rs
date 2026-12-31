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
