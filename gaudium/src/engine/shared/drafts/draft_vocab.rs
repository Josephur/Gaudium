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
