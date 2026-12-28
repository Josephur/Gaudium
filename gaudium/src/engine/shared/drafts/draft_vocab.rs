//! The token ids a drafter with a reduced vocabulary can propose.

use crate::model_spec::ModelSpec;

/// Ids a block of control tokens is assumed to span from the lowest EOS id on.
pub(crate) const DV_TAIL: u64 = 128;

/// Token ids of the draft vocabulary of `nvd` rows: the lowest ids (the tokenizer's merge
/// order puts frequent tokens first) and, when it lies beyond them, the block of control tokens
/// that starts at the lowest EOS id (end-of-turn and reasoning tags are drafted often).
pub fn draft_vocab_ids(spec: &ModelSpec, nvd: u64) -> Vec<i32> {
    let tail = spec
        .eos_token_ids
        .iter()
        .min()
        .map(|&e| e as u64)
        .filter(|&e| nvd >= DV_TAIL && e + DV_TAIL > nvd && e < spec.vocab);
    match tail {
        Some(e0) => (0..nvd - DV_TAIL)
            .chain((e0..e0 + DV_TAIL).map(|id| id.min(spec.vocab - 1)))
            .map(|id| id as i32)
            .collect(),
        None => (0..nvd as i32).collect(),
    }
}
