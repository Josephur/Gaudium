//! Penalties and token bias: which token ids count and whether a request leaves anything to choose.

/// What a request's logit_bias says about one token: nothing, an additive bias, or a ban.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenBias {
    PbNone,
    PbAdd,
    PbBan,
}

/// A token id names a row of the vocabulary (a logit_bias key, a generated token a count indexes).
#[inline]
pub fn pen_token_in_vocab(id: u64, vocab: u64) -> bool {
    ((id) < (vocab))
}

/// A request's bans leave the model at least one token to emit (`banned` = distinct banned ids,
/// every one inside the vocabulary).
#[inline]
pub fn pen_bans_leave_tokens(banned: u64, vocab: u64) -> bool {
    ((banned) < (vocab))
}

/// penalised:    the request carries penalties or a logit_bias
/// path_applies: the decode path applies them at every position it picks a token for
#[inline]
pub fn pen_path_allowed(penalised: bool, path_applies: bool) -> bool {
    (((!(penalised))) || (path_applies))
}

/// A token the penalised pick returned may be emitted.
#[inline]
pub fn pen_emit_ok(tok: u64, vocab: u64, bias: PenBias) -> bool {
    match bias {
        PenBias::PbNone => pen_token_in_vocab(tok, vocab),
        PenBias::PbAdd => pen_token_in_vocab(tok, vocab),
        PenBias::PbBan => false,
    }
}

/// total:      tokens the request's count ledger holds
/// seq_index:  sequence index of the token about to be picked
/// prompt_len: prompt tokens (the first generated token has sequence index prompt_len)
/// The ledger may penalise the position only when it holds exactly the generated tokens before it.
#[inline]
pub fn pen_counts_match(total: u64, seq_index: u64, prompt_len: u64) -> bool {
    ((((prompt_len) <= (seq_index))) && (((total) == ((seq_index).saturating_sub(prompt_len)))))
}

/// One token's count after an emission: raised when the emitted token is that token.
#[inline]
pub(crate) fn pen_count_bump(count: u64, hit: bool) -> u64 {
    match hit {
        true => (1_u64).checked_add(count).expect("a number past 64 bits"),
        false => count,
    }
}

#[inline]
pub fn pen_count_add(count: u64, id: u64, tok: u64) -> u64 {
    pen_count_bump(count, ((id) == (tok)))
}

/// The ledger's total after one more emitted token.
#[inline]
pub fn pen_total_add(total: u64) -> u64 {
    (1_u64).checked_add(total).expect("a number past 64 bits")
}

/// row:    width of the logits row the engine reads out (it may be padded)
/// tokens: token ids the tokenizer defines
/// The token ids a request may name, ban and emit.
#[inline]
pub fn pen_emit_vocab(row: u64, tokens: u64) -> u64 {
    (row).min(tokens)
}
