//! How many tokens a prompt and a reply may have.

#[inline]
pub fn ctx_reserve() -> u64 {
    128_u64
}

/// Advertised served context: Lmax - ctx_reserve(), saturating safely at 0 (no underflow).
#[inline]
pub fn served_ctx(lmax: u64) -> u64 {
    (lmax).saturating_sub(ctx_reserve())
}

/// Prompt is admitted iff 1 <= prompt_len < served_ctx(lmax) (leaves >= 1 token room).
#[inline]
pub fn prompt_admitted(prompt_len: u64, lmax: u64) -> bool {
    ((((prompt_len) > (0_u64))) && (((prompt_len) < (served_ctx(lmax)))))
}

/// Context capacity a load sizes for its longest prompt of `prompt_len` tokens and one generated
/// token: the prompt, that token and the engine's reserve.
#[inline]
pub fn ctx_for_prompt(prompt_len: u64) -> u64 {
    (ctx_reserve()).checked_add((1_u64).checked_add(prompt_len).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn prompt_room(prompt_len: u64, lmax: u64) -> u64 {
    (served_ctx(lmax)).saturating_sub(prompt_len)
}

/// Clamps requested max_new to the available context room (unbounded => full room).
#[inline]
pub fn effective_max_new(req_unbounded: bool, req_max_new: u64, prompt_len: u64, lmax: u64) -> u64 {
    match req_unbounded {
        true => prompt_room(prompt_len, lmax),
        false => (req_max_new).min(prompt_room(prompt_len, lmax)),
    }
}

/// Remaining sequence token budget (strictly non-underflowing).
#[inline]
pub fn remaining_budget(sent: u64, max_new: u64) -> u64 {
    (max_new).saturating_sub(sent)
}

/// Policy gate: greedy requests are always allowed; sampled requests require method capability.
#[inline]
pub fn sampling_request_admitted(method_can_sample: bool, wants_sampling: bool) -> bool {
    (((!(wants_sampling))) || (method_can_sample))
}

#[inline]
pub fn clamp_top_k(top_k: u64, vocab: u64) -> u64 {
    (top_k).min(vocab)
}
