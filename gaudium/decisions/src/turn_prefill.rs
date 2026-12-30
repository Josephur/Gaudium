//! Whether the start of the next turn is prefilled while the card is idle.

/// The next turn's opening fits: it is longer than the prompt the reply came from (else nothing is
/// left to prefill) and the engine can prefill it within the served context (a prompt of n tokens
/// needs n < max_ctx, room for the token its readout picks).
#[inline]
pub fn tp_fits(n_next: u64, n_prompt: u64, max_ctx: u64) -> bool {
    ((((n_next) < (max_ctx))) && (((n_prompt) < (n_next))))
}

#[inline]
pub fn tp_may_offer(flag: bool, media: bool, ended: bool, lanes: u64) -> bool {
    ((flag) && ((((!(media))) && (((ended) && (((lanes) == (1_u64))))))))
}

/// The whole decision, once the opening is rendered: the same facts (media now also counts what
/// the rendering carries), and the opening fits.
/// n_next:   tokens of the next turn's opening
/// n_prompt: tokens of the prompt the reply came from
/// max_ctx:  the model's served context
#[inline]
pub fn tp_wanted(flag: bool, media: bool, ended: bool, lanes: u64, n_next: u64, n_prompt: u64, max_ctx: u64) -> bool {
    ((tp_may_offer(flag, media, ended, lanes)) && (tp_fits(n_next, n_prompt, max_ctx)))
}

/// pending: a turn prefill is pending
/// same:    the engine holds the model the pending prefill is for
/// ready:   the engine is loaded and in the slot (not loading, parked or taken by a request)
/// active:  requests running on the engine
/// waiting: requests waiting for the card
#[inline]
pub fn tp_starts(pending: bool, same: bool, ready: bool, active: u64, waiting: u64) -> bool {
    ((pending) && (((same) && (((ready) && (((((active) == (0_u64))) && (((waiting) == (0_u64))))))))))
}
