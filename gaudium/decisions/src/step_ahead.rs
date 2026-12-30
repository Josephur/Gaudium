//! Whether a step may be queued while its predecessor still runs.
//!
//! Enqueue-ahead K = 0 decode (`engine/qwen3_k0pipe.rs`).
//!
//! The plain K = 0 loop is a host round trip per token. The enqueue-ahead loop submits the next
//! step while the current one runs, and that step reads its predecessor's token on the card. Its
//! stream is the plain loop's only when the card picks every token by itself and the host has
//! nothing to do between two steps. A launch the runtime accepted runs to its end (a stream has
//! no cancel), so a step enqueued behind the one that ends the answer is waited for and dropped.
//!
//! Decided here:
//!   - which requests may take the loop (`step_ahead_allowed`, from `step_card_feeds` and
//!     `step_host_turn`);
//!   - whether the loop may enqueue one more step (`step_ahead_may_launch`): never past the
//!     step's token buffers, never for a token the request's budget does not allow, and only
//!     behind an empty queue until the request has produced `hold` tokens, so that an answer
//!     shorter than that ends with nothing queued behind its last step.
//!
//! Penalties, a logit bias and a grammar (`pen_path_allowed`) and a circuit breaker's nudges
//! (`cb_fast_paths_kept`) keep a request off this loop by their own rules.

/// Does the card pick a step's token by itself, so that the next step can read it on the card?
/// sampled:      the request samples (a temperature above zero)
/// card_sampler: the on-card sampler serves the request (its steps sample inside the launch)
#[inline]
pub fn step_card_feeds(sampled: bool, card_sampler: bool) -> bool {
    match sampled {
        false => true,
        true => card_sampler,
    }
}

/// Does the host have a turn between two steps of the request, or inside one?
/// forced:  teacher forcing may replace the token a step yields
/// plain:   the request asks for the plain loop
/// recheck: the host samples every row again from the card's logits (`sample_check`)
/// gates:   a step waits for the host inside the launch (the slot tier of a routed MoE trunk)
#[inline]
pub fn step_host_turn(forced: bool, plain: bool, recheck: bool, gates: bool) -> bool {
    ((forced) || (((plain) || (((recheck) || (gates))))))
}

/// May a request's K = 0 decode enqueue a step while its predecessor runs?
/// enabled:    the engine's switch for the loop is on
/// card_feeds: `step_card_feeds`
/// host_turn:  `step_host_turn`
#[inline]
pub fn step_ahead_allowed(enabled: bool, card_feeds: bool, host_turn: bool) -> bool {
    ((enabled) && (((card_feeds) && ((!(host_turn))))))
}

/// in_flight: steps enqueued and not yet collected
/// remaining: tokens the request's budget still allows (the tokens of the steps in flight included)
/// collected: tokens the request has produced
/// hold:      tokens a request produces before a step may be enqueued behind another
/// buffers:   token buffers the step alternates between (a step writes the one its successor reads)
#[inline]
pub fn step_ahead_may_launch(in_flight: u64, remaining: u64, collected: u64, hold: u64, buffers: u64) -> bool {
    ((((((in_flight) < (buffers))) && (((in_flight) < (remaining))))) && (((((hold) <= (collected))) || (((in_flight) == (0_u64))))))
}
