//! How a thinking budget caps the reasoning part of a reply.
//!
//! Counts are tokens of the reply. `n` counts the reasoning tokens kept so far, `room` the tokens
//! the reply may still generate (`remaining_budget(sent, max_new)`), `close` the marker's length in
//! tokens, `forced` whether the marker was already forced once.

/// What happens to a generated token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkAct {
    TaFeed(u64),
    TaClose,
    TaEnd,
}

/// The reasoning tokens a reply may keep: the budget, cut so that the end-of-thinking marker of
/// `close` tokens still fits in the reply's `max_new` after them.
#[inline]
pub fn think_cap(budget: u64, max_new: u64, close: u64) -> u64 {
    (budget).min((max_new).saturating_sub(close))
}

#[inline]
pub fn think_act_in(below: bool, n: u64, forced: bool, fits: bool) -> ThinkAct {
    match below {
        true => ThinkAct::TaFeed((1_u64).checked_add(n).expect("a number past 64 bits")),
        false => match forced {
        true => ThinkAct::TaEnd,
        false => match fits {
        true => ThinkAct::TaClose,
        false => ThinkAct::TaEnd,
    },
    },
    }
}

/// The step for one generated token. `in_thought`: the reply is inside its reasoning span before
/// this token.
#[inline]
pub fn think_act(in_thought: bool, n: u64, cap: u64, close: u64, room: u64, forced: bool) -> ThinkAct {
    match in_thought {
        false => ThinkAct::TaFeed(n),
        true => think_act_in(((n) < (cap)), n, forced, ((close) <= (room))),
    }
}

#[inline]
pub fn think_is_feed(a: ThinkAct) -> bool {
    match a {
        ThinkAct::TaFeed(n) => true,
        _ => false,
    }
}

#[inline]
pub fn think_is_close(a: ThinkAct) -> bool {
    match a {
        ThinkAct::TaClose => true,
        _ => false,
    }
}

/// The reasoning count a step leaves (`n` when the token is dropped).
#[inline]
pub fn think_kept(a: ThinkAct, n: u64) -> u64 {
    match a {
        ThinkAct::TaFeed(m) => m,
        _ => n,
    }
}

/// The tokens the reply has written after a step, from `sent` before it: the token itself when
/// it goes on, the marker's `close` tokens in its place when the reasoning is closed, none when
/// the reply ends.
#[inline]
pub fn think_sent(a: ThinkAct, sent: u64, close: u64) -> u64 {
    match a {
        ThinkAct::TaFeed(m) => (1_u64).checked_add(sent).expect("a number past 64 bits"),
        ThinkAct::TaClose => (close).checked_add(sent).expect("a number past 64 bits"),
        ThinkAct::TaEnd => sent,
    }
}

/// What a step writes into the reply (the reference `think_sent` is checked against).
#[inline]
pub fn think_written(a: ThinkAct, close: u64) -> u64 {
    match a {
        ThinkAct::TaFeed(m) => 1_u64,
        ThinkAct::TaClose => close,
        ThinkAct::TaEnd => 0_u64,
    }
}

/// Whether a request with a thinking budget may also carry sampling penalties or a logit bias.
/// The answer resumes as a second generation from the prompt, the kept reasoning and the forced
/// end-of-thinking marker: unless the penalties' state carries over to it (`carried`: their counts
/// of the reasoning, and a ban on the marker, reach the resumed answer), the combination is
/// refused. `budgeted`: the request's budget is applied; `penalised`: it carries an active penalty
/// or bias.
#[inline]
pub fn think_penalties_ok(budgeted: bool, penalised: bool, carried: bool) -> bool {
    (!(((((budgeted) && (penalised))) && ((!(carried))))))
}
