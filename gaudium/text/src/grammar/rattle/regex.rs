//! The automata that the library in Rattle makes, and the messages for its codes.
use super::*;
use gaudium_rattle::grammar::calendar::{format, Format};
use gaudium_rattle::grammar::regex::{regex, PatternWrong as W};
use std::borrow::Cow;

pub fn format_pattern(name: &str) -> Option<&'static str> {
    format(name).and_then(|(kind, p)| matches!(kind, Format::Uuid | Format::Ipv4).then_some(p))
}

pub fn compile(patterns: &[&str], min: u32, max: u32, avoid: &[&[u8]]) -> Result<Dfa, (usize, String)> {
    let (which, wrong) = match regex(patterns, min, max, avoid) {
        Ok((trans, accept)) => return Ok(Dfa { trans, accept }),
        Err(e) => e,
    };
    let why: Cow<str> = match wrong {
        W::Long => return Err((which, too_long())),
        W::Negated => return Err((which, NEGATED.into())),
        W::States => return Err((which, too_many_states())),
        W::AllStates => return Err((which, too_many_states_together())),
        W::Steps => return Err((which, too_many_steps())),
        W::Automaton => return Err((which, too_many_automaton_states())),
        W::NoString => return Err((which, NO_STRING.into())),
        W::Unbalanced => UNBALANCED.into(),
        W::Dollar => DOLLAR.into(),
        W::Below => BELOW.into(),
        W::Counts => counts_past().into(),
        W::Twice => TWICE.into(),
        W::Early => EARLY.into(),
        W::Look => LOOK.into(),
        W::Depth => too_deep().into(),
        W::Group => GROUP.into(),
        W::Anchor => ANCHOR.into(),
        W::Nothing => NOTHING.into(),
        W::Hex => HEX.into(),
        W::Surrogate => SURROGATE.into(),
        W::Backslash => BACKSLASH.into(),
        W::Word => WORD.into(),
        W::Back => BACK.into(),
        W::Escape(c) => no_escape(c).into(),
        W::Class => CLASS.into(),
        W::RangeSet => RANGE_SET.into(),
        W::Order => ORDER.into(),
        W::Many => too_many_chars().into(),
    };
    Err((which, about(patterns[which], &why)))
}
