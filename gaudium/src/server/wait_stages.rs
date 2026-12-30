//! Where a request's time went before the engine took it, and where it went after that beside reading
//! and writing: one log line each when that was long.

use std::time::{Duration, Instant};

/// A wait below this is not worth a line.
const LONG: Duration = Duration::from_millis(500);

/// The stages of one request before the engine takes it, in order. Each costs one reading of the
/// clock; nothing is allocated or written unless the wait was [`LONG`].
pub(super) struct WaitStages {
    began: Instant,
    last: Instant,
    spent: [Duration; Stage::NAMES.len()],
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    /// The chat template.
    Template,
    /// The token ids, and the images, videos and sound a request brings. (Media decoded beside a running reply count as fields.)
    Tokenizing,
    /// The request's fields, its grammar, and its place among the requests.
    Fields,
    /// Its turn among the requests for the card.
    QueueTurn,
    /// The model on the card, and media decoded there.
    ModelLoad,
    /// The parameters of its generations, with the prompt's text tokenized for draft lookup.
    Parameters,
    /// The card's operation lock. For a model with lanes, a free lane, with the wait for the turn and the model load:
    /// the thread that runs the lanes does both.
    CardLock,
    /// The engine out of its slot.
    Engine,
}

impl Stage {
    const NAMES: [&'static str; 8] =
        ["template", "tokenizing", "fields", "queue turn", "model load", "parameters", "card lock or lane", "engine"];
}

impl WaitStages {
    /// The clock of a request that arrived at `began`.
    pub(super) fn new(began: Instant) -> Self {
        Self { began, last: began, spent: Default::default() }
    }

    /// `stage` ends now: it is given all the time since the stage before it ended.
    // TODO(rusty-bends-overhaul): the stages add up to the time from the arrival to the last mark.
    pub(super) fn ends(&mut self, stage: Stage) {
        self.ends_at(stage, Instant::now());
    }

    fn ends_at(&mut self, stage: Stage, now: Instant) {
        self.spent[stage as usize] += now.saturating_duration_since(self.last);
        self.last = self.last.max(now);
    }

    /// The line for the log when the wait was long.
    pub(super) fn line(&self) -> Option<String> {
        let total = self.last.saturating_duration_since(self.began);
        if total < LONG {
            return None;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let parts: Vec<_> = Stage::NAMES.iter().zip(self.spent).map(|(n, d)| format!("{n} {:.1}", ms(d))).collect();
        Some(format!("waited {:.1} ms before the engine took it (ms: {})", ms(total), parts.join(", ")))
    }
}

/// The times of a reply that has ended. Each is known anyway or costs one reading of the clock a request.
pub(super) struct ReplyTimes {
    /// The engine took the request.
    pub(super) taken: Instant,
    /// The server had the first and the last token.
    pub(super) first_token: Option<Instant>,
    pub(super) last_token: Option<Instant>,
    /// What the engine says reading the prompt and writing the tokens took.
    pub(super) read_ms: f64,
    pub(super) written_ms: f64,
}

impl ReplyTimes {
    /// The line for the log when the reply, sent whole at `ended`, took [`LONG`] more than reading and
    /// writing it: a wait of the server, or a client that reads slowly.
    pub(super) fn line(&self, ended: Instant) -> Option<String> {
        let ms = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64() * 1e3;
        let all = ms(self.taken, ended);
        let more = all - self.read_ms - self.written_ms;
        if more < LONG.as_secs_f64() * 1e3 {
            return None;
        }
        let (first, last) = (self.first_token.unwrap_or(ended), self.last_token.unwrap_or(ended));
        Some(format!(
            "took {all:.1} ms, {more:.1} ms more than its reading ({:.1}) and writing ({:.1}) (ms: to the first token {:.1}, to the last token {:.1}, to the end of the reply {:.1})",
            self.read_ms, self.written_ms, ms(self.taken, first), ms(first, last), ms(last, ended),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_has_a_line_only_when_it_took_far_longer_than_its_tokens() {
        let taken = Instant::now();
        let at = |ms: u64| taken + Duration::from_millis(ms);
        let reply = ReplyTimes { taken, first_token: Some(at(120)), last_token: Some(at(5_020)), read_ms: 100.0, written_ms: 4_900.0 };
        assert_eq!(reply.line(at(5_499)), None);
        assert_eq!(
            reply.line(at(16_100)).unwrap(),
            "took 16100.0 ms, 11100.0 ms more than its reading (100.0) and writing (4900.0) (ms: to the first token 120.0, \
             to the last token 4900.0, to the end of the reply 11080.0)"
        );
        // (a reply without a token has all of it before the first one)
        let none = ReplyTimes { first_token: None, last_token: None, read_ms: 0.0, written_ms: 0.0, ..reply };
        assert!(none.line(at(500)).unwrap().contains("to the first token 500.0, to the last token 0.0, to the end of the reply 0.0"));
    }

    const ALL: [Stage; 8] = [
        Stage::Template, Stage::Tokenizing, Stage::Fields, Stage::QueueTurn,
        Stage::ModelLoad, Stage::Parameters, Stage::CardLock, Stage::Engine,
    ];

    #[test]
    fn only_a_long_wait_has_a_line_and_its_stages_add_up() {
        let t = Instant::now();
        let at = |ms: u64| t + Duration::from_millis(ms);
        let mut w = WaitStages::new(t);
        for (i, s) in ALL.into_iter().enumerate() {
            assert_eq!(s as usize, i, "{}", Stage::NAMES[i]);
            w.ends_at(s, at(i as u64 + 1));
        }
        assert_eq!(w.line(), None);
        w.ends_at(Stage::QueueTurn, at(499));
        assert_eq!(w.line(), None);
        w.ends_at(Stage::CardLock, at(500));
        assert_eq!(w.spent.iter().sum::<Duration>(), Duration::from_millis(500));
        assert_eq!(
            w.line().unwrap(),
            "waited 500.0 ms before the engine took it (ms: template 1.0, tokenizing 1.0, fields 1.0, \
             queue turn 492.0, model load 1.0, parameters 1.0, card lock or lane 2.0, engine 1.0)"
        );
    }

    #[test]
    fn a_stage_that_was_left_out_is_zero_and_a_mark_never_goes_back() {
        let t = Instant::now();
        let mut w = WaitStages::new(t);
        w.ends_at(Stage::Tokenizing, t + Duration::from_millis(700));
        w.ends_at(Stage::Fields, t + Duration::from_millis(600));
        assert_eq!(w.spent[Stage::Fields as usize], Duration::ZERO);
        assert!(w.line().unwrap().starts_with("waited 700.0 ms") && w.line().unwrap().contains("queue turn 0.0"));
    }
}
