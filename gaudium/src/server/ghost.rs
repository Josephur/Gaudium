//! Ghost drafts on the wire (`--ghost-drafts`, `crate::ghost`).
//!
//! A server started with `--ghost-drafts` says so in `/props` (`ghost_drafts`). A streamed chat
//! request of one choice that asks (`gaudium_ghost: true`) then gets, beside its text, a
//! `gaudium_ghost` member on its chunks:
//!
//! - `draft`: `{"width": k, "tokens": [..]}`, the drafts the step running now verifies, as text
//!   pieces (one per token) that continue the reply's text;
//! - `settle`: `{"solid": s, "faded": f}`, what became of the last draft shown when its step
//!   landed: its first `s` pieces are now text (normally in the same chunk's delta; text the
//!   output parser holds back follows later), the next `f` fade.
//!
//! A chunk whose step's text has already gone out carries only the member (`"choices":[]`). The
//! text, the timings and every other member are the same as without ghost drafts, and a request
//! that does not ask sees a byte-identical stream.
//!
//! The pieces are read from a copy of the reply's incremental decoder (the bytes it holds back
//! of an unfinished character), so the real decoder is never touched. Drafts stop at the first
//! special or added token (an image pad, an end-of-turn or a tag is never shown as a ghost).

use crate::json::JsonValue;
use crate::tokenizer::{StreamDecoder, Tokenizer};

use super::readout::jq;

/// The `/props` member that says the server offers ghost drafts (led by a comma); nothing when
/// it does not, so a server without the flag answers as before.
pub(super) fn props_member(on: bool) -> String {
    if on {
        ",\"ghost_drafts\":{\"enabled\":true}".to_string()
    } else {
        String::new()
    }
}

/// What `gaudium.ignored` says of a request that asked for drafts and gets none.
pub(super) fn not_shown(offered: bool) -> &'static str {
    if offered {
        "gaudium_ghost (not applied: drafts are shown on a streamed chat reply of one choice that runs alone)"
    } else {
        "gaudium_ghost (not applied: /props offers no ghost_drafts for this model)"
    }
}

/// The request asks for ghost drafts (`"gaudium_ghost": true`).
pub(super) fn asked(val: &JsonValue) -> bool {
    val.get("gaudium_ghost").and_then(|v| v.as_bool()) == Some(true)
}

/// The text pieces of `ids` as they would continue a reply whose decoder holds `pending` bytes
/// back (one piece per token, possibly empty while a character is unfinished), up to the first
/// token that is special, added or outside the vocabulary.
pub(super) fn pieces(tok: &Tokenizer, pending: &[u8], ids: &[i32]) -> Vec<String> {
    let mut d = StreamDecoder::with_pending(tok, pending);
    let mut out = Vec::new();
    for &id in ids {
        if id < 0 || id as usize >= tok.vocab_size() || tok.is_special(id) || tok.is_added(id) {
            break;
        }
        out.push(d.push(id));
    }
    out
}

/// The ghost-draft state of one choice's writer.
#[derive(Debug, Default)]
pub(super) struct GhostOut {
    /// Pieces of the draft shown last, not settled yet (its step has not landed).
    shown: Option<u64>,
    /// A draft that goes out with the next report (its `draft` member) and its piece count.
    held: Option<(String, u64)>,
    /// The member the next chunk carries (`settle` and / or `draft`), without the braces.
    member: Vec<String>,
}

impl GhostOut {
    /// A new draft: returns the member to write at once (`now`), else holds it for the report
    /// that follows.
    pub fn draft(&mut self, pieces: &[String], width: u64, now: bool) -> Option<String> {
        if pieces.is_empty() {
            return None;
        }
        let tokens: Vec<String> = pieces.iter().map(|p| jq(p)).collect();
        let d = format!(
            "\"draft\":{{\"width\":{width},\"tokens\":[{}]}}",
            tokens.join(",")
        );
        let n = pieces.len() as u64;
        if now {
            // (a draft not settled by now had no step land; the new one replaces it)
            self.shown = Some(n);
            Some(format!("\"gaudium_ghost\":{{{d}}}"))
        } else {
            self.held = Some((d, n));
            None
        }
    }

    /// A step landed: it accepted `accepted` drafts and handed over `emitted` tokens. The draft
    /// shown for it settles, and a held draft takes its place.
    pub fn step(&mut self, accepted: u64, emitted: u64) {
        if let Some(shown) = self.shown.take() {
            let solid = crate::verified::ghost_solid(shown, accepted, emitted);
            let faded = crate::verified::ghost_faded(shown, accepted, emitted);
            self.member.push(format!(
                "\"settle\":{{\"solid\":{solid},\"faded\":{faded}}}"
            ));
        }
        if let Some((d, n)) = self.held.take() {
            self.member.push(d);
            self.shown = Some(n);
        }
    }

    /// The `gaudium_ghost` member for the next chunk (led by a comma), or nothing.
    pub fn take_member(&mut self) -> String {
        if self.member.is_empty() {
            return String::new();
        }
        let m = std::mem::take(&mut self.member);
        format!(",\"gaudium_ghost\":{{{}}}", m.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn a_draft_before_its_report_rides_on_the_report_and_settles_on_the_next() {
        let mut g = GhostOut::default();
        assert_eq!(g.draft(&p(&["a", "b", "c"]), 7, false), None);
        assert_eq!(g.take_member(), "");
        g.step(2, 3);
        assert_eq!(
            g.take_member(),
            ",\"gaudium_ghost\":{\"draft\":{\"width\":7,\"tokens\":[\"a\",\"b\",\"c\"]}}"
        );
        // its own step accepted one draft: one piece became text, two fade
        g.step(1, 2);
        assert_eq!(
            g.take_member(),
            ",\"gaudium_ghost\":{\"settle\":{\"solid\":1,\"faded\":2}}"
        );
        g.step(5, 6);
        assert_eq!(g.take_member(), "");
    }

    #[test]
    fn a_draft_after_every_report_goes_at_once() {
        let mut g = GhostOut::default();
        assert_eq!(
            g.draft(&p(&["x"]), 3, true).as_deref(),
            Some("\"gaudium_ghost\":{\"draft\":{\"width\":3,\"tokens\":[\"x\"]}}")
        );
        g.step(3, 4);
        assert_eq!(
            g.take_member(),
            ",\"gaudium_ghost\":{\"settle\":{\"solid\":1,\"faded\":0}}"
        );
    }

    #[test]
    fn a_step_cut_by_the_end_of_the_reply_fades_what_it_did_not_hand_over() {
        let mut g = GhostOut::default();
        g.draft(&p(&["a", "b", "c", "d"]), 4, true);
        // all four accepted, but an end-of-sequence token among them: two handed over
        g.step(4, 2);
        assert_eq!(
            g.take_member(),
            ",\"gaudium_ghost\":{\"settle\":{\"solid\":2,\"faded\":2}}"
        );
    }

    /// A character split across tokens: the reply's decoder holds its first byte back; the
    /// ghost pieces finish it from a copy, and the real decoder still holds its byte.
    #[test]
    fn pieces_continue_a_held_character_without_touching_the_real_decoder() {
        let tok = crate::tokenizer::test_tokenizer(&[("<|image_pad|>", true), ("<think>", false)]);
        let mut real = StreamDecoder::new(&tok);
        assert_eq!(real.push(0xC3), "");
        let got = pieces(&tok, real.pending(), &[0xA9, b'x' as i32, 0xE2, 0x82, 0xAC]);
        assert_eq!(got, p(&["é", "x", "", "", "€"]));
        assert_eq!(real.pending(), &[0xC3]);
        assert_eq!(real.push(0xA9), "é");
    }

    /// An image pad, an added tag or an id outside the vocabulary ends the ghost.
    #[test]
    fn pieces_stop_at_special_added_and_unknown_tokens() {
        let tok = crate::tokenizer::test_tokenizer(&[("<|image_pad|>", true), ("<think>", false)]);
        assert_eq!(
            pieces(&tok, &[], &[b'a' as i32, 256, b'b' as i32]),
            p(&["a"])
        );
        assert_eq!(
            pieces(&tok, &[], &[b'a' as i32, 257, b'b' as i32]),
            p(&["a"])
        );
        assert_eq!(pieces(&tok, &[], &[b'a' as i32, 9999]), p(&["a"]));
        assert_eq!(pieces(&tok, &[], &[-1, b'a' as i32]), p(&[]));
    }

    #[test]
    fn asked_only_by_true() {
        let v = |s: &str| crate::json::parse_json(s).unwrap();
        assert!(asked(&v(r#"{"gaudium_ghost":true}"#)));
        assert!(!asked(&v(r#"{"gaudium_ghost":false}"#)));
        assert!(!asked(&v(r#"{"gaudium_ghost":"yes"}"#)));
        assert!(!asked(&v(r#"{}"#)));
        assert_eq!(props_member(false), "");
        assert_eq!(props_member(true), ",\"ghost_drafts\":{\"enabled\":true}");
    }

    #[test]
    fn an_empty_draft_is_not_shown() {
        let mut g = GhostOut::default();
        assert_eq!(g.draft(&[], 7, true), None);
        g.step(0, 1);
        assert_eq!(g.take_member(), "");
    }
}
