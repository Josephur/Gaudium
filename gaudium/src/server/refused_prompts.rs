//! The last requests whose scores were not finite (`direct_close::tells_broken_scores`): the card refused a
//! step of them, or the engine saw the scores. Such a request gives them every time, and each time costs the
//! model a new load, of which a server allows few. So the same request, and a chat that goes on from it, is refused here before it
//! reaches the card.
//!
//! Only hashes with a key of this process are kept, never a text, and only in memory.
use super::*;
use crate::engine::direct_restarts::WINDOW;
use std::hash::{BuildHasher, Hash, Hasher, RandomState};

/// How many requests are remembered.
const LIST: usize = 16;

/// A second refusal of a request counts as another one only so long behind the first: a load lies between
/// them, and the copies of one request end together.
const APART: Duration = Duration::from_secs(1);

/// What a client is told whose request had the refused step for itself.
const TOLD: &str = "the model had to load again because of this same request, or the chat it goes on from, a short time ago: its \
scores were not finite. They would be again, so it is not run for 30 minutes after that. Change the request or start a new chat";
const TOLD_BESIDE: &str = "this same request, or the chat it goes on from, was at work both times the model had to load again a short time \
ago, because the scores of a request were not finite. It may be the cause, so it is not run for 30 minutes after that. \
Change the request or start a new chat";
const TOLD_START: &str = "the model had to load again twice a short time ago because of this start of the prompt: its scores were not \
finite. What begins with it is not run for 30 minutes after that. Change the start of the prompt, such as the system prompt";

#[derive(Default)]
pub(super) struct RefusedPrompts {
    key: RandomState,
    list: Mutex<Vec<Entry>>,
    /// The requests at work: number, model, whether no other one of the model has been at work beside it.
    at_work: Mutex<Vec<(u64, usize, bool)>>,
}

struct Entry {
    at: Instant,
    /// The first positions, pictures or videos, and clips `prompt` is the hash of.
    first: [usize; 3],
    prompt: u64,
    /// The whole request, where the refused step wrote its reply: another request with this prompt may
    /// get another reply.
    request: Option<u64>,
    cause: Cause,
}

/// Whether the request itself had the step refused.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cause {
    /// One of several requests in the step, or its reply is another one next time.
    Unknown,
    /// It was in two refused steps.
    Likely,
    /// What stands in front of the last message was refused twice.
    Start,
    Sure,
}

/// What a request is known by. Made only where it is looked at.
pub(super) struct Known<'a> {
    pub(super) model: usize,
    pub(super) ids: &'a [i32],
    pub(super) media: &'a [crate::vision::media::MediaPart],
    pub(super) audio: &'a [crate::audio::ClipFeatures],
    pub(super) steer: String,
    pub(super) body: &'a JsonValue,
}

/// The steering a request asks for, as [`Known`] has it.
pub(super) fn steer(ask: Option<crate::steer::Ask>) -> String {
    format!("{ask:?}")
}

/// How a request was refused.
pub(super) struct How {
    /// The positions of its last message ([`own_rows`]). Many chats may share what stands in front.
    pub(super) last: std::ops::Range<usize>,
    /// The refused step read its prompt, and no other one, up to this position.
    pub(super) step: Option<usize>,
    /// It had begun its reply.
    pub(super) replied: bool,
    /// The same request gets the same reply: it is greedy or names its seed.
    pub(super) fixed: bool,
    /// The engine saw that the scores which are not finite are its own, whoever was at work beside it.
    pub(super) own: bool,
    /// What an earlier request left on the card may be the cause: the next load does not have it.
    pub(super) doubt: bool,
}

/// The positions of the last message of the request `body` in its prompt `ids`, with the one the template
/// writes behind it: a chat that goes on keeps it, a longer message has another one there. All of them
/// where the text of that message is not found. `text` decodes positions.
// TODO(rusty-bends-overhaul): the last message of the request ends within these positions.
pub(super) fn own_rows(ids: &[i32], body: &JsonValue, text: impl Fn(&[i32]) -> String) -> std::ops::Range<usize> {
    let said = ["messages", "input"].iter().find_map(|f| last_text(body.get(f)?)).map_or("", str::trim);
    if said.is_empty() || !text(ids).contains(said) {
        return 0..ids.len();
    }
    // the last position from which on the text is still whole, and the first one behind it
    let all: Vec<usize> = (0..=ids.len()).collect();
    let start = all.partition_point(|&at| text(&ids[at..]).contains(said)) - 1;
    let end = start + all[..=ids.len() - start].partition_point(|&n| !text(&ids[start..start + n]).contains(said));
    start..(end + 1).min(ids.len())
}

/// The last text of the last message.
fn last_text(v: &JsonValue) -> Option<&str> {
    match v {
        JsonValue::Array(all) => last_text(all.last()?),
        JsonValue::Object(_) => ["content", "text", "output"].iter().find_map(|f| last_text(v.get(f)?)),
        _ => v.as_str(),
    }
}

/// A request at work, until dropped.
pub(super) struct AtWork<'a>(&'a RefusedPrompts, u64);

impl Drop for AtWork<'_> {
    fn drop(&mut self) {
        self.0.at_work.lock().unwrap_or_else(|p| p.into_inner()).retain(|w| w.0 != self.1);
    }
}

impl RefusedPrompts {
    /// Request `job` of `model` begins. `lanes`: others may share its steps.
    pub(super) fn begin(&self, job: u64, model: usize, lanes: bool) -> AtWork<'_> {
        let mut at_work = self.at_work.lock().unwrap_or_else(|p| p.into_inner());
        let mut alone = true;
        for other in at_work.iter_mut().filter(|w| lanes && w.1 == model) {
            (other.2, alone) = (false, false);
        }
        at_work.push((job, model, alone));
        AtWork(self, job)
    }

    /// Why `known` is not run, where the card would refuse it again.
    pub(super) fn knows(&self, known: &Known<'_>) -> Option<&'static str> {
        self.knows_at(known, Instant::now())
    }

    // TODO(rusty-bends-overhaul): a request is refused here only within WINDOW after the card refused a
    // step of the same request, or of the one it goes on from, that no other one shared, or two steps of it.
    fn knows_at(&self, known: &Known<'_>, now: Instant) -> Option<&'static str> {
        let mut list = self.list.lock().unwrap_or_else(|p| p.into_inner());
        list.retain(|e| now.saturating_duration_since(e.at) < WINDOW);
        // (without an entry nothing is hashed)
        let same = |e: &&Entry| self.prompt(known, e.first) == Some(e.prompt) && e.request.is_none_or(|r| r == self.request(known));
        match list.iter().filter(|e| e.cause != Cause::Unknown).find(same)?.cause {
            Cause::Sure => Some(TOLD),
            Cause::Start => Some(TOLD_START),
            _ => Some(TOLD_BESIDE),
        }
    }

    /// The card refused a step of the request `known`, which is `work`.
    pub(super) fn note(&self, work: &AtWork<'_>, known: &Known<'_>, how: How) {
        self.note_at(work, known, how, Instant::now());
    }

    // TODO(rusty-bends-overhaul): one refusal in front of the last message keeps back no request that has
    // another last message.
    fn note_at(&self, work: &AtWork<'_>, known: &Known<'_>, how: How, now: Instant) {
        // TODO(rusty-bends-overhaul): a request that an earlier one may have broken runs once more.
        let alone = !how.doubt && (how.own || how.step.is_some() || self.at_work.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|w| w.0 == work.1 && w.2));
        if how.replied {
            // (a reply is known by the whole request)
            return self.enter(known, known.ids.len(), Some(self.request(known)), alone && how.fixed, Cause::Likely, now);
        }
        match how.step {
            Some(step) if step <= how.last.start => {
                self.enter(known, how.last.end, None, alone, Cause::Likely, now);
                self.enter(known, step, None, false, Cause::Start, now);
            }
            step => self.enter(known, step.unwrap_or(usize::MAX).min(how.last.end), None, alone, Cause::Likely, now),
        }
    }

    /// Remembers the first `rows` positions of `known`: as the cause where that is `sure`, else as `again`
    /// from the second time on.
    // TODO(rusty-bends-overhaul): the list never holds more than LIST requests.
    fn enter(&self, known: &Known<'_>, rows: usize, request: Option<u64>, sure: bool, again: Cause, now: Instant) {
        let first = [rows, known.media.len(), known.audio.len()];
        let Some(prompt) = self.prompt(known, first) else { return };
        let mut list = self.list.lock().unwrap_or_else(|p| p.into_inner());
        list.retain(|e| now.saturating_duration_since(e.at) < WINDOW);
        let before = list.iter().position(|e| (e.first, e.prompt, e.request) == (first, prompt, request)).map(|i| list.remove(i));
        let cause = match before {
            _ if sure => Cause::Sure,
            Some(e) if e.cause != Cause::Unknown => e.cause,
            Some(e) if now.saturating_duration_since(e.at) >= APART => again,
            _ => Cause::Unknown,
        };
        if list.len() == LIST {
            let least = list.iter().position(|e| e.cause == Cause::Unknown).unwrap_or(0);
            list.remove(least);
        }
        list.push(Entry { at: now, first, prompt, request, cause });
    }

    /// The hash of the first `rows` positions with the first `media` and `audio`, where there are so many.
    fn prompt(&self, k: &Known<'_>, [rows, media, audio]: [usize; 3]) -> Option<u64> {
        let mut h = self.key.build_hasher();
        (k.model, k.ids.get(..rows)?, &k.steer).hash(&mut h);
        for part in k.media.get(..media)? {
            format!("{:?}", (part.kind, &part.source)).hash(&mut h);
        }
        for clip in k.audio.get(..audio)? {
            (clip.frames, clip.tokens).hash(&mut h);
            clip.mel.iter().for_each(|x| x.to_bits().hash(&mut h));
        }
        Some(h.finish())
    }

    fn request(&self, k: &Known<'_>) -> u64 {
        self.key.hash_one(k.body.dump())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known<'a>(ids: &'a [i32], body: &'a JsonValue) -> Known<'a> {
        Known { model: 0, ids, media: &[], audio: &[], steer: String::new(), body }
    }

    fn read(rows: usize) -> How {
        How { last: 0..rows, step: None, replied: false, fixed: true, own: false, doubt: false }
    }

    #[test]
    fn the_same_request_and_what_goes_on_from_it_is_refused_for_half_an_hour() {
        let (list, t0) = (RefusedPrompts::default(), Instant::now());
        let (a, b) = (json::parse_json(r#"{"seed":1}"#).unwrap(), json::parse_json(r#"{"seed":2}"#).unwrap());
        let knows = |k: &Known<'_>, t| list.knows_at(k, t).is_some();
        assert!(!knows(&known(&[1, 2, 9], &a), t0));
        let work = list.begin(1, 0, false);
        // (its own part are the first two positions)
        list.note_at(&work, &known(&[1, 2, 9], &a), read(2), t0);
        // while its prompt was read: whatever the settings of the reply
        assert_eq!(list.knows_at(&known(&[1, 2, 9], &b), t0), Some(TOLD));
        assert!(knows(&known(&[1, 2, 7, 7, 9], &a), t0) && !knows(&known(&[1, 3, 9], &a), t0) && !knows(&known(&[1], &a), t0));
        let picture = |url: &str| crate::vision::media::MediaPart::from(crate::vision::media::MediaRef::Image(url.into()));
        assert!(!knows(&Known { model: 1, ..known(&[1, 2, 9], &a) }, t0));
        assert!(!knows(&Known { steer: "Dose(1.0)".into(), ..known(&[1, 2, 9], &a) }, t0));
        // the same positions with another picture or clip
        let clip = |x: f32| crate::audio::ClipFeatures { frames: 1, tokens: 1, mel: vec![x] };
        let (one, clips) = ([picture("data:,x")], [clip(0.5)]);
        list.note_at(&work, &Known { media: &one, audio: &clips, ..known(&[5, 9], &a) }, read(1), t0);
        let mut later = [picture("data:,x"), picture("data:,y")];
        later[0].current = false;
        for (media, audio, same) in [
            (&later[..], &clips[..], true),
            (&later[1..], &clips[..], false),
            (&later[..], &[clip(0.25)][..], false),
            (&[][..], &clips[..], false),
        ] {
            assert_eq!(knows(&Known { media, audio, ..known(&[5, 6, 9], &a) }, t0), same);
        }
        // another question behind the same step
        list.note_at(&work, &known(&[4, 4, 4, 1, 9], &a), How { step: Some(3), ..read(4) }, t0);
        assert!(knows(&known(&[4, 4, 4, 2, 9], &a), t0) && !knows(&known(&[4, 4, 5, 2, 9], &a), t0));
        // (one step may read the whole prompt, of which a chat keeps less)
        list.note_at(&work, &known(&[6, 6, 9], &a), How { step: Some(3), ..read(2) }, t0);
        assert!(knows(&known(&[6, 6, 7, 9], &a), t0));
        // while it wrote: that request only
        list.note_at(&work, &known(&[7], &a), How { replied: true, ..read(1) }, t0);
        assert!(knows(&known(&[7], &a), t0) && !knows(&known(&[7], &b), t0) && !knows(&known(&[7, 8], &b), t0));
        assert!(knows(&known(&[7], &a), t0 + WINDOW - APART));
        assert!(!knows(&known(&[7], &a), t0 + WINDOW) && list.list.lock().unwrap().is_empty());
    }

    /// Many chats begin with the same system prompt: one refusal in it keeps back only the prompt it was in.
    #[test]
    fn a_start_that_chats_share_is_refused_from_the_second_time() {
        let (list, t0, body) = (RefusedPrompts::default(), Instant::now(), JsonValue::Null);
        let work = list.begin(1, 0, true);
        // (three positions of the system prompt, of which the step read two)
        let within = |step| How { last: 3..5, step: Some(step), ..read(0) };
        let knows = |ids: &[i32], t| list.knows_at(&known(ids, &body), t);
        list.note_at(&work, &known(&[1, 1, 1, 5, 0, 9], &body), within(2), t0);
        assert_eq!((knows(&[1, 1, 1, 5, 0, 9], t0), knows(&[1, 1, 1, 5, 0, 6, 9], t0)), (Some(TOLD), Some(TOLD)));
        assert_eq!((knows(&[1, 1, 1, 6, 0, 9], t0), knows(&[1, 1, 1, 5, 5, 9], t0)), (None, None));
        // another chat at the same place
        let t1 = t0 + APART;
        list.note_at(&work, &known(&[1, 1, 1, 6, 0, 9], &body), within(2), t1);
        assert_eq!((knows(&[1, 1, 1, 7, 0, 9], t1), knows(&[1, 2, 1, 7, 0, 9], t1)), (Some(TOLD_START), None));
        // (a step that reached the last message is that message's)
        list.note_at(&work, &known(&[2, 2, 2, 5, 0, 9], &body), within(4), t0);
        assert_eq!((knows(&[2, 2, 2, 5, 7], t0), knows(&[2, 2, 2, 6, 7], t0)), (Some(TOLD), None));
    }

    /// Of several requests in a refused step nobody knows whose it was: each may come once more.
    #[test]
    fn a_request_that_may_not_be_the_cause_is_refused_from_the_second_time() {
        let (list, t0, body) = (RefusedPrompts::default(), Instant::now(), JsonValue::Null);
        let (a, b) = (known(&[1], &body), known(&[2], &body));
        let first = list.begin(1, 0, true);
        let (other_model, second) = (list.begin(2, 1, true), list.begin(3, 0, true));
        for (work, k) in [(&first, &a), (&second, &b), (&second, &b)] {
            // (the last one is a copy that ends in the same step)
            list.note_at(work, k, read(1), t0);
            assert_eq!(list.knows_at(k, t0), None);
        }
        drop((first, second));
        // (one that has left its model counts no more)
        let t1 = t0 + APART;
        let again = list.begin(4, 0, true);
        let beside = list.begin(5, 0, true);
        list.note_at(&beside, &a, read(1), t1);
        assert_eq!((list.knows_at(&a, t1), list.knows_at(&b, t1)), (Some(TOLD_BESIDE), None));
        // (a step that read its prompt alone is its own, whoever was at work beside it)
        list.note_at(&beside, &known(&[3, 3], &body), How { step: Some(1), ..read(2) }, t1);
        assert_eq!((list.knows_at(&known(&[3, 4], &body), t1), list.knows_at(&known(&[4, 3], &body), t1)), (Some(TOLD), None));
        drop((again, beside));
        let alone = list.begin(6, 0, true);
        list.note_at(&alone, &b, read(1), t1);
        assert_eq!(list.knows_at(&b, t1), Some(TOLD));
        // the other model had its steps for itself
        let c = Known { model: 1, ..known(&[1], &body) };
        list.note_at(&other_model, &c, read(1), t0);
        assert_eq!(list.knows_at(&c, t0), Some(TOLD));
        // a reply by chance is another one next time
        let d = known(&[8], &body);
        for (at, told) in [(t0, None), (t1, Some(TOLD_BESIDE))] {
            list.note_at(&alone, &d, How { replied: true, fixed: false, ..read(1) }, at);
            assert_eq!(list.knows_at(&d, at), told);
        }
    }

    /// The engine knows whose scores are not finite, unless an earlier request may have left the value.
    #[test]
    fn a_request_whose_own_scores_were_broken_is_refused_at_once() {
        let (list, t0, body) = (RefusedPrompts::default(), Instant::now(), JsonValue::Null);
        let (one, _two) = (list.begin(1, 0, true), list.begin(2, 0, true));
        for (id, own, doubt, told) in [(1, true, false, Some(TOLD)), (2, false, false, None), (3, true, true, None)] {
            let ids = [id];
            list.note_at(&one, &known(&ids, &body), How { own, doubt, ..read(1) }, t0);
            assert_eq!(list.knows_at(&known(&ids, &body), t0), told);
        }
        list.note_at(&one, &known(&[3], &body), How { own: true, doubt: true, ..read(1) }, t0 + APART);
        assert_eq!(list.knows_at(&known(&[3], &body), t0 + APART), Some(TOLD_BESIDE));
        let start = |doubt| How { last: 3..5, step: Some(2), doubt, ..read(0) };
        list.note_at(&one, &known(&[6, 6, 6, 5, 0, 9], &body), start(true), t0);
        assert_eq!(list.knows_at(&known(&[6, 6, 6, 5, 0, 9], &body), t0), None);
    }

    #[test]
    fn the_list_stays_short_and_drops_the_unknown_first() {
        let (list, t0, body) = (RefusedPrompts::default(), Instant::now(), JsonValue::Null);
        let alone = list.begin(1, 0, false);
        let (one, two) = (list.begin(2, 1, true), list.begin(3, 1, true));
        list.note_at(&one, &known(&[-1], &body), read(1), t0);
        list.note_at(&two, &known(&[-2], &body), read(1), t0);
        let sure = |n: i32| list.knows_at(&known(&[n], &body), t0).is_some();
        for n in 0..LIST as i32 {
            list.note_at(&alone, &known(&[n], &body), read(1), t0);
        }
        assert_eq!(list.list.lock().unwrap().len(), LIST);
        assert!((0..LIST as i32).all(sure));
        list.note_at(&alone, &known(&[99], &body), read(1), t0);
        assert!(list.list.lock().unwrap().len() == LIST && !sure(0) && sure(1) && sure(99));
    }

    #[test]
    fn the_last_message_ends_within_the_rows_of_its_own() {
        let body = |s: &str| json::parse_json(s).unwrap();
        let text = |ids: &[i32]| ids.iter().map(|&i| ["<end>", "<user>", "<reply>", "Hot", "Rules", "H", "ot"][i as usize]).collect::<String>();
        let rows = |ids: &[i32], b: &str| own_rows(ids, &body(b), text);
        let hot = r#"{"messages":[{"role":"system","content":"Rules"},{"role":"user","content":"Hot"}]}"#;
        assert_eq!(rows(&[4, 0, 1, 3, 0, 2], hot), 3..5);
        // (a longer message that begins the same has another position behind it)
        let list = RefusedPrompts::default();
        let (longer, null) = ([4, 0, 1, 3, 4, 0, 2], JsonValue::Null);
        list.note_at(&list.begin(1, 0, false), &known(&[4, 0, 1, 3, 0, 2], &null), How { last: 3..5, ..read(0) }, Instant::now());
        assert!(list.knows(&known(&longer, &null)).is_none() && list.knows(&known(&[4, 0, 1, 3, 0, 1, 5], &null)).is_some());
        // (said twice: the last one counts)
        assert_eq!(rows(&[3, 0, 1, 3, 3, 0, 2], hot), 4..6);
        let parts = r#"{"messages":[{"role":"user","content":[{"type":"image"},{"type":"text","text":" Hot "}]}]}"#;
        assert_eq!(rows(&[1, 3, 0, 2], parts), 1..3);
        assert_eq!(rows(&[1, 3, 0, 2], r#"{"input":"Hot"}"#), 1..3);
        assert_eq!(rows(&[1, 5, 6, 0, 2], hot), 1..4);
        // no text that could be looked for, or one that the template changed
        for b in [r#"{"messages":[{"role":"user","content":[]}]}"#, r#"{"prompt":"Hot"}"#, r#"{"messages":[]}"#, r#"{"input":"Cold"}"#] {
            assert_eq!(rows(&[1, 3, 0, 2], b), 0..4);
        }
    }
}
