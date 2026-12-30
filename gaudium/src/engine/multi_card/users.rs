//! Users spread over the cards of one alias.
//!
//! Every card has an engine of its own with the whole load, so a user's reply is made by the programs
//! of one card and is the same on each. This wraps them into one [`GenEngine`]: the requests of the one
//! feed go to the card with the fewest users, or to the one that holds the chat. It knows no model.
use crate::engine::{FeedHead, GenEngine, GenParams, GenReport, LaneDone, LaneFeed, LaneJob, LaneOut, LaneView};
use super::Together;
use crate::model_spec::ModelSpec;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    time::Duration,
};

/// How often the common line is asked while a card has room: it tells nobody of a new request.
const LOOK: Duration = Duration::from_millis(1);
/// Prompts of a card that a later request of the same chat finds its way back to.
const REMEMBERED: usize = 16;

/// What the choice of a card needs to know of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    pub users: usize,
    pub lanes: usize,
    /// A request runs there that must run alone.
    pub alone: bool,
    /// Tokens the new prompt has in common with one this card has read.
    pub known: usize,
}

/// Tokens a card must know more of a prompt than another one to be worth one more user there.
const WORTH: usize = 1024;

/// The card of a new request: the one with the fewest users, or the one that already holds its chat if
/// that has at most one user more. A request that must run `alone` waits for a card without users.
// TODO(rusty-bends-overhaul): no card gets more users than it has lanes, and nobody waits while a card
// has a free lane that may take them.
pub fn choose(cards: &[Room], alone: bool) -> Option<usize> {
    let free = || cards.iter().enumerate().filter(|(_, c)| !c.alone && c.users < c.lanes && (!alone || c.users == 0));
    let (at, fewest) = free().min_by_key(|(i, c)| (c.users, std::cmp::Reverse(c.known), *i))?;
    let near = free().filter(|(_, c)| c.users <= fewest.users + 1 && c.known >= fewest.known + WORTH);
    Some(near.min_by_key(|(i, c)| (std::cmp::Reverse(c.known), c.users, *i)).map_or(at, |(i, _)| i))
}

/// Whether the cards read a prompt of `len` tokens together although one of them knows `known` of it: where
/// that takes less time than the rest does on that card alone. All read from the first token then.
/// `least`: the shortest prompt they do that with.
// TODO(rusty-bends-overhaul): never for one card.
pub fn worth_together(len: usize, known: usize, cards: usize, least: usize) -> bool {
    // (n cards were measured to read 0.75 n times as fast as one)
    cards > 1 && len >= least && len.saturating_mul(4) < (len - known.min(len)).saturating_mul(3 * cards)
}

/// The copy of `job` for a card that only reads along: the reply is the other card's.
fn reader(job: &LaneJob) -> LaneJob {
    // (it hears of the request's end from the card that goes on)
    LaneJob { id: job.id, prompt: job.prompt.clone(), params: job.params.clone(), images: None, audio: None, cancel: Arc::default(), out: Box::new(|_| {}) }
}

/// Who is on a card, from the moment the card is chosen until the request has got its last event.
#[derive(Default)]
struct There {
    users: AtomicUsize,
    alone: AtomicBool,
}

#[derive(Default)]
struct Card {
    lanes: usize,
    /// The next request of this card, whether it runs alone.
    next: Option<(LaneJob, bool)>,
    view: Vec<LaneView>,
    there: Arc<There>,
    /// Its engine serves no more.
    over: Option<Result<(), String>>,
    known: VecDeque<Vec<i32>>,
}

impl Card {
    fn room(&self, prompt: &[i32]) -> Room {
        Room {
            users: self.there.users.load(Ordering::Acquire),
            // (one is handed over at a time)
            lanes: if self.over.is_some() || self.next.is_some() { 0 } else { self.lanes },
            alone: self.there.alone.load(Ordering::Acquire),
            known: knows(&self.known, prompt),
        }
    }
}

#[derive(Default)]
struct Desk {
    cards: Vec<Card>,
    /// No request comes any more: a card ends when its lanes are empty.
    closed: bool,
}

/// The longest beginning of `prompt` among the prompts `known`.
fn knows(known: &VecDeque<Vec<i32>>, prompt: &[i32]) -> usize {
    known.iter().map(|p| p.iter().zip(prompt).take_while(|(a, b)| a == b).count()).max().unwrap_or(0)
}

#[derive(Default)]
struct Hall {
    desk: Mutex<Desk>,
    bell: Condvar,
}

impl Hall {
    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The feed of one card's engine.
struct CardFeed<'h> {
    hall: &'h Hall,
    card: usize,
}

impl LaneFeed for CardFeed<'_> {
    /// An engine without users waits here for its next one, or for the end.
    fn head(&mut self, idle: bool) -> FeedHead {
        let mut desk = self.hall.desk();
        loop {
            if let Some((_, exclusive)) = &desk.cards[self.card].next {
                return FeedHead::Job { exclusive: *exclusive };
            }
            if !idle {
                return FeedHead::Empty;
            }
            if desk.closed {
                return FeedHead::End;
            }
            #[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
            {
                desk = self.hall.bell.wait(desk).unwrap_or_else(|e| e.into_inner());
            }
            #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
            {
                let Some(awake) = crate::threads::wait_for_signal(&self.hall.bell, desk) else {
                    return FeedHead::End;
                };
                desk = awake;
            }
        }
    }

    fn take(&mut self) -> Option<LaneJob> {
        let (job, _) = self.hall.desk().cards[self.card].next.take()?;
        self.hall.bell.notify_all();
        Some(job)
    }

    fn lanes(&mut self, view: &[LaneView]) {
        self.hall.desk().cards[self.card].view = view.to_vec();
        self.hall.bell.notify_all();
    }
}

/// The engines of several cards as one.
pub struct UsersOverCards {
    cards: Vec<Box<dyn GenEngine>>,
    /// The prompts each card has read, also those of earlier sessions.
    known: Vec<VecDeque<Vec<i32>>>,
    /// Prompts they read together so far.
    number: u64,
    /// Tells the cards that read the prompt with this number together that another user waits.
    way: Option<Way>,
    /// What the cards share in host memory. It goes after them.
    host: Option<Box<dyn crate::engine::host_table::Owner>>,
}

type Way = Box<dyn Fn(u64) + Send + Sync>;

impl UsersOverCards {
    /// `cards`: an engine of the same load on each card.
    // TODO(rusty-bends-overhaul): all engines take the same requests: a request one card admits, all do.
    // TODO(rusty-bends-overhaul): the formats the cards answer with as one are those every card loaded.
    pub fn new(cards: Vec<Box<dyn GenEngine>>) -> Result<Self, String> {
        let first = cards.first().ok_or("no card")?;
        let same = |e: &dyn GenEngine| (e.max_ctx(), e.lanes(), e.hbm_bytes(), e.spec().vocab, e.vision_spec().is_some(), e.weight_parts());
        if cards.len() > super::rotation::MAX_CARDS || cards.iter().any(|e| same(e.as_ref()) != same(first.as_ref())) {
            return Err("the cards of an alias have different loads".into());
        }
        let known = cards.iter().map(|_| VecDeque::new()).collect();
        Ok(Self { cards, known, number: 0, way: None, host: None })
    }

    /// Keeps what the cards share in host memory as long as their engines.
    pub fn keep(&mut self, host: Box<dyn crate::engine::host_table::Owner>) {
        self.host = Some(host);
    }

    pub fn with_way(self, way: Way) -> Self {
        Self { way: Some(way), ..self }
    }

    fn first(&self) -> &dyn GenEngine {
        self.cards[0].as_ref()
    }
}

/// Ends a request that no engine took.
fn turn_away(mut job: LaneJob, why: &str) {
    (job.out)(LaneOut::Done(Box::new(LaneDone { report: Err(why.into()), vision: None, prefix: None, host_tier: None })));
}

/// `job` as a user of a card: with the numbers its lanes have among those of all, and there until its end.
// TODO(rusty-bends-overhaul): a card counts a request once, from here to its one `Done`.
fn seated(mut job: LaneJob, base: usize, there: &Arc<There>, alone: bool) -> LaneJob {
    there.users.fetch_add(1, Ordering::AcqRel);
    there.alone.store(alone, Ordering::Release);
    let there = Arc::clone(there);
    let mut out = std::mem::replace(&mut job.out, Box::new(|_| {}));
    job.out = Box::new(move |event| {
        out(match event {
            LaneOut::Started { lane, steps } => LaneOut::Started { lane: base + lane, steps },
            LaneOut::Done(done) => {
                there.alone.store(false, Ordering::Release);
                there.users.fetch_sub(1, Ordering::AcqRel);
                LaneOut::Done(done)
            }
            other => other,
        })
    });
    job
}

/// Hands the requests of `feed` to the cards until it ends the session or a card fails.
// TODO(rusty-bends-overhaul): every request taken from the feed goes to one card or is ended with an
// error, and the session ends only when no card has a user.
fn hand_out(hall: &Hall, feed: &mut dyn LaneFeed, together: Option<usize>, number: &mut u64, way: Option<&Way>) {
    let mut shown: Vec<LaneView> = Vec::new();
    // the cards may still read that prompt together
    let mut reading: Option<u64> = None;
    // a request that waits for a card without users, first in line
    let mut held: Option<LaneJob> = None;
    loop {
        let mut desk = hall.desk();
        let view: Vec<LaneView> = desk.cards.iter().flat_map(|c| c.view.iter().cloned()).collect();
        let failed = desk.cards.iter().any(|c| c.over.is_some());
        #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
        let failed = failed || crate::panic_guard::hit().is_some();
        let idle = desk.cards.iter().all(|c| c.there.users.load(Ordering::Acquire) == 0);
        if failed {
            desk.closed = true;
            let left: Vec<LaneJob> = desk.cards.iter_mut().filter(|c| c.over.is_some()).filter_map(|c| c.next.take()).map(|(job, _)| job).collect();
            drop(desk);
            hall.bell.notify_all();
            left.into_iter().chain(held.take()).for_each(|job| turn_away(job, "a card of this model stopped"));
            return;
        }
        let rooms: Vec<Room> = desk.cards.iter().map(|c| c.room(&[])).collect();
        drop(desk);
        if view != shown {
            feed.lanes(&view);
            shown = view;
        }
        let job = match held.take() {
            Some(job) => Some((job, true)),
            None if reading.is_none() && choose(&rooms, false).is_none() => None,
            None => match feed.head(idle) {
                FeedHead::End => {
                    hall.desk().closed = true;
                    hall.bell.notify_all();
                    return;
                }
                FeedHead::Empty => None,
                // TODO(rusty-bends-overhaul): nobody waits for a card that only reads along for another user
                // longer than until that one's card comes to its next block.
                FeedHead::Job { .. } if choose(&rooms, false).is_none() => {
                    if let (Some(number), Some(way)) = (reading.take(), way) {
                        way(number);
                    }
                    None
                }
                FeedHead::Job { exclusive } => feed.take().map(|job| (job, exclusive)),
            },
        };
        let mut desk = hall.desk();
        if let Some((job, alone)) = job {
            let rooms: Vec<Room> = desk.cards.iter().map(|c| c.room(&job.prompt)).collect();
            match choose(&rooms, alone) {
                Some(at) => {
                    let mut job = job;
                    let plain = !alone && !job.has_images() && !job.has_audio() && job.params.insight.is_none() && job.params.steer.is_none();
                    // TODO(rusty-bends-overhaul): one decision for all cards: each gets the request or none
                    // but the one that replies, and no card has a user then.
                    let all = plain && rooms.iter().all(|r| r.users == 0 && r.lanes > 0) && together.is_some_and(|least| worth_together(job.prompt.len(), rooms[at].known, rooms.len(), least));
                    reading = None;
                    if all {
                        *number += 1;
                        reading = Some(*number);
                        let own = |goes_on| Some(Together { home: at, goes_on, number: *number });
                        for card in (0..rooms.len()).filter(|&c| c != at) {
                            let mut job = reader(&job);
                            job.params.together = own(false);
                            let there = Arc::clone(&desk.cards[card].there);
                            desk.cards[card].next = Some((seated(job, 0, &there, false), false));
                        }
                        job.params.together = own(true);
                    }
                    let base = desk.cards[..at].iter().map(|c| c.lanes).sum();
                    let card = &mut desk.cards[at];
                    card.known.push_front(job.prompt.clone());
                    card.known.truncate(REMEMBERED);
                    card.next = Some((seated(job, base, &card.there, alone), alone));
                    drop(desk);
                    hall.bell.notify_all();
                    continue;
                }
                None => held = Some(job),
            }
        }
        drop(hall.bell.wait_timeout(desk, LOOK));
    }
}

impl GenEngine for UsersOverCards {
    fn spec(&self) -> &ModelSpec {
        self.first().spec()
    }
    fn max_ctx(&self) -> u64 {
        self.first().max_ctx()
    }
    /// Of each card.
    fn hbm_bytes(&self) -> [u64; 5] {
        self.first().hbm_bytes()
    }
    fn reads_together(&self) -> Option<usize> {
        self.cards.iter().map(|c| c.reads_together()).collect::<Option<Vec<_>>>()?.into_iter().max()
    }
    fn lanes(&self) -> usize {
        self.cards.iter().map(|c| c.lanes()).sum()
    }
    fn generate_cancellable(&mut self, prompt: &[i32], params: &GenParams, cancel: Option<&AtomicBool>, on_token: &mut dyn FnMut(i32)) -> Result<GenReport, String> {
        self.cards[0].generate_cancellable(prompt, params, cancel, on_token)
    }
    /// On the card that holds the chat.
    fn read_ahead(&mut self, last: &[i32], ids: &[i32], steer: Option<crate::steer::Request>, cancel: &AtomicBool) -> Result<Option<GenReport>, String> {
        let at = (0..self.cards.len()).max_by_key(|&i| (knows(&self.known[i], last), std::cmp::Reverse(i))).unwrap_or(0);
        self.cards[at].read_ahead(last, ids, steer, cancel)
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        self.first().live_profile()
    }
    fn is_poisoned(&self) -> bool {
        self.cards.iter().any(|c| c.is_poisoned())
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<Mutex<Option<String>>>> {
        self.first().teardown_status()
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.first().vision_spec()
    }
    fn vision_shares_decode_rope(&self) -> bool {
        self.first().vision_shares_decode_rope()
    }
    fn lanes_keep_media(&self) -> bool {
        self.first().lanes_keep_media()
    }
    fn set_request_images(&mut self, images: Vec<crate::vision::PreparedImage>) -> Result<(), String> {
        self.cards[0].set_request_images(images)
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.first().spec_info()
    }
    /// Of each card: the constructor takes only cards that hold the same parts in the same formats.
    fn weight_parts(&self) -> Vec<(&'static str, String)> {
        self.first().weight_parts()
    }
    fn idle_work(&mut self, waiting: &dyn Fn() -> u64) {
        self.cards.iter_mut().for_each(|c| c.idle_work(waiting));
    }
    fn before_release(&mut self) {
        self.cards.iter_mut().for_each(|c| c.before_release());
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        let together = self.reads_together();
        let hall = Hall::default();
        hall.desk().cards = self.cards.iter().zip(&mut self.known).map(|(c, known)| Card { known: std::mem::take(known), lanes: c.lanes().max(1), view: vec![LaneView { state: "free", ..LaneView::default() }; c.lanes().max(1)], ..Card::default() }).collect();
        let served = crate::threads::scope(|scope| {
            for (card, engine) in self.cards.iter_mut().enumerate() {
                let hall = &hall;
                scope.spawn(move || {
                    let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.serve_lanes(&mut CardFeed { hall, card })));
                    let served = served.unwrap_or_else(|_| Err("the engine of a card panicked".into()));
                    let mut desk = hall.desk();
                    let early = !desk.closed;
                    let own = &mut desk.cards[card];
                    own.view.iter_mut().for_each(|v| *v = LaneView { state: "free", ..LaneView::default() });
                    if early || served.is_err() {
                        own.over = Some(served.map_err(|e| format!("card {card}: {e}")));
                    }
                    drop(desk);
                    hall.bell.notify_all();
                });
            }
            hand_out(&hall, feed, together, &mut self.number, self.way.as_ref());
        });
        let desk = hall.desk.into_inner().unwrap_or_else(|e| e.into_inner());
        let free: Vec<LaneView> = desk.cards.iter().flat_map(|c| c.view.iter().cloned()).collect();
        feed.lanes(&free);
        let mut all = served.map_err(String::from);
        for (card, known) in desk.cards.into_iter().zip(&mut self.known) {
            *known = card.known;
            if let Some((job, _)) = card.next {
                turn_away(job, "a card of this model stopped");
            }
            match card.over {
                Some(Err(e)) if all.is_ok() => all = Err(e),
                Some(Ok(())) if all.is_ok() => all = Err("a card ended before its line".into()),
                _ => {}
            }
        }
        all
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_request_goes_to_the_card_with_the_fewest_users_then_to_the_one_that_knows_it() {
        let room = |users, lanes, alone, known| Room { users, lanes, alone, known };
        assert_eq!(choose(&[room(1, 2, false, 900), room(0, 2, false, 0)], false), Some(1));
        assert_eq!(choose(&[room(1, 2, false, 5), room(1, 2, false, 900)], false), Some(1));
        assert_eq!(choose(&[room(0, 1, false, 0), room(0, 1, false, 0)], false), Some(0));
        assert_eq!(choose(&[room(1, 1, false, 0), room(2, 2, false, 0)], false), None);
        assert_eq!(choose(&[room(1, 4, true, 0), room(2, 4, false, 0)], false), Some(1));
        assert_eq!(choose(&[room(1, 4, false, 0), room(2, 4, false, 0)], true), None);
        assert_eq!(choose(&[room(1, 4, false, 0), room(0, 4, false, 0)], true), Some(1));
        // (the chat's card, unless it is two users behind or knows little more)
        assert_eq!(choose(&[room(1, 4, false, 9000), room(0, 4, false, 10)], false), Some(0));
        assert_eq!(choose(&[room(2, 4, false, 9000), room(0, 4, false, 10)], false), Some(1));
        assert_eq!(choose(&[room(1, 1, false, 9000), room(0, 1, false, 10)], false), Some(1));
        assert_eq!(choose(&[], false), None);
    }

    /// An engine of one card: replies with its prompt's numbers plus one, one every millisecond.
    struct Echo {
        spec: ModelSpec,
        /// Fails at this token.
        fails: Option<i32>,
        /// Reads prompts of this length together, and notes the requests it got.
        together: Option<usize>,
        got: Arc<Mutex<Vec<Option<Together>>>>,
        /// The numbers of the common readings another user waited for. It ends one only when it is called.
        called: Option<Arc<Mutex<Vec<u64>>>>,
        /// The formats it loaded its weights in.
        parts: Vec<(&'static str, String)>,
    }

    impl GenEngine for Echo {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [1; 5]
        }
        fn reads_together(&self) -> Option<usize> {
            self.together
        }
        fn weight_parts(&self) -> Vec<(&'static str, String)> {
            self.parts.clone()
        }
        fn generate_cancellable(&mut self, prompt: &[i32], params: &GenParams, _: Option<&AtomicBool>, on_token: &mut dyn FnMut(i32)) -> Result<GenReport, String> {
            self.got.lock().unwrap().push(params.together);
            let since = std::time::Instant::now();
            while let (Some(t), Some(called)) = (params.together, &self.called) {
                if called.lock().unwrap().contains(&t.number) {
                    break;
                }
                assert!(since.elapsed() < Duration::from_secs(20), "nobody called");
                std::thread::sleep(Duration::from_micros(100));
            }
            if params.together.is_some_and(|t| !t.goes_on) {
                return Ok(GenReport { stopped_by_cancel: true, ..GenReport::default() });
            }
            for &t in prompt {
                std::thread::sleep(Duration::from_millis(1));
                assert_ne!(self.fails, Some(t), "a card that fails");
                on_token(t + 1);
            }
            Ok(GenReport { generated_tokens: prompt.iter().map(|t| t + 1).collect(), ..GenReport::default() })
        }
    }

    pub fn echo() -> Box<dyn GenEngine> {
        Box::new(Echo { spec: crate::engine::gemma4::tests::e2b(), fails: None, together: None, got: Arc::default(), called: None, parts: Vec::new() })
    }

    fn cards(n: usize, fails: Option<i32>) -> UsersOverCards {
        let engine = || Box::new(Echo { spec: crate::engine::gemma4::tests::e2b(), fails, together: None, got: Arc::default(), called: None, parts: Vec::new() }) as Box<dyn GenEngine>;
        UsersOverCards::new((0..n).map(|_| engine()).collect()).unwrap()
    }

    struct Line {
        jobs: VecDeque<LaneJob>,
        /// No request is shown before that many came to their end.
        seen: Vec<usize>,
    }

    impl LaneFeed for Line {
        fn head(&mut self, idle: bool) -> FeedHead {
            match self.jobs.front() {
                Some(_) => FeedHead::Job { exclusive: false },
                None if idle => FeedHead::End,
                None => FeedHead::Empty,
            }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.jobs.pop_front()
        }
        fn lanes(&mut self, view: &[LaneView]) {
            self.seen.push(view.iter().filter(|v| v.busy).count());
        }
    }

    fn line(n: u64) -> (Line, Vec<mpsc::Receiver<LaneOut>>) {
        let (mut jobs, mut ends) = (VecDeque::new(), Vec::new());
        for id in 0..n {
            let (tx, rx) = mpsc::channel();
            let out = Box::new(move |e| _ = tx.send(e));
            let prompt = (0..20).map(|t| 1000 * id as i32 + t).collect();
            jobs.push_back(LaneJob { id, prompt, params: GenParams::default(), images: None, audio: None, cancel: Arc::default(), out });
            ends.push(rx);
        }
        (Line { jobs, seen: vec![] }, ends)
    }

    #[test]
    fn every_user_gets_the_reply_of_one_card_and_all_cards_work() {
        for n in 1..=8 {
            let mut all = cards(n, None);
            assert_eq!(all.lanes(), n);
            let (mut feed, ends) = line(20);
            all.serve_lanes(&mut feed).unwrap();
            let mut lanes = std::collections::BTreeSet::new();
            for (id, end) in ends.into_iter().enumerate() {
                let events: Vec<_> = end.try_iter().collect();
                let tokens: Vec<i32> = events.iter().filter_map(|e| if let LaneOut::Token(t) = e { Some(*t) } else { None }).collect();
                assert_eq!(tokens, (1..=20).map(|t| 1000 * id as i32 + t).collect::<Vec<_>>());
                assert!(matches!(events.last(), Some(LaneOut::Done(d)) if d.report.is_ok()));
                assert_eq!(events.iter().filter(|e| matches!(e, LaneOut::Done(_))).count(), 1);
                lanes.extend(events.iter().filter_map(|e| if let LaneOut::Started { lane, .. } = e { Some(*lane) } else { None }));
            }
            assert_eq!(lanes, (0..n).collect(), "{n} cards");
            assert!(feed.seen.iter().max() <= Some(&n) && feed.seen.last() == Some(&0));
        }
    }

    #[test]
    fn long_prompts_are_read_together_where_that_is_quicker() {
        assert!(worth_together(26_000, 0, 2, 8192) && worth_together(26_000, 8000, 2, 8192));
        assert!(!worth_together(26_000, 9000, 2, 8192) && worth_together(26_000, 9000, 4, 8192));
        assert!(!worth_together(8000, 0, 8, 8192) && !worth_together(26_000, 0, 1, 8192) && !worth_together(100, 200, 8, 1));
    }

    /// Another user comes while the cards read a prompt together: they hear of it once.
    #[test]
    fn a_second_user_calls_the_cards_out_of_a_common_reading() {
        for n in 2..=4 {
            let called = Arc::new(Mutex::new(Vec::new()));
            let engine = || Box::new(Echo { spec: crate::engine::gemma4::tests::e2b(), fails: None, together: Some(20), got: Arc::default(), called: Some(Arc::clone(&called)), parts: Vec::new() }) as Box<dyn GenEngine>;
            let told = Arc::clone(&called);
            let mut all = UsersOverCards::new((0..n).map(|_| engine()).collect()).unwrap().with_way(Box::new(move |n| told.lock().unwrap().push(n)));
            let (mut feed, ends) = line(2);
            // Keep the second job shorter than `together` so that if job 0 finishes before
            // `hand_out` dequeues job 1 under CPU contention, job 1 cannot start a second common
            // reading with no third job to call it out.
            feed.jobs[1].prompt.truncate(10);
            all.serve_lanes(&mut feed).unwrap();
            assert!(ends.iter().all(|e| e.try_iter().any(|e| matches!(e, LaneOut::Done(d) if d.report.is_ok()))));
            assert_eq!(*called.lock().unwrap(), [1], "{n} cards");
        }
    }

    /// One user alone: every card gets the request, and one of them says it goes on. The user sees one reply.
    #[test]
    fn all_cards_get_a_long_prompt_or_only_the_one_that_replies() {
        let got: Vec<_> = (0..3).map(|_| Arc::<Mutex<Vec<Option<Together>>>>::default()).collect();
        let engine = |got: &Arc<_>| Box::new(Echo { spec: crate::engine::gemma4::tests::e2b(), fails: None, together: Some(20), got: Arc::clone(got), called: None, parts: Vec::new() }) as Box<dyn GenEngine>;
        let mut all = UsersOverCards::new(got.iter().map(engine).collect()).unwrap();
        for number in 1..=2 {
            let (mut feed, ends) = line(1);
            all.serve_lanes(&mut feed).unwrap();
            let events: Vec<_> = ends[0].try_iter().collect();
            assert_eq!(events.iter().filter(|e| matches!(e, LaneOut::Done(_))).count(), 1);
            assert_eq!(events.iter().filter(|e| matches!(e, LaneOut::Token(_))).count(), 20);
            // (the second time the first card knows the prompt, and reads what is left of it alone)
            let now: Vec<_> = got.iter().map(|g| std::mem::take(&mut *g.lock().unwrap())).collect();
            if number == 1 {
                let to = |goes_on| vec![Some(Together { home: 0, goes_on, number })];
                assert_eq!(now, [to(true), to(false), to(false)]);
            } else {
                assert_eq!(now, [vec![None], vec![], vec![]]);
            }
        }
        // several users at once: each has a card
        let (mut feed, _ends) = line(9);
        all.serve_lanes(&mut feed).unwrap();
        let now: Vec<_> = got.iter().flat_map(|g| g.lock().unwrap().clone()).collect();
        assert_eq!(now.iter().filter(|t| t.is_none_or(|t| t.goes_on)).count(), 9);
        let numbers = |goes_on| { let mut n: Vec<_> = now.iter().flatten().filter(|t| t.goes_on == goes_on).map(|t| t.number).collect(); n.sort(); n };
        assert_eq!(numbers(false), numbers(true).into_iter().flat_map(|n| [n, n]).collect::<Vec<_>>());
    }

    /// The next turn of a chat finds the card of the one before, though the session ended between them.
    #[test]
    fn a_chat_goes_back_to_its_card_in_a_later_session() {
        let mut all = cards(2, None);
        let run = |all: &mut UsersOverCards, prompts: Vec<Vec<i32>>| -> Vec<usize> {
            let (mut feed, ends) = line(prompts.len() as u64);
            feed.jobs.iter_mut().zip(prompts).for_each(|(job, prompt)| job.prompt = prompt);
            all.serve_lanes(&mut feed).unwrap();
            ends.iter().map(|end| end.try_iter().find_map(|e| if let LaneOut::Started { lane, .. } = e { Some(lane) } else { None }).unwrap()).collect()
        };
        let chat = |of: i32, n: i32| -> Vec<i32> { (0..n).map(|t| of + t % 7).collect() };
        // (short enough to be quick, longer than what makes a card worth it)
        let n = WORTH as i32 + 100;
        assert_eq!(run(&mut all, vec![chat(0, n), chat(50, n)]), [0, 1]);
        assert_eq!(run(&mut all, vec![chat(50, n + 20)]), [1]);
        assert_eq!(run(&mut all, vec![chat(0, n + 20)]), [0]);
    }

    /// What the server lists as the load's formats comes from the engine it holds. Over several
    /// cards that is this one: it answers with the formats every card loaded, and cards that
    /// loaded different ones are no alias.
    #[test]
    fn the_cards_answer_with_the_formats_each_of_them_loaded() {
        let engine = |parts: &[(&'static str, &str)]| {
            let parts = parts.iter().map(|&(part, format)| (part, format.to_string())).collect();
            Box::new(Echo { spec: crate::engine::gemma4::tests::e2b(), fails: None, together: None, got: Arc::default(), called: None, parts }) as Box<dyn GenEngine>
        };
        let fp8 = [("dense", "fp8"), ("experts", "mxfp4"), ("recurrent", "fp8"), ("head", "bf16")];
        for cards in 1..=4 {
            let all = UsersOverCards::new((0..cards).map(|_| engine(&fp8)).collect()).unwrap();
            assert_eq!(all.weight_parts(), engine(&fp8).weight_parts(), "{cards} cards");
            assert_eq!(all.weight_parts().len(), 4);
        }
        // (a family whose spec says all has no parts on one card and none over several)
        assert!(UsersOverCards::new(vec![engine(&[]), engine(&[])]).unwrap().weight_parts().is_empty());
        let mixed = UsersOverCards::new(vec![engine(&fp8), engine(&[("dense", "bf16"), ("experts", "mxfp4"), ("recurrent", "fp8"), ("head", "bf16")])]);
        assert!(mixed.is_err_and(|e| e.contains("different loads")));
        assert!(UsersOverCards::new(vec![engine(&fp8), engine(&[])]).is_err());
    }

    #[test]
    fn a_card_that_stops_ends_the_session_and_leaves_no_request_without_an_answer() {
        let mut all = cards(3, Some(2007));
        let (mut feed, ends) = line(12);
        assert!(all.serve_lanes(&mut feed).unwrap_err().contains("panicked"));
        // (those the feed still holds are its owner's to end)
        let left = feed.jobs.len();
        let over = ends.iter().enumerate().filter(|(id, end)| *id == 2 || end.try_iter().any(|e| matches!(e, LaneOut::Done(_)))).count();
        assert_eq!(over + left, 12);
    }
}
