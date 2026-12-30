//! One prompt read by several cards in rotation ([`super::rotation`]), for any model family.
//!
//! Each card is a process with the whole load. A family says once what a block of its prompt leaves for
//! the next one ([`Leaves`]) and how it reads one block ([`Reader`]). From that come the moves between
//! the cards, the order of the blocks, and how a prompt ends early. The programs are those of one card,
//! on whole blocks, so the prompt's state and rows have the same bits.
use super::{rotation::*, seat::{BOARD, CARDS, RANK}, Together};
use crate::engine::{direct_host::SavedRows, direct_state::PromptState};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{cell::Cell, ops::Range, path::PathBuf, sync::Arc, time::{Duration, Instant}};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// How long a card waits for another one's load.
const LOAD: Duration = Duration::from_secs(600);
/// And for a thing of a prompt: many times what a block takes, of which the next card is a layer behind.
const PATIENCE: Duration = Duration::from_secs(10);
/// The shortest prompt a server's cards read together: below it the hand-over to the card that replies
/// eats what they gain.
pub(crate) const LEAST: usize = 8192;

/// This process's place among the cards that read prompts together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    board: PathBuf,
    card: usize,
    cards: usize,
}

impl Group {
    /// `None`: this card reads its prompts alone.
    pub(crate) fn of_environment() -> Result<Option<Self>> {
        let Some(board) = std::env::var_os(BOARD) else { return Ok(None) };
        let number = |name: &str| -> Result<usize> {
            let value = std::env::var(name).map_err(|e| format!("{BOARD} needs {name}: {e}"))?;
            Ok(value.trim().parse().map_err(|_| format!("{name} expects a number, got {value:?}"))?)
        };
        Self::new(board.into(), number(RANK)?, number(CARDS)?)
    }

    fn new(board: PathBuf, card: usize, cards: usize) -> Result<Option<Self>> {
        if cards == 1 && card == 0 {
            return Ok(None);
        }
        if !(2..=MAX_CARDS).contains(&cards) || card >= cards {
            return Err(format!("card {card} of {cards}: prompts are read by 2 to {MAX_CARDS} cards together").into());
        }
        Ok(Some(Self { board, card, cards }))
    }

    /// Refuses, before a card is opened, what cards that read together cannot do yet: whether the load has
    /// it, and what it is.
    // TODO(rusty-bends-overhaul): no request of a load that passed gets another reply than on one card.
    pub(crate) fn check(&self, not_yet: &[(bool, &str)]) -> Result<()> {
        match not_yet.iter().find(|(asked, _)| *asked) {
            Some((_, what)) => Err(format!("{} cards that read prompts together do not take {what} yet", self.cards).into()),
            None => Ok(()),
        }
    }
}

/// What a block of a prompt leaves on its card for the blocks behind it.
pub(crate) struct Leaves {
    /// The engine, for the log.
    pub what: &'static str,
    /// Rows of a block.
    pub rows: u64,
    /// What carries over, each with its name for messages, for every kind of block. Blocks of several
    /// kinds take turns, as those of a state that lies in one of two banks.
    pub carried: Vec<Vec<(Carried, String)>>,
    /// The caches among them, by form.
    pub saved: Vec<SavedRows>,
    /// What a drafter that reads the block behind the target leaves. It goes on whole.
    pub drafter: Vec<Range<u64>>,
}

fn range(s: Span) -> Range<u64> {
    s.address()..s.address() + s.bytes()
}

impl Leaves {
    /// Those of a load whose prompts leave `state`, in blocks of `rows` rows. `parts`: its caches and the
    /// pieces its state consists of, each with the layer it belongs to.
    // TODO(rusty-bends-overhaul): the pieces are the whole state, each byte once, and every cache is named.
    pub(crate) fn of(state: &PromptState, rows: u64, parts: &[(Span, usize)]) -> std::result::Result<Self, String> {
        let no = |why: String| Err(format!("{}: {why}", state.what));
        let caches: Vec<Span> = state.rows.iter().flat_map(|p| p.caches.iter().copied()).collect();
        let (all, own): (Vec<_>, Vec<_>) = parts.iter().partition(|(s, _)| caches.contains(s));
        if all.len() != caches.len() || caches.iter().any(|c| !all.iter().any(|(s, _)| s == c)) {
            return no(format!("{} of {} caches have a layer", all.len(), caches.len()));
        }
        let inside = |s: &Span| state.state.iter().any(|whole| whole.contains(*s));
        let bytes = |all: &mut dyn Iterator<Item = u64>| all.sum::<u64>();
        let overlap = own.iter().enumerate().any(|(i, (a, _))| own[..i].iter().any(|(b, _)| a.overlaps(*b)));
        if overlap || !own.iter().all(|(s, _)| inside(s)) || bytes(&mut own.iter().map(|(s, _)| s.bytes())) != bytes(&mut state.state.iter().map(|s| s.bytes())) {
            return no("the pieces of its state are not the whole of it".into());
        }
        let carried = |goes, what: &str, parts: Vec<(Span, usize)>| -> Vec<(Carried, String)> {
            parts.into_iter().map(|(s, layer)| (Carried { goes, from: range(s), to: range(s) }, format!("{what} of layer {layer}"))).collect()
        };
        let mut both = carried(Goes::Next, "the state", own);
        both.extend(carried(Goes::All, "the K/V rows", all));
        Ok(Self { what: state.what, rows, carried: vec![both], saved: state.rows.clone(), drafter: state.drafter.iter().map(|&s| range(s)).collect() })
    }

    /// Blocks that leave this and blocks that leave `other` by turns, the first one this. The two differ
    /// only in where the state lies.
    // TODO(rusty-bends-overhaul): blocks of all kinds hand on the same things in the same order.
    pub(crate) fn in_turn_with(mut self, other: Self) -> std::result::Result<Self, String> {
        let told = |l: &Self| -> Vec<(Goes, u64, String)> { l.carried[0].iter().map(|(c, name)| (c.goes, c.from.end - c.from.start, name.clone())).collect() };
        let rows = |l: &Self| -> Vec<_> { l.carried[0].iter().filter(|(c, _)| c.goes == Goes::All).map(|(c, _)| c.clone()).collect() };
        if told(&self) != told(&other) || rows(&self) != rows(&other) || (self.rows, &self.drafter) != (other.rows, &other.drafter) {
            return Err(format!("{}: blocks in turn leave different things", self.what));
        }
        self.carried.extend(other.carried);
        Ok(self)
    }
}

/// The moves of a block, and the bytes of each.
pub(crate) struct Moves {
    pub(crate) rows: u64,
    /// Rows that lie together in every cache.
    grain: u64,
    /// Of a block.
    pub(crate) launches: usize,
    /// By kind of block.
    pub(crate) carried: Vec<Vec<Carried>>,
    pub(crate) moves: Vec<Move>,
    /// The caches of each move that takes rows.
    caches: Vec<Vec<SavedRows>>,
    pub(crate) bytes: Vec<usize>,
    names: Vec<String>,
}

impl Moves {
    /// `uses`: what each launch of a block reads and writes of what `leaves` names, for every kind of block.
    // TODO(rusty-bends-overhaul): a thing leaves behind the same launch of every block and arrives in front
    // of the same one, of whatever kind the two are.
    pub(crate) fn new(leaves: &Leaves, uses: &[Vec<Uses>]) -> Result<Self> {
        let carried: Vec<Vec<Carried>> = leaves.carried.iter().map(|kind| kind.iter().map(|c| c.0.clone()).collect()).collect();
        let kinds = carried.len();
        let launches = uses.first().map_or(0, Vec::len);
        if kinds == 0 || uses.len() != kinds || uses.iter().any(|u| u.len() != launches) {
            return Err(format!("{}: blocks of {kinds} kinds and the launches of {}", leaves.what, uses.len()).into());
        }
        let mut each = carried.iter().enumerate().map(|(k, c)| moves(&uses[k], &uses[(k + 1) % kinds], c));
        let moves = each.next().ok_or("no kind of block")??;
        for other in each {
            if other? != moves {
                return Err(format!("{}: blocks of another kind hand on at other launches", leaves.what).into());
            }
        }
        // (the rows of the caches lie in the same places for every kind)
        let of = |m: &Move| -> Vec<SavedRows> {
            let ours = |c: &Span| m.what.iter().any(|&i| carried[0][i].from.start == c.address());
            let all = leaves.saved.iter().map(|s| SavedRows { caches: s.caches.iter().copied().filter(ours).collect(), ..s.clone() });
            all.filter(|s| m.goes == Goes::All && !s.caches.is_empty()).collect()
        };
        let caches: Vec<_> = moves.iter().map(of).collect();
        let names = moves.iter().map(|m| leaves.carried[0][m.what[0]].1.clone()).collect();
        let grain = leaves.saved.iter().map(|s| s.block).max().unwrap_or(1);
        // TODO(rusty-bends-overhaul): a block of prompt rows is whole pieces of every form of cache.
        if leaves.rows == 0 || leaves.saved.iter().any(|s| s.block == 0 || !grain.is_multiple_of(s.block)) || !leaves.rows.is_multiple_of(grain) {
            return Err(format!("{}: blocks of {} rows do not end where its caches' rows do", leaves.what, leaves.rows).into());
        }
        let mut all = Self { rows: leaves.rows, grain, launches, carried, moves, caches, bytes: vec![], names };
        for m in 0..all.moves.len() {
            let bytes = length(&all.leaves(m, 0)?);
            if bytes == 0 || bytes != length(&all.arrives(m, 0)?) {
                return Err("a move of a block without bytes".into());
            }
            all.bytes.push(bytes.try_into()?);
        }
        Ok(all)
    }

    /// The ranges move `m` takes from, for a block whose first row is `pos`.
    pub(crate) fn leaves(&self, m: usize, pos: u64) -> Result<Vec<Range<u64>>> {
        self.ranges(m, pos, |c| &c.from)
    }

    /// The ranges it goes to on the other card.
    pub(crate) fn arrives(&self, m: usize, pos: u64) -> Result<Vec<Range<u64>>> {
        self.ranges(m, pos, |c| &c.to)
    }

    // TODO(rusty-bends-overhaul): the ranges of a cache are exactly the block's rows of it, and what
    // leaves and what arrives have the same lengths in the same order.
    fn ranges(&self, m: usize, pos: u64, side: impl Fn(&Carried) -> &Range<u64>) -> Result<Vec<Range<u64>>> {
        let at = &self.moves[m];
        if at.goes == Goes::Next {
            let kind = (pos / self.rows) as usize % self.carried.len();
            return Ok(at.what.iter().map(|&i| side(&self.carried[kind][i]).clone()).collect());
        }
        if !pos.is_multiple_of(self.grain) {
            return Err("a block in rotation starts in the middle of a cache's rows".into());
        }
        let mut out: Vec<Range<u64>> = Vec::new();
        for part in &self.caches[m] {
            let layout = part.layout(self.grain)?;
            let mut own = Vec::new();
            for tile in pos / self.grain..(pos + self.rows) / self.grain {
                own.extend(layout.tile_ranges(tile)?);
            }
            own.sort_unstable();
            for (from, bytes) in own {
                match out.last_mut().filter(|r| r.end == from) {
                    Some(r) => r.end += bytes,
                    None => out.push(from..from + bytes),
                }
            }
        }
        Ok(out)
    }
}

fn length(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|r| r.end - r.start).sum()
}

/// The memory of a card between two launches.
pub(crate) trait Hbm {
    /// Copies what lies at `from` to `to`, which is as long.
    fn take(&mut self, from: &Range<u64>, to: &mut [u8]) -> std::result::Result<(), String>;
    fn put(&mut self, to: &Range<u64>, bytes: &[u8]) -> std::result::Result<(), String>;
}

/// That of a session, whose allocations `areas` hold all that moves.
pub(crate) struct Card<'c> {
    pub session: &'c mut DagSession,
    pub areas: &'c [ResidentBuffer],
}

impl Card<'_> {
    fn area(&self, r: &Range<u64>) -> std::result::Result<(ResidentBuffer, u64), String> {
        let holds = |a: &&ResidentBuffer| a.address() <= r.start && r.end <= a.address() + a.span().bytes();
        self.areas.iter().find(holds).map(|a| (*a, r.start - a.address())).ok_or_else(|| "a move of a block outside its allocations".into())
    }
}

impl Hbm for Card<'_> {
    fn take(&mut self, from: &Range<u64>, to: &mut [u8]) -> std::result::Result<(), String> {
        let (area, offset) = self.area(from)?;
        let mut at = 0;
        let copied = self.session.consume_range(area, offset, from.end - from.start, |piece| {
            to[at..at + piece.len()].copy_from_slice(piece);
            at += piece.len();
            Ok(())
        });
        copied.map_err(|e| e.to_string())?;
        if at == to.len() { Ok(()) } else { Err("a move of a block came short".into()) }
    }

    fn put(&mut self, to: &Range<u64>, bytes: &[u8]) -> std::result::Result<(), String> {
        let (area, offset) = self.area(to)?;
        self.session.upload_range(area, offset, bytes).map_err(|e| e.to_string())
    }
}

/// How a family reads the blocks of one prompt on its card.
pub(crate) trait Reader {
    type Card<'c>: Hbm
    where
        Self: 'c;
    fn card(&mut self) -> Self::Card<'_>;
    /// Another card reads `block`.
    fn skip(&mut self, block: &[i32]) -> Result<()>;
    /// Reads `block`, which comes next, up to a state the next one can start from. Calls `turn` around
    /// every launch and, where the drafter reads the rows too, around that. `next`: the block this card
    /// reads after this one, behind the tokens between them. `false`: `stop` said so on the way.
    fn read(&mut self, block: &[i32], next: Option<[&[i32]; 2]>, turn: &mut Turn<'_>, stop: &dyn Fn() -> bool) -> Result<bool>;
}

/// The prompt that is read, and how.
pub(crate) struct Asked<'a> {
    /// Whole blocks.
    pub tokens: &'a [i32],
    /// Where the first one starts: at a block of the first kind.
    pub first: usize,
    /// The first row the drafter needs, if there is one. It reads the block with that row and all behind it.
    pub drafts: Option<usize>,
    pub who: Together,
}

/// How the common reading of a prompt's blocks ended for this card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Read {
    /// The card stands behind that many of the tokens, with everything of the prompt so far.
    Here(usize),
    /// Another card goes on, or the prompt was cancelled.
    Elsewhere,
    /// The cards do not read this one together, and this card is the one to read it.
    Alone,
}

/// Where the time of a card's own blocks went.
#[derive(Clone, Copy, Debug, Default)]
struct Spent {
    waited: Duration,
    out: Duration,
    back: Duration,
    /// From the moment another card began to hand a thing over until it lay here, summed over those
    /// this card already waited for, and how many those were.
    trip: Duration,
    trips: u32,
    bytes: [u64; 2],
}

/// This card's part in the prompts that the cards of its group read together.
pub(crate) struct Relay {
    what: &'static str,
    board: Arc<Board>,
    moves: Moves,
    /// What the drafter leaves. It goes on whole behind each block, at the place behind the moves.
    drafter: Vec<Range<u64>>,
    /// The prompt being read: its blocks, the row the first one starts at, and the first one the drafter needs.
    now: Option<(Rotation, usize, Option<usize>)>,
    spent: Spent,
    /// This card told the others whether it reads the prompt with them.
    told: Cell<bool>,
}

impl Relay {
    /// Joins the other cards of `group`. Waits for all of them.
    pub(crate) fn open(group: &Group, leaves: Leaves, uses: &[Vec<Uses>]) -> Result<Self> {
        let moves = Moves::new(&leaves, uses)?;
        let kind = |goes| {
            let of = moves.moves.iter().zip(&moves.bytes).filter(move |(m, _)| m.goes == goes);
            (of.clone().count(), of.map(|(_, b)| b).sum::<usize>())
        };
        let (states, rows) = (kind(Goes::Next), kind(Goes::All));
        let own = Some(length(&leaves.drafter) as usize).filter(|&n| n > 0);
        let names = moves.names.iter().cloned().chain(own.map(|_| "the drafter's state".into())).collect();
        let shape = Shape { cards: group.cards, places: moves.bytes.iter().copied().chain(own).collect(), names };
        let mib = |n: usize| n as f64 / f64::from(1 << 20);
        eprintln!(
            "[gaudium] {} prompt blocks in rotation: card {} of {}, a block hands on {} states of {:.1} MiB in all and {} sets of rows of {:.1} MiB in all, the drafter {:.1} MiB, board {:.0} MiB",
            leaves.what, group.card, group.cards, states.0, mib(states.1), rows.0, mib(rows.1), mib(own.unwrap_or(0)), mib(shape.bytes())
        );
        let board = Arc::new(Board::open(&group.board, shape, group.card, LOAD, PATIENCE)?);
        Ok(Self { what: leaves.what, board, moves, drafter: leaves.drafter, now: None, spent: Spent::default(), told: Cell::new(true) })
    }

    /// Rows of a block.
    pub(crate) fn rows(&self) -> usize {
        self.moves.rows as usize
    }

    /// How the cards of a run without a server read every prompt: the first one goes on.
    pub(crate) fn standalone(&self) -> Together {
        Together { home: 0, goes_on: self.board.card() == 0, number: 0 }
    }

    /// A request comes that the cards are to read together.
    pub(crate) fn asked(&self) {
        self.told.set(false);
    }

    /// It is over: if this card did not read it with the others, they learn that now.
    // TODO(rusty-bends-overhaul): every card answers once for each request that all got.
    pub(crate) fn over(&self) {
        if !self.told.replace(true) {
            self.board.pass();
        }
    }

    /// This card cannot read the prompt it got with the others. They learn it now and not when its reply is
    /// complete: they wait [`PATIENCE`] for it and give up the group behind that.
    // TODO(rusty-bends-overhaul): a card that got a prompt with the others begins it with them or says at once
    // that it does not.
    pub(crate) fn alone(&self, who: Together) -> Read {
        self.over();
        if who.goes_on { Read::Alone } else { Read::Elsewhere }
    }

    /// In front of launch `launch` of `block` (`None`: behind the last block, all launches): brings what it needs.
    fn arrive(&mut self, card: &mut impl Hbm, block: usize, launch: Option<usize>) -> Result<()> {
        let (rotation, first, _) = self.now.ok_or("no prompt in rotation")?;
        for m in 0..self.moves.moves.len() {
            let at = &self.moves.moves[m];
            if launch.is_some_and(|l| l != at.before) {
                continue;
            }
            let from = match at.goes {
                Goes::Next => block.saturating_sub(1)..block,
                Goes::All => rotation.arriving(block),
            };
            for from in from {
                let ranges = self.moves.arrives(m, (first + from * self.rows()) as u64)?;
                self.bring(card, &ranges, rotation.owner(from), from, m)?;
            }
        }
        Ok(())
    }

    /// Brings what `block` of the card with turn `turn` left at `place` into `ranges`.
    fn bring(&mut self, card: &mut impl Hbm, ranges: &[Range<u64>], turn: usize, block: usize, place: usize) -> Result<()> {
        let spent = &mut self.spent;
        let mut began = None;
        let taken = self.board.take(self.board.at_turn(turn), block, place, |bytes| {
            began = Some(Instant::now());
            let mut rest = bytes;
            for r in ranges {
                let (own, more) = rest.split_at((r.end - r.start) as usize);
                card.put(r, own)?;
                rest = more;
            }
            spent.bytes[1] += bytes.len() as u64;
            Ok(())
        })?;
        spent.waited += taken.waited;
        spent.back += began.map_or(Duration::ZERO, |b| b.elapsed());
        if taken.waited > Duration::from_micros(50) {
            spent.trip += taken.age;
            spent.trips += 1;
        }
        Ok(())
    }

    /// Puts `ranges` at `place`, as what `block` of this card leaves there.
    fn hand_on(&mut self, card: &mut impl Hbm, ranges: &[Range<u64>], block: usize, place: usize) -> Result<()> {
        let began = Instant::now();
        self.board.post(block, place, |mut rest| {
            for r in ranges {
                let (own, more) = rest.split_at_mut((r.end - r.start) as usize);
                card.take(r, own)?;
                rest = more;
            }
            if rest.is_empty() { Ok(()) } else { Err("a move of a block came short".into()) }
        })?;
        self.spent.out += began.elapsed();
        self.spent.bytes[0] += length(ranges);
        Ok(())
    }

    /// Whether the drafter reads the rows of `block`.
    // TODO(rusty-bends-overhaul): from the first block it reads on it reads every one.
    fn drafts(&self, block: usize) -> bool {
        self.now.is_some_and(|(_, first, from)| from.is_some_and(|row| first + (block + 1) * self.rows() > row))
    }

    /// Before the drafter reads the rows of `block`: its state behind the block before.
    fn drafter_in(&mut self, card: &mut impl Hbm, block: usize) -> Result<()> {
        let (rotation, _, _) = self.now.ok_or("no prompt in rotation")?;
        let Some(before) = block.checked_sub(1).filter(|&b| self.drafts(b)) else { return Ok(()) };
        let own = self.drafter.clone();
        self.bring(card, &own, rotation.owner(before), before, self.moves.moves.len())
    }

    /// Behind launch `launch` of `block`: hands on what nothing in the block writes any more.
    fn leave(&mut self, card: &mut impl Hbm, block: usize, launch: usize) -> Result<()> {
        let (_, first, _) = self.now.ok_or("no prompt in rotation")?;
        for m in 0..self.moves.moves.len() {
            if self.moves.moves[m].after == launch {
                let ranges = self.moves.leaves(m, (first + block * self.rows()) as u64)?;
                self.hand_on(card, &ranges, block, m)?;
            }
        }
        Ok(())
    }

    /// Reads the blocks of `asked` together with the other cards. Every card calls this with the same.
    /// `cancelled` and `progress` (told the rows read, says whether to stop) of the card that goes on end
    /// the prompt for all cards. The other cards' own are not asked.
    // TODO(rusty-bends-overhaul): every block is read by one card, behind the state of the block before
    // it and the rows of all, and only the card that has them all goes on.
    pub(crate) fn read(&mut self, reader: &mut impl Reader, asked: &Asked<'_>, cancelled: &dyn Fn() -> bool, progress: &dyn Fn(usize) -> Result<bool>) -> Result<Read> {
        let who = asked.who;
        let mut done = self.turns(reader, asked, cancelled, progress);
        if done.is_err() && self.board.let_go() {
            done = Ok(None);
        }
        match &done {
            Ok(Some(_)) => {}
            Ok(None) if self.board.dropped() || self.board.let_go() => {}
            Ok(None) if who.goes_on && !crate::signals::term_requested() => self.board.drop_prompt(),
            // (a card that fails or is told to end takes the others with it)
            _ => self.board.stop(),
        }
        self.now = None;
        Ok(done?.unwrap_or(Read::Elsewhere))
    }

    /// `None`: stopped on the way.
    fn turns(&mut self, reader: &mut impl Reader, asked: &Asked<'_>, cancelled: &dyn Fn() -> bool, progress: &dyn Fn(usize) -> Result<bool>) -> Result<Option<Read>> {
        let (rows, &Asked { tokens, first, drafts, who }) = (self.rows(), asked);
        if tokens.is_empty() || !tokens.len().is_multiple_of(rows) || (drafts.is_some() && self.drafter.is_empty()) || !first.is_multiple_of(rows * self.moves.carried.len()) {
            return Err("cards read whole blocks together, from one of the first kind on, with a drafter only where all have one".into());
        }
        let blocks = tokens.len() / rows;
        let rotation = Rotation::new(self.board.cards(), blocks)?;
        let print = [first as u64, drafts.map_or(0, |row| row as u64 + 1)].into_iter().chain(tokens.iter().map(|&t| t as u64)).fold(0xcbf2_9ce4_8422_2325_u64, |h, t| (h ^ t).wrapping_mul(0x100_0000_01b3));
        self.told.set(true);
        // (a server's cards are idle when they get a request together. Those of one run write the reply before)
        let limit = if who.number == 0 { Duration::MAX } else { PATIENCE };
        if !self.board.begin(print ^ who.number << 1, who.home, limit)? {
            return Ok(Some(if who.goes_on { Read::Alone } else { Read::Elsewhere }));
        }
        let card = self.board.turn();
        if who.goes_on != (card == 0) {
            return Err("the cards of a group do not agree who goes on".into());
        }
        (self.now, self.spent) = (Some((rotation, first, drafts)), Spent::default());
        let board = Arc::clone(&self.board);
        let stop = || if who.goes_on { cancelled() } else { board.dropped() };
        let start = Instant::now();
        let mut own = 0;
        for block in 0..blocks {
            let input = &tokens[block * rows..(block + 1) * rows];
            if rotation.owner(block) != card {
                reader.skip(input)?;
                continue;
            }
            if !self.board.start(block) {
                return Ok(None);
            }
            // (another user waits for a card: this one reads the rest alone)
            let ends = who.goes_on && self.board.wanted(who.number);
            if ends {
                self.board.end_behind(block);
            }
            let next = block + rotation.cards();
            let next = (next < blocks && !ends).then(|| [&tokens[(block + 1) * rows..next * rows], &tokens[next * rows..(next + 1) * rows]]);
            let mut turn = Turn { relay: &mut *self, block, launch: 0, drafted: false };
            let whole = reader.read(input, next, &mut turn, &stop)?;
            if !whole {
                return Ok(None);
            }
            // TODO(rusty-bends-overhaul): behind its block a card has handed on all that the next one needs.
            if turn.launch != turn.relay.moves.launches || turn.drafted != turn.relay.drafts(block) {
                return Err(format!("a block of {} launches, of which {} ran in turn", turn.relay.moves.launches, turn.launch).into());
            }
            self.board.done(block);
            own += 1;
            let at = first + (block + 1) * rows;
            // (the protocol of a helper's owner is the same, but its answer counts for nothing)
            if progress(at)? && who.goes_on {
                return Ok(None);
            }
            if ends {
                crate::log_behind!("[gaudium] card {}: another user waits, it reads alone behind block {} of {blocks}", self.board.card(), block + 1);
                return Ok(Some(Read::Here(at - first)));
            }
        }
        let last = rotation.owner(blocks) == card;
        if last {
            self.arrive(&mut reader.card(), blocks, None)?;
            if drafts.is_some() {
                self.drafter_in(&mut reader.card(), blocks)?;
            }
            self.board.done(blocks);
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let (all, t) = (start.elapsed(), self.spent);
        crate::log_behind!(
            "[gaudium] {} card {} of {}: read {own} of {blocks} blocks of {rows} rows from row {first} in {:.1} ms, {:.1} ms a block of the prompt; waited {:.1}, handed on {:.1} MB in {:.1}, brought in {:.1} MB in {:.1}; {} arrivals it stood waiting for took {:.2} ms each",
            self.what, self.board.card(), rotation.cards(), ms(all), ms(all) / blocks as f64, ms(t.waited), t.bytes[0] as f64 / 1e6, ms(t.out), t.bytes[1] as f64 / 1e6, ms(t.back),
            t.trips, ms(t.trip) / f64::from(t.trips.max(1))
        );
        Ok(Some(if last { Read::Here(tokens.len()) } else { Read::Elsewhere }))
    }
}

/// A block's turn: what a card does around each of its launches.
pub(crate) struct Turn<'r> {
    relay: &'r mut Relay,
    block: usize,
    /// How many launches ran.
    launch: usize,
    drafted: bool,
}

impl Turn<'_> {
    /// In front of launch `launch`.
    // TODO(rusty-bends-overhaul): the launches of a block come in order, none left out.
    pub(crate) fn before(&mut self, card: &mut impl Hbm, launch: usize) -> Result<()> {
        if launch != self.launch {
            return Err(format!("launch {launch} of a block in the place of {}", self.launch).into());
        }
        self.relay.arrive(card, self.block, Some(launch))
    }

    pub(crate) fn behind(&mut self, card: &mut impl Hbm, launch: usize) -> Result<()> {
        self.relay.leave(card, self.block, launch)?;
        self.launch = launch + 1;
        if self.launch == self.relay.moves.launches {
            self.relay.arrive(card, self.block, Some(self.launch))?;
        }
        Ok(())
    }

    /// The runs of launches between which nothing comes or goes, for a family that submits several at once.
    // TODO(rusty-bends-overhaul): the runs are all launches in order, and every move lies between two.
    pub(crate) fn runs(&self) -> Vec<Range<usize>> {
        let moves = &self.relay.moves;
        let mut cuts: Vec<usize> = moves.moves.iter().flat_map(|m| [m.before, m.after + 1]).chain([0, moves.launches]).collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts.windows(2).map(|w| w[0]..w[1]).collect()
    }

    /// Around the `launches` of one of [`Self::runs`].
    pub(crate) fn before_run(&mut self, card: &mut impl Hbm, launches: &Range<usize>) -> Result<()> {
        self.before(card, launches.start)
    }

    pub(crate) fn behind_run(&mut self, card: &mut impl Hbm, launches: &Range<usize>) -> Result<()> {
        self.behind(card, launches.end - 1)
    }

    /// Whether the drafter reads the rows of this block.
    pub(crate) fn drafts(&self) -> bool {
        self.relay.drafts(self.block)
    }

    /// Before the drafter reads them.
    pub(crate) fn before_drafter(&mut self, card: &mut impl Hbm) -> Result<()> {
        self.relay.drafter_in(card, self.block)
    }

    pub(crate) fn behind_drafter(&mut self, card: &mut impl Hbm) -> Result<()> {
        self.drafted = true;
        let own = self.relay.drafter.clone();
        let place = self.relay.moves.moves.len();
        self.relay.hand_on(card, &own, self.block, place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_group_has_2_to_8_cards_and_refuses_what_it_cannot_do() {
        let group = |card, cards| Group::new("board".into(), card, cards);
        assert!(group(0, 1).unwrap().is_none());
        assert!(group(2, 2).is_err() && group(0, 9).is_err() && group(1, 1).is_err() && group(0, 0).is_err());
        let two = group(1, 2).unwrap().unwrap();
        assert!(two.check(&[(false, "a"), (false, "b")]).is_ok());
        assert!(two.check(&[(false, "a"), (true, "b")]).unwrap_err().to_string().contains(" b yet"));
    }

    const BASE: u64 = 0x1001_6000_8000_0000;
    const LAYERS: usize = 6;
    const ROWS: usize = 8;
    const CTX: u64 = 512;
    /// Rows of a sliding window's ring.
    const RING: u64 = 24;

    /// A small family with all kinds of layers: full attention, a window, and a recurrence, whose new state
    /// lies apart from the old one until its last launch; a drafter with a state of its own.
    struct Small {
        /// A block leaves the new state where the next one reads it, by turns in one of two places.
        banks: bool,
        full: Vec<Span>,
        rings: Vec<Span>,
        /// Old and new.
        states: Vec<[Span; 2]>,
        drafter: Span,
        bytes: usize,
    }

    impl Small {
        fn new(banks: bool) -> Self {
            let mut a = Arena::hbm(BASE, 1 << 20).unwrap();
            let mut span = |bytes: u64| a.persistent(bytes, 128).unwrap();
            let full = (0..2).map(|_| span(CTX * 8)).collect();
            let rings = (0..2).map(|_| span(RING * 8)).collect();
            let states = (0..2).map(|_| [span(128), span(128)]).collect();
            let drafter = span(128);
            Self { banks, full, rings, states, drafter, bytes: 1 << 20 }
        }

        /// How many kinds of blocks there are.
        fn kinds(&self) -> usize {
            1 + usize::from(self.banks)
        }

        /// Where a block of kind `kind` reads the state of a recurrence, and where it writes the new one.
        fn states(&self, l: usize, kind: usize) -> [Span; 2] {
            let [old, new] = self.states[l];
            if kind == 0 { [old, new] } else { [new, old] }
        }

        fn leaves(&self) -> Leaves {
            let next = |from: Span, to: Span| Carried { goes: Goes::Next, from: range(from), to: range(to) };
            let kind = |kind: usize| {
                let mut carried: Vec<_> = self.rings.iter().map(|&s| (next(s, s), "a ring".into())).collect();
                carried.extend((0..self.states.len()).map(|l| {
                    let [old, new] = self.states(l, kind);
                    (next(new, if self.banks { new } else { old }), "a state".into())
                }));
                carried.extend(self.full.iter().map(|&s| (Carried { goes: Goes::All, from: range(s), to: range(s) }, "rows".into())));
                carried
            };
            let saved = vec![SavedRows { caches: self.full.clone(), chunk_rows: 64, heads: 2, row_bytes: 4, block: 4 }];
            Leaves { what: "a test", rows: ROWS as u64, carried: (0..self.kinds()).map(kind).collect(), saved, drafter: vec![range(self.drafter)] }
        }

        /// Layer by layer the full, the window's and the recurrent kind, two launches each: one writes
        /// the rows or the new state, one reads what is there.
        fn uses(&self) -> Vec<Vec<Uses>> {
            let r = |s: Span| vec![range(s)];
            let of = |kind: usize| (0..LAYERS).flat_map(|l| match l % 3 {
                0 => [[vec![], r(self.full[l / 3])], [r(self.full[l / 3]), vec![]]],
                1 => [[vec![], r(self.rings[l / 3])], [r(self.rings[l / 3]), vec![]]],
                _ => [self.states(l / 3, kind).map(r), [vec![], vec![]]],
            }).collect();
            (0..self.kinds()).map(of).collect()
        }
    }

    /// A card's memory.
    struct Memory(Vec<u8>);

    impl Memory {
        fn at(&mut self, r: &Range<u64>) -> &mut [u8] {
            &mut self.0[(r.start - BASE) as usize..(r.end - BASE) as usize]
        }
        fn word(&mut self, s: Span, i: u64) -> u32 {
            u32::from_le_bytes(self.at(&(s.address() + 4 * i..s.address() + 4 * i + 4)).try_into().unwrap())
        }
        fn set(&mut self, s: Span, i: u64, v: u32) {
            self.at(&(s.address() + 4 * i..s.address() + 4 * i + 4)).copy_from_slice(&v.to_le_bytes());
        }
    }

    impl Hbm for &mut Memory {
        fn take(&mut self, from: &Range<u64>, to: &mut [u8]) -> std::result::Result<(), String> {
            to.copy_from_slice(self.at(from));
            Ok(())
        }
        fn put(&mut self, to: &Range<u64>, bytes: &[u8]) -> std::result::Result<(), String> {
            self.at(to).copy_from_slice(bytes);
            Ok(())
        }
    }

    struct Reads<'m> {
        of: &'m Small,
        m: Memory,
        pos: usize,
        drafts: Option<usize>,
        /// Submits the launches between two moves at once.
        runs: bool,
    }

    impl Reads<'_> {
        fn mix(h: u32, v: u32) -> u32 {
            (h ^ v).wrapping_mul(0x0100_0193).rotate_left(7)
        }

        /// The place of word `head` of row `row` in a full cache.
        fn full(row: u64, head: u64) -> u64 {
            (row / 64 * 2 + head) * 64 + row % 64
        }

        /// Launch `launch` on the rows `x`, which it changes.
        fn launch(&mut self, launch: usize, x: &mut [u32]) {
            let (l, first, pos) = (launch / 2, launch.is_multiple_of(2), self.pos as u64);
            let of = self.of;
            match (l % 3, first) {
                (0, true) => for (r, v) in (pos..).zip(x.iter()) {
                    for head in 0..2 {
                        self.m.set(of.full[l / 3], Self::full(r, head), Self::mix(*v, head as u32));
                    }
                },
                (0, false) => for (r, v) in (pos..).zip(x.iter_mut()) {
                    *v = (0..=r).fold(*v, |h, r| Self::mix(Self::mix(h, self.m.word(of.full[l / 3], Self::full(r, 0))), self.m.word(of.full[l / 3], Self::full(r, 1))));
                },
                (1, true) => for (r, v) in (pos..).zip(x.iter()) {
                    self.m.set(of.rings[l / 3], r % RING, *v);
                },
                (1, false) => for (r, v) in (pos..).zip(x.iter_mut()) {
                    *v = (r.saturating_sub(RING - ROWS as u64)..=r).fold(*v, |h, r| Self::mix(h, self.m.word(of.rings[l / 3], r % RING)));
                },
                (_, true) => {
                    let [old, new] = of.states(l / 3, self.kind());
                    let mut state = self.m.word(old, 0);
                    for v in x.iter_mut() {
                        state = Self::mix(state, *v);
                        *v = Self::mix(*v, state);
                    }
                    self.m.set(new, 0, state);
                }
                _ => {}
            }
        }

        /// Of the block that is read now.
        fn kind(&self) -> usize {
            self.pos / ROWS % self.of.kinds()
        }

        fn draft(&mut self, x: &[u32]) {
            let own = self.of.drafter;
            let state = x.iter().fold(self.m.word(own, 0), |h, v| Self::mix(h, *v));
            self.m.set(own, 0, state);
        }

        /// What a block does behind its launches: the new state becomes the old one.
        fn settle(&mut self) {
            for [old, new] in self.of.states.iter().filter(|_| !self.of.banks) {
                let v = self.m.word(*new, 0);
                self.m.set(*old, 0, v);
            }
            self.pos += ROWS;
        }

        fn alone(&mut self, tokens: &[i32]) {
            for block in tokens.chunks(ROWS) {
                let mut x: Vec<u32> = block.iter().map(|&t| t as u32).collect();
                (0..2 * LAYERS).for_each(|n| self.launch(n, &mut x));
                if self.drafts.is_some_and(|row| self.pos + ROWS > row) {
                    self.draft(&x);
                }
                self.settle();
            }
        }

        /// All that a reply behind row `rows` reads.
        fn all(&mut self, rows: usize) -> Vec<u32> {
            let of = self.of;
            let mut out: Vec<u32> = (0..of.states.len()).map(|l| self.m.word(of.states(l, rows / ROWS % of.kinds())[0], 0)).collect();
            out.push(self.m.word(of.drafter, 0));
            for r in 0..rows as u64 {
                for c in &of.full {
                    out.extend([self.m.word(*c, Self::full(r, 0)), self.m.word(*c, Self::full(r, 1))]);
                }
            }
            for c in &of.rings {
                out.extend((0..(rows as u64).min(RING)).map(|r| self.m.word(*c, r)));
            }
            out
        }
    }

    impl Reader for Reads<'_> {
        type Card<'c> = &'c mut Memory where Self: 'c;

        fn card(&mut self) -> &mut Memory {
            &mut self.m
        }

        fn skip(&mut self, block: &[i32]) -> Result<()> {
            self.pos += block.len();
            Ok(())
        }

        fn read(&mut self, block: &[i32], next: Option<[&[i32]; 2]>, turn: &mut Turn<'_>, stop: &dyn Fn() -> bool) -> Result<bool> {
            assert!(next.is_none_or(|[_, next]| next.len() == ROWS));
            let mut x: Vec<u32> = block.iter().map(|&t| t as u32).collect();
            let runs = if self.runs { turn.runs() } else { (0..2 * LAYERS).map(|n| n..n + 1).collect() };
            assert!(runs.iter().flat_map(|r| r.clone()).eq(0..2 * LAYERS));
            for run in runs {
                if stop() {
                    return Ok(false);
                }
                turn.before_run(&mut self.card(), &run)?;
                run.clone().for_each(|n| self.launch(n, &mut x));
                turn.behind_run(&mut self.card(), &run)?;
            }
            if turn.drafts() {
                turn.before_drafter(&mut self.card())?;
                self.draft(&x);
                turn.behind_drafter(&mut self.card())?;
            }
            self.settle();
            Ok(true)
        }
    }

    /// Threads stand for cards. The card that goes on has what one card has that reads the prompt alone,
    /// whichever that is, with and without a drafter, where another user waits, and behind a prompt that
    /// was cancelled.
    #[test]
    fn a_prompt_read_together_leaves_what_one_card_leaves() {
        [false, true].into_iter().for_each(reads_as_one_card);
    }

    fn reads_as_one_card(banks: bool) {
        let small = Small::new(banks);
        let dir = std::env::temp_dir().join(format!("gaudium-relay-{}-{banks}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prompts = [(7usize, "whole"), (12, "left"), (2, "whole"), (30, "cancelled"), (19, "passed"), (21, "home passed"), (33, "left"), (24, "whole")];
        for cards in 2..=MAX_CARDS {
            let path = dir.join(format!("board-{cards}"));
            let (counts, here) = ((0..prompts.len()).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>(), &small);
            std::thread::scope(|scope| {
                for card in 0..cards {
                    let (path, counts) = (&path, &counts);
                    scope.spawn(move || {
                        let group = Group::new(path.clone(), card, cards).unwrap().unwrap();
                        let mut relay = Relay::open(&group, here.leaves(), &here.uses()).unwrap();
                        let door = Door::open(path).unwrap().unwrap();
                        for (n, (blocks, how)) in prompts.into_iter().enumerate() {
                            // (the drafter of some reads only what is left of the prompt from a row on)
                            let (home, drafts) = (3 * n % cards, [Some(0), None, Some((blocks - 1) * ROWS), Some(blocks * ROWS / 2 + 1)][n % 4]);
                            let tokens: Vec<i32> = (0..blocks * ROWS).map(|t| (t * 7919 + n * 131) as i32).collect();
                            let who = Together { home, goes_on: card == home, number: n as u64 + 1 };
                            // (every card's memory holds what an earlier prompt left)
                            let mut r = Reads { of: here, m: Memory(vec![0; here.bytes]), pos: 0, drafts, runs: n % 3 != 0 };
                            relay.asked();
                            // (the card that goes on tells the others before it reads alone: they do not wait for its reply)
                            if how == "home passed" && card == home {
                                assert_eq!(relay.alone(who), Read::Alone);
                                while counts[n].load(Ordering::SeqCst) < cards - 1 {
                                    std::thread::yield_now();
                                }
                                relay.over();
                                continue;
                            }
                            if how == "passed" && card == (home + 1) % cards {
                                assert_eq!(relay.alone(who), Read::Elsewhere);
                                relay.over();
                                counts[n].fetch_add(1, Ordering::SeqCst);
                                continue;
                            }
                            let cancelled = || how == "cancelled" && counts[n].load(Ordering::SeqCst) > 0;
                            let progress = |at: usize| -> Result<bool> {
                                assert!(at.is_multiple_of(ROWS));
                                if how == "left" && card == home {
                                    door.make_way(who.number);
                                }
                                if how == "cancelled" && card == home {
                                    counts[n].fetch_add(1, Ordering::SeqCst);
                                }
                                Ok(false)
                            };
                            let read = relay.read(&mut r, &Asked { tokens: &tokens, first: 0, drafts, who }, &cancelled, &progress).unwrap();
                            relay.over();
                            let rows = match read {
                                Read::Here(rows) => rows,
                                Read::Alone => {
                                    assert!(how == "passed" && card == home);
                                    counts[n].fetch_add(1, Ordering::SeqCst);
                                    continue;
                                }
                                Read::Elsewhere => {
                                    assert!(card != home || how == "cancelled");
                                    if how == "home passed" {
                                        counts[n].fetch_add(1, Ordering::SeqCst);
                                    }
                                    continue;
                                }
                            };
                            assert!(card == home && (how != "whole" || rows == tokens.len()));
                            // (behind the last block of its own, or where it goes on alone)
                            r.alone(&tokens[rows..]);
                            let mut alone = Reads { of: here, m: Memory(vec![0; here.bytes]), pos: 0, drafts, runs: false };
                            alone.alone(&tokens);
                            assert!(r.all(tokens.len()) == alone.all(tokens.len()), "{cards} cards, prompt {n}, {how}, banks {banks}");
                            counts[n].fetch_add(1, Ordering::SeqCst);
                        }
                    });
                }
            });
            // (each prompt was finished by one card, the passed one by the one it was left to)
            let done: Vec<usize> = counts.iter().map(|c| c.load(Ordering::SeqCst)).collect();
            assert!(prompts.iter().zip(&done).all(|((_, how), n)| match *how { "passed" => *n == 2, "home passed" => *n == cards - 1, "cancelled" => *n >= 1, _ => *n == 1 }), "{cards} cards: {done:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_family_names_all_of_its_state() {
        let mut a = Arena::hbm(BASE, 1 << 20).unwrap();
        let mut span = |bytes: u64| a.persistent(bytes, 128).unwrap();
        let (cache, rings, drafter) = (span(4096), span(1024), span(256));
        let half = |i: u64| rings.subspan(512 * i, 512).unwrap();
        let state = PromptState {
            what: "a test", rows: vec![SavedRows { caches: vec![cache], chunk_rows: 64, heads: 1, row_bytes: 8, block: 8 }], chunk_rows: 64,
            state: vec![rings], drafter: vec![drafter], every: 16, group: 16, packed: None,
        };
        let of = |parts: &[(Span, usize)]| Leaves::of(&state, 16, parts);
        let all = of(&[(half(0), 0), (cache, 1), (half(1), 2)]).unwrap();
        let goes: Vec<_> = all.carried[0].iter().map(|(c, name)| (c.goes, name.as_str())).collect();
        assert_eq!(goes, [(Goes::Next, "the state of layer 0"), (Goes::Next, "the state of layer 2"), (Goes::All, "the K/V rows of layer 1")]);
        assert_eq!(all.drafter, [range(drafter)]);
        for parts in [&[(half(0), 0), (cache, 1)][..], &[(half(0), 0), (half(1), 0)], &[(half(0), 0), (half(0), 0), (cache, 1)], &[(rings, 0), (cache, 1), (drafter, 2)]] {
            assert!(of(parts).is_err());
        }
        // blocks that end inside a group of permuted rows
        let uses = [vec![[vec![], vec![range(cache), range(rings)]]]];
        assert!(Moves::new(&all, &uses).is_ok());
        assert!(Moves::new(&Leaves { rows: 12, ..all }, &uses).is_err());
    }

    #[test]
    fn blocks_in_turn_hand_on_the_same_at_the_same_launches() {
        let small = Small::new(true);
        let (leaves, uses) = (|| small.leaves(), small.uses());
        let moves = Moves::new(&leaves(), &uses).unwrap();
        // the state of a block of each kind goes to where the other kind reads it
        let m = moves.names.iter().position(|n| n == "a state").unwrap();
        let [a, b] = small.states[moves.moves[m].what[0] - small.rings.len()];
        for (block, place) in [b, a, b].into_iter().enumerate() {
            let at = (block * ROWS) as u64;
            assert_eq!([moves.leaves(m, at).unwrap(), moves.arrives(m, at).unwrap()], [vec![range(place)], vec![range(place)]]);
        }
        // one kind too few, another number of launches, and a state that is written later
        assert!(Moves::new(&leaves(), &uses[..1]).is_err());
        assert!(Moves::new(&leaves(), &[uses[0].clone(), uses[1][1..].to_vec()]).is_err());
        let mut later = uses.clone();
        let written = std::mem::take(&mut later[1][4][1]);
        later[1][5][1] = written;
        assert!(Moves::new(&leaves(), &later).is_err());
        // what blocks of two kinds leave differs in the place of the state alone
        let one = |kind: usize| Leaves { carried: vec![leaves().carried.swap_remove(kind)], ..leaves() };
        assert!(one(0).in_turn_with(one(1)).unwrap().carried == leaves().carried);
        let mut other = one(1);
        other.carried[0].pop();
        assert!(one(0).in_turn_with(other).is_err());
    }
}
