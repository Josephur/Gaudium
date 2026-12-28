//! Fairness between the lanes: the tiles a prompt is read in and their pace, and the way the decoding lanes step so that each pays least.

use super::*;

/// A lane whose prompt the tiled prompt programs read: rows `0..done` of its `rows` are read.
pub(super) struct Prefilling {
    pub(super) lane: ServerLane,
    pub(super) rows: usize,
    pub(super) done: usize,
    /// Rows of the widest tile.
    pub(super) tile: usize,
    /// It has begun: `done` counts from the rows it goes on from.
    pub(super) begun: bool,
    /// Its lane cannot serve it.
    pub(super) refused: bool,
    /// Before that, the rows it would go on from.
    pub(super) expected: usize,
}

/// How much of a prompt one turn reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::engine) enum Stride {
    /// No lane writes, so nobody waits: two tiles may run together.
    Free,
    /// One tile.
    Tile,
    /// Half a tile, where the engine has one: lanes write, and a whole one takes long here.
    Half,
}

/// Tiles one call for a prompt tile reads at most ([`Stride::Free`]).
pub(super) const TILES_AT_ONCE: usize = 2;

/// Rows one step of the lanes writes to one of them at most, behind its position or where it is parked.
pub(super) const STEP_ROWS: usize = 256;

/// Bytes of a prompt that go to or from host memory between two steps of other lanes: 20 to 40 ms.
pub(super) const HOST_SLICE: u64 = 64 << 20;

/// The longest a prompt tile may keep writing lanes waiting before it is halved.
pub(super) const LONG_TILE: Duration = Duration::from_millis(200);

/// From which row on a whole prompt tile takes longer than [`LONG_TILE`], by the tiles read so far:
/// a tile takes longer the more rows are before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TilePace(pub(super) Option<usize>);

impl TilePace {
    // TODO(rusty-bends-overhaul): a tile is halved only while lanes write, and only from a row on
    // where a tile was measured to take long.
    pub(super) fn stride(self, base: usize, writing: bool) -> Stride {
        match self.0 {
            _ if !writing => Stride::Free,
            Some(slow) if base >= slow => Stride::Half,
            _ => Stride::Tile,
        }
    }

    /// The rows `from..to` took `took`; a whole tile has `tile`. Two tiles that ran together, or the
    /// short last one, say nothing about one.
    pub(super) fn read(&mut self, from: usize, to: usize, tile: usize, took: Duration) {
        let rows = to - from;
        if rows > tile || rows * 2 < tile {
            return;
        }
        if took.mul_f64(tile as f64 / rows as f64) > LONG_TILE {
            self.0 = Some(self.0.map_or(from, |slow| slow.min(from)));
        } else if self.0.is_some_and(|slow| from >= slow) {
            self.0 = Some(to);
        }
    }
}

/// The lanes of an engine that reads tiles: whose prompts are read, and the shared slice schedule that gives
/// the card to one prompt tile or one step of the decoding lanes at a time.
pub(super) struct Tiles {
    pub(super) drv: SliceDriver,
    pub(super) table: LaneTable,
    pub(super) pre: Vec<Option<Prefilling>>,
    /// The rows the lanes keep between requests (`None`: none).
    pub(super) reuse: Option<LaneReuse>,
    /// Deferred `reuse.end` row count per lane when Case-B `Mode::Auto` probes wait for
    /// `step_parked` (0 = none), so a live cancel/Off still closes or drops the run cleanly.
    pub(super) deferred_end: Vec<usize>,
    pub(super) pace: TilePace,
}

impl Tiles {
    pub(super) fn new(lanes: usize, reuse: Option<LaneReuse>) -> Self {
        Self {
            drv: SliceDriver::new(lanes),
            table: LaneTable::new(lanes),
            pre: (0..lanes).map(|_| None).collect(),
            reuse,
            deferred_end: vec![0; lanes],
            pace: TilePace::default(),
        }
    }

    /// Where each lane's step row goes when it does not decode: behind the rows read of its prompt,
    /// or those it keeps.
    // TODO(rusty-bends-overhaul): a parked row is none a later request goes on from.
    pub(super) fn parked(&self) -> Vec<u32> {
        let kept = |lane| self.reuse.as_ref().map_or(0, |r| r.held(lane));
        let at = |(lane, p): (usize, &Option<Prefilling>)| p.as_ref().filter(|p| p.begun).map_or_else(|| kept(lane), |p| p.done) as u32;
        self.pre.iter().enumerate().map(at).collect()
    }
}

/// How the lanes that decode take their next steps. All write the same tokens, so the clock may decide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// One row of every lane in one step.
    Step,
    /// Each lane a step of its own, with or without drafts.
    Own,
    /// One step that verifies the drafts of every lane.
    Round,
}

/// What the drafts of a request brought in its first steps.
#[derive(Clone, Copy, Default)]
pub(super) struct Begun {
    /// The most tokens a step of it can bring (one or none: it drafts nothing).
    pub(super) most: f64,
    pub(super) tokens: f64,
    pub(super) steps: u32,
}

/// Which way has taken less time for a token of every lane.
pub(crate) struct LanePace {
    /// Milliseconds of a step and of a drafted one the lanes share.
    pub(super) step: Option<f64>,
    pub(super) round: Option<f64>,
    /// Whether that is the time of the first drafted step alone, which finds nothing at hand yet.
    pub(super) first: bool,
    /// Milliseconds of each lane's own step, and the tokens a lane's drafts bring in one.
    pub(super) each: Vec<[Option<f64>; 2]>,
    /// The first drafted steps of each lane's request.
    pub(super) begun: Vec<Begun>,
    /// Milliseconds such steps may still lose where drafts are not known to pay (below zero: owed).
    pub(super) purse: f64,
    /// What the pace of lanes that run alone still gets of the time passed here, where there is one ([`Self::pair`]).
    pub(super) given: Option<f64>,
    /// The same as `each` over the last steps of all lanes and requests, and how many were timed. A request
    /// starts from it: its first drafts alone say little.
    pub(super) usual: [(f64, u32); 2],
    /// Milliseconds of steps since each way was last tried while another one was faster (a clock each:
    /// with one for all, the cheapest trial would always come first and the others never).
    pub(super) spent: [f64; 3],
    /// How much longer than at first each way waits for its next trial, and the milliseconds of a step (a
    /// lane's own, for those) that its last one began with.
    pub(super) waits: [(f64, f64); 3],
    /// Whether requests have looked for themselves what a way brings since its last trial.
    pub(super) looked: [bool; 3],
    /// Steps left of such a trial, its way, and the lanes that began it.
    pub(super) trial: (u32, Way, usize),
    /// The way whose trial is not judged yet.
    pub(super) tried: Option<Way>,
}

impl LanePace {
    /// Steps of a trial, and how many times what it is to lose must have been spent before it.
    pub(crate) const TRIAL: u32 = 8;
    pub(crate) const PAYS: f64 = 50.0;
    /// Steps of a trial without drafts: each brings one token, so it only looks at their time again.
    pub(super) const PLAIN: u32 = 3;
    /// The longest wait for a trial of a way whose time stays the same, in first waits.
    pub(super) const PATIENCE: f64 = 8.0;
    /// The wait for a trial of a way that the first steps of requests take now and then, in first waits: both
    /// together are to lose less than 4 %.
    pub(super) const LOOKED: f64 = 5.5;
    /// Steps in which a request's drafts may still turn out to be good, whatever those of the requests
    /// before it were. (There are texts whose first five are refused and whose later ones pay.)
    pub(super) const FIRST: u32 = 7;
    /// What those steps may lose, in milliseconds: at once, and for each one that passes. (Of short replies
    /// they are a large part.)
    pub(super) const PURSE: (f64, f64) = (85.0, 0.0225);
    /// What they may owe beyond that, in milliseconds: the first `LOOK` steps of a request that runs alone, and its
    /// later ones. The difference is kept for requests to come, so that each may show its first drafts, whatever
    /// the ones before it lost.
    pub(super) const OWED: [f64; 2] = [60.0, 15.0];
    pub(super) const LOOK: u32 = 2;
    /// The part of the second number of `PURSE` that shared steps leave to lanes alone ([`Self::pair`]).
    pub(super) const ALONE: f64 = 0.0075;
    /// How many steps of a request count as much as the hope that its drafts are all right, while half of the
    /// purse is there and below that. (With one, short replies whose drafts gain little use the purse up, and
    /// nothing is left for a good one behind them; with less, a good one whose first draft is refused is lost.)
    pub(super) const HOPE: [f64; 2] = [1.0, 1.0 / 3.0];
    /// Steps the usual time of a lane's own step is taken over.
    pub(super) const USUAL: u32 = 32;

    pub(crate) fn new(lanes: usize) -> Self {
        Self { step: None, round: None, first: false, each: vec![[None; 2]; lanes], begun: vec![Begun::default(); lanes], purse: Self::PURSE.0, given: None, usual: [(0.0, 0), (1.0, 0)], spent: [0.0; 3], looked: [false; 3], waits: [(1.0, 0.0); 3], trial: (0, Way::Step, 0), tried: None }
    }

    /// Two of them, for an engine that times the steps of a lane alone apart: of shared steps, and of those.
    /// Chats that start one after the other each run alone at first, for so short a time that it alone would never
    /// pay for the drafts they look at in it.
    pub(in crate::engine) fn pair(lanes: usize) -> [Self; 2] {
        [Self { given: Some(0.0), ..Self::new(lanes) }, Self::new(lanes)]
    }

    /// The time passed in shared steps counts for lanes alone too.
    // TODO(rusty-bends-overhaul): what both get for a millisecond is no more than the second number of `PURSE`.
    pub(in crate::engine) fn share([shared, alone]: &mut [Self; 2]) {
        let given = shared.given.as_mut().map_or(0.0, std::mem::take);
        alone.purse = (alone.purse + given).min(Self::PURSE.0);
    }

    /// Lane `lane` takes another request, which drafts with one of `widths` (none: it does not).
    pub(crate) fn begins(&mut self, lane: usize, widths: &[u64]) {
        self.each[lane] = [None; 2];
        self.begun[lane] = Begun { most: widths.iter().max().map_or(1.0, |&k| k as f64 + 1.0), ..Begun::default() };
    }

    /// Whether the request of `lane` is still to show what its drafts bring.
    pub(super) fn young(&self, lane: usize) -> bool {
        self.begun[lane].most > 1.0 && self.begun[lane].steps < Self::FIRST
    }

    /// The tokens a drafted step of `lane` is taken to bring: by its request's own first steps, as far as they
    /// were better than those of the requests before it. (Were they worse, a few of them say little.)
    // TODO(rusty-bends-overhaul): one at least, and no more than its request can have or those before it had.
    pub(super) fn tokens(&self, lane: usize) -> f64 {
        let (known, b) = (self.each[lane][1].unwrap_or(self.usual[1].0), self.begun[lane]);
        if (1..Self::TRIAL).contains(&b.steps) { known.max(b.tokens / f64::from(b.steps)) } else { known }
    }

    /// The same where its request starts: it may be one whose drafts are all right, which each of its first
    /// steps confirms or not.
    pub(super) fn hoped(&self, lane: usize) -> f64 {
        let (b, hope) = (self.begun[lane], Self::HOPE[usize::from(self.purse < Self::PURSE.0 / 2.0)]);
        if self.young(lane) { self.tokens(lane).max((b.most * hope + b.tokens) / (hope + f64::from(b.steps))) } else { self.tokens(lane) }
    }

    /// How `lanes` take their next steps, as far as they can (`own`, `round`): each way until it was
    /// timed, then the fastest, and now and then another one.
    // TODO(rusty-bends-overhaul): the way returned is one the lanes can take.
    pub(crate) fn way(&mut self, lanes: impl ExactSizeIterator<Item = usize>, own: bool, round: bool) -> Way {
        let n = lanes.len();
        // (a lane alone has no reason to share a step, unless only that one drafts)
        if n == 0 || n == 1 && (own || !round) {
            return if own { Way::Own } else { Way::Step };
        }
        let can = |way| match way {
            Way::Step => true,
            Way::Own => own,
            Way::Round => round,
        };
        if self.step.is_none() {
            return Way::Step;
        }
        let lanes: Vec<usize> = lanes.collect();
        let young = lanes.iter().any(|&lane| self.young(lane));
        // (the first steps of a request are no trial of steps without drafts, and a trial of a few lanes'
        // own steps costs many times as much once all of them write)
        if self.trial.0 > 0 && (young && self.trial.1 == Way::Step || self.trial.1 == Way::Own && n > self.trial.2) {
            (self.trial.0, self.tried) = (0, None);
        }
        if let (left @ 1.., way, _) = self.trial {
            self.trial.0 = left - 1;
            if can(way) {
                return way;
            }
            (self.trial.0, self.tried) = (0, None);
        }
        if own && self.usual[0].1 < Self::TRIAL {
            return Way::Own;
        }
        // (a few drafts say what drafts bring)
        if round && (self.round.is_none() || self.first || self.usual[1].1 < Self::TRIAL) {
            return Way::Round;
        }
        // the time all lanes take for a step each, and for a token each, by the tokens a step of each brings
        let ms_of = |lane: usize| self.each[lane][0].unwrap_or(self.usual[0].0);
        let turn: f64 = lanes.iter().map(|&lane| ms_of(lane)).sum();
        let times = |tokens: &dyn Fn(usize) -> f64| {
            let apart: f64 = lanes.iter().map(|&lane| ms_of(lane) / tokens(lane)).sum();
            let rows: f64 = lanes.iter().map(|&lane| 1.0 / tokens(lane)).sum();
            [[self.step.unwrap_or(0.0); 2], [turn, apart], self.round.map_or([0.0; 2], |ms| [ms, ms * rows / n as f64])]
        };
        let ways = || [Way::Own, Way::Round, Way::Step].into_iter().filter(|&w| can(w));
        let fastest = |times: &[[f64; 2]; 3]| ways().min_by(|&a, &b| times[a as usize][1].total_cmp(&times[b as usize][1])).unwrap_or(Way::Step);
        let known = times(&|lane| self.tokens(lane));
        let best = fastest(&known);
        let time = |way: Way| known[way as usize];
        // the time of a step of all lanes, and the share of it the fastest way would not need
        let lost = |w: Way| time(w)[0] * (1.0 - time(best)[1] / time(w)[1]);
        // the first steps of a request are the trial of its drafts, where those could pay
        // (one that has begun and still looks good goes on, on credit: half of it would be lost for nothing)
        // TODO(rusty-bends-overhaul): a request takes FIRST steps at most for what its drafts might bring alone,
        // and all of them lose no more than the purse has held and that much credit.
        // (a lane alone: its first drafts from what is kept for them, and less credit for the later ones)
        let begun = lanes.iter().any(|&lane| self.young(lane) && self.begun[lane].steps > 0);
        let credit = match lanes[..] {
            [lane] if self.young(lane) => Self::OWED[usize::from(self.begun[lane].steps >= Self::LOOK)],
            _ if begun => Self::PURSE.0,
            _ => 0.0,
        };
        let hoped = young.then(|| fastest(&times(&|lane| self.hoped(lane))));
        if let Some(way) = hoped.filter(|&w| w != Way::Step && (w == best || lost(w) <= self.purse + credit)) {
            // (they put off the next trial, but do not begin its wait anew: behind short requests none would ever come)
            self.purse -= lost(way);
            (self.looked[way as usize], self.tried) = (true, None);
            return way;
        }
        // (a lane's own step, for those)
        let ms = |way| time(way)[0] / if way == Way::Own { n as f64 } else { 1.0 };
        // each trial that found the time it began with makes the next wait twice as long; one that did not
        // makes it the first again
        // TODO(rusty-bends-overhaul): a way the lanes can take is tried again after PATIENCE first waits
        // at most, and after one while no lane drafts (LOOKED where the first steps of requests did) or once a
        // trial has found another time.
        if let Some(way) = self.tried.take() {
            let (wait, was) = self.waits[way as usize];
            let same = (ms(way) - was).abs() <= 0.1 * was;
            self.waits[way as usize].0 = if same { (wait * 2.0).min(Self::PATIENCE) } else { 1.0 };
        }
        // (while no lane drafts, a trial also finds what drafts would bring now: that one waits longer only where
        // requests look for themselves)
        let wait = |w: Way| if best == Way::Step { if self.looked[w as usize] { Self::LOOKED } else { 1.0 } } else { self.waits[w as usize].0 };
        let due = |&w: &Way| w != best && self.spent[w as usize] >= lost(w) * f64::from(Self::TRIAL) * Self::PAYS * wait(w);
        let next = ways().find(due);
        self.waits[best as usize].0 = 1.0;
        if best == Way::Step {
            // (it needs no trial soon after the drafts of another request take over)
            self.spent[Way::Step as usize] = 0.0;
        }
        let Some(next) = next else { return best };
        (self.spent[next as usize], self.looked[next as usize]) = (0.0, false);
        (self.waits[next as usize].1, self.tried) = (ms(next), Some(next));
        self.trial = (if next == Way::Step { Self::PLAIN } else { Self::TRIAL } - 1, next, n);
        next
    }

    /// Lane `lane` wrote `tokens` in a verify step, its own if that took `ms`.
    pub(crate) fn took(&mut self, lane: usize, ms: Option<f64>, tokens: usize) {
        for (i, new) in [ms, Some(tokens.max(1) as f64)].into_iter().enumerate() {
            let Some(new) = new else { continue };
            let (usual, steps) = &mut self.usual[i];
            *steps = (*steps + 1).min(Self::USUAL);
            *usual += (new - *usual) / f64::from(*steps);
            let known = *steps > Self::TRIAL;
            let m = self.each[lane][i].filter(|_| known).unwrap_or(*usual);
            self.each[lane][i] = Some(if known { Self::toward(m, new) } else { m });
        }
        let b = &mut self.begun[lane];
        (b.tokens, b.steps) = (b.tokens + tokens.max(1) as f64, b.steps.saturating_add(1));
        if b.steps == Self::TRIAL {
            let own = b.tokens / f64::from(b.steps);
            self.each[lane][1] = self.each[lane][1].map(|m| m.max(own));
        }
        self.passed(ms.unwrap_or(0.0));
    }

    pub(crate) fn shared(&mut self, ms: f64) {
        self.step = Some(self.step.map_or(ms, |m| Self::toward(m, ms)));
        self.passed(ms);
    }

    /// All lanes took a drafted step together.
    pub(crate) fn round(&mut self, ms: f64) {
        let first = self.round.is_none();
        self.round = Some(self.round.filter(|_| !self.first).map_or(ms, |m| Self::toward(m, ms)));
        self.first = first;
        self.passed(ms);
    }

    pub(super) fn passed(&mut self, ms: f64) {
        self.spent.iter_mut().for_each(|spent| *spent += ms);
        let given = self.given.as_mut().map_or(0.0, |given| {
            *given += ms * Self::ALONE;
            Self::ALONE
        });
        self.purse = (self.purse + ms * (Self::PURSE.1 - given)).min(Self::PURSE.0);
    }

    pub(super) fn toward(mean: f64, x: f64) -> f64 {
        mean + (x - mean) / 8.0
    }
}
