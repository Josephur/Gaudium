//! Tests of the shared lane driver on a scripted card.

use super::*;
use crate::engine::direct_host::{LaneRows, Port, PortCopier, SavedRows};
use crate::{engine::{direct_owner::{LaneReportEvent, LaneViews}, direct_steer::LaneSteerState}, live_report::LiveReporter};
use g2cf_exec::arena::Arena;

/// Rows of a tile and of a cache chunk of the host model.
const TILE: usize = 512;
const CHUNK: usize = 16_384;

#[test]
fn several_lanes_keep_prompts_elsewhere_unless_told_not_to() {
    assert!([None, Some(""), Some("1")].into_iter().all(stores_told));
    assert!(!stores_told(Some("0")) && !stores_told(Some(" 0 ")));
    assert!(stores(0) && stores(1));
}

#[test]
fn staging_holds_one_lane_and_saves_it_before_another() {
    let mut st = Staging::default();
    // A fresh lane loads nothing; a later tile of it moves nothing.
    assert_eq!(st.stage(0, 0).unwrap(), StageMoves::default());
    st.read(0, 512).unwrap();
    assert_eq!(st.stage(0, 512).unwrap(), StageMoves::default());
    assert!(st.stage(0, 1024).is_err(), "a lane resumes where its rows end");
    st.read(0, 1024).unwrap();
    // Another lane saves lane 0's rows first, then loads its own.
    assert_eq!(st.stage(1, 512).unwrap(), StageMoves { save: Some((0, 1024)), load: Some((1, 512)) });
    assert!(st.read(0, 1536).is_err(), "only the staged lane reads a tile");
    assert!(st.read(1, 512).is_err(), "a tile moves its lane forward");
    st.read(1, 1000).unwrap();
    assert!(st.done(0, 1024).is_err());
    assert_eq!(st.done(1, 1000).unwrap(), (1, 1000));
    assert_eq!(st, Staging::default());
    // Back to lane 0: nothing held to save, its rows to load.
    assert_eq!(st.stage(0, 1024).unwrap(), StageMoves { save: None, load: Some((0, 1024)) });
    // A cancelled lane drops what it held; another lane's drop changes nothing.
    st.dropped(1);
    assert_eq!(st, Staging(Some((0, 1024))));
    st.dropped(0);
    assert_eq!(st.stage(2, 0).unwrap(), StageMoves::default());
}

#[test]
fn a_tile_is_halved_where_a_whole_one_takes_long() {
    let ms = std::time::Duration::from_millis;
    let mut pace = TilePace::default();
    pace.read(0, 512, 512, ms(90));
    assert_eq!(pace.stride(1 << 20, true), Stride::Tile, "no tile took long yet");
    // Two tiles together and a short last one say nothing.
    pace.read(4096, 5120, 512, ms(390));
    pace.read(5120, 5220, 512, ms(190));
    assert_eq!(pace, TilePace::default());
    pace.read(40_960, 41_472, 512, ms(220));
    assert_eq!([40_448, 40_960, 90_112].map(|b| pace.stride(b, true)), [Stride::Tile, Stride::Half, Stride::Half]);
    assert_eq!(pace.stride(90_112, false), Stride::Free, "nobody waits");
    // Half a tile counts twice: it keeps the row, moves it down, or shows that it was too low.
    pace.read(41_472, 41_728, 512, ms(120));
    assert_eq!(pace.stride(40_960, true), Stride::Half);
    pace.read(38_912, 39_424, 512, ms(205));
    assert_eq!(pace.stride(38_912, true), Stride::Half);
    pace.read(39_424, 39_680, 512, ms(95));
    assert_eq!([39_424, 39_680].map(|b| pace.stride(b, true)), [Stride::Tile, Stride::Half]);
}

#[test]
fn long_tiles_are_halved_only_while_a_lane_writes() {
    let mut card = MockCard::new(2, 16_384, true);
    let mut lanes = LaneLoop::new(&card);
    lanes.step(&mut card, vec![admit(0, 1, 1, 200)], &[], Default::default()).unwrap();
    card.pace = std::time::Duration::from_millis(210);
    lanes.step(&mut card, vec![admit(1, 8000, 2, 4)], &[], Default::default()).unwrap();
    let read = |lanes: &mut LaneLoop, card: &mut MockCard, n: usize| {
        while card.strides.len() < n {
            lanes.step(card, vec![], &[], Default::default()).unwrap();
        }
    };
    read(&mut lanes, &mut card, 3);
    assert_eq!(card.strides, [(0, Stride::Tile), (512, Stride::Half), (1024, Stride::Half)]);
    lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
    card.pace = std::time::Duration::ZERO;
    read(&mut lanes, &mut card, 5);
    assert!(card.strides[4..].iter().all(|s| s.1 == Stride::Free), "{:?}", card.strides);
}

/// A host model of a batched card: each lane's cache rows hold the token written there; a
/// read of a row that was never written, or that a parked step overwrote, is caught. A
/// lane's pick hashes the rows it reads, so it depends on its own cache only.
struct MockCard {
    steer: LaneSteerState,
    views: LaneViews,
    live: LiveReporter,
    lanes: usize,
    max_ctx: usize,
    tiles: bool,
    /// The tiles read a prompt to its end (else its last row is left to a step).
    whole: bool,
    /// What each tile was asked for, by its first row.
    strides: Vec<(usize, Stride)>,
    caches: Vec<Vec<u32>>,
    staging: Vec<u32>,
    staged: Staging,
    picks: Vec<u32>,
    /// What ran, in order: `T` a prompt tile, `S` a step, `E` an image's encoder; `B` an encoder that
    /// began beside the card, `W` a wait for it.
    log: Vec<char>,
    tiles_of: Vec<usize>,
    moves: usize,
    step_no: u32,
    /// Positions each lane keeps, and the state behind them: the token rows that lead to it.
    kept: u64,
    /// Tiles between two of them.
    apart: usize,
    /// (each the number of the rows and the rows)
    placed: std::collections::BTreeMap<usize, Vec<u32>>,
    /// The rows behind the staging's state.
    state: Vec<u32>,
    /// Lanes rows were taken from, and how many.
    resumed: Vec<(usize, usize, usize)>,
    /// The lanes the last step or tile left with a row that is not finite, and those that were cleared.
    spoiled: Vec<usize>,
    cleared: Vec<usize>,
    /// How long a step and a tile take (zero: as fast as the host runs them).
    pace: std::time::Duration,
    /// Drafts of a verify step, where the lanes take steps of their own (0: none), and how many
    /// steps they take apart before one together (0: all).
    drafts: usize,
    /// Places for parked prompts behind the lanes, and the rows of one.
    shelves: (usize, usize),
    mixed: usize,
    turn: usize,
    /// The rows each lane's last verify step read.
    verified: Vec<Vec<i32>>,
    /// What the scores behind each of those rows are made from, as `picks` is for the last step.
    seeds: Vec<Vec<u32>>,
    /// Lanes whose drafter has not run behind their last step.
    behind: usize,
    /// The picks of the last step, or of the last tile of a prompt, may still be read.
    unread: bool,
    /// Lanes one verify step takes together (0: one).
    together: usize,
    /// The prompt rows at which each lane still has an image to encode. One at an odd row is
    /// broken; one at [`NOWHERE`] has no placeholder.
    images: Vec<Vec<usize>>,
    /// Images are encoded beside the card, and whether what the lanes asked for is ready (`None`: on
    /// it); the lanes that have asked for one and not taken it yet.
    beside: Option<bool>,
    asked: Vec<bool>,
    /// The images of each lane's prompt that no tile may end inside.
    uncut: Vec<Vec<(usize, usize)>>,
    readers: Readers,
    /// Bytes copied to host memory, and how many more reads succeed (`None`: all).
    copied_out: u64,
    copies_left: Option<u64>,
    /// The rows of scores: how many entries (0: the card has its picks alone), made from the lane's pick
    /// (or all for token 5), whether the card lists the best of each, and the lanes whose are not finite
    /// from a row on.
    scores: usize,
    varied: bool,
    lists: bool,
    broken: Vec<Option<usize>>,
    /// It does not look at its scores: its arg-max names [`NO_PICK`] for a lane whose are not finite.
    blind: bool,
    /// Its caches keep a value that is not finite, as those of a card that is never cleared between two
    /// requests: once lane `i` has read up to such a row (`stuck[i]`), every later request there finds it.
    /// Behind a tile with one (`spilt`) the staging has it for every prompt that is read there.
    keeps: bool,
    stuck: Vec<bool>,
    spilt: bool,
    /// The last program was a verify step.
    verifies: bool,
    /// The lanes that have yet to take their step of this turn, of those with output when it began.
    owed: Vec<usize>,
}

/// What the readers of the lanes' steps know ([`LaneEvent`]).
#[derive(Default)]
struct Readers {
    /// By lane, the prompt of its request, and whether the readers know of it.
    prompts: Vec<Vec<u32>>,
    reading: Vec<bool>,
    /// By lane, whether they know that the first token of the reply is chosen.
    first: Vec<bool>,
    /// By lane, the rows they were told of, which the lane's caches still hold.
    rows: Vec<Vec<u32>>,
    /// Whether they know that a program is about to write, and whose rows go to the staging.
    warned: bool,
    stages: Option<Option<usize>>,
    /// Rows a request had without reading them.
    kept: usize,
}

/// From this value on a token stands for the rows of an image that no tile may end inside.
const IMAGE: u32 = 1 << 20;
const NOWHERE: usize = usize::MAX;
const UNWRITTEN: u32 = u32::MAX;
const PARKED: u32 = 0xDEAD_0000;
const PAD: u32 = 0xFFFF_0000;

impl MockCard {
    fn start_fixed(&mut self, lane: usize, dose: f32, mark: Option<ImageId>) {
        self.steer.set_started(lane, dose, mark);
    }
    fn live_dose(&mut self, lanes: &mut LaneLoop, lane: usize, dose: f32) -> bool {
        let changed = self.steer.note_live_dose(lane, dose);
        if changed {
            lanes.steer_taint(lane);
        }
        changed
    }

    /// The scores behind the first `rows` rows of lane `lane`, made from their hash `seed`, padded. Of the
    /// varied ones every fourth row has more equal largest scores in one place than a list holds.
    fn row_of(&self, lane: usize, rows: usize, seed: u32) -> Vec<u16> {
        let of = crate::fp8::f32_to_bf16_rne;
        let [stride, vocab] = self.vocab();
        let mut h = seed;
        let mut next = || {
            h = crate::sampler::fmix32(h ^ 0x9E37);
            of((h % 4096) as f32 / 128.0 - 20.0)
        };
        let mut row: Vec<u16> = (0..vocab).map(|t| if self.varied { next() } else { of(f32::from(t == 5) * 1024.0) }).collect();
        if self.varied && seed.is_multiple_of(4) {
            (0..10).for_each(|i| row[5 + 128 * i] = of(30.0));
        }
        if self.broken[lane].is_some_and(|from| rows >= from) {
            row[vocab / 2] = 0x7FC0;
        }
        row.resize(stride, of(-1000.0));
        row
    }

    /// The card's own choice behind the first `rows` rows of lane `lane`, whose hash is `seed`: the largest
    /// of its scores, or the hash where it has none or does not look at them. A step of one row a lane and
    /// one with drafts both choose by it.
    fn own(&self, lane: usize, rows: usize, seed: u32) -> u32 {
        if self.scores > 0 && !self.blind {
            return crate::logit_row::largest(&self.row_of(lane, rows, seed)[..self.scores]);
        }
        if self.blind && self.broken[lane].is_some_and(|from| rows >= from) { NO_PICK as u32 } else { seed }
    }

    /// The rows behind the last step, one a lane.
    fn score_rows(&self) -> impl Iterator<Item = Vec<u16>> + '_ {
        (0..self.lanes).map(|lane| self.row_of(lane, self.readers.rows[lane].len(), self.picks[lane]))
    }

    /// The scheduler takes this card's time for that of each step and tile, so that what runs next
    /// does not depend on the machine.
    fn tell_time(&self) {
        crate::engine::lane_slices::TOLD.set(Some(self.pace.as_micros() as u64));
    }

    fn new(lanes: usize, max_ctx: usize, tiles: bool) -> Self {
        Self {
            steer: LaneSteerState::new(lanes),
            views: LaneViews::new(lanes as u32),
            live: LiveReporter::disabled(),
            lanes,
            max_ctx,
            tiles,
            whole: false,
            strides: Vec::new(),
            caches: vec![vec![UNWRITTEN; max_ctx]; lanes],
            staging: vec![UNWRITTEN; max_ctx],
            staged: Staging::default(),
            picks: vec![0; lanes],
            log: Vec::new(),
            tiles_of: vec![0; lanes],
            moves: 0,
            step_no: 0,
            kept: 0,
            apart: 1,
            placed: Default::default(),
            state: Vec::new(),
            resumed: Vec::new(),
            spoiled: Vec::new(),
            cleared: Vec::new(),
            pace: std::time::Duration::ZERO,
            drafts: 0,
            shelves: (0, 0),
            mixed: 0,
            turn: 0,
            verified: vec![Vec::new(); lanes],
            seeds: vec![Vec::new(); lanes],
            behind: 0,
            unread: false,
            together: 0,
            images: vec![Vec::new(); lanes],
            beside: None,
            asked: vec![false; lanes],
            uncut: vec![Vec::new(); lanes],
            readers: Readers { prompts: vec![vec![]; lanes], reading: vec![false; lanes], first: vec![false; lanes], rows: vec![vec![]; lanes], ..Readers::default() },
            copied_out: 0,
            copies_left: None,
            scores: 0,
            varied: false,
            lists: false,
            broken: vec![None; lanes],
            blind: false,
            keeps: false,
            stuck: vec![false; lanes],
            spilt: false,
            verifies: false,
            owed: vec![],
        }
    }

    /// A program writes its rows.
    fn runs(&mut self, what: char) {
        assert!(std::mem::take(&mut self.readers.warned), "a program nobody was told of: {what} behind {:?}", self.log);
        self.log.push(what);
        self.verifies = false;
    }

    /// The end of the tile at row `base` of lane `lane`'s prompt of `len` rows: one that images could end
    /// inside stops at every kept position too.
    fn tile_end(&self, lane: usize, base: usize, len: usize) -> usize {
        let (end, images) = ((base + TILE).min(len), &self.uncut[lane]);
        if images.is_empty() {
            return end;
        }
        let grid = TILE * self.apart;
        let end = end.min((base / grid + 1) * grid);
        match images.iter().find(|&&(first, n)| first < end && end < first + n) {
            Some(&(first, _)) if first > base => first,
            Some(&(first, n)) => {
                assert!(first == base && n <= TILE, "a tile starts inside an image");
                first + n
            }
            None => end,
        }
    }

    /// One lane of [`LaneEngine::verify`].
    fn verify_lane(&mut self, &Ask { lane, last, pos, left, params, .. }: &Ask<'_>) -> Verified {
        let k = if params.spec_k == Some(0) || left == 1 { 0 } else { self.drafts.min(self.max_ctx - pos - 1) };
        let (mut input, mut greedy, mut seeds) = (vec![last], Vec::new(), Vec::new());
        for row in 0..=k {
            self.caches[lane][pos + row] = input[row] as u32;
            seeds.push(Self::read(&self.caches[lane][..=pos + row]));
            greedy.push(self.own(lane, pos + row + 1, seeds[row]) as i32);
            if row < k {
                input.push(greedy[row] + i32::from((pos + row).is_multiple_of(5)));
            }
        }
        self.verified[lane].clone_from(&input);
        self.seeds[lane] = seeds;
        Verified { input, greedy }
    }

    /// The rows of place `from` and the state in `slot` go to the staging, which is lane `lane`'s then.
    fn take(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        assert_eq!(self.readers.stages.take(), Some(Some(lane).filter(|&l| l < self.lanes)), "the staging changes hands unseen");
        let moves = self.staged.stage(lane, rows)?;
        if let Some((held, r)) = moves.save {
            let n = self.copied(r);
            self.caches[held][..n].copy_from_slice(&self.staging[..n]);
        }
        let n = self.copied(rows);
        self.staging[..n].copy_from_slice(&self.caches[from][..n]);
        let place = &self.placed[&slot];
        self.state = place[1..1 + place[0] as usize].to_vec();
        Ok(())
    }

    /// Rows a copy of `rows` moves: whole 16,384-key chunks.
    fn copied(&self, rows: usize) -> usize {
        (rows.div_ceil(CHUNK) * CHUNK).min(self.max_ctx)
    }

    fn read(rows: &[u32]) -> u32 {
        assert!(rows.iter().all(|&r| r != UNWRITTEN && r & 0xFFFF_0000 != PARKED), "a read met an unwritten or parked row");
        let h = rows.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &r| (h ^ u64::from(r)).wrapping_mul(0x100_0000_01b3));
        10 + (h % 1000) as u32
    }
}

impl LaneEngine for MockCard {
    fn lanes(&self) -> usize {
        self.lanes
    }
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn eos_ids(&self) -> &[u32] {
        &[1]
    }
    fn method(&self) -> &'static str {
        "host"
    }
    fn vocab(&self) -> [usize; 2] {
        if self.scores == 0 { [i32::MAX as usize; 2] } else { [self.scores.next_multiple_of(128), self.scores] }
    }
    fn tile_rows(&self) -> Option<usize> {
        self.tiles.then_some(TILE)
    }
    fn tiled_rows(&self, len: usize) -> usize {
        len - usize::from(!self.whole)
    }
    fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> {
        assert!(self.uncut[lane].is_empty(), "previous request still owns image rows");
        let mut images: Vec<(usize, usize)> = Vec::new();
        for (row, token) in request.prompt.iter().enumerate().filter(|x| *x.1 >= IMAGE) {
            match images.last_mut() {
                Some((first, n)) if *first + *n == row && request.prompt[*first] == *token => *n += 1,
                _ => images.push((row, 1)),
            }
        }
        self.uncut[lane] = images;
        if self.keeps && self.stuck[lane] {
            self.broken[lane] = Some(0);
        }
        self.readers.prompts[lane].clone_from(&request.prompt);
        if self.images[lane].contains(&NOWHERE) { Err(Refused("no placeholder".into()).into()) } else { Ok(()) }
    }
    fn uncut(&self, lane: usize) -> &[(usize, usize)] {
        &self.uncut[lane]
    }
    fn marks(&self, lane: usize) -> Vec<ImageId> {
        self.uncut[lane].iter().map(|&(start, len)| ImageId { start: start as u64, len: len as u64, rows: 1, cols: 1, pixels: [0; 2] }).chain(self.steer.mark(lane)).collect()
    }
    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let Some(i) = self.images[lane].iter().position(|&row| row < from + TILE) else { return Ok(false) };
        if let Some(ready) = self.beside {
            if !std::mem::replace(&mut self.asked[lane], true) {
                self.log.push('B');
                return Ok(true);
            }
            assert!(ready, "a lane that waits had a turn");
            self.asked[lane] = false;
            self.images[lane].remove(i);
            return self.prepare_rows(lane, from);
        }
        // (it works where the steps do)
        assert!(!self.unread && self.behind == 0, "an encoder between a step and what is read of it");
        self.picks.fill(UNWRITTEN);
        self.verified.iter_mut().for_each(Vec::clear);
        self.seeds.iter_mut().for_each(Vec::clear);
        self.tell_time();
        self.log.push('E');
        let row = self.images[lane].remove(i);
        if row % 2 == 1 { Err(Refused(format!("broken at {row}")).into()) } else { Ok(true) }
    }
    fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        let waits = self.asked[lane] && self.beside == Some(false);
        if waits && !up_to.is_zero() {
            self.log.push('W');
        }
        waits
    }
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
        assert_eq!(self.behind, 0, "a tile before the drafters of the last step");
        assert!(self.images[lane].iter().all(|&row| row >= base + TILE), "a tile without its images");
        let rows = &prompt[base..];
        self.strides.push((base, stride));
        assert_eq!(self.readers.stages.take(), Some(Some(lane)), "the staging changes hands unseen");
        let moves = self.staged.stage(lane, base)?;
        if let Some((held, r)) = moves.save {
            let n = self.copied(r);
            self.caches[held][..n].copy_from_slice(&self.staging[..n]);
            self.moves += 1;
        }
        if let Some((l, r)) = moves.load {
            let n = self.copied(r);
            self.staging[..n].copy_from_slice(&self.caches[l][..n]);
            self.moves += 1;
        }
        let tile = TILE;
        assert!(base + tile <= self.max_ctx, "a tile past the context");
        let n = self.tile_end(lane, base, prompt.len()) - base;
        assert!(keep.is_none_or(|at| at >= base + n), "a tile past a row to keep");
        if self.kept > 0 {
            // (the model moves no state for a lane that takes the staging back)
            if base == 0 || moves.load.is_some() {
                self.state = prompt[..base].to_vec();
            }
            assert_eq!(self.state, prompt[..base], "the state behind other rows");
            self.state.extend(&rows[..n]);
        }
        if self.spilt {
            self.broken[lane] = Some(0);
        }
        self.spilt |= self.keeps && self.broken[lane].is_some_and(|from| base + n >= from);
        for i in 0..tile {
            self.staging[base + i] = if i < n { rows[i] } else { PAD };
        }
        // (causal: the tile's rows read every row up to them, all written by now)
        Self::read(&self.staging[..base + tile]);
        self.tell_time();
        self.staged.read(lane, base + n)?;
        self.unread = true;
        self.runs('T');
        self.tiles_of[lane] += 1;
        Ok(base + n)
    }
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        let (l, r) = self.staged.done(lane, rows)?;
        let n = self.copied(r);
        self.caches[l][..n].copy_from_slice(&self.staging[..n]);
        if self.whole {
            self.picks[l] = Self::read(&self.caches[l][..r]);
            self.unread = true;
        }
        Ok(())
    }
    fn prompt_dropped(&mut self, lane: usize) {
        self.staged.dropped(lane);
    }
    fn kept(&self) -> Option<Kept> {
        Some(Kept { tile: (TILE * self.apart) as u64, wide: 1, slots: self.kept, state: 1, chunk: CHUNK as u64 })
    }
    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        self.take(lane, from, rows, slot)?;
        assert_eq!(self.state.len(), rows, "the state of another position");
        self.resumed.push((lane, from, rows));
        Ok(())
    }
    fn keep(&mut self, slot: usize) -> Result<()> {
        let mut place = vec![0; 1 + self.max_ctx];
        place[0] = self.state.len() as u32;
        place[1..1 + self.state.len()].copy_from_slice(&self.state);
        self.placed.insert(slot, place);
        Ok(())
    }
    fn shelves(&self) -> Shelves {
        Shelves { count: self.shelves.0, rows: self.shelves.1 as u64, row_bytes: 4 }
    }
    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        assert!(lane < self.lanes && (self.lanes..self.lanes + self.shelves.0).contains(&shelf) && rows <= self.shelves.1);
        self.caches.resize(self.lanes + self.shelves.0, vec![UNWRITTEN; self.max_ctx]);
        let [from, to] = state.unwrap();
        self.take(shelf, lane, rows, from)?;
        // (that of a position inside an image is the one in front of the image)
        assert!((self.state.len()..self.state.len() + TILE).contains(&rows), "the state of another position");
        self.keep(to)?;
        assert!(self.prompt_stopped(shelf)?);
        self.caches[shelf][self.shelves.1..].fill(UNWRITTEN);
        Ok(())
    }
    fn copies(&mut self, work: Copies) -> Result<()> {
        work(&mut PortCopier(self))
    }
    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        let rows = self.staged.0.filter(|h| h.0 == lane).map(|h| h.1);
        self.staged.dropped(lane);
        if let Some(r) = rows {
            let n = self.copied(r);
            self.caches[lane][..n].copy_from_slice(&self.staging[..n]);
        }
        Ok(rows.is_some())
    }
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
        self.step_no += 1;
        for b in 0..self.lanes {
            if cursors[b] >= 0 {
                let c = cursors[b] as usize;
                self.caches[b][c] = tok_ids[b];
                self.picks[b] = Self::read(&self.caches[b][..=c]);
            } else {
                let p = parked.get(b).map_or(0, |&p| p as usize);
                self.caches[b][p] = PARKED | (self.step_no & 0xFFFF);
            }
        }
        self.tell_time();
        self.runs('S');
        self.unread = true;
        Ok(())
    }
    // TODO(proof #1217): every row a reader is told of is one of the lane's request, in order
    // and once, and nothing writes over it while the reader may still use it.
    fn tell(&mut self, event: LaneEvent<'_>) {
        for lane in 0..self.lanes {
            let rows = match &event {
                LaneEvent::Read { lane: of, rows } if *of == lane => *rows,
                LaneEvent::Wrote(steps) => steps.iter().filter(|s| s.lane == lane).map(|s| s.pos + s.rows).max().unwrap_or(0),
                _ => 0,
            };
            self.stuck[lane] |= self.broken[lane].is_some_and(|from| rows > 0 && rows >= from);
        }
        let (caches, r) = (&self.caches, &mut self.readers);
        match event {
            LaneEvent::Stages { lane } => r.stages = Some(lane),
            LaneEvent::Staged { lane, rows } => {
                assert!(r.reading[lane] && self.staged.0 == Some((lane, rows)), "another prompt in the staging");
                assert_eq!(self.staging[..rows], r.prompts[lane][..rows], "a prompt staged wrong");
            }
            LaneEvent::Begins { lane, kept, prompt, reused, .. } => {
                assert!(prompt == r.prompts[lane].len() && kept <= reused && reused < prompt, "{kept} rows kept, {reused} reused of {prompt}");
                assert_eq!(caches[lane][..kept], r.prompts[lane][..kept], "kept rows of another prompt");
                let same = kept.min(r.rows[lane].len());
                assert_eq!(r.rows[lane][..same], r.prompts[lane][..same], "the readers know other rows");
                r.rows[lane].truncate(kept);
                (r.reading[lane], r.first[lane], r.kept) = (true, false, r.kept + kept);
            }
            LaneEvent::First { lane } => {
                assert!(r.reading[lane] && !std::mem::replace(&mut r.first[lane], true), "a second first token");
                assert_eq!(r.rows[lane], r.prompts[lane], "a token behind an unread prompt");
            }
            LaneEvent::Lost { lane } => {
                assert!(!r.reading[lane], "a request lost its rows");
                r.rows[lane].clear();
            }
            LaneEvent::Read { lane, rows } => {
                assert!(r.reading[lane] && r.rows[lane].len() <= rows);
                assert_eq!(caches[lane][..rows], r.prompts[lane][..rows], "a prompt read wrong");
                r.rows[lane] = caches[lane][..rows].to_vec();
            }
            LaneEvent::Runs => r.warned = true,
            LaneEvent::Wrote(steps) => {
                assert!(!r.warned, "rows of no program");
                for s in steps {
                    assert!(r.reading[s.lane] && s.rows > 0 && r.rows[s.lane].len() == s.pos, "{s:?} behind {} rows", r.rows[s.lane].len());
                    assert_eq!((s.reply, s.reply), (s.pos >= r.prompts[s.lane].len(), r.first[s.lane]), "{s:?}");
                    r.rows[s.lane].extend(&caches[s.lane][s.pos..s.pos + s.rows]);
                }
            }
            // (a lane without a request may have lost its rows by the time all are told to end)
            LaneEvent::Ends { lane, .. } => {
                self.views.record(LaneReportEvent::ReadersEnded(lane));
                if std::mem::take(&mut r.reading[lane]) {
                    let held = &r.rows[lane];
                    assert_eq!(caches[lane][..held.len()], held[..], "rows changed under a reader");
                }
            }
        }
    }
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        if self.lists {
            return Err("a card that lists the best scores".into());
        }
        Ok((0..self.lanes).map(|lane| self.own(lane, self.readers.rows[lane].len(), self.picks[lane])).collect())
    }
    fn names_largest(&self) -> bool {
        !self.lists
    }
    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        Ok(self.lists.then(|| self.score_rows().flat_map(|row| crate::engine::direct_row_list::list_of(&row)).collect()))
    }
    fn drafts(&self) -> bool {
        self.drafts > 0
    }
    fn apart(&mut self, at: &[(usize, usize)]) -> bool {
        assert!(at.iter().all(|&(lane, pos)| lane < self.lanes && pos < self.max_ctx));
        assert!(self.owed.is_empty(), "lanes {:?} without their step", self.owed);
        self.turn += 1;
        self.drafts > 0 && (self.mixed == 0 || !self.turn.is_multiple_of(self.mixed + 1))
    }
    // (its drafter knows the target, and is wrong behind every fifth row)
    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        assert_eq!(self.behind, 0, "a step before the drafters of the last one");
        self.tell_time();
        self.runs('S');
        self.unread = true;
        self.verifies = true;
        let group = &asks[..asks.len().min(self.together.max(1))];
        // TODO(proof #1217): in a turn each lane with output steps once, and the last call of it
        // asks for no lane behind that step.
        let asked: Vec<usize> = asks.iter().map(|ask| ask.lane).collect();
        assert!(self.owed.is_empty() || self.owed == asked, "{:?} are owed a step, {asked:?} ask", self.owed);
        self.owed = asked[group.len()..].to_vec();
        // a step of all lanes writes as many rows of one that has nothing to verify
        for lane in (0..self.lanes).filter(|&lane| self.together == self.lanes && asks.iter().all(|ask| ask.lane != lane)) {
            let from = (parked[lane] as usize).min(self.max_ctx - self.drafts - 1);
            self.caches[lane][from..=from + self.drafts].fill(PARKED);
        }
        Ok(group.iter().map(|ask| self.verify_lane(ask)).collect())
    }
    fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, _params: &GenParams) -> Result<()> {
        assert!(left > 0 && picked[..picked.len() - 1] == self.verified[lane][1..picked.len()]);
        self.behind += 1;
        Ok(())
    }
    // TODO(proof #1217): the drafters of a step run once, before the next one or a tile
    // writes over what they read.
    fn round_done(&mut self) -> Result<()> {
        self.behind = 0;
        Ok(())
    }
    fn unread(&self, lane: usize, row: usize) -> bool {
        let rows = self.readers.rows[lane].len() + if self.verifies { row + 1 } else { 0 };
        !self.blind && self.broken[lane].is_some_and(|from| rows >= from)
    }
    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        if self.scores == 0 {
            return Err("the host card has no logits".into());
        }
        Ok(self.score_rows().flatten().flat_map(u16::to_le_bytes).collect())
    }
    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        Ok(self.row_of(lane, self.readers.rows[lane].len() + row + 1, self.seeds[lane][row]).into_iter().flat_map(u16::to_le_bytes).collect())
    }
    fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
        Ok(self.lists.then(|| crate::engine::direct_row_list::list_of(&self.row_of(lane, self.readers.rows[lane].len() + row + 1, self.seeds[lane][row]))))
    }
    fn progress(&mut self) -> LaneProgress<'_> {
        (&mut self.views, &self.live)
    }
    fn tile_time(&self, _measured: Duration) -> Duration {
        self.pace
    }
    fn lane_retired(&mut self, lane: usize) {
        self.steer.retire_lane(lane, || Ok(()));
        self.uncut[lane].clear();
        self.views.record(LaneReportEvent::StateReleased(lane));
    }
    fn release_step(&mut self) {
        self.unread = false;
        self.views.record(LaneReportEvent::StepReleased);
    }
    fn lanes_cleared(&mut self) {
        self.views.clear(&self.live);
        self.steer.reset_all(|_| Ok(()));
        self.uncut.iter_mut().for_each(Vec::clear);
    }
    fn spoiled(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.spoiled)
    }
    fn clears(&self) -> bool {
        !self.keeps
    }
    fn clear_lane(&mut self, lane: usize) -> Result<()> {
        self.caches[lane].fill(UNWRITTEN);
        self.cleared.push(lane);
        Ok(())
    }
}

/// Where the mock card's memory is: the lanes' rows one after another, then the slots, each its
/// rows' number and the rows.
const BASE: u64 = 0x1001_6000_8000_0000;

impl MockCard {
    /// Sides of host memory for its lanes, `bytes` in all.
    fn hosts(&mut self, bytes: u64) -> Option<Vec<HostSide>> {
        let (lane, slot) = (4 * self.max_ctx as u64, 4 * (1 + self.max_ctx as u64));
        let all = Arena::hbm(BASE, self.lanes as u64 * (lane + self.kept * slot)).unwrap().backing();
        let places = self.lanes as u64 * lane;
        let rows = |l: u64| LaneRows {
            rows: vec![SavedRows { caches: vec![all.subspan(l * lane, lane).unwrap()], chunk_rows: 4096, heads: 1, row_bytes: 4, block: 128 }],
            first: vec![],
            slots: (0..self.kept).map(|s| in_two(all.subspan(places + (l * self.kept + s) * slot, slot).unwrap()).into()).collect(),
        };
        let lanes: Vec<_> = (0..self.lanes as u64).map(rows).collect();
        let tile = (TILE * self.apart) as u64;
        let sides = HostSide::lanes_of(bytes, &lanes, tile, &[], &mut PortCopier(self)).unwrap();
        Some(sides.into_iter().map(HostSide::fast_copies).collect())
    }
}

/// The two parts of a kept position, as a lane that drafts has them: the target's, and the drafter's.
fn in_two(slot: Span) -> [Span; 2] {
    const FIRST: u64 = 4 * 960;
    [slot.subspan(0, FIRST).unwrap(), slot.subspan(FIRST, slot.bytes() - FIRST).unwrap()]
}

impl MockCard {
    /// The words of the lane or slot that holds the range from `dev` on, and where in them it starts.
    fn words(&mut self, dev: u64) -> (&mut Vec<u32>, usize) {
        let (at, lane) = ((dev - BASE) as usize / 4, self.max_ctx);
        if at < self.lanes * lane {
            return (&mut self.caches[at / lane], at % lane);
        }
        let (at, slot) = (at - self.lanes * lane, 1 + lane);
        (self.placed.entry(at / slot).or_insert_with(|| vec![0; slot]), at % slot)
    }
}

impl Port for &mut MockCard {
    fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
        if let Some(left) = &mut self.copies_left {
            *left = left.checked_sub(1).ok_or("the copy failed")?;
        }
        self.copied_out += bytes;
        let mut out: Vec<u8> = Vec::new();
        while (out.len() as u64) < bytes {
            let left = (bytes as usize - out.len()) / 4;
            let (words, at) = self.words(dev + out.len() as u64);
            out.extend(words[at..].iter().take(left).flat_map(|w| w.to_le_bytes()));
        }
        each(&out);
        Ok(())
    }

    fn write(&mut self, dev: u64, data: &[u8]) -> std::result::Result<(), String> {
        let mut data = data.as_chunks::<4>().0;
        let mut dev = dev;
        while !data.is_empty() {
            let (words, at) = self.words(dev);
            let n = data.len().min(words.len() - at);
            words[at..at + n].iter_mut().zip(data).for_each(|(w, d)| *w = u32::from_le_bytes(*d));
            (dev, data) = (dev + 4 * n as u64, &data[n..]);
        }
        Ok(())
    }
}

fn prompt_of(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 2 + (i * 7 + salt * 13) % 5000).collect()
}

fn batch_of(prompts: &[(usize, u32, usize)]) -> Vec<BatchPrompt> {
    prompts
        .iter()
        .enumerate()
        .map(|(i, &(len, salt, max_new))| BatchPrompt { id: format!("r{i}"), prompt_ids: prompt_of(len, salt), max_new })
        .collect()
}

fn replies(card: &mut MockCard, prompts: Vec<BatchPrompt>) -> Vec<(String, Vec<u32>)> {
    let params = GenParams { stop_on_eos: true, ..Default::default() };
    let mut out = Vec::new();
    let stats = run_with_params(card, prompts, &params, |r| {
        out.push((r.id.clone(), r.generated_ids.clone()));
        Ok(())
    })
    .unwrap();
    assert_eq!(stats.completed, out.len());
    out.sort();
    out
}

#[test]
fn a_tiled_lane_replies_as_the_same_request_alone() {
    // Prompts of one row, one tile, a tile and a row, several tiles, two chunks; more requests
    // than lanes, so lanes are reused, and two long prompts that take turns on the staging caches.
    let reqs = [(1, 1, 6), (512, 2, 9), (513, 3, 4), (1500, 4, 12), (20_000, 5, 5), (18_000, 6, 7), (7, 7, 3), (2048, 8, 8)];
    let ctx = 40_960;
    let mut batched = MockCard::new(3, ctx, true);
    let together = replies(&mut batched, batch_of(&reqs));
    assert_eq!(together.len(), reqs.len());
    assert!(batched.moves > 0, "two prompts took turns on the staging caches");
    for (i, &r) in reqs.iter().enumerate() {
        let mut alone = MockCard::new(1, ctx, true);
        let mut one = batch_of(&[r]);
        one[0].id = format!("r{i}");
        assert_eq!(replies(&mut alone, one), vec![together[i].clone()], "request {i}");
        assert_eq!(together[i].1.len(), r.2, "request {i} replies in full");
    }
    // So does an engine whose tiles read a prompt to its end and give its first token.
    let mut whole = MockCard { whole: true, ..MockCard::new(3, ctx, true) };
    assert_eq!(replies(&mut whole, batch_of(&reqs)), together);
    assert_eq!(whole.log.iter().filter(|&&c| c == 'T').count(), reqs.iter().map(|r| r.0.div_ceil(TILE)).sum::<usize>());
    // A single-shot engine (prompts one row per step) gives the same replies.
    let mut single = MockCard::new(3, ctx, false);
    assert_eq!(replies(&mut single, batch_of(&reqs)), together);
    assert!(single.log.iter().all(|&c| c == 'S'));
}

fn admit(lane: usize, len: usize, salt: u32, max_new: u64) -> BatchLaneAdmit {
    BatchLaneAdmit {
        lane,
        prompt: prompt_of(len, salt).into_iter().map(|t| t as i32).collect(),
        params: GenParams { max_new, stop_on_eos: true, ..Default::default() },
    }
}

#[test]
fn lane_progress_trace_through_reuse_and_failed_verification() {
    use crate::live_report::LaunchKind::{First, Prefill, Step};
    use std::sync::{Arc, Mutex};

    let root = std::env::temp_dir().join(format!("gaudium_lane_trace_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let live = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
    let path = live.path().unwrap().to_owned();
    let profile = live.profile_handle();
    let trace = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::clone(&trace);
    profile.set_launch_sink(Some(Box::new(move |e| {
        events.lock().unwrap().push((e.kind, e.prefill_pos, e.gen_tokens,
            [e.launch_emitted, e.launch_drafted, e.launch_accepted]));
    })));

    let mut card = MockCard { whole: true, drafts: 3, kept: 2, keeps: true, live, ..MockCard::new(2, 4096, true) };
    let mut lanes = LaneLoop::new(&card);
    let mut long = admit(0, TILE + 6, 1, 100);
    long.params.cache_prompt = true;
    let mut short = admit(1, 3, 2, 100);
    short.prompt[0] = IMAGE as i32;
    card.start_fixed(0, 0.5, None);
    card.start_fixed(1, 1.5, None);
    let mut admits = vec![long, short];
    // The short prompt starts decoding while the other lane reads a full tile and six rows.
    for (read, first) in [
        (Some((1, [3, 0])), [false, true]),
        (None, [false, true]),
        (Some((0, [512, 0])), [false, true]),
        (None, [false, true]),
        (Some((0, [518, 0])), [true, true]),
        (None, [true, true]),
    ] {
        let r = lanes.step(&mut card, std::mem::take(&mut admits), &[], Default::default()).unwrap();
        assert_eq!(r.read, read);
        assert_eq!(card.readers.first, first);
        assert!(r.dones.is_empty() && r.refused.is_empty());
    }
    assert_eq!(card.uncut[1], [(0, 1)]);
    assert_eq!(card.readers.rows[0].len(), 521);
    let r = lanes.step(&mut card, vec![admit(1, 2, 3, 100)], &[1], Default::default()).unwrap();
    assert_eq!(r.dones.len(), 1);
    assert!(r.dones[0].0 == 1 && r.dones[0].1.stopped_by_cancel);
    assert_eq!(r.dones[0].1.generated_tokens.len(), 9);
    assert_eq!(r.read, Some((1, [2, 0])));
    assert_eq!(card.steer.active_doses(), &[0.5, 0.0]);
    assert!(card.uncut[1].is_empty());
    assert_eq!(card.readers.rows[0].len(), 521);
    assert_eq!(card.readers.rows[1].len(), 2);

    // Lane 0 has already advanced when the other lane fails. As in the Qwen4 worker,
    // close the live request with the error before the worker clears its lanes.
    card.broken[1] = Some(3);
    let failure = lanes.step(&mut card, vec![], &[], Default::default()).err().unwrap();
    assert!(crate::engine::direct_close::tells_broken_scores(&failure.to_string()));
    assert!(card.unread, "a failed step must not run the success hook");
    let (views, live) = card.progress();
    views.ended(live, "error");
    lanes.clear(&mut card);
    assert_eq!(card.steer.active_doses(), &[0.0, 0.0]);
    assert_eq!(card.readers.reading, [false, false]);
    card.live.flush_for_test();
    let record = crate::json::parse_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(record.get("requests_running").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(record.get("outcome").and_then(|v| v.as_str()), Some("error"));
    let summary = profile.request_summary().unwrap();
    assert_eq!((summary.gen_tokens, summary.launches, summary.drafted, summary.accepted), (18, 4, 18, 10));
    // Original launch feed: prompt progress, total tokens, and this launch's emitted,
    // proposed and accepted counts. Only the first lane starts the decode clock.
    assert_eq!(*trace.lock().unwrap(), [
        (Prefill, 0, 0, [0; 3]),
        (Prefill, 0, 0, [0; 3]),
        (Prefill, 3, 0, [0; 3]),
        (First, 3, 1, [0; 3]),
        (Step, 3, 4, [3, 3, 2]),
        (Prefill, 515, 4, [0; 3]),
        (Step, 515, 8, [4, 3, 3]),
        (Prefill, 521, 8, [0; 3]),
        (Step, 521, 13, [4, 6, 2]),
        (Prefill, 0, 13, [0; 3]),
        (Prefill, 2, 13, [0; 3]),
        (Prefill, 2, 14, [0; 3]),
        (Step, 2, 18, [4, 6, 3]),
    ]);
    drop(card);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn finished_cancelled_and_drafted_lanes_report_in_order() {
    use LaneReportEvent::*;

    for cancel in [false, true] {
        let mut card = MockCard::new(1, 4096, false);
        let mut lanes = LaneLoop::new(&card);
        let max_new = if cancel { 20 } else { 1 };
        if cancel {
            let start = lanes.step(&mut card, vec![admit(0, 1, 1, max_new)], &[], Default::default()).unwrap();
            assert!(start.dones.is_empty());
        }
        card.views.trace = Some(Vec::new());
        let result = if cancel {
            lanes.step(&mut card, vec![], &[0], Default::default())
        } else {
            lanes.step(&mut card, vec![admit(0, 1, 1, max_new)], &[], Default::default())
        }.unwrap();
        assert_eq!(result.dones.len(), 1);
        assert_eq!(result.dones[0].1.stopped_by_cancel, cancel);
        assert_eq!(card.views.trace.as_deref().unwrap(), [
            ReadersEnded(0), ViewRetired(0), StateReleased(0), StepReleased, StepPublished,
        ]);
    }

    let mut card = MockCard { drafts: 3, ..MockCard::new(1, 4096, false) };
    let mut lanes = LaneLoop::new(&card);
    let start = lanes.step(&mut card, vec![admit(0, 1, 1, 20)], &[], Default::default()).unwrap();
    assert!(start.drafted.is_empty() && start.dones.is_empty());
    card.views.trace = Some(Vec::new());
    let draft = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    assert!(draft.drafted.iter().any(|&(_, n)| n > 0) && draft.dones.is_empty());
    assert_eq!(card.views.trace.as_deref().unwrap(), [StepReleased, StepPublished]);
}

#[test]
fn concurrent_client_cancellation_and_slot_reuse_reach_the_live_record() {
    let root = std::env::temp_dir().join(format!("gaudium_lane_loop_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let live = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
    let path = live.path().unwrap().to_owned();
    let mut card = MockCard::new(8, 4096, true);
    card.live = live;
    let mut lanes = LaneLoop::new(&card);
    let mut step = |start: &[usize], cancel: &[usize], expected: u64| {
        let admits = start.iter().map(|&i| admit(i, 1, i as u32 + 1, 200)).collect();
        let result = lanes.step(&mut card, admits, cancel, Default::default()).unwrap();
        assert!(result.refused.is_empty());
        assert_eq!(result.dones.len(), cancel.len());
        assert!(result.dones.iter().all(|(i, r)| cancel.contains(i) && r.stopped_by_cancel));
        card.live.flush_for_test();
        let record = crate::json::parse_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(record.get("requests_running").unwrap().as_u64(), Some(expected));
    };
    step(&[0], &[], 1);
    step(&[1], &[], 2);
    step(&[2, 3, 4, 5, 6, 7], &[], 8);
    step(&[], &[1, 4, 6], 5);
    step(&[1, 4, 6], &[], 8);
    step(&[], &[0, 1, 2, 3, 4, 5, 6], 1);
    step(&[], &[7], 0);
    drop(card);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn decoding_lanes_wait_at_most_one_tile_and_a_cancelled_prompt_frees_its_lane() {
    let mut card = MockCard::new(2, 16_384, true);
    card.pace = std::time::Duration::from_millis(2);
    let mut lanes = LaneLoop::new(&card);
    // Lane 0 decodes; lane 1 is given an 8,000-row prompt (16 tiles).
    let mut tokens0 = Vec::new();
    let r = lanes.step(&mut card, vec![admit(0, 1, 1, 200)], &[], Default::default()).unwrap();
    tokens0.extend(r.tokens);
    let mut tiles_seen = 0;
    let mut since_step = 0;
    let mut worst = 0;
    let r = lanes.step(&mut card, vec![admit(1, 8000, 2, 50)], &[], Default::default()).unwrap();
    tokens0.extend(r.tokens);
    for _ in 0..200 {
        if tiles_seen == 4 {
            break;
        }
        let before = card.log.len();
        let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        assert!(r.dones.is_empty());
        tokens0.extend(r.tokens);
        match card.log[before..] {
            ['T'] => {
                tiles_seen += 1;
                since_step += 1;
                worst = worst.max(since_step);
            }
            ['S'] => since_step = 0,
            ref other => panic!("one turn ran {other:?}"),
        }
    }
    // (a tile always leaves the decoding lanes owed a step: never two tiles in a row)
    assert!(tiles_seen == 4 && worst == 1, "{tiles_seen} tiles, {worst} in a row");
    assert!(card.strides.iter().all(|s| s.1 == Stride::Tile), "lane 0 waits for every tile");
    card.pace = std::time::Duration::ZERO;
    assert_eq!(lanes.busy(), 2);
    // Cancel lane 1 mid-prompt: it ends cancelled with no reply, the staging caches drop it.
    assert!(card.staged.0.is_some_and(|(l, _)| l == 1));
    let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
    tokens0.extend(r.tokens);
    let (lane, report) = r.dones.into_iter().next().unwrap();
    assert!(lane == 1 && report.stopped_by_cancel && report.generated_tokens.is_empty());
    assert_eq!(card.staged, Staging::default());
    assert_eq!(lanes.busy(), 1);
    assert!(lanes.tiles.as_ref().unwrap().pre.iter().all(Option::is_none));
    // The lane takes a new request, which replies as it would alone.
    let r = lanes.step(&mut card, vec![admit(1, 1200, 3, 6)], &[], Default::default()).unwrap();
    tokens0.extend(r.tokens);
    let mut reply = Vec::new();
    while reply.len() < 6 {
        let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        reply.extend(r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1));
        tokens0.extend(r.tokens.into_iter().filter(|t| t.0 == 0));
        if let Some((_, d)) = r.dones.iter().find(|d| d.0 == 1) {
            assert_eq!(d.generated_tokens, reply);
        }
    }
    let mut alone = MockCard::new(1, 16_384, true);
    let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1200, 3), max_new: 6 }]);
    assert_eq!(reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
    // Lane 0 kept decoding throughout, as it would alone.
    let mut alone = MockCard::new(1, 16_384, true);
    let want0 = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1, 1), max_new: tokens0.len() }]);
    assert_eq!(tokens0.iter().map(|t| t.1 as u32).collect::<Vec<_>>(), want0[0].1);
    // Cancelling a prompt that does not hold the staging caches leaves them to their lane.
    lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
    lanes.step(&mut card, vec![admit(0, 3000, 4, 5), admit(1, 2000, 5, 5)], &[], Default::default()).unwrap();
    while card.staged.0.is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let (held, _) = card.staged.0.unwrap();
    let other = 1 - held;
    let r = lanes.step(&mut card, vec![], &[other], Default::default()).unwrap();
    assert!(r.dones.iter().any(|d| d.0 == other && d.1.stopped_by_cancel));
    assert!(card.staged.0.is_some_and(|(l, _)| l == held));
    // Clearing every lane leaves nothing staged or held.
    lanes.clear(&mut card);
    assert_eq!((lanes.busy(), card.staged), (0, Staging::default()));
    lanes.step(&mut card, vec![admit(0, 600, 6, 2), admit(1, 600, 6, 2)], &[], Default::default()).unwrap();
}

/// What a test waits for at most that comes whatever the machine does.
const PATIENCE: Duration = Duration::from_secs(600);

/// Waits until the files that requests wait for have come in: the card's steps take no time, a file
/// does.
fn arrived(lanes: &LaneLoop) {
    let fetches = || lanes.waiting.iter().filter_map(|w| w.2.as_ref());
    assert!(fetches().all(|f| f.done(PATIENCE)), "a file does not come in");
}

/// Each image of a prompt is encoded just before the tile that holds it, and a lane that writes
/// has its steps between two.
#[test]
fn images_take_turns_with_the_lanes_that_write() {
    let mut card = MockCard { pace: std::time::Duration::from_millis(2), ..MockCard::new(2, 16_384, true) };
    let mut lanes = LaneLoop::new(&card);
    lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
    card.images[1] = vec![10, 200, 700, 600];
    lanes.step(&mut card, vec![admit(1, 1500, 2, 4)], &[], Default::default()).unwrap();
    let reply = finish(&mut lanes, &mut card, 1).generated_tokens;
    let work: String = card.log.iter().filter(|&&c| c != 'S').collect();
    assert_eq!(work, "EETEETT");
    assert!(card.log.windows(2).all(|w| w.contains(&'S')), "{:?}", card.log);
    let mut alone = MockCard::new(1, 16_384, true);
    let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1500, 2), max_new: 4 }]);
    assert_eq!(reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
}

/// The encoder may work where the steps do: it writes over what they leave. Three lanes that write with
/// drafts, in steps of their own or shared ones, reply as alone while a fourth reads images.
#[test]
fn an_encoder_never_works_between_a_step_and_what_is_read_of_it() {
    let alone = |rows, seed, max_new| {
        let ask = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(rows, seed), max_new };
        replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![ask])[0].1.clone()
    };
    for (drafts, together, mixed) in [(0, 0, 0), (3, 0, 0), (3, 4, 0), (7, 4, 2)] {
        let pace = std::time::Duration::from_millis(2);
        let mut card = MockCard { whole: true, drafts, together, mixed, pace, ..MockCard::new(4, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, (0..3).map(|lane| admit(lane, 40 + lane, lane as u32, 300)).collect(), &[], Default::default()).unwrap();
        card.images[3] = vec![10, 200, 600, 700];
        lanes.step(&mut card, vec![admit(3, 1500, 9, 20)], &[], Default::default()).unwrap();
        let ended = ends(&mut lanes, &mut card, 4);
        let first = card.log.iter().position(|&c| c == 'E').unwrap();
        assert!(card.log.iter().filter(|&&c| c == 'E').count() == 4 && card.log[..first].contains(&'S') && card.log[first..].contains(&'S'));
        for (lane, report) in ended {
            let want = if lane == 3 { alone(1500, 9, 20) } else { alone(40 + lane, lane as u32, 300) };
            assert_eq!(report.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want, "lane {lane}, {drafts} drafts, {together} together");
        }
    }
}

/// A cancelled prompt reads on to a position to keep, and behind that its call goes on to another
/// lane's prompt, or to a second one that is cancelled. Each of them has images in what it reads.
#[test]
fn a_cancelled_prompt_leaves_the_room_to_the_next_images() {
    // (the shorter prompt goes first, also where the longer one has begun)
    let ask_of = |lane: usize| ask(lane, &prompt_of(4000 * lane, lane as u32).into_iter().map(|t| t as i32).collect::<Vec<_>>(), 4, true);
    for gone in [&[1][..], &[1, 2]] {
        let mut card = MockCard { kept: 6, apart: 4, whole: true, ..MockCard::new(3, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        for lane in [2, 1] {
            card.images[lane] = (0..4).map(|i| 10 + i * TILE).collect();
            lanes.step(&mut card, vec![ask_of(lane)], &[], Default::default()).unwrap();
            while card.tiles_of[lane] == 0 {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
        }
        assert_eq!(card.tiles_of[1..], [1, 1]);
        card.log.clear();
        let r = lanes.step(&mut card, vec![], gone, Default::default()).unwrap();
        assert!(r.dones.len() == gone.len() && r.dones.iter().all(|d| d.1.stopped_by_cancel));
        // an image before each of the three tiles to the position, then the other lane's next one
        assert_eq!(card.log.iter().collect::<String>(), if gone.len() == 1 { "ETETETE" } else { "ETETETETETET" });
        for lane in [1, 2] {
            card.images[lane].clear();
            if gone.contains(&lane) {
                lanes.step(&mut card, vec![ask_of(lane)], &[], Default::default()).unwrap();
            }
            let reply = finish(&mut lanes, &mut card, lane);
            let alone = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(4000 * lane, lane as u32), max_new: 4 };
            let alone = replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![alone]);
            assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), alone[0].1, "lane {lane}");
            assert_eq!(reply.reused_tokens, if gone.contains(&lane) { 4 * TILE as u64 } else { 0 }, "lane {lane}");
        }
    }
}

/// While the host encodes a lane's image, the lanes that write step on and other prompts are read; an
/// idle card waits, and a cancelled request ends at once.
#[test]
fn a_lane_that_waits_for_the_host_keeps_nobody_waiting() {
    let prompt = |seed: u32| prompt_of(1500, seed).into_iter().map(|t| t as i32).collect::<Vec<_>>();
    let alone = |seed: u32| {
        let ask = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1500, seed), max_new: 4 };
        replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![ask])[0].1.clone()
    };
    let told = |r: crate::engine::GenReport| r.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
    let mut card = MockCard { whole: true, beside: Some(false), ..MockCard::new(3, 16_384, true) };
    let mut lanes = LaneLoop::new(&card);
    card.images[1] = vec![10, 700];
    lanes.step(&mut card, vec![ask(1, &prompt(2), 4, true), ask(2, &prompt(3), 4, true), admit(0, 1, 1, 60)], &[], Default::default()).unwrap();
    let ended = ends(&mut lanes, &mut card, 2);
    assert_eq!((ended[0].0, ended[0].1.generated_tokens.len(), ended[1].0), (0, 60, 2));
    assert_eq!(told(ended[1].1.clone()), alone(3));
    assert_eq!((card.tiles_of[1], lanes.busy()), (0, 1));
    assert!(!card.log.contains(&'W'), "a lane had work: {:?}", card.log);
    // nothing else to do: the loop waits instead of asking again and again
    card.log.clear();
    for _ in 0..9 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    assert_eq!(card.log, ['W'; 9]);
    card.beside = Some(true);
    assert_eq!(told(finish(&mut lanes, &mut card, 1)), alone(2));
    assert_eq!(card.log[9..].iter().filter(|&&c| c == 'B').count(), 1, "the second image: {:?}", card.log);
    // cancelled while it waits, on the way to a position to keep
    let mut card = MockCard { kept: 3, apart: 4, whole: true, beside: Some(false), ..MockCard::new(2, 16_384, true) };
    let mut lanes = LaneLoop::new(&card);
    card.images[1] = vec![1201];
    let long: Vec<i32> = prompt_of(3000, 5).into_iter().map(|t| t as i32).collect();
    lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
    while !card.log.contains(&'W') {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
    assert!(r.dones[0].1.stopped_by_cancel && r.refused.is_empty());
    assert_eq!((card.tiles_of[1], lanes.busy()), (2, 0));
}

/// A request its lane cannot serve ends alone, before its first tile or behind some: the other lane
/// writes on, and the lane takes the next request with nothing of it left.
#[test]
fn a_refused_request_ends_alone() {
    for (images, tiles, why) in [(vec![NOWHERE], 0, "no placeholder"), (vec![11], 0, "broken at 11"), (vec![10, 1201], 2, "broken at 1201")] {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
        let before = card.tiles_of[1];
        card.images[1] = images;
        let long: Vec<i32> = prompt_of(3000, 2).into_iter().map(|t| t as i32).collect();
        let mut r = lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
        // (on a busy host the other lane may be at its end before)
        let mut ended = Vec::new();
        while r.refused.is_empty() {
            ended.extend(r.dones);
            r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        ended.extend(r.dones);
        assert!(matches!(&r.refused[..], [(1, w)] if w.contains(why)), "{:?}", r.refused);
        assert_eq!((card.tiles_of[1] - before, lanes.busy() + ended.len(), card.staged), (tiles, 1, Staging::default()));
        // The same prompt again reads every row: the lane keeps none of the refused one's.
        card.images[1].clear();
        ended.extend(lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap().dones);
        let left = 2 - ended.len();
        ended.extend(ends(&mut lanes, &mut card, left));
        ended.sort_by_key(|d| d.0);
        assert_eq!((ended[0].0, ended[0].1.generated_tokens.len()), (0, 400));
        assert_eq!((ended[1].0, ended[1].1.reused_tokens, ended[1].1.generated_tokens.len()), (1, 0, 4));
    }
    // Cancelled on the way to a position to keep, behind an image that is broken: it stops there.
    let mut card = MockCard { kept: 3, apart: 4, whole: true, ..MockCard::new(2, 16_384, true) };
    let mut lanes = LaneLoop::new(&card);
    card.images[1] = vec![1201];
    let long: Vec<i32> = prompt_of(3000, 2).into_iter().map(|t| t as i32).collect();
    lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
    let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
    assert!(r.dones[0].1.stopped_by_cancel && r.refused.is_empty());
    assert_eq!((card.tiles_of[1], lanes.busy()), (2, 0));
}

/// A request that ends at its first pick, behind its prompt or in the first step of its reply (row 0 of a
/// verify step), because it is cancelled or the parent refuses the pick: it writes nothing more, the other
/// lane goes on, and the rows the lanes hold are counted as before. Its lane is free and replies to the next
/// request, or to the same one, as a card of its own.
#[test]
fn a_request_that_ends_at_its_first_pick_leaves_its_lane_to_the_next() {
    use crate::engine::{direct_batch_pick::ROW, direct_wire::Link};
    // (more scores than any token of the prompts)
    const SCORES: usize = 5_120;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let plain = |lane, prompt: &[i32], n| {
        let mut a = ask(lane, prompt, n, true);
        a.params.stop_on_eos = false;
        a
    };
    let (beside, first, next) = (ids(40, 9), ids(1300, 1), ids(700, 2));
    let [of_beside, of_first, of_next] = [(&beside, 900), (&first, 20), (&next, 20)].map(|(prompt, n)| {
        let mut card = MockCard { whole: true, scores: SCORES, varied: true, ..MockCard::new(1, 4096, true) };
        reply_of(&mut LaneLoop::new(&card), &mut card, plain(0, prompt, n)).generated_tokens
    });
    assert!(of_beside.len() == 900 && of_first.len() == 20 && of_next.len() == 20 && of_first != of_next);
    for (drafts, together) in [(0, 0), (3, 1), (3, 2)] {
        // (a request with its prompt read to the end has its first pick in the same call: no cancel comes between)
        for (whole, at, refused) in [(true, 0, true), (true, 1, true), (true, 1, false), (false, 0, true), (false, 0, false), (false, 1, true), (false, 1, false)] {
            // (rows of the first request that its lane still holds for the same one, and none for another)
            for follow_ups in [[(&first, &of_first, 1024), (&next, &of_next, 0)], [(&next, &of_next, 0), (&first, &of_first, 0)]] {
                let case = format!("{drafts} drafts, {together} together, whole {whole}, at pick {at}, refused {refused}");
                let mut card = MockCard { kept: 3, scores: SCORES, varied: true, whole, drafts, together, ..MockCard::new(2, 4096, true) };
                let mut lanes = LaneLoop::new(&card);
                let (parent, child) = std::os::unix::net::UnixStream::pair().unwrap();
                let mut child = Link::new(child).unwrap();
                let host = std::thread::spawn(move || {
                    let mut link = Link::new(parent).unwrap();
                    for pick in 0..if refused { at + 1 } else { 0 } {
                        assert_eq!((link.code().unwrap(), link.recv_u64().unwrap()), (ROW, 1));
                        let n = link.recv_u64().unwrap() as usize;
                        link.recv_bf16(n).unwrap();
                        link.send_i32(if pick == at { -1 } else { 77 }).and_then(|()| link.flush()).unwrap();
                    }
                });
                lanes.step(&mut card, vec![plain(0, &beside, 900)], &[], Default::default()).unwrap();
                let (mut asks, mut told, mut ended) = (vec![plain(1, &first, 20)], vec![], vec![]);
                for _ in 0..1000 {
                    let now = !refused && lanes.slots[1].as_ref().is_some_and(|st| st.generated.len() == at);
                    let host = HostRows { mask: if refused { 2 } else { 0 }, link: Some(&mut child), ..HostRows::default() };
                    let r = lanes.step(&mut card, std::mem::take(&mut asks), if now { &[1] } else { &[] }, host).unwrap();
                    told.extend(r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1));
                    assert!(r.refused.is_empty(), "{case}");
                    ended = r.dones;
                    if !ended.is_empty() {
                        break;
                    }
                }
                drop(child);
                host.join().unwrap();
                assert_eq!(ended.len(), 1, "{case}");
                let (lane, report) = ended.remove(0);
                assert!(lane == 1 && report.stopped_by_cancel && !report.stopped_by_eos, "{case}");
                assert_eq!((&report.generated_tokens, told.len(), lanes.busy()), (&told, at, 1), "{case}");
                assert_eq!(told, if refused { vec![77; at] } else { of_first[..at].to_vec() }, "{case}");
                assert!(lanes.slots[1].is_none() && !card.readers.reading[1] && card.staged == Staging::default(), "{case}");
                // no row is told of but those of the prompt and of the tokens it was given
                let given: Vec<u32> = first.iter().chain(&told).map(|&t| t as u32).collect();
                let rows = &card.readers.rows[1];
                assert!(rows.len() >= card.tiled_rows(first.len()) && given.starts_with(rows), "{case}");
                // the lanes hold what they read of the two prompts, and the positions behind two whole tiles
                let held = |lanes: &LaneLoop| {
                    let reuse = lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap();
                    let s = reuse.stats();
                    ([reuse.held(0), reuse.held(1)], [s.held_rows, s.held_positions, s.slots, s.requests, s.hits, s.reused_rows])
                };
                let [b, f] = [beside.len(), first.len()].map(|n| card.tiled_rows(n));
                assert_eq!(held(&lanes), ([b, f], [(b + f) as u64, 2, 6, 2, 0, 0]), "{case}");
                for (prompt, want, reused) in follow_ups {
                    let before = held(&lanes).1;
                    let done = reply_of(&mut lanes, &mut card, plain(1, prompt, 20));
                    assert_eq!((&done.generated_tokens, done.reused_tokens), (want, reused), "{case}");
                    let n = card.tiled_rows(prompt.len());
                    let hits = before[4] + u64::from(reused > 0);
                    assert_eq!(held(&lanes), ([b, n], [(b + n) as u64, n as u64 / TILE as u64, 6, before[3] + 1, hits, before[5] + reused]), "{case}");
                }
                let written = &lanes.slots[0].as_ref().unwrap().generated;
                assert!(written.len() > 20 && of_beside.starts_with(written), "{case}");
            }
        }
    }
}

/// Scores that are not finite end the request they are of, at its first token or later, with one row a
/// step, with drafts and with lists of the best scores: the other lane replies as before, and the lane
/// keeps nothing of the request.
#[test]
fn scores_that_are_not_finite_end_their_request_alone() {
    const READ: usize = 3000;
    let plain = [(0, 0, READ), (0, 0, READ + 7), (3, 0, READ), (3, 0, READ + 7), (3, 2, READ + 7)].map(|(d, t, b)| (d, t, b, false, 0.7));
    // (greedy lanes notice such scores where their tokens come from lists)
    let listed = [(READ, 0.7), (READ + 7, 0.7), (READ, 0.0), (READ + 7, 0.0)].map(|(b, temperature)| (0, 0, b, true, temperature));
    for (drafts, together, broken, lists, temperature) in plain.into_iter().chain(listed) {
        let mut card = MockCard { kept: 3, whole: true, drafts, together, scores: 64, lists, ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        let small = |len: usize| (0..len as i32).map(|i| 2 + (i * 7) % 60).collect::<Vec<i32>>();
        let sampled = |lane, prompt: &[i32], max_new| {
            let mut a = ask(lane, prompt, max_new, true);
            (a.params.temperature, a.params.top_p, a.params.stop_on_eos) = (temperature, 0.9, false);
            a
        };
        let long = small(READ);
        card.broken[1] = Some(broken);
        let mut r = lanes.step(&mut card, vec![sampled(0, &small(5), 900), sampled(1, &long, 40)], &[], Default::default()).unwrap();
        let mut written = 0;
        for _ in 0..10_000 {
            written += r.tokens.iter().filter(|t| t.0 == 1).count();
            if !r.refused.is_empty() {
                break;
            }
            assert!(r.dones.is_empty(), "the other lane is not at its end before");
            r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!(r.refused, [(1, crate::engine::direct_batch_pick::NOT_FINITE.to_string())]);
        assert_eq!((written, lanes.busy()), (broken - READ, 1), "{drafts} drafts, broken at {broken}");
        // The same prompt again reads every row, and is served.
        card.broken[1] = None;
        lanes.step(&mut card, vec![sampled(1, &long, 40)], &[], Default::default()).unwrap();
        let ended = ends(&mut lanes, &mut card, 2);
        assert_eq!((ended[0].1.generated_tokens.clone(), ended[1].1.generated_tokens.clone()), (vec![5; 900], vec![5; 40]));
        assert_eq!(ended[1].1.reused_tokens, 0, "rows behind which the scores were not finite");
    }
}

/// The same where the card picks, of an engine that looks at the scores: in place of the token it
/// picked from them the request ends, with those before it.
#[test]
fn the_cards_own_pick_from_scores_that_are_not_finite_ends_its_request() {
    const READ: usize = 3000;
    // (an engine that looks at its scores, and one whose arg-max alone says that it found none)
    for (drafts, together, blind) in [(0, 0, false), (3, 0, false), (3, 2, false), (0, 0, true), (3, 0, true), (3, 2, true)] {
        let run = |broken: Option<usize>| {
            let scores = if blind { 1 << 16 } else { 0 };
            let mut card = MockCard { kept: 3, whole: true, drafts, together, blind, scores, ..MockCard::new(2, 16_384, true) };
            let mut lanes = LaneLoop::new(&card);
            let long: Vec<i32> = prompt_of(READ, 2).into_iter().map(|t| t as i32).collect();
            card.broken[1] = broken;
            let (mut wrote, mut refused, mut ended) = ([vec![], vec![]], vec![], 0);
            let mut asks = vec![ask(0, &[5, 6, 7], 900, true), ask(1, &long, 40, true)];
            asks.iter_mut().for_each(|a| a.params.stop_on_eos = false);
            while ended < 2 {
                let r = lanes.step(&mut card, std::mem::take(&mut asks), &[], Default::default()).unwrap();
                r.tokens.iter().for_each(|t| wrote[t.0].push(t.1));
                ended += r.dones.len() + r.refused.len();
                refused.extend(r.refused);
            }
            (wrote, refused)
        };
        let (whole, none) = run(None);
        assert!(none.is_empty() && whole[1].len() == 40);
        for more in [0, 1, 7] {
            let (wrote, refused) = run(Some(READ + more));
            assert_eq!(refused, [(1, NOT_FINITE.to_string())]);
            assert_eq!((&wrote[0], &wrote[1][..]), (&whole[0], &whole[1][..more]), "{drafts} drafts, {more} tokens before it");
        }
    }
}

/// What a server gives for `asks`, one after another, each with a request beside it on the other lane, on
/// a card whose caches keep what is not finite: a model that closed is loaded again for the next one.
/// The reply or error of each, with those of its neighbour, and how often the model was loaded.
#[allow(clippy::type_complexity)]
fn served(drafts: usize, together: usize, blind: bool, asks: &[(usize, Vec<i32>, Option<usize>)]) -> (Vec<[std::result::Result<Vec<i32>, String>; 2]>, usize) {
    use crate::engine::direct_close::{told_to, Failed};
    let load = || {
        let card = MockCard { kept: 3, whole: true, keeps: true, drafts, together, blind, scores: if blind { 1 << 16 } else { 0 }, ..MockCard::new(2, 16_384, true) };
        let lanes = LaneLoop::new(&card);
        (card, lanes)
    };
    let ((mut card, mut lanes), mut loads, mut all) = (load(), 1, Vec::new());
    for (lane, prompt, broken) in asks {
        let (lane, beside) = (*lane, 1 - *lane);
        if broken.is_some() {
            card.broken[lane] = *broken;
        }
        let mut admits = vec![ask(beside, &[5, 6, 7], 60, true), ask(lane, prompt, 20, true)];
        admits.iter_mut().for_each(|a| a.params.stop_on_eos = false);
        let mut got: [Option<std::result::Result<Vec<i32>, String>>; 2] = [None, None];
        while got.iter().any(Option::is_none) {
            match lanes.step(&mut card, std::mem::take(&mut admits), &[], Default::default()) {
                Ok(r) => {
                    r.dones.into_iter().for_each(|(l, r)| got[l] = Some(Ok(r.generated_tokens)));
                    r.refused.into_iter().for_each(|(l, why)| got[l] = Some(Err(why)));
                }
                Err(e) => {
                    let failed = Failed::from(e);
                    let why = failed.to_string();
                    assert!(failed.closed_as_usual().is_ok(), "the card stays closed: {why}");
                    got.iter_mut().enumerate().filter(|g| g.1.is_none()).for_each(|(l, g)| *g = Some(Err(told_to(l, &why))));
                    ((card, lanes), loads) = (load(), loads + 1);
                }
            }
        }
        let [a, b] = got.map(Option::unwrap);
        all.push(if lane == 0 { [a, b] } else { [b, a] });
    }
    (all, loads)
}

/// Of an engine that does not clear its caches: behind a request whose scores are not finite every healthy
/// one, on the same lane or the other, replies as on a card that was just loaded, however the scores
/// came to light. The request itself is told so, and its neighbour that it may come again.
#[test]
fn a_healthy_request_behind_broken_scores_replies_as_on_a_new_load() {
    use crate::engine::direct_close::{costs_a_load, tells_broken_scores, tells_of_another, tells_of_doubt};
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let (bad, short, other) = (ids(3000, 2), ids(40, 3), ids(5000, 4));
    for (drafts, together, blind) in [(0, 0, false), (3, 0, false), (3, 2, false), (0, 0, true), (3, 0, true), (3, 2, true)] {
        let alone = |lane, prompt: &Vec<i32>| served(drafts, together, blind, &[(lane, prompt.clone(), None)]).0.remove(0);
        for more in [0, 7] {
            let asks = [(1, bad.clone(), Some(bad.len() + more)), (1, short.clone(), None), (0, other.clone(), None), (1, other.clone(), None), (1, bad.clone(), None)];
            let (got, loads) = served(drafts, together, blind, &asks);
            for (i, (lane, prompt, _)) in asks.iter().enumerate().skip(1) {
                assert_eq!(got[i], alone(*lane, prompt), "request {i}, {drafts} drafts, {more} tokens");
            }
            let [own, beside] = &got[0];
            let own = own.as_ref().unwrap_err();
            assert!(tells_broken_scores(own) && costs_a_load(own) && !tells_of_another(own) && !tells_of_doubt(own), "{own}");
            let beside = beside.as_ref().unwrap_err();
            assert!(tells_broken_scores(beside) && tells_of_another(beside) && !costs_a_load(beside), "{beside}");
            assert_eq!(loads, 2);
        }
    }
}

/// A request whose scores are not finite is not named as the sure cause where another one may be: one whose
/// prompt is read beside it, or one that was cancelled in its prompt or its reply.
#[test]
fn a_request_is_not_the_sure_cause_beside_or_behind_one_nobody_saw_scores_of() {
    use crate::engine::direct_close::{costs_a_load, tells_of_another, tells_of_doubt, tells_own_scores, told_to};
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let (long, short) = (ids(8000, 1), ids(900, 2));
    let load = || {
        let card = MockCard { kept: 3, whole: true, keeps: true, ..MockCard::new(2, 16_384, true) };
        let lanes = LaneLoop::new(&card);
        (card, lanes)
    };
    let ends = |lanes: &mut LaneLoop, card: &mut MockCard, admits| match lanes.step(card, admits, &[], Default::default()) {
        Err(e) => e.to_string(),
        Ok(_) => loop {
            if let Err(e) = lanes.step(card, vec![], &[], Default::default()) {
                break e.to_string();
            }
        },
    };
    // the short prompt goes first through the staging the long one broke
    let (mut card, mut lanes) = load();
    card.broken[0] = Some(300);
    lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
    while card.tiles_of[0] < 2 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let why = ends(&mut lanes, &mut card, vec![ask(1, &short, 2, true)]);
    assert!(card.tiles_of[0] < 15 && tells_own_scores(&told_to(1, &why)) && tells_of_doubt(&told_to(1, &why)), "{why}");
    assert!(tells_of_another(&told_to(0, &why)) && !costs_a_load(&told_to(0, &why)));
    // alone, on the next load, the long one is the cause
    let (mut card, mut lanes) = load();
    card.broken[0] = Some(300);
    let why = ends(&mut lanes, &mut card, vec![ask(0, &long, 2, true)]);
    assert!(tells_own_scores(&told_to(0, &why)) && !tells_of_doubt(&why), "{why}");
    // behind one that ended whole, or was cancelled in its prompt or its reply
    for (at, doubt) in [(None, false), (Some(0), true), (Some(2), true)] {
        let (mut card, mut lanes) = load();
        let mut first = ask(0, &long, 4, true);
        first.params.stop_on_eos = false;
        let mut dones = lanes.step(&mut card, vec![first], &[], Default::default()).unwrap().dones;
        while dones.is_empty() {
            let written = lanes.slots[0].as_ref().map(|st| st.generated.len());
            let now = at.is_some() && (written == at && at > Some(0) || at == Some(0) && card.tiles_of[0] > 2);
            dones = lanes.step(&mut card, vec![], if now { &[0] } else { &[] }, Default::default()).unwrap().dones;
        }
        let (_, done) = dones.remove(0);
        assert_eq!((done.stopped_by_cancel, done.generated_tokens.len()), (at.is_some(), at.unwrap_or(4)));
        card.broken[1] = Some(700);
        let why = ends(&mut lanes, &mut card, vec![ask(1, &short, 2, true)]);
        assert!(tells_own_scores(&told_to(1, &why)) && tells_of_doubt(&why) == doubt, "{at:?}: {why}");
    }
}

/// The rows of a prompt that is cancelled before its first token go to no host memory until a request that
/// goes on from them has a token.
#[test]
fn a_prompt_nobody_saw_scores_of_goes_to_no_host_memory() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let long = ids(8000, 1);
    for cancelled in [true, false] {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
        let hosts = card.hosts(64 << 20);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
        if cancelled {
            while card.tiles_of[0] < 6 {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
            assert!(r.dones[0].1.stopped_by_cancel);
        } else {
            finish(&mut lanes, &mut card, 0);
        }
        let entries = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0.entries;
        lanes.idle(&mut card, &mut || false).unwrap();
        assert_eq!(entries(&lanes) == 0, cancelled);
        lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
        assert!(finish(&mut lanes, &mut card, 0).reused_tokens > 0, "they stay on the card");
        lanes.idle(&mut card, &mut || false).unwrap();
        assert!(entries(&lanes) > 0);
    }
}

/// Runs `lanes` until `n` more requests end; their reports in the order of the lanes.
fn ends(lanes: &mut LaneLoop, card: &mut MockCard, n: usize) -> Vec<(usize, crate::engine::GenReport)> {
    let mut ended = Vec::new();
    for _ in 0..10_000 {
        if ended.len() >= n {
            break;
        }
        ended.extend(lanes.step(card, vec![], &[], Default::default()).unwrap().dones);
    }
    assert_eq!(ended.len(), n, "requests that ended");
    ended.sort_by_key(|d| d.0);
    ended
}

/// The readers are told of every row of a request, its prompt and the reply up to its last token, however
/// the lanes step, and of no other row. (The mock card checks each event.)
#[test]
fn the_readers_are_told_every_row_of_a_request_once() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let told = |card: &MockCard, lane: usize, prompt: &[i32], reply: &[i32]| {
        let want: Vec<u32> = prompt.iter().chain(&reply[..reply.len() - 1]).map(|&t| t as u32).collect();
        assert_eq!(card.readers.rows[lane], want, "lane {lane}");
    };
    // steps of all lanes, of each lane apart, of all with drafts, now one and now the other; without tiles
    for (drafts, together, mixed, tiles) in [(0, 0, 0, true), (3, 0, 0, true), (3, 3, 0, true), (3, 3, 2, true), (0, 0, 0, false)] {
        // (tiles of the whole prompt, or of all but its last row, which no lane that drafts leaves)
        for whole in [false, true].into_iter().filter(|&whole| whole == tiles || drafts == 0 && tiles) {
            let kept = if whole { 3 } else { 0 };
            let mut card = MockCard { drafts, together, mixed, whole, kept, ..MockCard::new(3, 16_384, tiles) };
            let mut lanes = LaneLoop::new(&card);
            let first = [ids(1, 1), ids(700, 2), ids(1500, 3)];
            let asks = first.iter().enumerate().map(|(lane, p)| ask(lane, p, 9 + lane as u64, true)).collect();
            let mut ended = lanes.step(&mut card, asks, &[], Default::default()).unwrap().dones;
            ended.extend(ends(&mut lanes, &mut card, 3 - ended.len()));
            for (lane, report) in &ended {
                told(&card, *lane, &first[*lane], &report.generated_tokens);
            }
            // a follow-up in the lane that keeps most of it, beside another request
            let chat: Vec<i32> = first[2].iter().chain(&ended.iter().find(|e| e.0 == 2).unwrap().1.generated_tokens).copied().chain(ids(300, 4)).collect();
            lanes.step(&mut card, vec![ask(2, &chat, 5, true), admit(0, 40, 5, 9000)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 2).generated_tokens;
            told(&card, 2, &chat, &reply);
            assert_eq!(card.readers.kept > 0, kept > 0, "{} rows kept", card.readers.kept);
            // one that is cancelled has ended for them, and so has every lane once all are cleared
            assert!(card.readers.reading[0]);
            lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
            assert_eq!(card.readers.reading, [false; 3]);
            lanes.step(&mut card, vec![admit(1, 900, 6, 50)], &[], Default::default()).unwrap();
            assert!(tiles || card.readers.reading[1]);
            lanes.clear(&mut card);
            assert_eq!(card.readers.reading, [false; 3]);
        }
    }
}

/// Runs `lanes` until lane `lane` ends; its report. Steps in which a request waits for a file do not
/// count: how many of them fit into that time is up to the machine.
fn finish(lanes: &mut LaneLoop, card: &mut MockCard, lane: usize) -> crate::engine::GenReport {
    let (began, mut steps) = (Instant::now(), 0);
    while steps < 10_000 && began.elapsed() < PATIENCE {
        let r = lanes.step(card, vec![], &[], Default::default()).unwrap();
        if let Some((_, d)) = r.dones.into_iter().find(|d| d.0 == lane) {
            return d;
        }
        steps += usize::from(lanes.waiting.is_empty());
    }
    panic!("lane {lane} does not end");
}

/// The `n` tokens that a card with one lane, which keeps nothing, replies to `prompt`; `apart`: tiles
/// between two kept positions.
fn alone(apart: usize, prompt: &[i32], n: u64) -> Vec<i32> {
    let mut card = MockCard { apart, whole: true, ..MockCard::new(1, 40_960, true) };
    reply_of(&mut LaneLoop::new(&card), &mut card, ask(0, prompt, n, false)).generated_tokens
}

/// The report of the request `ask`, which may end in the call that brings it.
fn reply_of(lanes: &mut LaneLoop, card: &mut MockCard, ask: BatchLaneAdmit) -> crate::engine::GenReport {
    let lane = ask.lane;
    let ended = lanes.step(card, vec![ask], &[], Default::default()).unwrap().dones.into_iter().find(|d| d.0 == lane);
    ended.map_or_else(|| finish(lanes, card, lane), |d| d.1)
}

#[test]
fn lanes_step_apart_while_that_takes_less_time_a_token() {
    let mut pace = LanePace::new(3);
    let apart = |pace: &mut LanePace, lanes: std::ops::Range<usize>| pace.way(lanes, true, false) == Way::Own;
    assert!(apart(&mut pace, 1..2), "a lane alone shares nothing");
    assert!(!apart(&mut pace, 0..2), "the shared step is timed first");
    pace.shared(10.0);
    assert!(apart(&mut pace, 0..2), "then the lanes' own");
    for _ in 0..40 {
        for (lane, ms, n) in [(0, 12.0, 3), (1, 5.0, 1), (2, 8.0, 4)] {
            pace.took(lane, Some(ms), n);
        }
    }
    pace.spent = [0.0; 3];
    assert!(apart(&mut pace, 0..2), "4 + 5 ms against 10");
    assert!(!apart(&mut pace, 0..3), "4 + 5 + 2 ms against 10");
    // the way not taken has its turn, and costs a fiftieth at most
    let mut spent = [0.0; 2];
    for _ in 0..4000 {
        let apart = apart(&mut pace, 0..3);
        spent[usize::from(apart)] += if apart { 25.0 } else { 10.0 };
        if apart {
            for (lane, ms, n) in [(0, 12.0, 3), (1, 5.0, 1), (2, 8.0, 4)] {
                pace.took(lane, Some(ms), n);
            }
        } else {
            pace.shared(10.0);
        }
    }
    let lost = spent[1] * (1.0 - 10.0 / 11.0);
    assert!(lost > 0.0 && lost < 0.025 * (spent[0] + spent[1]), "{spent:?}");
    // where its time has changed, a trial finds it
    let mut n = 0;
    while pace.each[1][0].unwrap() / pace.each[1][1].unwrap() > 2.0 {
        n += 1;
        assert!(n < 1000);
        if apart(&mut pace, 0..3) {
            for (lane, ms, n) in [(0, 12.0, 3), (1, 5.0, 5), (2, 8.0, 4)] {
                pace.took(lane, Some(ms), n);
            }
        } else {
            pace.shared(10.0);
        }
    }
    assert!((0..20).filter(|_| apart(&mut pace, 0..3)).count() > 10, "4 + 2 + 2 ms against 10");
}

/// The first trials of a way that stays slower cost a fiftieth of the time, the later ones an eighth
/// of that; and a shared step that became the faster one is still found.
#[test]
fn a_way_that_stays_slower_is_tried_less_and_less() {
    let mut pace = LanePace::new(2);
    let run = |pace: &mut LanePace, shared: f64, steps: usize| {
        let (mut lost, mut ms, mut last) = (0.0, 0.0, Way::Own);
        for _ in 0..steps {
            last = pace.way(0..2, true, false);
            if last == Way::Own {
                // (4 tokens a lane in 32 ms)
                for lane in [0, 1] {
                    pace.took(lane, Some(16.0), 4);
                }
                ms += 32.0;
            } else {
                pace.shared(shared);
                (lost, ms) = (lost + shared - 8.0, ms + shared);
            }
        }
        (lost / ms, last)
    };
    let (first, _) = run(&mut pace, 16.0, 400);
    let (later, _) = run(&mut pace, 16.0, 20_000);
    assert!(first < 0.03 && later > 0.0 && later < 0.004, "{first} {later}");
    // the longest wait: 8 x 8 steps x 50 x 8 ms = 26 s, and a few trials until the mean follows
    run(&mut pace, 4.0, 6000);
    assert_eq!(run(&mut pace, 4.0, 50).1, Way::Step);
}

/// A trial that finds another time makes the wait right after it the short one, not the one after
/// the next trial.
#[test]
fn a_trial_that_finds_another_time_is_soon_followed_by_the_next() {
    let mut pace = LanePace::new(2);
    // the milliseconds before the next trial, which measures `shared`
    let trial = |pace: &mut LanePace, shared: f64| {
        let mut ms = 0.0;
        while pace.way(0..2, true, false) == Way::Own {
            for lane in [0, 1] {
                pace.took(lane, Some(16.0), 4);
            }
            ms += 32.0;
        }
        pace.shared(shared);
        for _ in 1..LanePace::PLAIN {
            assert_eq!(pace.way(0..2, true, false), Way::Step);
            pace.shared(shared);
        }
        ms
    };
    pace.shared(16.0);
    let waits: Vec<f64> = (0..8).map(|_| trial(&mut pace, 16.0)).collect();
    let first = 8.0 * 50.0 * (16.0 - 8.0);
    assert!(waits[7] > 7.5 * first && waits[7] < 8.5 * first, "{waits:?}");
    // (still the slower way after one trial: its mean has not come down to the new time yet)
    trial(&mut pace, 7.8);
    assert!(pace.step.unwrap() > 10.0);
    assert!(trial(&mut pace, 7.8) < first);
}

/// Two requests whose first drafts are all refused, on a load where lanes gain by drafting: that
/// must not send them to the shared step for seconds.
#[test]
fn the_first_drafts_of_a_request_do_not_decide_its_steps() {
    let mut pace = LanePace::new(2);
    let apart = |pace: &mut LanePace, lanes: std::ops::Range<usize>| pace.way(lanes, true, false) == Way::Own;
    pace.shared(11.8);
    // the first steps of the load are not judged one by one either
    for i in 0..40 {
        assert!(apart(&mut pace, 0..2), "step {i}");
        let n = if i < 2 { 1 } else { 3 + i % 2 };
        for lane in [0, 1] {
            pace.took(lane, Some(11.0), n);
        }
    }
    for _ in 0..3 {
        pace.begins(0, &[7]);
        pace.begins(1, &[7]);
        pace.spent = [0.0; 3]; // no trial of the shared step is due
        for i in 0..40 {
            assert!(apart(&mut pace, 0..2), "step {i}");
            let n = if i < 2 { 1 } else { 3 + i % 2 };
            for lane in [0, 1] {
                pace.took(lane, Some(11.0), n);
            }
        }
    }
    // drafts that go on failing do
    for _ in 0..40 {
        for lane in [0, 1] {
            pace.took(lane, Some(11.0), 1);
        }
    }
    assert!((0..20).filter(|_| apart(&mut pace, 0..2)).count() <= LanePace::TRIAL as usize);
}

/// A request that pins its draft width or names no token of the model ends with the reason before it takes its lane; the other lane
/// and the next request of that lane go on. K=0 is served.
#[test]
fn a_request_that_asks_for_what_no_lane_has_ends_alone() {
    let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
    let mut lanes = LaneLoop::new(&card);
    lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
    let with = |spec_k, force_draft_k| {
        let mut a = admit(1, 2, 2, 4);
        (a.params.spec_k, a.params.force_draft_k) = (spec_k, force_draft_k);
        a
    };
    for (s, f) in [(Some(4), None), (None, Some(4))] {
        let r = lanes.step(&mut card, vec![with(s, f)], &[], Default::default()).unwrap();
        assert!(matches!(&r.refused[..], [(1, why)] if why.contains("pinned draft width")), "{:?}", r.refused);
        assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
    }
    // (so does a prompt with a token the model does not have)
    for id in [-1, i32::MAX] {
        let r = lanes.step(&mut card, vec![ask(1, &[1, id], 4, true)], &[], Default::default()).unwrap();
        assert!(matches!(&r.refused[..], [(1, why)] if why.contains("outside the vocabulary")), "{:?}", r.refused);
        assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
    }
    // (and settings no sampler draws with, which would fail a step of both lanes)
    for (temperature, top_p) in [(0.7, 1.5), (0.7, -0.1), (1e-40, 0.9)] {
        let mut a = admit(1, 2, 2, 4);
        (a.params.temperature, a.params.top_p) = (temperature, top_p);
        let r = lanes.step(&mut card, vec![a], &[], Default::default()).unwrap();
        assert!(matches!(&r.refused[..], [(1, why)] if why.contains("sampler")), "{:?}", r.refused);
        assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
    }
    let r = lanes.step(&mut card, vec![with(Some(0), None)], &[], Default::default()).unwrap();
    assert!(r.refused.is_empty());
    assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens.len(), 4);
}

/// A drafted step of all lanes counts by the tokens the lanes' drafts bring, is tried first where the
/// lanes can take it, and never taken where they cannot.
#[test]
fn a_lane_alone_drafts_in_the_shared_step_where_it_has_no_own() {
    let mut pace = LanePace::new(4);
    assert_eq!(pace.way(2..3, false, false), Way::Step);
    assert_eq!(pace.way(2..3, true, true), Way::Own);
    assert_eq!(pace.way(2..3, false, true), Way::Step, "not timed yet");
    pace.shared(15.0);
    assert_eq!(pace.way(2..3, false, true), Way::Round);
    for _ in 0..40 {
        pace.round(19.0);
        pace.took(2, None, 4);
    }
    assert_eq!(pace.way(2..3, false, true), Way::Round);
    // drafts that are always wrong
    for _ in 0..80 {
        pace.round(19.0);
        pace.took(2, None, 1);
    }
    let ways: Vec<Way> = (0..100).map(|_| pace.way(2..3, false, true)).collect();
    assert!(ways.iter().filter(|&&w| w == Way::Step).count() > 80, "{ways:?}");
    assert_eq!(pace.way(0..0, false, true), Way::Step);
}

/// The first drafted step of a load is a slow one, and one step's drafts say little.
#[test]
fn drafts_are_judged_by_more_than_the_first_step() {
    let mut pace = LanePace::new(2);
    pace.shared(15.0);
    for (i, tokens) in [1, 1, 2, 9, 4, 5, 6, 8].into_iter().enumerate() {
        assert_eq!(pace.way(0..1, false, true), Way::Round, "step {i}");
        pace.round(if i == 0 { 400.0 } else { 22.0 });
        pace.took(0, None, tokens);
    }
    assert_eq!((pace.round, pace.way(0..1, false, true)), (Some(22.0), Way::Round));
    // drafts that never help
    let mut pace = LanePace::new(2);
    pace.shared(15.0);
    (0..8).for_each(|_| {
        pace.round(22.0);
        pace.took(0, None, 1);
    });
    assert_eq!(pace.way(0..1, false, true), Way::Step);
}

/// `chats`, each the tokens of its drafted steps and when it comes, one a lane, over and over: the
/// milliseconds they take, those of the same steps without drafts, and the first steps of the last chat.
fn chats(pace: &mut LanePace, [step, own, round]: [f64; 3], chats: &[(&[usize], usize)], tokens: usize) -> (f64, f64, Vec<Way>) {
    let n = chats.len();
    let (mut at, mut steps, mut ms, mut plain, mut seen) = (vec![0; n], vec![0; n], 0.0, 0.0, vec![]);
    for clock in 0.. {
        chats.iter().enumerate().filter(|(_, c)| c.1 == clock).for_each(|(lane, _)| pace.begins(lane, &[7]));
        let live: Vec<usize> = (0..n).filter(|&lane| chats[lane].1 <= clock && at[lane] < tokens).collect();
        if live.is_empty() && chats.iter().all(|c| c.1 <= clock) {
            break;
        }
        let way = pace.way(live.iter().copied(), live.len() > 1, round > 0.0);
        if live.contains(&(n - 1)) {
            seen.push(way);
        }
        for &lane in &live {
            let got = if way == Way::Step { 1 } else { chats[lane].0[steps[lane] % chats[lane].0.len()] };
            (at[lane], steps[lane], plain) = (at[lane] + got, steps[lane] + usize::from(way != Way::Step), plain + step * got as f64 / live.len().max(1) as f64);
            if way != Way::Step {
                pace.took(lane, (way == Way::Own).then_some(own), got);
            }
        }
        match way {
            _ if live.is_empty() => (),
            Way::Step => (ms += step, pace.shared(step)).1,
            Way::Own => ms += own * live.len() as f64,
            Way::Round => (ms += round, pace.round(round)).1,
        }
    }
    (ms, plain, seen)
}

const POOR: &[usize] = &[1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1];

/// `n` drafted steps of a text whose drafts gain little: 1.27 tokens each, in no order.
fn poor(n: usize) -> Vec<usize> {
    let mut seed = 20_261_224u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        1 + usize::from((seed >> 33) % 100 < 27)
    };
    (0..n).map(|_| next()).collect()
}

const GOOD: &[usize] = &[2, 3, 8, 8, 8, 3, 8, 8, 5, 8, 8, 5, 8, 8, 5];
/// The same behind a draft that is refused.
const LATE: &[usize] = &[1, 2, 3, 8, 8, 8, 3, 8, 8, 5, 8, 8, 5, 8, 8, 5];

/// A request whose drafts are good drafts from its first step on behind any number whose drafts were not:
/// alone in the step of all lanes (13.8 and 30.7 ms, as measured), and on lanes that take turns.
#[test]
fn a_request_finds_out_by_itself_what_its_drafts_bring() {
    for before in [1, 3, 20] {
        let (mut pace, ms) = (LanePace::new(4), [13.8, 0.0, 30.7]);
        (0..before).for_each(|_| drop(chats(&mut pace, ms, &[(POOR, 0)], 300)));
        for _ in 0..3 {
            let (took, plain, ways) = chats(&mut pace, ms, &[(GOOD, 0)], 96);
            assert!(ways.iter().all(|&w| w == Way::Round) && took < 0.4 * plain, "behind {before}: {took} ms of {plain}, {ways:?}");
        }
        let (mut pace, ms) = (LanePace::new(2), [6.9, 11.0, 0.0]);
        (0..before).for_each(|_| drop(chats(&mut pace, ms, &[(POOR, 0), (POOR, 0)], 300)));
        for good in [LATE, GOOD] {
            let (.., ways) = chats(&mut pace, ms, &[(good, 0), (good, 0)], 96);
            assert!(ways.iter().all(|&w| w == Way::Own), "behind {before}, 2 lanes: {ways:?}");
        }
    }
    // behind chats of 96 tokens too; behind a row of very short ones, whose first steps have used up what
    // such steps may lose, a good text may have to wait, the ones after it less and less
    let drafts = poor(1 << 12);
    for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.9, 11.0, 0.0])] {
        for tokens in [32, 96] {
            let (mut steps, mut most) = ([0; 3], [0; 3]);
            for before in 1..=60 {
                let mut pace = LanePace::new(4);
                (0..before).for_each(|i| drop(chats(&mut pace, ms, &vec![(&drafts[i * 61..][..100], 0); lanes], tokens)));
                for i in 0..3 {
                    let n = chats(&mut pace, ms, &vec![(GOOD, 0); lanes], 96).2.len();
                    (steps[i], most[i]) = (steps[i] + n, n.max(most[i]));
                }
            }
            let mean = steps.map(|n| n as f64 / 60.0);
            eprintln!("{lanes} lanes, good texts behind some of {tokens} tokens: {mean:.1?} steps, {most:?} at most");
            let limit = if tokens == 32 { [60.0, 45.0, 30.0] } else { [35.0, 28.0, 28.0] };
            assert!((0..3).all(|i| mean[i] <= limit[i]), "{lanes} lanes, {tokens} tokens: {mean:?} {most:?}");
        }
    }
}

/// Chats whose drafts are worth little take at most 4 % longer than on lanes that never draft, however
/// short, whether they start together or one after the other (the milliseconds of 2, 4 and 8 lanes, as
/// measured); and so do those of a lone user, in a step of its own or in that of four lanes.
// (A load's first chats measure the ways.)
#[test]
fn chats_that_gain_nothing_by_drafts_lose_little_by_them() {
    let drafts = poor(1 << 16);
    let mut worst = 0.0f64;
    for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.9, 11.0, 0.0]), (4, [8.9, 11.0, 0.0]), (8, [13.8, 11.0, 0.0])] {
        for tokens in [32, 96, 200, 400] {
            for apart in [0, 1, 2, 5, 37].into_iter().take(if lanes == 1 { 1 } else { 5 }) {
                let mut pace = LanePace::new(lanes);
                let mut at = 0;
                let mut run = |chats_of: usize| {
                    let (mut took, mut plain) = (0.0, 0.0);
                    for _ in 0..chats_of {
                        let of: Vec<(&[usize], usize)> = (0..lanes).map(|lane| (&drafts[at + lane * 61..][..401], lane * apart)).collect();
                        at = (at + 509) % 60_000;
                        let (a, b, _) = chats(&mut pace, ms, &of, tokens);
                        (took, plain) = (took + a, plain + b);
                    }
                    took / plain - 1.0
                };
                run(1 + 400 / tokens);
                let lost = run(4800 / tokens);
                worst = worst.max(lost);
                eprintln!("{lanes} lanes, {ms:?} ms, {tokens} tokens, {apart} steps apart: {:+.2} %", lost * 100.0);
            }
        }
    }
    assert!(worst < 0.04, "{worst}");
}

/// A burst of chats of 96 tokens behind longer ones, where all that the first steps may lose at once is
/// still there, stays within that too.
#[test]
fn a_burst_of_short_chats_loses_little_by_drafts() {
    let drafts = poor(1 << 16);
    for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.95, 11.0, 0.0]), (4, [8.9, 11.0, 0.0]), (8, [13.8, 11.0, 0.0])] {
        let (mut took, mut plain) = (0.0, 0.0);
        for start in 0..40 {
            let mut pace = LanePace::new(lanes);
            for i in 0..14 {
                let of: Vec<(&[usize], usize)> = (0..lanes).map(|lane| (&drafts[start * 1511 + i * 97 + lane * 61..][..401], 0)).collect();
                let (a, b, _) = chats(&mut pace, ms, &of, if i < 2 { 400 } else { 96 });
                if i >= 2 {
                    (took, plain) = (took + a, plain + b);
                }
            }
        }
        let lost = took / plain - 1.0;
        eprintln!("{lanes} lanes, {ms:?} ms, 12 chats of 96 tokens: {:+.2} %", lost * 100.0);
        assert!(lost < 0.04, "{lanes} lanes, {ms:?}: {lost}");
    }
}

/// Requests of about a second, one after the other, whose drafts are refused at first and good from then on. None
/// is long enough for a trial of its own, but one comes before long, also where all first steps are refused.
/// Where four are and drafts pay, most of the later requests draft. (With more they mostly do not.)
#[test]
fn short_requests_get_a_second_try() {
    let drafts = poor(1 << 14);
    for (lanes, ms, pays) in [(1, [13.8, 0.0, 30.7], true), (2, [6.95, 11.0, 0.0], true), (4, [8.9, 11.0, 0.0], false), (8, [13.8, 11.0, 0.0], false)] {
        for refused in [4, LanePace::FIRST as usize] {
            let late = [vec![1; refused], vec![8; 60]].concat();
            let (tokens, mut share) = ((1000.0 / ms[0]) as usize, 0.0);
            for before in [0, 5, 40] {
                let mut pace = LanePace::new(lanes);
                (0..before).for_each(|i| drop(chats(&mut pace, ms, &vec![(&drafts[i * 61..][..401], 0); lanes], tokens)));
                let ran: Vec<_> = (0..120).map(|_| chats(&mut pace, ms, &vec![(&late[..], 0); lanes], tokens)).collect();
                let tried = ran.iter().position(|(.., ways)| ways[LanePace::FIRST as usize..].iter().any(|&w| w != Way::Step));
                let last = ran[100..].iter().map(|(took, plain, _)| took / plain).sum::<f64>() / 20.0;
                eprintln!("{lanes} lanes, {ms:?} ms, {refused} refused, behind {before}: tried again in request {tried:?}, the last ones take {last:.2}");
                assert!(tried.is_some_and(|n| n < 100), "{lanes} lanes behind {before}: {tried:?}");
                share += last / 3.0;
            }
            assert!(share < if pays && refused == 4 { 0.6 } else { 1.05 }, "{lanes} lanes, {refused} refused: {share}");
        }
    }
}

/// `chats` on an engine that times the steps of a lane alone apart (the milliseconds of each way as measured with
/// four users and with one): what they take, what they would take without drafts, and the ways of the last one.
fn chats_apart(pace: &mut [LanePace; 2], chats: &[(&[usize], usize)], tokens: usize) -> (f64, f64, Vec<Way>) {
    const SHARED: [f64; 2] = [9.6, 11.0];
    const ALONE: [f64; 2] = [5.94, 11.05];
    let (mut at, mut steps, mut ms, mut plain, mut seen) = (vec![0; chats.len()], vec![0; chats.len()], 0.0, 0.0, vec![]);
    for clock in 0.. {
        chats.iter().enumerate().filter(|(_, c)| c.1 == clock).for_each(|(lane, _)| pace.iter_mut().for_each(|p| p.begins(lane, &[7])));
        let live: Vec<usize> = (0..chats.len()).filter(|&lane| chats[lane].1 <= clock && at[lane] < tokens).collect();
        if live.is_empty() && chats.iter().all(|c| c.1 <= clock) {
            break;
        }
        if live.is_empty() {
            continue;
        }
        let alone = live.len() == 1;
        LanePace::share(pace);
        let (of, step) = (usize::from(alone), if alone { ALONE[0] } else { SHARED[0] });
        let way = pace[of].way(live.iter().copied(), !alone, alone);
        if live.contains(&(chats.len() - 1)) {
            seen.push(way);
        }
        for &lane in &live {
            let got = if way == Way::Step { 1 } else { chats[lane].0[steps[lane] % chats[lane].0.len()] };
            (at[lane], steps[lane], plain) = (at[lane] + got, steps[lane] + usize::from(way != Way::Step), plain + step * got as f64 / live.len() as f64);
            if way != Way::Step {
                pace[of].took(lane, (way == Way::Own).then_some(SHARED[1]), got);
                pace[1 - of].took(lane, None, got);
            }
        }
        match way {
            Way::Step => (ms += step, pace[of].shared(step)).1,
            Way::Own => ms += SHARED[1] * live.len() as f64,
            Way::Round => (ms += ALONE[1], pace[of].round(ALONE[1])).1,
        }
    }
    (ms, plain, seen)
}

/// Rounds of four chats that start a few steps after each other, as those of several users do, leave a lone user
/// behind them the first drafts: the first of each round runs alone for a moment and looks at its own there.
#[test]
fn a_lone_text_drafts_behind_rounds_of_chats_that_start_apart() {
    let drafts = poor(1 << 16);
    for (tokens, most) in [(96, 17.0), (32, 30.0)] {
        for apart in [0, 1, 2, 3, 5] {
            let (mut steps, mut longest, mut took, mut plain) = (0, 0, 0.0, 0.0);
            for seed in 0..60 {
                let mut pace = LanePace::pair(4);
                for i in 0..14 {
                    let at = (seed * 7919 + i * 509) % 60_000;
                    let of: Vec<(&[usize], usize)> = (0..4).map(|lane| (&drafts[at + lane * 61..][..401], lane * apart)).collect();
                    let (a, b, _) = chats_apart(&mut pace, &of, if i < 2 { 400 } else { tokens });
                    (took, plain) = (took + a, plain + b);
                }
                let n = chats_apart(&mut pace, &[(GOOD, 0)], 96).2.len();
                (steps, longest) = (steps + n, n.max(longest));
            }
            let (mean, lost) = (steps as f64 / 60.0, took / plain - 1.0);
            eprintln!("4 chats of {tokens} tokens {apart} steps apart: a good text behind 12 rounds takes {mean:.1} steps, {longest} at most; they and two long rounds {:+.2} %", lost * 100.0);
            assert!(mean <= most && lost < 0.05, "{tokens} tokens, {apart} apart: {mean} steps, {lost}");
        }
    }
    // (and for long)
    for (tokens, apart) in [(96, 0), (96, 2), (96, 5), (32, 2), (32, 5), (400, 3)] {
        let (mut pace, mut took, mut plain) = (LanePace::pair(4), 0.0, 0.0);
        for i in 0..400 {
            let of: Vec<(&[usize], usize)> = (0..4).map(|lane| (&drafts[i * 509 % 60_000 + lane * 61..][..401], lane * apart)).collect();
            let (a, b, _) = chats_apart(&mut pace, &of, tokens);
            (took, plain) = if i > 3 { (took + a, plain + b) } else { (0.0, 0.0) };
        }
        let lost = took / plain - 1.0;
        eprintln!("4 chats of {tokens} tokens {apart} steps apart, for long: {:+.2} %", lost * 100.0);
        assert!(lost < 0.04, "{tokens} tokens, {apart} apart: {lost}");
    }
}

/// A text whose first five drafts are refused and whose later ones bring 24 tokens in 19 steps, alone on four
/// lanes (the milliseconds of a step and what each way takes for a token are measured): behind requests whose
/// drafts gain little it goes on drafting. (Behind nothing but very short ones, whose first steps have used up
/// what such steps may lose, it may have to go without, and then loses little.)
#[test]
fn a_text_whose_first_five_drafts_are_refused_goes_on_drafting() {
    const STORY: &[usize] = &[1, 1, 1, 1, 1, 4, 5, 1, 2, 3, 1, 2, 4, 1, 1, 2, 3, 1, 2, 1, 3, 2, 1, 4];
    let (ms, drafts) = ([17.5, 0.0, 27.0], poor(1 << 14));
    for tokens in [48, 96, 300] {
        let (mut kept, mut share) = (0, 0.0);
        for before in 1..=60 {
            let mut pace = LanePace::new(4);
            (0..before).for_each(|i| drop(chats(&mut pace, ms, &[(&drafts[i * 61..][..401], 0)], tokens)));
            let (took, plain, ways) = chats(&mut pace, ms, &[(STORY, 0)], 48);
            (kept, share) = (kept + usize::from(ways.iter().all(|&w| w == Way::Round)), share + took / plain / 60.0);
        }
        eprintln!("story behind some of {tokens} tokens: {kept} of 60 draft to their end, {share:.2} of the time without drafts");
        let limit = if tokens == 48 { (0, 1.06) } else { (55, 0.8) };
        assert!(kept >= limit.0 && share <= limit.1, "behind {tokens} tokens: {kept}, {share}");
    }
}

/// Drafts that are always refused stop behind the first steps of their request, be it the first of its
/// load or behind some whose drafts were good, and long texts lose next to nothing by them.
#[test]
fn drafts_that_never_pay_stop() {
    for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [17.5, 0.0, 27.0]), (2, [6.95, 11.0, 0.0]), (4, [8.9, 11.0, 0.0])] {
        for good in [0, 10] {
            let mut pace = LanePace::new(lanes);
            (0..good).for_each(|_| drop(chats(&mut pace, ms, &vec![(GOOD, 0); lanes], 300)));
            let (took, plain, ways) = chats(&mut pace, ms, &vec![(&[1][..], 0); lanes], 2000);
            let first = ways.iter().skip_while(|&&w| w == Way::Step).take_while(|&&w| w != Way::Step).count();
            eprintln!("{lanes} lanes, {ms:?} ms, never pay behind {good} good: {first} drafted steps at first, {:+.2} %", (took / plain - 1.0) * 100.0);
            assert!(first <= 3 * LanePace::TRIAL as usize && took < 1.04 * plain, "{lanes} lanes behind {good}: {first}, {took} of {plain}");
        }
    }
}

/// Good drafts are left for three steps at a time to look at those without.
#[test]
fn a_trial_without_drafts_is_short() {
    let mut pace = LanePace::new(1);
    let (.., ways) = chats(&mut pace, [5.94, 0.0, 11.05], &[(GOOD, 0)], 30_000);
    let trials: Vec<usize> = ways[1..].chunk_by(|a, b| a == b).filter(|w| w[0] == Way::Step).map(<[Way]>::len).collect();
    assert!(trials.len() > 2 && trials.iter().all(|&n| n == LanePace::PLAIN as usize), "{trials:?}");
}

#[test]
fn lanes_verify_together_while_that_takes_less_time_a_token() {
    let mut pace = LanePace::new(4);
    assert_eq!(pace.way(0..4, false, true), Way::Step);
    pace.shared(12.0);
    assert_eq!(pace.way(0..4, false, true), Way::Round, "not timed yet");
    for _ in 0..8 {
        assert_eq!(pace.way(0..4, true, true), Way::Own);
        pace.took(0, Some(11.0), 3);
    }
    assert_eq!(pace.way(0..4, true, true), Way::Round);
    // the steps of each way, and the share of their time the fastest way would not have needed
    let run = |pace: &mut LanePace, round: f64, tokens: usize, best: f64| {
        let (mut took, mut ms, mut made) = ([0; 3], 0.0, 0);
        for _ in 0..4000 {
            let way = pace.way(0..4, true, true);
            took[way as usize] += 1;
            let (time, n) = match way {
                Way::Step => (12.0, 1),
                Way::Own => (44.0, tokens),
                Way::Round => (round, tokens),
            };
            (ms, made) = (ms + time, made + n);
            match way {
                Way::Step => pace.shared(12.0),
                Way::Own => (0..4).for_each(|lane| pace.took(lane, Some(11.0), tokens)),
                Way::Round => {
                    pace.round(round);
                    (0..4).for_each(|lane| pace.took(lane, None, tokens));
                }
            }
        }
        assert!(took.iter().all(|&n| n > 0), "a way never tried again: {took:?}");
        (took, 1.0 - made as f64 * best / ms)
    };
    // a token of every lane: 12 ms, 44 / 3, or 20 / 3
    let ([.., round], lost) = run(&mut pace, 20.0, 3, 20.0 / 3.0);
    assert!(round > 3600 && lost < 0.05, "{round} {lost}");
    // drafts that fail: 12 ms against 44 and 20
    let ([step, ..], lost) = run(&mut pace, 20.0, 1, 12.0);
    assert!(step > 3500 && lost < 0.06, "{step} {lost}");
    // a step together that is slower than its lanes one by one: 12 ms, 44 / 4, or 60 / 4
    let (took, lost) = run(&mut pace, 60.0, 4, 11.0);
    assert!(lost < 0.06, "{took:?} {lost}");
}

/// Lanes that draft write what a step of a row a lane writes, whatever their drafts, one or many
/// at a time, up to a length, an end token or the end of the context.
#[test]
fn drafting_lanes_reply_as_lanes_without_drafts() {
    let prompts = || batch_of(&[(700, 1, 90), (40, 2, 300), (1300, 3, 1), (513, 4, 2), (4000, 5, 500), (90, 6, 64)]);
    let card = |lanes, drafts| MockCard { whole: true, drafts, ..MockCard::new(lanes, 4096, true) };
    let want = replies(&mut card(1, 0), prompts());
    assert!(want.iter().any(|r| r.1.len() == 97), "one reply ends with the context");
    for (lanes, drafts, together, mixed) in
        [(1, 7, 1, 0), (2, 1, 1, 0), (2, 3, 2, 0), (3, 7, 1, 0), (3, 3, 2, 0), (4, 3, 4, 0), (3, 3, 1, 1), (2, 7, 1, 4), (4, 3, 2, 3)]
    {
        let mut card = MockCard { together, mixed, ..card(lanes, drafts) };
        let mut got = replies(&mut card, prompts());
        got.sort();
        assert_eq!(got, want, "{lanes} lanes, {drafts} drafts, {together} together, a shared step after {mixed}");
    }
    // what a report says of the drafts, and a request without any beside one that has them
    let mut card = card(2, 3);
    let mut lanes = LaneLoop::new(&card);
    let mut plain = admit(1, 40, 2, 60);
    plain.params.spec_k = Some(0);
    let r = lanes.step(&mut card, vec![admit(0, 40, 2, 60), plain], &[], Default::default()).unwrap();
    assert!(r.drafted.is_empty() && r.dones.is_empty());
    let (mut reports, mut drafted) = (Vec::new(), [0; 2]);
    while reports.len() < 2 {
        let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        r.drafted.iter().for_each(|&(lane, n)| drafted[lane] += n);
        reports.extend(r.dones);
    }
    reports.sort_by_key(|r| r.0);
    let [(_, a), (_, b)] = &reports[..] else { panic!("two reports") };
    assert_eq!(a.generated_tokens, b.generated_tokens);
    assert_eq!((b.drafted, b.launches as usize, drafted), (0, b.generated_tokens.len() - 1, [a.drafted, 0]));
    assert_eq!(a.launches + a.draft_accepted + 1, a.generated_tokens.len() as u64);
    assert!(a.draft_accepted > 0 && a.draft_accepted < a.drafted && a.accept_per_pos.len() == 3);
    assert_eq!(lanes.busy(), 0);
}

/// The same on a card with scores, where it chooses the largest and where the request draws from them: a row
/// has one choice and one set of scores, whether a step of one row reads it or one with drafts.
#[test]
fn drafting_lanes_choose_from_scores_as_lanes_without_drafts() {
    for temperature in [0.0, 0.8] {
        let run = |drafts, together| {
            let mut card = MockCard { whole: true, scores: 5_120, varied: true, drafts, together, ..MockCard::new(2, 4096, true) };
            let asks = [(40, 2), (700, 1)].into_iter().enumerate().map(|(lane, (len, salt))| {
                let mut a = admit(lane, len, salt, 60);
                (a.params.temperature, a.params.top_p, a.params.seed, a.params.stop_on_eos) = (temperature, 0.95, 7, false);
                a
            });
            let mut lanes = LaneLoop::new(&card);
            let first = lanes.step(&mut card, asks.collect(), &[], Default::default()).unwrap();
            assert!(first.dones.is_empty());
            let ended = ends(&mut lanes, &mut card, 2);
            let accepted: u64 = ended.iter().map(|e| e.1.draft_accepted).sum();
            (ended.into_iter().map(|e| e.1.generated_tokens).collect::<Vec<_>>(), accepted)
        };
        let (want, none) = run(0, 0);
        assert!(none == 0 && want.iter().all(|reply| reply.len() == 60));
        for (drafts, together) in [(1, 1), (3, 1), (3, 2), (7, 2)] {
            let (got, accepted) = run(drafts, together);
            assert_eq!(got, want, "{drafts} drafts, {together} together, temperature {temperature}");
            assert!(temperature > 0.0 || accepted > 0, "drafts are used");
        }
    }
}

/// Each lane takes the number of drafts its own request names, whatever the step verifies and whatever the
/// lanes beside it name, and its reply is the one without drafts.
#[test]
fn lanes_of_one_step_take_each_its_own_number_of_drafts() {
    use crate::engine::shared::spec::DraftTokens::{Auto, Fixed, Off, UpTo};
    for (wide, together, mixed) in [(7, 1, 0), (3, 2, 0), (7, 4, 0), (3, 2, 3), (15, 4, 0)] {
        for wishes in [[Fixed(1), Fixed(2), Fixed(3), Auto], [Off, UpTo(1), Fixed(3), UpTo(3)], [Fixed(2); 4], [Fixed(3), Off, Auto, Fixed(1)]] {
            let mut card = MockCard { whole: true, drafts: wide, together, mixed, ..MockCard::new(4, 4096, true) };
            let mut lanes = LaneLoop::new(&card);
            let asks = (0..4).map(|i| {
                let mut a = admit(i, 40 + 600 * i, 2 + i as u32, 60);
                a.params.draft_tokens = wishes[i];
                a
            });
            let want: Vec<_> = asks.clone().map(|a| alone(1, &a.prompt, 60)).collect();
            let mut reports = lanes.step(&mut card, asks.collect(), &[], Default::default()).unwrap().dones;
            while reports.len() < 4 {
                reports.extend(lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones);
            }
            reports.sort_by_key(|r| r.0);
            for ((i, r), want) in reports.iter().zip(&want) {
                assert_eq!(r.generated_tokens, *want, "{} of {wide} drafts, lane {i} of {wishes:?}", wishes[*i as usize]);
                let most = wishes[*i as usize].most() as u64;
                assert!(r.draft_accepted <= r.launches.saturating_mul(most) && r.drafted <= r.launches.saturating_mul(most), "lane {i} of {wishes:?}");
                assert!(r.accept_per_pos.len() <= wishes[*i as usize].most());
                if matches!(wishes[*i as usize], Fixed(_)) && mixed == 0 {
                    assert!(r.draft_accepted > 0, "lane {i} of {wishes:?} never drafted");
                }
            }
        }
    }
}

/// The same end ID in two requests sharing a step only stops the one that opted in.
#[test]
fn ignore_eos_is_per_lane_even_inside_a_verified_block() {
    let prompt = admit(0, 41, 2, 24).prompt;
    let want = alone(1, &prompt, 24);
    for end in [0, 2] {
        let stop = want[end];
        let first = want.iter().position(|&t| t == stop).unwrap();
        for drafts in [0, 3] {
            let mut card = MockCard { drafts, whole: true, together: 2, ..MockCard::new(2, 4096, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.eos_ids = vec![stop as u32];
            let mut long = ask(0, &prompt, 24, false);
            long.params.stop_on_eos = false;
            let short = ask(1, &prompt, 24, false);
            let mut reports = lanes.step(&mut card, vec![long, short], &[], Default::default()).unwrap().dones;
            for _ in 0..64 {
                if reports.len() == 2 {
                    break;
                }
                reports.extend(lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones);
            }
            reports.sort_by_key(|r| r.0);
            let [(0, a), (1, b)] = &reports[..] else { panic!("two completed lanes") };
            assert_eq!(a.generated_tokens, want);
            assert_eq!(b.generated_tokens, want[..=first]);
            assert!(!a.stopped_by_eos && b.stopped_by_eos);
            assert_eq!(a.draft_accepted > 0, drafts > 0);
        }
    }
}

/// A step's drafts are shown once to a request that asks: when the engine says so, or else behind the
/// step. An engine that has none yet keeps the loop from showing what the step read instead.
#[test]
fn a_request_that_asks_is_shown_the_drafts_of_a_step_once() {
    let asking = GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| ())), ..Default::default() };
    let quiet = GenParams::default();
    let mut shown = Vec::new();
    let mut show = |lane: usize, drafts: &[i32]| {
        shown.push((lane, drafts.to_vec()));
        Ok(())
    };
    let previews = Previews::to(&mut show);
    let say = |lane, params, input: &[i32]| Ask { lane, last: 5, pos: 9, left: 9, params, previews: &previews }.preview(input).unwrap();
    say(0, &asking, &[5, 6, 7]);
    say(2, &asking, &[]);
    for (lane, params) in [(0, &asking), (1, &quiet), (2, &asking), (63, &asking)] {
        say(lane, params, &[5, 8]);
    }
    say(4, &asking, &[5]);
    assert_eq!(shown, [(0, vec![6, 7]), (63, vec![8])]);
}

/// The parent has the drafts of every step of a lane that asked before the step's result, and they are
/// those the step verified.
#[test]
fn a_lane_that_asks_sends_its_parent_the_drafts_of_every_step() {
    use crate::engine::{direct_batch_pick::LANE_DRAFTS, direct_wire::Link};
    let (parent, child) = std::os::unix::net::UnixStream::pair().unwrap();
    let (mut parent, mut child) = (Link::new(parent).unwrap(), Link::new(child).unwrap());
    let mut card = MockCard { whole: true, drafts: 3, together: 2, ..MockCard::new(2, 4096, true) };
    let mut lanes = LaneLoop::new(&card);
    let mut asking = admit(1, 40, 2, 60);
    asking.params.ghost = Some(crate::ghost::GhostTap::new(|_| ()));
    lanes.step(&mut card, vec![admit(0, 40, 2, 60), asking], &[], Default::default()).unwrap();
    let (mut done, mut right) = (false, 0);
    while !done {
        let r = lanes.step(&mut card, vec![], &[], HostRows { link: Some(&mut child), ..HostRows::default() }).unwrap();
        let tokens: Vec<i32> = r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1).collect();
        if let Some(&(_, n)) = r.drafted.iter().find(|&&(lane, n)| lane == 1 && n > 0) {
            assert_eq!((parent.code().unwrap(), parent.recv_u64().unwrap()), (LANE_DRAFTS, 1));
            let drafts = parent.recv_drafts().unwrap();
            assert_eq!(drafts.len() as u64, n);
            assert_eq!(drafts[..tokens.len() - 1], tokens[..tokens.len() - 1]);
            right += tokens.len() - 1;
        }
        done = r.dones.iter().any(|d| d.0 == 1);
    }
    assert!(right > 0);
    child.tag(77).and_then(|()| child.flush()).unwrap();
    assert_eq!(parent.code().unwrap(), 77, "nothing of the lane that did not ask");
}

fn ask(lane: usize, prompt: &[i32], max_new: u64, cache_prompt: bool) -> BatchLaneAdmit {
    BatchLaneAdmit { lane, prompt: prompt.to_vec(), params: GenParams { max_new, stop_on_eos: true, cache_prompt, ..Default::default() } }
}

/// Lanes whose engine lists the best scores of their rows reply as lanes that read whole rows.
#[test]
fn lanes_take_the_tokens_of_whole_rows_from_lists() {
    // greedy, two samplers a list serves, and one whose top-k is wider than a list
    let settings = [(0.0, 0), (1.0, 64), (0.8, 20), (1.0, 300)];
    let run = |lists| {
        let mut card = MockCard { scores: 3_000, varied: true, lists, ..MockCard::new(settings.len(), 4096, false) };
        let mut lanes = LaneLoop::new(&card);
        let asks = settings.iter().enumerate().map(|(lane, &(temperature, top_k))| {
            let mut ask = admit(lane, 5 + lane, lane as u32, 60);
            ask.params = GenParams { temperature, top_k, top_p: 0.95, seed: 7, stop_on_eos: false, ..ask.params };
            ask
        });
        let first = lanes.step(&mut card, asks.collect(), &[], Default::default()).unwrap();
        assert!(first.dones.is_empty());
        let mut ended = ends(&mut lanes, &mut card, settings.len());
        ended.sort_by_key(|e| e.0);
        ended.into_iter().map(|(_, r)| (r.generated_tokens, r.shortlist_rows, r.full_rows)).collect::<Vec<_>>()
    };
    let (whole, listed) = (run(false), run(true));
    for (lane, (a, b)) in whole.iter().zip(&listed).enumerate() {
        assert_eq!((a.0.len(), &a.0), (60, &b.0), "lane {lane}");
        assert_eq!((a.1, a.2), (0, if lane == 0 { 0 } else { 60 }), "lane {lane}");
        assert_eq!(b.1 + b.2, 60, "lane {lane}");
    }
    assert!(listed[..3].iter().all(|r| r.1 > 30) && listed[0].2 > 0, "{listed:?}");
    assert_eq!(listed[3].1, 0);
}

/// A follow-up reads only what is new, in its own lane or another one, and replies as a request
/// that reads everything.
#[test]
fn a_follow_up_goes_on_from_the_rows_a_lane_keeps() {
    let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(3, 40_960, true) };
    let mut lanes = LaneLoop::new(&card);
    let cold = |prompt: &[i32], n| alone(1, prompt, n);
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    // Lane 2 decodes all along, so every idle lane's parked rows are written over and over.
    lanes.step(&mut card, vec![ask(2, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
    let first = ids(20_000, 1);
    lanes.step(&mut card, vec![ask(0, &first, 40, true)], &[], Default::default()).unwrap();
    let reply = finish(&mut lanes, &mut card, 0);
    assert_eq!((reply.reused_tokens, &reply.generated_tokens), (0, &cold(&first, 40)));
    let mut second = first.clone();
    second.extend(&reply.generated_tokens);
    second.extend(ids(300, 2));
    // The rows up to the last kept position of the first prompt: 39 tiles of 512.
    let tiles = card.tiles_of[0];
    lanes.step(&mut card, vec![ask(0, &second, 30, true)], &[], Default::default()).unwrap();
    let reply = finish(&mut lanes, &mut card, 0);
    assert_eq!((reply.reused_tokens, reply.prefix_common), (39 * 512, first.len() as u64));
    assert_eq!((card.tiles_of[0] - tiles, &reply.generated_tokens), (1, &cold(&second, 30)));
    // The third turn starts while the second's lane is taken: another lane takes its rows.
    let mut third = second.clone();
    third.extend(ids(700, 3));
    lanes.step(&mut card, vec![ask(0, &second, 5000, true), ask(1, &third, 20, true)], &[], Default::default()).unwrap();
    let reply = finish(&mut lanes, &mut card, 1);
    assert_eq!(reply.generated_tokens, cold(&third, 20));
    assert_eq!(card.resumed.iter().filter(|r| r.0 == 1).map(|r| (r.1, r.2)).collect::<Vec<_>>(), [(0, 39 * 512)]);
    assert_eq!(reply.reused_tokens, 39 * 512);
    // It is that lane's own from then on, and one that may not reuse reads everything.
    for (wanted, rows) in [(true, 41 * 512), (false, 0), (true, 41 * 512)] {
        let mut next = third.clone();
        next.extend(ids(30, 4));
        lanes.step(&mut card, vec![ask(1, &next, 3, wanted)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, cold(&next, 3)));
    }
    let stats = lanes.prefix_stats().unwrap();
    assert_eq!((stats.slots, stats.requests, stats.hits, stats.last_reused_rows), (9, 8, 5, 41 * 512));
    // The session ends: idle lanes keep their rows for the next one.
    lanes.clear(&mut card);
    lanes.step(&mut card, vec![ask(1, &third, 3, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 1).reused_tokens, 41 * 512);
}

/// Every tile of a prompt tells the rows its lane has and how many of them an earlier request left,
/// also beside a lane that writes: they only rise, to the last row a tile reads.
#[test]
fn a_step_tells_how_far_a_prompt_is_read() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for whole in [true, false] {
        let mut card = MockCard { kept: 3, whole, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![ask(1, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
        let first = ids(20_000, 1);
        let second = [&first[..], &ids(3_000, 2)].concat();
        for (prompt, reused) in [(&first, 0), (&second, 39 * 512)] {
            let (mut read, mut admits) = (vec![], vec![ask(0, prompt, 3, true)]);
            let done = loop {
                let r = lanes.step(&mut card, std::mem::take(&mut admits), &[], Default::default()).unwrap();
                read.extend(r.read.filter(|r| r.0 == 0).map(|r| r.1));
                if let Some((_, done)) = r.dones.into_iter().find(|d| d.0 == 0) {
                    break done;
                }
            };
            assert_eq!(done.reused_tokens, reused);
            assert!(read.len() > 1 && read.iter().all(|r| r[1] == reused && r[0] > reused), "{read:?}");
            assert!(read.is_sorted_by(|a, b| a[0] < b[0]), "{read:?}");
            assert_eq!(read.last().unwrap()[0], card.tiled_rows(prompt.len()) as u64);
        }
    }
}

/// A request that ends before its prompt begins reports no reuse, and one that a step reads reports
/// its own: neither shows the numbers of its lane's request before it.
#[test]
fn a_request_that_never_began_reports_no_reuse() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
    let hosts = card.hosts(4 << 30);
    card.pace = Duration::from_millis(2);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);
    let own = |lanes: &LaneLoop| {
        let s = lanes.prefix_stats_of(1).unwrap();
        [s.last_prompt_rows, s.last_reused_rows, s.last_lcp, s.host.unwrap().get().1.last.restore_rows]
    };
    let (chat, other) = (ids(9_000, 1), ids(12_000, 2));
    for never_began in [true, false] {
        // The lane's request before it: a chat that comes back from host memory.
        for prompt in [&chat, &other, &chat] {
            lanes.step(&mut card, vec![ask(1, prompt, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
            lanes.idle(&mut card, &mut || false).unwrap();
        }
        assert!(own(&lanes).iter().all(|&n| n > 0), "{:?}", own(&lanes));
        if never_began {
            // (lane 0 has fewer tiles to read, so the first turn)
            lanes.step(&mut card, vec![ask(0, &ids(3_000, 3), 2, true), ask(1, &ids(12_000, 4), 2, true)], &[], Default::default()).unwrap();
            let ended = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
            assert!(ended.dones.iter().any(|d| d.0 == 1 && d.1.stopped_by_cancel));
            assert_eq!(own(&lanes), [0; 4]);
            finish(&mut lanes, &mut card, 0);
        } else {
            let ended = lanes.step(&mut card, vec![ask(1, &chat[..1], 1, true)], &[], Default::default()).unwrap();
            assert!(ended.dones.iter().any(|d| d.0 == 1 && d.1.generated_tokens.len() == 1));
            assert_eq!(own(&lanes), [1, 0, 1, 0]);
        }
    }
}

/// Chats that the lanes no longer hold come back from host memory, into whichever lane the next
/// turn runs in, and reply as one that reads everything; several lanes at once, with cancels.
#[test]
fn chats_the_lanes_have_lost_come_back_into_any_lane() {
    const LANES: usize = 3;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(LANES, 40_960, true) };
    let hosts = card.hosts(4 << 30);
    card.pace = Duration::from_millis(2);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);
    let cold = |prompt: &[i32], n| alone(1, prompt, n);
    let mut chats: Vec<Vec<i32>> = (0..6).map(|c| ids(9_000 + 1_700 * c, c as u32 + 1)).collect();
    let restores = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0.restores;
    // Each chat once, two lanes' worth of others between its turns: all of them are saved.
    for c in 0..6 {
        lanes.step(&mut card, vec![ask(c % LANES, &chats[c], 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, c % LANES).reused_tokens, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
    }
    assert_eq!(restores(&lanes), 0);
    // Three lost chats at once, each in another lane than before.
    let next = |chat: &[i32], salt| [chat, &ids(300, salt)].concat();
    let turn: Vec<_> = (0..3).map(|c| next(&chats[c], 40 + c as u32)).collect();
    lanes.step(&mut card, (0..3).map(|c| ask((c + 1) % LANES, &turn[c], 5, true)).collect(), &[], Default::default()).unwrap();
    let mut replies = vec![None; LANES];
    while replies.iter().any(Option::is_none) {
        for (lane, reply) in lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones {
            replies[lane] = Some(reply);
        }
    }
    for c in 0..3 {
        let r = replies[(c + 1) % LANES].as_ref().unwrap();
        assert_eq!((r.reused_tokens, &r.generated_tokens), ((chats[c].len() as u64 - 1) / 512 * 512, &cold(&turn[c], 5)), "chat {c}");
        chats[c] = turn[c].clone();
    }
    assert_eq!(restores(&lanes), 3);
    // Turns, cancels and pauses in any order, and saves in slices of three tiles.
    lanes.slice = 3 * 512 * 4;
    let mut dice = 7u64;
    let mut roll = |n: u64| {
        dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        (dice >> 33) % n
    };
    let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
    let (mut finished, mut reused, mut salt) = (0, 0, 100);
    while finished < 60 {
        let mut admits = Vec::new();
        let mut cancels = Vec::new();
        for lane in 0..LANES {
            match &running[lane] {
                None if roll(6) == 0 => {
                    let c = roll(6) as usize;
                    if running.iter().flatten().any(|r| r.0 == c) {
                        continue;
                    }
                    salt += 1;
                    // (one turn in three takes back a part of the chat)
                    let keep = if roll(3) == 0 { chats[c].len().saturating_sub(roll(3_000) as usize).max(1) } else { chats[c].len() };
                    let mut prompt = next(&chats[c][..keep], salt);
                    prompt.truncate(30_000);
                    admits.push(ask(lane, &prompt, 1 + roll(12), true));
                    running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                }
                Some(_) if roll(40) == 0 => cancels.push(lane),
                _ => {}
            }
        }
        for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
            let (c, prompt, n) = running[lane].take().unwrap();
            if !reply.stopped_by_cancel {
                assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies");
                chats[c] = prompt;
                finished += 1;
                reused += u64::from(reply.reused_tokens > 0);
            }
        }
        if running.iter().all(Option::is_none) {
            let mut polls = roll(400);
            lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
        }
    }
    let came_back = restores(&lanes);
    assert!(reused > 40 && came_back > 8, "{reused} of 60 went on, {came_back} from host memory");
}

/// While a saved chat comes back into a lane in slices, the steps of other lanes write a row of that
/// lane behind the slices: it is none that the chat before counts as its own if the request is
/// cancelled and that chat goes on.
#[test]
fn a_restore_that_is_cancelled_spoils_no_other_chat() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32]| alone(1, prompt, 3);
    // (the two chats start with the same rows: none, or up to the last ones of a tile)
    for (shared, drafts, slices) in [(0, 0, 1), (0, 0, 4), (4_000, 0, 1), (4_094, 7, 1), (0, 7, 2)] {
        let start = ids(shared, 9);
        let (gone, held) = ([&start[..], &ids(9_500, 2)].concat(), [&start[..], &ids(9_000, 1)].concat());
        let mut card = MockCard { kept: 3, whole: true, drafts, together: 2 * usize::from(drafts > 0), ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 3 * 512 * 4;
        for chat in [&gone, &held] {
            lanes.step(&mut card, vec![ask(1, chat, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
            lanes.idle(&mut card, &mut || false).unwrap();
        }
        // Lane 0 writes on until the end of all this.
        let read = card.tiles_of[1];
        lanes.step(&mut card, vec![admit(0, 1, 5, 20_000)], &[], Default::default()).unwrap();
        lanes.step(&mut card, vec![ask(1, &[&gone[..], &ids(300, 3)].concat(), 3, true)], &[], Default::default()).unwrap();
        for _ in 1..slices {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!((lanes.waiting.len(), card.tiles_of[1]), (1, read), "it is on its way");
        assert!(lanes.step(&mut card, vec![], &[1], Default::default()).unwrap().dones[0].1.stopped_by_cancel);
        let turn = [&held[..], &ids(300, 4)].concat();
        lanes.step(&mut card, vec![ask(1, &turn, 3, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), ((held.len() as u64 - 1) / 512 * 512, cold(&turn)), "{shared} shared rows, {drafts} drafts, {slices} slices");
    }
}

/// `prompt` with images at these rows, each with a value of its own.
fn pictured(mut prompt: Vec<i32>, images: &[(usize, usize)], salt: u32) -> Vec<i32> {
    for (value, &(first, n)) in (IMAGE + 100 * salt..).zip(images) {
        prompt[first..first + n].fill(value as i32);
    }
    prompt
}

/// The state of a kept position inside an image is the one in front of the image: a follow-up reads
/// the whole of it again, in its own lane and in another one.
#[test]
fn a_follow_up_goes_on_in_front_of_an_image_around_a_kept_position() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32]| alone(2, prompt, 3);
    // (around the last position, up to it, from it on, and one image behind another)
    for (images, row) in [
        (&[(1000, 100), (2000, 300), (3060, 200)][..], 3060),
        (&[(100, 512), (2972, 100)], 3072),
        (&[(3072, 400)], 3072),
        (&[(2500, 500), (3000, 512)], 3000),
    ] {
        let mut card = MockCard { kept: 2, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        let first = pictured(ids(4_000, 1), images, 1);
        lanes.step(&mut card, vec![ask(0, &first, 3, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 0);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), (0, cold(&first)), "{images:?}");
        for lane in [0, 1] {
            let next = [&first[..], &ids(300, 2 + lane as u32)].concat();
            lanes.step(&mut card, vec![ask(lane, &next, 3, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, lane);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), (row, cold(&next)), "{images:?} in lane {lane}");
        }
    }
}

/// A prompt that is cancelled in front of an image has not read the rows up to the position whose
/// state it has just kept, and nothing says it has: not its lane, and not host memory.
#[test]
fn a_prompt_cancelled_in_front_of_an_image_leaves_the_rows_it_read_alone() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let mut card = MockCard { kept: 2, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
    let hosts = card.hosts(1 << 30);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);
    // (it keeps rows 1024 and 2048)
    let prompt = pictured(ids(2_600, 1), &[(1000, 100)], 1);
    lanes.step(&mut card, vec![ask(0, &prompt, 3, true)], &[], Default::default()).unwrap();
    while card.tiles_of[0] < 2 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
    assert!(r.dones[0].1.stopped_by_cancel && card.tiles_of[0] == 2, "it stops at row 1000");
    let mut turn = |prompt: &[i32]| {
        lanes.idle(&mut card, &mut || false).unwrap();
        lanes.step(&mut card, vec![ask(0, prompt, 3, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 0)
    };
    turn(&prompt);
    // (two others in between: the lane has lost it, and host memory has it)
    turn(&ids(9_000, 2));
    turn(&ids(9_000, 3));
    let next = [&prompt[..], &ids(300, 4)].concat();
    let reply = turn(&next);
    assert_eq!((reply.reused_tokens, reply.generated_tokens), (2048, alone(2, &next, 3)));
    assert!(lanes.prefix_stats().unwrap().host.unwrap().get().0.restores > 0);
}

/// Chats with images, more than there are lanes: turns, cancels and shorter prompts in any order, with
/// host memory and places on the card behind the lanes, and each replies as one that reads everything.
#[test]
fn chats_with_images_no_tile_ends_inside_reply_as_cold_ones() {
    const LANES: usize = 2;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32], n| alone(2, prompt, n);
    for (host, shelves) in [(false, 0), (true, 0), (true, 2)] {
        let mut card = MockCard { kept: 2, apart: 2, whole: true, shelves: (shelves, 32_768), ..MockCard::new(LANES, 40_960, true) };
        let hosts = if host { card.hosts(1 << 30) } else { None };
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let mut dice = 5u64;
        let mut roll = |n: u64| {
            dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (dice >> 33) % n
        };
        let mut chats: Vec<Vec<i32>> = vec![Vec::new(); 4];
        let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
        let (mut finished, mut reused, mut salt) = (0, 0, 10);
        while finished < 60 {
            let (mut admits, mut cancels) = (Vec::new(), Vec::new());
            for lane in 0..LANES {
                match &running[lane] {
                    None if roll(4) == 0 => {
                        let c = roll(4) as usize;
                        if running.iter().flatten().any(|r| r.0 == c) {
                            continue;
                        }
                        let mut prompt = chats[c].clone();
                        if roll(4) == 0 {
                            prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize));
                        }
                        for _ in 0..1 + roll(6) {
                            salt += 1;
                            let (text, image) = (1 + roll(700) as usize, roll(513) as usize);
                            prompt.extend(pictured(ids(text + image, salt), &[(text, image)], salt));
                        }
                        prompt.extend(ids(1 + roll(40) as usize, salt));
                        if prompt.len() > 30_000 {
                            chats[c].clear();
                            continue;
                        }
                        admits.push(ask(lane, &prompt, 1 + roll(9), roll(12) > 0));
                        running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                    }
                    Some(_) if roll(30) == 0 => cancels.push(lane),
                    _ => {}
                }
            }
            for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                let (c, prompt, n) = running[lane].take().unwrap();
                if !reply.stopped_by_cancel {
                    assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies (host memory: {host}, {shelves} places)");
                    chats[c] = prompt;
                    finished += 1;
                    reused += u64::from(reply.reused_tokens > 0);
                }
            }
            if host && running.iter().all(Option::is_none) {
                let mut polls = roll(400);
                lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
            }
        }
        assert!(reused > 12, "of 60 {reused} went on (host memory: {host}, {shelves} places)");
    }
}

/// More chats than lanes stay on the card, whatever lane their next turn runs in, and reply as one
/// that reads everything: turns, cancels and other lengths in any order, with and without host memory.
#[test]
fn parked_chats_come_back_from_the_shelves() {
    const LANES: usize = 2;
    const CHATS: usize = 4;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32], n| alone(1, prompt, n);
    for host in [false, true] {
        let mut card = MockCard { kept: 2, whole: true, shelves: (3, 32_768), ..MockCard::new(LANES, 40_960, true) };
        let hosts = if host { card.hosts(1 << 30) } else { None };
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let mut chats: Vec<Vec<i32>> = (0..CHATS).map(|c| ids(6_000 + 1_700 * c, c as u32 + 1)).collect();
        // Every chat in turn, always in the lane of another one: read once, and never again.
        for turn in 0..3 {
            for c in 0..CHATS {
                // (far enough for a kept position the shelf does not have)
                chats[c].extend(ids(1100, 50 + turn * 7 + c as u32));
                let lane = (c + turn as usize) % LANES;
                lanes.step(&mut card, vec![ask(lane, &chats[c], 3, true)], &[], Default::default()).unwrap();
                let reply = finish(&mut lanes, &mut card, lane);
                assert_eq!(reply.generated_tokens, cold(&chats[c], 3), "chat {c} turn {turn}");
                let park = reply.park.unwrap();
                assert_eq!(reply.reused_tokens > 0, turn > 0, "chat {c} turn {turn}");
                assert_eq!((park.restored, park.restore_rows), (turn > 0, reply.reused_tokens), "chat {c} turn {turn}");
                assert_eq!(park.parked, turn > 0 || c >= LANES, "chat {c} turn {turn}");
            }
        }
        let mut dice = 11u64;
        let mut roll = |n: u64| {
            dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (dice >> 33) % n
        };
        let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
        let (mut finished, mut came_back, mut reused) = (0, 0, 0);
        while finished < 80 {
            let (mut admits, mut cancels) = (Vec::new(), Vec::new());
            for lane in 0..LANES {
                match &running[lane] {
                    None if roll(4) == 0 => {
                        let c = roll(CHATS as u64 + 1) as usize;
                        if c < CHATS && running.iter().flatten().any(|r| r.0 == c) {
                            continue;
                        }
                        // (one in five is a chat of its own, one in three takes back a part of its chat)
                        let mut prompt = chats.get(c).cloned().unwrap_or_else(|| ids(3_000 + 11 * finished, 900 + finished as u32));
                        if roll(3) == 0 {
                            prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize).max(1));
                        }
                        prompt.extend(ids(150, 100 + finished as u32));
                        prompt.truncate(36_000);
                        admits.push(ask(lane, &prompt, 1 + roll(9), roll(12) > 0));
                        running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                    }
                    Some(_) if roll(50) == 0 => cancels.push(lane),
                    _ => {}
                }
            }
            for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                let (c, prompt, n) = running[lane].take().unwrap();
                if !reply.stopped_by_cancel {
                    assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies");
                    if let Some(chat) = chats.get_mut(c) {
                        *chat = prompt;
                    }
                    finished += 1;
                    came_back += u64::from(reply.park.unwrap().restored);
                    reused += u64::from(reply.reused_tokens > 0);
                }
            }
        }
        // (a third of the turns take back rows, some of them in front of the one position a shelf has, and
        // no turn goes on from what one in twelve read without allowing it)
        assert!(came_back > 15 && reused > 25, "of 80 {reused} went on, {came_back} from a shelf (host memory: {host})");
    }
}

/// Turns of several chats in one order, each once as they are and once with every next turn read ahead,
/// to its end or until a request comes: the replies are those of a lone cold request both times. A read
/// leaves every other chat the rows it had to go on from, and its own no fewer; and where no chat is
/// edited (one that went on from more rows has more to lose then) no turn goes on from fewer. A turn that
/// may not go on from rows read ahead, as one that is steered now, goes on from nothing no request brought.
#[test]
fn a_turn_read_ahead_changes_no_reply_and_costs_no_chat_its_rows() {
    const LANES: usize = 2;
    const CHATS: usize = 5;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let turns = |seed: u64, read_ahead: bool, edited: bool, steered: bool, host: bool, shelves| {
        let mut card = MockCard { kept: 3, whole: true, shelves, ..MockCard::new(LANES, 40_960, true) };
        let hosts = if host { card.hosts(1 << 30) } else { None };
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        let mut dice = seed;
        let mut roll = |n: u64| {
            dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (dice >> 33) % n
        };
        let mut openings: Vec<Vec<i32>> = (0..CHATS).map(|c| ids(3_000 + 1_300 * c, c as u32 + 1)).collect();
        let (mut said, mut blocks): (Vec<(u64, Vec<i32>, Vec<i32>)>, _) = (Vec::new(), 0);
        for turn in 0..70u32 {
            let [c, lane] = [CHATS, LANES].map(|n| roll(n as u64) as usize);
            let [edits, back, more, n, reply, stop, saves] = [8, 3_000, 400, 6, 1_500, 12, 3].map(&mut roll);
            let mut prompt = openings[c].clone();
            if edited && edits == 0 {
                prompt.truncate(prompt.len().saturating_sub(back as usize).max(1));
            }
            prompt.extend(ids(20 + more as usize, 100 + turn));
            // (a short one may end in the call that brings it)
            let mut a = ask(lane, &prompt, 1 + n, true);
            a.params.asked_only = steered && more % 4 == 0;
            let asked_only = a.params.asked_only;
            let ended = lanes.step(&mut card, vec![a], &[], Default::default()).unwrap().dones.pop();
            let got = ended.map_or_else(|| finish(&mut lanes, &mut card, lane), |d| d.1);
            if asked_only {
                let brought = said.iter().map(|(_, _, p)| p.iter().zip(&prompt).take_while(|(a, b)| a == b).count() as u64).max();
                assert!(got.reused_tokens <= brought.unwrap_or(0), "turn {turn}: {} rows, and requests brought {brought:?}", got.reused_tokens);
            }
            said.push((got.reused_tokens, got.generated_tokens.clone(), prompt.clone()));
            // (once for each lane, so that nothing is left to save)
            for _ in 0..if saves > 0 { LANES } else { 0 } {
                lanes.idle(&mut card, &mut || false).unwrap();
            }
            // (the template sends the end of the prompt back in another form)
            prompt.truncate(prompt.len() - 7);
            prompt.extend(ids(60 + reply as usize, 300 + turn));
            prompt.truncate(30_000);
            if read_ahead {
                let facts = |lanes: &LaneLoop| {
                    let s = lanes.prefix_stats().unwrap();
                    (s.requests, s.hits, s.host.map(|h| { let c = h.get().0; (c.entries, c.held_bytes, c.saves, c.restores, c.evictions) }))
                };
                openings[c] = prompt.clone();
                // (rows each chat's next turn has in either lane)
                let offers = |lanes: &LaneLoop| {
                    let reuse = lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap();
                    openings.iter().map(|o| [0, 1].map(|lane| reuse.expected(lane, o, &[], true))).collect::<Vec<_>>()
                };
                let (before, had) = (facts(&lanes), offers(&lanes));
                let mut a = ask(lane, &prompt, 1, true);
                a.params.read_ahead = true;
                let (mut admits, mut at) = (vec![a], 0);
                for step in 0.. {
                    let cancels = [lane];
                    let r = lanes.step(&mut card, std::mem::take(&mut admits), if step == stop { &cancels } else { &[] }, Default::default()).unwrap();
                    if let Some((_, [rows, reused])) = r.read {
                        assert!(rows - at.max(reused) <= 512, "a block of {} rows", rows - at.max(reused));
                        (at, blocks) = (rows, blocks + 1);
                    }
                    if !r.dones.is_empty() {
                        break;
                    }
                }
                if saves > 1 {
                    lanes.idle(&mut card, &mut || false).unwrap();
                }
                // (more, where a save of another chat came to its end meanwhile)
                for (chat, (has, had)) in offers(&lanes).into_iter().zip(had).enumerate() {
                    assert!(has[0] >= had[0] && has[1] >= had[1] && (has == had || host || chat == c), "turn {turn}: chat {chat} has {has:?} rows, not {had:?}, behind a read for {c}");
                }
                if saves > 0 {
                    assert_eq!(facts(&lanes), before, "turn {turn}");
                }
            }
            openings[c] = prompt;
        }
        (said, blocks)
    };
    // (the last two orders once lost a chat to the shelf an old turn of another one took)
    for (seed, i) in (0..8).map(|i| (5, i)).chain([(11, 2), (13, 2), (5, 8), (7, 11), (9, 15)]) {
        let (host, shelves, edited, steered) = (i & 1 > 0, if i & 2 > 0 { (2, 32_768) } else { (0, 0) }, i & 4 > 0, i & 8 > 0);
        let ((plain, _), (ahead, blocks)) = (turns(seed, false, edited, steered, host, shelves), turns(seed, true, edited, steered, host, shelves));
        let mut more = 0;
        for (i, (p, a)) in plain.iter().zip(&ahead).enumerate() {
            assert!(p.2 == a.2 && p.1 == a.1 && p.1 == alone(1, &p.2, p.1.len() as u64), "turn {i}");
            assert!(a.0 >= p.0 || edited || steered, "seed {seed}, turn {i}: {} rows instead of {} (host memory: {host}, {shelves:?})", a.0, p.0);
            more += a.0.saturating_sub(p.0);
        }
        assert!(blocks > 60 && more > 8_000, "{blocks} blocks read ahead, {more} rows more to go on from");
    }
}

/// A request waits only for what it writes over of the chat its lane held: the first chunk of rows. One
/// position the chat can do without makes room for the request's own. The rest is saved behind its first token, between the steps of the lanes, and the chat
/// comes back whole, with a step of the others between two slices.
#[test]
fn a_request_waits_only_for_what_it_writes_over() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
    let hosts = card.hosts(1 << 30);
    card.pace = Duration::from_millis(2);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);
    lanes.slice = 4 * 512 * 4;
    let (chat, other) = (ids(20_000, 1), ids(900, 2));
    for turn in [&chat[..], &[&chat[..], &ids(300, 4)].concat()] {
        lanes.step(&mut card, vec![ask(1, turn, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 1);
    }
    lanes.step(&mut card, vec![ask(0, &ids(700, 3), 30_000, true)], &[], Default::default()).unwrap();
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let stats = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0;
    assert_eq!(stats(&lanes).saves, 0);
    card.copied_out = 0;
    // (nothing of the rest is due yet)
    lanes.share.took(Duration::from_secs(1_000));
    lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
    assert!(lanes.waiting.is_empty());
    while lanes.slots[1].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let (chunk, state) = (4 * CHUNK as u64, 4 * (1 + card.max_ctx as u64));
    assert_eq!((stats(&lanes).saves, stats(&lanes).dropped_states, card.copied_out), (0, 1, chunk), "before the first token");
    assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens, alone(1, &other, 2));
    lanes.share = Share::default();
    let settle = |lanes: &mut LaneLoop, card: &mut MockCard| {
        while lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap().has_behind() {
            lanes.step(card, vec![], &[], Default::default()).unwrap();
        }
    };
    settle(&mut lanes, &mut card);
    assert_eq!((stats(&lanes).saves, card.copied_out), (1, 39 * 512 * 4 + 2 * state), "each byte once");
    assert!(lanes.slots[0].is_some());
    // It comes back in slices: 39 tiles, then the state, then its first tile.
    let turn = [&chat[..], &ids(300, 4)].concat();
    let (before, mut calls) = (lanes.steps, 1);
    lanes.step(&mut card, vec![ask(1, &turn, 4, true)], &[], Default::default()).unwrap();
    while !lanes.waiting.is_empty() {
        assert_eq!(lanes.steps, before + calls);
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        calls += 1;
    }
    assert!((10..=15).contains(&calls), "{calls}");
    let reply = finish(&mut lanes, &mut card, 1);
    assert_eq!((reply.reused_tokens, stats(&lanes).restores), (39 * 512, 1));
    assert_eq!(reply.generated_tokens, alone(1, &turn, 4));
    // (`other`, read once, was saved too: copies are quick here)
    settle(&mut lanes, &mut card);
    lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
    let reply = finish(&mut lanes, &mut card, 1);
    assert_eq!((reply.reused_tokens, stats(&lanes).restores), (512, 2));
    assert_eq!(reply.generated_tokens, alone(1, &other, 2));
    // A request that goes on from what its lane holds waits for nothing.
    let read = card.copied_out;
    lanes.step(&mut card, vec![ask(1, &[&other[..], &ids(50, 5)].concat(), 2, true)], &[], Default::default()).unwrap();
    assert!(lanes.waiting.is_empty() && lanes.slots[0].is_some() && card.copied_out >= read);
}

/// While the rest of a chat is on its way to host memory, its own next turn, another request in the
/// same lane, a cancel, or a failed copy leaves all of it there or a part that counts for no more than
/// it is: whatever comes back replies as one that reads everything.
#[test]
fn a_chat_on_its_way_to_host_memory_is_whole_or_counts_for_what_it_is() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let (chat, other, third) = (ids(30_000, 1), ids(3_000, 2), ids(2_000, 6));
    let turn = [&chat[..], &ids(300, 4)].concat();
    for case in ["its next turn", "in the other lane", "another request", "a cancel", "idle", "a failed copy"] {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.step(&mut card, vec![ask(1, &chat, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 1);
        lanes.step(&mut card, vec![ask(1, &other, 30_000, true)], &[], Default::default()).unwrap();
        let behind = |lanes: &LaneLoop| lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap().has_behind();
        assert!(behind(&lanes), "{case}");
        let stop = |lanes: &mut LaneLoop, card: &mut MockCard| lanes.step(card, vec![], &[1], Default::default()).unwrap();
        let mut lane = 1;
        match case {
            "in the other lane" => lane = 0,
            "another request" => {
                stop(&mut lanes, &mut card);
                lanes.step(&mut card, vec![ask(1, &third, 2, true)], &[], Default::default()).unwrap();
                finish(&mut lanes, &mut card, 1);
            }
            "idle" => {
                stop(&mut lanes, &mut card);
                lanes.idle(&mut card, &mut || false).unwrap();
                assert!(!behind(&lanes));
            }
            "a failed copy" => {
                card.copies_left = Some(1);
                let failed = (0..5_000).any(|_| lanes.step(&mut card, vec![], &[], Default::default()).is_err());
                assert!(failed && !behind(&lanes));
                card.copies_left = None;
                // (the session ends with it; host memory is the next one's)
                let store = lanes.prefix_stats().unwrap().host.unwrap();
                assert_eq!(store.get().0.saves, 0);
                continue;
            }
            _ => drop(stop(&mut lanes, &mut card)),
        }
        lanes.step(&mut card, vec![ask(lane, &turn, 3, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, lane);
        assert_eq!(reply.reused_tokens, 58 * 512, "{case}");
        assert_eq!(reply.generated_tokens, alone(1, &turn, 3), "{case}");
    }
}

/// Chats in more number than lanes, turns, cancels and other lengths in any order, with room in host
/// memory for all of them or for one or two: every reply is that of a card that reads everything.
#[test]
fn replies_stay_the_same_whatever_is_saved_behind_them() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for (n_lanes, room, slots) in [(2, 1 << 30, 3), (2, 900 << 10, 2), (2, 400 << 10, 1), (1, 1 << 30, 3), (1, 900 << 10, 2)] {
        let mut card = MockCard { kept: slots, whole: true, ..MockCard::new(n_lanes, 40_960, true) };
        let hosts = card.hosts(room);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let mut chats: Vec<Vec<i32>> = (0..4).map(|c| ids(6_000 + 5_700 * c, c as u32 + 1)).collect();
        let mut dice = 11u64;
        let mut roll = |n: u64| {
            dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (dice >> 33) % n
        };
        let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; n_lanes];
        let (mut finished, mut reused) = (0, 0);
        while finished < 60 {
            let (mut admits, mut cancels) = (Vec::new(), Vec::new());
            if running.iter().all(Option::is_none) && roll(2) == 0 {
                // (a request comes at any time of the copy)
                let mut polls = roll(12);
                lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
            }
            for lane in 0..n_lanes {
                match &running[lane] {
                    None if roll(4) == 0 => {
                        let c = roll(4) as usize;
                        if running.iter().flatten().any(|r| r.0 == c) {
                            continue;
                        }
                        let mut prompt = chats[c].clone();
                        if roll(3) == 0 {
                            prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize).max(1));
                        }
                        prompt.extend(ids(150, 100 + finished as u32));
                        prompt.truncate(36_000);
                        admits.push(ask(lane, &prompt, 1 + roll(40), roll(12) > 0));
                        running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                    }
                    Some(_) if roll(50) == 0 => cancels.push(lane),
                    _ => {}
                }
            }
            for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                let (c, prompt, n) = running[lane].take().unwrap();
                if !reply.stopped_by_cancel {
                    assert_eq!(reply.generated_tokens, alone(1, &prompt, n), "{n_lanes} lanes, {room} bytes, after {finished} replies");
                    chats[c] = prompt;
                    finished += 1;
                    reused += u64::from(reply.reused_tokens > 0);
                }
            }
        }
        let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
        eprintln!("{n_lanes} lanes, {room} bytes: {reused} of {finished} reused, {} saves, {} restores", host.saves, host.restores);
        assert!(room < 1 << 30 || (reused > 25 && host.restores > 10), "{reused} {}", host.restores);
    }
}

/// A chat that comes back from host memory in slices is written over the one its lane holds, which is on
/// a shelf by then.
#[test]
fn a_chat_is_on_its_shelf_before_a_slice_is_written_over_it() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let mut card = MockCard { kept: 2, whole: true, shelves: (1, 32_768), ..MockCard::new(2, 40_960, true) };
    let hosts = card.hosts(1 << 30);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);
    lanes.slice = 4 * 512 * 4;
    let next = |p: &[i32], salt| [p, &ids(700, salt)].concat();
    let (long, other, last) = (ids(20_000, 1), ids(9_000, 2), ids(8_000, 3));
    // Two turns of each: the long chat leaves the one shelf when `last` drops `other`.
    for prompt in [&long, &next(&long, 4), &other, &next(&other, 5), &last, &next(&last, 6)] {
        lanes.step(&mut card, vec![ask(1, prompt, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 1);
    }
    lanes.step(&mut card, vec![ask(0, &ids(700, 7), 30_000, true)], &[], Default::default()).unwrap();
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    // (no prompt goes to the one shelf that the request itself goes on from)
    for (prompt, reused, restored, waits) in [(next(&long, 4), 40, false, true), (next(&last, 6), 16, true, false)] {
        lanes.step(&mut card, vec![ask(1, &next(&prompt, 8), 2, true)], &[], Default::default()).unwrap();
        assert!(lanes.waiting.len() <= 1 && (!waits || lanes.waiting.len() == 1));
        let reply = finish(&mut lanes, &mut card, 1);
        let park = reply.park.unwrap();
        assert_eq!((reply.reused_tokens, park.parked, park.restored), (reused * 512, !restored, restored), "{waits}");
        assert!(lanes.slots[0].is_some());
    }
}

/// Prompts on disk behind the lanes of a fresh `card` with `lanes` lanes, in `dir`.
fn on_disk(lanes: usize, dir: &std::path::Path) -> (MockCard, LaneLoop) {
    on_disk_with(lanes, dir, None)
}

/// [`on_disk`] of lanes that draft with `drafter`, whose state is the second part of a kept position.
fn on_disk_with(lanes: usize, dir: &std::path::Path, drafter: Option<&str>) -> (MockCard, LaneLoop) {
    use crate::{engine::direct_files::Contents, prompt_store::{of_test, SaveAt}};
    // (a card that reads far slower than any drive gives)
    let mut card = MockCard { kept: 3, whole: true, pace: Duration::from_secs(10), ..MockCard::new(lanes, 40_960, true) };
    let hosts = card.hosts(1 << 30);
    let (cfg, store) = of_test(dir, Some(SaveAt::Last));
    let (lane, slot) = (4 * card.max_ctx as u64, 4 * (1 + card.max_ctx as u64));
    let all = Arena::hbm(BASE, lane + slot).unwrap().backing();
    let mut state = in_two(all.subspan(lane, slot).unwrap()).to_vec();
    let own = state.split_off(if drafter.is_some() { 1 } else { 2 });
    let store = store.with_drafter(drafter.unwrap_or_default().into());
    let contents = Contents {
        rows: vec![SavedRows { caches: vec![all.subspan(0, lane).unwrap()], chunk_rows: 4096, heads: 1, row_bytes: 4, block: 128 }],
        group: 256,
        state,
        drafter: own,
    };
    let files = Files::open(Some(&cfg), hosts.as_deref(), || Ok(contents), 512, |_, _| Ok(vec![store])).unwrap();
    let lanes = LaneLoop::new(&card).with_host(hosts).with_files(files);
    (card, lanes)
}

/// A prompt sent with `cache_prompt: false` leaves nothing in host memory and no file, with one lane
/// and with several. Once a request with the same prompt allows its reuse, it is saved.
#[test]
fn a_prompt_that_allows_no_reuse_leaves_nothing_in_host_memory_or_on_disk() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for n in [1, 3] {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-private-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let files = || std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count() as u64;
        let (mut card, mut lanes) = on_disk(n, &dir);
        // What is left behind the reply, once `want` files are there: files, prompts and rows.
        let mut run = |lane: usize, prompt: &[i32], cache_prompt, want: u64| {
            lanes.step(&mut card, vec![ask(lane % n, prompt, 2, cache_prompt)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, lane % n);
            assert_eq!(reply.generated_tokens, alone(1, prompt, 2), "{n} lanes");
            lanes.idle(&mut card, &mut || false).unwrap();
            let began = Instant::now();
            while files() < want && began.elapsed() < PATIENCE || files() == want && began.elapsed() < Duration::from_millis(100) {
                std::thread::sleep(Duration::from_millis(5));
            }
            let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
            (files(), host.entries, host.held_rows, reply.reused_tokens)
        };
        let (secret, chat) = (ids(9_000, 1), ids(12_345, 2));
        assert_eq!(run(0, &secret, false, 0), (0, 0, 0, 0), "{n} lanes");
        assert_eq!(run(1, &secret, false, 0), (0, 0, 0, 0), "{n} lanes");
        let one = run(2, &chat, true, 1);
        assert_eq!((one.0, one.1, one.3), (1, 1, 0), "{n} lanes");
        // the chat goes on without reuse: nothing more of it is kept, and nothing less
        assert_eq!(run(2, &[&chat[..], &ids(3_000, 3)].concat(), false, 1), one, "{n} lanes");
        let next = run(2, &[&chat[..], &ids(300, 4)].concat(), true, 1);
        assert_eq!((next.0, next.1, next.3 > 12_000), (1, 1, true), "{n} lanes");
        let two = run(0, &secret, true, 2);
        assert_eq!((two.0, two.1), (2, 2), "{n} lanes");
        drop(lanes);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A chat of a lane that drafts comes back from disk with both parts of its state (the card compares
/// every word of them with the rows below), into loads of any lanes with that drafter alone.
#[test]
fn a_chat_on_disk_comes_back_with_the_state_of_its_own_drafter() {
    let dir = std::env::temp_dir().join(format!("gaudium-lane-drafter-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let chat = ids(9_000, 1);
    let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt"));
    let (mut card, mut lanes) = on_disk_with(2, &dir, Some("one"));
    lanes.step(&mut card, vec![ask(1, &chat, 2, true)], &[], Default::default()).unwrap();
    finish(&mut lanes, &mut card, 1);
    lanes.idle(&mut card, &mut || false).unwrap();
    assert!((0..PATIENCE.as_millis() / 5).any(|_| there() || { std::thread::sleep(Duration::from_millis(5)); false }), "no file");
    drop(lanes);
    let next = [&chat[..], &ids(300, 5)].concat();
    // (each load is a new one, and saves nothing that another could take for this chat's file)
    for (n, drafter, rows) in [(3, "other", 0), (3, "one", 8_999 / 512 * 512), (1, "one", 8_999 / 512 * 512)] {
        let (mut card, mut lanes) = on_disk_with(n, &dir, Some(drafter));
        lanes.step(&mut card, vec![ask(n - 1, &next, 5, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, n - 1);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, alone(1, &next, 5)), "{n} lanes, drafter {drafter}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Chats come back from disk into a load with another number of lanes, reply as one that reads
/// everything, and no other lane waits for them.
#[test]
fn chats_on_disk_come_back_into_another_load() {
    let dir = std::env::temp_dir().join(format!("gaudium-lane-files-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32], n| alone(1, prompt, n);
    let files = |n: usize| {
        let there = || std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count();
        for _ in 0..PATIENCE.as_millis() / 5 {
            if there() == n {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("{} files, not {n}: {:?}", there(), std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.path()).collect::<Vec<_>>());
    };
    let chats = [ids(9_000, 1), ids(12_345, 2)];
    let next = |c: usize| [&chats[c][..], &ids(300, 40 + c as u32)].concat();
    let (mut card, mut lanes) = on_disk(2, &dir);
    lanes.step(&mut card, (0..2).map(|c| ask(c, &chats[c], 2, true)).collect(), &[], Default::default()).unwrap();
    while lanes.busy() > 0 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    lanes.idle(&mut card, &mut || false).unwrap();
    files(2);
    drop(lanes);

    // Another load: a reply in lane 0 goes on while lane 2 waits for its file.
    let (mut card, mut lanes) = on_disk(3, &dir);
    // (it looks for a file of its own first, which ends whatever comes in for another)
    let held = lanes.files.as_ref().unwrap().hold();
    lanes.step(&mut card, vec![ask(0, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
    arrived(&lanes);
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    let steps = |card: &MockCard| card.log.iter().filter(|c| **c == 'S').count();
    let before = steps(&card);
    lanes.step(&mut card, vec![ask(2, &next(0), 5, true)], &[], Default::default()).unwrap();
    for _ in 0..20 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    assert_eq!((lanes.waiting.len(), steps(&card) >= before + 20, card.tiles_of[2]), (1, true, 0));
    drop(held);
    arrived(&lanes);
    let reply = finish(&mut lanes, &mut card, 2);
    assert_eq!((reply.reused_tokens, reply.generated_tokens), ((9_000 - 1) / 512 * 512, cold(&next(0), 5)));
    assert_eq!(lanes.busy(), 1);
    lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();

    // One lane, a damaged file: the request reads its whole prompt, and saves it again.
    drop(lanes);
    for f in std::fs::read_dir(&dir).unwrap().flatten() {
        let mut bytes = std::fs::read(f.path()).unwrap();
        let at = bytes.len() - 9;
        bytes[at] ^= 4;
        std::fs::write(f.path(), bytes).unwrap();
    }
    let (mut card, mut lanes) = on_disk(1, &dir);
    for (rows, turn) in [(0, 0), (0, 1)] {
        lanes.step(&mut card, vec![ask(0, &next(turn), 5, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 0);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, cold(&next(turn), 5)), "chat {turn}");
        lanes.idle(&mut card, &mut || false).unwrap();
    }
    drop(lanes);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The drive hangs before a file, in its middle or at its last block: the request reads its prompt with
/// the reply of one that never had a file, nothing of the file is used, and the next request goes on
/// from what this one read. One that has no file waits for nothing.
#[test]
fn a_drive_that_hangs_never_shows_in_a_reply() {
    use crate::prompt_store::{Stall, BLOCK};
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for n in [1, 3] {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-hangs-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let there = || std::fs::read_dir(&dir).unwrap().flatten().find(|f| f.path().extension().is_some_and(|e| e == "prompt"));
        let chat = ids(12_345, 2);
        let (mut card, mut lanes) = on_disk(n, &dir);
        lanes.step(&mut card, vec![ask(0, &chat, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
        while there().is_none() {
            std::thread::sleep(Duration::from_millis(5));
        }
        // (24 tiles of rows and a state)
        let last = (4 * (12_288 + 1 + card.max_ctx as u64) - 1) / BLOCK as u64;
        assert!(last > 5, "{last}");
        drop(lanes);
        for from in [0, 1, last / 2, last] {
            let (mut card, mut lanes) = on_disk(n, &dir);
            let files = lanes.files.as_ref().unwrap();
            // (24 tiles of this card take 1.2 s, and a moment is an eighth of it)
            card.pace = Duration::from_millis(50);
            files.speed().forget();
            files.speed().note(0, 12_345, Duration::from_millis(1_200));
            files.stall(Stall { from, each: Stall::HANGS });
            for (salt, back) in [(5, false), (6, true)] {
                let prompt = [&chat[..], &ids(300, salt)].concat();
                let lane = salt as usize % n;
                lanes.step(&mut card, vec![ask(lane, &prompt, 5, true)], &[], Default::default()).unwrap();
                let reply = finish(&mut lanes, &mut card, lane);
                assert_eq!(reply.generated_tokens, alone(1, &prompt, 5), "{n} lanes, block {from}");
                assert_eq!(reply.reused_tokens > 0, back, "{n} lanes, block {from}, {back}");
                // (nothing of the file is in host memory; the next one goes on from what this one read)
                if !back {
                    let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
                    assert_eq!(host.restores, 0, "{n} lanes, block {from}");
                }
            }
            // (a moment is longer now than the test)
            let speed = lanes.files.as_ref().unwrap().speed();
            speed.forget();
            speed.note(0, 12_345, Duration::from_secs(1 << 40));
            let prompt = ids(9_000, 7);
            lanes.step(&mut card, vec![ask(0, &prompt, 5, true)], &[], Default::default()).unwrap();
            assert_eq!(finish(&mut lanes, &mut card, 0).generated_tokens, alone(1, &prompt, 5), "{n} lanes, block {from}");
            lanes.files.as_ref().unwrap().stall(Stall::default());
            drop(lanes);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The drive hangs while a chat is saved from host memory: the end of the lanes waits a moment for it.
#[test]
fn a_drive_that_hangs_does_not_hold_up_the_end_of_the_lanes() {
    use crate::prompt_store::{at_once, Stall};
    for n in [1, 3] {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-end-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let there = |saving: bool| std::fs::read_dir(&dir).unwrap().flatten().any(|f| {
            let name = f.file_name().into_string().unwrap();
            if saving { name.starts_with(".saving") && !name.ends_with("speed") && f.metadata().is_ok_and(|m| m.len() > 0) } else { name.ends_with(".prompt") }
        });
        let (mut card, mut lanes) = on_disk(n, &dir);
        let stall = lanes.files.as_mut().unwrap().stall_saves(Duration::from_millis(50));
        *stall.lock().unwrap() = Stall { from: 1, each: Stall::HANGS };
        let chat: Vec<i32> = prompt_of(12_345, 2).into_iter().map(|t| t as i32).collect();
        lanes.step(&mut card, vec![ask(0, &chat, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
        while !there(true) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let files = lanes.files.take();
        at_once(move || drop(files));
        assert!(!there(false), "{n} lanes");
        // (the thread ends when the drive goes on, with a whole file or none)
        *stall.lock().unwrap() = Stall::default();
        while there(true) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(lanes);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A lane's chat is saved in slices while the file of another comes in, and both start alike: each
/// goes on as one that reads everything.
#[test]
fn a_file_comes_in_beside_the_save_of_a_chat_that_starts_like_it() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let cold = |prompt: &[i32], n| alone(1, prompt, n);
    for round in 0..6 {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-beside-{}-{round}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let common = ids(5 * 512 + 40, 1);
        let (a, b) = ([&common[..], &ids(12_000, 2)].concat(), [&common[..], &ids(9_000 + 700 * round, 3)].concat());
        let (mut card, mut lanes) = on_disk(1, &dir);
        lanes.step(&mut card, vec![ask(0, &a, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
        while !std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt")) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(lanes);

        let (mut card, mut lanes) = on_disk(3, &dir);
        lanes.slice = 512 * 4;
        for salt in [4, 5] {
            lanes.step(&mut card, vec![ask(1, &[&b[..], &ids(300, salt)].concat(), 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
        }
        lanes.step(&mut card, vec![ask(0, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
        // lane 1 gives up its chat, and lane 2 asks for the one on disk
        let (next_a, next_b) = ([&a[..], &ids(200, 6)].concat(), [&b[..], &ids(300, 5), &ids(100, 7)].concat());
        lanes.step(&mut card, vec![ask(1, &ids(3_000, 8), 2, true), ask(2, &next_a, 5, true)], &[], Default::default()).unwrap();
        let mut replies = [None, None, None];
        while replies[1..].iter().any(Option::is_none) {
            for (lane, reply) in lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones {
                replies[lane] = Some(reply);
            }
        }
        let reply = replies[2].take().unwrap();
        assert_eq!((reply.reused_tokens, reply.generated_tokens), ((a.len() as u64 - 1) / 512 * 512, cold(&next_a, 5)), "{round}");
        lanes.step(&mut card, vec![ask(1, &next_b, 5, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!(reply.generated_tokens, cold(&next_b, 5), "{round}");
        assert!(reply.reused_tokens > 9_000, "{round}: {}", reply.reused_tokens);
        drop(lanes);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A request that waits for its file is cancelled like any other, and its lane is free.
#[test]
fn a_request_that_waits_for_its_file_can_be_cancelled() {
    let dir = std::env::temp_dir().join(format!("gaudium-lane-wait-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut card, mut lanes) = on_disk(2, &dir);
    let prompt = prompt_of(2_000, 1).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    lanes.step(&mut card, vec![ask(0, &prompt[..1_900], 2, true)], &[], Default::default()).unwrap();
    finish(&mut lanes, &mut card, 0);
    lanes.idle(&mut card, &mut || false).unwrap();
    let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt"));
    assert!((0..PATIENCE.as_millis() / 5).any(|_| there() || { std::thread::sleep(Duration::from_millis(5)); false }), "no file");
    // Another load, which holds nothing of it.
    drop(lanes);
    let (mut card, mut lanes) = on_disk(2, &dir);
    let held = lanes.files.as_ref().unwrap().hold();
    lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).unwrap();
    assert_eq!((lanes.waiting.len(), lanes.busy(), card.log.len()), (1, 1, 0));
    assert!(lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).is_err());
    lanes.step(&mut card, vec![ask(0, &prompt[..700], 4, false)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).generated_tokens.len(), 4);
    let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
    assert!(r.dones[0].0 == 1 && r.dones[0].1.stopped_by_cancel && lanes.busy() == 0);
    drop(held);
    lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens.len(), 4);
    drop(lanes);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Asks `lane` for the first `len` tokens of one prompt, checks the reply against a cold read and
/// returns the rows it went on from.
fn reused(lanes: &mut LaneLoop, card: &mut MockCard, lane: usize, len: usize) -> u64 {
    let ids = prompt_of(len, 1).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    lanes.step(card, vec![ask(lane, &ids, 3, true)], &[], Default::default()).unwrap();
    let reply = finish(lanes, card, lane);
    let cold = vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(len, 1), max_new: 3 }];
    let want = replies(&mut MockCard::new(1, 40_960, true), cold);
    assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1, "{len}");
    reply.reused_tokens
}

/// Where a step reads a prompt's last row, a position kept exactly where the tiles end is not gone on
/// from: the tiles always have a row left to read.
#[test]
fn a_position_at_the_end_of_the_tiles_leaves_them_a_row_to_read() {
    let mut card = MockCard { kept: 3, ..MockCard::new(2, 40_960, true) };
    let mut lanes = LaneLoop::new(&card);
    // 2,600 tokens keep rows 1,024 and 2,048. The tiles of 2,049 tokens read 2,048 rows: they go on
    // from the first, and write the rows of the second again.
    assert_eq!([2600, 2049, 2600].map(|len| reused(&mut lanes, &mut card, 0, len)), [0, 1024, 1536]);
}

/// A prompt without a tile writes over its lane's rows, so the lane keeps none to go on from.
#[test]
fn a_prompt_without_a_tile_leaves_its_lane_no_rows() {
    let mut card = MockCard { kept: 3, ..MockCard::new(2, 40_960, true) };
    let mut lanes = LaneLoop::new(&card);
    assert_eq!([2500, 1, 2500, 2500].map(|len| reused(&mut lanes, &mut card, 0, len)), [0, 0, 0, 2048]);
    assert_eq!(reused(&mut lanes, &mut card, 1, 2500), 2048);
}

/// A long prompt cancelled in the middle goes on there when it is asked again, whether or not the
/// staging had passed to another lane.
#[test]
fn a_cancelled_prompt_goes_on_where_it_stopped() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for other in [false, true] {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        let long = ids(20_000, 1);
        lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
        for _ in 0..9 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!(card.tiles_of[0], 10);
        if other {
            lanes.step(&mut card, vec![ask(1, &ids(900, 2), 1, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
        }
        let read = card.tiles_of[0];
        assert!(read < 39);
        let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel);
        lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 0);
        let staged = card.resumed.iter().any(|r| r.2 == read * 512);
        assert_eq!(reply.reused_tokens, if staged { read as u64 * 512 } else { 0 });
        assert!(staged || other, "the staging held the rows and their state");
        let mut alone = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
        let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(20_000, 1), max_new: 4 }]);
        assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
    }
}

#[test]
fn a_prompt_cancelled_between_two_positions_stops_at_the_next() {
    let long: Vec<i32> = prompt_of(20_000, 1).into_iter().map(|t| t as i32).collect();
    // (prompt tiles read when the cancel comes, and those the next request goes on from)
    for (tiles, stops) in [(9, 10), (10, 10), (38, 38)] {
        let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
        while card.tiles_of[0] < tiles {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel && card.tiles_of[0] == stops);
        lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, stops as u64 * 512);
    }
    // Too near its end to reach another one, it stops where it is.
    let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
    let mut lanes = LaneLoop::new(&card);
    lanes.step(&mut card, vec![ask(0, &long[..900], 4, true)], &[], Default::default()).unwrap();
    lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
    assert_eq!(card.tiles_of[0], 1);
}

#[test]
fn a_lane_admitted_while_busy_is_refused() {
    let mut card = MockCard::new(2, 4096, true);
    let mut lanes = LaneLoop::new(&card);
    lanes.step(&mut card, vec![admit(0, 900, 1, 5)], &[], Default::default()).unwrap();
    assert!(lanes.step(&mut card, vec![admit(0, 10, 2, 5)], &[], Default::default()).is_err());
    let mut card = MockCard::new(2, 4096, true);
    let mut lanes = LaneLoop::new(&card);
    assert!(lanes.step(&mut card, vec![admit(2, 10, 2, 5)], &[], Default::default()).is_err());
}

/// Tainting a lane mid-prompt (then cancelling or finishing) or mid-decode drops only that
/// lane's kept rows while leaving every other lane's kept rows intact.
#[test]
fn steer_taint_drops_only_the_tainted_lane_across_prefill_cancel_and_decode() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let long_a = ids(10_000, 1);
    let long_b = ids(8_000, 2);

    // 1) Mid-prompt taint + cancel on lane 0 while lane 1 already holds kept rows.
    let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
    let mut lanes = LaneLoop::new(&card);
    // Lane 1 finishes long_b so its kept rows are stored.
    lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 1).reused_tokens, 0);
    // Lane 0 starts reading long_a, reads 5 tiles, then live steering flips its dose.
    lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
    while card.tiles_of[0] < 5 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    lanes.steer_taint(0);
    // Cancel lane 0: must drop immediately without reading extra stop tiles and store 0 rows.
    let before = card.tiles_of[0];
    let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
    assert!(r.dones[0].1.stopped_by_cancel);
    assert_eq!(card.tiles_of[0], before, "tainted cancel must not read extra stop tiles");
    // Re-asking long_a on lane 0 reuses 0 rows.
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
    // Re-asking long_b on lane 1 still reuses all of lane 1's kept rows!
    lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0, "lane 1 kept rows must survive lane 0 taint");

    // 2) Mid-prompt taint + normal finish on lane 0 also stores 0 rows.
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    lanes.steer_taint(0);
    finish(&mut lanes, &mut card, 0);
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);

    // 3) Mid-decode taint on lane 0 clears lane 0's held rows while lane 1 stays intact.
    lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    lanes.steer_taint(0);
    finish(&mut lanes, &mut card, 0);
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
    lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0);
}

/// On drafting lanes with kept states (where target KV and drafter state share each kept slot),
/// shelves, and host RAM:
/// 1) A live dose change mid-prompt (including changing away and back to dose 0 so no mark
///    remains) must never publish any prompt or drafter state to the lane table, shelves, or
///    host RAM — whether the prompt finishes normally or is cancelled — while sibling lanes
///    keep their own states intact.
/// 2) A live dose change mid-decode clears the tainted lane's published prompt & drafter state
///    while preserving sibling lanes.
/// 3) Prompts saved under different dose marks never reuse each other across lanes, shelves,
///    or host RAM, while identical marks reuse cleanly.
#[test]
fn drafting_lanes_never_publish_or_reuse_mixed_or_mismatched_dose_states() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let long_a = ids(10_000, 11);
    let long_b = ids(8_000, 22);
    let dose_35 = ImageId { start: 0, len: 1, rows: 1, cols: 1, pixels: [0x35, 1] };
    let dose_m2 = ImageId { start: 0, len: 1, rows: 1, cols: 1, pixels: [0x20, 2] };

    // 3 drafting lanes (whole=true, like Qwen4 Direct multi-lane) with kept state slots, 1 shelf, and host RAM.
    let mut card = MockCard { kept: 3, apart: 2, whole: true, drafts: 3, shelves: (1, 16_384), ..MockCard::new(3, 40_960, true) };
    let hosts = card.hosts(64 << 20);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);

    let finish_any = |lanes: &mut LaneLoop, card: &mut MockCard, lane: usize| -> crate::engine::GenReport {
        for _ in 0..4000 {
            let r = lanes.step(card, vec![], &[], Default::default()).unwrap();
            if let Some((_, rep)) = r.dones.into_iter().find(|(l, _)| *l == lane) {
                return rep;
            }
        }
        panic!("lane {lane} did not finish");
    };

    // Lane 1 finishes long_b cleanly at dose_35 -> stored in lane 1's table + host RAM.
    card.start_fixed(1, 3.5, Some(dose_35));
    lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish_any(&mut lanes, &mut card, 1).reused_tokens, 0);

    // (a) Mid-prompt dose flip on lane 0 through real `LaneSteerState::note_live_dose`:
    // 0 -> 3.5 -> back to 0 (unmarked!), finishing normally.
    // Neither lane 0 nor lane 2 (nor host/shelves) may reuse any row of that mixed-dose prompt.
    card.start_fixed(0, 0.0, None);
    lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
    while card.tiles_of[0] < 4 {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    // Flip away to 3.5 via note_live_dose (taints lane 0 and clears its mark), then flip back to 0.
    assert!(card.live_dose(&mut lanes, 0, 3.5));
    assert_eq!((card.steer.active_dose(0), card.steer.mark(0)), (3.5, None));
    assert!(!card.live_dose(&mut lanes, 0, 3.5), "same dose must be a no-op");
    assert!(card.live_dose(&mut lanes, 0, 0.0));
    assert_eq!((card.steer.active_dose(0), card.steer.mark(0)), (0.0, None));
    finish_any(&mut lanes, &mut card, 0);
    for check_lane in [0usize, 2usize] {
        for (d, mark) in [(0.0, None), (3.5, Some(dose_35))] {
            card.start_fixed(check_lane, d, mark);
            lanes.step(&mut card, vec![ask(check_lane, &long_a, 2, true)], &[], Default::default()).unwrap();
            assert_eq!(
                finish_any(&mut lanes, &mut card, check_lane).reused_tokens,
                0,
                "mixed-dose prompt leaked into lane {check_lane} with mark {mark:?}"
            );
            // Clear newly published clean long_a from check_lane before the next probe.
            lanes.steer_taint(check_lane);
        }
    }

    // Verify note_live_dose cancels a pending Phase-1 Auto probe even on a 0 -> 0 live disable.
    card.steer.set_auto_probe(0, None, 100);
    assert_eq!(card.steer.auto_probe_row(0), Some(100));
    assert!(!card.live_dose(&mut lanes, 0, 0.0));
    assert_eq!(card.steer.auto_probe_row(0), None);

    // (b) Sibling lane 1's clean dose_35 state survived lane 0's taint and is reused ONLY under dose_35!
    card.start_fixed(2, 0.0, None);
    lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish_any(&mut lanes, &mut card, 2).reused_tokens, 0, "unsteered lane 2 reused dose_35 state");
    card.start_fixed(2, -2.0, Some(dose_m2));
    lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish_any(&mut lanes, &mut card, 2).reused_tokens, 0, "dose_m2 lane 2 reused dose_35 state");
    card.start_fixed(2, 3.5, Some(dose_35));
    lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert!(finish_any(&mut lanes, &mut card, 2).reused_tokens > 0, "matching dose_35 must reuse kept target+drafter state");

    // (c) Mid-decode live dose flip on lane 0 via note_live_dose drops lane 0's published state so
    // a later request on lane 0 (or lane 2) cannot reuse it, while lane 1's dose_35 state remains intact.
    let long_c = ids(9_000, 33);
    card.start_fixed(0, 0.0, None);
    lanes.step(&mut card, vec![ask(0, &long_c, 6, true)], &[], Default::default()).unwrap();
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    assert!(card.live_dose(&mut lanes, 0, 3.5));
    finish_any(&mut lanes, &mut card, 0);
    card.start_fixed(0, 0.0, None);
    lanes.step(&mut card, vec![ask(0, &long_c, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish_any(&mut lanes, &mut card, 0).reused_tokens, 0, "mid-decode tainted state leaked");
    card.start_fixed(1, 3.5, Some(dose_35));
    lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert!(finish_any(&mut lanes, &mut card, 1).reused_tokens > 0, "sibling lane 1 state lost after lane 0 decode taint");
}

/// No request goes on from a lane with a row that is not finite, wherever that row came from: a tile of its
/// prompt, one read behind a cancel, a step of its reply, or the row a step writes to a lane without a
/// request, which is cleared at once. The other lane keeps its rows.
#[test]
fn a_lane_with_a_row_that_is_not_finite_is_offered_to_nobody() {
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let (long, other) = (ids(10_000, 1), ids(8_000, 2));
    for (drafts, when) in [0, 3].into_iter().flat_map(|d| ["never", "tile", "cancel", "reply", "idle"].map(|w| (d, w))) {
        let mut card = MockCard { kept: 3, whole: true, drafts, ..MockCard::new(3, 40_960, true) };
        let hosts = card.hosts(64 << 20);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 1);
        lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
        while card.tiles_of[0] < 5 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        match when {
            "tile" => card.spoiled = vec![0],
            "cancel" => {
                card.spoiled = vec![0];
                lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
            }
            "reply" => {
                while lanes.slots[0].is_none() {
                    lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                }
                card.spoiled = vec![0];
            }
            _ => {}
        }
        if when != "cancel" {
            finish(&mut lanes, &mut card, 0);
        }
        assert_eq!(card.cleared, if when == "cancel" { vec![0] } else { vec![] }, "{when}: a lane that works is not cleared");
        if when == "idle" {
            lanes.step(&mut card, vec![ask(2, &ids(900, 7), 6, true)], &[], Default::default()).unwrap();
            while lanes.slots[2].is_none() {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            card.spoiled = vec![0];
            finish(&mut lanes, &mut card, 2);
            assert_eq!(card.cleared, [0]);
        }
        // (nor does it go to host memory)
        lanes.idle(&mut card, &mut || false).unwrap();
        for lane in [2, 0] {
            lanes.step(&mut card, vec![ask(lane, &long, 2, true)], &[], Default::default()).unwrap();
            let reused = finish(&mut lanes, &mut card, lane).reused_tokens;
            // (the second one goes on from the first, which read the prompt itself)
            assert_eq!(reused > 0, when == "never" || lane == 0, "{when}, {drafts} drafts, lane {lane}");
        }
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0, "{when}: the other lane keeps its rows");
    }
}

/// Finding 4: after a host-RAM cache hit on a lane, admitting another job on that lane and
/// tainting it before its first tile (skipping `reuse.begin`) must reset the per-request
/// prefix and host-tier stats so `prefix_stats_of` never reports the previous request's hit.
#[test]
fn tainted_lane_skipping_reuse_begin_resets_per_request_prefix_and_host_stats() {
    use crate::engine::qwen3::host_tier::Tier;
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let long_a = ids(3000, 11);
    let long_b = ids(3000, 22);
    let long_c = ids(3000, 33);

    let mut card = MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 8192, true) };
    let hosts = card.hosts(64 << 20);
    let mut lanes = LaneLoop::new(&card).with_host(hosts);

    // Save long_a to host memory via lane 0, evict lane 0 with long_b, then hit host memory with long_a.
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
    lanes.idle(&mut card, &mut || false).unwrap();
    lanes.step(&mut card, vec![ask(0, &long_b, 2, true)], &[], Default::default()).unwrap();
    assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
    lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
    let hit = finish(&mut lanes, &mut card, 0);
    assert!(hit.reused_tokens > 0, "expected host-RAM restore hit on lane 0");
    let before = lanes.prefix_stats_of(0).unwrap();
    assert!(before.last_reused_rows > 0);
    assert_eq!(before.tier().unwrap().tier, Tier::Host);

    // Admit a shorter prompt on lane 1 (so lane 1 takes the first turn) alongside long_c on
    // lane 0, then taint lane 0 BEFORE its first prompt tile runs so `LaneCard::begin` skips
    // `reuse.begin` and calls `reuse.forget(0)`.
    let short_other = ids(1500, 44);
    lanes
        .step(
            &mut card,
            vec![ask(1, &short_other, 2, true), ask(0, &long_c, 2, true)],
            &[],
            Default::default(),
        )
        .unwrap();
    lanes.steer_taint(0);
    let after_rep = finish(&mut lanes, &mut card, 0);
    assert_eq!(after_rep.reused_tokens, 0);
    let after = lanes.prefix_stats_of(0).unwrap();
    assert_eq!(after.last_reused_rows, 0, "stale last_reused_rows leaked from prior host hit");
    assert_eq!(after.last_prompt_rows, 0, "stale last_prompt_rows leaked from prior host hit");
    assert_eq!(after.last_lcp, 0, "stale last_lcp leaked from prior host hit");
    let tier = after.tier().unwrap();
    assert_eq!(tier.tier, Tier::Prefilled, "stale Host tier leaked from prior hit");
    assert_eq!(tier.restore_rows, 0);
    assert_eq!(tier.restore_bytes, 0);
}

/// Recheck Finding 2: if cancelling lane 0 triggers a device fault inside `lane_retired(0)`,
/// the cancel loop must abort immediately and never submit `prompt_tile`, `prompt_stopped`,
/// or `keep` for lane 1 in the same `step()` call.
#[test]
fn failed_lane_retire_aborts_cancel_loop_before_other_lanes_submit_device_work() {
    struct FaultOnRetire {
        inner: MockCard,
        fault_lane: usize,
        fault: Option<String>,
        stopped_after_fault: usize,
        keep_after_fault: usize,
        tiles_after_fault: usize,
    }
    impl LaneEngine for FaultOnRetire {
        fn lanes(&self) -> usize { self.inner.lanes() }
        fn max_ctx(&self) -> usize { self.inner.max_ctx() }
        fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
        fn method(&self) -> &'static str { self.inner.method() }
        fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
        fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
        fn tiled_rows(&self, len: usize) -> usize { self.inner.tiled_rows(len) }
        fn kept(&self) -> Option<Kept> { self.inner.kept() }
        fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
        fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
            if self.fault.is_some() {
                self.tiles_after_fault += 1;
            }
            self.inner.prompt_tile(lane, prompt, base, stride, keep)
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
            self.inner.prompt_done(lane, rows)
        }
        fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
        fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
            if self.fault.is_some() {
                self.stopped_after_fault += 1;
            }
            self.inner.prompt_stopped(lane)
        }
        fn keep(&mut self, slot: usize) -> Result<()> {
            if self.fault.is_some() {
                self.keep_after_fault += 1;
            }
            self.inner.keep(slot)
        }
        fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            self.inner.resume(lane, from, rows, slot)
        }
        fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
            self.inner.step_parked(tok_ids, cursors, parked, need_logits)
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
        fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
        fn tell(&mut self, event: LaneEvent<'_>) { self.inner.tell(event); }
        fn progress(&mut self) -> LaneProgress<'_> { self.inner.progress() }
        fn lane_retired(&mut self, lane: usize) {
            self.inner.lane_retired(lane);
            if lane == self.fault_lane {
                self.fault = Some("simulated H2D dose reset failure on retire".into());
            }
        }
        fn lane_fault(&self) -> Result<()> {
            if let Some(e) = &self.fault {
                return Err(e.clone().into());
            }
            Ok(())
        }
        fn release_step(&mut self) { self.inner.release_step(); }
        fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
    }
    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    let short_a = ids(100, 7);
    let long_b = ids(4000, 8);
    let mut card = FaultOnRetire {
        inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 8192, true) },
        fault_lane: 0,
        fault: None,
        stopped_after_fault: 0,
        keep_after_fault: 0,
        tiles_after_fault: 0,
    };
    let mut lanes = LaneLoop::new(&card);
    // Get lane 0 into decoding (`slots[0] = Some(...)`).
    lanes.step(&mut card, vec![ask(0, &short_a, 16, true)], &[], Default::default()).unwrap();
    while lanes.slots[0].is_none() {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    // Admit long_b on lane 1 and advance until it has completed >= 1 non-final tile (`begun=true`).
    lanes.step(&mut card, vec![ask(1, &long_b, 8, true)], &[], Default::default()).unwrap();
    while !lanes.tiles.as_ref().unwrap().pre[1].as_ref().is_some_and(|p| p.begun && p.done < p.rows) {
        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
    }
    // Cancel both lanes in one call: lane 0's `lane_retired(0)` faults; lane 1 must submit NO device work.
    let err = match lanes.step(&mut card, vec![], &[0, 1], Default::default()) {
        Err(e) => e,
        Ok(_) => panic!("expected step to fail after lane 0 retire faulted"),
    };
    assert!(err.to_string().contains("dose reset failure"), "{err}");
    assert_eq!(card.tiles_after_fault, 0, "lane 1 ran prompt_tile after lane 0 retire faulted");
    assert_eq!(card.stopped_after_fault, 0, "lane 1 ran prompt_stopped after lane 0 retire faulted");
    assert_eq!(card.keep_after_fault, 0, "lane 1 ran keep after lane 0 retire faulted");
}

/// Verifies shared 2-phase Mode::Auto in `LaneLoop`:
/// - Case A (verdict inside prefill tile, Gemma 4 / Qwen3): armed probe drops unsteered
///   staging, restarts THAT lane from row 0 with a steered mark, and completes while sibling
///   lane decodes uninterrupted; unarmed probe finishes with 0 restarts.
/// - Case B (verdict on last prompt token in `step_parked`, Muse Glimmer `back == 0`):
///   armed probe suppresses unsteered token 0, restarts THAT lane from row 0, and emits no
///   unsteered token while sibling lane emits normally.
#[test]
fn auto_steer_armed_restarts_prefill_while_sibling_decodes() {
    struct AutoCard {
        inner: MockCard,
        /// `Some((vrow, will_arm))` while lane is in Phase 1 probe.
        probe: [Option<(usize, bool)>; 2],
        armed_mark: [Option<ImageId>; 2],
        tile_calls: [usize; 2],
        verdict_calls: [usize; 2],
        tiled_all: bool,
    }
    impl LaneEngine for AutoCard {
        fn lanes(&self) -> usize { self.inner.lanes() }
        fn max_ctx(&self) -> usize { self.inner.max_ctx() }
        fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
        fn method(&self) -> &'static str { self.inner.method() }
        fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
        fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
        fn tiled_rows(&self, len: usize) -> usize {
            if self.tiled_all { len } else { len.saturating_sub(1) }
        }
        fn kept(&self) -> Option<Kept> { self.inner.kept() }
        fn marks(&self, lane: usize) -> Vec<ImageId> {
            self.armed_mark[lane].into_iter().collect()
        }
        fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
            self.tile_calls[lane] += 1;
            self.inner.prompt_tile(lane, prompt, base, stride, keep)
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> { self.inner.prompt_done(lane, rows) }
        fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
        fn keep(&mut self, slot: usize) -> Result<()> { self.inner.keep(slot) }
        fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            self.inner.resume(lane, from, rows, slot)
        }
        fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
            self.inner.step_parked(tok_ids, cursors, parked, need_logits)
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
        fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
        fn progress(&mut self) -> LaneProgress<'_> { self.inner.progress() }
        fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
        fn lane_retired(&mut self, lane: usize) {
            self.probe[lane] = None;
            self.armed_mark[lane] = None;
            self.inner.lane_retired(lane);
        }
        fn auto_probe_row(&self, lane: usize) -> Option<usize> {
            self.probe[lane].map(|(r, _)| r)
        }
        fn resolve_auto_verdict(
            &mut self,
            lane: usize,
            _from_tile: Option<(usize, usize)>,
        ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
            let (_, will_arm) = self.probe[lane].take().unwrap();
            self.verdict_calls[lane] += 1;
            if will_arm {
                self.armed_mark[lane] = Some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [99, 77] });
            }
            Ok(Some(crate::engine::direct_steer::AutoVerdict::test(
                will_arm,
                if will_arm { 1.0 } else { 0.0 },
            )))
        }
        fn tell(&mut self, event: LaneEvent<'_>) { self.inner.tell(event); }
        fn release_step(&mut self) { self.inner.release_step(); }
        fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
    }

    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    // Test BOTH Case A (tiled_all = true: Gemma 4 / Qwen3) and Case B (tiled_all = false: Muse Glimmer).
    for tiled_all in [true, false] {
        let p_arm = ids(100, 1);
        let p_unarm = ids(100, 2);
        let mut card = AutoCard {
            inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 4096, true) },
            probe: [Some((p_arm.len() - 1, true)), Some((p_unarm.len() - 1, false))],
            armed_mark: [None, None],
            tile_calls: [0, 0],
            verdict_calls: [0, 0],
            tiled_all,
        };
        let mut lanes = LaneLoop::new(&card);
        let mut verdicts = Vec::new();
        let mut toks = [Vec::new(), Vec::new()];
        let mut dones = [false, false];
        let r0 = lanes.step(
            &mut card,
            vec![ask(0, &p_arm, 3, true), ask(1, &p_unarm, 3, true)],
            &[],
            Default::default(),
        ).unwrap();
        verdicts.extend(r0.steer_verdicts);
        for (l, t) in r0.tokens { toks[l].push(t); }
        for (l, _) in r0.dones { dones[l] = true; }
        for _ in 0..40 {
            if dones[0] && dones[1] { break; }
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            verdicts.extend(r.steer_verdicts);
            for (l, t) in r.tokens { toks[l].push(t); }
            for (l, _) in r.dones { dones[l] = true; }
        }
        assert_eq!(dones, [true, true], "tiled_all={tiled_all}");
        assert_eq!(card.verdict_calls, [1, 1], "each auto lane evaluates verdict exactly once (tiled_all={tiled_all})");
        assert_eq!(card.tile_calls[0], 2, "armed lane must re-prefill once (tiled_all={tiled_all})");
        assert_eq!(card.tile_calls[1], 1, "unarmed lane must NOT re-prefill (tiled_all={tiled_all})");
        assert_eq!(toks[0].len(), 3, "armed lane must emit exactly max_new tokens (no leaked unsteered token 0, tiled_all={tiled_all})");
        assert_eq!(toks[1].len(), 3, "unarmed lane must emit exactly max_new tokens (tiled_all={tiled_all})");
        assert!(
            verdicts.iter().any(|&(l, v)| l == 0 && v.armed)
                && verdicts.iter().any(|&(l, v)| l == 1 && !v.armed),
            "verdicts={verdicts:?}"
        );
    }

    // Verify back > 0 when an unsteered prefix longer than verdict_row is already cached:
    // reuse MUST be gated before bring/begin so verdict_row executes fresh (reused == 0),
    // arms, and re-prefills with the steered mark.
    let p_long = ids(1200, 7);
    let mut card = AutoCard {
        inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(1, 4096, true) },
        probe: [None, None],
        armed_mark: [None, None],
        tile_calls: [0, 0],
        verdict_calls: [0, 0],
        tiled_all: true,
    };
    let mut lanes = LaneLoop::new(&card);
    // Prime lane 0 with unsteered 1200-token prompt (caches 1024 rows across 2 tiles).
    let _ = lanes.step(&mut card, vec![ask(0, &p_long, 1, true)], &[], Default::default()).unwrap();
    for _ in 0..20 {
        let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        if !r.dones.is_empty() { break; }
    }
    // Now run same prompt with auto verdict_row = 100 (back > 0, well below 1024 cached rows).
    card.probe[0] = Some((100, true));
    card.tile_calls[0] = 0;
    let mut saw_verdict = None;
    let mut report = None;
    let r0 = lanes.step(&mut card, vec![ask(0, &p_long, 1, true)], &[], Default::default()).unwrap();
    if let Some(&(_, v)) = r0.steer_verdicts.first() { saw_verdict = Some(v.armed); }
    for _ in 0..30 {
        let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        if let Some(&(_, v)) = r.steer_verdicts.first() { saw_verdict = Some(v.armed); }
        if let Some((_, rep)) = r.dones.into_iter().next() {
            report = Some(rep);
            break;
        }
    }
    assert_eq!(saw_verdict, Some(true), "back > 0 probe must still run fresh and arm despite cached prefix > vrow");
    assert_eq!(card.verdict_calls[0], 1);
    assert_eq!(report.unwrap().reused_tokens, 0, "armed Phase 2 must not reuse unsteered rows");
}

#[test]
fn auto_steer_with_lane_taps_isolates_events_and_verdicts() {
    use crate::engine::direct_batch_worker::lane_refusal;
    use crate::steer::{Ask, Mode, Request};
    use crate::nic::insight::InsightTap;

    // Verify lane_refusal permits Mode::Auto + InsightTap together when tapped && steered.
    let mut p = GenParams { max_new: 4, ..Default::default() };
    p.steer = Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None })));
    p.insight = Some(InsightTap::new());
    assert!(lane_refusal("Gemma 4", 64, 4096, &p, &[], true, true).is_none());

    struct TappedAutoCard {
        inner: MockCard,
        probe: [Option<(usize, bool)>; 2],
        armed_mark: [Option<ImageId>; 2],
        begins: [usize; 2],
        ends: [usize; 2],
        restarts: [usize; 2],
        lost: [usize; 2],
        staged: [Vec<usize>; 2],
        wrote_prompt: [usize; 2],
        wrote_reply: [usize; 2],
        tiled_all: bool,
    }
    impl LaneEngine for TappedAutoCard {
        fn lanes(&self) -> usize { 2 }
        fn max_ctx(&self) -> usize { self.inner.max_ctx() }
        fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
        fn method(&self) -> &'static str { self.inner.method() }
        fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
        fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
        fn tiled_rows(&self, len: usize) -> usize {
            if self.tiled_all { len } else { len.saturating_sub(1) }
        }
        fn kept(&self) -> Option<Kept> { self.inner.kept() }
        fn marks(&self, lane: usize) -> Vec<ImageId> {
            self.armed_mark[lane].into_iter().collect()
        }
        fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
            self.inner.prompt_tile(lane, prompt, base, stride, keep)
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> { self.inner.prompt_done(lane, rows) }
        fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
        fn keep(&mut self, slot: usize) -> Result<()> { self.inner.keep(slot) }
        fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            self.inner.resume(lane, from, rows, slot)
        }
        fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
            self.inner.step_parked(tok_ids, cursors, parked, need_logits)
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
        fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
        fn progress(&mut self) -> LaneProgress<'_> { self.inner.progress() }
        fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
        fn lane_retired(&mut self, lane: usize) {
            self.probe[lane] = None;
            self.armed_mark[lane] = None;
            self.inner.lane_retired(lane);
        }
        fn auto_probe_row(&self, lane: usize) -> Option<usize> {
            self.probe[lane].map(|(r, _)| r)
        }
        fn resolve_auto_verdict(
            &mut self,
            lane: usize,
            _from_tile: Option<(usize, usize)>,
        ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
            let (_, will_arm) = self.probe[lane].take().unwrap();
            if will_arm {
                self.armed_mark[lane] = Some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [42, 7] });
            }
            Ok(Some(crate::engine::direct_steer::AutoVerdict::test(
                will_arm,
                if will_arm { 1.0 } else { 0.0 },
            )))
        }
        fn tell(&mut self, event: LaneEvent<'_>) {
            match event {
                LaneEvent::Begins { lane, .. } => self.begins[lane] += 1,
                LaneEvent::Ends { lane, restarting } => {
                    self.ends[lane] += 1;
                    self.restarts[lane] += usize::from(restarting);
                }
                LaneEvent::Lost { lane } => self.lost[lane] += 1,
                LaneEvent::Staged { lane, rows } => self.staged[lane].push(rows),
                LaneEvent::Wrote(items) => {
                    for s in items {
                        if s.reply {
                            self.wrote_reply[s.lane] += s.rows;
                        } else {
                            self.wrote_prompt[s.lane] += s.rows;
                        }
                    }
                }
                _ => {}
            }
            self.inner.tell(event);
        }
        fn release_step(&mut self) { self.inner.release_step(); }
        fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
    }

    let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
    for tiled_all in [true, false] {
        let p0 = ids(100, 11);
        let p1 = ids(100, 12);
        let mut card = TappedAutoCard {
            inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 4096, true) },
            probe: [Some((p0.len() - 1, true)), Some((p1.len() - 1, false))],
            armed_mark: [None, None],
            begins: [0, 0],
            ends: [0, 0],
            restarts: [0, 0],
            lost: [0, 0],
            staged: [Vec::new(), Vec::new()],
            wrote_prompt: [0, 0],
            wrote_reply: [0, 0],
            tiled_all,
        };
        let mut lanes = LaneLoop::new(&card);
        let mut a0 = ask(0, &p0, 3, true);
        a0.params.insight = Some(InsightTap::new());
        let mut a1 = ask(1, &p1, 3, true);
        a1.params.insight = Some(InsightTap::new());
        let mut dones = [false, false];
        let r0 = lanes.step(&mut card, vec![a0, a1], &[], Default::default()).unwrap();
        for (l, _) in r0.dones { dones[l] = true; }
        for _ in 0..40 {
            if dones[0] && dones[1] { break; }
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            for (l, _) in r.dones { dones[l] = true; }
        }
        assert_eq!(dones, [true, true], "tiled_all={tiled_all}");
        // Armed lane 0 must emit Ends + Lost and re-begin taps cleanly for Phase 2;
        // unarmed lane 1 begins once and never emits Lost.
        assert_eq!(card.begins, [2, 1], "tiled_all={tiled_all}");
        assert_eq!(card.ends, [2, 1], "tiled_all={tiled_all}");
        assert_eq!(card.restarts, [1, 0], "tiled_all={tiled_all}");
        assert_eq!(card.lost, [1, 0], "tiled_all={tiled_all}");
        if tiled_all {
            // Case A: armed probe tile must NOT emit Staged before restart, so only Phase 2 stages.
            assert_eq!(card.staged[0], vec![100], "armed lane 0 must stage only Phase 2");
            assert_eq!(card.staged[1], vec![100], "unarmed lane 1 stages once");
        } else {
            // Case B: armed probe step_parked row must NOT be reported in LaneEvent::Wrote.
            assert_eq!(card.wrote_prompt[0], 1, "armed lane 0 must report only Phase 2 prompt row");
            assert_eq!(card.wrote_prompt[1], 1, "unarmed lane 1 reports its 1 prompt row");
        }
        assert_eq!(card.wrote_reply, [2, 2], "both lanes report exact reply rows (max_new - 1, tiled_all={tiled_all})");
    }
}

#[test]
fn staging_reuses_pitched_transfer_plan_and_keeps_muse_linear_fallback() {
    use g2cf_exec::arena::CACHE_LINE;

    const MIB: u64 = 1 << 20;
    let mut hbm = Arena::hbm(0x1001_6001_0000_0000, 16 << 30).unwrap();
    let slab = hbm.persistent(6 << 30, CACHE_LINE).unwrap();
    let own = hbm.persistent(6 << 30, CACHE_LINE).unwrap();
    let outside = hbm.persistent(4 * MIB, CACHE_LINE).unwrap();

    // 8 evenly spaced pairs with asymmetric pitches (side 0 pitch 4 MiB, side 1 pitch 2 MiB) -> 1 pitched transfer.
    let pairs: Vec<(Span, Span)> = (0..8u64)
        .map(|i| (slab.subspan(i * (4 * MIB), MIB).unwrap(), own.subspan(i * (2 * MIB), MIB).unwrap()))
        .collect();
    let pitched = StagePairs {
        save: vec![pairs.clone()],
        load: vec![pairs.clone()],
        chunks: vec![pairs.clone(), pairs.clone()],
        spared: pairs.clone(),
        within: Some([slab, own]),
    };
    assert_eq!(copy_pages(&pairs, Some([slab, own])).unwrap(), 1);
    assert_eq!(pitched.pages().unwrap(), 1 + 1 + 2 * (2 + 1));

    // Separate linear fallback (`within: None`, used by Muse Glimmer) keeps one linear copy per pair.
    let linear = StagePairs { within: None, ..pitched };
    assert_eq!(copy_pages(&pairs, None).unwrap(), 8);
    assert_eq!(linear.pages().unwrap(), 8 + 8 + 2 * (16 + 8));

    // Out-of-range move inside a pitched staging list is rejected as a hard failure.
    let mut bad = pairs.clone();
    bad.push((outside.subspan(0, MIB).unwrap(), own.subspan(16 * MIB, MIB).unwrap()));
    assert!(copy_pages(&bad, Some([slab, own])).is_err());

    // Legal move beyond the strict 4 GiB extent splits cleanly rather than failing.
    let wide = vec![
        (slab.subspan(0, CACHE_LINE).unwrap(), own.subspan(0, CACHE_LINE).unwrap()),
        (slab.subspan((1u64 << 32) - CACHE_LINE, CACHE_LINE).unwrap(), own.subspan(CACHE_LINE, CACHE_LINE).unwrap()),
    ];
    assert_eq!(copy_pages(&wide, Some([slab, own])).unwrap(), 2);
}
