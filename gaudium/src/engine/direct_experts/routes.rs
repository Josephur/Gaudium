//! The route words of a session's programs, shared by the families that route experts.
//!
//! The firmware reads one word for every MME descriptor of a program that routes, plain ones too,
//! and leaves a plain one as it is when its word is zero.
use super::Result;
use crate::engine::{
    insight::direct::VerifiedArcs,
    qwen4::direct::nic_profile,
    shared::lease::Lease,
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    runtime::dag::{CompactSetupPolicy, DagCandidate, DagSession, ResidentBuffer},
};
use std::{collections::BTreeMap, path::PathBuf};

/// Bytes of the route words a session keeps for its programs (the SDK's own pool).
pub(crate) const ROUTE_ARENA: u64 = 1 << 20;

/// How the refusal of a program reads for which no words are left.
pub(crate) const NO_WORDS: &str = "route words for the experts' programs";

/// `s`, just opened, as every session that routes experts starts. Each of them passes here.
///
/// The SDK's own setup would end a list of slots early whose last ones are empty, in the programs
/// where it expects a gain. Qwen4 on one lane and Inkling 2 gained nothing by it on the card, so it
/// stays off for every model until a measurement on that model shows a gain.
// TODO(proof #1217): no program of an engine is prepared while a routed session still has
// the SDK's own setup.
pub(crate) fn opened(s: DagSession) -> Result<DagSession> {
    let mut s = crate::engine::direct_hbm::on_its_card(s)?;
    s.set_compact_setup_policy(setup(s.compact_setup_policy()))?;
    Ok(s)
}

/// `policy` for an owner that runs many programs one behind the other: a program's run table starts
/// at the slot the firmware's counter stands on. Otherwise an empty run sets that counter back before
/// most programs, which is the only thing [`DagSession::run_sequence`] saves over single runs. So the
/// owner keeps its checks between two programs.
// TODO(proof #1217): every option but the start slot stays as it was opened.
fn continued(policy: CompactSetupPolicy) -> CompactSetupPolicy {
    CompactSetupPolicy { allow_nonzero_initial_cursor: true, ..policy }
}

fn setup(sdk: CompactSetupPolicy) -> CompactSetupPolicy {
    CompactSetupPolicy { end_trains_early: false, end_fused_trains_early: false, ..sdk }
}

/// The images of an owner that routes experts: the G2R1 Reports MME image, and in one folder with it
/// maybe the NIC image, which only idles for an owner without taps.
pub(crate) struct Images {
    /// The staged profile that holds both.
    nic: Option<PathBuf>,
}

/// Checks whether either the G2R1 `SramB` (`0x7fff`) or `Reports` (`0x7ff`) MME image is staged.
pub(crate) fn dag_routed_preflight() -> Result<()> {
    g2cf_exec::runtime::dag_sram_b_preflight()
        .or_else(|_| g2cf_exec::runtime::dag_report_preflight())
}

impl Images {
    /// The images of `named`, or those this process was started on. They are checked here, before the
    /// load waits for the card.
    // TODO(proof #1217): an owner that routes experts opens on the images checked here.
    pub(crate) fn checked(named: Option<PathBuf>) -> Result<Self> {
        let nic = named.or_else(crate::engine::direct_owner::staged_profile).filter(|p| nic_profile::holds_nic(p));
        match &nic {
            Some(root) => nic_profile::check_worker_reports(root),
            None => dag_routed_preflight(),
        }
        .map_err(|e| format!("a Direct model with routed experts runs the G2R1 Reports MME image (docs/g2cfirm.md). That image is not in the released packages, so a machine that has only a package cannot run this model: {e}"))?;
        Ok(Self { nic })
    }

    /// Checks what [`Self::open`] asks of the environment of this process, without a card.
    // TODO(proof #1217): images that pass here pass every check of [`Self::open`] ahead of the card.
    pub(crate) fn check_active(&self) -> Result<()> {
        // (without a profile the environment is all that `checked` read)
        self.nic.as_deref().map_or(Ok(()), nic_profile::preflight_worker)
    }

    /// Opens the card with the first of `sizes` it has room for. Whoever takes the session starts its
    /// reports ([`super::reports::Counters::begin`]) and closes it by [`super::reports::close`].
    pub(crate) fn open(&self, sizes: &[DagCandidate], lease: &Lease, arcs: &VerifiedArcs) -> Result<DagSession> {
        let mut s = match &self.nic {
            Some(root) => nic_profile::open_choosing(root, sizes, lease, arcs)?,
            None if g2cf_exec::runtime::dag_sram_b_preflight().is_ok() => {
                opened(DagSession::open_compact_mme_sram_b_choosing(sizes)?.0)?
            }
            None => opened(DagSession::open_compact_mme_reports_choosing(sizes)?.0)?,
        };
        s.set_compact_setup_policy(continued(s.compact_setup_policy()))?;
        Ok(s)
    }
}

/// The route words of the programs. Programs with the same descriptors in the same order share
/// theirs: one program runs at a time, and each writes the words of its own routed descriptors
/// before it reads them.
#[derive(Default)]
pub(crate) struct Routes {
    storage: Option<Span>,
    /// The same memory as the session writes it (none: the words never run).
    buffer: Option<ResidentBuffer>,
    taken: u64,
    /// By the plain and routed descriptors in turn: the first word, the bytes and the programs that
    /// use them.
    tables: BTreeMap<Vec<u32>, (u64, u64, usize)>,
    /// Bytes [`Routes::released`] gave back, by their first one.
    free: BTreeMap<u64, u64>,
    /// By the routed descriptors of a program with one run of them: the plain ones there is room
    /// for before and behind, and the first word of the room. Each user has its own.
    around: BTreeMap<(RouteUser, u32), [u64; 3]>,
    /// Growable `[lead, cap_routed, at]` slab per user for programs whose routed run sits at the
    /// end (`behind == 0`), so ragged sweeps share one bounded slab regardless of `routed` count.
    trailing: BTreeMap<RouteUser, [u64; 3]>,
    /// Growable `[cap_words, at]` staging slab per user for multi-chunk route tables written once
    /// by the pre-routing planner and copied per chunk into `trailing` via eDMA.
    staging: BTreeMap<RouteUser, [u64; 2]>,
    user: RouteUser,
}

/// Whose programs [`Routes::around`] gives words to. A pass may write its words in one program and
/// read them in later ones, so work that runs between the programs of a pass needs words of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RouteUser {
    #[default]
    Whole,
    /// Steps let in between the programs of a prompt tile.
    Between,
}

impl Routes {
    pub(crate) fn new(storage: Span) -> Self {
        Self { storage: Some(storage), ..Self::default() }
    }

    /// The cleared words of a session: those of plain descriptors are read too, and stay zero.
    pub(crate) fn open(s: &mut DagSession) -> Result<Self> {
        let words = s.alloc_compact_routes(ROUTE_ARENA)?;
        s.upload(words, &vec![0; ROUTE_ARENA as usize])?;
        if s.download(words)?.iter().any(|&b| b != 0) {
            return Err("route words not cleared".into());
        }
        Ok(Self { buffer: Some(words), ..Self::new(words.span()) })
    }

    /// The first byte of the words of a program with these descriptors, plain and routed in turn.
    // TODO(proof #1217): two programs share words only if every word is plain in both or
    // routed in both, so the word of a plain descriptor is never written.
    pub(crate) fn table(&mut self, shape: Vec<u32>) -> Result<u64> {
        if let Some(t) = self.tables.get_mut(&shape) {
            t.2 += 1;
            return Ok(t.0);
        }
        let bytes = (4 * shape.iter().map(|&n| u64::from(n)).sum::<u64>()).next_multiple_of(CACHE_LINE);
        let at = match self.free.iter().find(|f| *f.1 >= bytes).map(|(&at, &n)| (at, n)) {
            Some((at, n)) => {
                self.free.remove(&at);
                if n > bytes {
                    self.free.insert(at + bytes, n - bytes);
                }
                at
            }
            None => {
                let end = self.taken + bytes;
                if end > self.storage.map_or(ROUTE_ARENA, |s| s.bytes()) {
                    return Err(format!("{end} bytes of {NO_WORDS}").into());
                }
                std::mem::replace(&mut self.taken, end)
            }
        };
        self.tables.insert(shape, (at, bytes, 1));
        Ok(at)
    }

    /// Takes back the words at `at` ([`Routes::table`]) of a program that is released, and clears them
    /// when it was the last one with them: the next program may have plain descriptors there.
    pub(crate) fn release(&mut self, s: &mut DagSession, at: u64) -> Result<()> {
        match (self.released(at), self.buffer) {
            (Some(gone), Some(all)) => s.upload_range(all, gone.address() - all.address(), &vec![0; gone.bytes() as usize]),
            _ => Ok(()),
        }
    }

    /// Takes note that a program with the words at `at` is gone: the bytes no other uses.
    // TODO(proof #1217): bytes are given back once no program is left that reads them, and
    // no two tables or free pieces ever meet.
    fn released(&mut self, at: u64) -> Option<Span> {
        let shape = self.tables.iter().find(|t| t.1.0 == at)?.0.clone();
        let t = self.tables.get_mut(&shape)?;
        t.2 -= 1;
        if t.2 > 0 {
            return None;
        }
        let (at, bytes, _) = self.tables.remove(&shape)?;
        let (mut from, mut to) = (at, at + bytes);
        if let Some((&before, &n)) = self.free.range(..at).next_back().filter(|(a, n)| *a + *n == at) {
            self.free.remove(&before);
            (from, to) = (before, before + n + bytes);
        }
        if let Some(n) = self.free.remove(&to) {
            to += n;
        }
        if to == self.taken { self.taken = from } else { self.free.insert(from, to - from); }
        self.storage.and_then(|s| s.subspan(at, bytes).ok())
    }

    /// Gives the words of the programs that follow to `user`, and says who had them before.
    pub(crate) fn hand_to(&mut self, user: RouteUser) -> RouteUser {
        std::mem::replace(&mut self.user, user)
    }

    /// As [`Routes::table`], for a program with one run of routed descriptors: every program of the
    /// same user with `routed` of them shares that run's words, however many plain ones are before
    /// and behind.
    // TODO(proof #1217): the words before and behind the run are plain in every program
    // that shares it, so none of them is ever written. Two users never share a word.
    pub(crate) fn around(&mut self, before: u32, routed: u32, behind: u32) -> Result<u64> {
        let line = CACHE_LINE / 4;
        let need = [before, behind].map(|n| u64::from(n).next_multiple_of(line));
        let key = (self.user, routed);
        let room = self.around.get(&key).copied();
        if let Some([lead, tail, at]) = room {
            if lead >= need[0] && tail >= need[1] {
                return Ok(at + 4 * (lead - u64::from(before)));
            }
        }
        let room = room.unwrap_or_default();
        // Twice what was too short, so that growing programs take few new places.
        let [lead, tail] = [0, 1].map(|i| if need[i] > room[i] { need[i].max(2 * room[i]).max(line) } else { room[i] });
        let end = self.taken + (4 * (lead + u64::from(routed) + tail)).next_multiple_of(CACHE_LINE);
        if end > self.storage.map_or(ROUTE_ARENA, |s| s.bytes()) {
            return Err(format!("{end} bytes of {NO_WORDS}").into());
        }
        self.around.insert(key, [lead, tail, self.taken]);
        self.taken = end;
        self.around(before, routed, behind)
    }

    /// As [`Routes::around`] when `behind == 0`: every program of the same user whose routed
    /// descriptors sit at the end of the program shares one growable `[lead | cap_routed]` slab,
    /// regardless of its exact `routed` count.
    // TODO(proof #1217): `[at .. at + 4 * lead)` is never written by any program (plain
    // descriptors only), `[at + 4 * lead .. at + 4 * (lead + cap_routed))` is never read as a
    // plain descriptor because `behind == 0`, outgrown slabs allocate fresh room at `self.taken`
    // without mutating old plain prefixes, and two users never share a word.
    pub(crate) fn trailing(&mut self, before: u32, routed: u32) -> Result<u64> {
        let line = CACHE_LINE / 4;
        let need = [before, routed].map(|n| u64::from(n).next_multiple_of(line));
        let key = self.user;
        let room = self.trailing.get(&key).copied();
        if let Some([lead, cap_routed, at]) = room {
            if lead >= need[0] && cap_routed >= need[1] {
                return Ok(at + 4 * (lead - u64::from(before)));
            }
        }
        let prev = room.unwrap_or_default();
        let seeds = [128u64.max(line), 8_192u64.max(line)];
        let grown = [0, 1].map(|i| {
            if need[i] > prev[i] {
                need[i].max(2 * prev[i]).max(seeds[i])
            } else {
                prev[i].max(seeds[i])
            }
        });
        let exact = [0, 1].map(|i| need[i].max(prev[i]).max(line));
        let limit = self.storage.map_or(ROUTE_ARENA, |s| s.bytes());
        let bytes_of = |dims: [u64; 2]| {
            dims[0]
                .checked_add(dims[1])
                .and_then(|w| w.checked_mul(4))
                .map(|b| b.next_multiple_of(CACHE_LINE))
        };
        let [lead, cap_routed, bytes] = match bytes_of(grown)
            .and_then(|b| self.taken.checked_add(b).map(|end| (b, end)))
            .filter(|&(_, end)| end <= limit)
        {
            Some((b, _)) => [grown[0], grown[1], b],
            None => {
                let b = bytes_of(exact).ok_or_else(|| format!("overflow in {NO_WORDS}"))?;
                let end = self
                    .taken
                    .checked_add(b)
                    .ok_or_else(|| format!("overflow in {NO_WORDS}"))?;
                if end > limit {
                    return Err(format!("{end} bytes of {NO_WORDS}").into());
                }
                [exact[0], exact[1], b]
            }
        };
        let at = self.taken;
        self.taken += bytes;
        self.trailing.insert(key, [lead, cap_routed, at]);
        Ok(at + 4 * (lead - u64::from(before)))
    }

    /// Growable 128-byte-aligned staging slab inside the route arena for multi-chunk route words
    /// written once by a pre-routing kernel and copied per chunk into [`Self::trailing`]. Never
    /// bound directly as a `CompactTrain::routes()` span, and strictly disjoint from [`Self::table`],
    /// [`Self::around`], and [`Self::trailing`].
    // TODO(proof #1217): `[at .. at + bytes)` is 128-byte aligned, has `bytes >= 4 * words`,
    // never overlaps any `trailing`, `around`, or `tables` span, and never exceeds the route arena.
    pub(crate) fn staging(&mut self, words: u32) -> Result<Span> {
        let line = CACHE_LINE / 4;
        let need = u64::from(words).max(1).next_multiple_of(line);
        let key = self.user;
        let storage = self.storage()?;
        if let Some([cap_words, at]) = self.staging.get(&key).copied() {
            if cap_words >= need {
                let bytes = (4 * need).next_multiple_of(CACHE_LINE);
                return Ok(storage.subspan(at, bytes)?);
            }
        }
        let prev = self.staging.get(&key).map_or(0, |r| r[0]);
        let seed = 8_192u64.max(line);
        let grown = need.max(2 * prev).max(seed);
        let limit = storage.bytes();
        let bytes_of = |w: u64| w.checked_mul(4).map(|b| b.next_multiple_of(CACHE_LINE));
        let (cap_words, bytes) = match bytes_of(grown)
            .and_then(|b| self.taken.checked_add(b).map(|end| (b, end)))
            .filter(|&(_, end)| end <= limit)
        {
            Some((b, _)) => (grown, b),
            None => {
                let b = bytes_of(need).ok_or_else(|| format!("overflow in {NO_WORDS}"))?;
                let end = self
                    .taken
                    .checked_add(b)
                    .ok_or_else(|| format!("overflow in {NO_WORDS}"))?;
                if end > limit {
                    return Err(format!("{end} bytes of {NO_WORDS}").into());
                }
                (need, b)
            }
        };
        let at = self.taken;
        self.taken += bytes;
        self.staging.insert(key, [cap_words, at]);
        let req_bytes = (4 * need).next_multiple_of(CACHE_LINE);
        Ok(storage.subspan(at, req_bytes)?)
    }

    /// Bytes reserved in the route arena so far.
    pub(crate) fn taken_bytes(&self) -> u64 {
        self.taken
    }

    /// The memory of the words, or a stand-in for a lowering to count or compare, never to run.
    pub(crate) fn storage(&self) -> Result<Span> {
        match self.storage {
            Some(s) => Ok(s),
            None => self.stand_in(),
        }
    }

    /// Backing buffer when opened on a live device session (read-only diagnostic downloads).
    pub(crate) fn buffer(&self) -> Option<ResidentBuffer> {
        self.buffer
    }

    /// As many bytes where no plan and no session has any.
    pub(crate) fn stand_in(&self) -> Result<Span> {
        Ok(Arena::hbm(0x1001_60f0_0000_0000, self.storage.map_or(ROUTE_ARENA, |s| s.bytes()))?.backing())
    }

    /// The bytes the programs so far take.
    #[cfg(test)]
    pub(crate) fn taken(&self) -> u64 {
        self.taken
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No engine opens a session that routes experts without [`opened`], or turns the option on
    /// afterwards. The card tests of the encoders open theirs as the SDK does.
    #[test]
    fn a_list_with_empty_slots_never_ends_early() {
        let own = CompactSetupPolicy::default();
        for sdk in [own, CompactSetupPolicy { end_trains_early: true, end_fused_trains_early: true, ..own }] {
            assert_eq!(setup(sdk), CompactSetupPolicy { end_trains_early: false, end_fused_trains_early: false, ..own });
        }
        let mut dirs = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine")];
        let mut opens = 0;
        while let Some(dir) = dirs.pop() {
            for path in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") && !path.ends_with("card_tests.rs") && !path.ends_with("direct_experts/routes.rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    assert!(!text.contains("end_trains_early") && !text.contains("end_fused_trains_early"), "{path:?}");
                    for line in text.lines().filter(|l| l.contains("DagSession::open_compact_mme")) {
                        assert!(line.contains("opened"), "{path:?}: {line}");
                        opens += 1;
                    }
                    if text.contains("custom::open_dag") {
                        assert!(text.contains("routes::opened(session)"), "{path:?}");
                        opens += 1;
                    }
                }
            }
        }
        assert!(opens >= 5, "found only {opens}");
    }

    #[test]
    fn a_table_goes_on_from_the_counter_and_no_other_option_changes() {
        for sdk in [CompactSetupPolicy::NONE, CompactSetupPolicy::default(), setup(CompactSetupPolicy::default())] {
            let ours = continued(sdk);
            assert!(ours.allow_nonzero_initial_cursor);
            assert_eq!(CompactSetupPolicy { allow_nonzero_initial_cursor: sdk.allow_nonzero_initial_cursor, ..ours }, sdk);
        }
    }

    #[test]
    fn the_words_of_released_programs_serve_the_next() {
        let storage = Arena::hbm(0x1001_6000_0000_0000, ROUTE_ARENA).unwrap().backing();
        let mut r = Routes::new(storage);
        let line = CACHE_LINE as u32 / 4;
        let [a, b, c] = [1, 2, 3].map(|n| r.table(vec![n * line, 1]).unwrap());
        assert_eq!((a, b, c), (0, 2 * CACHE_LINE, 5 * CACHE_LINE));
        // two programs of one shape: the words go with the second
        assert_eq!(r.table(vec![2 * line, 1]).unwrap(), b);
        assert!(r.released(b).is_none());
        let gone = r.released(b).unwrap();
        assert_eq!((gone.address() - storage.address(), gone.bytes()), (b, 3 * CACHE_LINE));
        assert!(r.released(b).is_none(), "no program has them");
        assert_eq!(r.table(vec![line, 1, 1]).unwrap(), b);
        // pieces that meet are one again, and the last one goes back to the end
        assert!(r.released(a).is_some() && r.released(b).is_some());
        assert_eq!(r.table(vec![4 * line, 1]).unwrap(), a);
        assert!(r.released(a).is_some() && r.released(c).is_some());
        assert_eq!((r.taken(), r.free.len()), (0, 0));
        let words = ROUTE_ARENA as u32 / 4;
        assert!(r.table(vec![words, 1]).unwrap_err().to_string().contains(NO_WORDS));
        assert_eq!(r.table(vec![words]).unwrap(), 0);
    }

    #[test]
    fn steps_inside_a_tile_have_words_of_their_own() {
        let mut r = Routes::default();
        let tile = r.around(100, 384, 50).unwrap();
        assert_eq!(r.hand_to(RouteUser::Between), RouteUser::Whole);
        let step = r.around(100, 384, 50).unwrap();
        let bytes = 4 * (100 + 384 + 50);
        assert!(step >= tile + bytes || tile >= step + bytes);
        assert_eq!(r.around(100, 384, 50).unwrap(), step);
        assert_eq!(r.hand_to(RouteUser::Whole), RouteUser::Between);
        assert_eq!(r.around(100, 384, 50).unwrap(), tile);
    }

    #[test]
    fn programs_of_one_pass_share_its_words() {
        let mut r = Routes::default();
        let run = |r: &mut Routes, before: u32, behind: u32| r.around(before, 384, behind).unwrap() + 4 * u64::from(before);
        let first = run(&mut r, 100, 50);
        for (before, behind) in [(0, 0), (100, 64), (97, 1), (128, 50)] {
            assert_eq!(run(&mut r, before, behind), first);
        }
        // A longer program has words of its own, which the shorter ones then share.
        let long = run(&mut r, 5000, 10);
        assert_ne!(long, first);
        assert_eq!((run(&mut r, 5000, 40), run(&mut r, 100, 50)), (long, long));
        let other = r.around(0, 48, 0).unwrap();
        assert!(other >= long + 4 * 384);
        assert!(r.around(u32::MAX / 8, 48, 0).is_err());
        assert_eq!(r.around(0, 48, 0).unwrap(), other);
    }

    #[test]
    fn trailing_programs_share_one_growable_slab_across_ragged_sweeps() {
        let mut r = Routes::default();
        let mut first_routed_at = None;
        // Sweep 256 distinct (before, routed) shapes (modeling ragged T = 16..=1024 across D_live).
        for step in 1u32..=256 {
            let before = 17 + (step % 48);
            let routed = step * 32;
            let off = r.trailing(before, routed).unwrap();
            let routed_at = off + 4 * u64::from(before);
            assert_eq!(routed_at % CACHE_LINE, 0, "routed base must stay cache-line aligned");
            assert_eq!(*first_routed_at.get_or_insert(routed_at), routed_at);
            // Plain passthrough range [off .. routed_at) lies strictly before [routed_at ..).
            assert_eq!(routed_at - off, 4 * u64::from(before));
        }
        let taken_1k = r.taken_bytes();
        assert!(taken_1k <= 34 * 1024, "1..=256 wave sweep took {taken_1k} B");

        // Growing past 8,192 routed words allocates a fresh disjoint slab without touching the old one.
        let old_routed_at = first_routed_at.unwrap();
        let big_off = r.trailing(96, 12_288).unwrap();
        let big_routed_at = big_off + 4 * 96;
        assert_eq!(big_routed_at % CACHE_LINE, 0);
        assert!(big_off >= taken_1k, "grown slab must not overlap earlier slab");
        assert_ne!(big_routed_at, old_routed_at);
        // Subsequent shorter shapes reuse the grown slab with zero further growth.
        let taken_after_grow = r.taken_bytes();
        assert_eq!(r.trailing(24, 512).unwrap() + 4 * 24, big_routed_at);
        assert_eq!(r.taken_bytes(), taken_after_grow);

        // RouteUser::Between gets a strictly disjoint slab from RouteUser::Whole.
        assert_eq!(r.hand_to(RouteUser::Between), RouteUser::Whole);
        let between_off = r.trailing(24, 512).unwrap();
        assert!(between_off >= taken_after_grow);
        assert_eq!(r.hand_to(RouteUser::Whole), RouteUser::Between);
        assert_eq!(r.trailing(24, 512).unwrap() + 4 * 24, big_routed_at);

        // Small custom arena uses exact fit when the 32 KiB seed exceeds capacity, and fails closed past limit.
        let small_span = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let mut small = Routes::new(small_span);
        let s_off = small.trailing(16, 256).unwrap();
        assert_eq!((s_off + 4 * 16) % CACHE_LINE, 0);
        assert!(small.taken_bytes() <= 4096);
        assert!(small.trailing(16, 2048).unwrap_err().to_string().contains(NO_WORDS));
        assert!(small.trailing(u32::MAX, 64).is_err());
    }
}
