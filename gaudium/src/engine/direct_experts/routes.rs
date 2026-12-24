//! The route words of a session's programs, shared by the families that route experts.
//!
//! The firmware reads one word for every MME descriptor of a program that routes, plain ones too,
//! and leaves a plain one as it is when its word is zero.
use super::Result;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    runtime::dag::{CompactSetupPolicy, DagSession},
};
use std::collections::BTreeMap;

/// Bytes of the route words a session keeps for its programs (the SDK's own pool).
pub(crate) const ROUTE_ARENA: u64 = 1 << 20;

/// What a session that routes experts takes beside a plain one: another setup page, and the room
/// of its run tables and route words, twice, so that one of them lies within an ARC window.
pub(crate) const SETUP: u64 = 4096 + 2 * ((512 << 10) + ROUTE_ARENA);

/// `s`, just opened, as every session that routes experts starts. Each of them passes here.
///
/// The SDK's own setup would end a list of slots early whose last ones are empty, in the programs
/// where it expects a gain. Qwen4 on one lane and Inkling 2 gained nothing by it on the card, so it
/// stays off for every model until a measurement on that model shows a gain.
// TODO(rusty-bends-overhaul): no program of an engine is prepared while a routed session still has
// the SDK's own setup.
pub(crate) fn opened(mut s: DagSession) -> Result<DagSession> {
    s.set_compact_setup_policy(setup(s.compact_setup_policy()))?;
    Ok(s)
}

fn setup(sdk: CompactSetupPolicy) -> CompactSetupPolicy {
    CompactSetupPolicy { end_trains_early: false, end_fused_trains_early: false, ..sdk }
}

/// The route words of the programs. Programs with the same descriptors in the same order share
/// theirs: one program runs at a time, and each writes the words of its own routed descriptors
/// before it reads them.
#[derive(Default)]
pub(crate) struct Routes {
    storage: Option<Span>,
    taken: u64,
    /// By the plain and routed descriptors in turn, the first word.
    tables: BTreeMap<Vec<u32>, u64>,
    /// By the routed descriptors of a program with one run of them: the plain ones there is room
    /// for before and behind, and the first word of the room.
    around: BTreeMap<u32, [u64; 3]>,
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
        Ok(Self::new(words.span()))
    }

    /// The first byte of the words of a program with these descriptors, plain and routed in turn.
    // TODO(rusty-bends-overhaul): two programs share words only if every word is plain in both or
    // routed in both, so the word of a plain descriptor is never written.
    pub(crate) fn table(&mut self, shape: Vec<u32>) -> Result<u64> {
        if let Some(&at) = self.tables.get(&shape) {
            return Ok(at);
        }
        let (at, words) = (self.taken, shape.iter().map(|&n| u64::from(n)).sum::<u64>());
        let end = at + (4 * words).next_multiple_of(CACHE_LINE);
        if end > self.storage.map_or(ROUTE_ARENA, |s| s.bytes()) {
            return Err(format!("{end} bytes of route words for the experts' programs").into());
        }
        self.taken = end;
        self.tables.insert(shape, at);
        Ok(at)
    }

    /// As [`Routes::table`], for a program with one run of routed descriptors: every program with
    /// `routed` of them shares that run's words, however many plain ones are before and behind.
    // TODO(rusty-bends-overhaul): the words before and behind the run are plain in every program
    // that shares it, so none of them is ever written.
    pub(crate) fn around(&mut self, before: u32, routed: u32, behind: u32) -> Result<u64> {
        let line = CACHE_LINE / 4;
        let need = [before, behind].map(|n| u64::from(n).next_multiple_of(line));
        let room = self.around.get(&routed).copied();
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
            return Err(format!("{end} bytes of route words for the experts' programs").into());
        }
        self.around.insert(routed, [lead, tail, self.taken]);
        self.taken = end;
        self.around(before, routed, behind)
    }

    /// The memory of the words, or a stand-in for a lowering to count or compare, never to run.
    pub(crate) fn storage(&self) -> Result<Span> {
        Ok(match self.storage {
            Some(s) => s,
            None => Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA)?.backing(),
        })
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
        assert!(opens >= 7, "found only {opens}");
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
}
