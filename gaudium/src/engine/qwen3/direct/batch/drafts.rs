//! The drafter of several lanes: the load's own block drafter, run for one lane after another behind a
//! step that verified the drafts of all of them. Its weights and scratch are the load's; a lane has its
//! own context rows, tokens and positions ([`Seats`]).
use super::*;
use crate::engine::{
    direct_lane_drafts::LINE,
    direct_lanes::stage_programs,
    qwen3::direct::{abi::Slot, layout::{self, Own}, step::{self, Compiled}},
};
use crate::synapse::graph::GraphBuilder;

/// The rows of a lane in a step that verifies drafts: its last token and the drafts behind it.
pub(in super::super) const EACH: u32 = 8;
/// The most lanes with drafts: more rows have no programs.
pub(in super::super) const MOST: u64 = 64 / EACH as u64;
/// The words the host gives the drafter for a lane, a line each: the tokens the step chose, the row of
/// the last one kept, and the position behind it.
const WORDS: [&str; 3] = ["tokens", "a_out", "cursor_out"];
/// What the drafter reads that no request changes ([`Runner::reset`]).
const SETTLED: [&str; 1] = ["sp_depth"];

/// What the drafter of a load takes from a step and leaves, by the names in its program of [`EACH`] rows.
#[derive(Clone)]
pub(in super::super) struct Ends {
    /// The layers of the target whose output it reads.
    pub(super) taps: Vec<usize>,
    /// Its context rows, with the bytes of each cache.
    rings: Vec<(String, u64)>,
    /// The rows of its block.
    rows: u32,
}

impl Ends {
    /// `g`: the step of [`EACH`] rows.
    // TODO(rusty-bends-overhaul): whatever the drafter reads that is neither a weight nor its own
    // scratch is a lane's own.
    pub(in super::super) fn of(g: &GraphBuilder, one: &Layout) -> Result<Self> {
        let nodes = g.node_io_views();
        let first = nodes.iter().position(|n| n.name == "ctx_concat").ok_or("a step without a drafter")?;
        let own = &nodes[first..];
        let made: std::collections::BTreeSet<_> = own.iter().flat_map(|n| n.outputs.iter().map(|v| v.id)).collect();
        let (mut taps, mut words) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for v in own.iter().flat_map(|n| &n.inputs).filter(|v| !made.contains(&v.id)) {
            let weight = one.fields.get(v.name).is_some_and(|f| f.offset + f.bytes <= one.weight_bytes);
            if weight || SETTLED.contains(&v.name) || v.name == "cursor" {
                continue;
            }
            match layout::layer(v.name).filter(|l| v.name == format!("L{l}_out")) {
                Some(l) => { taps.insert(l); }
                None if WORDS.contains(&v.name) && v.bytes <= LINE as u64 => { words.insert(v.name); }
                None => return Err(format!("the drafter reads {}, which a lane has none of", v.name).into()),
            }
        }
        if taps.is_empty() || !WORDS.iter().all(|w| words.contains(w)) {
            return Err(format!("the drafter reads the layers {taps:?} and the words {words:?}").into());
        }
        let mut rings = Vec::new();
        for i in 0..one.geom.draft_layers {
            for kind in ["kcache", "vcache"] {
                let name = format!("D{i}_{kind}");
                let bytes = one.fields.get(&name).ok_or("a drafter without its context rows")?.bytes;
                rings.push((name, bytes));
            }
        }
        if rings.is_empty() || one.geom.draft_rows * 4 > LINE as u32 {
            return Err("a drafter without layers, or of a longer block".into());
        }
        Ok(Self { taps: taps.into_iter().collect(), rings, rows: one.geom.draft_rows })
    }
}

/// What each lane has of its own for the drafter.
#[derive(Clone)]
pub(super) struct Seats {
    rows: u32,
    /// The words of every lane, [`WORDS`] each, and the tokens of the block, a line a lane.
    words: Span,
    ids: Span,
    /// Its context rows, cache by cache.
    rings: Vec<Vec<(String, Span)>>,
}

impl Seats {
    pub(super) fn take(ends: &Ends, lanes: u32, mut take: impl FnMut(u64) -> Result<Span>) -> Result<Self> {
        let lines = |n: usize| u64::from(lanes) * (n * LINE) as u64;
        let (words, ids) = (take(lines(WORDS.len()))?, take(lines(1))?);
        let ring = |take: &mut dyn FnMut(u64) -> Result<Span>| ends.rings.iter().map(|(name, bytes)| Ok((name.clone(), take(*bytes)?))).collect::<Result<Vec<_>>>();
        let rings = (0..lanes).map(|_| ring(&mut take)).collect::<Result<_>>()?;
        Ok(Self { rows: ends.rows, words, ids, rings })
    }

    /// What the drafter finds under its names for lane `lane` behind a step of `wide`.
    // TODO(rusty-bends-overhaul): nothing of one lane's is another's.
    fn own(&self, wide: &Q3BatchLayout, taps: &[usize], lane: usize) -> Result<Own> {
        let line = |s: Span, i: usize| s.subspan((i * LINE) as u64, LINE as u64);
        let mut own: Own = self.rings[lane].iter().cloned().collect();
        for (i, name) in WORDS.into_iter().enumerate() {
            own.insert(name.into(), line(self.words, lane * WORDS.len() + i)?);
        }
        own.insert("next_ids".into(), line(self.ids, lane)?);
        own.insert("cursor".into(), wide.cursors[lane]);
        let rows = |s: Span| { let n = s.bytes() / u64::from(wide.lanes); s.subspan(lane as u64 * n, n) };
        for &l in taps {
            own.insert(format!("L{l}_out"), rows(wide.kept_rows(l as u64).ok_or("a layer the drafter reads is not kept")?)?);
            // (of a steered layer it reads the rows behind the steering)
            if let Some(st) = wide.steer.filter(|st| st.layer == l) {
                own.insert(layout::STEER_OUT.into(), rows(st.post_buf)?);
            }
        }
        Ok(own)
    }

    /// What moves between the staging `one` in `slab` and lane `lane`: the context rows.
    pub(super) fn ring_pairs(&self, one: &Layout, slab: Span, lane: usize) -> Result<Vec<(Span, Span)>> {
        self.rings[lane].iter().map(|(name, own)| {
            let f = one.fields.get(name).filter(|f| f.bytes == own.bytes()).ok_or("the lanes keep other context rows than the load")?;
            Ok((slab.subspan(f.offset, f.bytes)?, *own))
        }).collect()
    }
}

/// A drafter is lowered twice, to find its kernels and to run, and neither has the route words of the session.
// TODO(rusty-bends-overhaul): no program of a drafter names a route word.
pub(super) fn names_no_routes<'a>(mut programs: impl Iterator<Item = &'a Section>) -> Result<()> {
    if programs.any(|p| p.routed() > 0) {
        return Err("a drafter with routed experts does not run beside several lanes: its route words have no place".into());
    }
    Ok(())
}

/// The programs of the drafter for lane `lane`: the context pass and the block, and the head over the
/// whole vocabulary and over its usual part.
pub(super) fn lower(g: &GraphBuilder, one: &Layout, slab: Span, wide: &Q3BatchLayout, seats: &Seats, taps: &[usize], lane: usize, lib: &mut Library, dir: &Path) -> Result<(Vec<Section>, [Section; 2])> {
    let own = seats.own(wide, taps, lane)?;
    let mut views = one.bind(slab, EACH, false)?;
    views.own = Some(&own);
    let mut of = |shortlist: bool| -> Result<(Vec<Section>, Section)> {
        views.shortlist = shortlist;
        let mut parts = lib.alternative(|lib| step::lower(g, views, lib, dir, false))?;
        let head = parts.pop().ok_or("a drafter without a head")?;
        Ok((parts, head))
    };
    let ((parts, full), (same, short)) = (of(false)?, of(true)?);
    if same.len() != parts.len() || !same.iter().zip(&parts).all(|(a, b)| a.identical(b)) || short.tiles() >= full.tiles() {
        return Err("the two heads of a drafter differ in more".into());
    }
    names_no_routes(parts.iter().chain([&full, &short]))?;
    Ok((parts, [full, short]))
}

/// The prepared drafter of one lane.
struct OfLane {
    parts: Vec<Compiled>,
    heads: [Compiled; 2],
    /// Its context rows from the staging, and back.
    ring: [Vec<PreparedDag>; 2],
    /// Zeroes over them.
    clear: Vec<PreparedDag>,
}

/// The drafter of every lane.
pub(super) struct Drafts {
    lanes: Vec<OfLane>,
    seats: Seats,
}

/// A lane whose drafter is to run: behind row `row` of the last step, whose token `last` it goes on from
/// at `pos`. `context`: that step's rows are not in its context yet.
#[derive(Clone, Copy)]
pub(super) struct Go {
    pub lane: usize,
    pub context: bool,
    pub row: u32,
    pub last: u32,
    pub pos: u32,
    /// The head over the usual part of the vocabulary will do.
    pub short: bool,
}

impl Drafts {
    /// `within`: the load's own allocation and the lanes'.
    pub(super) fn prepare(g: &GraphBuilder, one: &Layout, drafting: &Drafting, taps: &[usize], within: [Span; 2], s: &mut DagSession, ready: &Ready<'_>, zeros: &super::super::clear::Reset) -> Result<Self> {
        let Drafting { wide, seats, .. } = drafting;
        // (lowered again, now that the lanes have their place: the kernels are the ones that were staged)
        let mut lib = Library::unread();
        let lanes = (0..wide.lanes as usize).map(|lane| -> Result<OfLane> {
            direct_load::check_stop()?;
            let (parts, heads) = lower(g, one, within[0], wide, seats, taps, lane, &mut lib, Path::new(""))?;
            let none = Taken::default();
            let at = |slot: Slot| Staged(ready.texts.programs, &none).slot(lib.texts.programs[slot]);
            let mut build = |p: &Section| p.moved(at)?.build(s, ready);
            let parts = parts.iter().map(&mut build).collect::<Result<_>>()?;
            let heads = [build(&heads[0])?, build(&heads[1])?];
            let pairs = seats.ring_pairs(one, within[0], lane)?;
            Ok(OfLane { parts, heads, ring: [stage_programs(s, &pairs, Some(within), true)?, stage_programs(s, &pairs, Some(within), false)?], clear: zeros.of(s, pairs.iter().map(|p| p.1))? })
        }).collect::<Result<_>>()?;
        Ok(Self { lanes, seats: seats.clone() })
    }

    /// Moves the context rows of lane `lane` out of the staging (`out`), or back into it.
    pub(super) fn move_ring(&self, s: &mut DagSession, lane: usize, out: bool) -> Result<()> {
        let [save, load] = &self.lanes.get(lane).ok_or("a lane without its context rows")?.ring;
        (if out { save } else { load }).iter().try_for_each(|p| run_one(s, p))
    }

    /// Zeroes the context rows of lane `lane`.
    pub(super) fn clear_ring(&self, s: &mut DagSession, lane: usize) -> Result<()> {
        self.lanes.get(lane).ok_or("a lane without its context rows")?.clear.iter().try_for_each(|p| run_one(s, p))
    }

    /// Runs the drafter of every lane of `going`. Returns the drafts of each, behind its last token.
    // TODO(rusty-bends-overhaul): a drafter runs on the words of its own lane, and what it returns
    // begins with that lane's last token.
    pub(super) fn run(&self, s: &mut DagSession, hbm: ResidentBuffer, going: &[Go], vocab: u32) -> Result<Vec<Vec<u32>>> {
        let at = |of: Span| of.address() - hbm.address();
        for go in going {
            let mut words = vec![0u8; WORDS.len() * LINE];
            // (only the token of the last kept row is read)
            words[..EACH as usize * 4].chunks_exact_mut(4).for_each(|w| w.copy_from_slice(&go.last.to_le_bytes()));
            words[LINE..LINE + 4].copy_from_slice(&go.row.to_le_bytes());
            words[2 * LINE..2 * LINE + 4].copy_from_slice(&go.pos.to_le_bytes());
            s.upload_range(hbm, at(self.seats.words) + (go.lane * words.len()) as u64, &words)?;
        }
        let mut seq = vec![];
        for go in going {
            let of = self.lanes.get(go.lane).ok_or("a lane without its drafter")?;
            seq.extend(of.parts[usize::from(!go.context)..].iter().chain([&of.heads[usize::from(go.short)]]).map(|p| &p.program));
        }
        run_drafter(s, &seq, "Qwen3 lanes drafts")?;
        s.audit_sobs()?;
        let raw = s.download_range(hbm, at(self.seats.ids), self.seats.ids.bytes())?;
        going.iter().map(|go| {
            let ids = raw[go.lane * LINE..][..self.seats.rows as usize * 4].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect::<Vec<_>>();
            if ids[0] != go.last || ids.iter().any(|&id| id >= vocab) {
                return Err(format!("invalid drafts of lane {}: behind {}, {ids:?}", go.lane, go.last).into());
            }
            Ok(ids[1..EACH as usize].to_vec())
        }).collect()
    }
}
