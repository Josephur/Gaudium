//! Card-free validation for a single ordered set of workers and the evidence they return.
use super::plan::{self, Phase, Trial, Weights};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const MAX_CARDS: usize = 8;
pub const MAX_ROUNDS: usize = 16;

// TODO(rusty-bends-overhaul): a complete group contains exactly one distinct physical device per requested rank.
pub fn check_cards<T: Ord>(count: usize, devices: &[T]) -> Result<(), String> {
    if !(1..=MAX_CARDS).contains(&count)
        || devices.len() != count
        || devices.iter().collect::<BTreeSet<_>>().len() != count
    {
        return Err(format!(
            "expected {count} different PCI cards in one grant (1..={MAX_CARDS})"
        ));
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): a barrier completes only after exactly one matching acknowledgement per live worker, in rank order.
pub fn receipt<'a>(raw: &'a str, rank: usize, pid: u32, step: u64) -> Result<&'a str, String> {
    raw.strip_prefix(&format!("{rank} {pid} {step}\t"))
        .filter(|_| pid != 0 && step != 0 && rank < MAX_CARDS)
        .ok_or_else(|| format!("stale or wrong Rapid reply from rank {rank}, operation {step}"))
}

// TODO(rusty-bends-overhaul): each block through the last readout is assigned exactly once, with no empty stage or gap.
pub fn coverage(count: usize, blocks: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
    if !(1..=MAX_CARDS).contains(&count)
        || ranges.len() != count
        || ranges.first().map(|x| x.0) != Some(0)
        || ranges.last().map(|x| x.1) != Some(blocks)
        || ranges.iter().any(|(a, b)| a >= b)
        || ranges.windows(2).any(|w| w[0].1 != w[1].0)
    {
        return Err("incomplete or overlapping stage placement".into());
    }
    Ok(())
}

/// The committed bytes of every recurrent block, read through its current convolution side.
/// The engine flips that side once per wave, so its index depends on the tile size. The next
/// replay restores the index together with both sides.
// TODO(rusty-bends-overhaul): two replays compare equal exactly when every block's current contents do, whichever side holds them.
pub fn committed(
    sides: &[u32],
    blocks: usize,
    mut read: impl FnMut(usize, u32) -> Result<[Vec<u8>; 2], String>,
) -> Result<Vec<Vec<u8>>, String> {
    if sides.len() != blocks {
        return Err("wrong GDP cursor count".into());
    }
    let mut live = Vec::with_capacity(2 * blocks);
    for (i, &side) in sides.iter().enumerate() {
        live.extend(read(i, side)?);
    }
    Ok(live)
}

/// The program a round measures against, when it is not the engine default.
// TODO(rusty-bends-overhaul): a baseline is one plain program of the engine, with no replaced kernel, order or priority.
pub fn baseline(raw: &str) -> Result<Trial, String> {
    let mut lines = raw.lines();
    let (Some(line), None) = (lines.next(), lines.next()) else {
        return Err("a baseline is exactly one plan line".into());
    };
    let t = Trial::parse(line)?;
    if t.id != "control" {
        return Err(format!("a baseline must be named control, not {:?}", t.id));
    }
    if t.weights != Weights::default() || !t.kernels.is_empty() || t.orders.is_some() {
        return Err("a baseline takes no priority weights, kernels or orders".into());
    }
    Ok(t)
}

/// Refuse the plan column of a switch the engine no longer has.
// TODO(rusty-bends-overhaul): a plan flag without a matching engine switch never runs as if it had one.
fn known_switches(t: &Trial) -> Result<(), String> {
    if t.merge {
        return Err(format!(
            "{}: this engine has no merge of prefill programs. Remove merge",
            t.id
        ));
    }
    Ok(())
}

/// The writing and prompt orders of a program. The plan's time flag selects time order for both.
/// Without it the orders of the site stay, so a control can be the program serving runs. A site that
/// serves both in time order is named by the flag, which leaves the listed order for a plan without it.
// TODO(rusty-bends-overhaul): one of the two flag values always issues exactly the site's pair of orders.
pub fn issue_orders<T: PartialEq>(time: bool, site: T, listed: T, by_time: T) -> T {
    if time {
        by_time
    } else if site == by_time {
        listed
    } else {
        site
    }
}

/// What the engine resolved for the session before any candidate changed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved<T> {
    pub chain: bool,
    /// The writing order and the prompt order.
    pub orders: T,
}

/// The chain switch and the orders a program is built with. A named switch is absolute: `time` off
/// means the engine's listed order, whatever schedule the session has.
// TODO(rusty-bends-overhaul): a program that names nothing is built with exactly what the engine resolved.
pub fn program<T: PartialEq>(t: &Trial, engine: Resolved<T>, listed: T, by_time: T) -> Resolved<T> {
    let Some(open) = t.inherit else {
        return Resolved {
            chain: t.chain,
            orders: issue_orders(t.time, engine.orders, listed, by_time),
        };
    };
    Resolved {
        chain: if open.chain { engine.chain } else { t.chain },
        orders: match (open.time, t.time) {
            (true, _) => engine.orders,
            (false, true) => by_time,
            (false, false) => listed,
        },
    }
}

/// A control that leaves its program to the engine must also cut the prompt as the engine does.
// TODO(rusty-bends-overhaul): a control that names nothing runs the tile width the engine gives this prompt.
pub fn check_width(control: &Trial, engine: usize) -> Result<(), String> {
    if control.phase == Phase::Prefill && control.tile != engine.min(control.rows) {
        return Err(format!(
            "the engine reads this prompt in tiles of {engine} rows, this round's control uses {}. Name a width with --baseline '{{\"prefill\":{{\"tile\":{engine}}}}}'. Rapid measures up to {} rows",
            control.tile,
            plan::MAX_ROWS
        ));
    }
    Ok(())
}

/// The name of an engine option value in a settings line: `ChainPolishBurst` is
/// `chain-polish-burst`, as the engine's own switches spell it.
pub fn word(value: &impl std::fmt::Debug) -> String {
    let mut out = String::new();
    for c in format!("{value:?}").chars() {
        if c.is_ascii_uppercase() && out.ends_with(|p: char| p.is_ascii_alphanumeric()) {
            out.push('-');
        }
        if !c.is_whitespace() {
            out.push(c.to_ascii_lowercase());
        }
    }
    out
}

fn settings(line: &str) -> Result<BTreeMap<&str, &str>, String> {
    let mut found = BTreeMap::new();
    for item in line.split('\t') {
        let (key, value) = item
            .split_once('=')
            .filter(|(k, v)| {
                !k.is_empty()
                    && !v.is_empty()
                    && item.bytes().all(|c| c.is_ascii_graphic())
                    && k.bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            })
            .ok_or_else(|| format!("malformed engine setting {item:?}"))?;
        if found.insert(key, value).is_some() {
            return Err(format!("engine setting {key} appears twice"));
        }
    }
    Ok(found)
}

/// The settings in which two lines differ, each as the first and the second have it.
fn differences(a: &str, b: &str) -> Result<Vec<String>, String> {
    let (a, b) = (settings(a)?, settings(b)?);
    let keys: BTreeSet<_> = a.keys().chain(b.keys()).copied().collect();
    let show = |v: Option<&&str>| v.map_or("its default".to_owned(), |v| (*v).to_owned());
    Ok(keys
        .into_iter()
        .filter(|k| a.get(k) != b.get(k))
        .map(|k| format!("{k} is {} and {}", show(a.get(k)), show(b.get(k))))
        .collect())
}

/// The settings line of a group from the lines of its ranks.
// TODO(rusty-bends-overhaul): no round starts unless every rank resolved the same well-formed settings.
pub fn agreed(ranks: &[String]) -> Result<&str, String> {
    let first = ranks.first().ok_or("no worker reported its settings")?;
    settings(first)?;
    for (rank, line) in ranks.iter().enumerate().skip(1) {
        let wrong = differences(first, line)?;
        if !wrong.is_empty() || first != line {
            return Err(format!(
                "rank {rank} resolved other engine settings than rank 0: {}",
                wrong.join(", ")
            ));
        }
    }
    Ok(first)
}

/// Settings that change when a program is built, never which program.
const TIMING_ONLY: [&str; 1] = ["prewarm"];

/// Refuse orders made from graphs of a session with another engine program.
// TODO(rusty-bends-overhaul): a captured order is bound only under the settings its graphs were captured with.
pub fn check_capture(captured: &str, session: &str) -> Result<(), String> {
    let changes = differences(captured.trim_end_matches('\n'), session)?
        .into_iter()
        .filter(|d| !TIMING_ONLY.iter().any(|k| d.split(' ').next() == Some(k)))
        .collect::<Vec<_>>();
    if changes.is_empty() {
        return Ok(());
    }
    Err(format!(
        "orders from a capture with other engine settings (capture and session: {}). Capture the graphs again",
        changes.join(", ")
    ))
}

/// A round's control and candidates.
// TODO(rusty-bends-overhaul): the control runs the candidates' own workload and its depth fits the loaded cards.
pub fn batch(
    raw: &str,
    baseline: Option<Trial>,
    cards: usize,
) -> Result<(Trial, Vec<Trial>), String> {
    let Some(control) = baseline else {
        let trials = plan::batch(raw)?;
        trials.iter().try_for_each(known_switches)?;
        return Ok((trials[0].control(), trials));
    };
    let trials = plan::trials(raw)?;
    known_switches(&control)?;
    trials.iter().try_for_each(known_switches)?;
    if control.control() != trials[0].control() {
        return Err(
            "the baseline changes phase, prefix or rows of its round, or the form of its lines"
                .into(),
        );
    }
    let depth = control.depth(cards)?;
    for t in &trials {
        t.follows(&control, t.depth(cards)? == depth)?;
    }
    Ok((control, trials))
}

/// Seconds a round can still use. The queue stops allowing attempts this long before the
/// deadline the runner was given, which leaves time to drain.
// TODO(rusty-bends-overhaul): no projection counts on time in which the queue refuses to begin an attempt.
pub fn seconds_left(deadline: u64, now: u64) -> u64 {
    deadline.saturating_sub(90).saturating_sub(now)
}

pub fn slot(root: &Path, round: usize) -> PathBuf {
    root.join(format!("round-{round:03}"))
}

/// Close a round slot with a regular file. A directory cannot be renamed onto it, so a late
/// batch is refused at submission. False means a batch already holds the slot.
// TODO(rusty-bends-overhaul): a round slot is either closed or holds one submitted batch, never an accepted batch that no one reads.
pub fn retire(slot: &Path) -> Result<bool, String> {
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(slot)
    {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(!slot.is_dir()),
        Err(e) => Err(format!("cannot close {}: {e}", slot.display())),
    }
}

/// Close every slot from `round` on that holds no batch.
// TODO(rusty-bends-overhaul): once no further round is read, a batch submitted later is refused.
pub fn close_free(root: &Path, round: usize) -> Result<(), String> {
    (round..=MAX_ROUNDS).try_for_each(|n| retire(&slot(root, n)).map(drop))
}

/// What a session does with its rounds, apart from their order.
pub trait Rounds {
    type Batch;
    fn read(&mut self, n: usize) -> Result<Self::Batch, String>;
    /// False when the round's candidates do not fit the lease.
    fn run(&mut self, n: usize, batch: &Self::Batch) -> Result<bool, String>;
    /// Wait for a batch in slot `n`. A reason to stop means none was seen yet.
    fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String>;
}

/// Run the planned rounds, then every batch that takes the next slot before it is closed.
/// Returns why no further round is read.
// TODO(rusty-bends-overhaul): a session ends well only after closing its next slot, so every batch that slot accepts is run unless the lease is too short.
pub fn session<R: Rounds>(
    r: &mut R,
    root: &Path,
    planned: Vec<R::Batch>,
) -> Result<&'static str, String> {
    let mut planned = planned.into_iter();
    for n in 1..=MAX_ROUNDS {
        let batch = match planned.next() {
            Some(batch) => batch,
            None => {
                let next = slot(root, n);
                if !next.is_dir() {
                    if let Some(why) = r.idle(n)? {
                        // A batch that took the slot first still runs.
                        if retire(&next)? {
                            return Ok(why);
                        }
                    }
                }
                r.read(n)?
            }
        };
        if !r.run(n, &batch)? {
            close_free(root, n + 1)?;
            return Ok("lease");
        }
    }
    Ok("done")
}

/// Why one replay fails the exactness check, if it does. The reference is none only for the
/// control pass that sets it.
// TODO(rusty-bends-overhaul): every sample passes only with a named token per row, finite scores and all reference tokens and score bits.
pub fn verdict(
    tokens: &[i32],
    scores: &[f32],
    reference: Option<&(Vec<i32>, Vec<u32>)>,
) -> Option<&'static str> {
    if scores.iter().any(|x| !x.is_finite()) {
        return Some("nonfinite");
    }
    if tokens.iter().any(|&t| t < 0) {
        return Some("wrong-token");
    }
    let (expected, bits) = reference?;
    if tokens != expected {
        Some("wrong-token")
    } else if scores.len() != bits.len() || scores.iter().zip(bits).any(|(x, b)| x.to_bits() != *b)
    {
        Some("wrong-logits")
    } else {
        None
    }
}

/// One duration per timed sample, or `-` without any.
pub fn durations(ns: &[u128]) -> String {
    if ns.is_empty() {
        return "-".into();
    }
    ns.iter().map(u128::to_string).collect::<Vec<_>>().join(",")
}

pub const MAX_REFERENCES: usize = 16;

struct Reference {
    workload: (Phase, usize, usize),
    round: usize,
    tokens: Vec<i32>,
    bits: Vec<u32>,
}

/// The control output of every workload measured on this load.
#[derive(Default)]
pub struct References(Vec<Reference>);

impl References {
    // TODO(rusty-bends-overhaul): one workload has one control output for as long as the weights stay loaded.
    pub fn check(
        &mut self,
        round: usize,
        t: &Trial,
        tokens: &[i32],
        bits: &[u32],
    ) -> Result<(), String> {
        let workload = (t.phase, t.prefix, t.rows);
        if let Some(r) = self.0.iter_mut().find(|r| r.workload == workload) {
            if r.tokens != tokens || r.bits != bits {
                return Err(format!(
                    "reference changed since round {}: an earlier candidate may have altered resident state. Discard every round after {0}",
                    r.round
                ));
            }
            r.round = round;
            return Ok(());
        }
        if self.0.len() >= MAX_REFERENCES {
            return Err("too many distinct workloads on one load. Start a new session".into());
        }
        self.0.push(Reference {
            workload,
            round,
            tokens: tokens.to_vec(),
            bits: bits.to_vec(),
        });
        Ok(())
    }
}

/// What a graph node runs. Rapid reorders a graph only when all of it is vector and matrix work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Vector = 0,
    Matrix = 1,
    Reduction = 2,
    Transfer = 3,
    Train = 4,
    /// Raise or await an exchange with another card.
    Exchange = 5,
}

impl Kind {
    pub fn movable(self) -> bool {
        matches!(self, Self::Vector | Self::Matrix)
    }
}

/// One issued node: its index before Rapid's reordering, kind, operand size and predecessors.
pub type Issued<'a> = (usize, Kind, u64, &'a [usize]);

/// Append one graph in its final issue order to the program signature.
// TODO(rusty-bends-overhaul): every graph that reaches issue adds a self-delimiting record, so equal signatures mean equal graph sequences.
pub fn sign<'a>(out: &mut Vec<u8>, nodes: impl ExactSizeIterator<Item = Issued<'a>>) {
    out.extend_from_slice(&nodes.len().to_le_bytes());
    for (source, kind, bytes, after) in nodes {
        out.extend_from_slice(&source.to_le_bytes());
        out.push(kind as u8);
        out.extend_from_slice(&bytes.to_le_bytes());
        out.extend_from_slice(&after.len().to_le_bytes());
        for p in after {
            out.extend_from_slice(&p.to_le_bytes());
        }
    }
}

/// Match out-of-order completions without reusing a tile until all ranks acknowledged it.
pub struct Window {
    masks: Vec<u16>,
    all: u16,
    depth: usize,
    sent: usize,
    retired: usize,
}

impl Window {
    // TODO(rusty-bends-overhaul): only grant-sized, bounded windows with at least one real tile can issue.
    pub fn new(tiles: usize, cards: usize, depth: usize) -> Result<Self, String> {
        if !(1..=MAX_CARDS).contains(&cards)
            || !(1..=256).contains(&tiles)
            || !(1..=tiles.min(cards)).contains(&depth)
        {
            return Err("invalid prefill pipeline dimensions".into());
        }
        Ok(Self {
            masks: vec![0; tiles],
            all: (1 << cards) - 1,
            depth,
            sent: 0,
            retired: 0,
        })
    }
    pub fn done(&self) -> bool {
        self.retired == self.masks.len()
    }
    // TODO(rusty-bends-overhaul): issued but unretired tiles never exceed the selected depth.
    pub fn issue(&mut self) -> Option<usize> {
        if self.sent < self.masks.len() && self.sent - self.retired < self.depth {
            self.sent += 1;
            Some(self.sent - 1)
        } else {
            None
        }
    }
    // TODO(rusty-bends-overhaul): only distinct replies for outstanding work advance the fully acknowledged prefix.
    pub fn ack(&mut self, tile: usize, rank: usize) -> Result<(), String> {
        if tile < self.retired
            || tile >= self.sent
            || rank >= MAX_CARDS
            || (1 << rank) & self.all == 0
            || self.masks[tile] & (1 << rank) != 0
        {
            return Err(format!(
                "duplicate or unexpected receipt for tile {tile} on rank {rank}"
            ));
        }
        self.masks[tile] |= 1 << rank;
        while self.masks.get(self.retired) == Some(&self.all) {
            self.retired += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan;
    use super::*;

    /// A two-sided convolution buffer of one block that flips once per wave of up to 256 rows.
    fn replay(rows: usize, tile: usize) -> ([Vec<u8>; 2], u32) {
        let mut sides = [vec![7; 4], vec![9; 4]];
        let mut side = 0;
        let mut pos = 0usize;
        for _ in 0..rows / tile {
            let end = pos + tile;
            while pos < end {
                pos += (end - pos).min(256);
                side ^= 1;
                sides[side] = (pos as u32).to_le_bytes().to_vec();
            }
        }
        (sides, side as u32)
    }

    #[test]
    fn the_same_state_on_another_side_is_not_wrong() {
        let live = |(sides, side): &([Vec<u8>; 2], u32)| {
            committed(&[*side], 1, |_, s| {
                Ok([vec![1, 2, 3], sides[s as usize].clone()])
            })
            .unwrap()
        };
        for (rows, tile) in [(256, 128), (128, 64), (128, 32), (768, 384), (768, 128)] {
            let control = replay(rows, rows);
            let mut candidate = replay(rows, tile);
            assert_ne!(control.1, candidate.1, "{rows} by {tile}");
            assert_eq!(live(&control), live(&candidate), "{rows} by {tile}");
            // The side left behind is scratch. The current one is state.
            candidate.0[1 - candidate.1 as usize][0] ^= 1;
            assert_eq!(live(&control), live(&candidate));
            candidate.0[candidate.1 as usize][0] ^= 1;
            assert_ne!(live(&control), live(&candidate));
        }
        assert_eq!(replay(1024, 1024).1, replay(1024, 32).1);
        assert!(committed(&[0], 2, |_, _| Ok([vec![], vec![]])).is_err());
        assert!(committed(&[4], 1, |_, _| Err("no such side".into())).is_err());
    }

    #[test]
    fn a_round_slot_is_closed_or_submitted_but_never_both() {
        let root = std::env::temp_dir().join(format!("rapid-slot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let batch = root.join("incoming");
        std::fs::create_dir_all(&batch).unwrap();
        std::fs::write(batch.join("plan"), "x").unwrap();
        let slot = root.join("round-002");
        assert_eq!(retire(&slot), Ok(true));
        assert!(slot.is_file());
        assert!(std::fs::rename(&batch, &slot).is_err());
        assert!(batch.join("plan").is_file() && !slot.join("plan").exists());
        assert_eq!(retire(&slot), Ok(true));
        let early = root.join("round-003");
        std::fs::rename(&batch, &early).unwrap();
        assert_eq!(retire(&early), Ok(false));
        assert!(early.join("plan").is_file());
        assert!(retire(&root.join("missing/round-004")).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    const PLAIN: &str = "control\tprefill\t0\t2048\t1024\t0\t0\t0\t0,0,0,0,0,0\t-\t-\t-";
    const CHAINED: &str = "control\tprefill\t0\t2048\t512\t1\t0\t1\t0,0,0,0,0,0\t-\t-\t-\t2";

    #[test]
    fn a_switch_the_engine_lost_is_refused_in_control_and_candidate() {
        let candidate = PLAIN.replace("control", "one");
        let merged = candidate.replace("1024\t0\t0\t0", "1024\t0\t1\t0");
        assert_ne!(candidate, merged);
        assert!(batch(&candidate, None, 1).is_ok());
        assert!(batch(&merged, None, 1).unwrap_err().contains("merge"));
        let base = |line: &str| Some(baseline(line).unwrap());
        assert!(batch(&candidate, base(CHAINED), 2).is_ok());
        assert!(batch(&merged, base(CHAINED), 2).is_err());
        let control = CHAINED.replace("512\t1\t0", "512\t1\t1");
        assert!(batch(&candidate, base(&control), 2)
            .unwrap_err()
            .contains("control"));
    }

    #[test]
    fn one_time_flag_always_names_the_orders_of_the_site() {
        // (writing, prompt), each listed, by time or by a schedule.
        for writing in 0..3 {
            for prompt in 0..3 {
                let site = (writing, prompt);
                let issued = |time| issue_orders(time, site, (0, 0), (1, 1));
                assert_eq!(issued(true), (1, 1));
                assert!(issued(false) == site || issued(true) == site, "{site:?}");
                assert_ne!(issued(false), issued(true), "{site:?}");
            }
        }
    }

    /// The engine's settings as (writing order, prompt order): listed 0, by time 1, a schedule 2.
    const LISTED: (u8, u8) = (0, 0);
    const TIME: (u8, u8) = (1, 1);

    fn sites() -> impl Iterator<Item = Resolved<(u8, u8)>> {
        (0..18).map(|i| Resolved {
            chain: i % 2 == 1,
            orders: (i / 2 % 3, i / 6),
        })
    }

    #[test]
    fn the_control_is_the_engine_program_and_candidates_change_what_they_name() {
        let line = |flags: &str| {
            PLAIN
                .replace("control", "a")
                .replace("1024\t0\t0\t0", &format!("1024\t{flags}"))
        };
        for engine in sites() {
            let run = |flags: &str| {
                let (control, trials) = batch(&line(flags), None, 1).unwrap();
                [&control, &trials[0]].map(|t| program(t, engine, LISTED, TIME))
            };
            let [control, same] = run("-\t-\t-");
            assert_eq!((control, same), (engine, engine));
            // Exactly one of the two chain candidates is the control's own program.
            let ([_, on], [_, off]) = (run("1\t-\t-"), run("0\t-\t-"));
            assert!((on == engine) != (off == engine), "{engine:?}");
            assert_eq!((on.orders, off.orders), (engine.orders, engine.orders));
            let ([_, time], [_, listed]) = (run("-\t-\t1"), run("-\t-\t0"));
            assert_eq!((time.chain, time.orders), (engine.chain, TIME));
            assert_eq!((listed.chain, listed.orders), (engine.chain, LISTED));
            // The older form keeps its control without chaining.
            let [control, chained] = run("1\t0\t0");
            assert!(!control.chain && chained.chain);
            assert_eq!(
                control.orders,
                issue_orders(false, engine.orders, LISTED, TIME)
            );
        }
    }

    #[test]
    fn a_baseline_names_part_of_the_program_and_leaves_the_rest() {
        let own = CHAINED.replace("1\t0\t1", "1\t-\t-");
        let control = baseline(&own).unwrap();
        for engine in sites() {
            let p = program(&control, engine, LISTED, TIME);
            assert_eq!((p.chain, p.orders), (true, engine.orders));
        }
        let open = own.replace("control", "a");
        assert!(batch(&open, Some(control.clone()), 2).is_ok());
        let old = PLAIN.replace("control", "a");
        let e = batch(&old, Some(control), 2).unwrap_err();
        assert!(e.contains("form"), "{e}");
    }

    #[test]
    fn the_control_reads_the_prompt_as_wide_as_the_engine() {
        let control = |rows: usize| {
            let line = format!("a\tprefill\t0\t{rows}\t32\t-\t-\t-\t0,0,0,0,0,0\t-\t-");
            batch(&line, None, 4).unwrap().0
        };
        for (rows, engine, fits) in [
            (4096, 1024, true),
            (512, 1024, true),
            (512, 4096, true),
            (4096, 512, false),
            (4096, 2048, false),
            (1024, 512, false),
        ] {
            assert_eq!(
                check_width(&control(rows), engine).is_ok(),
                fits,
                "{rows} {engine}"
            );
        }
        let decode = "a\tdecode\t64\t1\t1\t-\t-\t-\t0,0,0,0,0,0\t-\t-";
        assert!(check_width(&batch(decode, None, 1).unwrap().0, 4096).is_ok());
    }

    #[test]
    fn option_names_match_the_spelling_of_the_engine_switches() {
        #[allow(dead_code)] // (only its Debug output counts)
        #[derive(Debug)]
        enum Name {
            Default,
            PolishV2Gentle,
            Bf16Burst,
            Hoisted(Option<u8>),
        }
        assert_eq!(word(&Name::Default), "default");
        assert_eq!(word(&Name::PolishV2Gentle), "polish-v2-gentle");
        assert_eq!(word(&Name::Bf16Burst), "bf16-burst");
        assert_eq!(word(&Name::Hoisted(Some(3))), "hoisted(some(3))");
    }

    #[test]
    fn every_rank_resolved_the_same_settings_or_no_round_starts() {
        let line = "fp8=1\tchain=1\tschedule=chain-polish-burst\tprewarm=1".to_owned();
        for cards in 1..=MAX_CARDS {
            let mut ranks = vec![line.clone(); cards];
            assert_eq!(agreed(&ranks), Ok(line.as_str()));
            if cards > 1 {
                ranks[cards - 1] = line.replace("chain=1", "chain=0");
                let e = agreed(&ranks).unwrap_err();
                assert!(e.contains(&format!("rank {}", cards - 1)), "{e}");
                assert!(e.contains("chain is 1 and 0"), "{e}");
                ranks[cards - 1] = format!("{line}\tmoe-sram=1");
                let e = agreed(&ranks).unwrap_err();
                assert!(e.contains("moe-sram is its default and 1"), "{e}");
                ranks[cards - 1] = "chain=1\tfp8=1\tschedule=chain-polish-burst\tprewarm=1".into();
                assert!(agreed(&ranks).is_err());
            }
        }
        assert!(agreed(&[]).is_err());
        for bad in [
            "", "chain", "=1", "chain=", "a=1\ta=1", "a=1\t", "a b=1", "a=1 2", "A=1",
        ] {
            assert!(agreed(&[bad.to_owned()]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn an_order_needs_the_settings_of_its_capture() {
        let session = "chain=1\tschedule=default\tprewarm=1";
        assert!(check_capture(session, session).is_ok());
        assert!(check_capture(&format!("{session}\n"), session).is_ok());
        assert!(check_capture(&session.replace("prewarm=1", "prewarm=0"), session).is_ok());
        for other in ["chain=0", "chain=1\tmoe-sram=1"] {
            let e = check_capture(&session.replace("chain=1", other), session).unwrap_err();
            assert!(e.contains("Capture the graphs again"), "{e}");
        }
        assert!(check_capture("", session).is_err());
    }

    #[test]
    fn a_baseline_is_one_plain_line_named_control() {
        let t = baseline(CHAINED).unwrap();
        assert_eq!((t.tile, t.pipeline), (512, Some(2)));
        assert!(t.chain && !t.merge && t.time);
        assert_eq!(baseline(&format!("{CHAINED}\n")), Ok(t));
        let time = "control\tdecode\t64\t1\t1\t0\t0\t1\t0,0,0,0,0,0\t-\t-\t-";
        assert!(baseline(time).unwrap().time);
        let pin = "0a".repeat(48);
        for bad in [
            String::new(),
            "\n".into(),
            format!("{CHAINED}\n{CHAINED}"),
            format!("{CHAINED}\n\n"),
            CHAINED.replace("control", "other"),
            CHAINED.replace("0,0,0,0,0,0", "0,0,1,0,0,0"),
            CHAINED.replacen("-\t-", &format!("a.o\t{pin}"), 1),
            PLAIN.replace("-\t-\t-", &format!("-\t-\t{pin}")),
            CHAINED.replace("2048\t512", "2048\t768"),
            CHAINED.replace("\t2", "\t9"),
            time.replace("decode\t64\t1\t1\t0", "decode\t64\t1\t1\t1"),
        ] {
            assert!(baseline(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_round_measures_against_its_own_control() {
        let named = |line: &str, id: &str| line.replace("control", id);
        let with = |line: &str, raw: &str, cards| batch(raw, Some(baseline(line).unwrap()), cards);
        // A plain candidate is a real one against a chained control.
        let raw = format!("{}\n{}", named(PLAIN, "plain"), named(CHAINED, "same"));
        let (control, trials) = with(CHAINED, &raw, 4).unwrap();
        assert_eq!(control, baseline(CHAINED).unwrap());
        assert_eq!(trials.len(), 2);
        assert_eq!(batch(&raw, None, 4).unwrap().0, trials[0].control());
        // Another workload, a depth beyond the cards and the reserved name.
        for other in ["32\t2048", "0\t4096"] {
            let raw = named(CHAINED, "a").replacen("0\t2048", other, 1);
            let e = with(CHAINED, &raw, 4).unwrap_err();
            assert!(e.contains("phase, prefix or rows"), "{e}");
        }
        assert!(with(CHAINED, &named(PLAIN, "a"), 1).is_err());
        assert!(with(CHAINED, CHAINED, 4).unwrap_err().contains("reserved"));
    }

    #[test]
    fn captured_orders_need_the_control_of_their_round() {
        let pin = "0a".repeat(48);
        let ordered = |line: &str| {
            line.replace("control", "a")
                .replace("-\t-\t-", &format!("-\t-\t{pin}"))
        };
        let check = |raw: &str, base: Option<&str>, cards| {
            batch(raw, base.map(|b| baseline(b).unwrap()), cards)
        };
        assert!(check(&ordered(PLAIN), None, 4).is_ok());
        assert!(check(&ordered(CHAINED), None, 4).is_err());
        assert!(check(&ordered(CHAINED), Some(CHAINED), 4).is_ok());
        assert!(check(&ordered(PLAIN), Some(CHAINED), 4).is_err());
        for (from, to) in [
            ("512\t1\t0\t1", "512\t0\t0\t1"),
            ("512\t1\t0\t1", "512\t1\t0\t0"),
            ("512\t1", "1024\t1"),
            ("\t2", "\t3"),
        ] {
            let mut raw = ordered(CHAINED);
            let at = raw.rfind(from).unwrap();
            raw.replace_range(at..at + from.len(), to);
            let e = check(&raw, Some(CHAINED), 4).unwrap_err();
            assert!(e.contains("this round's control"), "{to:?}: {e}");
        }
        // Leaving the depth out means the most the cards allow.
        let open = ordered(CHAINED).replace(&format!("{pin}\t2"), &pin);
        assert!(check(&open, Some(CHAINED), 2).is_ok());
        assert!(check(&open, Some(CHAINED), 4).is_err());
    }

    /// Rounds without cards. Batches arrive in their slots while others run or wait.
    struct Fake {
        root: PathBuf,
        ran: Vec<(usize, u8)>,
        unfit: usize,
        fails: usize,
        waits: Vec<usize>,
        idle: Result<Option<&'static str>, String>,
        arrives_as_it_stops: bool,
    }

    impl Fake {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("rapid-session-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            Self {
                root,
                ran: vec![],
                unfit: 0,
                fails: 0,
                waits: vec![],
                idle: Ok(Some("done")),
                arrives_as_it_stops: false,
            }
        }
        fn submit(&self, n: usize) -> bool {
            let new = self.root.join("incoming");
            std::fs::create_dir_all(&new).unwrap();
            std::fs::write(new.join("plan"), "x").unwrap();
            std::fs::rename(new, slot(&self.root, n)).is_ok()
        }
        fn go(&mut self, planned: usize) -> Result<&'static str, String> {
            let root = self.root.clone();
            session(self, &root, vec![0; planned])
        }
        fn closed(&self) -> Vec<usize> {
            (1..=MAX_ROUNDS)
                .filter(|&n| slot(&self.root, n).is_file())
                .collect()
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    impl Rounds for Fake {
        type Batch = u8;
        fn read(&mut self, n: usize) -> Result<u8, String> {
            assert!(slot(&self.root, n).join("plan").is_file());
            Ok(1)
        }
        fn run(&mut self, n: usize, batch: &u8) -> Result<bool, String> {
            if n == self.fails {
                return Err("control failed".into());
            }
            if n == self.unfit {
                return Ok(false);
            }
            self.ran.push((n, *batch));
            Ok(true)
        }
        fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String> {
            self.waits.push(n);
            if std::mem::take(&mut self.arrives_as_it_stops) {
                assert!(self.submit(n));
            }
            self.idle.clone()
        }
    }

    #[test]
    fn joined_batches_run_before_the_session_closes_its_slot() {
        let mut f = Fake::new("joined");
        for n in 1..=3 {
            assert!(f.submit(n));
        }
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!(f.ran, [(1, 0), (2, 1), (3, 1)]);
        assert_eq!((f.waits.as_slice(), f.closed()), (&[4][..], vec![4]));
        assert!(!f.submit(4));

        // One that takes the slot while the session decides to stop still runs.
        let mut f = Fake::new("late");
        f.arrives_as_it_stops = true;
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!(f.ran, [(1, 0), (2, 1)]);
        assert_eq!((f.waits.as_slice(), f.closed()), (&[2, 3][..], vec![3]));

        let mut f = Fake::new("full");
        for n in 2..=MAX_ROUNDS {
            assert!(f.submit(n));
        }
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!((f.ran.len(), f.waits.len()), (MAX_ROUNDS, 0));
    }

    #[test]
    fn a_round_beyond_the_lease_ends_the_session_and_keeps_earlier_ones() {
        let mut f = Fake::new("lease");
        for n in 1..=4 {
            assert!(f.submit(n));
        }
        f.unfit = 3;
        assert_eq!(f.go(2), Ok("lease"));
        assert_eq!(f.ran, [(1, 0), (2, 0)]);
        assert!(slot(&f.root, 4).is_dir());
        assert_eq!(f.closed(), (5..=MAX_ROUNDS).collect::<Vec<_>>());
        assert!(!f.submit(5));

        let mut f = Fake::new("first");
        f.unfit = 1;
        assert_eq!(f.go(2), Ok("lease"));
        assert!(f.ran.is_empty() && f.waits.is_empty());

        // The queue refuses attempts 90 s before the runner's own deadline.
        assert_eq!(seconds_left(1000, 800), 110);
        assert_eq!(seconds_left(1000, 910), 0);
        assert_eq!(seconds_left(1000, 2000), 0);
        assert_eq!(seconds_left(10, 0), 0);
    }

    #[test]
    fn a_failed_session_leaves_no_slot_to_take() {
        let mut f = Fake::new("failed");
        assert!(f.submit(1) && f.submit(2));
        f.fails = 1;
        assert!(f.go(1).is_err());
        close_free(&f.root, 1).unwrap();
        assert_eq!(f.closed(), (3..=MAX_ROUNDS).collect::<Vec<_>>());
        assert!(slot(&f.root, 2).join("plan").is_file() && !f.submit(3));
        f.idle = Err("queue refused".into());
        f.fails = 0;
        std::fs::remove_file(slot(&f.root, 3)).unwrap();
        assert_eq!(f.go(2), Err("queue refused".into()));
    }

    #[test]
    fn every_sample_is_exact_or_named() {
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let good = [1.0, -0.0];
        let reference = (vec![7], bits(&good));
        let check = |tokens: &[i32], scores: &[f32]| verdict(tokens, scores, Some(&reference));
        assert_eq!(check(&[7], &good), None);
        assert_eq!(check(&[8], &good), Some("wrong-token"));
        assert_eq!(check(&[7], &[1.0, 0.0]), Some("wrong-logits"));
        assert_eq!(check(&[7], &good[..1]), Some("wrong-logits"));
        assert_eq!(check(&[-1], &[1.0, f32::NAN]), Some("nonfinite"));
        assert_eq!(verdict(&[7], &good, None), None);
        assert_eq!(verdict(&[-1], &good, None), Some("wrong-token"));
        assert_eq!(verdict(&[7], &[f32::INFINITY], None), Some("nonfinite"));
    }

    #[test]
    fn a_readout_line_has_one_value_per_timing() {
        assert_eq!(durations(&[]), "-");
        for n in 1..=20u128 {
            let line = durations(&(0..n).collect::<Vec<_>>());
            assert_eq!(line.split(',').count() as u128, n);
        }
        assert_eq!(durations(&[12, 0, 7]), "12,0,7");
    }

    #[test]
    fn a_later_round_must_reproduce_the_first_reference() {
        let trial = |prefix: usize| {
            let line = format!("a\tdecode\t{prefix}\t1\t1\t0\t0\t0\t0,0,0,0,0,0\t-\t-");
            plan::batch(&line).unwrap().remove(0)
        };
        let mut seen = References::default();
        assert!(seen.check(1, &trial(32), &[5], &[1, 2]).is_ok());
        assert!(seen.check(2, &trial(64), &[6], &[3, 4]).is_ok());
        assert!(seen.check(3, &trial(32), &[5], &[1, 2]).is_ok());
        for (token, bits) in [(4, [1, 2]), (5, [1, 3])] {
            let e = seen.check(4, &trial(32), &[token], &bits).unwrap_err();
            assert!(e.contains("since round 3") && e.contains("Discard"), "{e}");
        }
        assert!(seen.check(4, &trial(64), &[6], &[3, 4]).is_ok());
        for i in 2..MAX_REFERENCES {
            assert!(seen.check(5, &trial(64 + 32 * i), &[0], &[0]).is_ok());
        }
        assert!(seen.check(6, &trial(4096), &[0], &[0]).is_err());
        assert!(seen.check(6, &trial(32), &[5], &[1, 2]).is_ok());
    }

    #[test]
    fn graphs_in_native_order_belong_to_the_signature() {
        let signed = |graphs: &[&[Issued]]| {
            let mut out = Vec::new();
            for g in graphs {
                sign(&mut out, g.iter().copied());
            }
            out
        };
        let plain: &[Issued] = &[(0, Kind::Vector, 0, &[]), (1, Kind::Matrix, 64, &[0])];
        let paired: &[Issued] = &[(0, Kind::Vector, 0, &[]), (1, Kind::Reduction, 64, &[0])];
        let joined: &[Issued] = &[
            (0, Kind::Vector, 0, &[]),
            (1, Kind::Reduction, 64, &[0]),
            (2, Kind::Vector, 0, &[]),
            (3, Kind::Reduction, 64, &[2]),
        ];
        let base = signed(&[plain, paired, paired]);
        assert_eq!(base, signed(&[plain, paired, paired]));
        for other in [
            signed(&[plain]),
            signed(&[plain, joined]),
            signed(&[paired, plain, paired]),
            signed(&[plain, plain, plain]),
        ] {
            assert_ne!(base, other);
        }
        for kind in [Kind::Reduction, Kind::Transfer, Kind::Train, Kind::Exchange] {
            assert!(!kind.movable());
        }
        assert!(Kind::Vector.movable() && Kind::Matrix.movable());
    }

    #[test]
    fn all_devices_exactly_once() {
        for n in 1..=MAX_CARDS {
            let cards: Vec<_> = (0..n).collect();
            assert!(check_cards(n, &cards).is_ok());
            assert!(check_cards(n, &cards[..n - 1]).is_err());
            assert!(check_cards(n + 1, &cards).is_err());
            if n > 1 {
                assert!(check_cards(n, &vec![0; n]).is_err());
            }
            let ranges: Vec<_> = (0..n).map(|i| (i * 6, (i + 1) * 6)).collect();
            assert!(coverage(n, 6 * n, &ranges).is_ok());
        }
        assert!(check_cards::<u8>(0, &[]).is_err());
        assert!(check_cards(9, &[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());
        for ranges in [
            [(0, 2), (1, 3)],
            [(0, 1), (2, 3)],
            [(1, 2), (2, 3)],
            [(0, 3), (3, 3)],
            [(0, 1), (1, 2)],
        ] {
            assert!(coverage(2, 3, &ranges).is_err());
        }
    }
    #[test]
    fn pipeline_retires_the_whole_group_and_drains_the_tail() {
        for cards in 1..=8 {
            for depth in 1..=cards {
                let mut w = Window::new(17, cards, depth).unwrap();
                assert!(w.ack(0, 0).is_err());
                let mut issued = 0;
                while !w.done() {
                    let start = issued;
                    while let Some(i) = w.issue() {
                        assert_eq!(i, issued);
                        issued += 1;
                    }
                    assert_eq!(issued - start, depth.min(17 - start));
                    for t in (start..issued).rev() {
                        assert!(w.ack(t, cards).is_err());
                        for rank in 0..cards {
                            if t > start || rank + 1 < cards {
                                assert!(w.issue().is_none());
                            }
                            w.ack(t, rank).unwrap();
                            assert!(w.ack(t, rank).is_err());
                        }
                    }
                }
                assert_eq!(issued, 17);
                assert!(w.issue().is_none());
            }
        }
        for (tiles, cards, depth) in [
            (0, 2, 1),
            (1, 1, 0),
            (2, 2, 3),
            (1, 8, 2),
            (8, 1, 2),
            (256, 9, 2),
            (257, 2, 1),
        ] {
            assert!(Window::new(tiles, cards, depth).is_err());
        }
    }
    #[test]
    fn rank_pid_and_operation_are_bound_together() {
        let ok = "3 418 12\tready";
        assert_eq!(receipt(ok, 3, 418, 12), Ok("ready"));
        assert!(receipt(ok, 2, 418, 12).is_err());
        assert!(receipt(ok, 3, 419, 12).is_err());
        assert!(receipt(ok, 3, 418, 1).is_err());
        assert!(receipt(ok, 3, 418, 13).is_err());
        assert!(receipt("0 0 1\t", 0, 0, 1).is_err());
    }
}
