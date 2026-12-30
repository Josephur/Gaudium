//! Portable, card-free decisions shared by the experiment runner and host tests.
// The engine's own scheduler: a candidate differs from what serving runs only in its weights.
pub use super::priority::{issue, mapping, Weights, Work};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

pub const MIB: u64 = 1 << 20;
pub const MAX_VARIANTS: usize = 64;
pub const MAX_ROWS: usize = 1024;
pub const MAX_PREFILL: usize = 8192;
pub const STEP_ROWS: u32 = 16;
/// The longest context a session may ask for, and the longest stream a replay reads: the largest
/// context any served model has. A load still has to fit its own model and card.
pub const MAX_CONTEXT: usize = 1 << 20;
/// Maximum prefix length before a measured tile or step; checked against loaded context and prompt.
pub const MAX_PREFIX: usize = MAX_CONTEXT;
/// 4 KiB command pages consumed by one 64 KiB staged TPC kernel window.
pub const CODE_WINDOW_PAGES: usize = 16;
/// Minimum 4 KiB command pages kept free for prepared DAGs (8 MiB).
pub const MIN_CMD_RESERVE_PAGES: usize = 2048;

/// Distinct 64 KiB kernel windows that still fit in the shared command/code pool while reserving
/// 1.5x the control's prepared command pages (and at least 8 MiB) for upcoming DAGs.
// TODO(proof #1217): staging a kernel only when `code_slots_left >= 1` leaves at least `max(1.5 * control_cmd_pages, 2048)` total 4 KiB pages for command preparation.
pub fn code_slots_left(total_cmd_pages: usize, control_cmd_pages: usize) -> usize {
    let reserve = control_cmd_pages
        .saturating_add(control_cmd_pages / 2)
        .max(MIN_CMD_RESERVE_PAGES);
    total_cmd_pages.saturating_sub(reserve) / CODE_WINDOW_PAGES
}

/// Lower median of a non-empty slice of nanosecond timings (0 when empty).
pub fn median_ns(samples: &[u128]) -> u128 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

/// Relative drift in percent between two control medians: `|a - b| / min(a, b) * 100`.
pub fn drift_pct(a: u128, b: u128) -> f64 {
    let lo = a.min(b);
    if lo == 0 {
        return 0.0;
    }
    (a.abs_diff(b) as f64 / lo as f64) * 100.0
}

/// Percentage saved by `candidate` relative to `control` (positive = faster, negative = slower).
pub fn delta_pct(control_ns: u128, candidate_ns: u128) -> f64 {
    if control_ns == 0 {
        return 0.0;
    }
    ((control_ns as f64 - candidate_ns as f64) / control_ns as f64) * 100.0
}

// TODO(proof #1217): every GDP block has two disjoint convolution sides wide enough for a full writing step.
pub fn check_ring(slots: u32, conv_bytes: u64, slot_bytes: u64) -> Result<(), String> {
    if slots != 2
        || slot_bytes == 0
        || slot_bytes.checked_mul(2 * u64::from(STEP_ROWS)) != Some(conv_bytes)
    {
        return Err("Rapid requires two GDP state slots and a two-sided convolution ring".into());
    }
    Ok(())
}

#[test]
fn writing_has_both_convolution_sides() {
    assert!(check_ring(2, 32 * 128, 128).is_ok());
    assert!(check_ring(1, 128, 128).is_err());
    assert!(check_ring(2, 16 * 128, 128).is_err());
    assert!(check_ring(2, 0, 0).is_err());
    assert!(check_ring(2, 0, 1 << 59).is_err());
}

// TODO(proof #1217): extra work space fits after all existing reservations and leaves a safety margin.
pub fn extra_scratch(free: u64, request: Option<u64>) -> Result<u64, String> {
    let safe = free.saturating_sub(256 * MIB) / MIB;
    let mib = request.unwrap_or_else(|| (safe / 8).min(128));
    if mib > safe {
        return Err(format!("requested {mib} MiB extra, at most {safe} MiB fits with the safety margin. Use --reserve-mib auto"));
    }
    Ok(mib * MIB)
}

// TODO(proof #1217): a round's own sample count obeys the same 2..=20 bound as the session's.
pub fn samples(raw: &str) -> Result<usize, String> {
    let digits = raw.strip_suffix('\n').unwrap_or(raw);
    digits
        .parse()
        .ok()
        .filter(|n| (2..=20).contains(n) && digits.bytes().all(|c| c.is_ascii_digit()))
        .ok_or_else(|| format!("samples must be one integer from 2 to 20, got {raw:?}"))
}

#[test]
fn a_round_can_set_its_own_bounded_sample_count() {
    assert_eq!(samples("2"), Ok(2));
    assert_eq!(samples("20\n"), Ok(20));
    for bad in [
        "", "\n", "1", "21", "+3", " 3", "3 ", "3\n\n", "3 4", "3.0", "-3",
    ] {
        assert!(samples(bad).is_err(), "{bad:?}");
    }
}

/// Compare the last two triples so an isolated slow start cannot set the baseline.
pub fn steady(ns: &[u128]) -> bool {
    if ns.len() < 6 {
        return false;
    }
    let middle = |x: &[u128]| {
        let mut a = [x[0], x[1], x[2]];
        a.sort_unstable();
        a[1]
    };
    let last = &ns[ns.len() - 6..];
    let (a, b) = (middle(&last[..3]), middle(&last[3..]));
    a.abs_diff(b) <= a.min(b) / 100
}

#[test]
fn warm_up_checks_two_successive_medians() {
    assert!(!steady(&[100, 100, 100]));
    assert!(!steady(&[120, 110, 109, 105, 101, 100]));
    assert!(steady(&[120, 110, 109, 105, 101, 100, 101, 100, 500]));
    assert!(steady(&[100, 100, 100, 101, 101, 101]));
}

/// Whether the candidates of a round end inside the lease, judged from the wall time of one
/// of the round's own control arms. Every candidate is followed by a control, and a first
/// bind of new code is slower than a rebind, hence the margin. Returns the seconds needed
/// and the seconds left when the round does not fit.
// TODO(proof #1217): a round starts its candidates only when its projection ends inside the lease.
pub fn round_fits(arm_us: u128, trials: usize, left_s: u64) -> Result<(), (u64, u64)> {
    let us = arm_us
        .saturating_mul(2 * trials as u128)
        .saturating_mul(115)
        / 100;
    let need = u64::try_from(us.div_ceil(1_000_000)).unwrap_or(u64::MAX);
    if need > left_s {
        return Err((need, left_s));
    }
    Ok(())
}

#[test]
fn a_round_starts_only_when_its_projection_fits_the_lease() {
    // Ten candidates and ten controls of 2 s each, plus 15 %: 46 s.
    assert_eq!(round_fits(2_000_000, 10, 46), Ok(()));
    assert_eq!(round_fits(2_000_000, 10, 45), Err((46, 45)));
    assert_eq!(round_fits(1, 1, 0), Err((1, 0)));
    assert_eq!(round_fits(0, 64, 0), Ok(()));
    assert_eq!(
        round_fits(u128::MAX, 64, u64::MAX - 1),
        Err((u64::MAX, u64::MAX - 1))
    );
}

/// Positions of one block of a replay: several tiles of a long prompt.
pub const BLOCK_ROWS: usize = 4096;
/// Most tokens a replay generates in one block.
pub const MAX_GENERATE: usize = 512;
/// Blocks the control reads again after a candidate that filled the whole context. The load
/// must answer them as before.
pub const ANCHOR_BLOCKS: usize = 2;
/// Blocks of one window: the last block before a depth of the ladder and the first one behind it.
pub const WINDOW_BLOCKS: usize = 2;
/// Most positions a control keeps in one replay for windows to start from.
pub const MAX_MARKS: usize = 16;
/// Context depths at which a replay reports its speed and places its windows. Its end is always
/// the last one.
pub const LADDER: [usize; 6] = [8192, 32768, 65536, 131072, 249856, 524288];

/// A token replay. The context is filled in blocks of `BLOCK_ROWS` positions, each starting
/// where serving starts a tile of a long prompt. The first `wide()` positions of a block are
/// read from the stream as one stretch of a prompt, which the engine cuts into its own tiles.
/// The engine then generates the last `generate` tokens of the block with its decode step, each
/// from its own last choice. Reading a stream is not generating it: only these tokens count as
/// generated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replay {
    pub generate: usize,
    /// Blocks of a window. The control fills the whole context and each candidate replays only
    /// the windows, from the control's state. Zero: every candidate fills the whole context.
    pub window: usize,
}

impl Replay {
    /// Rows of a block that are read wide.
    // TODO(proof #1217): the rows read and the tokens generated fill a block exactly, and most of it is read.
    pub fn wide(self) -> usize {
        BLOCK_ROWS - self.generate.min(MAX_GENERATE)
    }

    /// Positions of the context that `blocks` blocks fill.
    // TODO(proof #1217): a replay of n blocks fills n whole blocks from position zero, without overflow.
    pub fn positions(self, blocks: usize) -> Option<usize> {
        blocks.checked_mul(BLOCK_ROWS)
    }

    /// Checked positions of one block: one behind the rows read and one behind every generated token.
    pub fn checks(self) -> usize {
        1 + self.generate
    }

    /// The context position whose token check `k` of `block` predicts: check zero follows the
    /// rows read wide, every later one a generated token.
    // TODO(proof #1217): the checks of a block predict rising positions, the last of them the first position of the next block.
    pub fn predicted(self, block: usize, k: usize) -> usize {
        block * BLOCK_ROWS + self.wide() + k
    }

    /// The stretches of blocks a candidate replays, in rising order: the whole context, or with
    /// windows the first blocks, the blocks around every depth of the ladder and the last blocks.
    // TODO(proof #1217): the stretches are disjoint, rising, inside the replay, and need at most MAX_MARKS starts.
    pub fn windows(self, blocks: usize) -> Vec<(usize, usize)> {
        if self.window == 0 {
            return vec![(0, blocks)];
        }
        let half = self.window / 2;
        let mut spans = vec![(0, self.window.min(blocks))];
        for end in ladder(blocks) {
            let first = if end == blocks {
                blocks.saturating_sub(self.window)
            } else {
                end - half.min(end)
            };
            let span = (first, (first + self.window).min(blocks));
            let last = spans.last_mut().expect("one stretch");
            if span.0 <= last.1 {
                last.1 = last.1.max(span.1);
            } else {
                spans.push(span);
            }
        }
        spans
    }

    /// The stretches the control repeats after a candidate: the windows, or the first blocks
    /// after a candidate that filled the whole context.
    pub fn repeats(self, blocks: usize) -> Vec<(usize, usize)> {
        if self.window == 0 {
            vec![(0, ANCHOR_BLOCKS.min(blocks))]
        } else {
            self.windows(blocks)
        }
    }
}

/// The block counts at which a replay of `blocks` blocks closes a speed segment, in rising order.
// TODO(proof #1217): the segments of a replay are disjoint, in order, and end at its last block.
pub fn ladder(blocks: usize) -> Vec<usize> {
    let mut ends: Vec<_> = LADDER
        .iter()
        .map(|rows| rows / BLOCK_ROWS)
        .filter(|&end| end < blocks)
        .collect();
    ends.push(blocks);
    ends
}

#[test]
fn a_replay_reports_at_the_ladder_depths_and_at_its_end() {
    assert_eq!(ladder(1), [1]);
    assert_eq!(ladder(2), [2]);
    assert_eq!(ladder(3), [2, 3]);
    assert_eq!(ladder(32), [2, 8, 16, 32]);
    assert_eq!(ladder(250), [2, 8, 16, 32, 61, 128, 250]);
    assert!(LADDER.iter().all(|rows| rows.is_multiple_of(BLOCK_ROWS)));
}

#[test]
fn every_block_of_a_replay_ends_with_generated_tokens() {
    let r = Replay { generate: 32, window: 0 };
    assert_eq!((r.wide(), r.checks()), (4064, 33));
    assert_eq!(Replay { generate: 512, window: 0 }.wide(), 3584);
    assert_eq!(Replay { generate: 0, window: 0 }.wide(), 4096);
    assert_eq!(r.positions(2), Some(8192));
    assert_eq!(r.positions(usize::MAX), None);
    // A check predicts the position behind what was read: the last one of a block the next block's first.
    assert_eq!((r.predicted(0, 0), r.predicted(1, 0)), (4064, 4096 + 4064));
    assert_eq!((r.predicted(1, 1), r.predicted(1, 32)), (4096 + 4065, 8192));
}

#[test]
fn the_windows_of_a_replay_lie_around_the_ladder_and_at_both_ends() {
    let r = Replay { generate: 32, window: WINDOW_BLOCKS };
    assert_eq!(r.windows(1), [(0, 1)]);
    assert_eq!(r.windows(2), [(0, 2)]);
    assert_eq!(r.windows(3), [(0, 3)]);
    assert_eq!(r.windows(10), [(0, 3), (7, 10)]);
    assert_eq!(r.windows(32), [(0, 3), (7, 9), (15, 17), (30, 32)]);
    let all = r.windows(256);
    assert_eq!(all, [(0, 3), (7, 9), (15, 17), (31, 33), (60, 62), (127, 129), (254, 256)]);
    assert!(all.iter().filter(|s| s.0 != 0).count() < MAX_MARKS);
    assert_eq!(r.repeats(256), all);
    let whole = Replay { generate: 32, window: 0 };
    assert_eq!(whole.windows(256), [(0, 256)]);
    assert_eq!((whole.repeats(256), whole.repeats(1)), (vec![(0, 2)], vec![(0, 1)]));
}

/// A short digest of one row of scores, for comparing two replays row by row.
// TODO(proof #1217): rows with different bits or a different order of bits fold to different digests in practice, and equal rows always fold alike.
pub fn fold(scores: &[f32]) -> u64 {
    scores.iter().fold(0x9e37_79b9_7f4a_7c15, |h, v| {
        (h ^ u64::from(v.to_bits()))
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(23)
    })
}

#[test]
fn a_score_digest_sees_values_signs_and_order() {
    let row = [0.5f32, -1.0, 3.25, 0.0];
    assert_eq!(fold(&row), fold(&row));
    assert_ne!(fold(&row), fold(&[0.5, -1.0, 0.0, 3.25]));
    assert_ne!(fold(&row), fold(&[0.5, -1.0, 3.25, -0.0]));
    assert_ne!(fold(&row), fold(&row[..3]));
    assert_ne!(fold(&[]), fold(&[0.0]));
}

/// Whether the candidates of a replay end inside the lease, judged from the wall time of the
/// control's own replay of `blocks` blocks. Every candidate replays `each` blocks: its own and
/// the control's repeat. The blocks count 15 % more than the control's. With windows (`cold`)
/// every candidate adds twenty seconds: both of its arms start a window on programs that have
/// not run yet. Measured on one card at 65,536 positions: 38 s a candidate, projected 50 s.
/// With windows the control also replays them once before the first candidate, the way a
/// candidate does: half of `each` and ten seconds more.
// TODO(proof #1217): a replay starts its candidates only when its projection ends inside the lease.
pub fn replay_fits(
    walk_us: u128,
    blocks: usize,
    each: usize,
    cold: bool,
    trials: usize,
    left_s: u64,
) -> Result<(), (u64, u64)> {
    let own = if cold { each as u128 / 2 } else { 0 };
    let passes = (trials as u128)
        .saturating_mul(each as u128)
        .saturating_add(own);
    let us = walk_us.saturating_mul(passes) / (blocks.max(1) as u128);
    let us = (us.saturating_mul(115) / 100).saturating_add(if cold {
        20_000_000 * trials as u128 + 10_000_000
    } else {
        0
    });
    let need = u64::try_from(us.div_ceil(1_000_000)).unwrap_or(u64::MAX);
    if need > left_s {
        return Err((need, left_s));
    }
    Ok(())
}

#[test]
fn a_replay_starts_only_when_its_candidates_fit_the_lease() {
    // Three candidates of 100 s each over 100 blocks, two anchor blocks after each, plus 15 %: 352 s.
    assert_eq!(replay_fits(100_000_000, 100, 102, false, 3, 352), Ok(()));
    assert_eq!(replay_fits(100_000_000, 100, 102, false, 3, 351), Err((352, 351)));
    // A one-block replay is followed by a control as long as itself.
    assert_eq!(replay_fits(1_000_000, 1, 2, false, 1, 2), Err((3, 2)));
    // Twelve candidates in windows: 32 of 1,024 blocks each and 16 for the control's own pass, plus 15 %,
    // and twenty seconds for the cold starts of each candidate, ten for the control's pass.
    assert_eq!(replay_fits(600_000_000, 1024, 32, true, 12, 520), Ok(()));
    assert_eq!(replay_fits(600_000_000, 1024, 32, true, 12, 519), Err((520, 519)));
    // A whole fill of an hour leaves room for two candidates in 26 minutes.
    assert_eq!(replay_fits(3_600_000_000, 256, 30, true, 2, 26 * 60), Ok(()));
    assert!(replay_fits(3_600_000_000, 256, 30, true, 3, 26 * 60).is_err());
    assert_eq!(replay_fits(0, 1024, 1026, false, 64, 0), Ok(()));
    assert_eq!(
        replay_fits(u128::MAX, 1024, 1026, false, 64, u64::MAX - 1),
        Err((u64::MAX, u64::MAX - 1))
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub file: String,
    pub pin: [u8; 48],
}

/// The switches a line leaves as the engine resolved them for this session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inherit {
    pub chain: bool,
    pub time: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trial {
    pub id: String,
    pub phase: Phase,
    pub prefix: usize,
    pub rows: usize,
    pub tile: usize,
    pub pipeline: Option<usize>,
    pub chain: bool,
    pub merge: bool,
    pub time: bool,
    /// None for a line of the older form, which names every switch.
    pub inherit: Option<Inherit>,
    pub weights: Weights,
    pub kernels: Vec<Kernel>,
    pub orders: Option<String>,
    /// A token replay that fills `rows` positions. `phase` names the programs its candidates change.
    pub replay: Option<Replay>,
}

fn number(s: &str) -> Result<usize, String> {
    s.parse()
        .map_err(|_| format!("expected a nonnegative integer, got {s:?}"))
}
fn flag(s: &str) -> Result<bool, String> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("expected 0 or 1, got {s:?}")),
    }
}

/// Chain, merge and time. `-` in the column of the lost merge switch marks a line that may leave
/// the other two to the engine with `-`. A line without that mark means what it always did.
// TODO(proof #1217): a two-valued line parses as before, and an inherited switch is never read as a named one.
fn switches(fields: [&str; 3]) -> Result<([bool; 3], Option<Inherit>), String> {
    let [chain, merge, time] = fields;
    if merge != "-" {
        return Ok(([flag(chain)?, flag(merge)?, flag(time)?], None));
    }
    let named = |s| if s == "-" { Ok(false) } else { flag(s) };
    let inherit = Inherit {
        chain: chain == "-",
        time: time == "-",
    };
    Ok(([named(chain)?, false, named(time)?], Some(inherit)))
}

fn ident(s: &str) -> bool {
    (1..=80).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

impl Trial {
    // TODO(proof #1217): the entire replay interval belongs to the real prompt and to the allocated context.
    pub fn check_input(&self, available: usize, context: u64) -> Result<(), String> {
        let end = self.positions().ok_or("token interval overflow")?;
        if self.replay.is_some() {
            if end as u64 > context {
                return Err(format!("the replay fills {end} positions, context is {context}. Increase --context or reduce --replay"));
            }
            if end > available {
                return Err(format!("the replay needs {end} tokens, the stream has {available}. Reduce --replay, or start a new run with --prompt stream"));
            }
            return Ok(());
        }
        if end as u64 > context {
            return Err(format!("need {end} positions, context is {context}. Increase --context or reduce --prefix or --rows"));
        }
        if end > available {
            return Err(format!("need {end} tokens, prompt has {available}. Reduce --prefix or --rows, or start a new run with --prompt ab"));
        }
        Ok(())
    }

    /// Context positions the trial fills, from zero: for a replay every row read and every token generated.
    pub fn positions(&self) -> Option<usize> {
        match self.replay {
            Some(replay) => replay.positions(self.rows / BLOCK_ROWS),
            None => self.prefix.checked_add(self.rows),
        }
    }

    // TODO(proof #1217): in-flight tiles never exceed the granted stages or the number of complete prompt tiles.
    pub fn depth(&self, cards: usize) -> Result<usize, String> {
        let limit = cards.min(self.rows / self.tile);
        let depth = self.pipeline.unwrap_or(limit);
        if depth == 0 || depth > limit {
            return Err(format!("{} needs a pipeline depth in 1..={limit}", self.id));
        }
        Ok(depth)
    }

    /// The control of a round without a baseline: the engine's own program, or for lines of the
    /// older form the program with every switch off.
    pub fn control(&self) -> Self {
        Self {
            id: "control".into(),
            tile: self.rows.min(MAX_ROWS),
            pipeline: None,
            chain: false,
            merge: false,
            time: false,
            inherit: self.inherit.map(|_| Inherit {
                chain: true,
                time: true,
            }),
            weights: Weights::default(),
            kernels: Vec::new(),
            orders: None,
            ..self.clone()
        }
    }

    /// A captured schedule names the graphs of one program, so nothing else may differ from it.
    // TODO(proof #1217): orders bind only to the program they were captured from, its flags, tile and depth included.
    pub fn follows(&self, control: &Self, same_depth: bool) -> Result<(), String> {
        let shape = |t: &Self| (t.tile, t.chain, t.merge, t.time, t.inherit);
        if self.orders.is_some() && !(same_depth && shape(self) == shape(control)) {
            return Err(format!(
                "{}: a captured schedule requires this round's control, with its flags, tile and depth",
                self.id
            ));
        }
        Ok(())
    }

    // TODO(proof #1217): all variants use the same bounded, aligned prompt and write at most one planned step or tile at once.
    pub fn parse(line: &str) -> Result<Self, String> {
        let parts: Vec<_> = line.split('\t').collect();
        let [id, phase, prefix, rows, tile, chain, merge, time, scores, file, digest, extra @ ..] =
            parts.as_slice()
        else {
            return Err("bad Rapid record. Regenerate with tools/rapid plan".into());
        };
        if !ident(id) {
            return Err(format!("invalid trial name {id:?}"));
        }
        let (prefix, rows, tile) = (number(prefix)?, number(rows)?, number(tile)?);
        let ([chain, merge, time], inherit) = switches([chain, merge, time])?;
        if prefix > MAX_PREFIX || !prefix.is_multiple_of(32) {
            return Err(format!(
                "prefix must be 0..{MAX_PREFIX}, in multiples of 32"
            ));
        }
        let replays = phase.starts_with("replay-");
        let phase = match *phase {
            // A replay fills whole blocks from position zero. Its last column says how many
            // tokens of each it generates, and how many blocks a window has.
            "replay-prefill" | "replay-decode"
                if prefix == 0
                    && (BLOCK_ROWS..=MAX_CONTEXT).contains(&rows)
                    && rows.is_multiple_of(BLOCK_ROWS)
                    && tile == MAX_ROWS
                    && extra.len() == 2 =>
            {
                if *phase == "replay-prefill" {
                    Phase::Prefill
                } else if !chain && !merge {
                    Phase::Decode
                } else {
                    return Err(format!("{id} has prefill switches on a decode replay"));
                }
            }
            "prefill"
                if (32..=MAX_PREFILL).contains(&rows)
                    && (rows <= MAX_ROWS || rows.is_multiple_of(MAX_ROWS))
                    && (32..=rows.min(MAX_ROWS)).contains(&tile)
                    && tile.is_multiple_of(32)
                    && rows.is_multiple_of(tile) =>
            {
                Phase::Prefill
            }
            "decode"
                if (1..=STEP_ROWS as usize).contains(&rows) && tile == rows && !chain && !merge =>
            {
                Phase::Decode
            }
            _ => {
                return Err(format!(
                    "{id} has unsupported phase, width, grouping or tile"
                ))
            }
        };
        let weights = weights(scores)?;
        let replay = match extra {
            [_entry, shape] if replays => {
                let (generate, window) = shape
                    .split_once(':')
                    .ok_or_else(|| format!("{id} needs generated tokens and window blocks"))?;
                let (generate, window) = (number(generate)?, number(window)?);
                // Only generated tokens run a decode candidate's programs.
                if generate > MAX_GENERATE || (phase == Phase::Decode && generate == 0) {
                    return Err(format!(
                        "{id} needs 0..{MAX_GENERATE} generated tokens in each block, at least one in a decode replay"
                    ));
                }
                if window != 0 && window != WINDOW_BLOCKS {
                    return Err(format!(
                        "{id} needs windows of {WINDOW_BLOCKS} blocks, or 0 to fill the whole context"
                    ));
                }
                Some(Replay { generate, window })
            }
            _ => None,
        };
        let (extra, pipeline) = match extra {
            [_entry, _generate] if replays => (&extra[..1], None),
            [_entry, depth] if phase == Phase::Prefill => {
                let n = number(depth)?;
                if n == 0 || n > (rows / tile).min(8) {
                    return Err("pipeline must fit the number of prefill tiles and workers".into());
                }
                (&extra[..1], Some(n))
            }
            _ => (extra, None),
        };
        let orders = match extra {
            [] | ["-"] => None,
            [hash] if is_pin(hash) && weights == Weights::default() => Some((*hash).to_owned()),
            _ => return Err("a captured schedule needs its pin and no priority weights".into()),
        };
        let mut kernels = Vec::new();
        if (*file, *digest) != ("-", "-") {
            let mut targets = BTreeSet::new();
            let files = file.split(',').collect::<Vec<_>>();
            let pins = digest.split(',').collect::<Vec<_>>();
            if files.len() != pins.len() || files.len() > 16 {
                return Err(
                    "expected 1..16 distinct kernel targets and a text pin for each".into(),
                );
            }
            for (file, s) in files.into_iter().zip(pins) {
                if !ident(file)
                    || !file.ends_with(".o")
                    || !targets.insert(file)
                    || s.len() != 96
                    || !s.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(format!(
                        "{id} needs distinct kernel filenames with exact SHA-384 text pins"
                    ));
                }
                let mut pin = [0; 48];
                for (i, byte) in pin.iter_mut().enumerate() {
                    *byte =
                        u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
                }
                kernels.push(Kernel {
                    file: file.into(),
                    pin,
                });
            }
        }
        Ok(Self {
            id: (*id).into(),
            phase,
            prefix,
            rows,
            tile,
            pipeline,
            chain,
            merge,
            time,
            inherit,
            weights,
            orders,
            kernels,
            replay,
        })
    }
}

/// The candidates of a round that measures against the engine's default program.
pub fn batch(s: &str) -> Result<Vec<Trial>, String> {
    let trials = trials(s)?;
    let control = trials[0].control();
    for t in &trials {
        t.follows(&control, t.pipeline.is_none())?;
    }
    Ok(trials)
}

// TODO(proof #1217): malformed or mixed workloads fail before a round can consume card time.
pub fn trials(s: &str) -> Result<Vec<Trial>, String> {
    if s.len() > 262144 {
        return Err("Rapid plan exceeds 256 KiB".into());
    }
    let trials: Vec<_> = s.lines().map(Trial::parse).collect::<Result<_, _>>()?;
    if !(1..=MAX_VARIANTS).contains(&trials.len()) {
        return Err(format!("need 1..{MAX_VARIANTS} variants in a batch"));
    }
    let mut ids = BTreeSet::new();
    for t in &trials {
        if t.id == "control" {
            return Err("the name control is reserved for the round's baseline file".into());
        }
        if t.control() != trials[0].control() || !ids.insert(&t.id) {
            return Err(format!(
                "{} repeats a name or changes phase, prefix, rows or the form of its line. Use a separate batch",
                t.id
            ));
        }
    }
    Ok(trials)
}

fn weights(s: &str) -> Result<Weights, String> {
    let v: Vec<_> = s
        .split(',')
        .map(|x| x.parse::<i32>().map_err(|_| "invalid priority"))
        .collect::<Result<_, _>>()?;
    if v.len() != 6 || v.iter().any(|&w| !(-1024..=1024).contains(&w)) {
        return Err("need six integer priorities between -1024 and 1024".into());
    }
    Ok(Weights(v.try_into().map_err(|_| "priority length")?))
}

fn is_pin(s: &str) -> bool {
    s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Canonical shape and complete edges only. Never export addresses or tensor contents.
pub fn describe(work: &[Work]) -> String {
    let mut out = String::new();
    for (i, w) in work.iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        out.push(if w.matrix { 'M' } else { 'V' });
        let _ = write!(out, "{}", w.bytes);
        for p in &w.after {
            let _ = write!(out, ",{p}");
        }
    }
    out
}

pub type Orders = BTreeMap<String, Vec<usize>>;

// TODO(proof #1217): a supplied order has no repeated shape, target or index and must also pass mapping against the real edges.
pub fn orders(data: &str) -> Result<Orders, String> {
    let mut orders = Orders::new();
    for line in data.lines() {
        let (hash, seq) = line.split_once('\t').ok_or("malformed order")?;
        if !is_pin(hash) {
            return Err("invalid graph digest".into());
        }
        let v = seq.split(',').map(number).collect::<Result<Vec<_>, _>>()?;
        if v.len() > 65536
            || v.iter().any(|&i| i >= v.len())
            || v.iter().copied().collect::<BTreeSet<_>>().len() != v.len()
        {
            return Err("order is not a permutation".into());
        }
        if orders.insert(hash.to_owned(), v).is_some() {
            return Err("repeated graph".into());
        }
    }
    if orders.is_empty() {
        return Err("empty graph script".into());
    }
    Ok(orders)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GOOD: &str = "test\tprefill\t0\t256\t128\t1\t0\t0\t0,-1,2,0,0,0\t-\t-";
    #[test]
    fn memory_never_borrows_from_base_or_guard() {
        assert_eq!(extra_scratch(5 * MIB, None), Ok(0));
        assert_eq!(extra_scratch(1280 * MIB, None), Ok(128 * MIB));
        assert_eq!(extra_scratch(272 * MIB, None), Ok(2 * MIB));
        assert!(extra_scratch(272 * MIB, Some(17)).is_err());
        assert!(extra_scratch(u64::MAX, Some(u64::MAX)).is_err());
    }
    #[test]
    fn bounds_phase_and_names() {
        assert!(batch(GOOD).is_ok());
        let decode = "d\tdecode\t128\t1\t1\t0\t0\t1\t0,0,0,0,0,0\t-\t-";
        assert!(batch(decode).is_ok());
        for bad in [
            String::new(),
            GOOD.replace("128", "96"),
            GOOD.replace("256", "16384"),
            GOOD.replace("256", "1536"),
            GOOD.replace("test", "control"),
            GOOD.replace("-1", "1025"),
            GOOD.replace("-\t-", "../a.o\tab"),
            decode.replace("128", "99999"),
            decode.replace("128", "3"),
            format!("{GOOD}\n{GOOD}"),
            format!("{GOOD}\n{decode}"),
            format!("{GOOD}\n").repeat(MAX_VARIANTS + 1),
        ] {
            assert!(batch(&bad).is_err(), "{bad:?}");
        }
        let k = batch(&GOOD.replace("-\t-", &format!("test.o\t{}", "0a".repeat(48)))).unwrap();
        assert_eq!(k[0].kernels[0].pin, [10; 48]);
        assert!(k[0].control().kernels.is_empty());
        let pins = format!("{},{}", "0a".repeat(48), "0b".repeat(48));
        let multi = GOOD.replace("-\t-", &format!("a.o,b.o\t{pins}"));
        assert_eq!(batch(&multi).unwrap()[0].kernels.len(), 2);
        assert!(batch(&multi.replace("a.o,b.o", "a.o,a.o")).is_err());
        assert!(batch(&multi.replace("a.o,b.o", "a.o")).is_err());
        assert_eq!(k[0].control().tile, 256);
    }
    #[test]
    fn a_replay_line_fills_whole_blocks_from_zero_and_names_what_it_generates() {
        let line = "r\treplay-prefill\t0\t131072\t1024\t0\t0\t0\t0,1,0,0,0,0\t-\t-\t-\t32:2";
        let t = &batch(line).unwrap()[0];
        let wanted = Some(Replay { generate: 32, window: 2 });
        assert_eq!(
            (t.phase, t.rows, t.tile, t.replay, t.pipeline),
            (Phase::Prefill, 131072, 1024, wanted, None)
        );
        assert_eq!(t.positions(), Some(131072));
        assert_eq!(t.control().replay, wanted);
        assert!(t.check_input(131072, 131072).is_ok());
        let short = t.check_input(131071, 1 << 20).unwrap_err();
        assert!(short.contains("stream") && !short.contains("--context"));
        assert!(t
            .check_input(1 << 20, 126976)
            .unwrap_err()
            .contains("--context"));
        let decode = line.replace("replay-prefill", "replay-decode");
        assert_eq!(batch(&decode).unwrap()[0].phase, Phase::Decode);
        assert!(batch(&line.replace("\t32:2", "\t0:2")).is_ok());
        let whole = &batch(&line.replace("\t32:2", "\t32:0")).unwrap()[0];
        assert_eq!(whole.replay, Some(Replay { generate: 32, window: 0 }));
        // The longest replay fills the largest context.
        let longest = line.replace("131072", "1048576");
        assert_eq!(batch(&longest).unwrap()[0].positions(), Some(1 << 20));
        assert!(batch(&line.replace("\t32:2", "\t512:2")).is_ok());
        let hash = "01".repeat(48);
        let ordered = line.replace("0,1,0", "0,0,0").replace("\t-\t32:2", &format!("\t{hash}\t32:2"));
        assert_eq!(batch(&ordered).unwrap()[0].orders, Some(hash));
        for bad in [
            line.replace("\t0\t131072", "\t32\t131072"),
            line.replace("131072", "6144"),
            line.replace("131072", "2048"),
            line.replace("131072", "2097152"),
            line.replace("131072\t1024", "131072\t512"),
            line.replace("\t32:2", "\t513:2"),
            line.replace("\t32:2", "\t32:1"),
            line.replace("\t32:2", "\t32:4"),
            line.replace("\t32:2", "\t32"),
            line.replace("\t-\t32:2", "\t-"),
            line.replace("\t-\t32:2", ""),
            line.replace("\t32:2", "\t32:2\t1"),
            line.replace("replay-prefill", "replay"),
            decode.replace("\t32:2", "\t0:2"),
            decode.replace("1024\t0\t0\t0", "1024\t1\t0\t0"),
            // One round has one stream, one count of generated tokens, one kind of window and one kind of candidate.
            format!("{line}\n{}", line.replace("r\t", "s\t").replace("\t32:2", "\t33:2")),
            format!("{line}\n{}", line.replace("r\t", "s\t").replace("\t32:2", "\t32:0")),
            format!("{line}\n{}", decode.replace("r\t", "s\t")),
            format!("{line}\n{GOOD}"),
        ] {
            assert!(batch(&bad).is_err(), "{bad:?}");
        }
    }
    #[test]
    fn a_line_inherits_only_what_it_leaves_open() {
        let with = |flags: &str| GOOD.replace("1\t0\t0", flags);
        let parse = |flags: &str| Trial::parse(&with(flags));
        for bits in 0..4 {
            let (chain, time) = (bits & 1 == 1, bits & 2 == 2);
            let line = format!("{}\t0\t{}", u8::from(chain), u8::from(time));
            let t = parse(&line).unwrap();
            assert_eq!(
                (t.chain, t.merge, t.time, t.inherit),
                (chain, false, time, None)
            );
            let c = t.control();
            assert_eq!((c.chain, c.time, c.inherit), (false, false, None));
        }
        let all = Inherit {
            chain: true,
            time: true,
        };
        for (flags, named, inherit) in [
            ("-\t-\t-", (false, false), (true, true)),
            ("1\t-\t-", (true, false), (false, true)),
            ("0\t-\t-", (false, false), (false, true)),
            ("-\t-\t1", (false, true), (true, false)),
            ("1\t-\t0", (true, false), (false, false)),
        ] {
            let t = parse(flags).unwrap();
            let open = t.inherit.unwrap();
            assert_eq!((t.chain, t.time), named, "{flags}");
            assert_eq!((open.chain, open.time), inherit, "{flags}");
            assert_eq!(t.control().inherit, Some(all), "{flags}");
        }
        for bad in [
            "-\t0\t0", "0\t0\t-", "-\t1\t-", "2\t-\t-", "\t-\t-", "-\t--\t-",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        // One round has one control, so its lines have one form.
        let mixed = format!("{GOOD}\n{}", with("1\t-\t0").replace("test", "b"));
        assert!(batch(&mixed).unwrap_err().contains("form"));
        let decode = "d\tdecode\t128\t1\t1\t-\t-\t1\t0,0,0,0,0,0\t-\t-";
        assert!(batch(decode).is_ok());
        assert!(batch(&decode.replace("1\t-\t-\t1", "1\t1\t-\t1")).is_err());
    }
    #[test]
    fn explicit_schedules_are_bound_to_complete_graphs() {
        let hash = "01".repeat(48);
        let work = vec![
            Work {
                matrix: false,
                bytes: 0,
                after: vec![],
            },
            Work {
                matrix: true,
                bytes: 128,
                after: vec![0],
            },
        ];
        assert_eq!(describe(&work), "V0;M128,0");
        assert_eq!(orders(&format!("{hash}\t0,1")).unwrap()[&hash], vec![0, 1]);
        assert!(mapping(&[1, 0], &work).is_err());
        for bad in ["1,1", "0,2", "-1,0", "0,"] {
            assert!(orders(&format!("{hash}\t{bad}")).is_err());
        }
        assert!(orders(&format!("{hash}\t0\n{hash}\t0")).is_err());
        assert!(orders("bad\t0").is_err());
        assert!(batch(&format!("{GOOD}\t{hash}")).is_err());
        let plain = GOOD.replace("0,-1,2", "0,0,0");
        assert!(batch(&format!("{plain}\t{hash}")).is_err());
        let base = plain.replace("128\t1", "256\t0");
        assert!(batch(&format!("{base}\t{hash}")).is_ok());
        for flag in ["1\t0\t0", "0\t1\t0", "0\t0\t1"] {
            let changed = base.replacen("0\t0\t0", flag, 1);
            assert!(batch(&format!("{changed}\t{hash}")).is_err());
        }
    }

    #[test]
    fn actual_prompt_context_and_pipeline_are_distinct_limits() {
        let full = GOOD.replace("256\t128", "8192\t1024");
        let control = batch(&full).unwrap()[0].control();
        assert_eq!(control.tile, 1024);
        assert_eq!(control.depth(4), Ok(4));
        assert_eq!(control.depth(8), Ok(8));
        assert_eq!(control.depth(1), Ok(1));
        assert!(control.check_input(8192, 8192).is_ok());
        assert!(control
            .check_input(8192, 4096)
            .unwrap_err()
            .contains("--context"));
        let err = control.check_input(8177, 16384).unwrap_err();
        assert!(err.contains("--prompt ab") && !err.contains("--context"));
        let two = &batch(&format!("{full}\t-\t2")).unwrap()[0];
        assert_eq!(two.depth(4), Ok(2));
        assert!(two.depth(1).is_err());
        assert_eq!(two.control(), control);
        assert!(batch(&format!("{full}\t-\t9")).is_err());
        assert!(batch(&format!("{GOOD}\t-\t3")).is_err());
        assert!(batch(&format!("{full}\t-\t0")).is_err());
        assert!(batch(&full.replace("1024", "2048")).is_err());
    }

    #[test]
    fn code_slots_and_deep_prefix_bounds() {
        assert_eq!(code_slots_left(0, 0), 0);
        assert_eq!(code_slots_left(MIN_CMD_RESERVE_PAGES, 0), 0);
        assert_eq!(code_slots_left(MIN_CMD_RESERVE_PAGES + 15, 0), 0);
        assert_eq!(code_slots_left(MIN_CMD_RESERVE_PAGES + 16, 0), 1);
        // 128 MiB pool = 32,768 pages; 8,000 control cmd pages -> 12,000 reserve -> 1,298 slots.
        assert_eq!(code_slots_left(32_768, 8_000), (32_768 - 12_000) / 16);
        assert_eq!(code_slots_left(usize::MAX, usize::MAX), 0);
        assert_eq!(median_ns(&[30, 10, 20]), 20);
        assert!((drift_pct(100, 103) - 3.0).abs() < 1e-9);
        assert!((delta_pct(200, 190) - 5.0).abs() < 1e-9);
        let deep = "d\tprefill\t245760\t1024\t1024\t-\t-\t-\t0,0,0,0,0,0\t-\t-";
        let t = &batch(deep).unwrap()[0];
        assert_eq!((t.prefix, t.rows), (245_760, 1024));
        assert!(t.check_input(250_000, 262_144).is_ok());
        assert!(t.check_input(250_000, 131_072).is_err());
    }
}
