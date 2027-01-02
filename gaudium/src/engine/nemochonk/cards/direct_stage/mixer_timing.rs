//! Opt-in wall times of the mixers of a prompt tile (`GAUDIUM_NEMO_MIXER_TIMING`): what each program
//! took as submitted, and queue bounds for the index scan, selection, gather and recurrence inside one.
//!
//! An ordinary submission already reports how long each program took from its doorbell to its drain, and no
//! program of a sequence starts before the last one has drained. `walls` keeps those numbers instead of
//! dropping them. Parts that share a program overlap, so `queues=` runs chosen tiles with queue marks and
//! gives two bounds for each part. Nothing is written before the tile's mixers are done.
use super::*;
use crate::engine::direct_trace::{captured, Step, Untraced};
use crate::engine::nemochonk::cards::prefill_cache::{Role, Roles};
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) const MIXER_TIMING_ENV: &str = "GAUDIUM_NEMO_MIXER_TIMING";

#[derive(Clone, Debug, Default, PartialEq)]
enum Mode {
    #[default]
    Off,
    Walls,
    /// The tiles that start at these positions run marked, all others as with `Walls`.
    Queues(Vec<u64>),
}

impl Mode {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        let wrong = |v: &str| format!("{MIXER_TIMING_ENV}={v}: takes 0, walls or queues=<tile start>[,<tile start>...]");
        match value {
            None | Some("" | "0") => Ok(Self::Off),
            Some("walls") => Ok(Self::Walls),
            Some(v) => {
                let list = v.strip_prefix("queues=").ok_or_else(|| wrong(v))?;
                let at = list.split(',').map(|p| p.trim().parse::<u64>()).collect::<Result<Vec<_>, _>>();
                Ok(Self::Queues(at.map_err(|_| wrong(v))?))
            }
        }
    }
}

fn mode() -> &'static Result<Mode, String> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        let value = std::env::var_os(MIXER_TIMING_ENV);
        Mode::parse(value.as_deref().map(|v| v.to_string_lossy()).as_deref())
    })
}

/// Refuses a setting nobody can read, before the card opens.
pub(super) fn check() -> Result<(), String> {
    mode().as_ref().map(drop).map_err(Clone::clone)
}

/// Whether the prompt programs keep what their steps do.
pub(crate) fn on() -> bool {
    matches!(mode(), Ok(Mode::Walls | Mode::Queues(_)))
}

/// What a marked run told about one program.
enum Queues {
    Steps(Vec<Step>),
    /// Traced by whole lists: the starts of its windows are no starts of work.
    WholeLists,
    /// The trace had no room, so the program ran unmarked.
    Refused,
}

/// One program as it ran.
pub(super) struct ProgramTime {
    wall: Duration,
    queues: Option<Queues>,
}

/// Runs `dags` once, in order. Unmarked, this is the ordinary submission with its report kept.
// TODO(proof #1217): each program runs exactly once. Only a trace refused before its submission is run again, unmarked.
pub(super) fn run(s: &mut DagSession, dags: &[&PreparedDag], marked: bool) -> Result<Vec<ProgramTime>, String> {
    let plain = |s: &mut DagSession, dags: &[&PreparedDag]| -> Result<Vec<Duration>, String> {
        let done = s.run_sequence_streamed(dags).map_err(|e| e.to_string())?;
        if done.runs.len() != dags.len() {
            return Err(format!("{} reports for {} programs", done.runs.len(), dags.len()));
        }
        Ok(done.runs.iter().map(|r| r.report.submit_to_drain).collect())
    };
    if !marked {
        return Ok(plain(s, dags)?.into_iter().map(|wall| ProgramTime { wall, queues: None }).collect());
    }
    let mut out = Vec::with_capacity(dags.len());
    for dag in dags {
        let whole = dag.split_queue_trace_pages().is_err();
        out.push(match captured(s, dag) {
            Ok((_, steps, report)) => ProgramTime {
                wall: report.submit_to_drain,
                queues: Some(if whole { Queues::WholeLists } else { Queues::Steps(steps) }),
            },
            Err(Untraced::Refused(_)) => ProgramTime { wall: plain(s, &[*dag])?[0], queues: Some(Queues::Refused) },
            Err(Untraced::Failed(e)) => return Err(e.to_string()),
        });
    }
    Ok(out)
}

/// The bounds of each role inside one or more programs, in 50 MHz ticks.
#[derive(Clone, Debug, Default, PartialEq)]
struct Bounds {
    span: u64,
    /// No step had work queued.
    idle: u64,
    /// By [`Role::ALL`]: the time in which only steps of the role had work queued, and the time in which any had.
    roles: [[u64; 2]; Role::ALL.len()],
}

fn bit(role: Role) -> usize {
    Role::ALL.iter().position(|&r| r == role).unwrap_or(0)
}

impl Bounds {
    /// None if a dispatch cannot be traced back to steps with a role.
    // TODO(proof #1217): for each role, alone <= any <= span, and the alone times and the idle time add up to at most the span.
    fn of(steps: &[Step], roles: &[Role]) -> Option<Self> {
        let mut edges = Vec::with_capacity(2 * steps.len());
        let mut known = vec![false; roles.len()];
        for s in steps {
            if s.nodes.is_empty() || s.end < s.start {
                return None;
            }
            let mut mask = 0u16;
            for &n in &s.nodes {
                mask |= 1 << bit(*roles.get(n)?);
                known[n] = true;
            }
            edges.extend([(s.start, true, mask), (s.end, false, mask)]);
        }
        if edges.is_empty() || !known.iter().all(|&k| k) {
            return None;
        }
        edges.sort_unstable_by_key(|e| e.0);
        let (mut out, mut open, mut at) = (Self::default(), [0u32; Role::ALL.len()], 0);
        // Windows of steps with more than one role: none of them is alone then.
        let mut joint = 0u32;
        for (t, start, mask) in edges {
            let busy = open.iter().filter(|&&n| n > 0).count();
            let passed = t - at;
            for (r, _) in open.iter().enumerate().filter(|(_, &n)| n > 0) {
                out.roles[r][1] += passed;
                if busy == 1 && joint == 0 {
                    out.roles[r][0] += passed;
                }
            }
            if busy == 0 {
                out.idle += passed;
            }
            at = t;
            let step = |n: &mut u32| *n = if start { *n + 1 } else { n.saturating_sub(1) };
            open.iter_mut().enumerate().filter(|(r, _)| mask >> r & 1 == 1).for_each(|(_, n)| step(n));
            if mask.count_ones() > 1 {
                step(&mut joint);
            }
        }
        out.span = at;
        Some(out)
    }

    fn add(&mut self, other: &Self) {
        self.span += other.span;
        self.idle += other.idle;
        for (sum, part) in self.roles.iter_mut().flatten().zip(other.roles.iter().flatten()) {
            *sum += part;
        }
    }
}

/// Names a program after the mixer parts it holds.
fn kind(roles: Option<&Roles>) -> String {
    let Some(roles) = roles else { return "unlabelled".into() };
    let held = |r: &Role| roles.contains(r);
    let parts: Vec<_> = Role::ALL.iter().filter(|r| !matches!(r, Role::Matrix | Role::Copy | Role::Other) && held(r)).map(|r| r.name()).collect();
    match parts.as_slice() {
        [] if !roles.is_empty() && roles.iter().all(|&r| r == Role::Copy) => "copy".into(),
        [] => "other".into(),
        parts => parts.join("+"),
    }
}

/// The programs of one kind in a sequence.
#[derive(Default)]
struct Kind {
    programs: usize,
    wall: Duration,
    longest: Duration,
    traced: usize,
    whole_lists: usize,
    refused: usize,
    unresolved: usize,
    bounds: Bounds,
}

/// Consecutive programs between two expert steps.
struct Sequence {
    /// The block of the expert step behind it.
    before_experts: Option<usize>,
    wall: Duration,
    programs: Vec<(Option<Roles>, ProgramTime)>,
}

impl Sequence {
    fn kinds(&self) -> BTreeMap<String, Kind> {
        let mut out = BTreeMap::<String, Kind>::new();
        for (roles, p) in &self.programs {
            let k = out.entry(kind(roles.as_ref())).or_default();
            k.programs += 1;
            k.wall += p.wall;
            k.longest = k.longest.max(p.wall);
            match &p.queues {
                None => {}
                Some(Queues::WholeLists) => k.whole_lists += 1,
                Some(Queues::Refused) => k.refused += 1,
                Some(Queues::Steps(steps)) => match roles.as_ref().and_then(|r| Bounds::of(steps, r)) {
                    Some(b) => {
                        k.traced += 1;
                        k.bounds.add(&b);
                    }
                    None => k.unresolved += 1,
                },
            }
        }
        out
    }

    fn line(&self, tile: &TileTimes, at: usize) -> String {
        let block = self.before_experts.map_or("null".into(), |b| b.to_string());
        let mut line = format!(
            "[MIXER sequence stage {}] {{\"v\":1,\"lane\":{},\"pos\":{},\"rows\":{},\"at\":{at},\"marked\":{},\"before_experts\":{block},\"wall_us\":{:.1},\"kinds\":{{",
            tile.rank, tile.lane, tile.pos, tile.rows, tile.marked, us(self.wall),
        );
        for (i, (name, k)) in self.kinds().iter().enumerate() {
            let comma = if i == 0 { "" } else { "," };
            let _ = write!(
                line,
                "{comma}\"{name}\":{{\"programs\":{},\"wall_us\":{:.1},\"longest_us\":{:.1}",
                k.programs, us(k.wall), us(k.longest),
            );
            if tile.marked {
                let t = |ticks: u64| ticks as f64 / 50.0;
                let _ = write!(
                    line,
                    ",\"traced\":{},\"whole_lists\":{},\"refused\":{},\"unresolved\":{},\"span_us\":{:.1},\"idle_us\":{:.1},\"roles\":{{",
                    k.traced, k.whole_lists, k.refused, k.unresolved, t(k.bounds.span), t(k.bounds.idle),
                );
                let held = Role::ALL.iter().zip(k.bounds.roles).filter(|(_, [_, any])| *any > 0);
                for (i, (role, [alone, any])) in held.enumerate() {
                    let comma = if i == 0 { "" } else { "," };
                    let _ = write!(line, "{comma}\"{}\":[{:.1},{:.1}]", role.name(), t(alone), t(any));
                }
                line.push('}');
            }
            line.push('}');
        }
        line.push_str("}}\n");
        line
    }
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// The times of one prompt tile on this stage, kept until its mixers are done.
pub(super) struct TileTimes {
    rank: usize,
    lane: usize,
    pos: u64,
    rows: u32,
    valid: u32,
    ctx: u32,
    marked: bool,
    began: Instant,
    setup: Duration,
    sequences: Vec<Sequence>,
    experts: Duration,
    between: Duration,
}

impl TileTimes {
    /// None unless the timing is asked for.
    pub(super) fn begin(rank: usize, lane: usize, pos: u64, rows: u32, valid: u32, ctx: u32) -> Option<Self> {
        let marked = match mode() {
            Ok(Mode::Walls) => false,
            Ok(Mode::Queues(at)) => at.contains(&pos),
            Ok(Mode::Off) | Err(_) => return None,
        };
        let zero = Duration::ZERO;
        Some(Self {
            rank, lane, pos, rows, valid, ctx, marked, began: Instant::now(), setup: zero, sequences: Vec::new(),
            experts: zero, between: zero,
        })
    }

    pub(super) fn marked(&self) -> bool {
        self.marked
    }

    /// The program is there and its control rows are on the card.
    pub(super) fn ready(&mut self) {
        self.setup = self.began.elapsed();
    }

    /// `programs` answer `roles` one by one.
    pub(super) fn sequence(&mut self, before_experts: Option<usize>, since: Instant, roles: Vec<Option<Roles>>, programs: Vec<ProgramTime>) {
        let wall = since.elapsed();
        self.sequences.push(Sequence { before_experts, wall, programs: roles.into_iter().zip(programs).collect() });
    }

    pub(super) fn experts(&mut self, since: Instant) {
        self.experts += since.elapsed();
    }

    /// Writing steps that ran inside the tile, and the look for them.
    pub(super) fn between(&mut self, since: Instant) {
        self.between += since.elapsed();
    }

    fn lines(&self, wall: Duration) -> Vec<String> {
        let mut out: Vec<_> = self.sequences.iter().enumerate().map(|(i, s)| s.line(self, i)).collect();
        out.push(format!(
            "[MIXER tile stage {}] {{\"v\":1,\"lane\":{},\"pos\":{},\"rows\":{},\"valid\":{},\"ctx\":{},\"marked\":{},\"sequences\":{},\"wall_us\":{:.1},\"setup_us\":{:.1},\"sequences_us\":{:.1},\"experts_us\":{:.1},\"between_us\":{:.1}}}\n",
            self.rank, self.lane, self.pos, self.rows, self.valid, self.ctx, self.marked, self.sequences.len(), us(wall),
            us(self.setup), us(self.sequences.iter().map(|s| s.wall).sum()), us(self.experts), us(self.between),
        ));
        out
    }

    /// Writes what was kept. A tile that failed before writes nothing.
    pub(super) fn end(self) {
        let wall = self.began.elapsed();
        self.lines(wall).iter().for_each(|line| write_stage_stderr_line(line));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(nodes: &[usize], start: u64, end: u64) -> Step {
        Step { engine: "tpc", nodes: nodes.to_vec(), start, end }
    }

    #[test]
    fn only_the_two_named_modes_switch_it_on() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(Mode::parse(off), Ok(Mode::Off));
        }
        assert_eq!(Mode::parse(Some("walls")), Ok(Mode::Walls));
        assert_eq!(Mode::parse(Some("queues=0,126976")), Ok(Mode::Queues(vec![0, 126_976])));
        for wrong in ["1", "queues", "queues=", "queues=4K", "wall"] {
            assert!(Mode::parse(Some(wrong)).unwrap_err().contains(wrong));
        }
        assert!(!on(), "the tests run without it");
        assert!(TileTimes::begin(0, 0, 0, 1024, 1024, 8192).is_none());
    }

    #[test]
    fn overlapped_time_counts_for_every_part_and_alone_for_none() {
        // scan [10,50), select [30,80), nothing [80,90), a dispatch of both [90,100)
        let roles = [Role::Scan, Role::Select, Role::Scan, Role::Select];
        let b = Bounds::of(&[step(&[0], 10, 50), step(&[1], 30, 80), step(&[2, 3], 90, 100)], &roles).unwrap();
        assert_eq!((b.span, b.idle), (100, 20));
        assert_eq!(b.roles[bit(Role::Scan)], [20, 50]);
        assert_eq!(b.roles[bit(Role::Select)], [30, 60]);
        assert_eq!(b.roles[bit(Role::Gather)], [0, 0]);
        // Two windows of one role do not count twice.
        let b = Bounds::of(&[step(&[0], 0, 40), step(&[1], 20, 60)], &[Role::Gather; 2]).unwrap();
        assert_eq!(b.roles[bit(Role::Gather)], [60, 60]);
    }

    #[test]
    fn a_dispatch_or_step_out_of_sight_leaves_no_bound() {
        assert_eq!(Bounds::of(&[], &[]), None);
        assert_eq!(Bounds::of(&[step(&[], 0, 1)], &[Role::Scan]), None);
        assert_eq!(Bounds::of(&[step(&[1], 0, 1)], &[Role::Scan]), None);
        assert_eq!(Bounds::of(&[step(&[0], 2, 1)], &[Role::Scan]), None);
        assert_eq!(Bounds::of(&[step(&[0], 0, 1)], &[Role::Scan, Role::Select]), None);
    }

    #[test]
    fn a_tile_writes_its_sequences_and_marks_what_it_could_not_see() {
        let ms = Duration::from_millis;
        let roles: Roles = vec![Role::Matrix, Role::Scan, Role::Select].into();
        let steps = vec![step(&[0, 1], 0, 50), step(&[2], 50, 100)];
        let program = |queues| ProgramTime { wall: ms(2), queues };
        let mut t = TileTimes {
            rank: 2, lane: 0, pos: 4096, rows: 4096, valid: 4096, ctx: 131_072, marked: true, began: Instant::now(),
            setup: ms(1), sequences: Vec::new(), experts: ms(5), between: ms(0),
        };
        t.sequences.push(Sequence {
            before_experts: Some(27),
            wall: ms(9),
            programs: vec![
                (Some(roles.clone()), program(Some(Queues::Steps(steps)))),
                (Some(roles), program(Some(Queues::Refused))),
                (None, program(Some(Queues::WholeLists))),
                (Some(vec![Role::Copy].into()), program(Some(Queues::Steps(vec![])))),
            ],
        });
        let lines = t.lines(ms(16));
        assert_eq!(lines.len(), 2);
        let json = |l: &str| crate::json::parse_json(l[l.find('{').unwrap()..].trim()).unwrap();
        lines.iter().for_each(|l| drop(json(l)));
        let want = "\"scan+select\":{\"programs\":2,\"wall_us\":4000.0,\"longest_us\":2000.0,\"traced\":1,\"whole_lists\":0,\"refused\":1,\"unresolved\":0,\"span_us\":2.0,\"idle_us\":0.0,\"roles\":{\"scan\":[0.0,1.0],\"select\":[1.0,1.0],\"matrix\":[0.0,1.0]}}";
        assert!(lines[0].contains(want), "{}", lines[0]);
        assert!(lines[0].contains("\"unlabelled\":{\"programs\":1") && lines[0].contains("\"copy\":{\"programs\":1"));
        assert!(lines[1].contains("\"sequences\":1,\"wall_us\":16000.0,\"setup_us\":1000.0,\"sequences_us\":9000.0,\"experts_us\":5000.0"));
        t.marked = false;
        assert!(!t.lines(ms(16))[0].contains("roles"));
    }
}
