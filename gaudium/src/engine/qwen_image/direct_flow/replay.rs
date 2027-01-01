//! Handles live for one render. Only the layer body is stationary. Time,
//! alternating latent inputs, Euler deltas, conditioning and VAE stay outside.
use super::*;
use crate::engine::direct_trace;
use g2cf_exec::{packets::dag::Dag, runtime::dag::PreparedDag};
use std::{cell::Cell, collections::HashMap};

type Region = (u64, u64);
pub(super) fn region(s: Span) -> Region {
    (s.address(), s.bytes())
}

#[derive(Hash, PartialEq, Eq, Debug)]
pub(super) struct Output {
    n: usize,
    k: usize,
    fp8: bool,
    weight: Region,
    channel: Region,
    destination: Region,
}

#[derive(Hash, PartialEq, Eq, Debug)]
pub(super) enum Key {
    Launch {
        kernel: usize,
        points: u32,
        scalars: [Option<u32>; 2],
        views: [Option<(Region, u32, Option<u32>)>; 5],
    },
    Projection {
        rows: usize,
        buffers: [Region; 3],
        x: Region,
        outputs: [Option<Output>; 3],
        tail: Option<Region>,
    },
    Copy([(Region, Region); 2]),
    Attention {
        plan: matrix::Plan,
        slots: Region,
        operands: [Region; 4],
    },
}

// TODO(proof #1217): equal keys in a render have identical staged code, launch geometry, scalar bits, ordered reads and writes.
impl Key {
    pub(super) fn launch(
        kernel: usize,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        points: u32,
    ) -> Option<Self> {
        if views.len() > 5
            || scalars.len() > 2
            || views.iter().any(|(_, d)| !(1..=2).contains(&d.len()))
        {
            return None;
        }
        Some(Self::Launch {
            kernel,
            points,
            scalars: std::array::from_fn(|i| scalars.get(i).copied()),
            views: std::array::from_fn(|i| {
                views
                    .get(i)
                    .map(|(s, d)| (region(*s), d[0], d.get(1).copied()))
            }),
        })
    }
    pub(super) fn projection(
        rows: usize,
        buffers: [Span; 3],
        x: Span,
        outputs: &[Projection],
        tail: Option<Span>,
    ) -> Option<Self> {
        if outputs.len() > 3 {
            return None;
        }
        Some(Self::Projection {
            rows,
            buffers: buffers.map(region),
            x: region(x),
            tail: tail.map(region),
            outputs: std::array::from_fn(|i| {
                outputs.get(i).map(|p| Output {
                    n: p.matrix.n,
                    k: p.matrix.k,
                    fp8: p.matrix.fp8,
                    weight: region(p.weight),
                    channel: region(p.channel),
                    destination: region(p.y),
                })
            }),
        })
    }
}

/// Which kept programs each denoising step used again.
#[derive(Default)]
struct Coverage {
    step: usize,
    seen: usize,
    /// The layers of this step used every kept program.
    whole: bool,
    /// The steps that replayed and finished, by index.
    full: Vec<usize>,
}

impl Coverage {
    fn begin(&mut self, step: usize) {
        self.step = step;
        self.seen = 0;
        self.whole = false;
    }
    /// `last` is the step that used or prepared this program before.
    fn hit(&mut self, last: &mut usize) {
        if *last != self.step {
            *last = self.step;
            self.seen += 1;
        }
    }
    /// The layers are done. They replayed only if they used every kept program and prepared none.
    fn layers_done(&mut self, kept: usize) {
        self.whole = self.step > 0 && kept > 0 && self.seen == kept;
    }
    /// The step has its latent. One that is stopped before that is never counted.
    fn step_done(&mut self) {
        if std::mem::take(&mut self.whole) {
            self.full.push(self.step);
        }
    }
    /// Which they were, counted from one as in the progress of a request. A bare count could hide
    /// a step that missed a program behind another one.
    fn steps(&self) -> String {
        let steps: Vec<_> = self.full.iter().map(|i| (i + 1).to_string()).collect();
        format!("[{}]", steps.join(","))
    }
    #[cfg(test)]
    fn end(&mut self, kept: usize) {
        self.layers_done(kept);
        self.step_done();
    }
}

#[test]
fn a_replayed_step_uses_every_kept_program() {
    let mut c = Coverage::default();
    let mut last = [0; 3];
    // Repeats inside the first step are hits, and no replayed step.
    c.begin(0);
    for _ in 0..9 {
        c.hit(&mut last[0]);
    }
    c.end(3);
    assert_eq!((c.seen, c.steps()), (0, "[]".into()));
    c.begin(1);
    for i in [0, 1, 1, 2, 0] {
        c.hit(&mut last[i]);
    }
    c.end(3);
    assert_eq!((c.seen, c.steps()), (3, "[2]".into()));
    // One program is not used, however often the others are.
    c.begin(2);
    for i in [0, 1, 0, 1] {
        c.hit(&mut last[i]);
    }
    c.end(3);
    assert_eq!(c.steps(), "[2]");
    // A program prepared in this step carries this step, so it is kept but not seen.
    c.begin(3);
    let mut late = 3;
    for last in &mut last {
        c.hit(last);
    }
    c.hit(&mut late);
    c.end(4);
    assert_eq!(c.steps(), "[2]");
    // Nothing kept is no replay.
    c.begin(4);
    c.end(0);
    assert_eq!(c.steps(), "[2]");
    // A step that is stopped between its layers and its latent is not counted, then or later.
    c.begin(5);
    let mut last = [4; 3];
    for last in &mut last {
        c.hit(last);
    }
    c.layers_done(3);
    assert_eq!(c.steps(), "[2]");
    c.begin(6);
    c.step_done();
    assert_eq!(c.steps(), "[2]");
    // The next whole step shows by its number that the ones before it did not count.
    c.begin(7);
    for last in &mut last {
        c.hit(last);
    }
    c.end(3);
    assert_eq!(c.steps(), "[2,8]");
}

#[derive(Default)]
pub(in crate::engine::qwen_image) struct Programs {
    pub(super) active: bool,
    pub(super) disabled: bool,
    /// Runs of a program that was already prepared.
    hits: usize,
    coverage: Coverage,
    /// Programs that a later step had to prepare.
    late: usize,
    /// Programs that could not be kept for lack of command pages.
    unkept: usize,
    reserve: usize,
    // The program, its output and the last step that used it.
    entries: HashMap<Key, (PreparedDag, Option<Span>, usize)>,
}

impl Programs {
    // TODO(proof #1217): retaining a program leaves room for the largest command bound seen in this render. Larger future binds are checked again.
    fn retain(&mut self, bound: usize, free_after: usize) -> bool {
        self.reserve = self.reserve.max(bound);
        free_after >= self.reserve
    }

    pub(super) fn begin_step(&mut self, step: usize) {
        self.coverage.begin(step);
    }

    pub(super) fn layers_done(&mut self) {
        self.coverage.layers_done(self.entries.len());
    }

    pub(super) fn step_done(&mut self) {
        self.coverage.step_done();
    }

    fn summary(&self) -> String {
        let pages: usize = self.entries.values().map(|(p, ..)| p.command_pages()).sum();
        format!(
            "image replay programs={} command_pages={pages} hits={} replayed_steps={} late={} unkept={} capacity_fallback={}",
            self.entries.len(),
            self.hits,
            self.coverage.steps(),
            self.late,
            self.unkept,
            self.disabled || self.unkept > 0
        )
    }

    /// One line per single-lane render, the only sign outside that replay ran.
    pub(in crate::engine::qwen_image) fn report(&self) {
        crate::log_behind!("{}", self.summary());
    }

    /// A render that ends early still holds its programs. Say so before they go.
    pub(in crate::engine::qwen_image) fn report_unfinished(&self) {
        if !self.entries.is_empty() {
            self.report();
        }
    }
}

#[derive(Default)]
pub(in crate::engine::qwen_image) struct Pages {
    free: Option<usize>,
    bound: Cell<usize>,
}

impl Pages {
    fn short(&self) -> bool {
        self.free.is_some_and(|free| self.bound.get() > free)
    }

    // TODO(proof #1217): the binder checks the command bound before reservation, a shortage retires all cached handles before retry.
    pub(in crate::engine::qwen_image) fn check(
        &self,
        nodes: &[Node],
    ) -> crate::engine::direct_graph::Result<()> {
        if self.free.is_none() {
            return Ok(());
        }
        self.bound.set(Dag::command_pages_upper_bound(nodes)?);
        if self.short() {
            return Err("insufficient free command pages for image program".into());
        }
        Ok(())
    }
}

// TODO(proof #1217): release every drained handle once even if a previous release failed.
fn release_all<P>(
    programs: impl Iterator<Item = P>,
    mut release: impl FnMut(P) -> Result<()>,
) -> Result<()> {
    let mut result = Ok(());
    for program in programs {
        result = result.and(release(program));
    }
    result
}

#[test]
fn a_release_error_does_not_strand_later_handles() {
    let mut released = vec![];
    let result = release_all(0..5, |i| {
        released.push(i);
        if i == 1 || i == 3 {
            Err(format!("failed at {i}"))
        } else {
            Ok(())
        }
    });
    assert_eq!(released, [0, 1, 2, 3, 4]);
    assert_eq!(result.unwrap_err(), "failed at 1");
}

impl Device<'_> {
    pub(in crate::engine::qwen_image) fn release_programs(&mut self) -> Result<()> {
        self.programs.active = false;
        release_all(self.programs.entries.drain(), |(_, (program, ..))| {
            self.session.release(program).map_err(err)
        })
    }

    pub(super) fn reusable(
        &mut self,
        kind: &str,
        key: impl FnOnce() -> Option<Key>,
        mut bind: impl FnMut(&mut DagSession, &Pages) -> Result<(PreparedDag, Option<Span>)>,
    ) -> Result<Option<Span>> {
        self.check()?;
        let key = if self.programs.active && self.marked.is_none() {
            key()
        } else {
            None
        };
        if let Some((program, out, last)) = key.as_ref().and_then(|k| self.programs.entries.get_mut(k)) {
            direct_trace::run_drained(self.session, &[&*program]).map_err(err)?;
            self.programs.hits += 1;
            self.programs.coverage.hit(last);
            return Ok(*out);
        }
        self.programs.late += usize::from(key.is_some() && self.programs.coverage.step > 0);
        let pages = Pages {
            free: if key.is_some() || !self.programs.entries.is_empty() {
                Some(self.session.free_command_pages())
            } else {
                None
            },
            bound: Cell::new(0),
        };
        let prepared = bind(self.session, &pages);
        if prepared.is_err() && pages.short() {
            self.programs.disabled = true;
            self.programs.unkept += usize::from(key.is_some());
            self.release_programs()?;
            self.check()?;
            // Return to the ordinary single-program binder. Its own checks
            // still apply when no other handles occupy command pages.
            let retry = Pages::default();
            let (program, out) = bind(self.session, &retry)?;
            self.run(kind, program)?;
            return Ok(out);
        }
        let (program, out) = prepared?;
        // Programs at the tail of a large grid can still run one at a
        // time while the retained prefix continues to replay.
        let replayable = key.is_some();
        if let Some(key) = key.filter(|_| {
            self.programs
                .retain(pages.bound.get(), self.session.free_command_pages())
        }) {
            let run = self
                .check()
                .and_then(|()| direct_trace::run_drained(self.session, &[&program]).map_err(err));
            self.programs.entries.insert(key, (program, out, self.programs.coverage.step));
            run?;
        } else {
            self.programs.unkept += usize::from(replayable);
            self.run(kind, program)?;
        }
        Ok(out)
    }
}

#[test]
fn leave_space_for_uncached_programs() {
    let mut p = Programs::default();
    // tools/bench/image_replay_check.py reads this line.
    assert_eq!(
        p.summary(),
        "image replay programs=0 command_pages=0 hits=0 replayed_steps=[] late=0 unkept=0 capacity_fallback=false"
    );
    // One program that found no room is a fallback, although the others replay on.
    let short = Programs {
        hits: 7,
        late: 2,
        unkept: 1,
        coverage: Coverage {
            full: vec![1, 3],
            ..Coverage::default()
        },
        ..Programs::default()
    };
    assert_eq!(
        short.summary(),
        "image replay programs=0 command_pages=0 hits=7 replayed_steps=[2,4] late=2 unkept=1 capacity_fallback=true"
    );
    let ended = Programs {
        disabled: true,
        ..Programs::default()
    };
    assert!(ended.summary().ends_with("capacity_fallback=true"));
    assert!(p.retain(3, 15));
    assert!(p.retain(10, 10));
    assert!(!p.retain(1, 9));
    assert!(p.retain(2, 10));
    assert!(!p.retain(11, 10));
}

#[test]
fn exact_replay_identity_and_pages() {
    use g2cf_exec::arena::Arena;
    let mut a = Arena::hbm(0x1001_6000_8000_0000, 1 << 24).unwrap();
    let [x, y, z] = [0; 3].map(|_| a.persistent(4096, 256).unwrap());
    let key = |k, v, d: &[u32], s: &[u32], n| Key::launch(k, &[(v, d)], s, n);
    let first = key(0, x, &[4, 8], &[1], 32);
    assert!(first.is_some());
    assert_eq!(first, key(0, x, &[4, 8], &[1], 32));
    assert_ne!(first, key(1, x, &[4, 8], &[1], 32));
    assert_ne!(first, key(0, y, &[4, 8], &[1], 32));
    assert_ne!(first, key(0, x, &[8, 4], &[1], 32));
    assert_ne!(first, key(0, x, &[4, 8], &[1, 0], 32));
    assert_ne!(first, key(0, x, &[4, 8], &[1], 64));
    assert!(key(0, x, &[1, 2, 3], &[], 32).is_none());
    let proj = |weight, channel| {
        Key::projection(
            128,
            [x, y, z],
            x,
            &[Projection {
                matrix: Matrix {
                    n: D,
                    k: D,
                    fp8: true,
                },
                weight,
                channel,
                y,
            }],
            None,
        )
    };
    assert_ne!(proj(y, z), proj(x, z));
    assert_ne!(proj(y, z), proj(y, x));
    let nodes = copies(x, y).unwrap();
    let pages = Dag::command_pages_upper_bound(&nodes).unwrap();
    for free in [pages - 1, pages] {
        let p = Pages {
            free: Some(free),
            bound: Cell::new(0),
        };
        assert_eq!(p.check(&nodes).is_err(), free < pages);
        assert_eq!(p.short(), free < pages);
    }
}
