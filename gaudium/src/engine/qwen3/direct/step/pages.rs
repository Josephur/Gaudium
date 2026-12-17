//! Long attention with bounded command storage. The original one-page
//! section serves the first 4K positions. Beyond that point each layer
//! shares a four-page QK/softmax/PV program. Only active groups run.
//! Per-page sums, maxima and unnormalised values are folded once in
//! chronological order using the original attention reduction.
use super::*;
use crate::engine::qwen3::direct::{layout::Layout, KV_CHUNK, LONG};
use crate::engine::qwen4::direct::device::Lease;
use g2cf_exec::packets::dag::EdmaTransfer;
use g2cf_exec::runtime::dag::ResidentBuffer;

mod half;
const N: u64 = 4;
const HEADS: u64 = 4;
const ROWS: u64 = N * KV_CHUNK;
const GROUPS: u64 = LONG / ROWS;
const BANK: u64 = ROWS * 2048;
const LINE: u64 = 128;
const WIDTHS: [u32; 7] = [1, 8, 16, 64, 128, 256, 512];
// Per group: Q, O, scores, probabilities, partial values, max/sum.
// Per active group retain only partial values and statistics.
const fn required(t: u64) -> u64 {
    let out = 256 * 6 * t * HEADS * 4;
    let score = KV_CHUNK * 6 * t * HEADS * N * 4;
    (GROUPS + 1) * LINE
        + BANK * 2
        + out
        + out / 2
        + score
        + score / 2
        + (GROUPS + 1) * N * (out + out / 2)
}
/// Workspace of a long layout whose widest prompt tile has `rows` rows.
// TODO(rusty-bends-overhaul): only a layout with a 512-row prompt tile
// reserves its workspace. Every narrower layout keeps the 256-row extent.
pub(in super::super) const fn bytes(rows: u32) -> u64 {
    required(if rows > 256 { 512 } else { 256 })
}

pub(super) fn layer(name: &str) -> Option<usize> {
    let l = name
        .strip_prefix('L')?
        .strip_suffix("_qk")?
        .parse::<usize>()
        .ok()?;
    (l < 64 && l % 4 == 3).then_some(l)
}

// TODO(rusty-bends-overhaul): substitute only the four attention nodes.
// The preceding group owns KV writes and the following one consumes AO.
pub(super) fn check_boundaries(parts: &[Section]) -> Result<()> {
    let mut expected = (3..64).step_by(4);
    for part in parts {
        if let Some(l) = layer(&part.name) {
            if Some(l) != expected.next()
                || part.calls.len() != 10
                || !matches!(part.calls[4], Call::Kernel(..))
                || !matches!(part.calls[9], Call::Kernel(..))
                || part
                    .calls
                    .iter()
                    .filter(|c| matches!(c, Call::Project(Operation::Fp32(_))))
                    .count()
                    != 8
                || !part.edges.is_empty()
            {
                return Err(format!("invalid target attention section {}", part.name).into());
            }
        }
    }
    if expected.next().is_some() {
        return Err("incomplete long target attention".into());
    }
    Ok(())
}

struct Scratch {
    cursors: Span,
    cursor: Span,
    k: Span,
    v: Span,
    query: Span,
    answer: Span,
    scores: Span,
    prob: Span,
    partial: Span,
    stats: Span,
    values: Span,
    sums: Span,
}
impl Scratch {
    // TODO(rusty-bends-overhaul): all concurrently used spans are disjoint.
    // Different widths share one slab only across synchronous drains.
    fn new(area: Span, t: u32) -> Result<Self> {
        if !WIDTHS.contains(&t)
            || ![bytes(256), bytes(512)].contains(&area.bytes())
            || required(t.into()) > area.bytes()
            || !area.address().is_multiple_of(LINE)
        {
            return Err("bad Direct paged workspace".into());
        }
        let mut end = 0;
        let mut take = |n| -> Result<Span> {
            let x = area.subspan(end, n)?;
            end += n;
            Ok(x)
        };
        let out = 256 * 6 * u64::from(t) * HEADS * 4;
        let score = KV_CHUNK * 6 * u64::from(t) * HEADS * N * 4;
        let view = Self {
            cursors: take(GROUPS * LINE)?,
            cursor: take(LINE)?,
            k: take(BANK)?,
            v: take(BANK)?,
            query: take(out / 2)?,
            answer: take(out)?,
            scores: take(score)?,
            prob: take(score / 2)?,
            partial: take(N * out)?,
            stats: take(N * out / 2)?,
            values: take(GROUPS * N * out)?,
            sums: take(GROUPS * N * out / 2)?,
        };
        if end != required(t.into()) {
            return Err("bad attention high water".into());
        }
        Ok(view)
    }

    fn kernel(
        lib: &mut Library,
        dir: &Path,
        id: &str,
        params: &[u32],
        views: &[Span],
    ) -> Result<Call> {
        let entry = super::super::catalog::entries()
            .find(|e| e.guid == id && e.params == params && e.program.args(views).is_ok())
            .ok_or_else(|| format!("unqualified paged {id} {params:?}"))?;
        let p = entry.program;
        let slot = lib.texts.load(p, dir)?;
        Ok(Call::Kernel(slot, p.args(views)?))
    }

    fn group(&self, t: u32, lib: &mut Library, dir: &Path) -> Result<Job> {
        let rows = 6 * t;
        let score = Dense {
            kind: Format::Scores,
            m: rows,
            k: 256,
            n: 4096,
            batches: 1,
        };
        let apply = Dense {
            kind: Format::Values,
            m: rows,
            k: 4096,
            n: 256,
            batches: 1,
        };
        let mut calls = vec![];
        let project = |dense: Dense, spans: [Span; 3]| -> Result<Call> {
            let mut ops = dense.products(spans)?;
            let Some(Operation::Fp32(x)) = ops.pop() else {
                return Err("paged projection".into());
            };
            if !ops.is_empty() {
                return Err("paged projection split".into());
            }
            let y = if t >= 256 {
                if dense.kind == Format::Scores {
                    x.with_row_loop().ok_or("score rows")?
                } else {
                    x.with_split_loop(false).ok_or("value rows")?
                }
            } else if t < 16 || (t == 16 && dense.kind != Format::Scores) {
                x
            } else if dense.kind == Format::Scores {
                x.with_row_block(512).ok_or("score rows")?
            } else {
                x.with_split_rows().ok_or("value rows")?
            };
            Ok(Call::Project(Operation::Fp32(y)))
        };
        // The same query head attends to each chronological KV page.
        for i in 0..N * HEADS {
            let q = part(self.query, HEADS, i % HEADS)?;
            calls.push(project(
                score,
                [
                    q,
                    part(self.k, N * HEADS, i)?,
                    part(self.scores, N * HEADS, i)?,
                ],
            )?);
            // TODO(rusty-bends-overhaul): each page reads four completed
            // heads and writes only their disjoint probabilities and stats.
            // The next QK can issue on the MME while the TPCs process these.
            if t >= 64 && (i + 1).is_multiple_of(HEADS) {
                let page = i / HEADS;
                let origin = u32::try_from(page * KV_CHUNK)?;
                calls.push(Self::kernel(
                    lib,
                    dir,
                    "gaudium_attn_softmax_chunk",
                    &[t, 1, 0, 0, 1, origin],
                    &[
                        part(self.scores, N, page)?,
                        self.cursor.subspan(0, 4)?,
                        part(self.prob, N, page)?,
                        part(self.stats, N, page)?,
                    ],
                )?);
            }
        }
        if t < 64 {
            calls.push(Self::kernel(
                lib,
                dir,
                "gaudium_attn_softmax_chunk",
                &[t, 4, 0, 0, 1, 0],
                &[
                    self.scores,
                    self.cursor.subspan(0, 4)?,
                    self.prob,
                    self.stats,
                ],
            )?);
        }
        for i in 0..N * HEADS {
            calls.push(project(
                apply,
                [
                    part(self.prob, N * HEADS, i)?,
                    part(self.v, N * HEADS, i)?,
                    part(self.partial, N * HEADS, i)?,
                ],
            )?);
        }
        Job::compute(format!("paged T{t}"), calls, lib)
    }

    fn reduce(&self, t: u32, groups: u64, lib: &mut Library, dir: &Path) -> Result<Job> {
        let chunks = (groups * N) as u32;
        let fold = Self::kernel(
            lib,
            dir,
            "gaudium_attn_combine",
            &[chunks, 1],
            &[
                self.values.subspan(0, groups * self.partial.bytes())?,
                self.sums.subspan(0, groups * self.stats.bytes())?,
                self.answer,
            ],
        )?;
        Job::compute(format!("reduce T{t} C{chunks}"), vec![fold], lib)
    }
}

fn part(x: Span, count: u64, index: u64) -> Result<Span> {
    if index >= count || !x.bytes().is_multiple_of(count) {
        return Err("invalid attention partition".into());
    }
    let stride = x.bytes() / count;
    Ok(x.subspan(index * stride, stride)?)
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Debug, Clone, Copy)]
enum Key {
    Load(usize, u64),
    Resident(usize, u32, u64),
    Query(usize, u32),
    Answer(usize, u32),
    Group(u32),
    Append(u32, u64),
    Reduce(u32, u64),
}

enum Job {
    Copy(Vec<EdmaTransfer>),
    Compute(Section),
}

impl Job {
    fn compute(name: String, calls: Vec<Call>, lib: &mut Library) -> Result<Self> {
        let sec = Section {
            name,
            calls,
            order: GateOrder::default(),
            edges: vec![],
            cost: vec![],
        };
        lib.remember(&sec)?;
        Ok(Self::Compute(sec))
    }

    fn copy(pairs: &[(Span, Span)]) -> Result<Self> {
        let mut list = vec![];
        for &(src, dst) in pairs {
            if src.bytes() != dst.bytes()
                || src.overlaps(dst)
                || !src.bytes().is_multiple_of(LINE)
                || !src.address().is_multiple_of(LINE)
                || !dst.address().is_multiple_of(LINE)
            {
                return Err("bad paged attention copy".into());
            }
            list.push(EdmaTransfer::linear(
                src,
                dst,
                src.bytes().try_into()?,
                Element::Bf16,
            )?);
        }
        Ok(Self::Copy(list))
    }

    fn prepare(self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Compiled> {
        match self {
            Job::Compute(sec) => sec.build(s, lib),
            Job::Copy(list) => {
                let program = s.prepare(|_| {
                    Ok(list
                        .into_iter()
                        .map(|v| Node {
                            op: Operation::Edma(v),
                            after: vec![],
                        })
                        .collect())
                })?;
                s.verify_program(&program)?;
                Ok(Compiled {
                    program,
                    physical: 0,
                    page: None,
                })
            }
        }
    }
}

pub(in super::super) struct Bank<T> {
    jobs: BTreeMap<Key, T>,
    offset: u64,
}
pub(in super::super) struct Plan(Bank<Job>);

impl Plan {
    pub(in super::super) fn new(
        l: &Layout,
        slab: Span,
        lib: &mut Library,
        dir: &Path,
        fp8: bool,
    ) -> Result<Self> {
        let field = l
            .fields
            .get("#attention")
            .ok_or("no long attention scratch")?;
        let area = slab.subspan(field.offset, field.bytes)?;
        if !l.long()
            || field.offset < l.state_end
            || field.bytes != bytes(l.prompt_rows)
            || (l.prompt_rows > 256 && !fp8)
        {
            return Err("invalid long context slab".into());
        }
        let mut jobs = BTreeMap::new();
        for t in WIDTHS {
            if t > l.prompt_rows.max(256) {
                continue;
            }
            let x = Scratch::new(area, t)?;
            let half = fp8 && t >= 64;
            let resident = matches!(t, 1 | 8 | 16 | 256 | 512);
            if !resident {
                jobs.insert(
                    Key::Group(t),
                    if half {
                        x.half(t, lib, dir)?
                    } else {
                        x.group(t, lib, dir)?
                    },
                );
            }
            for g in 0..GROUPS {
                if !resident {
                    jobs.insert(
                        Key::Append(t, g),
                        Job::copy(&[
                            (x.partial, part(x.values, GROUPS, g)?),
                            (x.stats, part(x.sums, GROUPS, g)?),
                        ])?,
                    );
                }
                jobs.insert(Key::Reduce(t, g + 1), x.reduce(t, g + 1, lib, dir)?);
            }
            let view = l.bind(slab, t, false)?;
            let other = l.bind(slab, t, true)?;
            for layer in (3..64).step_by(4) {
                let span = |key: &str, n: u64| -> Result<Span> {
                    let name = format!("L{layer}_{key}");
                    let a = view.part(&name, n)?;
                    if other.part(&name, n)? != a {
                        return Err("attention parity mismatch".into());
                    }
                    Ok(a)
                };
                let qb = span("qb", x.query.bytes())?;
                let ao = span("ao", x.answer.bytes())?;
                let scale = half;
                let q = if scale {
                    let scale =
                        Scratch::kernel(lib, dir, "gaudium_attn_qs16", &[], &[qb, x.query])?;
                    Job::compute(format!("scale T{t} L{layer}"), vec![scale], lib)?
                } else {
                    Job::copy(&[(qb, x.query)])?
                };
                jobs.insert(Key::Query(layer, t), q);
                jobs.insert(Key::Answer(layer, t), Job::copy(&[(x.answer, ao)])?);
                if resident {
                    let key = span("kcache", BANK * GROUPS)?;
                    let value = span("vcache", BANK * GROUPS)?;
                    for g in 0..GROUPS {
                        // TODO(rusty-bends-overhaul): each in-place job reads
                        // the current layer, group and relative cursor only.
                        // Its writes occupy one disjoint slot of the fold.
                        let group = Scratch {
                            cursor: part(x.cursors, GROUPS, g)?,
                            k: part(key, GROUPS, g)?,
                            v: part(value, GROUPS, g)?,
                            partial: part(x.values, GROUPS, g)?,
                            stats: part(x.sums, GROUPS, g)?,
                            ..x
                        };
                        jobs.insert(
                            Key::Resident(layer, t, g),
                            if half {
                                group.half(t, lib, dir)?
                            } else {
                                group.group(t, lib, dir)?
                            },
                        );
                    }
                } else if t == 64 {
                    // Cursors and KV slots have a width-independent base.
                    let key = span("kcache", BANK * GROUPS)?;
                    let value = span("vcache", BANK * GROUPS)?;
                    for g in 0..GROUPS {
                        jobs.insert(
                            Key::Load(layer, g),
                            Job::copy(&[
                                (part(key, GROUPS, g)?, x.k),
                                (part(value, GROUPS, g)?, x.v),
                                (part(x.cursors, GROUPS, g)?, x.cursor),
                            ])?,
                        );
                    }
                }
            }
        }
        Ok(Self(Bank {
            jobs,
            offset: field.offset,
        }))
    }

    pub(in super::super) fn prepare(
        self,
        s: &mut DagSession,
        lib: &Ready<'_>,
        lease: &Lease,
    ) -> Result<Bank<Compiled>> {
        let mut jobs = BTreeMap::new();
        for (k, v) in self.0.jobs {
            lease.before_program()?;
            jobs.insert(
                k,
                v.prepare(s, lib)
                    .map_err(|e| format!("paged attention {k:?}: {e}"))?,
            );
        }
        Ok(Bank {
            jobs,
            offset: self.0.offset,
        })
    }
}

// TODO(rusty-bends-overhaul): the last group may include future pages.
// Its signed relative cursor masks them, including a boundary inside a
// verify step. No program can read a group beyond the last cache page.
fn count(pos: u32, t: u32) -> Result<u64> {
    let end = u64::from(pos) + u64::from(t);
    if !WIDTHS.contains(&t) || end > LONG {
        return Err("invalid paged attention cursor".into());
    }
    Ok(end.div_ceil(ROWS))
}

impl Bank<Compiled> {
    pub(in super::super) fn cursors(
        &self,
        s: &mut DagSession,
        slab: ResidentBuffer,
        pos: u32,
        t: u32,
    ) -> Result<()> {
        let groups = count(pos, t)?;
        let mut data = [0u8; (GROUPS * LINE) as usize];
        for g in 0..groups {
            let p = pos as i32 - (g * ROWS) as i32;
            let j = (g * LINE) as usize;
            data[j..j + 4].copy_from_slice(&p.to_le_bytes());
        }
        s.upload_range(slab, self.offset, &data[..(groups * LINE) as usize])?;
        Ok(())
    }
    pub(in super::super) fn visit(
        &self,
        layer: usize,
        pos: u32,
        t: u32,
        mut run: impl FnMut(&Compiled) -> Result<()>,
    ) -> Result<()> {
        let groups = count(pos, t)?;
        let mut issue = |k| {
            run(self
                .jobs
                .get(&k)
                .ok_or("missing prepared attention group")?)
        };
        issue(Key::Query(layer, t))?;
        for g in 0..groups {
            if matches!(t, 1 | 8 | 16 | 256 | 512) {
                issue(Key::Resident(layer, t, g))?;
                continue;
            }
            issue(Key::Load(layer, g))?;
            issue(Key::Group(t))?;
            issue(Key::Append(t, g))?;
        }
        issue(Key::Reduce(t, groups))?;
        issue(Key::Answer(layer, t))
    }
    pub(in super::super) fn verify(&self, s: &mut DagSession, lease: &Lease) -> Result<()> {
        for c in self.jobs.values() {
            lease.before_program()?;
            s.verify_program(&c.program)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn covers_every_page_boundary_without_overlap() -> Result<()> {
        for t in WIDTHS {
            for group in 1..=GROUPS {
                let end = (group * ROWS) as u32;
                assert_eq!(count(end - t, t)?, group);
                if group == GROUPS {
                    assert!(count(end - t + 1, t).is_err());
                } else {
                    assert_eq!(count(end - t + 1, t)?, group + 1);
                }
            }
            assert!(required(t.into()) <= bytes(512));
            assert_eq!(required(t.into()) <= bytes(256), t <= 256);
        }
        assert!(count(0, 2).is_err());
        assert!(count(u32::MAX, 1).is_err());
        Ok(())
    }
}
