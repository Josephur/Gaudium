//! One resident expert graph, including the shared-branch reduction.
//! The four-publication control uses the same allocations and graph encoder.
use super::{
    combine::Reduction,
    experts::{Layout, Reference, ALL, ONE},
    EXPERTS, POISON,
};
use crate::engine::shared::lease::Lease;
use g2cf_exec::{
    arena::{Span, SRAM_BYTES},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagConfig, DagSession, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TRIALS: usize = 31;

#[derive(Clone, Copy)]
enum Stage {
    Up,
    Activation,
    Down,
    Sum,
}
const STAGES: [Stage; 4] = [Stage::Up, Stage::Activation, Stage::Down, Stage::Sum];

// TODO(rusty-bends-overhaul): Both joins cover all eight producer slices and every bounded down projection consumes the shared activation.
fn dependencies(stage: Stage) -> Vec<usize> {
    match stage {
        Stage::Up => vec![],
        Stage::Activation => (0..EXPERTS).collect(),
        Stage::Down => vec![EXPERTS],
        Stage::Sum => (EXPERTS + 1..2 * EXPERTS + 1).collect(),
    }
}

struct Group<'a> {
    layout: &'a Layout,
    w12: Span,
    w3: Span,
    reduction: &'a Reduction,
    sw: (StagedKernel, &'a Authenticated<'a>),
    sum: (StagedKernel, &'a Authenticated<'a>),
}

impl Group<'_> {
    fn nodes(&self, b: &DagBinder<'_>, single: Option<Stage>) -> Result<Vec<Node>> {
        let l = self.layout;
        let [gu, act, down] = l.outputs.fields;
        let mut nodes = vec![];
        // Split graphs rely on the previous submission's full completion.
        let stages = single.as_slice();
        for &stage in if single.is_some() { stages } else { &STAGES } {
            let mut add = |op| {
                nodes.push(Node {
                    op,
                    after: if single.is_some() {
                        vec![]
                    } else {
                        dependencies(stage)
                    },
                })
            };
            match stage {
                Stage::Up | Stage::Down => {
                    for slot in 0..EXPERTS {
                        let (up, dn) = l.products(slot, self.w12, self.w3)?;
                        add(Operation::Gemm(if matches!(stage, Stage::Up) {
                            up
                        } else {
                            dn
                        }));
                    }
                }
                Stage::Activation => {
                    let args = [
                        Tensor::dense(gu, &[1024, 1, 8])?,
                        Tensor::dense(l.count, &[8, 1, 1])?,
                        Tensor::dense(act, &[512, 1, 8])?,
                    ];
                    add(Operation::Tpc(b.tpc_launch(
                        self.sw.0,
                        self.sw.1,
                        &args,
                        &[],
                        ALL,
                        Cache::Prefetch,
                    )?));
                }
                Stage::Sum => {
                    let mut args = vec![Tensor::dense(down, &[2048, 8])?];
                    args.extend_from_slice(&self.reduction.fields);
                    add(Operation::Tpc(b.tpc_launch(
                        self.sum.0,
                        self.sum.1,
                        &args,
                        &[8],
                        ONE,
                        Cache::Prefetch,
                    )?));
                }
            }
        }
        Ok(nodes)
    }
}

// TODO(rusty-bends-overhaul): Only complete checked SRAM subranges may be addressed by a transfer.
fn offset(slab: Span, item: Span) -> Result<u64> {
    if !slab.contains(item) {
        return Err("expert tensor outside SRAM".into());
    }
    Ok(item.address() - slab.address())
}

pub(super) fn run(
    r: &Reference<'_>,
    sw: &Authenticated<'_>,
    sum: &Authenticated<'_>,
) -> Result<()> {
    let l = Layout::new()?;
    let reduction = Reduction::new(l.combine, r.combine)?;
    let (up, dn) = r.weights();
    let (_guard, lease) = Lease::acquire()?;
    let mut session = DagSession::open(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 2 << 20,
    })?;
    let sram = session.alloc_sram(SRAM_BYTES)?;
    let up_bank = session.alloc_hbm(up.len() as u64)?;
    let dn_bank = session.alloc_hbm(dn.len() as u64)?;
    let sw = (session.stage_kernel(sw)?, sw);
    let sum = (session.stage_kernel(sum)?, sum);
    let counts = 1i32.to_le_bytes().repeat(EXPERTS);
    let poison = vec![POISON; l.outputs.guarded.bytes() as usize];
    let mut shadow = vec![POISON; SRAM_BYTES as usize];
    let view = |span: Span| -> Result<std::ops::Range<usize>> {
        let i = offset(sram.span(), span)? as usize;
        Ok(i..i + span.bytes() as usize)
    };
    for (span, data) in [
        (l.hot, up.as_slice()),
        (l.input, r.input),
        (l.count, &counts),
        (l.combine, &reduction.start),
    ] {
        shadow[view(span)?].copy_from_slice(data);
    }
    for (dst, bytes) in [(sram, &shadow), (up_bank, &up), (dn_bank, &dn)] {
        session.upload(dst, bytes)?;
        if session.download(dst)? != *bytes {
            return Err("resident upload mismatch".into());
        }
    }
    let mut arms = Vec::new();
    for w12 in [l.hot, up_bank.span()] {
        let g = Group {
            layout: &l,
            w12,
            w3: dn_bank.span(),
            reduction: &reduction,
            sw,
            sum,
        };
        let whole = session.prepare(|b| g.nodes(b, None))?;
        if whole.counters() != [32, 48] {
            return Err("unexpected resident expert signal totals".into());
        }
        let mut split = Vec::new();
        for stage in STAGES {
            split.push(session.prepare(|b| g.nodes(b, Some(stage)))?);
        }
        arms.push(split);
        arms.push(vec![whole]);
    }
    let mut timing = [[[Duration::ZERO; TRIALS]; 2]; 4];
    for trial in 0..=TRIALS {
        for i in 0..arms.len() {
            lease.verify()?;
            let arm = (trial + i) % arms.len();
            let programs = &arms[arm];
            session.upload_range(sram, offset(sram.span(), l.outputs.guarded)?, &poison)?;
            session.upload_range(sram, offset(sram.span(), l.combine)?, &reduction.start)?;
            let before = session.completions();
            let mut device = Duration::ZERO;
            let start = Instant::now();
            for program in programs {
                device += session.run(program)?.submit_to_drain;
            }
            let elapsed = start.elapsed();
            let increments = programs
                .iter()
                .map(|p| u64::from(p.increments()))
                .sum::<u64>();
            if session.completions()
                != [
                    before[0].checked_add(increments).ok_or("credit overflow")?,
                    before[1],
                    before[2],
                ]
            {
                return Err("unexpected transfers or compute increments in resident graph".into());
            }
            let mut read = |span: Span| -> Result<Vec<u8>> {
                session.download_range(sram, offset(sram.span(), span)?, span.bytes())
            };
            l.outputs.verify(&read(l.outputs.guarded)?, r.outputs)?;
            let result = read(l.combine)?;
            reduction.verify(&result)?;
            shadow[view(l.combine)?].copy_from_slice(&result);
            if trial != 0 {
                timing[arm][0][trial - 1] = elapsed;
                timing[arm][1][trial - 1] = device;
            }
        }
    }
    for (field, data) in l.outputs.fields.into_iter().zip(r.outputs) {
        shadow[view(field)?].copy_from_slice(data);
    }
    if session.download(sram)? != shadow
        || session.download(up_bank)? != up
        || session.download(dn_bank)? != dn
    {
        return Err("resident expert guard or parameter changed".into());
    }
    for p in arms.into_iter().flatten() {
        session.verify_program(&p)?;
        session.release(p)?;
    }
    session.close()?;
    println!("PASS all 30,720 BF16 values per arm, resident inputs, guards, command pages and compute-only counters");
    for (label, times) in ["SRAM split", "SRAM joined", "HBM split", "HBM joined"]
        .into_iter()
        .zip(timing)
    {
        let [host, drain] = times.map(|mut a| {
            a.sort_unstable();
            a[TRIALS / 2].as_secs_f64() * 1e6
        });
        println!("{label}, {TRIALS} trials, median host {host:.3} us, summed submit-to-drain {drain:.3} us");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn both_joins_cover_every_slot_and_all_edges_are_forward() {
        let mut edges = Vec::new();
        for k in STAGES {
            let count = if matches!(k, Stage::Up | Stage::Down) {
                8
            } else {
                1
            };
            for _ in 0..count {
                edges.push(dependencies(k));
            }
        }
        assert_eq!(edges.len(), 18);
        for i in 0..8 {
            assert!(edges[i].is_empty());
            assert_eq!(edges[8][i], i);
            assert_eq!(edges[9 + i], [8]);
            assert_eq!(edges[17][i], 9 + i);
        }
        let l = Layout::new().unwrap();
        let whole = Arena::sram(SRAM_BYTES).unwrap().backing();
        assert!(offset(whole, l.outputs.guarded).is_ok());
        assert!(offset(l.outputs.guarded, l.input).is_err());
        assert!(offset(l.combine, l.outputs.guarded).is_err());
    }
}
