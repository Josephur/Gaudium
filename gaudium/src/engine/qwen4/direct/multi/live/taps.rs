//! Readouts are selected on the drained target. The drafter cannot
//! invalidate retained activations or publish its speculative suffix here.
use super::*;
use crate::engine::insight::direct::{
    observer::{Model as Observed, Source},
    Delivery, DirectStep, DirectTaps, TapNames, VerifiedArcs, View,
};
use g2cf_exec::tpc::{
    Element::U32,
    Operand::{Input, Output},
};

const FILE: &str = "direct_rows_observe_gaudi2.o";
const PLANES: u64 = LAYERS as u64 * CACHE_LINE;
const OFFSETS: u64 = 256;
const WIDTHS: [u64; 4] = [1, 2, 4, 8];
pub(super) const BYTES: u64 = PLANES + WIDTHS.len() as u64 * OFFSETS;

fn kernel(t: u64) -> Result<Program> {
    macro_rules! projection {
        ($n:literal) => {{
            const ABI: abi::Signature = abi::Signature::new(
                &[Input(U32),Input(U32),Output(U32)],
                &[&[32768],&[40],&[32,40]],&[$n],abi::grid([40,1],2));
            ABI.program(FILE, const {abi::pin("a3949476426769c6a565d58072d6d8de82d149ce91abc3ce6f1fa407b462d51aa783066a3586766bd254a30b1cd58b19")},
                |a,v,g|ABI.check(a,v,g))
        }};
    }
    Ok(match t {
        1 => projection!(8),
        2 => projection!(16),
        4 => projection!(32),
        8 => projection!(64),
        _ => return Err("unobserved DFlash2 width".into()),
    })
}

pub(super) fn check_object(dir: &Path) -> Result<()> {
    let bytes = experts::object(dir, FILE)?;
    for t in WIDTHS {
        let _ = experts::checked(&bytes, FILE, kernel(t)?.spec)?;
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): physical offsets advance by two disjoint
// expert trains or more. Both remain inside this width's Compact arena.
fn offset_table(t: u64, offsets: &[u32]) -> Result<[u8; OFFSETS as usize]> {
    if !WIDTHS.contains(&t) || offsets.len() != LAYERS {
        return Err("wrong routed observation width or depth".into());
    }
    let mut bytes = [0u8; OFFSETS as usize];
    let mut end = 0u64;
    for (word, &off) in bytes.chunks_exact_mut(4).zip(offsets) {
        let start = u64::from(off);
        if start < end || start + 16 * t > ROUTES / 4 {
            return Err("invalid observation route span".into());
        }
        end = start + 16 * t;
        word.copy_from_slice(&off.to_le_bytes());
    }
    Ok(bytes)
}

struct Projection {
    programs: Vec<PreparedDag>,
}
impl Projection {
    fn bind(s: &mut Session<'_, '_>, dir: &Path) -> Result<(Self, Source)> {
        let text = experts::object(dir, FILE)?;
        let handle =
            s.s.stage_kernel(&experts::checked(&text, FILE, kernel(1)?.spec)?)?;
        let allocation = s.s.alloc_hbm(BYTES)?;
        let planes = allocation.span().subspan(0, PLANES)?;
        let mut programs = Vec::new();
        for (i, t) in WIDTHS.into_iter().enumerate() {
            s.lease.verify()?;
            let pair = s
                .pairs
                .iter()
                .find(|p| p.plan.rows == t)
                .ok_or("missing observation plan")?;
            let table = offset_table(t, &pair.published)?;
            let off = PLANES + OFFSETS * i as u64;
            s.s.upload_range(allocation, off, &table)?;
            if s.s.download_range(allocation, off, OFFSETS)? != table {
                return Err("observation offset mismatch".into());
            }
            let args = [
                Tensor::dense(pair.storage.span(), &[32768])?,
                Tensor::dense(allocation.span().subspan(off, 4 * LAYERS as u64)?, &[40])?,
                Tensor::dense(planes, &[32, 40])?,
            ];
            let p = kernel(t)?;
            let auth = experts::checked(&text, FILE, p.spec)?;
            let dag = s.s.prepare_tiled_mixed_pipeline(|binder| {
                let launch =
                    binder.tpc_launch(handle, &auth, &args, p.scalars, p.space, Cache::Prefetch)?;
                Ok(vec![Node {
                    op: Operation::Tpc(launch),
                    after: vec![],
                }])
            })?;
            if dag.uses_compact_mme() || dag.increments() != 1 {
                return Err("unexpected observer activation".into());
            }
            s.s.verify_program(&dag)?;
            programs.push(dag);
        }
        let planes = (0..LAYERS)
            .map(|l| planes.subspan(l as u64 * CACHE_LINE, 64))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((
            Self { programs },
            Source {
                model: Observed::Routed,
                allocation,
                planes,
                max_rows: 1,
            },
        ))
    }
}

#[derive(Clone, Copy)]
struct Selection {
    keys: Option<Span>,
    query: Option<Span>,
    hidden: Option<Span>,
}

// TODO(rusty-bends-overhaul): the target keeps every activation until
// the next step. Readouts name whole planes, never a parity-swapped state.
fn select(b: &RowsBindings<'_>, names: &TapNames) -> Result<Selection> {
    let get = |name: &str| -> Result<Span> {
        let a = b.tensor(name, false)?;
        if a != b.tensor(name, true)? {
            return Err(format!("unstable DFlash2 tap {name}").into());
        }
        Ok(a)
    };
    Ok(Selection {
        keys: names.kcache.as_deref().map(get).transpose()?,
        query: names.query.as_deref().map(get).transpose()?,
        hidden: names.hidden.as_deref().map(get).transpose()?,
    })
}

pub(in crate::engine::qwen4::direct) struct Taps {
    active: DirectTaps,
    projections: Option<Projection>,
    rows: Vec<(Option<View>, Option<View>)>,
}

impl Resident<'_, '_> {
    pub(in crate::engine::qwen4::direct) fn bind_taps(
        &mut self,
        plan: DirectPlan,
        verified: &VerifiedArcs,
        dir: &Path,
    ) -> Result<Taps> {
        let s = &mut self.session;
        let mut rows = Vec::new();
        let mut keys = None;
        for t in WIDTHS {
            let p = s
                .pairs
                .iter()
                .find(|p| p.plan.rows == t)
                .ok_or("missing readout width")?;
            let chosen = select(&p.bindings, plan.names())?;
            let view = |span: Span| -> Result<View> { Ok((s.buf.owner(span)?.0, span)) };
            if t == 1 {
                keys = chosen.keys.map(view).transpose()?;
            } else if keys.map(|k| k.1) != chosen.keys {
                return Err("width-dependent DFlash2 key cache".into());
            }
            rows.push((
                chosen.query.map(view).transpose()?,
                chosen.hidden.map(view).transpose()?,
            ));
        }
        s.lease.verify()?;
        let (projections, source) = if plan.observes() {
            let (p, src) = Projection::bind(s, dir)?;
            (Some(p), Some(src))
        } else {
            (None, None)
        };
        let active = plan.bind(s.s, verified, keys.as_slice(), source)?;
        Ok(Taps {
            active,
            projections,
            rows,
        })
    }
}

impl Taps {
    pub(super) fn begin(
        &mut self,
        s: &mut Session<'_, '_>,
        prompt: usize,
        p: &crate::engine::GenParams,
    ) -> Result<()> {
        if let Some(obs) = &mut self.active.observer {
            obs.begin(prompt);
            s.counters = Some(Default::default());
        }
        self.active.begin_request(0, p.insight.clone())?;
        Ok(())
    }

    // TODO(rusty-bends-overhaul): each target block commits exactly one
    // nonempty prefix. Only these rows can update the NIC prefix or frames.
    pub(super) fn step(
        &mut self,
        s: &mut Session<'_, '_>,
        pos: usize,
        t: usize,
        n: usize,
        start: Instant,
        overlap: bool,
    ) -> Result<Option<Delivery<'_>>> {
        let i = WIDTHS
            .iter()
            .position(|&width| width == t as u64)
            .ok_or("unsupported DFlash2 readout width")?;
        if n == 0 || n > t || pos.checked_add(t).is_none_or(|x| x > s.pairs[0].plan.max_ctx as usize) {
            return Err("bad DFlash2 readout prefix".into());
        }
        s.lease.verify()?;
        let (query, hidden) = self.rows[i];
        let rows = (0..n as u32).collect::<Vec<_>>();
        let mut delivery = self.active.stage(
            s.s,
            DirectStep {
                lane: 0,
                valid: (pos + n) as u64,
                trows: t as u64,
                rows: &rows,
                query,
                hidden,
            },
        )?;
        let defer = overlap && delivery.pending();
        if !defer {
            delivery.settle()?;
        }
        if let Some(projection) = &self.projections {
            let observer = delivery.observer().ok_or("missing route observer")?;
            s.lease.verify()?;
            observer.invalidate(None);
            let r = s.s.run(&projection.programs[i])?;
            if r.compute_increments != 1
                || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (0, 0, 0)
            {
                return Err("invalid observation completion".into());
            }
            observer.sample(1, false);
        }
        // Capture exactly this step's counters before any lookahead. An
        // overlapped readout can still be in flight at the next submission.
        Self::record(delivery.observer(), s, start, pos, t, n)?;
        Ok(defer.then_some(delivery))
    }
    pub(super) fn commit(
        &mut self,
        s: &mut Session<'_, '_>,
        start: Instant,
        pos: usize,
        t: usize,
        n: usize,
    ) -> Result<()> {
        Self::record(self.active.observer.as_mut(), s, start, pos, t, n)
    }

    fn record(
        observer: Option<&mut crate::engine::insight::direct::observer::Observer>,
        s: &mut Session<'_, '_>,
        start: Instant,
        pos: usize,
        t: usize,
        n: usize,
    ) -> Result<()> {
        if let Some(obs) = observer {
            let (target, draft) = std::mem::take(
                s.counters
                    .as_mut()
                    .ok_or("missing DFlash2 observation counters")?,
            );
            obs.commit(start.elapsed(), pos, t.try_into()?, n, 0, target, draft);
        }
        Ok(())
    }
    pub(in crate::engine::qwen4::direct) fn finish(&mut self) -> Result<()> {
        if let Some(obs) = &mut self.active.observer {
            obs.finish()?;
        }
        Ok(())
    }
    pub(in crate::engine::qwen4::direct) fn close(self) -> Result<()> {
        self.active.close()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::{insight::tap_model, tests::spec_35b};
    #[test]
    fn readout_planes_and_routes_survive_the_complete_replay_until_drain() -> Result<()> {
        let spec = spec_35b();
        let m = tap_model(&spec);
        let h = Arena::hbm(0x1001_6000_0000_0000, 90 << 30)?.backing();
        let mut keys = BTreeMap::new();
        for t in WIDTHS {
            let p = RowsPlan::build(&spec, t)?;
            let model = h.subspan(0, p.layout.bytes())?;
            let scratch = h.subspan(80 << 30, p.scratch_bytes)?;
            let b = p.bind(model, scratch)?;
            let storage = h.subspan(88 << 30, ROUTES)?;
            for odd in [false, true] {
                let graph = Bound {
                    p: &p,
                    b: p.bind(model, scratch)?,
                    odd,
                    id_lines: h.subspan(87 << 30, line_bytes(t))?,
                }
                .lower(storage)?;
                let table = offset_table(t, &graph.published)?;
                assert!(table[LAYERS * 4..].iter().all(|&n| n == 0));
                for (i, &off) in graph.published.iter().enumerate() {
                    assert_eq!(&table[i * 4..i * 4 + 4], &off.to_le_bytes());
                }
            }
            for l in 0..m.units {
                let att = m.attention_units.contains(&l);
                let selected = select(
                    &b,
                    &TapNames {
                        query: att.then(|| (m.query_name)(l)),
                        kcache: att.then(|| (m.kcache_name)(l)),
                        hidden: Some((m.hidden_name)(l)),
                    },
                )?;
                let hidden = selected.hidden.unwrap();
                assert_eq!(hidden.bytes(), t * m.hidden_stride);
                assert!(scratch.contains(hidden));
                if att {
                    let q = selected.query.unwrap();
                    let k = selected.keys.unwrap();
                    assert_eq!(q.bytes(), t * m.nkv * m.gq * m.dh * 2);
                    assert_eq!(k.bytes(), m.kv_chunk * m.nkv * m.dh * 2);
                    assert!(model.contains(k) && scratch.contains(q));
                    assert!(!hidden.overlaps(q));
                    assert_eq!(*keys.entry(l).or_insert(k), k);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn no_overlap_out_of_bounds_or_partial_observation() -> Result<()> {
        let mut ok: Vec<u32> = (0..40).map(|i| i * 128).collect();
        ok[39] = 32768 - 128;
        assert!(offset_table(8, &ok).is_ok());
        assert!(offset_table(8, &ok[1..]).is_err());
        assert!(offset_table(32, &ok).is_err());
        let h = Arena::hbm(0x1001_6000_0000_0000, 1 << 20)?.backing();
        let mut args = [
            Tensor::dense(h.subspan(0, ROUTES)?, &[32768])?,
            Tensor::dense(h.subspan(ROUTES, 160)?, &[40])?,
            Tensor::dense(h.subspan(ROUTES + 256, PLANES)?, &[32, 40])?,
        ];
        for t in WIDTHS {
            let p = kernel(t)?;
            (p.spec.validate)(&args, p.scalars, &p.space)?;
            assert!((p.spec.validate)(&args, &[7], &p.space).is_err());
        }
        let p = kernel(8)?;
        args[1] = Tensor::dense(h.subspan(ROUTES, 156)?, &[39])?;
        assert!((p.spec.validate)(&args, p.scalars, &p.space).is_err());
        ok[39] += 1;
        assert!(offset_table(8, &ok).is_err());
        ok[39] -= 1;
        ok[1] -= 1;
        assert!(offset_table(8, &ok).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "authenticates the release object in GAUDIUM_KERNELS"]
    fn drain_projection_matches_the_tested_text() -> Result<()> {
        check_object(Path::new(&std::env::var("GAUDIUM_KERNELS")?))
    }
}
