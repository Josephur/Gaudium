//! Where the radar, mind reader and observatory find the rows of a verified step.
//!
//! Readouts are selected on the drained target. The drafter cannot
//! invalidate retained activations or publish its speculative suffix here.
use super::*;
use crate::engine::insight::direct::{
    observer::{Model as Observed, Source},
    Blocks, Delivery, InPlace, Step as TapStep, TapSource, Taps as Shared, VerifiedArcs, View,
};
use crate::engine::insight::TapModel;
use g2cf_exec::packets::PacketError;
use g2cf_exec::tpc::{
    Element::U32,
    Operand::{Input, Output},
};

const FILE: &str = "direct_rows_observe_gaudi2.o";
const PLANES: u64 = LAYERS as u64 * CACHE_LINE;
const OFFSETS: u64 = 256;
const WIDTHS: [u64; 4] = [1, 2, 4, 8];
/// The most programs a width has: the one of the whole context, a front for every end of
/// [`step_fronts`] and one that reads in place.
const FORMS: u64 = 4;
pub(super) const BYTES: u64 = PLANES + WIDTHS.len() as u64 * FORMS * OFFSETS;

// TODO(proof #1217): the table is the whole route table of its width, and `offset_table`
// keeps every offset inside it. The kernel reads no entry from 32,768 on.
fn check(a: &[Tensor], v: &[u32], g: &g2cf_exec::tpc::IndexSpace, slots: u32) -> std::result::Result<(), PacketError> {
    let entries = a.first().map_or(0, |table| table.size[0]);
    if entries == 0 || entries > 32_768 || v != [slots] || *g != abi::grid([40, 1], 2) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, &[Input(U32), Input(U32), Output(U32)], &[&[entries], &[40], &[32, 40]])
}

fn kernel(t: u64) -> Result<Program> {
    macro_rules! projection {
        ($n:literal) => {{
            const ABI: abi::Signature = abi::signature!(
                &[Input(U32),Input(U32),Output(U32)],
                &[&[32768],&[40],&[32,40]],&[$n],abi::grid([40,1],2));
            ABI.program(FILE, const {abi::pin("a3949476426769c6a565d58072d6d8de82d149ce91abc3ce6f1fa407b462d51aa783066a3586766bd254a30b1cd58b19")},
                |a,v,g|check(a,v,g,$n))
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

// TODO(proof #1217): physical offsets advance by two disjoint
// expert trains or more. Both remain inside this width's Compact arena.
fn offset_table(t: u64, offsets: &[u32], routes: u64) -> Result<[u8; OFFSETS as usize]> {
    if !WIDTHS.contains(&t) || offsets.len() != LAYERS {
        return Err("wrong routed observation width or depth".into());
    }
    let mut bytes = [0u8; OFFSETS as usize];
    let mut end = 0u64;
    for (word, &off) in bytes.chunks_exact_mut(4).zip(offsets) {
        let start = u64::from(off);
        if start < end || start + 16 * t > routes / 4 {
            return Err("invalid observation route span".into());
        }
        end = start + 16 * t;
        word.copy_from_slice(&off.to_le_bytes());
    }
    Ok(bytes)
}

/// The kernel that takes the experts of a step's rows out of the route words its program published. Every program
/// of a narrow width has words of its own, so each has its own launch: [`Pair::observer`].
pub(super) struct Observation {
    text: Vec<u8>,
    handle: StagedKernel,
    /// The experts of every layer, then an offset table for every program.
    allocation: ResidentBuffer,
}
impl Observation {
    fn bind(s: &mut Session<'_, '_>, dir: &Path) -> Result<Self> {
        let text = experts::object(dir, FILE)?;
        let handle = s.s.stage_kernel(&experts::checked(&text, FILE, kernel(1)?.spec)?)?;
        let allocation = s.s.alloc_hbm(BYTES)?;
        Ok(Self { text, handle, allocation })
    }

    /// The launch for program `form` of the width of `t` rows (0: the one of [`Pair::programs`], then its
    /// fronts), which publishes at the offsets `published` of `words`.
    // TODO(proof #1217): no two programs of a load share an offset table.
    pub(super) fn program(&self, s: &mut DagSession, t: u64, form: usize, words: ResidentBuffer, published: &[u32]) -> Result<PreparedDag> {
        let off = table_at(t, form)?;
        let table = offset_table(t, published, words.bytes())?;
        s.upload_range(self.allocation, off, &table)?;
        if s.download_range(self.allocation, off, OFFSETS)? != table {
            return Err("observation offset mismatch".into());
        }
        let args = [
            Tensor::dense(words.span(), &[u32::try_from(words.bytes() / 4)?])?,
            Tensor::dense(self.allocation.span().subspan(off, 4 * LAYERS as u64)?, &[40])?,
            Tensor::dense(self.allocation.span().subspan(0, PLANES)?, &[32, 40])?,
        ];
        let p = kernel(t)?;
        let auth = experts::checked(&self.text, FILE, p.spec)?;
        let dag = s.prepare_tiled_mixed_pipeline(|binder| {
            let launch = binder.tpc_launch(self.handle, &auth, &args, p.scalars, p.space, Cache::Prefetch)?;
            Ok(vec![Node { op: Operation::Tpc(launch), after: vec![] }])
        })?;
        if dag.uses_compact_mme() || dag.increments() != 1 {
            return Err("unexpected observer activation".into());
        }
        s.verify_program(&dag)?;
        Ok(dag)
    }

    fn source(&self, s: &Session<'_, '_>, checkpoint: &Path) -> Result<Source> {
        let format = s.pairs.first().ok_or("missing observation plan")?.plan.weight_format();
        let planes = (0..LAYERS)
            .map(|l| self.allocation.span().subspan(l as u64 * CACHE_LINE, 64))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Source { model: Observed::routed(checkpoint, format, LAYERS), allocation: self.allocation, planes, max_rows: 1, route_planes: None })
    }
}

/// Where the offset table of program `form` of the width of `t` rows lies.
fn table_at(t: u64, form: usize) -> Result<u64> {
    let width = WIDTHS.iter().position(|&w| w == t).ok_or("unobserved DFlash2 width")?;
    if form as u64 >= FORMS {
        return Err(format!("a step of {t} rows has more than {FORMS} programs to observe").into());
    }
    Ok(PLANES + OFFSETS * (width as u64 * FORMS + form as u64))
}

// TODO(proof #1217): the target keeps every activation until
// the next step. Readouts name whole planes, never a parity-swapped state.
pub(super) fn stable(b: &RowsBindings<'_>, name: &str) -> Result<Span> {
    let a = b.tensor(name, false)?;
    if a != b.tensor(name, true)? {
        return Err(format!("unstable DFlash2 tap {name}").into());
    }
    Ok(a)
}

/// Where the block verifier keeps a step's rows, by program width.
struct Rows<'a, 'p> {
    pairs: &'a [Pair<'p>],
    buf: Buffers,
    model: &'a TapModel,
    steer: Option<(usize, ResidentBuffer, Span)>,
}

impl Rows<'_, '_> {
    fn plane(&self, name: &str, width: u32) -> std::result::Result<View, String> {
        let pair = self
            .pairs
            .iter()
            .find(|p| p.plan.rows == u64::from(width))
            .ok_or("missing readout width")?;
        let span = stable(&pair.bindings, name).map_err(|e| e.to_string())?;
        let owner = self.buf.owner(span).map_err(|e| e.to_string())?;
        Ok((owner.0, span))
    }
}

impl TapSource for Rows<'_, '_> {
    fn widths(&self) -> Vec<u32> {
        WIDTHS.iter().map(|&t| t as u32).collect()
    }
    fn hidden(&self, unit: u64, _: usize, width: u32, _: bool) -> std::result::Result<View, String> {
        if let Some((layer, buf, input)) = self.steer {
            if unit as usize == layer {
                let bytes = u64::from(width) * STEER_ROW_BYTES;
                let span = input.subspan(0, bytes).map_err(|e| e.to_string())?;
                return Ok((buf, span));
            }
        }
        self.plane(&(self.model.hidden_name)(unit), width)
    }
    fn query(&self, unit: u64, _: usize, width: u32, _: bool) -> std::result::Result<View, String> {
        self.plane(&(self.model.query_name)(unit), width)
    }
    // Every width appends to the one cache of the layer.
    fn keys(&self, unit: u64, _: usize) -> std::result::Result<View, String> {
        let name = (self.model.kcache_name)(unit);
        let keys = self.plane(&name, WIDTHS[0] as u32)?;
        for &t in &WIDTHS[1..] {
            if self.plane(&name, t as u32)?.1 != keys.1 {
                return Err("width-dependent DFlash2 key cache".into());
            }
        }
        Ok(keys)
    }
    fn attention_blocks(&self, unit: u64) -> std::result::Result<[Blocks; 2], String> {
        let plan = self.pairs.first().ok_or("missing readout width")?.plan;
        plan.attention_blocks(&(self.model.kcache_name)(unit), &(self.model.query_name)(unit))
    }
}

pub(in crate::engine::qwen4::direct) struct Taps {
    active: Shared,
}

impl Resident<'_, '_> {
    pub(in crate::engine::qwen4::direct) fn bind_host_rows(
        &mut self,
        capture: Option<&crate::engine::insight::direct::decode_capture::Plan>,
    ) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>> {
        let s = &self.session;
        let model = crate::engine::qwen4::insight::tap_model(self.spec);
        let source = Rows {
            pairs: &s.pairs,
            buf: s.buf,
            model: &model,
            steer: s.steer.as_ref().map(|st| (st.arena.layer, st.buf, st.arena.input)),
        };
        Ok(crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
            &source,
            1,
            model.hidden * 2,
            model.hidden_stride,
            capture,
            s.steer.as_ref().map(|st| &st.plan),
        )?)
    }

    pub(in crate::engine::qwen4::direct) fn steer_readout(
        &self,
    ) -> Option<crate::engine::direct_steer::SteerReadout> {
        self.session
            .steer
            .as_ref()
            .map(|st| crate::engine::direct_steer::SteerReadout::new(&st.plan, 1))
    }

    pub(in crate::engine::qwen4::direct) fn bind_taps(
        &mut self,
        plan: DirectPlan,
        verified: &VerifiedArcs,
        dir: &Path,
        checkpoint: &Path,
    ) -> Result<Taps> {
        let s = &mut self.session;
        let model = plan.model().clone();
        s.lease.verify()?;
        let source = if plan.observes() {
            let watch = Observation::bind(s, dir)?;
            for t in WIDTHS {
                s.lease.verify()?;
                let pair = s.pairs.iter_mut().find(|p| p.plan.rows == t).ok_or("missing observation plan")?;
                pair.observer = Some(watch.program(s.s, t, 0, pair.storage, &pair.published)?);
            }
            let source = watch.source(s, checkpoint)?;
            s.watch = Some(watch);
            Some(source)
        } else {
            None
        };
        let rows = Rows {
            pairs: &s.pairs,
            buf: s.buf,
            model: &model,
            steer: s.steer.as_ref().map(|st| (st.arena.layer, st.buf, st.arena.input)),
        };
        let active = Shared::bind(plan, &rows, s.s, verified, source)?;
        Ok(Taps { active })
    }
}

impl Taps {
    pub(super) fn begin(
        &mut self,
        s: &mut Session<'_, '_>,
        prompt: usize,
        p: &crate::engine::GenParams,
        retained: InPlace,
    ) -> Result<()> {
        if let Some(obs) = self.active.observer() {
            obs.begin(prompt);
            s.counters = Some(Default::default());
        }
        self.active.begin(0, p.insight.clone(), retained)?;
        Ok(())
    }

    // TODO(proof #1217): each target block commits exactly one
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
        let pair = s.pairs.iter().find(|p| p.plan.rows == t as u64 && WIDTHS.contains(&p.plan.rows)).ok_or("unsupported DFlash2 readout width")?;
        if pos.checked_add(t).is_none_or(|x| x > s.pairs[0].plan.max_ctx as usize) {
            return Err("bad DFlash2 readout prefix".into());
        }
        s.lease.verify()?;
        let mut delivery = self.active.stage(
            s.s,
            TapStep {
                lane: 0,
                pos,
                width: t as u32,
                committed: n,
                odd: false,
            },
        )?;
        let defer = overlap && delivery.pending();
        if !defer {
            delivery.settle()?;
        }
        if s.watch.is_some() {
            let program = pair.observer(pos).ok_or("a reply step without its observation program")?;
            let observer = delivery.observer().ok_or("missing route observer")?;
            s.lease.verify()?;
            observer.invalidate(None);
            let r = s.s.run(program)?;
            if r.compute_increments != 1
                || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (0, 0, 0)
            {
                return Err("invalid observation completion".into());
            }
            observer.sample(None, 1, false);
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
        Self::record(self.active.observer(), s, start, pos, t, n)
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
            let [target, draft] = std::mem::take(
                s.counters
                    .as_mut()
                    .ok_or("missing DFlash2 observation counters")?,
            );
            obs.commit(start.elapsed(), pos, t.try_into()?, n, 0, target, draft);
        }
        Ok(())
    }
    pub(in crate::engine::qwen4::direct) fn finish(&mut self) -> Result<()> {
        if let Some(obs) = self.active.observer() {
            obs.finish()?;
        }
        Ok(())
    }
    pub(in crate::engine::qwen4::direct) fn close(self) -> Result<()> {
        self.active.close(None)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{insight::direct::DirectPlan, qwen4::{insight::tap_model, tests::spec_35b}};

    #[test]
    fn capture_views_are_disjoint_in_live_verifier_widths() -> Result<()> {
        let spec = spec_35b();
        let m = tap_model(&spec);
        for ctx in [4096, 1_048_576] {
            let mut widths = Widths::new(&spec, ctx)?;
            for t in WIDTHS {
                let mut backing = Arena::hbm(0x1001_6000_0000_0000, 256 << 30)?;
                let p = widths.plan((t, false))?;
                let model = backing.persistent(p.layout.bytes(), 4096)?;
                let scratch = backing.persistent(p.scratch_bytes, 4096)?;
                let b = p.bind(model, scratch)?;
                let planes = (0..m.units).map(|i| stable(&b, &(m.hidden_name)(i))).collect::<Result<Vec<_>>>()?;
                for (i, &plane) in planes.iter().enumerate() {
                    assert!(scratch.contains(plane) && plane.bytes() == t * m.hidden_stride);
                    assert!(planes[..i].iter().all(|prior| !prior.overlaps(plane)));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn readout_planes_and_routes_survive_the_complete_replay_until_drain() -> Result<()> {
        let spec = spec_35b();
        let m = tap_model(&spec);
        let read = DirectPlan::planned(m.clone(), 4096, true, false, false)?;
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
                    prefill_commit: false,
                }
                .lower(storage)?;
                let table = offset_table(t, &graph.published, ROUTES)?;
                assert!(table[LAYERS * 4..].iter().all(|&n| n == 0));
                for (i, &off) in graph.published.iter().enumerate() {
                    assert_eq!(&table[i * 4..i * 4 + 4], &off.to_le_bytes());
                }
            }
            for l in 0..m.units {
                let att = m.attention_units.contains(&l);
                let hidden = stable(&b, &(m.hidden_name)(l))?;
                assert_eq!(hidden.bytes(), t * m.hidden_stride);
                assert!(scratch.contains(hidden));
                if att {
                    let q = stable(&b, &(m.query_name)(l))?;
                    let k = stable(&b, &(m.kcache_name)(l))?;
                    assert_eq!(q.bytes(), t * m.nkv * m.gq * m.dh * 2);
                    assert_eq!(k.bytes(), m.kv_chunk * m.nkv * m.dh * 2);
                    read.reads(p.attention_blocks(&(m.kcache_name)(l), &(m.query_name)(l))?)?;
                    assert!(model.contains(k) && scratch.contains(q));
                    assert!(!hidden.overlaps(q));
                    assert_eq!(*keys.entry(l).or_insert(k), k);
                }
            }
        }
        Ok(())
    }

    /// Every program of a narrow width has an offset table of its own inside the allocation.
    #[test]
    fn every_program_of_a_width_has_its_own_offsets() {
        for ctx in [8192, 32_768, 262_144, 1 << 20] {
            assert!(1 + step_fronts(ctx).count() + 1 <= FORMS as usize, "{ctx}");
        }
        let mut at: Vec<u64> = WIDTHS.into_iter().flat_map(|t| (0..FORMS as usize).map(move |form| table_at(t, form).unwrap())).collect();
        at.sort_unstable();
        assert!(at[0] == PLANES && at.windows(2).all(|w| w[1] - w[0] == OFFSETS) && at.last().unwrap() + OFFSETS == BYTES);
        assert!(table_at(1, FORMS as usize).is_err() && table_at(64, 0).is_err());
    }

    #[test]
    fn no_overlap_out_of_bounds_or_partial_observation() -> Result<()> {
        let mut ok: Vec<u32> = (0..40).map(|i| i * 128).collect();
        ok[39] = 32768 - 128;
        assert!(offset_table(8, &ok, ROUTES).is_ok());
        assert!(offset_table(8, &ok[1..], ROUTES).is_err());
        assert!(offset_table(32, &ok, ROUTES).is_err());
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
        // a shorter table is its own size, a longer one is not read to its end
        let table = |n: u64| -> Result<Tensor> { Ok(Tensor::dense(h.subspan(0, 4 * n)?, &[n as u32])?) };
        for (n, ok) in [(7200, true), (32_768, true), (32_800, false)] {
            assert_eq!((p.spec.validate)(&[table(n)?, args[1].clone(), args[2].clone()], p.scalars, &p.space).is_ok(), ok, "{n}");
        }
        ok[39] = 7200 - 128;
        ok[1..39].iter_mut().zip(1..).for_each(|(o, i)| *o = i * 128);
        assert!(offset_table(8, &ok, 4 * 7200).is_ok() && offset_table(8, &ok, 4 * 7168).is_err());
        ok[39] = 32768 - 128;
        args[1] = Tensor::dense(h.subspan(ROUTES, 156)?, &[39])?;
        assert!((p.spec.validate)(&args, p.scalars, &p.space).is_err());
        ok[39] += 1;
        assert!(offset_table(8, &ok, ROUTES).is_err());
        ok[39] -= 1;
        ok[1] -= 1;
        assert!(offset_table(8, &ok, ROUTES).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "authenticates the release object in GAUDIUM_KERNELS"]
    fn drain_projection_matches_the_tested_text() -> Result<()> {
        check_object(Path::new(&std::env::var("GAUDIUM_KERNELS")?))
    }
}
