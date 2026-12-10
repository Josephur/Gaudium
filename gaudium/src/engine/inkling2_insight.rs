//! The Inkling 2 engine's side of the shared step taps (`engine/insight/`): the description of its
//! step tensors, and the hooks its decode loops call. A child module of `engine::inkling2`.
//!
//! The unit of a readout is an application of the looped trunk (`Unit::Application`): the
//! Mini's 24 layers run as 48 applications, and each application has its own step tensors. The
//! taps are an application's output rows (`A<a>_out`, BF16 `[hidden, rows]`) and a global
//! application's query block (`A<a>_qb`). The query block holds a copy of the query rows for
//! every cache chunk it reads; the qprep kernel writes row `hl * T + t` of batch `ch * NKV + g`
//! with query head `GQ * g + hl` (`kernels/tpc/ik_qprep_gaudi2.c`), so the first chunk's copy,
//! from the buffer's start, is in the `rd_q_row` order the radar's firmware reads. The key cache
//! `A<a>_kcache` is chunk-major with batch `ch * NKV + g`, as `kv_batch_off` reads it.
//!
//! What the radar's score means on this model: the radar sums the query rows of a step and the
//! keys of a chunk, and ranks the chunks by the product (`nic::twin`). On Inkling 2 that is the
//! content term `q . k` of the pre-softmax score. The query has its length scale `tau(position)`
//! applied (one positive factor per row, common to every key, so no chunk's rank changes), and
//! the keys are the cache's keys after the short convolution (the keys attention reads). The
//! score leaves out the relative-position bias (which only reaches the last `rel_extent`
//! positions) and the softmax sink (one logit common to every key). There is no rotary embedding
//! to rotate keys and queries apart, so the content term is the whole score past the bias's
//! reach. With FP8 K / V the cache's codes are E4M3 of `k * k_mul` and the query's of
//! `q * q_mul_g`: both multipliers are powers of two common to every head
//! (`fp8::kv8_multipliers`), so the radar's code table (`selftest::fp8_lut`) and one product
//! exponent per head give every chunk the same scale.
//!
//! Every decode loop reports its collected steps: the plain loop (the card's token, the card's
//! sampler or the host's), the enqueue-ahead loop (two launches in flight), the speculative loop
//! (the verify step; the drafter's block reads none of the tapped tensors and its context pass
//! reads the slot the verify step wrote), and the batched steps of several lanes.

use std::collections::HashMap;

use super::*;
use crate::core::kv_cache::KvDtype;
use crate::engine::insight::{self as tapl, TapModel, Unit};
pub(super) use crate::engine::insight::{CoreRead, Launch, Path, SlotOut, SlotStep, Want};
use crate::verified as v;

/// The description of this engine's step tensors for a configuration.
pub(super) fn tap_model(d: &IkDims) -> TapModel {
    let attention: Vec<u64> = d.run_apps().iter().filter(|a| !a.sliding).map(|a| a.index as u64).collect();
    let units = d.n_apps as u64;
    TapModel {
        family: "Inkling 2",
        unit: Unit::Application,
        units,
        hidden: d.hid,
        hidden_stride: v::nc_bf16_row(d.hid),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(units, &attention),
        attention_units: attention,
        nkv: d.nkv,
        gq: d.gq,
        dh: d.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype: if d.kv_fp8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 },
        kv_chunk: IK_CHUNK,
        // the hidden state the final mix and the head read last (a NaN or an infinity any
        // application makes reaches it)
        watchdog_unit: units.saturating_sub(1),
        hidden_name: |a| format!("A{a}_out"),
        query_name: |a| format!("A{a}_qb"),
        kcache_name: |a| format!("A{a}_kcache"),
    }
}

/// What the options ask of a load of `d` with `lanes` lanes (a plan without a device plans the
/// buffers as if the cores answered).
pub(super) fn want(d: &IkDims, max_ctx: u64, lanes: usize, dev: Option<&HpuDevice>, probes_file: Option<&std::path::Path>) -> Result<Option<Want>, String> {
    let cores = dev.map_or(tapl::Cores { radar: true, probes: true, watchdog: true }, tapl::Cores::of);
    tapl::want(&tap_model(d), max_ctx, lanes as u64, cores, probes_file)
}

/// Places the buffers of `lens` in their rooms (`insight::place`) in a map of `(address, bytes)`:
/// a placed buffer's bytes are its own, not its room's.
pub(super) fn place_pairs(lens: &CoreRead, map: &mut BTreeMap<String, (u64, u64)>) -> Result<(), String> {
    let mut addr: BTreeMap<String, u64> = lens.keys().filter_map(|n| map.get(n).map(|&(a, _)| (n.clone(), a))).collect();
    tapl::place(lens, &mut addr)?;
    for (name, a) in addr {
        if let Some(e) = map.get_mut(&name) {
            *e = (a, lens[&name]);
        }
    }
    Ok(())
}

fn flat(map: &BTreeMap<String, (u64, u64)>) -> BTreeMap<String, u64> {
    map.iter().map(|(n, &(a, _))| (n.clone(), a)).collect()
}

/// The name prefixes of a batched step's tensors: none for the tensors the slots share (the
/// output rows), `s<j>_` for slot `j`'s own (its query block).
pub(super) fn batched_prefixes(lanes: usize) -> Vec<String> {
    std::iter::once(String::new()).chain((0..lanes).map(lanes::slot_pfx)).collect()
}

/// Which prepared launch a one-stream step takes (`Inkling2Engine::step_pick`).
#[derive(Debug, Clone, Copy)]
pub(super) struct StepPick {
    rows: u64,
    bucket: u64,
    sampled: bool,
    ahead: Option<usize>,
    /// The taps' parity and slot.
    tapped: Option<(usize, u64)>,
}

/// The taps of a load, with what the engine's launches bind.
pub(super) struct IkTaps {
    pub taps: crate::engine::insight::Taps,
    /// The tapped tensors of the one-stream step, and of the batched step (with slot prefixes).
    names: Vec<String>,
    batched: Vec<String>,
    step_addr: BTreeMap<String, u64>,
    batched_addr: BTreeMap<String, u64>,
    /// One-stream step launches by `(rows, bucket, card-sampled, parity, slot)`: the parity's
    /// bindings with the slot's buffers of the tapped tensors.
    prep: HashMap<(u64, u64, bool, usize, u64), PreparedLaunch>,
    /// The parity of the next launch of a loop that does not launch ahead (its buffers
    /// alternate, `nc_tap_slot`).
    toggle: usize,
    /// The last one-stream step launch (what the drafter's context pass reads).
    pub last: Option<Launch>,
}

/// Starts the taps of a loaded engine (after its buffers are allocated and sealed).
pub(super) fn build(eng: &Inkling2Engine, w: &Want, verbose: bool) -> Result<IkTaps, String> {
    let m = tap_model(&eng.dims);
    let step_addr = flat(&eng.step_act_addr);
    // every lane's key cache of the radar's application (lane 0 is the active one at load)
    let mut kcaches = Vec::new();
    if let Some(r) = w.radar {
        let name = (m.kcache_name)(r.unit);
        let at = |map: &BTreeMap<String, (u64, u64)>| map.get(&name).copied().ok_or_else(|| format!("the radar's key cache {name} was not allocated"));
        kcaches.push(at(&eng.kv_addr)?);
        if let Some(rt) = eng.lanes.as_ref() {
            for b in &rt.bufs[1..] {
                kcaches.push(at(&b.kv_addr)?);
            }
        }
    }
    let mut taps = crate::engine::insight::Taps::build(w, &m, &step_addr, kcaches, &eng.dev, verbose)?;
    // the verify step's rows lie in the one-row step's buffers (shared by name)
    taps.add_path(Path::Verify, &step_addr, &[String::new()]);
    let names = taps.tensor_names();
    let (batched, batched_addr) = match eng.lanes.as_ref() {
        Some(rt) => {
            let addr = flat(&rt.shared_acts);
            let prefixes = batched_prefixes(rt.n);
            taps.add_path(Path::Batched, &addr, &prefixes);
            (tapl::path_tensors(&names, &prefixes, &addr), addr)
        }
        None => (Vec::new(), BTreeMap::new()),
    };
    Ok(IkTaps { taps, names, batched, step_addr, batched_addr, prep: HashMap::new(), toggle: 0, last: None })
}

impl Inkling2Engine {
    /// The prepared launch of a one-stream step with the taps' buffers of `slot` (built on first
    /// use; the recipe must be compiled). `sampled`: the card's sampler.
    fn tap_prepare(&mut self, rows: u64, bucket: u64, sampled: bool, parity: usize, slot: u64) -> Result<(), String> {
        let key = (rows, bucket, sampled, parity, slot);
        if self.insight.as_ref().is_none_or(|t| t.prep.contains_key(&key)) {
            return Ok(());
        }
        let recipe = if sampled { &self.step_samp_recipes[&(rows, bucket)].0 } else { &self.step_recipes[&(rows, bucket)].0 };
        let t = self.insight.as_ref().expect("taps");
        let prepared = self.prepare_step_slot(recipe, parity, |pool| tapl::bind_slot(&t.names, &t.step_addr, slot, pool))?;
        self.insight.as_mut().expect("taps").prep.insert(key, prepared);
        Ok(())
    }

    /// Picks the launch of a one-stream step of `rows` rows: the taps' prepared launch (counted
    /// before it is submitted, its slot alternating) or, without taps, the step's own. `ahead`:
    /// the enqueue-ahead loop's launch of that parity. [`Self::step_launch`] gives it.
    pub(super) fn step_pick(&mut self, rows: u64, bucket: u64, sampled: bool, ahead: Option<usize>) -> Result<StepPick, String> {
        let sampled = sampled && self.samp_ready;
        let tapped = self.insight.as_mut().map(|t| {
            let (parity, tl) = match ahead {
                Some(p) => (p, t.taps.launch(true, p)),
                None => {
                    let p = t.toggle;
                    t.toggle ^= 1;
                    (0, t.taps.launch(false, p))
                }
            };
            t.last = Some(tl);
            (parity, tl.slot)
        });
        if let Some((parity, slot)) = tapped {
            self.tap_prepare(rows, bucket, sampled, parity, slot)?;
        }
        Ok(StepPick { rows, bucket, sampled, ahead, tapped })
    }

    /// The recipe and prepared launch of a pick.
    pub(super) fn step_launch(&self, p: StepPick) -> (&CompiledRecipe, &PreparedLaunch) {
        let (recipe, own) = if p.sampled { &self.step_samp_recipes[&(p.rows, p.bucket)] } else { &self.step_recipes[&(p.rows, p.bucket)] };
        let prep = match (p.tapped, p.ahead) {
            (Some((parity, slot)), _) => &self.insight.as_ref().expect("taps").prep[&(p.rows, p.bucket, p.sampled, parity, slot)],
            (None, None) => own,
            (None, Some(a)) => {
                if p.sampled {
                    &self.step_samp_fb[&(p.rows, p.bucket)][a]
                } else {
                    &self.step_fb[&(p.rows, p.bucket)][a]
                }
            }
        };
        (recipe, prep)
    }

    /// The buffer of the step tensor `name` that the last one-stream step wrote (the drafter's
    /// context pass reads it): a tapped tensor's slot buffer, or its own.
    pub(super) fn step_tensor_written(&self, name: &str) -> u64 {
        let slot = self.insight.as_ref().and_then(|t| t.last).map_or(0, |l| l.slot);
        if slot > 0 {
            if let Some(&(a, _)) = self.step_act_addr.get(&tapl::alt_name(name, slot)) {
                return a;
            }
        }
        self.step_act_addr[name].0
    }

    /// The slot of the last one-stream step (0 without taps): a drafter launch that reads its
    /// tensors is prepared per slot.
    pub(super) fn step_slot_written(&self) -> u64 {
        self.insight.as_ref().and_then(|t| t.last).map_or(0, |l| l.slot)
    }
}

/// Counts a batched launch of the lanes, before it is submitted, and binds its tapped tensors'
/// buffers in `pool`. The lanes' launches interleave with any lane's single-stream launches, so
/// every batched launch takes its buffer from the ring of four in turn (`Taps::launch_turn`).
pub(super) fn launch_lanes(eng: &mut Inkling2Engine, pool: &mut BTreeMap<String, u64>) -> Option<Launch> {
    let t = eng.insight.as_mut()?;
    let tl = t.taps.launch_turn(true);
    tapl::bind_slot(&t.batched, &t.batched_addr, tl.slot, pool);
    Some(tl)
}

/// The buffer of the batched step's tensor `name` that launch `tl` wrote (the drafter's
/// context pass of the lanes reads it).
pub(super) fn batched_written(eng: &Inkling2Engine, tl: Option<Launch>, name: &str) -> u64 {
    let rt = eng.lanes.as_ref().expect("lanes");
    if let Some(slot) = tl.map(|l| l.slot).filter(|&s| s > 0) {
        if let Some(&(a, _)) = rt.shared_acts.get(&tapl::alt_name(name, slot)) {
            return a;
        }
    }
    rt.shared_acts[name].0
}

/// One collected batched launch of the lanes (`Taps::step_slots`), slot `j`'s tensors named
/// with `s<j>_`.
pub(super) fn step_slots(eng: &mut Inkling2Engine, path: Path, tl: Option<Launch>, slots: &[SlotStep]) -> Result<(), String> {
    let (Some(t), Some(tl)) = (eng.insight.as_mut(), tl) else {
        return Ok(());
    };
    t.taps.step_slots(&eng.dev, path, tl, slots, &|j| lanes::slot_pfx(j as usize))
}

/// A launch that writes tapped tensors without being reported (a debug pass): whatever a
/// reader holds of earlier launches no longer counts.
pub(super) fn stray(eng: &mut Inkling2Engine) {
    if let Some(t) = eng.insight.as_mut() {
        t.taps.stray();
    }
}

fn first_image(eng: &Inkling2Engine, ids: &[i32]) -> u64 {
    let Some(vt) = eng.vision.as_ref() else {
        return u64::MAX;
    };
    let img = vt.image_token_id();
    ids.iter().position(|&t| t == img).map_or(u64::MAX, |p| p as u64)
}

/// A request begins on `lane` (`Taps::begin_request`), before its prefill writes the lane's
/// caches; every request says so, also one that asks for no readout.
pub(super) fn begin_request_on(
    eng: &mut Inkling2Engine,
    lane: usize,
    prompt_ids: &[i32],
    tap: Option<crate::nic::insight::InsightTap>,
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let fi = first_image(eng, prompt_ids);
    eng.insight.as_mut().expect("taps").taps.begin_request(lane, prompt_ids, fi, tap, breaker)
}

/// The prefill of the active lane has written the key rows `[0, rows)`.
pub(super) fn prefill_rows(eng: &Inkling2Engine, rows: u64) {
    let lane = eng.lanes.as_ref().map_or(0, |rt| rt.active);
    if let Some(t) = eng.insight.as_ref() {
        t.taps.prefill_rows(lane, rows);
    }
}

/// The request of `lane` ends (the lane is active: its caches are the engine's).
pub(super) fn end_request_on(eng: &mut Inkling2Engine, lane: usize) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.taps.end_request(lane, &eng.dev, &eng.kv_addr)
}

/// One collected step of the single stream, launched as `tl`: `trows` rows at `cursor`, of
/// which the first `toks_out.len()` are accepted (row `i` read `toks_in[i]` and gave
/// `toks_out[i]`), all at their own positions (a chain).
pub(super) fn step(eng: &mut Inkling2Engine, path: Path, tl: Option<Launch>, trows: u64, cursor: u64, toks_in: &[i32], toks_out: &[i32]) -> Result<(), String> {
    let (Some(t), Some(tl)) = (eng.insight.as_mut(), tl) else {
        return Ok(());
    };
    let n = toks_out.len().min(toks_in.len());
    let rows: Vec<u32> = (0..n as u32).collect();
    let part = tapl::LaneStep {
        lane: 0,
        prefix: "",
        row0: 0,
        trows,
        rows: &rows,
        cursor,
        valid: cursor + v::it_final_rows(n as u64, n as u64),
        toks_in: &toks_in[..n],
        toks_out: &toks_out[..n],
        top1: &[],
    };
    t.taps.step(&eng.dev, path, tl, &[part])
}

/// The last one-stream step launch (what a report of the step names).
pub(super) fn last(eng: &Inkling2Engine) -> Option<Launch> {
    eng.insight.as_ref().and_then(|t| t.last)
}

/// A lane's part of a batched step: `n` accepted rows of a chain from `cursor`.
pub(super) fn slot_out(cursor: u64, toks_in: &[i32], toks_out: &[i32]) -> SlotOut {
    let n = toks_out.len().min(toks_in.len());
    SlotOut {
        rows: (0..n as u32).collect(),
        cursor,
        valid: cursor + v::it_final_rows(n as u64, n as u64),
        toks_in: toks_in[..n].to_vec(),
        toks_out: toks_out[..n].to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mini_taps_read_application_35_by_default() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 1).unwrap();
        let m = tap_model(&d);
        assert!(m.check().is_ok());
        assert_eq!(m.units, 48);
        // the global applications: layers 5, 11, 17, 23 of the stack, the looped span's three passes
        assert_eq!(m.attention_units, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(m.default_radar_unit, Some(35));
        assert_eq!((m.nkv, m.gq, m.dh, m.hidden_stride, m.watchdog_unit), (8, 3, 128, 2 * 2304, 47));
        assert_eq!(m.kv_dtype, KvDtype::KvBf16);
        assert_eq!(m.tensor_name(35, crate::nic::options::TapKind::Query), "A35_qb");
    }

    fn tapped(d: &IkDims, lanes: u64) -> IkDims {
        let mut t = d.clone();
        t.insight = Some(Want {
            tensors: vec!["A35_qb".into(), "A47_out".into()],
            radar: None,
            probes: None,
            watchdog: Some(47),
            capture: None,
            lanes,
        });
        t
    }

    #[test]
    fn the_taps_plan_their_buffers_in_the_step_the_lanes_and_the_memory_report() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 64).unwrap();
        let plain = IkPlan::try_build(&d, 8192, 2, 64, 8).unwrap();
        assert!(plain.tap_lens.is_empty());
        assert!(!plain.step_acts.keys().any(|n| n.starts_with("nc_")));
        let t = tapped(&d, 2);
        let p = IkPlan::try_build(&t, 8192, 2, 64, 8).unwrap();
        for name in ["A35_qb", "A47_out"] {
            assert!(p.tap_lens.contains_key(name), "{name}");
            for slot in 1..tapl::tap_slots() {
                assert!(p.step_acts.contains_key(&tapl::alt_name(name, slot)), "{name} slot {slot}");
            }
        }
        // the one-stream plan: the extra buffers are the step taps' part, and the report adds up
        let ws = MIN_SHARED_WORKSPACE_BYTES;
        let ledger = try_load_ledger(&p, ws, None, None, true).unwrap();
        let r = build_mem_report(&p, ws, None, None, true, "Inkling-2-Mini", &t, 8192, 64, 8);
        assert_eq!(r.total_bytes(), ledger.total_bytes());
        assert!(r.unclassified().is_empty(), "{:?}", r.unclassified());
        assert!(r.part_bytes("step-taps") > 0);
        // the lanes: the batched step keeps the tapped tensors, each slot's query block its own
        let lp = lanes::IkLanePlan::try_build(&t, &p, 8192, 2, ws, None, None, true, 8, 2, true).unwrap();
        for name in ["A47_out", "s0_A35_qb", "s1_A35_qb"] {
            assert!(lp.tap_lens.contains_key(name), "{name}");
            assert!(lp.batched_shared_acts.contains_key(&tapl::alt_name(name, 3)), "{name}");
        }
        let lp_plain = lanes::IkLanePlan::try_build(&d, &plain, 8192, 2, ws, None, None, true, 8, 2, true).unwrap();
        assert!(lp_plain.tap_lens.is_empty());
        assert!(!lp_plain.batched_shared_acts.contains_key("s0_A35_qb"));
        let rl = build_mem_report_with_lanes(&p, ws, None, None, true, "Inkling-2-Mini", &t, 8192, 64, 8, Some(&lp));
        assert!(rl.unclassified().is_empty(), "{:?}", rl.unclassified());
        assert_eq!(rl.total_bytes(), lp.record_ledger(&p, ws, None, None).total_bytes());
    }

    #[test]
    fn without_taps_the_batched_recipe_names_are_unchanged() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 1).unwrap();
        assert_eq!(d.tap_tag(), "");
        let plain = lanes::batched_step_name(&d, &[1, 1], 4, false, false);
        assert!(!plain.contains("_NC"), "{plain}");
        let mut t = d.clone();
        t.insight = Some(Want { tensors: vec!["A35_qb".into(), "A47_out".into()], radar: None, probes: None, watchdog: None, capture: None, lanes: 2 });
        assert_eq!(t.tap_tag(), "_NCq35o47");
        assert!(t.tapped("A35_qb") && t.tapped("A47_out") && !t.tapped("A41_qb"));
        assert_ne!(lanes::batched_step_name(&t, &[1, 1], 4, false, false), plain);
    }
}
