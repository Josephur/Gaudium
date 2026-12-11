//! The Gemma 4 engine's side of activation steering (`--steer`, `steer/mod.rs`, `docs/steering.md`):
//! the projection `h' = h - dose (h . r) r` on the output rows of one layer, at every position of
//! the prefill and of each decode step. A child module of `engine::gemma4`.
//!
//! The node is the `gaudium_steer` kernel (`kernels/tpc/steer_gaudi2.c`): the rows and the
//! direction meet in f32 and the result is cast back to BF16 once. It reads its dose from a cell
//! in device memory (`steer_dose`) at each launch, so the dose changes without a new recipe; at
//! dose 0 a row comes back bit for bit. The layer's own output tensor (`L<l>_out`) stays the row
//! before the projection: it is what the patcher's NIC core reads, so a dose that works does not
//! lower the reading that set it.
//!
//! Who writes the cell, and when (every write lands with no launch of the lane queued, so the
//! first launch that sees a dose is a defined one):
//! - a request begins: the dose of mode manual, or 0 (off; auto before its verdict);
//! - mode auto, the prompt boundary: after the steered layer of the prompt's last prefill tile the
//!   patcher's core reads the last prompt row (before the projection) and runs the patch's rule
//!   on it. An armed rule gives the request the rule's dose, for the whole reply; a prompt of
//!   several tiles is then prefilled again with it, so every position is projected;
//! - the live control changes during a reply (`POST /gaudium/patch`): the decode loop collects
//!   what it has queued, writes the dose, and the next step it launches runs with it.
//!
//! Not wired here yet, and refused at load: parallel lanes, a drafter. A request with images or
//! audio is refused while steering is on for it.

use super::*;
use crate::steer::{Ask, Control, Mode, Steering};

/// The direction (`f32 {hidden}`, lane order inside each block of 128 values).
pub(super) const STEER_R: &str = "steer_r";
/// The dose cell (`f32 {64}`, the same value in each element).
pub(super) const STEER_DOSE: &str = "steer_dose";
/// Prefill: the steered layer's output rows of a tile before the projection.
pub(super) const STEER_X: &str = "steer_x";
const DOSE_ELEMS: u64 = 64;

/// Where the projection sits in this load's graphs, with the kernel's fingerprints (recorded by
/// each graph that holds the node, so the other graphs keep their recipe-cache keys).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct G4SteerAt {
    pub layer: usize,
    pub elf: Vec<(String, String)>,
}

/// Appends the projection of `x {hid, t}` (a layer's output rows) and returns the projected rows
/// `y_name {hid, t}`.
pub(super) fn append(gb: &mut GraphBuilder, at: &G4SteerAt, hid: u64, x: TensorId, t: u64, y_name: &str) -> TensorId {
    for (k, h) in &at.elf {
        gb.record_kernel_elf_hash(k, h);
    }
    let r = gb.get_or_add_persistent_tensor(STEER_R, SynDataType::Float, &[hid]);
    let dose = gb.get_or_add_persistent_tensor(STEER_DOSE, SynDataType::Float, &[DOSE_ELEMS]);
    let y = gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t]);
    gb.add_node("gaudium_steer", format!("{y_name}_steer"), &[x, r, dose], &[y], &[]);
    y
}

/// The projection over a prefill tile, `g_g4_steer_T{t}`: `steer_x {hid, t}` -> `L_out {hid, t}`.
pub(super) fn build_tile_graph(d: &G4Dims, t: u64) -> Option<GraphBuilder> {
    let at = d.steer.as_ref()?;
    let mut gb = GraphBuilder::new(format!("g_g4_steer_T{t}"));
    let x = gb.add_persistent_tensor(STEER_X, SynDataType::Bf16, &[d.hid, t]);
    let _ = append(&mut gb, at, d.hid, x, t, "L_out");
    Some(gb)
}

/// The direction as the kernel reads it: little-endian f32, value `c` of a block of 128 at lane
/// `c / 2` (even `c`) or `64 + c / 2` (odd `c`), as the BF16 rows' values land after their
/// conversion to f32.
// TODO(rusty-bends-overhaul): the lane order is a permutation of each whole block of 128 (every
// value of the direction is written once), for a width that is a multiple of 128.
pub(super) fn direction_bytes(r: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; r.len() * 4];
    for (c, x) in r.iter().enumerate() {
        let at = crate::engine::gemma4_packer::lane_order_row(c as u64) as usize * 4;
        out[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }
    out
}

/// The dose a control gives before any verdict: mode manual's own, in the steps of the
/// patcher's fixed point (the cell and the core's control table then hold the same dose); 0 when
/// off, and in mode auto until the prompt boundary's verdict.
// TODO(rusty-bends-overhaul): a control that is off gives exactly 0.0 (a request without steering
// is then bit-identical to a load without `--steer`), and every dose lies inside +-DOSE_LIMIT.
pub(super) fn dose_of(c: &Control) -> f32 {
    match (c.enabled, c.mode) {
        (true, Mode::Manual) => crate::steer::dose_real(crate::steer::dose_fixed(c.alpha)),
        _ => 0.0,
    }
}

/// Mode auto's dose after the prompt boundary: the rule's own once it is armed, else 0.
pub(super) fn verdict_dose(st: &Steering, armed: bool) -> f32 {
    crate::steer::verdict_dose(&st.patch.rule, armed)
}

/// Whether this load applies the projection, and where: `Ok(None)` without a patch, the layer
/// with the kernel's fingerprints, or why this configuration is refused.
pub(super) fn at_load(
    want: Option<&ins_rt::Want>,
    d: &G4Dims,
    kenv: &KernelEnv,
    n_lanes: usize,
    drafter: bool,
    calibrating: bool,
) -> Result<Option<G4SteerAt>, String> {
    let Some(st) = want.and_then(|w| w.steer.as_ref()) else {
        return Ok(None);
    };
    let flag = crate::nic::options::STEER_FLAG;
    if n_lanes > 1 {
        return Err(format!("{flag}: the projection is wired for one lane on this engine; load with --parallel 1"));
    }
    if drafter {
        return Err(format!("{flag}: the projection is not wired into the drafter's steps yet; load without a drafter"));
    }
    if calibrating {
        return Err(format!("{flag}: a calibration load takes no patch"));
    }
    if d.hid % 128 != 0 {
        return Err(format!("{flag}: the projection kernel takes rows whose width is a multiple of 128; this model's are {}", d.hid));
    }
    let p = &st.patch;
    let layer = p.layers[p.trigger].layer as usize;
    if p.hidden != d.hid || layer >= d.n_layers {
        return Err(format!("{flag}: the patch '{}' is for rows of {} values at layer {layer}; this model has {} layers of {}", p.name, p.hidden, d.n_layers, d.hid));
    }
    if !kenv.kernels_dir.join(crate::kernels::STEER_GLUE).is_file() {
        return Err(format!("{flag}: the steering glue library {} is missing from {}", crate::kernels::STEER_GLUE, kenv.kernels_dir.display()));
    }
    let mut elf = vec![kenv.glue_hash(crate::kernels::STEER_GLUE)?];
    // (the two base glue libraries' hashes come with every list: the graph's own list has them)
    for h in kenv.fingerprint_hashes(&[crate::kernels::STEER_ELF])? {
        if h.0 == crate::kernels::STEER_ELF {
            elf.push(h);
        }
    }
    Ok(Some(G4SteerAt { layer, elf }))
}

/// What the prompt boundary's reading said.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Boundary {
    /// Carry on with this tile.
    Go,
    /// The rule armed on a prompt of several tiles: prefill it again, from its first row, with
    /// the dose now in the cell.
    Again,
}

/// The steering state of an engine: the patch with its live control, the buffers, and the
/// request now running.
pub(super) struct G4Steer {
    pub steering: Arc<Steering>,
    pub layer: usize,
    dose_addr: u64,
    x_addr: u64,
    r_addr: u64,
    /// The tile recipes, by rows, each with its launch and the buffer that launch writes.
    recipes: HashMap<u64, (CompiledRecipe, PreparedLaunch, u64)>,
    /// The live control's version the cell follows.
    seen: u64,
    /// The request's own control (`gaudium_steer`).
    ask: Option<Ask>,
    ctl: Control,
    /// The dose in the cell.
    dose: f32,
    /// Mode auto: the rule armed at the prompt boundary (`None`: no verdict yet).
    armed: Option<bool>,
    /// The tile now in the prefill is the prompt's last, and it begins at this row.
    last_tile: Option<u64>,
}

impl G4Steer {
    pub(super) fn new(steering: Arc<Steering>, layer: usize, dose_addr: u64, x_addr: u64, r_addr: u64) -> Self {
        let ctl = steering.control();
        Self { seen: steering.version(), steering, layer, dose_addr, x_addr, r_addr, recipes: HashMap::new(), ask: None, ctl, dose: 0.0, armed: None, last_tile: None }
    }

    /// The dose of the control in force, with mode auto's verdict.
    fn target(&self) -> f32 {
        match (self.ctl.enabled, self.ctl.mode) {
            (true, Mode::Auto) => verdict_dose(&self.steering, self.armed == Some(true)),
            _ => dose_of(&self.ctl),
        }
    }
}

impl Gemma4Engine {
    /// Writes `dose` into the cell. The caller has no launch queued that reads it.
    fn steer_write(&mut self, dose: f32) -> Result<(), String> {
        let Some(s) = self.steer.as_mut() else {
            return Ok(());
        };
        s.dose = dose;
        let addr = s.dose_addr;
        let n = (DOSE_ELEMS * 4) as usize;
        for c in self.stage_io.as_mut_slice()[..n].chunks_exact_mut(4) {
            c.copy_from_slice(&dose.to_le_bytes());
        }
        self.dev.copy_h2d_pinned_sync(&self.stage_io, n, addr).map_err(|e| format!("write the steering dose: {e}"))?;
        let lane = ins_rt::active_lane(self);
        if let Some(t) = self.insight.as_mut() {
            t.steer_applied(lane, dose);
        }
        Ok(())
    }

    /// A request begins (after the taps were told): its control, and the dose its prefill starts
    /// with. `media`: the prompt has images or audio.
    pub(super) fn steer_begin(&mut self, media: bool) -> Result<(), String> {
        let lane = ins_rt::active_lane(self);
        let ask = self.insight.as_ref().and_then(|t| t.steer_ask(lane));
        let Some(s) = self.steer.as_mut() else {
            return Ok(());
        };
        // (the version first: a change between the two reads is seen again by the decode loop)
        s.seen = s.steering.version();
        s.ask = ask;
        s.ctl = crate::nic::steer::control_for(&s.steering.control(), s.ask.as_ref(), &s.steering);
        s.armed = None;
        s.last_tile = None;
        if media && s.ctl.enabled {
            return Err("steering is not applied to a prompt with images or audio yet: turn it off for this request (\"gaudium_steer\": {\"enabled\": false})".into());
        }
        let dose = s.target();
        self.steer_write(dose)
    }

    /// The prefill is about to launch a tile's layers: `last`: the tile's first row when it is
    /// the prompt's last tile.
    pub(super) fn steer_tile(&mut self, last: Option<u64>) {
        if let Some(s) = self.steer.as_mut() {
            s.last_tile = last;
        }
    }

    /// Where layer `l` of a prefill tile writes its rows: the buffer the projection reads when
    /// `l` is the steered layer, else `x_out`.
    pub(super) fn steer_layer_out(&self, l: usize, x_out: u64) -> u64 {
        match &self.steer {
            Some(s) if s.layer == l => s.x_addr,
            _ => x_out,
        }
    }

    /// Layer `l` of a prefill tile of `t` rows is launched and wrote `steer_x`: at the prompt
    /// boundary the verdict, then the projection into `x_out`.
    pub(super) fn steer_after_layer(&mut self, l: usize, t: u64, x_out: u64) -> Result<Boundary, String> {
        let Some(s) = self.steer.as_ref().filter(|s| s.layer == l) else {
            return Ok(Boundary::Go);
        };
        let lane = ins_rt::active_lane(self);
        let auto = s.ctl.enabled && s.ctl.mode == Mode::Auto;
        let reads = self.insight.as_ref().is_some_and(|i| i.steer_reads(lane));
        if let (Some(first), true, None) = (s.last_tile, auto || reads, s.armed) {
            // the prompt's last row, before the projection: the core reads it once the layer has
            // written it
            let x_addr = s.x_addr;
            self.sync_compute("the steered layer of the prompt's last tile")?;
            let read = self.insight.as_ref().and_then(|i| i.steer_prompt(lane, x_addr, (t - 1) as u32));
            let armed = read.is_some_and(|r| r.armed);
            let s = self.steer.as_mut().expect("steering");
            s.armed = Some(armed);
            let dose = s.target();
            if dose != s.dose {
                self.steer_write(dose)?;
                if first > 0 {
                    return Ok(Boundary::Again);
                }
            }
        }
        self.steer_launch_tile(t, x_out)?;
        Ok(Boundary::Go)
    }

    /// Launches the projection of a prefill tile of `t` rows into `x_out`.
    fn steer_launch_tile(&mut self, t: u64, x_out: u64) -> Result<(), String> {
        let stale = !matches!(self.steer.as_ref().and_then(|s| s.recipes.get(&t)), Some((_, _, out)) if *out == x_out);
        if stale {
            let gb = build_tile_graph(&self.dims, t).ok_or("no steering in this load's graphs")?;
            let s = self.steer.as_ref().expect("steering");
            let pool: BTreeMap<String, u64> =
                [(STEER_X.to_string(), s.x_addr), (STEER_R.to_string(), s.r_addr), (STEER_DOSE.to_string(), s.dose_addr), ("L_out".to_string(), x_out)].into_iter().collect();
            let recipe = match self.steer.as_mut().expect("steering").recipes.remove(&t) {
                Some((r, _, _)) => r,
                None => self.compile(&gb, &format!("steering tile T={t}"))?,
            };
            let exact = select_exact_bindings(&recipe, &pool)?;
            let prepared = recipe.prepare_launch(&exact).map_err(|e| format!("prepare the steering tile T={t}: {e}"))?;
            self.steer.as_mut().expect("steering").recipes.insert(t, (recipe, prepared, x_out));
        }
        let (recipe, prepared, _) = &self.steer.as_ref().expect("steering").recipes[&t];
        recipe.launch_prepared(&self.dev, prepared).map_err(|e| format!("launch the steering tile T={t}: {e}"))
    }

    /// The decode loop asks, before a launch: has the live control changed the dose of this
    /// request? (An atomic load when nothing changed.)
    pub(super) fn steer_changed(&mut self) -> bool {
        let Some(s) = self.steer.as_mut() else {
            return false;
        };
        let now = s.steering.version();
        if now == s.seen {
            return false;
        }
        s.seen = now;
        s.ctl = crate::nic::steer::control_for(&s.steering.control(), s.ask.as_ref(), &s.steering);
        s.target() != s.dose
    }

    /// Writes the changed dose (`steer_changed` said so; no launch is queued).
    pub(super) fn steer_apply_change(&mut self) -> Result<(), String> {
        let Some(dose) = self.steer.as_ref().map(G4Steer::target) else {
            return Ok(());
        };
        self.steer_write(dose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steer::tests::file;
    use crate::steer::SteerPatch;

    fn steering(rule: &str) -> Steering {
        Steering::new(SteerPatch::parse(&file(256, &[3], rule)).unwrap())
    }

    #[test]
    fn the_direction_is_stored_in_lane_order_once_each() {
        let r: Vec<f32> = (0..256).map(|c| c as f32).collect();
        let b = direction_bytes(&r);
        let at = |i: usize| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        // block 0: the even values in lanes 0..64, the odd ones in lanes 64..128
        assert_eq!((at(0), at(1), at(63), at(64), at(65), at(127)), (0.0, 2.0, 126.0, 1.0, 3.0, 127.0));
        // block 1 the same, 128 on
        assert_eq!((at(128), at(129), at(192), at(255)), (128.0, 130.0, 129.0, 255.0));
        let mut seen: Vec<u32> = (0..256).map(|i| at(i) as u32).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..256).collect::<Vec<u32>>());
    }

    #[test]
    fn a_control_that_is_off_gives_dose_zero_and_manual_gives_its_own() {
        let st = steering("");
        let off = st.control();
        assert!(!off.enabled);
        assert_eq!(dose_of(&off).to_bits(), 0f32.to_bits());
        let manual = Control { enabled: true, mode: Mode::Manual, alpha: 1.0 };
        assert_eq!(dose_of(&manual), 1.0);
        // the dose is the patcher's fixed point: steps of 1 / 256
        assert_eq!(dose_of(&Control { alpha: 0.3, ..manual }), 77.0 / 256.0);
        assert_eq!(dose_of(&Control { alpha: -0.5, ..manual }), -0.5);
        // mode auto gives nothing before its verdict, the rule's dose once armed
        let auto = Control { enabled: true, mode: Mode::Auto, alpha: 1.0 };
        assert_eq!(dose_of(&auto), 0.0);
        let st = steering(",\"rule\":{\"alpha\":0.75}");
        assert_eq!((verdict_dose(&st, false), verdict_dose(&st, true)), (0.0, 0.75));
    }

    #[test]
    fn the_request_dose_follows_the_control_and_the_verdict() {
        let st = Arc::new(steering(",\"rule\":{\"alpha\":1.25}"));
        let mut s = G4Steer::new(Arc::clone(&st), 3, 0, 0, 0);
        assert_eq!(s.target(), 0.0);
        s.ctl = Control { enabled: true, mode: Mode::Auto, alpha: 0.5 };
        assert_eq!(s.target(), 0.0);
        s.armed = Some(false);
        assert_eq!(s.target(), 0.0);
        s.armed = Some(true);
        assert_eq!(s.target(), 1.25);
        // mode manual does not look at the verdict; off is 0 whatever it was
        s.ctl.mode = Mode::Manual;
        assert_eq!(s.target(), 0.5);
        s.ctl.enabled = false;
        assert_eq!(s.target(), 0.0);
    }

    #[test]
    fn the_step_graph_holds_the_projection_after_its_layer_only() {
        let spec = super::super::tests::e2b();
        let mut d = G4Dims::from_spec(&spec, 64, G4NormMode::Row).expect("dims");
        let plain: Vec<String> = build_step_graph(&d, 8192, 2, &[]).persistent_tensor_specs().into_iter().map(|s| s.0).collect();
        assert!(!plain.iter().any(|n| n.starts_with("steer_") || n.ends_with("_sto")));
        d.steer = Some(G4SteerAt { layer: 7, elf: Vec::new() });
        let g = build_step_graph(&d, 8192, 2, &[]);
        let specs = g.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(get(STEER_R).expect("direction").3, d.hid * 4);
        assert_eq!(get(STEER_DOSE).expect("dose").3, 256);
        assert_eq!(get("L7_sto").expect("projected rows").3, d.hid * 2);
        // the layer's own output stays: the row before the projection, which the core reads
        assert!(get("L7_out").is_some());
        assert_eq!(specs.iter().filter(|s| s.0.ends_with("_sto")).count(), 1);
        // the tile graph: the rows before, the rows after, the same direction and cell
        let t = build_tile_graph(&d, 64).expect("tile graph");
        let names: Vec<String> = t.persistent_tensor_specs().into_iter().map(|s| s.0).collect();
        for n in [STEER_X, STEER_R, STEER_DOSE, "L_out"] {
            assert!(names.iter().any(|x| x == n), "{n}");
        }
        assert_eq!(names.len(), 4);
        d.steer = None;
        assert!(build_tile_graph(&d, 64).is_none());
    }
}
