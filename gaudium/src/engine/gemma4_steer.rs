//! The Gemma 4 engine's side of activation steering (`--steer`, `steer/mod.rs`, `docs/steering.md`):
//! the projection `h' = h - dose (h . r) r` on the output rows of one layer, at every position of
//! the prefill and of each decode step, with a dose of each lane's own. A child module of
//! `engine::gemma4`.
//!
//! The node is the `gaudium_steer` kernel (`kernels/tpc/steer_gaudi2.c`): the rows and the
//! direction meet in f32 and the result is cast back to BF16 once. It reads its doses from cells
//! in device memory at each launch, so a dose changes without a new recipe; at dose 0 a row comes
//! back bit for bit. Every lane has a cell of its own (`f32 {64, 1}`): a one-lane graph (a prefill
//! tile, the single stream's step, a drafter's verify) binds the cell of the lane it runs for, and a
//! batched step of the lanes binds each slot's lane's cell (`s<j>_steer_dose`) and gives the kernel
//! the slots' cells side by side, so the rows of slot `j` are projected with lane `lanes[j]`'s dose.
//! The layer's own output tensor (`L<l>_out`) stays the row before the projection: it is what the
//! patcher's NIC core reads, so a dose that works does not lower the reading that set it.
//!
//! Who writes a lane's cell, and when (every write lands with no launch queued that reads it, so
//! the first launch that sees a dose is a defined one):
//! - a request begins on the lane: the dose of mode manual, or 0 (off; auto before its verdict);
//! - mode auto, the prompt boundary: after the steered layer of the prompt's last prefill tile the
//!   patcher's core reads the last prompt row (before the projection), or the row the patch's
//!   prompt reading for this prompt's ending names, and runs the patch's rule on it. An armed rule gives the request the rule's dose, for the whole reply; a prompt of
//!   several tiles is then prefilled again with it, so every position is projected;
//! - the live control changes during a reply (`POST /gaudium/patch`): the decode loop (the single
//!   stream's, a drafter's, or the lanes') collects what it has queued, writes the lane's dose, and
//!   the next step it launches runs with it.
//!
//! A drafter's verify passes run the target's whole decoder, projection included, so the tokens a
//! drafter decodes are those of the same control without a drafter: the drafts only change how many
//! tokens a step keeps. A block drafter that reads target layers (DFlash taps) reads what the
//! target computed: a tapped layer after the steered one carries the dose's effect, the steered
//! layer's own rows are read before the projection, as the core reads them.
//!
//! A request with images or audio is refused while steering is on for it.

use super::*;
use crate::steer::{Ask, Control, Mode, Steering};

/// The direction (`f32 {hidden}`, lane order inside each block of 128 values).
pub(super) const STEER_R: &str = "steer_r";
/// A lane's dose cell (`f32 {64, 1}`, the same value in each element). A one-lane graph names it
/// so; a batched step names each slot's `s<j>_steer_dose` (`lanes_rt::slot_bound`).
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

/// Appends the projection of `x {hid, t}` (a layer's output rows, one lane's) and returns the
/// projected rows `y_name {hid, t}`.
pub(super) fn append(gb: &mut GraphBuilder, at: &G4SteerAt, hid: u64, x: TensorId, t: u64, y_name: &str) -> TensorId {
    for (k, h) in &at.elf {
        gb.record_kernel_elf_hash(k, h);
    }
    let r = gb.get_or_add_persistent_tensor(STEER_R, SynDataType::Float, &[hid]);
    let dose = gb.get_or_add_persistent_tensor(STEER_DOSE, SynDataType::Float, &[DOSE_ELEMS, 1]);
    let y = gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t]);
    gb.add_node("gaudium_steer", format!("{y_name}_steer"), &[x, r, dose], &[y], &[]);
    y
}

/// The projection in a batched step of `slots` lanes of `rows / slots` rows each (slot `j`'s rows
/// are columns `j rows / slots ..`, the batched trunk's order): slot `j` reads its lane's cell
/// `s<j>_steer_dose`, and the kernel takes the cells side by side (`f32 {64, slots}`), so each
/// slot's rows are projected with its own lane's dose. Returns the projected rows (an
/// intermediate `y_name {hid, rows}`).
// TODO(rusty-bends-overhaul): the kernel's group of a row is its slot: rows == slots * per-slot
// rows, and dose column j is the cell bound for slot j's lane (no row reads another lane's dose).
pub(super) fn append_slots(gb: &mut GraphBuilder, at: &G4SteerAt, hid: u64, x: TensorId, slots: u64, rows: u64, y_name: &str) -> TensorId {
    assert!(slots > 0 && rows % slots == 0, "the batched projection takes the same rows in every slot ({rows} rows, {slots} slots)");
    for (k, h) in &at.elf {
        gb.record_kernel_elf_hash(k, h);
    }
    let f32t = SynDataType::Float;
    let r = gb.get_or_add_persistent_tensor(STEER_R, f32t, &[hid]);
    let cells: Vec<TensorId> = (0..slots).map(|j| gb.get_or_add_persistent_tensor(format!("s{j}_{STEER_DOSE}"), f32t, &[DOSE_ELEMS, 1])).collect();
    let dose = if slots == 1 {
        cells[0]
    } else {
        let all = gb.add_intermediate(format!("{y_name}_doses"), f32t, &[DOSE_ELEMS, slots]);
        gb.op_concat(format!("{y_name}_doses_cat"), &cells, all, 1);
        all
    };
    let y = gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, rows]);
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
/// with the kernel's fingerprints, or why this configuration is refused. Lanes (up to the
/// patcher's lane count, checked with the patch: `insight::steer_shape`) and a drafter are served:
/// every lane has a cell of its own, and a drafter's verify runs the projection.
pub(super) fn at_load(want: Option<&ins_rt::Want>, d: &G4Dims, kenv: &KernelEnv, calibrating: bool) -> Result<Option<G4SteerAt>, String> {
    let Some(st) = want.and_then(|w| w.steer.as_ref()) else {
        return Ok(None);
    };
    let flag = crate::nic::options::STEER_FLAG;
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

/// Where prompt row `row` lies in the prefill tile of `t` rows from prompt row `first`.
// TODO(rusty-bends-overhaul): exactly one tile of a prompt's tiling holds a row of the prompt,
// and the row it names is inside that tile's buffer.
pub(super) fn row_in_tile(row: u64, first: u64, t: u64) -> Option<u64> {
    row.checked_sub(first).filter(|&r| r < t)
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

/// One lane's steering: its cell, and the request now running on it.
pub(super) struct LaneSteer {
    /// The lane's dose cell.
    cell: u64,
    /// The live control's version the cell follows.
    seen: u64,
    /// The request's own control (`gaudium_steer`), and the verdict its runs share.
    req: Option<crate::steer::Request>,
    /// The prompt has images or audio: the request runs without steering to its end.
    media: bool,
    ctl: Control,
    /// The dose in the cell.
    dose: f32,
    /// Mode auto: the rule armed at the prompt boundary (`None`: no verdict yet).
    armed: Option<bool>,
    /// The prompt reading its prompt takes (`SteerPatch::reading_of`) and the prompt row it reads.
    reading: Option<usize>,
    row: u64,
    /// The tile now in the prefill holds that row: the tile's first row, and the row in the tile.
    in_tile: Option<(u64, u64)>,
}

impl LaneSteer {
    fn new(cell: u64, steering: &Steering) -> Self {
        Self { cell, seen: steering.version(), req: None, media: false, ctl: steering.control(), dose: 0.0, armed: None, reading: None, row: 0, in_tile: None }
    }

    /// The request's own control.
    fn ask(&self) -> Option<Ask> {
        self.req.as_ref().and_then(|r| r.ask)
    }

    /// The dose of the control in force, with mode auto's verdict.
    fn target(&self, steering: &Steering) -> f32 {
        match (self.ctl.enabled, self.ctl.mode) {
            (true, Mode::Auto) => verdict_dose(steering, self.armed == Some(true)),
            _ => dose_of(&self.ctl),
        }
    }
}

/// The cells of `lanes` lanes: lane 0's is the one-lane graphs' own cell (`base`: the single
/// stream runs on lane 0 with the one-lane step recipes), every other lane's its own buffer.
// TODO(rusty-bends-overhaul): one cell per lane, every cell distinct (no two lanes share a dose),
// and lane 0's the cell the one-lane step recipes are bound to.
pub(super) fn lane_cells(base: u64, lanes: &[u64]) -> Vec<u64> {
    if lanes.is_empty() {
        return vec![base];
    }
    let mut out = lanes.to_vec();
    out[0] = base;
    out
}

/// The steering state of an engine: the patch with its live control, the buffers, the tile
/// recipes, and each lane's request.
pub(super) struct G4Steer {
    pub steering: Arc<Steering>,
    pub layer: usize,
    x_addr: u64,
    r_addr: u64,
    /// The tile recipes, by rows.
    recipes: HashMap<u64, CompiledRecipe>,
    /// Their launches, by (rows, the buffer the launch writes, the cell it reads).
    launches: HashMap<(u64, u64, u64), PreparedLaunch>,
    lanes: Vec<LaneSteer>,
}

impl G4Steer {
    pub(super) fn new(steering: Arc<Steering>, layer: usize, cells: &[u64], x_addr: u64, r_addr: u64) -> Self {
        let lanes = cells.iter().map(|&c| LaneSteer::new(c, &steering)).collect();
        Self { steering, layer, x_addr, r_addr, recipes: HashMap::new(), launches: HashMap::new(), lanes }
    }

    /// Lane `lane`'s cell (the batched steps bind slot `j`'s `s<j>_steer_dose` to its lane's).
    pub(super) fn cell(&self, lane: usize) -> Option<u64> {
        self.lanes.get(lane).map(|l| l.cell)
    }

    fn lane(&self, lane: usize) -> &LaneSteer {
        &self.lanes[lane.min(self.lanes.len() - 1)]
    }

    fn lane_mut(&mut self, lane: usize) -> &mut LaneSteer {
        let n = self.lanes.len();
        &mut self.lanes[lane.min(n - 1)]
    }

    /// Lane `lane`'s dose of the control in force.
    fn target(&self, lane: usize) -> f32 {
        self.lane(lane).target(&self.steering)
    }

    /// Whether the live control has changed lane `lane`'s dose (and takes the change in).
    fn changed(&mut self, lane: usize) -> bool {
        let now = self.steering.version();
        let st = Arc::clone(&self.steering);
        let l = self.lane_mut(lane);
        if now == l.seen {
            return false;
        }
        l.seen = now;
        if l.media {
            return false;
        }
        l.ctl = crate::nic::steer::control_for(&st.control(), l.ask().as_ref(), &st);
        l.target(&st) != l.dose
    }
}

impl Gemma4Engine {
    /// Writes `dose` into lane `lane`'s cell. The caller has no launch queued that reads it.
    pub(super) fn steer_write(&mut self, lane: usize, dose: f32) -> Result<(), String> {
        let Some(s) = self.steer.as_mut() else {
            return Ok(());
        };
        let l = s.lane_mut(lane);
        l.dose = dose;
        let addr = l.cell;
        let n = (DOSE_ELEMS * 4) as usize;
        for c in self.stage_io.as_mut_slice()[..n].chunks_exact_mut(4) {
            c.copy_from_slice(&dose.to_le_bytes());
        }
        self.dev.copy_h2d_pinned_sync(&self.stage_io, n, addr).map_err(|e| format!("write the steering dose of lane {lane}: {e}"))?;
        if let Some(t) = self.insight.as_mut() {
            t.steer_applied(lane, dose);
        }
        Ok(())
    }

    /// A request begins on the active lane (after the taps were told): its control, and the dose
    /// its prefill starts with, and the prompt row its verdict is taken on. `media`: the prompt has
    /// images or audio. A run that goes on with a reply (`steer::Request`) takes no verdict: it has
    /// the one of the reply's prompt. No launch that reads the lane's cell is queued.
    pub(super) fn steer_begin(&mut self, prompt_ids: &[i32], media: bool, req: Option<crate::steer::Request>) -> Result<(), String> {
        let lane = ins_rt::active_lane(self);
        let Some(s) = self.steer.as_mut() else {
            return Ok(());
        };
        let st = Arc::clone(&s.steering);
        let l = s.lane_mut(lane);
        // (the version first: a change between the two reads is seen again by the decode loop)
        l.seen = st.version();
        let verdict = req.as_ref().and_then(crate::steer::Request::begin_run);
        l.req = req;
        l.media = media;
        l.ctl = crate::nic::steer::control_for(&st.control(), l.ask().as_ref(), &st);
        l.armed = verdict;
        l.in_tile = None;
        l.reading = st.patch.reading_of(prompt_ids);
        l.row = st.patch.verdict_row(l.reading, prompt_ids.len() as u64);
        if media && l.ctl.enabled && verdict.is_some() {
            // (the live control was turned on after the reply began, which goes on as it began)
            l.ctl.enabled = false;
        }
        if media && l.ctl.enabled {
            return Err("steering is not applied to a prompt with images or audio yet: turn it off for this request (\"gaudium_steer\": {\"enabled\": false})".into());
        }
        let dose = l.target(&st);
        self.steer_write(lane, dose)
    }

    /// The prefill is about to launch the layers of the tile of `t` rows from prompt row `first`.
    pub(super) fn steer_tile(&mut self, first: u64, t: u64) {
        let lane = ins_rt::active_lane(self);
        if let Some(s) = self.steer.as_mut() {
            let l = s.lane_mut(lane);
            l.in_tile = row_in_tile(l.row, first, t).map(|r| (first, r));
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
        let lane = ins_rt::active_lane(self);
        let Some(s) = self.steer.as_ref().filter(|s| s.layer == l) else {
            return Ok(Boundary::Go);
        };
        let ls = s.lane(lane);
        let auto = ls.ctl.enabled && ls.ctl.mode == Mode::Auto;
        let reads = self.insight.as_ref().is_some_and(|i| i.steer_reads(lane));
        if let (Some((first, row)), true, None) = (ls.in_tile, auto || reads, ls.armed) {
            let reading = ls.reading;
            // the verdict's row, before the projection: the core reads it once the layer has
            // written it
            let x_addr = s.x_addr;
            self.sync_compute("the steered layer of the verdict's tile")?;
            self.steer_dump_rows(x_addr, t)?;
            let read = self.insight.as_ref().and_then(|i| i.steer_prompt(lane, x_addr, row as u32, reading));
            let armed = read.is_some_and(|r| r.armed);
            let s = self.steer.as_mut().expect("steering");
            let l = s.lane_mut(lane);
            l.armed = Some(armed);
            if let Some(r) = &l.req {
                r.set_verdict(armed);
            }
            let (dose, now) = (s.target(lane), s.lane(lane).dose);
            if dose != now {
                self.steer_write(lane, dose)?;
                if first > 0 {
                    return Ok(Boundary::Again);
                }
            }
        }
        self.steer_launch_tile(lane, t, x_out)?;
        Ok(Boundary::Go)
    }

    /// `GAUDIUM_STEER_ROWS_DUMP=<dir>` (a calibration tool, `tools/steer/dimmer.py reading`): writes
    /// the steered layer's rows of the prompt's last tokens, before the projection (BF16,
    /// little-endian, the last `DUMP_ROWS` rows of the prompt's last tile or all of a shorter
    /// one), to `<dir>/rows-<n>.bf16`, `n` counting the readings of this process from 0. The
    /// launch that wrote the rows is synchronised and nothing is launched while they are read.
    fn steer_dump_rows(&mut self, x_addr: u64, t: u64) -> Result<(), String> {
        const DUMP_ROWS: u64 = 16;
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(dir) = std::env::var_os("GAUDIUM_STEER_ROWS_DUMP").filter(|d| !d.is_empty()) else {
            return Ok(());
        };
        let row = self.dims.hid * 2;
        let rows = t.min(DUMP_ROWS);
        let bytes = ((rows * row) as usize).min(self.stage_io.as_slice().len());
        self.dev
            .copy_d2h_pinned_sync(x_addr + (t - rows) * row, &mut self.stage_io, bytes)
            .map_err(|e| format!("GAUDIUM_STEER_ROWS_DUMP: read the rows: {e}"))?;
        let file = std::path::Path::new(&dir).join(format!("rows-{}.bf16", SEQ.fetch_add(1, Ordering::Relaxed)));
        // (written under another name first: a reader that lists the directory sees whole files)
        let part = file.with_extension("part");
        std::fs::write(&part, &self.stage_io.as_slice()[..bytes])
            .and_then(|()| std::fs::rename(&part, &file))
            .map_err(|e| format!("GAUDIUM_STEER_ROWS_DUMP: {}: {e}", file.display()))
    }

    /// Launches the projection of a prefill tile of `t` rows of lane `lane` into `x_out`.
    fn steer_launch_tile(&mut self, lane: usize, t: u64, x_out: u64) -> Result<(), String> {
        let s = self.steer.as_ref().expect("steering");
        let key = (t, x_out, s.lane(lane).cell);
        if !s.launches.contains_key(&key) {
            if !s.recipes.contains_key(&t) {
                let gb = build_tile_graph(&self.dims, t).ok_or("no steering in this load's graphs")?;
                let recipe = self.compile(&gb, &format!("steering tile T={t}"))?;
                self.steer.as_mut().expect("steering").recipes.insert(t, recipe);
            }
            let s = self.steer.as_ref().expect("steering");
            let pool: BTreeMap<String, u64> =
                [(STEER_X.to_string(), s.x_addr), (STEER_R.to_string(), s.r_addr), (STEER_DOSE.to_string(), key.2), ("L_out".to_string(), x_out)].into_iter().collect();
            let recipe = &s.recipes[&t];
            let exact = select_exact_bindings(recipe, &pool)?;
            let prepared = recipe.prepare_launch(&exact).map_err(|e| format!("prepare the steering tile T={t}: {e}"))?;
            let s = self.steer.as_mut().expect("steering");
            // (a cache of every (rows, buffer, lane) met: a few tile sizes, two buffers, the lanes)
            if s.launches.len() >= 256 {
                s.launches.clear();
            }
            s.launches.insert(key, prepared);
        }
        let s = self.steer.as_ref().expect("steering");
        s.recipes[&t].launch_prepared(&self.dev, &s.launches[&key]).map_err(|e| format!("launch the steering tile T={t}: {e}"))
    }

    /// The single stream's decode loops ask, before a launch: has the live control changed the
    /// dose of the active lane's request? (An atomic load when nothing changed.)
    pub(super) fn steer_changed(&mut self) -> bool {
        let lane = ins_rt::active_lane(self);
        self.steer_lane_changed(lane)
    }

    /// Writes the active lane's changed dose (`steer_changed` said so; no launch is queued).
    pub(super) fn steer_apply_change(&mut self) -> Result<(), String> {
        let lane = ins_rt::active_lane(self);
        self.steer_lane_apply(lane)
    }

    /// The lanes' loop asks the same of lane `lane`.
    pub(super) fn steer_lane_changed(&mut self, lane: usize) -> bool {
        self.steer.as_mut().is_some_and(|s| s.changed(lane))
    }

    /// Writes lane `lane`'s changed dose (no launch that reads its cell is queued).
    pub(super) fn steer_lane_apply(&mut self, lane: usize) -> Result<(), String> {
        let Some(dose) = self.steer.as_ref().map(|s| s.target(lane)) else {
            return Ok(());
        };
        self.steer_write(lane, dose)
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
    fn one_tile_holds_the_verdicts_row() {
        // tiles of 256 rows: the last row of a prompt, and the row before it across a tile's edge
        assert_eq!(row_in_tile(299, 0, 256), None);
        assert_eq!(row_in_tile(299, 256, 44), Some(43));
        assert_eq!((row_in_tile(255, 0, 256), row_in_tile(255, 256, 1)), (Some(255), None));
        assert_eq!(row_in_tile(0, 0, 1), Some(0));
    }

    #[test]
    fn the_request_dose_follows_the_control_and_the_verdict() {
        let st = Arc::new(steering(",\"rule\":{\"alpha\":1.25}"));
        let mut s = G4Steer::new(Arc::clone(&st), 3, &[0], 0, 0);
        assert_eq!(s.target(0), 0.0);
        s.lanes[0].ctl = Control { enabled: true, mode: Mode::Auto, alpha: 0.5 };
        assert_eq!(s.target(0), 0.0);
        s.lanes[0].armed = Some(false);
        assert_eq!(s.target(0), 0.0);
        s.lanes[0].armed = Some(true);
        assert_eq!(s.target(0), 1.25);
        // mode manual does not look at the verdict; off is 0 whatever it was
        s.lanes[0].ctl.mode = Mode::Manual;
        assert_eq!(s.target(0), 0.5);
        s.lanes[0].ctl.enabled = false;
        assert_eq!(s.target(0), 0.0);
    }

    #[test]
    fn every_lane_has_a_cell_and_a_dose_of_its_own() {
        // lane 0 keeps the one-lane graphs' cell, the others their own buffers; all distinct
        assert_eq!(lane_cells(4096, &[]), vec![4096]);
        let cells = lane_cells(4096, &[8192, 8448, 8704, 8960]);
        assert_eq!(cells, vec![4096, 8448, 8704, 8960]);
        let mut sorted = cells.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), cells.len());
        let st = Arc::new(steering(",\"rule\":{\"alpha\":1.25}"));
        let mut s = G4Steer::new(Arc::clone(&st), 3, &cells, 0, 0);
        assert_eq!((s.cell(0), s.cell(3), s.cell(4)), (Some(4096), Some(8960), None));
        // four lanes, four controls: off, manual 1.0, auto (armed), manual 0.5
        s.lanes[1].ctl = Control { enabled: true, mode: Mode::Manual, alpha: 1.0 };
        s.lanes[2].ctl = Control { enabled: true, mode: Mode::Auto, alpha: 1.0 };
        s.lanes[2].armed = Some(true);
        s.lanes[3].ctl = Control { enabled: true, mode: Mode::Manual, alpha: 0.5 };
        assert_eq!((s.target(0), s.target(1), s.target(2), s.target(3)), (0.0, 1.0, 1.25, 0.5));
        // a lane's verdict is its own
        s.lanes[2].armed = Some(false);
        assert_eq!((s.target(1), s.target(2)), (1.0, 0.0));
    }

    #[test]
    fn a_live_change_reaches_each_lane_once_and_a_request_control_holds() {
        let st = Arc::new(steering(""));
        let mut s = G4Steer::new(Arc::clone(&st), 3, &[0, 256, 512], 0, 0);
        // lane 1 named its own control (off); lanes 0 and 2 follow the live one
        s.lanes[1].req = Some(crate::steer::Request::new(Some(Ask { enabled: Some(false), mode: None, alpha: None })));
        assert!(!s.changed(0) && !s.changed(1) && !s.changed(2));
        st.set(&Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(1.0) }).expect("a dose inside the range");
        // lanes 0 and 2 move to 1.0; lane 1's own control keeps it off (its dose stays 0)
        assert!(s.changed(0));
        assert!(!s.changed(1));
        assert!(s.changed(2));
        assert_eq!((s.target(0), s.target(1), s.target(2)), (1.0, 0.0, 1.0));
        // taken in once: no change until the next one
        s.lanes[0].dose = 1.0;
        assert!(!s.changed(0));
        // a request with images began without steering and ends without it
        s.lanes[2].media = true;
        s.lanes[2].ctl.enabled = false;
        st.set(&Ask { alpha: Some(0.5), ..Ask::default() }).expect("a dose inside the range");
        assert!(s.changed(0) && !s.changed(2));
        assert_eq!(s.target(2), 0.0);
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
        assert_eq!(get(STEER_DOSE).expect("dose").2, vec![64, 1]);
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

    #[test]
    fn a_batched_step_projects_each_slot_with_its_lanes_cell() {
        let spec = super::super::tests::e2b();
        let mut d = G4Dims::from_spec(&spec, 64, G4NormMode::Row).expect("dims");
        d.steer = Some(G4SteerAt { layer: 7, elf: Vec::new() });
        for b in [1u64, 3, 4] {
            let g = lanes_rt::build_batched_step_graph(&d, 8192, 2, b, &[], false);
            let specs = g.persistent_tensor_specs();
            let names: Vec<&str> = specs.iter().map(|s| s.0.as_str()).collect();
            // one cell per slot, bound per lane, and the direction; no other steering tensor is kept
            for j in 0..b {
                let n = format!("s{j}_{STEER_DOSE}");
                let sp = specs.iter().find(|s| s.0 == n).unwrap_or_else(|| panic!("{n}"));
                assert_eq!((sp.2.clone(), sp.3), (vec![64, 1], 256));
                assert_eq!(lanes_rt::slot_bound(&n), Some((j as usize, STEER_DOSE)));
            }
            assert!(names.contains(&STEER_R));
            assert!(!names.contains(&STEER_DOSE), "a batched step reads the slots' cells only");
            assert!(!names.iter().any(|n| n.ends_with("_sto")), "the projected rows are an intermediate of a batched step");
        }
    }
}
