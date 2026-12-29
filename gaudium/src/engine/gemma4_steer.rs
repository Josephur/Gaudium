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

/// Whether this load applies the projection, and where: `Ok(None)` without a patch, the layer
/// with the kernel's fingerprints, or why this configuration is refused.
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

#[cfg(test)]
mod tests {
    use super::*;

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
