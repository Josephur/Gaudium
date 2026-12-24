//! Joint target and drafter storage, kernel authentication and address checks.
use super::super::super::{
    line_bytes,
    two_slot::{TAP_LAYERS, VERIFY_ROWS},
    Bound, RowsBindings, RowsPlan, Work, ROUTES,
};
use super::*;
use g2cf_exec::{arena::Arena, packets::dag::Operation, tpc::Operand};

/// Host-only combined HBM/DAG plan for two-slot BF16 target + B=2 K=3 DFlash2 drafter.
pub(super) struct B2SpecPlan {
    pub(super) two_slot: TwoSlotPlans,
    pub(super) draft: BatchedPlans,
    pub(super) config: DagConfig,
    pub(super) report: MemReport,
    pub(super) planned_total: u64,
}

impl B2SpecPlan {
    pub(super) fn build(spec: &ModelSpec, draft_dir: &Path, kernels_dir: &Path) -> Result<Self> {
        // Keep target tap capture OFF: `BatchedDrafter` runs `direct_q4_taps_gaudi2.o`
        // directly from `Verify4`'s `L{19,23,27,31,35}_R_out` without duplicate projection.
        let two_slot = TwoSlotPlans::build(spec)?;
        let draft = BatchedPlans::create(draft_dir, kernels_dir, spec, &[])?;
        Self::from_parts(two_slot, draft)
    }

    // TODO(rusty-bends-overhaul): Account every target, drafter, padding and SCAL byte once,
    // verify `hbm_bytes + RESERVE_BYTES <= direct_hbm::limit()`, and forbid duplicate tap slabs.
    pub(super) fn from_parts(two_slot: TwoSlotPlans, draft: BatchedPlans) -> Result<Self> {
        use crate::verified::HbmCat::*;
        if two_slot.capture_taps() || two_slot.tap_bytes != 0 {
            return Err("B=2 speculative plan must not duplicate target tap capture".into());
        }
        let layout = two_slot.layout();
        let dmem = draft.memory();
        let draft_total = dmem.total_bytes()?;
        let [d_weights, d_state, d_temp] = dmem.categories()?;
        let used = [
            layout.bytes(),
            two_slot.scratch_bytes,
            two_slot.id_line_bytes,
            draft_total,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or("B=2 speculative HBM overflow")?;
        let hbm_bytes = used
            .checked_add(ALLOC_PAD_BYTES)
            .and_then(|v| v.checked_next_multiple_of(4096))
            .ok_or("B=2 speculative HBM alignment overflow")?;
        let reserved = hbm_bytes
            .checked_add(RESERVE_BYTES)
            .ok_or("B=2 speculative HBM reserve overflow")?;
        let limit = crate::engine::direct_hbm::limit()?;
        if reserved > limit {
            return Err(crate::engine::direct_hbm::no_room(format!(
                "q4 direct B=2 speculative plan needs {:.2} GiB including reserve, exceeds the card's {:.2} GiB budget",
                crate::engine::direct_hbm::gib(reserved),
                crate::engine::direct_hbm::gib(limit),
            ))
            .into());
        }
        let config = DagConfig {
            hbm_bytes,
            shared_bytes: SHARED_BYTES,
        }
        .validate_compact()
        .map_err(|e| format!("B=2 compact DagConfig: {e}"))?
        .validate()
        .map_err(|e| format!("B=2 DagConfig: {e}"))?;
        let mut report = MemReport::new();
        for (cat, part, label, bytes) in [
            (CatWeights, "target", "qwen4 bf16 weights", layout.weights),
            (CatKv, "target", "two-slot kv and qsa caches", layout.kv),
            (
                CatCheckpoints,
                "target",
                "two-slot gdn and ple replay state",
                layout.recurrent,
            ),
            (
                CatScratch,
                "target",
                "two-slot step I/O and gathers",
                layout.step_io,
            ),
            (
                CatScratch,
                "target",
                "two-slot reusable activations",
                two_slot.scratch_bytes,
            ),
            (
                CatScratch,
                "target",
                "two-slot token and route lines",
                two_slot.id_line_bytes,
            ),
            (
                CatWeights,
                "DFlash2",
                "shared B=2 drafter weights",
                d_weights,
            ),
            (
                CatCheckpoints,
                "DFlash2",
                "two-lane drafter ring and block state",
                d_state,
            ),
            (
                CatScratch,
                "DFlash2",
                "drafter scratch, taps and handoff",
                d_temp,
            ),
            (CatOther, "model", "page padding", config.hbm_bytes - used),
            (
                CatOther,
                "SCAL",
                "commands and kernels",
                config.shared_bytes,
            ),
            (CatOther, "SCAL", "setup pages", SETUP),
            (CatOther, "SCAL", "H6 coefficients", H6_BYTES),
            (CatOther, "SCAL", "Compact tables", COMPACT),
        ] {
            report.add(cat, part, label, bytes);
        }
        report.set_source("SCAL", "Direct-SCAL B2 DFlash2");
        let planned_total = [
            config.hbm_bytes,
            config.shared_bytes,
            SETUP,
            H6_BYTES,
            COMPACT,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or("B=2 planned total overflow")?;
        if !report.matches_plan(planned_total) || !report.unclassified().is_empty() {
            return Err("incomplete B=2 speculative memory plan".into());
        }
        verify_verify4_plan_offline(&two_slot)?;
        Ok(Self {
            two_slot,
            draft,
            config,
            report,
            planned_total,
        })
    }

    pub(super) fn audit_target(&self, kernels_dir: &Path) -> Result<TwoSlotLibraries> {
        self.two_slot.audit(kernels_dir)
    }
}

// TODO(rusty-bends-overhaul): Verify4 must own exactly one prepared program per parity
// before any target or drafter use so single-DAG non-reuse holds across both parities.
pub(super) fn verify_verify4_panel_single_program(panel: &TwoSlotPanel) -> Result<()> {
    if panel.step != TwoSlotStep::Verify4 {
        return Err(format!("expected Verify4 panel, got {:?}", panel.step).into());
    }
    verify_both_parities_single_program(panel.programs[0].len(), panel.programs[1].len())
}

pub(super) fn verify_both_parities_single_program(even_len: usize, odd_len: usize) -> Result<()> {
    if even_len != 1 || odd_len != 1 {
        return Err(format!(
            "Verify4 requires exactly one prepared program per parity before use (even={even_len}, odd={odd_len})"
        )
        .into());
    }
    Ok(())
}

fn verify_verify4_plan_offline(two_slot: &TwoSlotPlans) -> Result<()> {
    let arena_bytes = [
        two_slot.layout().bytes(),
        two_slot.scratch_bytes,
        two_slot.id_line_bytes,
        ROUTES,
    ]
    .into_iter()
    .try_fold(0u64, |acc, n| {
        n.checked_next_multiple_of(CACHE_LINE)
            .and_then(|aligned| acc.checked_add(aligned))
    })
    .ok_or("Verify4 offline tap audit HBM overflow")?;
    let mut arena = Arena::hbm(0x1001_6000_0000_0000, arena_bytes)?;
    let model = arena.persistent(two_slot.layout().bytes(), CACHE_LINE)?;
    let scratch = arena.persistent(two_slot.scratch_bytes, CACHE_LINE)?;
    let id_lines = arena.persistent(two_slot.id_line_bytes, CACHE_LINE)?;
    let storage = arena.persistent(ROUTES, CACHE_LINE)?;
    let v_bindings = two_slot.verify.bind(model, scratch)?;
    let taps = TargetTapSources::from_rows_bindings(&v_bindings, B2_K3_TOTAL_ROWS)?;
    verify_verify4_taps_and_single_section(&two_slot.verify, model, scratch, id_lines, storage, taps)
}

fn resolve_owned_span(addr: u64, len: u64, owned: &[Span], label: &str) -> Result<Span> {
    if len == 0 {
        return Err(format!("zero-length Verify4 write in {label}").into());
    }
    owned
        .iter()
        .find_map(|b| b.subspan(addr.checked_sub(b.address())?, len).ok())
        .ok_or_else(|| {
            format!("Verify4 write span ({addr:#x}, {len}) in {label} escapes owned buffers").into()
        })
}

fn work_write_spans(op: &Work, label: &str, owned: &[Span]) -> Result<Vec<Span>> {
    match op {
        Work::Matrix(Operation::Gemm(g)) => {
            let (addr, len) = g.matrix_spans()[2];
            Ok(vec![resolve_owned_span(addr, len, owned, label)?])
        }
        Work::Matrix(Operation::Fp32(g)) => {
            let (addr, len) = g.matrix_spans()[2];
            Ok(vec![resolve_owned_span(addr, len, owned, label)?])
        }
        Work::Matrix(Operation::Reduction(r)) => {
            let (addr, len) = r.matrix_spans()[2];
            Ok(vec![resolve_owned_span(addr, len, owned, label)?])
        }
        Work::Matrix(_) => Err(format!("unexpected Verify4 matrix op in {label}").into()),
        Work::Routed(train, _) => {
            let dst = train.c();
            if !owned.iter().any(|b| b.contains(dst)) {
                return Err(format!(
                    "Verify4 routed write {dst:?} in {label} escapes owned buffers"
                )
                .into());
            }
            Ok(vec![dst])
        }
        Work::Kernel(p, args, _) => {
            if args.len() != p.spec.operands.len() {
                return Err(format!("Verify4 kernel operand count mismatch in {label}").into());
            }
            let mut out = Vec::new();
            for (arg, operand) in args.iter().zip(p.spec.operands) {
                if matches!(operand, Operand::Output(_)) {
                    if !owned.iter().any(|b| b.contains(arg.buffer)) {
                        return Err(format!(
                            "Verify4 kernel write {:?} in {label} escapes owned buffers",
                            arg.buffer
                        )
                        .into());
                    }
                    out.push(arg.buffer);
                }
            }
            Ok(out)
        }
    }
}

// TODO(rusty-bends-overhaul): For every parity, each Verify4 L{19,23,27,31,35}_R_out tap span
// is written exactly once by its sole producer with zero overlapping other writers.
pub(super) fn verify_tap_writers_for_parity<'a>(
    odd: bool,
    tap_spans: &[Span; 5],
    expected_producers: &[String; 5],
    writes: impl IntoIterator<Item = (&'a str, Span)>,
) -> Result<()> {
    let mut seen = [0usize; 5];
    for (label, write_span) in writes {
        for (tap_idx, &tap_span) in tap_spans.iter().enumerate() {
            if !write_span.overlaps(tap_span) {
                continue;
            }
            let layer = TAP_LAYERS[tap_idx];
            if label != expected_producers[tap_idx] || write_span != tap_span {
                return Err(format!(
                    "Verify4 tap L{layer}_R_out ({tap_span:?}) overwritten by {label} ({write_span:?}) on odd={odd} (expected sole writer {})",
                    expected_producers[tap_idx]
                )
                .into());
            }
            if seen[tap_idx] != 0 {
                return Err(format!(
                    "Verify4 tap L{layer}_R_out written multiple times by {label} on odd={odd}"
                )
                .into());
            }
            seen[tap_idx] += 1;
        }
    }
    for (tap_idx, &count) in seen.iter().enumerate() {
        if count != 1 {
            return Err(format!(
                "Verify4 tap L{}_R_out has {count} lowered writers on odd={odd} (expected 1)",
                TAP_LAYERS[tap_idx]
            )
            .into());
        }
    }
    Ok(())
}

pub(super) fn verify_verify4_lowered_taps(
    verify: &RowsPlan,
    v_bindings: RowsBindings<'_>,
    owned: [Span; 4],
    id_lines: Span,
    storage: Span,
    tap_spans: [Span; 5],
    expected_producers: &[String; 5],
) -> Result<()> {
    for odd in [false, true] {
        let seq = Bound {
            p: verify,
            b: v_bindings,
            odd,
            id_lines,
            prefill_commit: false,
        }
        .lower_with_taps(storage, None)?;
        let sections = seq.sections(verify)?;
        if sections.len() != 1 || sections[0].ops.len() != seq.ops.len() {
            return Err(format!(
                "Verify4 odd={odd} must lower to exactly one section (got {} sections, {}/{} ops)",
                sections.len(),
                sections.first().map_or(0, |s| s.ops.len()),
                seq.ops.len(),
            )
            .into());
        }
        let mut writes = Vec::with_capacity(sections[0].ops.len());
        for (op, label) in sections[0].ops.iter().zip(sections[0].labels) {
            for dst in work_write_spans(op, label, &owned)? {
                writes.push((label.as_str(), dst));
            }
        }
        verify_tap_writers_for_parity(odd, &tap_spans, expected_producers, writes)?;
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): Verify4 lowers to a single section on both parities, and every
// L{19,23,27,31,35}_R_out tap span has a single non-overwritten writer in both the real graph
// (including aliases) and lowered hardware ops, while preserving intentional tap/output aliases.
pub(super) fn verify_verify4_taps_and_single_section(
    verify: &RowsPlan,
    model: Span,
    scratch: Span,
    id_lines_slab: Span,
    storage: Span,
    taps: TargetTapSources,
) -> Result<()> {
    let Some(cfg) = verify.slot_spec() else {
        return Err("Verify4 tap audit requires a two-slot replay RowsPlan".into());
    };
    if cfg.lanes != LANES as u64
        || cfg.slot_rows != VERIFY_ROWS
        || verify.rows != B2_K3_TOTAL_ROWS
    {
        return Err(format!(
            "Verify4 tap audit geometry mismatch: lanes={} slot_rows={} rows={}",
            cfg.lanes, cfg.slot_rows, verify.rows
        )
        .into());
    }
    let need_ids = line_bytes(verify.rows);
    if !id_lines_slab.address().is_multiple_of(CACHE_LINE) || id_lines_slab.bytes() < need_ids {
        return Err("invalid Verify4 id_lines slab for tap audit".into());
    }
    let id_lines = id_lines_slab.subspan(0, need_ids)?;
    if !storage.address().is_multiple_of(CACHE_LINE) || storage.bytes() != ROUTES {
        return Err("invalid Verify4 compact route storage for tap audit".into());
    }
    let owned = [model, scratch, id_lines, storage];
    for (i, &a) in owned.iter().enumerate() {
        for (j, &b) in owned[..i].iter().enumerate() {
            if a.overlaps(b) {
                return Err(
                    format!("Verify4 target buffer overlap between #{j} and #{i}").into(),
                );
            }
        }
    }
    let v_bindings = verify.bind(model, scratch)?;
    let (plan_taps, expected_producers) = verify.verify_two_slot_tap_spans(&v_bindings)?;
    let embed_table = v_bindings.bank("embed_table")?;
    if taps.rows != B2_K3_TOTAL_ROWS || taps.layers != plan_taps || taps.embed_table != embed_table {
        return Err("Verify4 TargetTapSources does not match checked target tap spans".into());
    }
    let bound_owned = [
        model.subspan(0, verify.layout.bytes())?,
        scratch.subspan(0, verify.scratch_bytes)?,
        id_lines,
        storage,
    ];
    verify_verify4_lowered_taps(
        verify,
        v_bindings,
        bound_owned,
        id_lines,
        storage,
        plan_taps,
        &expected_producers,
    )
}

// TODO(rusty-bends-overhaul): All 9 resident HBM buffers are cache-line aligned and
// pairwise disjoint, target taps stay inside target scratch/model, and none aliases drafter storage.
pub(super) fn verify_span_disjointness(
    target_slabs: [Span; 3],
    drafter_slabs: [Span; 6],
    taps: TargetTapSources,
) -> Result<()> {
    let mut all = Vec::with_capacity(9);
    all.extend(target_slabs);
    all.extend(drafter_slabs);
    for (i, &a) in all.iter().enumerate() {
        if a.bytes() == 0 || !a.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("unaligned or empty resident buffer #{i}: {a:?}").into());
        }
        for (j, &b) in all[..i].iter().enumerate() {
            if a.overlaps(b) {
                return Err(format!("resident buffer overlap between #{j} and #{i}").into());
            }
        }
    }
    let [model, scratch, _ids] = target_slabs;
    if !model.contains(taps.embed_table) {
        return Err("target embed_table escapes model slab".into());
    }
    for (i, &layer) in taps.layers.iter().enumerate() {
        if !scratch.contains(layer) {
            return Err(format!("target tap layer {i} escapes scratch slab").into());
        }
        if drafter_slabs.iter().any(|d| d.overlaps(layer)) {
            return Err(format!("target tap layer {i} overlaps drafter storage").into());
        }
    }
    Ok(())
}
