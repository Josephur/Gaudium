//! Per-recipe mode 3 tables. The ARC clips A and C validElements[1] to the
//! active height. The TPC keeps the graph's row pitch and inverse permutation.
//! Empty slots receive NULL_DESC. Dense WDs must explicitly pass through:
//! zero-filled V2 records would silently suppress them.
use super::*;
use crate::mme::cores::CoreTelemetry;
use crate::mme::recipe_map::{parse_and_extract_wave_v2, WaveBuffersV2};
use g2cf_proto::mme_indirect::{
    self as abi, validate_expert_v2, validate_slot_v2, G2cfMmeExpertV2, G2cfMmeSlotV2,
};

const SLOT_BYTES: u64 = abi::G2CF_MME_SLOT_SIZE_V2 as u64;
const EXPERT_BYTES: u64 = abi::G2CF_MME_EXPERT_SIZE_V2 as u64;
// Two waves, one table per projection per wave. Keep V1's table for prefill.
const TABLE_BYTES: u64 = 40 * 2 * 2 * 256 * EXPERT_BYTES;
const SLOTS: u64 = 16384;
const RUN_TABLE: u64 = abi::COMPACT_MAX_RUNS as u64 * abi::COMPACT_RUN_BYTES as u64;
const WORD_BYTES: u64 = abi::COMPACT_SLOT_BYTES as u64;
const COMPACT_BYTES: u64 = RUN_TABLE + SLOTS * WORD_BYTES;

fn compact_image() -> bool {
    crate::mme::start::started().is_some_and(|s| s.is_compact())
}
// Keep the common K=1,3,7 ladder resident without capping the recipe registry.
// Each private router reserves the full persistent tensor, even for a short step.
// The shared two-wave region remains available for wider or additional recipes.
const RESIDENT_COUNT: u64 = 3;
const RESIDENT_BYTES: u64 = TABLE_BYTES / 2 + SLOTS * SLOT_BYTES;

pub(super) fn staged(n_layers: u64, ne: u64) -> bool {
    (n_layers, ne) == (40, 256)
        && crate::mme::start::started().is_some_and(|s| s.buckets_requested && s.is_v2())
}

pub(super) fn router_words(spec: &ModelSpec, t: u64) -> u64 {
    if staged(spec.n_layers, spec.n_experts) && (2..=16).contains(&t) {
        if compact_image() {
            SLOTS
        } else {
            SLOTS * SLOT_BYTES / 4
        }
    } else {
        WAVE_RTR_CAP_I32
    }
}

// TODO(rusty-bends-overhaul): V2 storage extends the disjoint V1 table and fits all declared slots.
pub(super) fn storage(v2: bool, table: u64, router: u64) -> (u64, u64) {
    if v2 && compact_image() {
        (
            table + RESIDENT_COUNT * COMPACT_BYTES + RUN_TABLE,
            router.max(SLOTS * WORD_BYTES),
        )
    } else if v2 {
        (
            table + RESIDENT_COUNT * RESIDENT_BYTES + TABLE_BYTES,
            SLOTS * SLOT_BYTES,
        )
    } else {
        (table, router)
    }
}

// The device arena can start at a sub-page offset. First try the next
// aligned address, then the following window boundary. With a page-sized
// multiple for span, the second candidate skips at most one span.
// TODO(rusty-bends-overhaul): The aligned placement fits both the owning allocation and one ARC window.
pub(super) fn place(raw: u64, plan: &CtrlWindowPlan) -> Result<u64, String> {
    let end = raw
        .checked_add(plan.alloc_bytes)
        .ok_or("V2 allocation overflow")?;
    let aligned = raw
        .checked_next_multiple_of(WAVE_META_SLICE_ALIGN)
        .ok_or("V2 alignment overflow")?;
    let addr = if v::nc_in_window(aligned, plan.span, fw::HBM_WIN_SIZE) {
        aligned
    } else {
        aligned
            .checked_next_multiple_of(fw::HBM_WIN_SIZE)
            .ok_or("V2 window overflow")?
    };
    if plan.span == 0
        || !addr
            .checked_add(plan.span)
            .is_some_and(|x| x <= end && fw::hbm_prefix_ok(x - 1))
        || !fw::hbm_prefix_ok(addr)
        || !v::nc_in_window(addr, plan.span, fw::HBM_WIN_SIZE)
    {
        return Err("V2 placement outside the allocated HBM window".into());
    }
    Ok(addr)
}

pub(super) struct Weights {
    pub w12: Vec<u64>,
    pub w3: Vec<u64>,
}

pub(super) struct Recipe {
    cfg: IndirectConfig,
    // None only after uploading a private table and slot array at registration.
    shared_image: Option<Vec<u8>>,
    routed: u32,
}

pub(super) struct Session {
    previous: [CoreTelemetry; 2],
    routed: u32,
    total: u32,
}

impl Session {
    // TODO(rusty-bends-overhaul): Every completed descriptor has exactly one disposition on each core.
    pub(super) fn complete(&mut self, now: [CoreTelemetry; 2]) -> Result<(), String> {
        let mut counts = None;
        for (prev, cur) in self.previous.iter().zip(now) {
            let patched = cur.patched_count.wrapping_sub(prev.patched_count);
            let skipped = cur.skipped_count.wrapping_sub(prev.skipped_count);
            let pass = cur.passthrough_count.wrapping_sub(prev.passthrough_count);
            if cur.fault_code != 0
                || cur.mode != abi::MODE_BUCKET_V2
                || cur.state != abi::STATE_RUN
                || cur.wd_seq != self.total
                || patched == 0
                || patched.checked_add(skipped) != Some(self.routed)
                || pass != self.total - self.routed
                || counts.is_some_and(|p| p != patched)
            {
                return Err(format!("Wave MME V2 completion mismatch on ARC {}: {cur:?}, deltas patched={patched} skipped={skipped} passed={pass}, expected {} routed of {}",cur.arc_num,self.routed,self.total));
            }
            counts = Some(patched);
        }
        self.previous = now;
        Ok(())
    }
}

// TODO(rusty-bends-overhaul): The entire wave fits the bound workspace, and A and C do not alias.
fn workspace_pair(
    workspace: (u64, u64),
    a: u64,
    c: u64,
    k: u32,
    n: u32,
    capacity: u32,
    fp8: bool,
) -> Result<(u64, u64), String> {
    let (base, bytes) = workspace;
    let end = |off: u64, width: u32, size: u64| {
        off.checked_add(u64::from(capacity) * u64::from(width) * size)
            .filter(|&v| v <= bytes)
            .ok_or_else(|| "Wave MME V2 operand exceeds workspace".to_string())
    };
    let ae = end(a, k, if fp8 { 1 } else { 2 })?;
    let ce = end(c, n, 2)?;
    if base.checked_add(bytes).is_none() || (a < ce && c < ae) {
        return Err("Wave MME V2 workspace overflow or overlapping operands".into());
    }
    Ok((base + a, base + c))
}

impl Recipe {
    // TODO(rusty-bends-overhaul): Layer-major wave tables index exactly the owned W12/W3 slices.
    fn build(
        rt: &MmeWaveRuntime,
        weights: &Weights,
        workspace: (u64, u64),
        geom: WaveGeometry,
        map: &RecipeWaveMap,
        buffers: &[WaveBuffersV2],
    ) -> Result<Self, String> {
        let waves = geom.n_waves as usize;
        let count = buffers.len() * 2 * rt.ne;
        let total = u64::from(map.total_mme_acts);
        if !(1..=2).contains(&waves)
            || buffers.len() != rt.n_layers * waves
            || map.layers.len() != rt.n_layers
            || !(1..=SLOTS).contains(&total)
            || geom.wave_slots % 8 != 0
            || count as u64 * EXPERT_BYTES > TABLE_BYTES
            || rt.plan.table_bytes
                < TABLE_BYTES + u64::from(rt.plan.table_entries) * fw::ENTRY_BYTES
            || total * SLOT_BYTES > rt.plan.rtr_bytes
        {
            return Err("Wave MME V2 table/slot geometry outside reserved storage".into());
        }
        let table_bytes = count as u64 * EXPERT_BYTES;
        let cfg = IndirectConfig {
            mode: abi::MODE_BUCKET_V2,
            flags: fw::FLAG_WAIT_VIRT_TPC_SOB | fw::FLAG_RESET_ON_DISPATCH_ECB,
            table_hbm_addr: rt.rtr_addr - table_bytes,
            table_entries: count as u32,
            router_hbm_off: rt.rtr_off_in_win,
            router_entries: map.total_mme_acts,
            wd_seq_start: 0,
            wd_seq_end: 0,
            sync_sob_lbu_addr: 0,
        };
        cfg.validate()?;
        let mut image = Vec::with_capacity((table_bytes + total * SLOT_BYTES) as usize);
        let mut experts = Vec::with_capacity(count);
        let capacity = (geom.wave_slots * geom.c) as u32;
        for (index, b) in buffers.iter().enumerate() {
            let layer = index / waves;
            for (a, c, weight, k, n) in [
                (
                    b.w12_a,
                    b.w12_c,
                    weights.w12[layer],
                    rt.hidden,
                    2 * rt.moe_intermediate,
                ),
                (
                    b.w3_a,
                    b.w3_c,
                    weights.w3[layer],
                    rt.moe_intermediate,
                    rt.hidden,
                ),
            ] {
                let (a, c) = workspace_pair(workspace, a, c, k as u32, n as u32, capacity, rt.fp8)?;
                let stride = v::mw_expert_bytes(k, n, rt.fp8);
                for id in 0..rt.ne {
                    let base = weight
                        .checked_add(stride * id as u64)
                        .ok_or("V2 weight overflow")?;
                    let expert = G2cfMmeExpertV2 {
                        a: [a; 2],
                        b: [base; 2],
                        c: [c; 2],
                        k: k as u32,
                        n: n as u32,
                        capacity,
                        flags: if rt.fp8 { abi::EXPERT_FP8 } else { 0 },
                    };
                    validate_expert_v2(&expert)
                        .map_err(|e| format!("Wave MME V2 invalid expert {id}: {e}"))?;
                    image.extend_from_slice(&expert.to_le_bytes());
                    experts.push(expert);
                }
            }
        }
        // Each planner invocation emits a subset of this envelope. Validate the
        // last possible full-height row interval against every table entry.
        let last = capacity - geom.c as u32;
        for id in 0..count {
            let slot = G2cfMmeSlotV2 {
                expert_id: id as u32,
                a_row_off: last,
                c_row_off: last,
                m_rows: geom.c as u32,
                fp8_bias: if rt.fp8 {
                    abi::fp8_143_bias(7, 7, 0).unwrap()
                } else {
                    0
                },
                ..Default::default()
            };
            validate_slot_v2(&slot, &experts, geom.c as u32)
                .map_err(|e| format!("Wave MME V2 invalid slot {id}: {e}"))?;
        }
        let pass = G2cfMmeSlotV2::passthrough();
        validate_slot_v2(&pass, &experts, geom.c as u32)
            .map_err(|e| format!("V2 passthrough: {e}"))?;
        let mut slots = vec![pass; total as usize];
        let mut routed = 0;
        let mut end = 0;
        for p in &map.layers {
            let start = p.rtr_off as usize;
            if p.a12 != 1
                || p.a3 != 1
                || u64::from(p.wave_slots) != geom.wave_slots
                || p.n_waves as usize != waves
                || p.wave_stride != 2 * p.wave_slots
                || start < end
                || start + 2 * geom.total_slots as usize > slots.len()
            {
                return Err(format!("Wave MME V2 invalid activation range {p:?}"));
            }
            end = start + 2 * geom.total_slots as usize;
            slots[start..end].fill(G2cfMmeSlotV2::default());
            routed += (end - start) as u32;
        }
        for slot in slots {
            image.extend_from_slice(&slot.to_le_bytes());
        }
        Ok(Self {
            cfg,
            shared_image: Some(image),
            routed,
        })
    }

    pub(super) fn compact(&self) -> bool {
        self.cfg.flags & abi::CTRL_FLAG_COMPACT_BUCKETS != 0
    }

    // The recipe audit already matched every A/C on both engines to the
    // producer/consumer tensor and proved static register restoration at
    // each dense transition. Check the bound workspace and both banks here.
    // TODO(rusty-bends-overhaul): Each routed WD belongs to one run and its complete fixed-pitch A/C rows fit.
    fn build_compact(
        rt: &MmeWaveRuntime,
        weights: &Weights,
        workspace: (u64, u64),
        geom: WaveGeometry,
        map: &RecipeWaveMap,
        buffers: &[WaveBuffersV2],
    ) -> Result<Self, String> {
        let waves = geom.n_waves as usize;
        let total = map.total_mme_acts;
        if (rt.n_layers, rt.ne, rt.hidden, rt.moe_intermediate) != (40, 256, 2048, 512)
            || !(1..=2).contains(&waves)
            || !(2..=16).contains(&geom.c)
            || !(8..=64).contains(&geom.wave_slots)
            || geom.wave_slots % 8 != 0
            || geom.total_slots != geom.wave_slots * geom.n_waves
            || geom.total_slots < 8 * geom.c
            || buffers.len() != rt.n_layers * waves
            || [weights.w12.len(), weights.w3.len(), map.layers.len()] != [rt.n_layers; 3]
            || !(1..=SLOTS).contains(&u64::from(total))
            || rt.plan.table_bytes < RUN_TABLE + u64::from(rt.plan.table_entries) * fw::ENTRY_BYTES
            || SLOTS * WORD_BYTES > rt.plan.rtr_bytes
        {
            return Err("compact Wave MME geometry outside reserved storage".into());
        }
        let mut runs = Vec::new();
        let mut end = 0;
        let mut routed = 0;
        let rows = geom.c as u32;
        let capacity = rows * geom.wave_slots as u32;
        for (l, p) in map.layers.iter().enumerate() {
            if p.a12 != 1
                || p.a3 != 1
                || p.wave_stride != 2 * geom.wave_slots as u32
                || p.n_waves as usize != waves
                || u64::from(p.wave_slots) != geom.wave_slots
                || p.rtr_off < end
                || p.rtr_off >= total
            {
                return Err(format!("compact Wave MME invalid interval at layer {l}"));
            }
            if end < p.rtr_off {
                end = p.rtr_off;
                runs.push(abi::G2cfMmeCompactRun::passthrough(end));
            }
            for b in &buffers[l * waves..(l + 1) * waves] {
                for (a, c, weight, k, n) in [
                    (b.w12_a, b.w12_c, weights.w12[l], 2048u32, 1024u32),
                    (b.w3_a, b.w3_c, weights.w3[l], 512u32, 2048u32),
                ] {
                    let (a, c) = workspace_pair(workspace, a, c, k, n, capacity, rt.fp8)?;
                    end = end
                        .checked_add(p.wave_slots)
                        .filter(|&x| x <= total)
                        .ok_or("compact run extends beyond recipe")?;
                    let run = abi::G2cfMmeCompactRun {
                        b: [weight; 2],
                        end,
                        count: rt.ne as u32,
                        stride_bytes: k * n * if rt.fp8 { 1 } else { 2 },
                        k,
                        n,
                        max_rows: rows,
                        flags: if rt.fp8 { abi::COMPACT_FP8 } else { 0 },
                        fp8_bias: if rt.fp8 {
                            abi::fp8_143_bias(7, 7, 0).unwrap()
                        } else {
                            0
                        },
                        ..Default::default()
                    };
                    for s in 0..p.wave_slots {
                        let ax = a + u64::from(s * rows * k) * if rt.fp8 { 1 } else { 2 };
                        let cy = c + u64::from(s * rows * n) * 2;
                        run.validate_template([ax; 2], [cy; 2], rows)
                            .map_err(|e| format!("invalid compact template in layer {l}: {e}"))?;
                    }
                    abi::G2cfMmeCompactSlot {
                        expert_id: (rt.ne - 1) as u16,
                        m_rows: rows as u16,
                    }
                    .validate(&run)
                    .map_err(|e| format!("compact slot bounds: {e}"))?;
                    runs.push(run);
                    routed += p.wave_slots;
                }
            }
        }
        if end < total {
            runs.push(abi::G2cfMmeCompactRun::passthrough(total));
        }
        abi::validate_compact_runs(&runs, total)
            .map_err(|e| format!("invalid compact Wave runs: {e}"))?;
        let cfg = IndirectConfig {
            mode: abi::MODE_BUCKET_V2,
            flags: fw::FLAG_WAIT_VIRT_TPC_SOB
                | fw::FLAG_RESET_ON_DISPATCH_ECB
                | abi::CTRL_FLAG_COMPACT_BUCKETS,
            table_hbm_addr: rt
                .rtr_addr
                .checked_sub(RUN_TABLE)
                .ok_or("short run table")?,
            table_entries: runs.len() as u32,
            router_hbm_off: rt.rtr_off_in_win,
            router_entries: total,
            wd_seq_start: 0,
            wd_seq_end: 0,
            sync_sob_lbu_addr: 0,
        };
        cfg.validate()?;
        // TODO(rusty-bends-overhaul): Only routed intervals receive TPC writes.
        // Keep every passthrough word zero for the full life of the table. New
        // Compact firmware can defer a virtual TPC wait when reading such a gap.
        let mut image = vec![0; (RUN_TABLE + u64::from(total) * WORD_BYTES) as usize];
        for (dst, run) in image.chunks_exact_mut(abi::COMPACT_RUN_BYTES).zip(&runs) {
            dst.copy_from_slice(&run.to_le_bytes());
        }
        Ok(Self {
            cfg,
            shared_image: Some(image),
            routed,
        })
    }

    fn table_bytes(&self) -> u64 {
        if self.compact() {
            RUN_TABLE
        } else {
            u64::from(self.cfg.table_entries) * EXPERT_BYTES
        }
    }

    fn router(&self) -> u64 {
        self.cfg.table_hbm_addr + self.table_bytes()
    }

    // TODO(rusty-bends-overhaul): Each resident table, full router and V1 prefix are disjoint within the control window.
    fn stage(&mut self, rt: &MmeWaveRuntime, ops: &impl WaveDevOps) -> Result<(), String> {
        let index = rt
            .v2_recipes
            .values()
            .filter(|r| r.shared_image.is_none())
            .count() as u64;
        let table = self.table_bytes();
        let (resident_bytes, shared_bytes, slot_bytes) = if self.compact() {
            (COMPACT_BYTES, RUN_TABLE, WORD_BYTES)
        } else {
            (RESIDENT_BYTES, TABLE_BYTES, SLOT_BYTES)
        };
        if index >= RESIDENT_COUNT || (!self.compact() && table != TABLE_BYTES / 2) {
            return Ok(());
        }
        let shared = rt
            .rtr_addr
            .checked_sub(shared_bytes)
            .ok_or("missing V2 workspace")?;
        let base = shared
            .checked_sub((RESIDENT_COUNT - index) * resident_bytes)
            .ok_or("missing V2 resident table")?;
        let prefix = rt
            .table_addr
            .checked_add(u64::from(rt.plan.table_entries) * fw::ENTRY_BYTES)
            .ok_or("V1 prefix overflow")?;
        let router = base + table;
        let image = self.shared_image.as_deref().ok_or("duplicate V2 upload")?;
        if base < prefix
            || base % 4096 != 0
            || router % 4096 != 0
            || router + SLOTS * slot_bytes > shared
            || !v::nc_in_window(base, resident_bytes, fw::HBM_WIN_SIZE)
            || image.len() as u64 != table + u64::from(self.cfg.router_entries) * slot_bytes
            || image.len() as u64 > resident_bytes
        {
            return Err("invalid resident V2 extent".into());
        }
        let cfg = IndirectConfig {
            table_hbm_addr: base,
            router_hbm_off: (router % fw::HBM_WIN_SIZE) as u32,
            ..self.cfg
        };
        cfg.validate()?;
        // This range is unpublished and never evicted. No reader can race its first upload.
        ops.copy_h2d_sync(image, base, "Wave MME V2 resident table and slots")?;
        self.cfg = cfg;
        self.shared_image = None;
        Ok(())
    }
}

impl MmeWaveRuntime {
    pub(super) fn register_v2(
        &mut self,
        dev: &HpuDevice,
        recipe: &CompiledRecipe,
        geom: WaveGeometry,
        expected: &[WaveLayerExpectation],
    ) -> Result<RecipeWaveMap, String> {
        let bytes = recipe
            .serialized_bytes()
            .map_err(|e| format!("serialize {}: {e}", recipe.name))?;
        let (map, buffers) =
            parse_and_extract_wave_v2(&bytes, expected, &self.kernels, geom.c as u32)
                .map_err(|e| format!("{} V2 template: {e}", recipe.name))?;
        let (base, size) = dev.shared_workspace();
        if recipe.ws_size > size || base == 0 {
            return Err("MME V2 requires bound workspace".into());
        }
        let build = if compact_image() {
            Recipe::build_compact
        } else {
            Recipe::build
        };
        let mut plan = build(
            self,
            self.v2_weights.as_ref().unwrap(),
            (base, recipe.ws_size),
            geom,
            &map,
            &buffers,
        )?;
        plan.stage(self, &HpuWaveOps(dev))?;
        eprintln!(
            "[gaudium] {} Wave MME mode 3, T={}, {} routed of {} descriptors, {} records, resident={}, compact={}",
            recipe.name, geom.c, plan.routed, map.total_mme_acts, plan.cfg.table_entries, plan.shared_image.is_none(), plan.compact()
        );
        self.v2_recipes.insert(recipe.fingerprint.clone(), plan);
        Ok(map)
    }

    /// Keep every alias in the TPC's persistent section on the router seen by both ARCs.
    // TODO(rusty-bends-overhaul): The prepared recipe and ARC configuration use one identical slot base.
    pub(crate) fn bind_wave_router(
        &self,
        fp: &str,
        bindings: &mut std::collections::BTreeMap<String, u64>,
    ) -> Result<(), String> {
        let Some(plan) = self.v2_recipes.get(fp) else {
            return Ok(());
        };
        if !self.monolithic_slots.contains_key(fp)
            || bindings.get("mme_rtr_in") != Some(&self.rtr_addr)
            || bindings
                .iter()
                .any(|(n, &addr)| is_mme_wave_rtr_tensor(n) && addr != self.rtr_addr)
        {
            return Err("unregistered or inconsistent V2 router section".into());
        }
        for (name, addr) in bindings {
            if is_mme_wave_rtr_tensor(name) {
                *addr = plan.router();
            }
        }
        Ok(())
    }

    pub(super) fn arm_v2(&mut self, ops: &impl WaveDevOps, fp: &str) -> Result<(), String> {
        if v::mw_fast_path_ok(self.arm_state, self.armed_key == Some(ArmedKey::Buckets))
            && self
                .last_monolithic
                .as_ref()
                .is_some_and(|(prev, _)| prev == fp)
        {
            return Ok(());
        }
        ops.check_mme_ready("Wave MME V2")?;
        ops.sync_compute("Wave MME V2 drain before changing table")?;
        self.arm_state = v::mw_arm_begin(self.arm_state);
        self.armed_key = None;
        self.last_monolithic = None;
        self.v2_session = None;
        let plan = &self.v2_recipes[fp];
        let arm = || {
            if let Some(image) = &plan.shared_image {
                ops.copy_h2d_sync(
                    image,
                    plan.cfg.table_hbm_addr,
                    "Wave MME V2 table and slots",
                )?;
            }
            ops.configure_reset_per_launch(&plan.cfg)?;
            ops.telemetry()
        };
        let result = arm();
        self.arm_state = v::mw_arm_finish(self.arm_state, result.is_ok());
        let previous = result?;
        self.v2_session = Some(Session {
            previous,
            routed: plan.routed,
            total: plan.cfg.router_entries,
        });
        self.armed_key = Some(ArmedKey::Buckets);
        self.last_monolithic = Some((fp.to_string(), plan.cfg.router_entries));
        Ok(())
    }

    pub(crate) fn needs_step_fence(&self) -> bool {
        self.v2_weights.is_some()
    }

    /// Call after the step's completion fence and before consuming its tokens.
    pub(crate) fn check_step(&mut self, dev: &HpuDevice) -> Result<(), String> {
        if let Some(session) = &mut self.v2_session {
            if let Err(e) = HpuWaveOps(dev)
                .telemetry()
                .and_then(|t| session.complete(t))
            {
                self.arm_state = v::mw_arm_begin(self.arm_state);
                self.armed_key = None;
                self.last_monolithic = None;
                return Err(e);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{make_mock_runtime, synthetic_monolithic_map, MockWaveOps};
    use super::*;
    const HBM: u64 = 0x1001_6000_0000_0000;

    #[test]
    fn subpage_starts_and_boundary_crossings_preserve_full_page_alignment() {
        let p = window_plan(40, 256, true).unwrap();
        let boundary = HBM + fw::HBM_WIN_SIZE;
        for base in [
            HBM,
            boundary - p.span - 4096,
            boundary - p.span,
            boundary - 4096,
        ] {
            for off in 0..4096 {
                let raw = base + off;
                let a = place(raw, &p).unwrap();
                assert_eq!(a % 4096, 0);
                assert!(a >= raw && a + p.span <= raw + p.alloc_bytes);
                assert_eq!(a / fw::HBM_WIN_SIZE, (a + p.span - 1) / fw::HBM_WIN_SIZE);
            }
        }
        assert!(place(0, &p).is_err());
        assert!(place(u64::MAX, &p).is_err());
        assert!(place(
            HBM + 128,
            &CtrlWindowPlan {
                alloc_bytes: p.span,
                ..p
            }
        )
        .is_err());
    }

    #[test]
    fn rejects_short_or_aliased_workspace_and_overflow() {
        let ws = (HBM, 6144);
        assert_eq!(
            workspace_pair(ws, 0, 4096, 2048, 1024, 1, false),
            Ok((HBM, HBM + 4096))
        );
        assert!(workspace_pair(ws, 0, 4094, 2048, 1024, 1, false).is_err());
        assert!(workspace_pair(ws, 0, 4097, 2048, 1024, 1, false).is_err());
        assert!(workspace_pair(ws, 0, u64::MAX, 2048, 1024, 1, true).is_err());
        assert!(workspace_pair((u64::MAX, 6144), 0, 4096, 2048, 1024, 1, true).is_err());
    }

    #[test]
    fn checked_tables_include_second_wave_and_preserve_dense_slots() {
        let ops = MockWaveOps::default();
        let mut rt = make_mock_runtime(&ops);
        let weights = Weights {
            w12: (0..40).map(|i| HBM + (1 + i) * 0x4000_0000).collect(),
            w3: (0..40)
                .map(|i| HBM + (1 + i) * 0x4000_0000 + 0x4000_0000 / 2)
                .collect(),
        };
        let ws = (HBM + 0x800_0000, 0x400_0000);
        let plan = window_plan(40, 256, true).unwrap();
        let raw = HBM + fw::HBM_WIN_SIZE - 4096 + 128;
        rt.table_addr = place(raw, &plan).unwrap();
        rt.rtr_addr = rt.table_addr + plan.rtr_off;
        rt.rtr_off_in_win = (rt.rtr_addr % fw::HBM_WIN_SIZE) as u32;
        rt.meta_addr = rt.table_addr + plan.meta_off;
        rt.plan = plan;
        assert!(rt.meta_addr + plan.meta_bytes <= raw + plan.alloc_bytes);
        for t in [2, 4, 8, 12, 16] {
            let geom = wave_geometry(8, t, 256).unwrap();
            let waves = geom.n_waves as usize;
            let mut map = synthetic_monolithic_map(40, geom.wave_slots as u32, waves as u32, 1);
            let buffers: Vec<_> = (0..40 * waves)
                .map(|i| {
                    let base = ((i % waves) as u64) << 24;
                    WaveBuffersV2 {
                        w12_a: base,
                        w12_c: base + (4 << 20),
                        w3_a: base + (6 << 20),
                        w3_c: base + (8 << 20),
                    }
                })
                .collect();
            for fp8 in [false, true] {
                rt.fp8 = fp8;
                let mut compact =
                    Recipe::build_compact(&rt, &weights, ws, geom, &map, &buffers).unwrap();
                assert!(compact.compact());
                assert_eq!(
                    compact.cfg.flags,
                    fw::FLAG_WAIT_VIRT_TPC_SOB | fw::FLAG_RESET_ON_DISPATCH_ECB | 0x100
                );
                assert_eq!(compact.cfg.table_entries as usize, 41 + waves * 80);
                assert_eq!(compact.routed as u64, geom.total_slots * 80);
                let bytes = compact.shared_image.as_ref().unwrap();
                let runs = bytes
                    .chunks_exact(abi::COMPACT_RUN_BYTES)
                    .take(compact.cfg.table_entries as usize)
                    .map(|b| abi::G2cfMmeCompactRun::from_le_bytes(b).unwrap())
                    .collect::<Vec<_>>();
                assert!(bytes[runs.len() * abi::COMPACT_RUN_BYTES..]
                    .iter()
                    .all(|&b| b == 0));
                assert_eq!(runs[0], abi::G2cfMmeCompactRun::passthrough(2));
                assert_eq!(runs.last().unwrap().end, map.total_mme_acts);
                for (l, layer) in map.layers.iter().enumerate() {
                    let i = l * (1 + 2 * waves);
                    assert_eq!(runs[i], abi::G2cfMmeCompactRun::passthrough(layer.rtr_off));
                    for w in 0..waves {
                        let gate = &runs[i + 1 + 2 * w];
                        let down = &runs[i + 2 + 2 * w];
                        assert_eq!(gate.b, [weights.w12[l]; 2]);
                        assert_eq!(down.b, [weights.w3[l]; 2]);
                        assert_eq!(
                            gate.end,
                            layer.rtr_off + (2 * w + 1) as u32 * layer.wave_slots
                        );
                        assert_eq!(down.end, gate.end + layer.wave_slots);
                        assert_eq!(gate.max_rows, t as u32);
                        assert_eq!(down.fp8_bias, if fp8 { 0x77 } else { 0 });
                        assert_eq!(gate.stride_bytes, if fp8 { 2097152 } else { 4194304 });
                    }
                }
                assert!(
                    Recipe::build_compact(&rt, &weights, (ws.0, 1), geom, &map, &buffers).is_err()
                );
                compact.stage(&rt, &ops).unwrap();
                assert_eq!(
                    compact.router() % fw::HBM_WIN_SIZE,
                    u64::from(compact.cfg.router_hbm_off)
                );
                let mut r = Recipe::build(&rt, &weights, ws, geom, &map, &buffers).unwrap();
                let image = r.shared_image.as_ref().unwrap();
                assert!(
                    r.cfg.table_hbm_addr
                        >= rt.table_addr + u64::from(plan.table_entries) * fw::ENTRY_BYTES
                );
                assert!(r.cfg.table_hbm_addr + image.len() as u64 <= rt.meta_addr);
                let bytes = r.cfg.table_entries as usize * abi::G2CF_MME_EXPERT_SIZE_V2;
                let expert = G2cfMmeExpertV2::from_le_bytes(&image[bytes - 64..]).unwrap();
                assert_eq!(expert.a, [ws.0 + buffers.last().unwrap().w3_a; 2]);
                assert_eq!(
                    expert.b,
                    [weights.w3[39] + 255 * v::mw_expert_bytes(512, 2048, fp8); 2]
                );
                assert_eq!(expert.capacity, (geom.c * geom.wave_slots) as u32);
                let slot =
                    |i: usize| G2cfMmeSlotV2::from_le_bytes(&image[bytes + i * 32..]).unwrap();
                assert_eq!(slot(1), G2cfMmeSlotV2::passthrough());
                assert_eq!(slot(2), G2cfMmeSlotV2::default());
                assert_eq!(
                    slot(2 + 2 * geom.total_slots as usize),
                    G2cfMmeSlotV2::passthrough()
                );
                assert_eq!(
                    slot(map.total_mme_acts as usize - 1),
                    G2cfMmeSlotV2::passthrough()
                );
                let fp = format!("width-{t}-{fp8}");
                // Use the three single-wave recipes in the same runtime. Keep
                // FP8 on the shared region in this test to exercise both paths.
                ops.clear_counts();
                if !fp8 {
                    r.stage(&rt, &ops).unwrap();
                }
                let resident = !fp8 && t <= 8;
                assert_eq!(resident, r.shared_image.is_none());
                assert_eq!(ops.h2d_copies.borrow().len(), usize::from(resident));
                if resident {
                    assert_eq!(ops.h2d_copies.borrow()[0].0, r.cfg.table_hbm_addr);
                    assert!(r.router() + SLOTS * SLOT_BYTES <= rt.rtr_addr - TABLE_BYTES);
                    assert!(rt
                        .v2_recipes
                        .values()
                        .filter(|v| v.shared_image.is_none())
                        .all(|other| other.router() + SLOTS * SLOT_BYTES <= r.cfg.table_hbm_addr));
                }
                rt.v2_recipes.insert(fp.clone(), r);
                rt.register_monolithic_map(&ops, &fp, "test", t, 8, &map)
                    .unwrap();
                let mut bindings = std::collections::BTreeMap::from([
                    ("mme_rtr_in".to_owned(), rt.rtr_addr),
                    ("L39_mme_rtr".to_owned(), rt.rtr_addr + 1),
                    ("L39_mme_meta".to_owned(), rt.meta_addr),
                ]);
                assert!(rt.bind_wave_router(&fp, &mut bindings).is_err());
                *bindings.get_mut("L39_mme_rtr").unwrap() = rt.rtr_addr;
                rt.bind_wave_router(&fp, &mut bindings).unwrap();
                assert_eq!(bindings["mme_rtr_in"], bindings["L39_mme_rtr"]);
                assert_eq!(bindings["L39_mme_meta"], rt.meta_addr);
                let cfg = rt.v2_recipes[&fp].cfg;
                assert_eq!(
                    bindings["mme_rtr_in"],
                    cfg.table_hbm_addr / fw::HBM_WIN_SIZE * fw::HBM_WIN_SIZE
                        + u64::from(cfg.router_hbm_off)
                );
                ops.clear_counts();
                rt.arm_monolithic_fp(&ops, &fp, "test", t, 8).unwrap();
                rt.arm_monolithic_fp(&ops, &fp, "test", t, 8).unwrap();
                assert_eq!(ops.h2d_copies.borrow().len(), usize::from(!resident));
                assert_eq!(ops.dccm_monolithic.borrow().as_slice(), &[cfg]);
                assert_eq!(rt.armed_key, Some(ArmedKey::Buckets));
            }
            map.layers[1].rtr_off = 2;
            assert!(Recipe::build_compact(&rt, &weights, ws, geom, &map, &buffers).is_err());
            assert!(Recipe::build(&rt, &weights, ws, geom, &map, &buffers).is_err());
        }
        ops.clear_counts();
        ops.fail_dccm.set(true);
        assert!(rt
            .arm_monolithic_fp(&ops, "width-2-false", "test", 2, 8)
            .is_err());
        assert!(rt.v2_session.is_none() && rt.armed_key.is_none());
        ops.fail_dccm.set(false);
        for t in [2, 4, 8, 4, 2] {
            rt.arm_monolithic_fp(&ops, &format!("width-{t}-false"), "test", t, 8)
                .unwrap();
        }
        assert!(ops.h2d_copies.borrow().is_empty());
        assert_eq!(ops.dccm_monolithic.borrow().len(), 5);
        rt.disarm_with(&ops).unwrap();
        assert!(rt.v2_session.is_none());
    }

    #[test]
    fn both_engines_must_account_for_all_descriptors_even_at_wrap() {
        let prev = CoreTelemetry {
            patched_count: u32::MAX,
            ..Default::default()
        };
        let next = CoreTelemetry {
            mode: abi::MODE_BUCKET_V2,
            state: abi::STATE_RUN,
            patched_count: 1,
            skipped_count: 2,
            passthrough_count: 3,
            wd_seq: 7,
            ..Default::default()
        };
        let mut s = Session {
            previous: [prev; 2],
            routed: 4,
            total: 7,
        };
        for bad in [
            CoreTelemetry {
                fault_code: 1,
                ..next
            },
            CoreTelemetry { wd_seq: 6, ..next },
            CoreTelemetry {
                patched_count: 2,
                skipped_count: 1,
                ..next
            },
            CoreTelemetry {
                mode: abi::MODE_ROUTED,
                ..next
            },
            CoreTelemetry {
                passthrough_count: 2,
                ..next
            },
        ] {
            assert!(s.complete([next, bad]).is_err());
            assert_eq!(s.previous, [prev; 2]);
        }
        s.complete([next; 2]).unwrap();
        assert!(s.complete([next; 2]).is_err());
    }
}
