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

pub(super) fn staged(n_layers: u64, ne: u64) -> bool {
    (n_layers, ne) == (40, 256) && crate::mme::start::started().is_some_and(|s| s.buckets_requested && s.is_v2())
}

pub(super) fn router_words(spec: &ModelSpec, t: u64) -> u64 {
    if staged(spec.n_layers, spec.n_experts) && (2..=16).contains(&t) {
        SLOTS * SLOT_BYTES / 4
    } else {
        WAVE_RTR_CAP_I32
    }
}

// TODO(rusty-bends-overhaul): V2 storage extends the disjoint V1 table and fits all declared slots.
pub(super) fn storage(v2: bool, table: u64, router: u64) -> (u64, u64) {
    if v2 {
        (table + TABLE_BYTES, SLOTS * SLOT_BYTES)
    } else {
        (table, router)
    }
}

pub(super) struct Weights {
    pub w12: Vec<u64>,
    pub w3: Vec<u64>,
}

pub(super) struct Recipe {
    cfg: IndirectConfig,
    // One H2D on entry or a shape change, none for repeats. Only the active
    // recipe owns this mutable window. Its V1 prefix remains undisturbed.
    image: Vec<u8>,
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
        Ok(Self { cfg, image, routed })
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
        let plan = Recipe::build(
            self,
            self.v2_weights.as_ref().unwrap(),
            (base, recipe.ws_size),
            geom,
            &map,
            &buffers,
        )?;
        eprintln!(
            "[gaudium] {} Wave MME mode 3, T={}, {} routed of {} descriptors, {} experts",
            recipe.name, geom.c, plan.routed, map.total_mme_acts, plan.cfg.table_entries
        );
        self.v2_recipes.insert(recipe.fingerprint.clone(), plan);
        Ok(map)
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
            ops.copy_h2d_sync(
                &plan.image,
                plan.cfg.table_hbm_addr,
                "Wave MME V2 table and slots",
            )?;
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
        let raw = HBM + fw::HBM_WIN_SIZE - 4096;
        rt.table_addr = v::nc_window_place(raw, plan.span, fw::HBM_WIN_SIZE);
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
                let r = Recipe::build(&rt, &weights, ws, geom, &map, &buffers).unwrap();
                assert!(
                    r.cfg.table_hbm_addr
                        >= rt.table_addr + u64::from(plan.table_entries) * fw::ENTRY_BYTES
                );
                assert!(r.cfg.table_hbm_addr + r.image.len() as u64 <= rt.meta_addr);
                let bytes = r.cfg.table_entries as usize * abi::G2CF_MME_EXPERT_SIZE_V2;
                let expert = G2cfMmeExpertV2::from_le_bytes(&r.image[bytes - 64..]).unwrap();
                assert_eq!(expert.a, [ws.0 + buffers.last().unwrap().w3_a; 2]);
                assert_eq!(
                    expert.b,
                    [weights.w3[39] + 255 * v::mw_expert_bytes(512, 2048, fp8); 2]
                );
                assert_eq!(expert.capacity, (geom.c * geom.wave_slots) as u32);
                let slot =
                    |i: usize| G2cfMmeSlotV2::from_le_bytes(&r.image[bytes + i * 32..]).unwrap();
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
                rt.v2_recipes.insert(fp.clone(), r);
                rt.register_monolithic_map(&ops, &fp, "test", t, 8, &map)
                    .unwrap();
                rt.arm_monolithic_fp(&ops, &fp, "test", t, 8).unwrap();
                rt.arm_monolithic_fp(&ops, &fp, "test", t, 8).unwrap();
                assert_eq!(rt.armed_key, Some(ArmedKey::Buckets));
            }
            map.layers[1].rtr_off = 2;
            assert!(Recipe::build(&rt, &weights, ws, geom, &map, &buffers).is_err());
        }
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
