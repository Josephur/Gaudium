//! The routed-expert slot cache plan of a MoE trunk (`--moe-cache-mb`): the verified plan
//! (`verified/moe_slots.bend`, `ms_plan`) and memory sizing helpers.

use crate::model_spec::{ModelSpec, MoeSlots};
use crate::verified::{
    mp_mat_bf16, ms_alloc_ok, ms_device_bytes, ms_gate_ids, ms_host_bytes, ms_need, ms_plan,
    ms_spill_layers, ms_spill_slots, MsPlan,
};

/// Bytes of one expert in each stacked tensor: `EW12` (gate and up rows) and `EW3` (down).
pub fn expert_bytes(spec: &ModelSpec) -> (u64, u64) {
    let (h, f) = (spec.hidden, spec.moe_intermediate);
    (
        mp_mat_bf16(h, f.saturating_mul(2)).unwrap_or(u64::MAX),
        mp_mat_bf16(f, h).unwrap_or(u64::MAX),
    )
}

fn plan_kept(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64) -> bool {
    !matches!(ms_plan(n, ne, eb, budget, host, need), None | Some(MsPlan::MsRefused))
}

/// A host memory budget for a message (`u64::MAX`: no cap).
fn host_text(host: u64) -> String {
    if host == u64::MAX {
        "unlimited host memory".to_string()
    } else {
        format!("{:.2} GiB of host memory", host as f64 / (1u64 << 30) as f64)
    }
}

/// What would make a refused cap work (reported only): the smallest cap the given host memory
/// allows, and the host memory the given cap needs, both asked of the verified `ms_plan`.
fn refusal_hint(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64) -> String {
    const MIB: u64 = 1 << 20;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let all = n.saturating_mul(ne).saturating_mul(eb);
    let host_txt = host_text(host);
    // the smallest cap in whole MiB that this host memory admits: a cap that holds every
    // expert is always admitted (nothing spills), so bisect between the refused cap and that
    // one, keeping only caps the plan admits
    let at = |mib: u64| mib.saturating_mul(MIB);
    let (mut lo, mut hi) = (budget / MIB, all.div_ceil(MIB));
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if plan_kept(n, ne, eb, at(mid), host, need) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let cap = format!(
        "With {host_txt} the smallest cap is {:.2} GiB (--moe-cache-mb {hi}).",
        gib(at(hi))
    );
    // the host memory this cap needs, in whole spilled layers
    let layer = ne.saturating_mul(eb);
    let mem = match (1..=n).find(|&ls| plan_kept(n, ne, eb, budget, ls.saturating_mul(layer), need)) {
        Some(ls) => format!(
            " This cap needs {:.2} GiB of host memory ({ls} spilled layers, --moe-cache-host-mb {}).",
            gib(ls.saturating_mul(layer)),
            ls.saturating_mul(layer).div_ceil(MIB)
        ),
        None => " No host memory makes this cap work: even with every layer spilled, the slots one pass needs and the prefill's staging do not fit it.".to_string(),
    };
    cap + &mem
}

/// The plan of a load: the verified `ms_plan` and the sizes it was made from.
#[derive(Debug, Clone, Copy)]
pub struct SlotPlan {
    pub plan: MsPlan,
    pub n_layers: u64,
    pub n_experts: u64,
    pub e12: u64,
    pub e3: u64,
    pub need: u64,
    pub rows: u64,
}

impl SlotPlan {
    /// The plan for a cap of `budget` bytes on the routed expert tensors, `host` bytes of host
    /// memory for spilled experts, and steps of at most `rows` rows per pass.
    pub fn new(spec: &ModelSpec, budget: u64, host: u64, rows: u64) -> Result<Self, String> {
        Self::sized(spec, expert_bytes(spec), budget, host, rows)
    }

    /// [`Self::new`] for experts kept as two parts of `(e12, e3)` bytes each (BF16 matrices, or
    /// the packed tier's codes).
    pub fn sized(spec: &ModelSpec, (e12, e3): (u64, u64), budget: u64, host: u64, rows: u64) -> Result<Self, String> {
        let (n, ne) = (spec.n_layers, spec.n_experts);
        let need = ms_need(spec.experts_per_tok, rows.max(1))
            .ok_or("moe cache: experts per pass overflow")?;
        let plan = ms_plan(n, ne, e12 + e3, budget, host, need)
            .ok_or("moe cache: the expert sizes overflow")?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if plan == MsPlan::MsRefused {
            return Err(format!(
                "--moe-cache-mb: {:.2} GiB of routed experts cannot be held in {:.2} GiB of HBM with {} for the rest (each spilled layer keeps all {ne} experts in host memory, {:.2} GiB, and at least {} slots, one pass's experts). {}",
                gib(n * ne * (e12 + e3)),
                gib(budget),
                host_text(host),
                gib(ne * (e12 + e3)),
                need.min(ne),
                refusal_hint(n, ne, e12 + e3, budget, host, need)
            ));
        }
        if ms_gate_ids(need).is_none() {
            return Err("moe cache: the gate block of one pass overflows".into());
        }
        // the layout the graphs will allocate, whichever layers spill: within what the plan
        // counts (`ms_alloc_fits_budget`, `ms_alloc_short_in_store`)
        let (sum, short) = slot_totals(plan, n, ne)?;
        if !ms_alloc_ok(sum, short, plan, n, ne) {
            return Err(format!(
                "moe cache: the layers' slots ({sum} slots, {short} spilled layers) are outside the plan {plan:?}"
            ));
        }
        Ok(Self {
            plan,
            n_layers: n,
            n_experts: ne,
            e12,
            e3,
            need,
            rows: rows.max(1),
        })
    }

    /// Layers the host store holds (`ms_spill_layers`): what its offsets are bounded by.
    pub fn store_layers(&self) -> u64 {
        ms_spill_layers(self.plan)
    }

    /// The model-spec form of the plan; `gate_ids` holds one pass's ids, in whole vectors.
    pub fn moe_slots(&self) -> MoeSlots {
        MoeSlots {
            plan: self.plan,
            gate_ids: ms_gate_ids(self.need).expect("checked in SlotPlan::new"),
            rows: self.rows,
            ..MoeSlots::default()
        }
    }

    /// Trunk layers that keep only part of their experts on the card.
    pub fn spilled_layers(&self) -> Vec<usize> {
        let ms = self.moe_slots();
        (0..self.n_layers)
            .filter(|&l| ms.layer_slots(l, self.n_layers, self.n_experts) < self.n_experts)
            .map(|l| l as usize)
            .collect()
    }

    pub fn device_bytes(&self) -> u64 {
        ms_device_bytes(self.n_layers, self.n_experts, self.e12 + self.e3, self.plan).unwrap_or(0)
    }

    pub fn host_bytes(&self) -> u64 {
        ms_host_bytes(self.n_experts, self.e12 + self.e3, self.plan).unwrap_or(0)
    }

    /// Bytes of the gate blocks of every spilled layer (one region, read in one copy).
    pub fn gate_region_bytes(spec: &ModelSpec, n_spilled: usize) -> u64 {
        crate::engine::moe::gate_block_elems(spec) * 4 * n_spilled as u64
    }
}

/// Host memory for the expert store (`need` bytes), asked for at load against what the host has
/// available now. The rule between the two host stores of a model: the expert store is part of
/// the model, the host-RAM prefix store (`--cache-ram`) only saves prefill work, so the prefix
/// store gives way.
// TODO(rusty-bends-overhaul): the expert store takes room from the prefix store, never the reverse.
#[cfg(test)]
pub(crate) fn store_leave(
    cache: Option<&crate::cache_ram::SharedCache>,
    need: u64,
) -> Result<crate::hostmem::Admitted, String> {
    const WHAT: &str = "the MoE expert store";
    match cache {
        Some(c) => c.admit_beside(WHAT, need),
        None => crate::hostmem::HostMemory::read().admit(WHAT, need),
    }
}

/// The slots the graphs allocate for `plan` over every layer `0..n` and the layers that keep
/// fewer than all `ne` experts: what `ms_alloc_ok` checks against the plan's own count. Refuses
/// a spilled layer whose slots are not the plan's one spilled count, which every reader of its
/// slots (the staged prefill recipe, the staging indices, the fills) assumes.
// TODO(rusty-bends-overhaul): slot_totals walks every layer 0..n once, and
// ms_alloc_ok(slot_totals(p)) == !ms_is_refused(p) for every plan (#202 item 4)
fn slot_totals(plan: MsPlan, n: u64, ne: u64) -> Result<(u64, u64), String> {
    let ms = MoeSlots {
        plan,
        ..MoeSlots::default()
    };
    let spill_slots = ms_spill_slots(plan, ne);
    let (mut sum, mut short) = (0u64, 0u64);
    for l in 0..n {
        let s = ms.layer_slots(l, n, ne);
        sum = sum.saturating_add(s);
        short += u64::from(s < ne);
        if s < ne && s != spill_slots {
            return Err(format!(
                "moe cache: layer {l} keeps {s} slots, the plan's spilled layers keep {spill_slots}"
            ));
        }
    }
    Ok((sum, short))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slot_totals_of_every_plan_are_what_the_load_check_accepts() {
        let mut spilled = 0;
        for n in [1u64, 2, 40, 48] {
            for ne in [8u64, 128, 256] {
                let eb = 6u64 << 20;
                for cap_pct in [10u64, 35, 60, 85, 99, 100] {
                    let budget = n * ne * eb / 100 * cap_pct;
                    for need in [1u64, 8, 64] {
                        let Some(plan) = crate::verified::ms_plan(n, ne, eb, budget, u64::MAX, need) else { continue };
                        if plan == MsPlan::MsRefused {
                            continue;
                        }
                        let (sum, short) = slot_totals(plan, n, ne).unwrap();
                        assert!(ms_alloc_ok(sum, short, plan, n, ne), "{plan:?} n={n} ne={ne}: {sum} slots, {short} short");
                        // every layer is visited: the short layers are the spilled ones
                        assert_eq!(short, crate::verified::ms_spill_layers(plan), "{plan:?}");
                        spilled += u64::from(short > 0);
                        // the sum is the plan's own layout, so a slip such as 1..n (which
                        // `ms_alloc_ok`'s upper bound lets through) fails here
                        let ls = crate::verified::ms_spill_layers(plan);
                        assert_eq!(sum, (n - ls) * ne + ls * ms_spill_slots(plan, ne), "{plan:?}");
                    }
                }
            }
        }
        assert!(spilled > 0, "the sweep reaches spilled plans");
    }
}
