//! The routed experts of a Direct program: one node of the step graph, and the sizes of the pass
//! it stands for. The node names what the pass reads and writes (rows, routes, banks, result) and
//! one scratch tensor, so a model's layout gives the pass its memory without knowing what is in
//! it. A model's lowering turns the node into programs.
use crate::model_spec::ModelSpec;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};

/// The node. Inputs: the rows, the route ids and weights, the shared expert's output, the banks
/// `EW12` and `EW3` and, for FP8 banks, the scales of each. Outputs: the sum, and the scratch.
pub(crate) const NODE: &str = "direct_moe_experts";

/// Slots of one list of the expert products.
const LIST: u64 = 64;

/// The size of one pass over a step's rows: `rows` rows with `routes` routes each to `experts`
/// experts, collected into slots of `slot_rows` rows of one expert, `LIST` slots to a list.
///
/// The rows are the pass's own: a step may run its experts over more rows at once than its
/// attention or recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pass {
    pub rows: u64,
    pub routes: u64,
    pub experts: u64,
    pub slot_rows: u64,
}

impl Pass {
    /// Most slots the pass can open: the first slot of each expert in use costs one route, each
    /// further one a full slot of them.
    // TODO(rusty-bends-overhaul): D + floor((N - D)/c) never falls as D grows, so over all route
    // tables its maximum is at D = min(experts, N).
    pub(crate) const fn slots(self) -> u64 {
        let n = self.routes * self.rows;
        let d = if n < self.experts { n } else { self.experts };
        d + (n - d) / self.slot_rows
    }

    /// Whole lists that hold them.
    pub(crate) const fn lists(self) -> u64 {
        self.slots().div_ceil(LIST)
    }

    /// Bytes of the pass's scratch: of every slot's rows the collected input and the output
    /// (`hidden` channels each), the two products of `EW12` and the input of `EW3` (`inter`
    /// channels each), all in BF16 or smaller, and the slot of every route.
    // TODO(rusty-bends-overhaul): the tensors of one pass are disjoint parts of these bytes.
    pub(crate) const fn scratch(self, hidden: u64, inter: u64) -> u64 {
        let rows = LIST * self.lists() * self.slot_rows;
        // (FP8 inputs come with a scale of four bytes a row on each side of the first product)
        rows * (2 * (2 * hidden + 3 * inter) + 8) + 4 * self.routes * self.rows
    }
}

/// The pass over all `t` rows of a step.
pub(crate) fn pass(spec: &ModelSpec, t: u64) -> Pass {
    Pass { rows: t, routes: spec.experts_per_tok, experts: spec.n_experts, slot_rows: crate::engine::mme_moe::grouped_slot_rows(t) }
}

/// Appends the experts' node over `h2` with the routes `rid`, `rw`, adding the shared expert `mo`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append(gb: &mut GraphBuilder, spec: &ModelSpec, h2: TensorId, rid: TensorId, rw: TensorId, mo: TensorId, wpfx: &str, lpfx: &str, t: u64) -> TensorId {
    let (hidden, inter, experts) = (spec.hidden, spec.moe_intermediate, spec.n_experts);
    let fp8 = spec.has_fp8_moe();
    let element = if fp8 { SynDataType::Fp8_143 } else { SynDataType::Bf16 };
    let mut inputs = vec![h2, rid, rw, mo];
    inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}EW12"), element, &[hidden, 2 * inter, experts]));
    inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}EW3"), element, &[inter, hidden, experts]));
    if fp8 {
        for (name, n) in [("EW12_scale", 2 * inter), ("EW3_scale", hidden)] {
            inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}{name}"), SynDataType::Float, &[n, experts]));
        }
    }
    let sum = gb.add_persistent_tensor(format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hidden, t]);
    let words = pass(spec, t).scratch(hidden, inter).div_ceil(4);
    let scratch = gb.add_persistent_tensor(format!("{lpfx}experts"), SynDataType::Int32, &[words]);
    gb.add_node(NODE, format!("{lpfx}experts"), &inputs, &[sum, scratch], &[]);
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slots and lists are those the grouping programs are built for, and no route table
    /// needs more.
    #[test]
    fn a_pass_holds_every_route_table() {
        use crate::engine::mme_moe::{grouped_lists, grouped_slot_rows, grouped_slots};
        for t in [16, 64, 128, 256, 512, 1024, 2048] {
            let p = Pass { rows: t, routes: 8, experts: 256, slot_rows: grouped_slot_rows(t) };
            assert_eq!((p.slots(), p.lists()), (grouped_slots(t), grouped_lists(t)), "{t} rows");
        }
        // the most uneven table of each number of experts in use: one route each, the rest in one
        for (rows, slot_rows) in [(1, 8), (16, 8), (512, 32), (2048, 32), (2048, 64)] {
            let p = Pass { rows, routes: 8, experts: 256, slot_rows };
            let n = 8 * rows;
            let worst = (1..=n.min(256)).map(|d| d - 1 + (n - d + 1).div_ceil(slot_rows)).max().unwrap();
            assert!(worst <= p.slots() && p.slots() <= LIST * p.lists(), "{p:?}: {worst}");
        }
    }

    /// The scratch holds the tensors of a pass in either precision.
    #[test]
    fn the_scratch_holds_both_precisions() {
        let p = Pass { rows: 512, routes: 8, experts: 256, slot_rows: 32 };
        let rows = 64 * 6 * 32;
        let bf16 = rows * (4096 + 2048 + 1024 + 4096) + 4 * 8 * 512;
        let fp8 = rows * (2048 + 4 + 2048 + 512 + 4 + 4096) + 4 * 8 * 512;
        assert!(p.scratch(2048, 512) >= bf16.max(fp8));
        assert_eq!(p.scratch(2048, 512), bf16 + 8 * rows);
    }
}
