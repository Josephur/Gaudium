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

/// How a pass packs its routed rows: how many one expert slot holds and how many slots one list
/// has. Its own choice, not a property of the pass's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotShape {
    rows: u64,
    per_list: u64,
}

impl SlotShape {
    /// Slots of eight rows, as every step of up to 64 rows takes them.
    pub(crate) const SMALL: Self = Self { rows: 8, per_list: 64 };
    /// Slots of 64 rows, for prompt steps above 64 rows.
    pub(crate) const TALL: Self = Self { rows: 64, per_list: 64 };

    /// A shape the grouping programs and the list descriptors serve.
    // TODO(rusty-bends-overhaul): rows <= MAX_COMPACT_ROWS = 64 and a power of two, so firmware
    // never clips a slot below what the grouping program put in it, and a list has the 64 words
    // that one descriptor list of both expert products reads.
    pub(crate) const fn new(rows: u64, per_list: u64) -> Option<Self> {
        if matches!(rows, 8 | 32 | 64) && per_list == 64 { Some(Self { rows, per_list }) } else { None }
    }

    /// The shape a pass of `t` rows takes unless its caller picks one.
    ///
    /// Every slot reads its expert's whole matrix pair, so a pass costs by the slot and not by the
    /// row. A wide prompt tile gives a popular expert far more than eight rows. A product of 64
    /// rows is still one MME tile, and firmware clips it to the slot's own count.
    pub(crate) const fn of_rows(t: u64) -> Self {
        if t > 64 { Self::TALL } else { Self::SMALL }
    }

    /// Rows of one slot.
    pub(crate) const fn rows(self) -> u64 {
        self.rows
    }

    /// Slots of one list.
    pub(crate) const fn per_list(self) -> u64 {
        self.per_list
    }

    /// Slot rows of one list.
    pub(crate) const fn list_rows(self) -> u64 {
        self.rows * self.per_list
    }
}

/// The size of one pass over a step's rows: `rows` rows with `routes` routes each to `experts`
/// experts, collected into lists of `slots`.
///
/// The rows are the pass's own: a step may run its experts over more rows at once than its
/// attention or recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pass {
    pub rows: u64,
    pub routes: u64,
    pub experts: u64,
    pub slots: SlotShape,
}

impl Pass {
    /// Most slots the pass can open: the first slot of each expert in use costs one route, each
    /// further one a full slot of them.
    // TODO(rusty-bends-overhaul): D + floor((N - D)/c) never falls as D grows, so over all route
    // tables its maximum is at D = min(experts, N).
    pub(crate) const fn slots(self) -> u64 {
        let n = self.routes * self.rows;
        let d = if n < self.experts { n } else { self.experts };
        d + (n - d) / self.slots.rows
    }

    /// Whole lists that hold them.
    pub(crate) const fn lists(self) -> u64 {
        self.slots().div_ceil(self.slots.per_list)
    }

    /// Slot rows of all lists.
    pub(crate) const fn pooled_rows(self) -> u64 {
        self.lists() * self.slots.list_rows()
    }

    /// Bytes of the pass's scratch: of every slot's rows the collected input and the output
    /// (`hidden` channels each), the two products of `EW12` and the input of `EW3` (`inter`
    /// channels each), all in BF16 or smaller, and the slot of every route.
    // TODO(rusty-bends-overhaul): the tensors of one pass are disjoint parts of these bytes.
    pub(crate) const fn scratch(self, hidden: u64, inter: u64) -> u64 {
        // (FP8 inputs come with a scale of four bytes a row on each side of the first product)
        self.pooled_rows() * (2 * (2 * hidden + 3 * inter) + 8) + 4 * self.routes * self.rows
    }

    /// Bytes the pass needs of the expert tensor `mw_<field>` of a graph with such tensors, at
    /// 2,048 channels and 512 inside an expert; `None` for one that no program of the pass reads
    /// or writes.
    // TODO(rusty-bends-overhaul): these are all the expert tensors `multi::group` binds, each with
    // exactly the bytes it binds.
    pub(crate) fn view_bytes(self, field: &str, fp8: bool) -> Option<u64> {
        let (lists, list, pooled) = (self.lists(), self.slots.list_rows(), self.pooled_rows());
        Some(match field {
            "pos" => 4 * self.routes * self.rows,
            "scnt" => 4 * self.slots.per_list * lists,
            "yb2" => 4096 * pooled,
            "xg2" if !fp8 => 4096 * pooled,
            // (FP8 experts: one byte an entry, and one scale a slot row on each side)
            "xg8" if fp8 => 2048 * pooled,
            "xs2" | "as2" if fp8 => 4 * pooled,
            _ => {
                let (n, field) = field.strip_prefix('w')?.split_once('_')?;
                if n.parse::<u64>().ok()? >= lists {
                    return None;
                }
                match field {
                    "GU" => list * 2048,
                    "ACT" if !fp8 => list * 1024,
                    "ACT8" if fp8 => list * 512,
                    _ => return None,
                }
            }
        })
    }

    /// Expert tensors of one layer that [`Self::view_bytes`] sizes.
    pub(crate) const fn views(self, fp8: bool) -> u64 {
        (if fp8 { 6 } else { 4 }) + 2 * self.lists()
    }
}

/// The pass over all `t` rows of a step.
pub(crate) fn pass(spec: &ModelSpec, t: u64) -> Pass {
    Pass { rows: t, routes: spec.experts_per_tok, experts: spec.n_experts, slots: SlotShape::of_rows(t) }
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

    fn of(rows: u64, slot_rows: u64) -> Pass {
        Pass { rows, routes: 8, experts: 256, slots: SlotShape::new(slot_rows, 64).unwrap() }
    }

    /// No route table needs more slots than the pass has.
    #[test]
    fn a_pass_holds_every_route_table() {
        // the most uneven table of each number of experts in use: one route each, the rest in one
        for (rows, slot_rows) in [(1, 8), (16, 8), (64, 8), (512, 32), (2048, 32), (128, 64), (512, 64), (2048, 64)] {
            let p = of(rows, slot_rows);
            let n = 8 * rows;
            let worst = (1..=n.min(256)).map(|d| d - 1 + (n - d + 1).div_ceil(slot_rows)).max().unwrap();
            assert!(worst <= p.slots() && p.slots() <= 64 * p.lists(), "{p:?}: {worst}");
        }
    }

    #[test]
    fn only_shapes_with_programs_exist() {
        for (rows, per_list) in [(0, 64), (16, 64), (33, 64), (128, 64), (64, 32), (64, 128)] {
            assert_eq!(SlotShape::new(rows, per_list), None, "{rows} x {per_list}");
        }
        assert_eq!([1, 64, 128, 2048].map(|t| SlotShape::of_rows(t).rows()), [8, 8, 64, 64]);
    }

    /// The scratch holds the tensors of a pass in either precision.
    #[test]
    fn the_scratch_holds_both_precisions() {
        for (slot_rows, lists) in [(32, 6), (64, 5)] {
            let p = of(512, slot_rows);
            let rows = 64 * lists * slot_rows;
            let bf16 = rows * (4096 + 2048 + 1024 + 4096) + 4 * 8 * 512;
            let fp8 = rows * (2048 + 4 + 2048 + 512 + 4 + 4096) + 4 * 8 * 512;
            assert!(p.scratch(2048, 512) >= bf16.max(fp8));
            assert_eq!(p.scratch(2048, 512), bf16 + 8 * rows);
        }
    }
}
