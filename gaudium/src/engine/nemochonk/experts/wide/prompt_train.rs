//! Expert programs that only read a prompt, chained without a stop between their parts.
//!
//! Prompt-only Compact trains. Reuse the two weight slots and the activation,
//! never a Compact destination or its route slice inside the same program.
use super::{
    pieces::{SubProg, TrainOp},
    MoeExecClass, WideMoeSchedule, WidePlan,
};
use crate::engine::nemochonk::experts::{
    direct_kernels::KernelLauncher, moe::MoeBlockConfig, weights::MoeWeightSpans,
};
use g2cf_exec::packets::dag::Node;

// Room for the plain descriptors on either side of a complete prompt train.
// The route allocator shares the cleared margins by the routed word count.
pub(super) const PLAIN_MARGIN: u32 = 4096;

impl WidePlan {
    pub(super) fn whole_prompt(&self) -> bool {
        matches!(self.rows, 2048 | 4096) && self.chain_width() == self.n_waves && self.n_waves > 1
    }

    pub(super) fn chain_width(&self) -> u32 {
        if self.rows >= 512
            && self.layout_mode == 1
            && !self.bank_in_sram
            && self.bank_count == 2
            && self.p_w1 == self.p_w2
            && self.p_w1 <= 2
        {
            // Keep the shorter tiles on their original scratch budgets. The
            // two extended tiles need 26 and 36 private H destinations.
            // TODO(rusty-bends-overhaul): reserve a distinct H slice per chained wave and let the SDK bound each completion window.
            let limit = if self.rows == 4096 { 36 } else { (self.rows / 64).min(32) };
            self.n_waves.min(limit)
        } else {
            1
        }
    }
}

impl WideMoeSchedule {
    pub(crate) fn whole_chain(&self) -> bool {
        matches!(self.subprogs.as_slice(), [SubProg::Chain { .. }])
    }

    // TODO(rusty-bends-overhaul): only stock descriptors inside the reserved zero margins may surround the contiguous Compact slots.
    pub(crate) fn check_margins(&self, nodes: &[Node]) -> Result<(), String> {
        use g2cf_exec::packets::dag::Operation;
        if !self.whole_chain() { return Ok(()); }
        let mut counts = [0u32; 2];
        let mut routed = 0u32;
        for node in nodes {
            let wd = match &node.op {
                Operation::CompactMme(t) => {
                    if counts[1] != 0 { return Err("stock product inside prompt train".into()); }
                    routed = routed.checked_add(t.slots()).ok_or("prompt slot overflow")?;
                    continue;
                }
                Operation::Gemm(g) => g.tile_count(),
                Operation::Fp32(g) => g.tile_count(),
                Operation::Tpc(_) => continue,
                _ => return Err("unsupported complete prompt operation".into()),
            };
            let n = &mut counts[usize::from(routed > 0)];
            *n = n.checked_add(wd).filter(|&x| x <= PLAIN_MARGIN).ok_or("prompt route margin")?;
        }
        if routed != self.plan.total_route_words() || nodes.len() > 3950 {
            return Err("invalid complete prompt chain".into());
        }
        Ok(())
    }

    pub(crate) fn plain_prompt(&self, idx: usize) -> bool {
        matches!(
            self.subprogs.get(idx),
            Some(
                SubProg::Mode1Pre
                    | SubProg::Mode1PostAll
                    | SubProg::Mode1PostRouted
                    | SubProg::Mode1PostShared1
                    | SubProg::Mode1PostShared2
            )
        ) && self.exec_class == MoeExecClass::Reading
            && self.plan.layout_mode == 1
    }

    // TODO(rusty-bends-overhaul): a chain partitions the same interleaved route words into complete waves, leaving writing and V2 untouched.
    pub(crate) fn chain_reading(mut self) -> Result<Self, String> {
        let p = self.plan;
        if self.is_v2() || self.exec_class != MoeExecClass::Reading || p.chain_width() == 1 {
            return Ok(self);
        }
        let act = self.scratch_layout.act_buf.bind(self.scratch)?;
        let reuse = [self.banks[0], self.banks[1], act];
        let whole = p.whole_prompt() && self.live.is_none()
            && self.scratch_layout.shared_precision == crate::engine::nemochonk::experts::weights::DensePrecision::Bf16;
        let mut programs = vec![];
        if !whole { programs.push(SubProg::Mode1Pre); }
        for first in (0..p.n_waves).step_by(p.chain_width() as usize) {
            programs.push(SubProg::Chain {
                first,
                end: (first + p.chain_width()).min(p.n_waves),
                reuse,
            });
        }
        if !whole { programs.push(SubProg::Mode1PostAll); }
        self.subprogs = programs;
        Ok(self)
    }

    // TODO(rusty-bends-overhaul): each W1 writes a distinct slice. A weight rewrite follows its last reader and each ReLU follows all preceding W2 readers.
    pub(super) fn emit_chain(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        first: u32,
        end: u32,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let p = self.plan;
        if first >= end || end > p.n_waves || end - first > p.chain_width() {
            return Err("invalid expert chain".into());
        }
        let mut current = self.clone();
        // A complete chain follows the gather, which covers the route writer and all projection rows.
        let mut readers = [nodes.len().checked_sub(1); 2];
        let mut last = None;
        for wave in first..end {
            for (slice, slot) in self
                .scratch_layout
                .h_bufs
                .iter()
                .zip(&mut current.scratch_layout.h_bufs)
            {
                if let Some(mut s) = *slice {
                    s.offset += u64::from(wave - first) * s.bytes;
                    *slot = Some(s);
                }
            }
            let mut relu = None;
            for is_w2 in [false, true] {
                let mut done = vec![];
                for piece in 0..p.p_w1 {
                    let serial = (2 * wave + u32::from(is_w2)) * p.p_w1 + piece;
                    let bank = (serial % 2) as usize;
                    let op = TrainOp {
                        is_w2,
                        wave,
                        piece,
                        route_word_off: serial * p.s_wave,
                    };
                    let mme = current.emit_train_op(
                        launcher,
                        cfg,
                        w,
                        op,
                        self.banks[bank],
                        readers[bank].as_slice(),
                        relu.as_slice(),
                        last,
                        nodes,
                    )?;
                    last = Some(mme);
                    readers[bank] = last;
                    done.push(mme);
                }
                if !is_w2 {
                    relu = Some(current.emit_relu(launcher, cfg, &done, nodes)?);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn verify_chain(
    sched: &WideMoeSchedule,
    nodes: impl Fn(&WideMoeSchedule, usize) -> Vec<Node>,
    checked: impl Fn(&[Node], &[g2cf_exec::arena::Span]) -> bool,
) {
    use g2cf_exec::packets::dag::Operation;
    let collect = |s: &WideMoeSchedule| {
        let mut products = vec![];
        for pi in 0..s.program_count() {
            let graph = nodes(s, pi);
            for n in &graph {
                if let Operation::CompactMme(g) = &n.op {
                    // Intermediate H moves, all other matrix views stay fixed.
                    let h = s.scratch_layout.h_bufs.iter().flatten().any(|h| {
                        g.c().address() >= s.scratch.address() + h.offset
                            && g.c().address()
                                < s.scratch.address()
                                    + h.offset
                                    + h.bytes * u64::from(s.plan.chain_width())
                    });
                    products.push((
                        g.k(),
                        g.n(),
                        g.rows(),
                        g.slots(),
                        g.count(),
                        g.stride_bytes(),
                        g.a(),
                        g.b(),
                        g.c().bytes(),
                        (!h).then_some(g.c()),
                        g.routes(),
                    ));
                }
            }
        }
        products
    };
    let chain = sched.clone().chain_reading().unwrap();
    assert_eq!(chain.whole_chain(), matches!(sched.plan.rows, 2048 | 4096));
    assert!(chain.program_count() < sched.program_count());
    assert_eq!(collect(sched), collect(&chain));
    if chain.whole_chain() {
        let graph = nodes(&chain, 0);
        assert!(checked(&graph, chain.reuse_spans(0)));
        assert!(chain.check_margins(&graph).is_ok());
        let mut broken = graph;
        let first = broken.iter().position(|n| matches!(n.op, Operation::CompactMme(_))).unwrap();
        broken.remove(first);
        assert!(chain.check_margins(&broken).is_err());
    }
    for pi in 1..chain.program_count() - 1 {
        let graph = nodes(&chain, pi);
        let reuse = chain.reuse_spans(pi);
        assert!(checked(&graph, reuse));
        if matches!(chain.subprogs[pi], SubProg::Chain { first, end, .. } if end - first == 1) {
            continue;
        }
        assert!(!checked(&graph, &[]));
        let mut broken = graph;
        // The unpack immediately before the third product rewrites bank zero.
        let write = broken
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.op, Operation::CompactMme(_)))
            .nth(2)
            .unwrap()
            .1
            .after[0];
        assert_eq!(broken[write].after.len(), 1);
        broken[write].after.clear();
        assert!(!checked(&broken, reuse));
    }
}
