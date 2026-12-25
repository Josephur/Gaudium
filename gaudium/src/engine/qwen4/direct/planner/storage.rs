//! K=0 model storage, independent of the command rings and firmware tables.
//! Reuse the model loader's naming, sentinel expansion and parity convention.
//! HBM locations stay relative until the owner supplies its data allocation.
use super::{DecodePlan, GraphBuilder, Product, Result, Span, CACHE_LINE};
use crate::engine::qwen4::{classify, split_layer, BufKind, Q4Plan};
use g2cf_exec::arena::Arena;
use std::collections::BTreeMap;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct Region {
    offset: u64,
    bytes: u64,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Storage {
    fixed: BTreeMap<String, Region>,
    state: BTreeMap<String, [Region; 2]>,
    /// Aligned HBM bytes, excluding hot weights and command storage.
    pub weights: u64,
    pub kv: u64,
    pub recurrent: u64,
    pub step_io: u64,
    /// Where the state pairs start. The chunk states lie between the K/V and them.
    pairs_at: u64,
    bytes: u64,
}

impl Storage {
    /// Append activations that leave SRAM to the end of the step buffers.
    pub(super) fn add_step_io(&mut self, tensors: BTreeMap<String, u64>) -> Result<()> {
        let bytes = self.fixed(tensors)?;
        self.step_io = self
            .step_io
            .checked_add(bytes)
            .ok_or("step buffer overflow")?;
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Account for the physical slab after packing, including each cache-line tail.
    pub(in super::super) fn report(&self) -> crate::engine::mem_report::MemReport {
        use crate::engine::mem_report::{
            qwen4_ckpt_part, qwen4_kv_part, qwen4_pair_part, qwen4_weight_part, MemReport,
        };
        use crate::verified::HbmCat::*;
        let mut report = MemReport::new();
        for (name, r) in &self.fixed {
            let (cat, part) = if r.offset < self.weights {
                (CatWeights, qwen4_weight_part(name))
            } else if r.offset < self.weights + self.kv {
                (CatKv, qwen4_kv_part(name))
            } else if r.offset < self.bytes - self.step_io {
                (CatCheckpoints, qwen4_ckpt_part(name))
            } else {
                (CatScratch, Some("step-io"))
            };
            report.add_classified(cat, part, name, r.bytes.next_multiple_of(CACHE_LINE));
        }
        for (name, pair) in &self.state {
            for r in pair {
                report.add_classified(
                    CatCheckpoints,
                    qwen4_pair_part(name),
                    name,
                    r.bytes.next_multiple_of(CACHE_LINE),
                );
            }
        }
        report
    }

    pub fn state_pairs(&self) -> usize {
        self.state.len()
    }

    /// Cache all K/V and indexer rows, the chunk states, then the two parities of each
    /// recurrent state. No weights, transient checkpoints or step I/O.
    // TODO(rusty-bends-overhaul): The complete persistent state is one
    // aligned interval from the end of the weights to the last pair.
    pub(in super::super) fn prefix_bytes(&self) -> Result<u64> {
        let mut end = self.pairs_at;
        let kv_end = self.weights.checked_add(self.kv).ok_or("cache size overflow")?;
        if end < kv_end || self.kv == 0 || self.state.is_empty() || !self.weights.is_multiple_of(CACHE_LINE) {
            return Err("missing Direct prefix state".into());
        }
        for pair in self.state.values() {
            for region in pair {
                if region.offset != end || region.bytes == 0 {
                    return Err("noncontiguous Direct prefix state".into());
                }
                end = end
                    .checked_add(region.bytes)
                    .and_then(|x| x.checked_next_multiple_of(CACHE_LINE))
                    .ok_or("Direct state pair overflow")?;
            }
        }
        if end
            > self
                .bytes
                .checked_sub(self.step_io)
                .ok_or("invalid Direct cache limit")?
            || !end.is_multiple_of(CACHE_LINE)
        {
            return Err("Direct prefix extends into scratch".into());
        }
        Ok(end - self.weights)
    }

    /// Physical HBM weights only. Consumed halves and hot parameters have no allocation here.
    pub(in super::super) fn weight_names(&self) -> impl Iterator<Item = &str> {
        self.fixed
            .iter()
            .filter_map(|(name, r)| (r.offset < self.weights).then_some(name.as_str()))
    }

    /// Physical HBM weights with their unaligned byte sizes.
    pub(in super::super) fn weight_entries(&self) -> impl Iterator<Item = (&str, u64)> {
        self.fixed
            .iter()
            .filter_map(|(name, r)| (r.offset < self.weights).then_some((name.as_str(), r.bytes)))
    }

    // TODO(rusty-bends-overhaul): All model allocations have a unique nonempty, cache-line aligned interval.
    fn reserve(&mut self, bytes: u64) -> Result<Region> {
        if bytes == 0 {
            return Err("empty model buffer".into());
        }
        let offset = self.bytes;
        self.bytes = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("model storage overflow")?;
        Ok(Region { offset, bytes })
    }

    fn fixed(&mut self, tensors: BTreeMap<String, u64>) -> Result<u64> {
        let start = self.bytes;
        for (name, bytes) in tensors {
            let r = self.reserve(bytes)?;
            if self.fixed.insert(name.clone(), r).is_some() {
                return Err(format!("duplicate model buffer {name}"));
            }
        }
        Ok(self.bytes - start)
    }

    pub(super) fn build(g: &GraphBuilder, plan: &DecodePlan) -> Result<Self> {
        let mut src = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        src.add_model_graph(g);
        // A resident row is the sole backing for that tensor during decode.
        for (name, bank) in &plan.hot {
            if src.weights.remove(name) != Some(bank.bytes()) {
                return Err(format!("ambiguous SRAM weight {name}"));
            }
        }
        for name in ["L1_ple_emb", "logits"] {
            if src.scratch.remove(name) != Some(plan.activations[name].span.bytes()) {
                return Err(format!("incorrect persistent SRAM row {name}"));
            }
        }
        // Two packed N halves have one transposed destination. The second
        // checkpoint matrix has no independent direct-access view afterwards.
        for tile in &plan.tiles {
            if let Some((_, second)) = &tile.second {
                let b = src.weights.remove(second).ok_or("missing paired weight")?;
                let a = src
                    .weights
                    .get_mut(&tile.weight)
                    .ok_or("missing first weight")?;
                if *a != b || b.checked_mul(2) != Some(tile.bank_bytes) || tile.column != 0 {
                    return Err(format!("invalid combined bank {}", tile.weight));
                }
                *a = tile.bank_bytes;
            }
        }
        for t in &plan.tiles {
            let n = plan
                .hot
                .get(&t.weight)
                .map(|s| s.bytes())
                .or_else(|| src.weights.get(&t.weight).copied());
            if n != Some(t.bank_bytes) {
                return Err(format!("incomplete matrix bank {}", t.weight));
            }
        }

        let mut out = Self::default();
        out.weights = out.fixed(src.weights)?;
        out.kv = out.fixed(src.kv)?;
        let start = out.bytes;
        out.fixed(src.states)?;
        out.pairs_at = out.bytes;
        for (name, bytes) in src.pairs {
            let pair = [out.reserve(bytes)?, out.reserve(bytes)?];
            out.state.insert(name, pair);
        }
        out.fixed(src.ckpts)?;
        out.recurrent = out.bytes - start;
        out.step_io = out.fixed(src.scratch)?;
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            if let BufKind::Pair { pair, .. } = classify(&name) {
                if out.state.get(&pair).map(|p| p[0].bytes) != Some(bytes) {
                    return Err(format!("asymmetric recurrent state {name}"));
                }
            }
        }
        Ok(out)
    }
}

/// Addresses of the model data for a single owner. The caller retains the
/// allocations until all dependent work completes. No submission is implied.
pub struct Bindings<'a> {
    pub(super) plan: &'a DecodePlan,
    data: Span,
}

impl DecodePlan {
    // TODO(rusty-bends-overhaul): The whole model fits in the owner's HBM slab, without crossing apertures.
    pub fn bind_storage(&self, hbm: Span) -> Result<Bindings<'_>> {
        Arena::hbm(hbm.address(), hbm.bytes()).map_err(|e| e.to_string())?;
        if !hbm.address().is_multiple_of(CACHE_LINE) {
            return Err("unaligned model storage".into());
        }
        let data = hbm
            .subspan(0, self.storage.bytes)
            .map_err(|e| e.to_string())?;
        Ok(Bindings { plan: self, data })
    }
}

impl Bindings<'_> {
    /// Resolve physical tensor names, including fused B banks by their first
    /// name. Firmware controls, sentinel aliases and consumed halves are absent.
    // TODO(rusty-bends-overhaul): Swapping parity exchanges each complete state pair exactly once and leaves KV fixed.
    pub fn tensor(&self, name: &str, parity: bool) -> Result<Span> {
        let p = self.plan;
        if let Some(a) = p.activations.get(name) {
            return Ok(a.span);
        }
        if let Some(&s) = p.hot.get(name) {
            return Ok(s);
        }
        let region = if let Some(r) = p.storage.fixed.get(name) {
            r
        } else if let BufKind::Pair { pair, side } = classify(name) {
            let slots = p
                .storage
                .state
                .get(&pair)
                .ok_or_else(|| format!("unknown pair {pair}"))?;
            &slots[usize::from(crate::verified::q4_pair_slot(side == 1, parity))]
        } else {
            return Err(format!("unknown direct tensor {name}"));
        };
        self.data
            .subspan(region.offset, region.bytes)
            .map_err(|e| e.to_string())
    }

    /// Rehearse all supported MME bindings in plan order using one immutable
    /// route snapshot per layer. The live dispatcher still needs producer waits.
    // TODO(rusty-bends-overhaul): W12 and W3 consume the same checked layer and slot with their own expert strides.
    pub fn matrices(&self, routes: &[[u32; 8]; 40]) -> Result<Vec<Product>> {
        self.plan
            .tiles
            .iter()
            .map(|tile| {
                let route = if tile.routed_slot.is_some() {
                    let (l, _) = split_layer(&tile.weight).ok_or("invalid routed bank name")?;
                    Some(routes.get(l).ok_or("missing route layer")?)
                } else {
                    None
                };
                tile.bind(self.tensor(&tile.weight, false)?, route)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_disjoint_and_overflow_does_not_advance_the_cursor() {
        let mut s = Storage::default();
        assert!(s.reserve(0).is_err());
        assert!(s.reserve(u64::MAX).is_err());
        assert_eq!(s.reserve(1).unwrap().offset, 0);
        assert!(s.reserve(u64::MAX).is_err());
        assert_eq!(s.reserve(129).unwrap().offset, CACHE_LINE);
        assert_eq!(s.bytes(), 3 * CACHE_LINE);
    }
}
