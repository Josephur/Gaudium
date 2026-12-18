//! Shared weights, recurrent state in step parity, per-width dense views
//! and private post-product scale tables. All programs are synchronous.
use super::cast_shape;
use super::{Error, Result};
use crate::synapse::graph::{GraphBuilder, TensorView};
use g2cf_exec::arena::{Span, CACHE_LINE};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Life {
    Weight,
    State,
    Work,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Feed {
    Plain,
    Cast { scale: String, lanes: u32 },
    Channel { input: String, columns: String },
}
#[derive(Clone, Debug)]
pub(super) struct Field {
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Default)]
pub(super) struct Layout {
    pub(super) split_k0: bool,
    pub(super) constants: BTreeMap<String, Feed>,
    pub(super) fields: BTreeMap<String, Field>,
    pub(super) weight_bytes: u64,
    pub(super) kv_bytes: u64,
    pub(super) state_end: u64,
    pub(super) bytes: u64,
}
#[derive(Default)]
struct Declare {
    layout: Layout,
    sizes: BTreeMap<String, (Life, u64)>,
}
fn parity(name: &str, t: u32) -> Option<(&str, bool)> {
    if !name.starts_with('L') {
        return None;
    }
    let (layer, key) = name.split_once('_')?;
    let enc = match key {
        "S_in" => ("s", false),
        "S_base" | "S_out" => ("s", true),
        "cs_in" => ("cs", false),
        "cs_out" if t == 1 => ("cs", true),
        "cs_ckpt" if t > 1 => ("cs", true),
        "rpk_in" => ("rpk", false),
        "rpd_in" => ("rpd", false),
        "rpg_in" => ("rpg", false),
        "rpk_out" => ("rpk", true),
        "rpd_out" => ("rpd", true),
        "rpg_out" => ("rpg", true),
        _ => return None,
    };
    if layer[1..].parse::<usize>().ok()? >= 64 {
        return None;
    }
    Some(enc)
}
fn slot(name: &str, t: u32, odd: bool) -> Option<String> {
    let (state, flip) = parity(name, t)?;
    Some(format!(
        "#{}.{}.{}",
        name.split_once('_')?.0,
        state,
        u8::from(flip ^ odd)
    ))
}
fn launch_input(name: &str) -> bool {
    matches!(
        name,
        "ids" | "cursor" | "a_in" | "sp_rp_first" | "sp_depth" | "sp_parent" | "zero_slot"
    )
}
pub(super) fn kv(name: &str) -> bool {
    ["_kcache", "_vcache", "_kblk", "_vblk"]
        .iter()
        .any(|k| name.ends_with(k))
}

impl Declare {
    fn field(&mut self, name: &str, life: Life, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Err("empty Direct slot".into());
        }
        let (old, cap) = self.sizes.entry(name.to_string()).or_insert((life, bytes));
        if *old != life || (life == Life::Weight && *cap != bytes) {
            return Err(
                format!("inconsistent binding for {name} {old:?} {cap} / {life:?} {bytes}").into(),
            );
        }
        *cap = (*cap).max(bytes);
        Ok(())
    }
    fn constant(&mut self, name: &str, bytes: u64, feed: Feed) -> Result<()> {
        self.field(name, Life::Weight, bytes)?;
        if self
            .layout
            .constants
            .insert(name.to_string(), feed.clone())
            .is_some_and(|old| old != feed)
        {
            return Err(format!("different scale sources for {name}").into());
        }
        Ok(())
    }
    fn inspect(&mut self, t: u32, g: &GraphBuilder) -> Result<()> {
        let nodes = g.node_io_views();
        let written: BTreeSet<_> = nodes
            .iter()
            .flat_map(|n| n.outputs.iter().map(|v| v.id))
            .collect();
        let mut seen = BTreeSet::new();
        let mut names = BTreeSet::new();
        for n in &nodes {
            for v in n.inputs.iter().chain(&n.outputs) {
                if !seen.insert(v.id) {
                    continue;
                }
                if !names.insert(v.name) {
                    return Err(format!("repeated slot name {}", v.name).into());
                }
                if let Some(k) = slot(v.name, t, false) {
                    self.field(&k, Life::State, v.bytes)?;
                    self.field(&slot(v.name, t, true).unwrap(), Life::State, v.bytes)?;
                } else if !written.contains(&v.id) && !launch_input(v.name) {
                    if !v.persistent {
                        return Err(format!("unexpected external {}", v.name).into());
                    }
                    self.constant(v.name, v.bytes, Feed::Plain)?;
                } else if kv(v.name) {
                    self.field(v.name, Life::State, v.bytes)?;
                } else {
                    self.field(v.name, Life::Work, v.bytes)?;
                }
            }
            if n.guid == "fp8_gemm_bf16" {
                let ([_, w, a, b], [v]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
                    return Err("FP8 signature".into());
                };
                let [channels, _] = *v.dims else {
                    return Err("bad product shape".into());
                };
                if b.dims != [channels] || a.dims != [1] {
                    return Err("misaligned per-channel table".into());
                }
                self.field(&format!("#raw.{}", v.name), Life::Work, v.bytes)?;
                self.constant(
                    &format!("#table.{}", w.name),
                    channels * 2,
                    Feed::Channel {
                        input: a.name.into(),
                        columns: b.name.into(),
                    },
                )?;
            }
            if n.guid == "convert_to_fp8_bf16" {
                let ([x, cs], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
                    return Err("conversion signature".into());
                };
                let [k, r] = *x.dims else {
                    return Err("conversion extent".into());
                };
                if cs.dims != [1] || x.dims != y.dims {
                    return Err("bad cast input".into());
                }
                let c = cast_shape(r.try_into()?, k.try_into()?)?;
                self.constant(
                    &format!("#cast.{}", cs.name),
                    2 * u64::from(c.lanes),
                    Feed::Cast {
                        scale: cs.name.into(),
                        lanes: c.lanes,
                    },
                )?;
            }
        }
        Ok(())
    }
}

// TODO(rusty-bends-overhaul): scratch allocations are disjoint across
// activations of one graph. Views from other widths are dead until drain.
// S and convolution rows swap on completed steps, never on token position.
impl Layout {
    pub(super) fn build(graphs: &[(u32, GraphBuilder)]) -> Result<Self> {
        let mut d = Declare::default();
        for (t, g) in graphs {
            d.inspect(*t, g)?;
        }
        let mut a = d.layout;
        for group in [Life::Weight, Life::State, Life::Work] {
            for (name, &(kind, bytes)) in &d.sizes {
                if kind != group {
                    continue;
                }
                if group == Life::State && kv(name) {
                    a.kv_bytes = a.kv_bytes.checked_add(bytes).ok_or("KV overflow")?;
                }
                a.fields.insert(
                    name.clone(),
                    Field {
                        offset: a.bytes,
                        bytes,
                    },
                );
                a.bytes = a
                    .bytes
                    .checked_add(bytes)
                    .and_then(|b| b.checked_next_multiple_of(CACHE_LINE))
                    .ok_or("address overflow")?;
            }
            match group {
                Life::Weight => a.weight_bytes = a.bytes,
                Life::State => a.state_end = a.bytes,
                Life::Work => {}
            }
        }
        a.bytes = a
            .bytes
            .checked_next_multiple_of(4096)
            .ok_or("layout overflow")?;
        if a.bytes > 92 << 30
            || a.weight_bytes == 0
            || a.state_end <= a.weight_bytes
            || a.state_end >= a.bytes
        {
            return Err("infeasible Qwen3 memory plan".into());
        }
        Ok(a)
    }
    pub(super) fn bind(&self, slab: Span, t: u32, odd: bool) -> Result<Views<'_>> {
        if slab.bytes() < self.bytes
            || !slab.address().is_multiple_of(CACHE_LINE)
            || !matches!(t, 1 | 8 | 16)
        {
            return Err("invalid Qwen3 arena or step width".into());
        }
        Ok(Views {
            layout: self,
            slab,
            t,
            odd,
        })
    }
}
#[derive(Clone, Copy)]
pub(super) struct Views<'a> {
    pub layout: &'a Layout,
    pub slab: Span,
    pub t: u32,
    pub odd: bool,
}
impl Views<'_> {
    pub(super) fn resolve(self, name: &str) -> Result<Span> {
        let n = slot(name, self.t, self.odd);
        let f = self
            .layout
            .fields
            .get(n.as_deref().unwrap_or(name))
            .ok_or_else(|| Error::from(format!("absent field {name}")))?;
        let whole = self.slab.subspan(f.offset, f.bytes)?;
        // TODO(rusty-bends-overhaul): Alternate only the 64 named K=0
        // activations. All producers, consumers and taps resolve the same
        // row of the existing T16 scratch. Never move state or weights.
        if self.layout.split_k0 && self.t == 1 &&
            name.strip_prefix('L').and_then(|s| s.strip_suffix("_out"))
                .and_then(|s| s.parse::<usize>().ok()).is_some_and(|i| i < 64)
        {
            let row = u64::from(crate::nic::layout::OBS_STRIDE);
            if f.offset < self.layout.state_end || f.bytes != row * 16 {
                return Err(format!("invalid split Direct activation {name}").into());
            }
            return Ok(whole.subspan(u64::from(self.odd) * row, row)?);
        }
        Ok(whole)
    }
    pub(super) fn part(self, name: &str, n: u64) -> Result<Span> {
        self.resolve(name)?
            .subspan(0, n)
            .map_err(|e| format!("view {name}, {n} bytes: {e}").into())
    }
    pub(super) fn tensor(self, v: &TensorView<'_>) -> Result<Span> {
        self.part(v.name, v.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recurrent_rows_use_step_parity() {
        for a in [false, true] {
            assert_eq!(slot("L0_S_out", 1, a), slot("L0_S_in", 8, !a));
            assert_eq!(slot("L0_cs_out", 1, a), slot("L0_cs_in", 16, !a));
            for t in [8, 16] {
                let next = 24 - t;
                for (w, r) in [
                    ("S_base", "S_in"),
                    ("cs_ckpt", "cs_in"),
                    ("rpk_out", "rpk_in"),
                    ("rpd_out", "rpd_in"),
                    ("rpg_out", "rpg_in"),
                ] {
                    let y = slot(&format!("L42_{w}"), t, a).unwrap();
                    assert_eq!(Some(y.clone()), slot(&format!("L42_{r}"), next, !a));
                    assert_ne!(Some(y), slot(&format!("L42_{r}"), next, a));
                }
                assert!(slot("L0_cs_out", t, a).is_none());
            }
        }
    }
}
