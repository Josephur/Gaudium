//! Shared weights, recurrent state in step parity, per-width dense views
//! and private post-product scale tables. All programs are synchronous.
use crate::engine::{direct_fp8, direct_pages::joint::{Attend, Numbers}, insight::direct::Blocks};
use super::geometry::Geometry;
use super::{Error, Result};
use crate::graph::{GraphBuilder, TensorView};
use g2cf_exec::arena::{Span, CACHE_LINE};
use std::collections::{BTreeMap, BTreeSet};

/// The most layers a name can carry; a model's own are in its [`Geometry`].
const LAYERS: usize = 64;
pub(super) const SECTION_LAYERS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Life {
    Weight,
    State,
    Work,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Feed {
    Plain,
    Derived(direct_fp8::Derived),
}
#[derive(Clone, Debug)]
pub(super) struct Field {
    pub offset: u64,
    pub bytes: u64,
}

/// The `count` matrices of `k` by `n` values of one routed product, each value of `code` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpertBank {
    pub k: usize,
    pub n: usize,
    pub count: usize,
    pub code: usize,
}

/// The numbers a load asks its K/V caches to hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Caches {
    /// Those that go with the weights: BF16 keys, and FP8 values with FP8 weights.
    #[default]
    Usual,
    /// BF16 keys and values with any weights (`--kv-cache bf16`).
    Bf16,
    /// FP8 keys and values (`--kv-cache fp8`).
    Fp8,
}
impl From<bool> for Caches {
    fn from(fp8: bool) -> Self {
        if fp8 { Self::Fp8 } else { Self::Usual }
    }
}
impl From<&crate::model_spec::ModelSpec> for Caches {
    fn from(m: &crate::model_spec::ModelSpec) -> Self {
        match (m.kv_dtype, m.bf16_values) {
            (crate::decisions::KvDtype::KvFp8, _) => Self::Fp8,
            (_, true) => Self::Bf16,
            _ => Self::Usual,
        }
    }
}

#[derive(Default)]
pub(super) struct Layout {
    pub(super) split_k0: bool,
    pool: BTreeMap<String, String>,
    // Aliases into the physical step workspace, live only during prefill.
    prompt: BTreeMap<String, Field>,
    pub(super) constants: BTreeMap<String, Feed>,
    pub(super) fields: BTreeMap<String, Field>,
    pub(super) weight_bytes: u64,
    pub(super) pinned_kv: u64,
    pub(super) kv_bytes: u64,
    pub(super) state_end: u64,
    pub(super) bytes: u64,
    // Widest prompt tile of any lowered graph, 0 without prompt graphs.
    pub(super) prompt_rows: u32,
    /// Rows of the widest step of a reply, 0 without one.
    pub(super) step_rows: u32,
    // A DFusion seed verifier: target programs only, no drafter storage.
    pub(super) seed: bool,
    // The context served on these programs (0: all they reach), see `plan_ctx`.
    served: u64,
    /// The positions the programs reach (their RoPE tables): 4,096, or the long programs'.
    program: u64,
    /// The target's K/V caches hold FP8 (long layouts only), see [`Self::kv8`].
    kv8: bool,
    /// The V caches hold BF16 with any weights ([`Caches::Bf16`]).
    bf16_values: bool,
    /// The dense weights are FP8.
    pub(super) fp8: bool,
    /// The BF16 weights their products read transposed, as `(k, n)` (`product::keeps_rows`).
    pub(super) kn: BTreeMap<String, (u32, u32)>,
    /// The banks of the routed experts, which their products read transposed.
    pub(super) banks: BTreeMap<String, ExpertBank>,
    /// The model's own sizes.
    pub(super) geom: Geometry,
    /// The attention layer whose queries the context radar reads, if it runs.
    pub(super) watch: Option<usize>,
    /// The command pages of its programs, where none were measured (`commands::measured`).
    pub(super) bill: Option<super::step::Bill>,
    /// Optional activation steering target layer (`None` when `--steer` is off: zero extra HBM).
    pub(super) steer_layer: Option<usize>,
}
#[derive(Default)]
struct Declare {
    // Every prompt width must use the same mapping for a given name.
    // None records an unpooled value, distinct from a name not yet seen.
    placement: BTreeMap<String, Option<String>>,
    layout: Layout,
    sizes: BTreeMap<String, (Life, u64)>,
}
fn parity(name: &str, t: u32) -> Option<(&str, bool)> {
    if !name.starts_with('L') {
        return None;
    }
    let (layer, key) = name.split_once('_')?;
    let enc = match key {
        "cs_in" => ("cs", false),
        "cs_out" if matches!(t, 1 | 64 | 128 | 256 | 512) => ("cs", true),
        "cs_ckpt" if matches!(t, 8 | 16) => ("cs", true),
        _ => return None,
    };
    if layer[1..].parse::<usize>().ok()? >= LAYERS {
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
/// The field that holds a recurrent layer's state per chunk (`direct_gdn`), if `name` is one, and
/// for a wide tile's view of the states the half of `gs` it is in a step from bank `odd`. The other
/// steps take whole fields: each chunk's slot follows from its position.
// TODO(proof #1217): a wide tile reads the state one half holds and writes the other, and
// the next one, of the other parity, reads what it wrote.
fn chunk_state(name: &str, odd: bool) -> Option<(String, Option<u64>)> {
    layer(name)?;
    let (at, key) = name.split_once('_')?;
    match key {
        "gs" | "gk" | "gd" => Some((name.to_owned(), None)),
        "gs_in" | "gs_out" => Some((format!("{at}_gs"), Some(u64::from(odd ^ (key == "gs_out"))))),
        _ => None,
    }
}
/// Bytes of a layer's FP8 K/V scale table (32 F32).
pub(super) const KV8_TABLE: u64 = crate::core::kv_cache::KV8_TABLE_LEN * 4;

fn launch_input(name: &str) -> bool {
    matches!(
        name,
        "ids"
            | "cursor"
            | "a_in"
            | crate::engine::direct_gdn::graph::VALID_ROWS
            | "sp_depth"
            | "sp_parent"
            | "zero_slot"
            | "pf_rows"
            | "samp_f"
            | "samp_i"
            | "samp_rsel"
            | "samp_pos0"
            | "logits"
    ) || (0..LAYERS).any(|l| name == super::deep_rows(l))
}
/// Storage that only a drafter reads or writes: its weights, caches, rings,
/// rotary tables, proposal block and readouts.
pub(super) fn drafter_field(name: &str) -> bool {
    let name = direct_fp8::table_source(name)
        .or_else(|| name.strip_prefix("#raw."))
        .or_else(|| name.strip_prefix("#late."))
        .unwrap_or(name);
    name.starts_with("df_")
        || name.starts_with("ds_")
        || name.starts_with("blk_")
        || name.starts_with("ctx_")
        || name.starts_with("rope128_")
        || name.starts_with("#draft_pv.")
        || name == "next_ids"
        || name
            .strip_prefix('D')
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
}
pub(super) fn kv(name: &str) -> bool {
    ["_kcache", "_vcache", "_kblk", "_vblk"]
        .iter()
        .any(|k| name.ends_with(k))
}

pub(super) fn layer(name: &str) -> Option<usize> {
    name.strip_prefix('L')?
        .split_once('_')?
        .0
        .parse::<usize>()
        .ok()
        .filter(|&l| l < LAYERS)
}
pub(super) fn section(name: &str) -> Option<usize> {
    layer(name).map(|l| l / SECTION_LAYERS)
}
/// The inputs of a tile of several texts (`Views::packed`): each row's position in its own text, and
/// the first row and the row past the last one it attends to. Only a load of prompt programs alone
/// has them.
pub(super) const PACK_POS: &str = "#pack.pos";
pub(super) const PACK_BOUNDS: &str = "#pack.bounds";
/// The field with the keys or values of a layer in such a tile, a page of BF16 numbers per head, if
/// `name` is its cache. A tile of several texts keeps nothing, and the caches of the layers hold
/// their rows in another arrangement, and maybe in other numbers.
// TODO(proof #1217): no two layers of one drained section share a page: a program never
// writes a page twice.
fn pack_page(name: &str) -> Option<String> {
    let end = ["kcache", "vcache"].into_iter().find(|end| name.split_once('_').is_some_and(|n| n.1 == *end))?;
    Some(format!("#pack.{}.{end}", layer(name)? % SECTION_LAYERS))
}
/// Rows of the widest such tile, all the keys its attention view holds.
pub(super) const PACK_ROWS: u32 = super::commands::Attention::Early.width();

/// Activation steering buffers reserved in `Layout::fields` only when `--steer` is active.
pub(super) const STEER_R: &str = "#steer_r";
pub(super) const STEER_ZEROS: &str = "#steer_zeros";
pub(super) const STEER_DOSE: &str = "#steer_dose";
pub(super) const STEER_OUT: &str = "#steer_out";
pub(super) const STEER_X: &str = "#steer_x";
pub(super) const STEER_DISCARD_H: &str = "#steer_discard_h";
pub(super) const STEER_DISCARD_H8: &str = "#steer_discard_h8";

pub(super) fn is_steer_workspace(name: &str) -> bool {
    let base = name.strip_prefix("#late.").unwrap_or(name);
    matches!(
        base,
        STEER_ZEROS | STEER_DOSE | STEER_OUT | STEER_X | STEER_DISCARD_H | STEER_DISCARD_H8
    )
}

impl Declare {
    // TODO(proof #1217): resolving a prompt tensor by name alone
    // must never move a live value into a recycled slot at another width.
    fn place(&mut self, name: &str, slot: Option<&str>) -> Result<()> {
        use std::collections::btree_map::Entry;
        match self.placement.entry(name.to_owned()) {
            Entry::Vacant(e) => {
                e.insert(slot.map(str::to_owned));
            }
            Entry::Occupied(e) if e.get().as_deref() != slot => {
                return Err(format!("inconsistent prompt placement for {name}").into());
            }
            _ => {}
        }
        Ok(())
    }

    // TODO(proof #1217): only intermediate rows with all users
    // inside the same layer may reuse a drained block's scratch.
    fn work(&mut self, t: u32, name: &str, bytes: u64, outer: bool) -> Result<()> {
        if t >= 64 {
            let unscaled = name.strip_prefix("#raw.").unwrap_or(name);
            if let Some(id) = layer(unscaled).filter(|_| !outer) {
                let kind = if unscaled == name { "pf" } else { "pfr" };
                let suffix = unscaled.split_once('_').ok_or("invalid layer name")?.1;
                let tag = format!("#{kind}.{}.{suffix}", id % SECTION_LAYERS);
                self.place(name, Some(&tag))?;
                return self.field(&tag, Life::Work, bytes);
            }
            self.place(name, None)?;
        }
        self.field(name, Life::Work, bytes)
    }
    fn field(&mut self, name: &str, life: Life, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Err("empty Direct slot".into());
        }
        let (old, cap) = self.sizes.entry(name.to_string()).or_insert((life, bytes));
        if *old != life || (life == Life::Weight && *cap != bytes) {
            return Err(format!(
                "inconsistent binding for {name} {old:?} {cap} / {life:?} {bytes}"
            )
            .into());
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
        let outer: BTreeSet<_> = nodes
            .iter()
            .flat_map(|n| {
                n.inputs
                    .iter()
                    .chain(&n.outputs)
                    .filter(move |a| layer(a.name) != layer(n.name))
                    .map(|a| a.name)
            })
            .collect();
        // TODO(proof #1217): forward activations can rotate through a
        // distinct pool when all uses are in or adjacent to the named layer.
        // Fused add+norm writes the next layer's input in the preceding layer.
        // Four layers per drained section plus both neighbours fit in eight.
        let mut relay = BTreeSet::new();
        if t >= 64 {
            for n in &nodes {
                if let Some(l) = layer(n.name) {
                    for v in &n.outputs {
                        if layer(v.name).is_some_and(|home| home == l || home == l + 1)
                            && outer.contains(v.name)
                            && !launch_input(v.name)
                        {
                            relay.insert(v.name);
                        }
                    }
                }
            }
            for n in &nodes {
                for v in n.inputs.iter().chain(&n.outputs) {
                    if relay.contains(v.name) {
                        let home = layer(v.name).ok_or("relay layer")?;
                        if !layer(n.name).is_some_and(|l| l.abs_diff(home) <= 1) {
                            relay.remove(v.name);
                        }
                    }
                }
            }
        }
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
                let state = slot(v.name, t, false);
                let external = !written.contains(&v.id) && !launch_input(v.name);
                let chunks = chunk_state(v.name, false);
                if t >= 64 && (state.is_some() || chunks.is_some() || external || kv(v.name)) {
                    self.place(v.name, None)?;
                }
                if let Some((field, half)) = chunks {
                    // (both slots, whichever width needs them)
                    self.field(&field, Life::State, if half.is_some() { 2 * v.bytes } else { v.bytes })?;
                } else if let Some(k) = state {
                    self.field(&k, Life::State, v.bytes)?;
                    self.field(&slot(v.name, t, true).unwrap(), Life::State, v.bytes)?;
                } else if external {
                    if !v.persistent {
                        return Err(format!("unexpected external {}", v.name).into());
                    }
                    self.constant(v.name, v.bytes, Feed::Plain)?;
                } else if kv(v.name) {
                    self.field(v.name, Life::State, v.bytes)?;
                } else if relay.contains(v.name) {
                    let idx = layer(v.name).ok_or("bad relay name")? % (2 * SECTION_LAYERS);
                    let suffix = v.name.split_once('_').ok_or("invalid relay")?.1;
                    let tag = format!("#relay.{idx}.{suffix}");
                    self.place(v.name, Some(&tag))?;
                    self.field(&tag, Life::Work, v.bytes)?;
                } else {
                    self.work(t, v.name, v.bytes, outer.contains(v.name))?;
                }
            }
            if n.guid == "gemm" {
                let ([_, w], [_]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
                    return Err("projection signature".into());
                };
                let [k, cols] = *w.dims else {
                    return Err("bad weight shape".into());
                };
                let (k, cols) = (u32::try_from(k)?, u32::try_from(cols)?);
                if !super::product::keeps_rows(k, cols) {
                    self.layout.kn.insert(w.name.into(), (k, cols));
                }
            }
            if n.guid == crate::engine::direct_experts::NODE {
                for w in n.inputs.get(4..6).ok_or("signature of the experts' node")? {
                    let [k, n, count] = *w.dims else {
                        return Err(format!("shape of the experts' bank {}", w.name).into());
                    };
                    let values = k.checked_mul(n).and_then(|x| x.checked_mul(count)).filter(|&x| x > 0);
                    let code = values.filter(|x| w.bytes.is_multiple_of(*x)).ok_or("size of an experts' bank")?;
                    let [k, n, count, code] = [k, n, count, w.bytes / code].map(|x| x as usize);
                    self.layout.banks.insert(w.name.into(), ExpertBank { k, n, count, code });
                }
            }
            if n.guid == "fp8_gemm_bf16" {
                let [.., v] = n.outputs.as_slice() else {
                    return Err("FP8 signature".into());
                };
                // (a drafter's format is its own)
                self.layout.fp8 |= layer(n.name).is_some() || n.name.starts_with("logits");
                self.work(
                    t,
                    &format!("#raw.{}", v.name),
                    v.bytes,
                    layer(v.name) != layer(n.name),
                )?;
            }
            if let Some((name, bytes, d)) = direct_fp8::Derived::of_node(n)? {
                self.constant(&name, bytes, Feed::Derived(d))?;
            }
        }
        Ok(())
    }
}

// TODO(proof #1217): all physical allocations and each mutually
// exclusive set of views form aligned partitions without holes or overflow.
fn reserve(map: &mut BTreeMap<String, Field>, end: &mut u64, name: &str, bytes: u64) -> Result<()> {
    if bytes == 0 || !end.is_multiple_of(CACHE_LINE) || map.contains_key(name) {
        return Err(format!("invalid or duplicate Direct field {name}").into());
    }
    let offset = *end;
    *end = offset
        .checked_add(bytes)
        .and_then(|b| b.checked_next_multiple_of(CACHE_LINE))
        .ok_or("address overflow")?;
    map.insert(name.to_owned(), Field { offset, bytes });
    Ok(())
}

// TODO(proof #1217): scratch allocations are disjoint across
// activations of one graph. Views from other widths are dead until drain.
// S and convolution rows swap on completed steps, never on token position.
impl Layout {
    // TODO(proof #1217): an observer is given the rows of the widest
    // step at most, so every row it may ask for is one a step has written.
    /// The rows of a layer's output that steps write and an observer may read.
    pub(super) fn observed_rows(&self) -> u32 {
        self.step_rows.min(crate::nic::layout::OBS_ROWS)
    }
    // TODO(proof #1217): only those first rows are live during
    // decode. A tap shared by both graphs can also contain a full prompt
    // tile. Its leading decode plane is disjoint from state and weights.
    pub(super) fn decode_plane(&self, slab: Span, name: &str) -> Result<Span> {
        let f = self.fields.get(name).ok_or("missing Direct output")?;
        let row = self.hidden_row();
        let bytes = u64::from(self.observed_rows()) * row;
        // TODO(proof #1217): a tapped layer output is a full-width
        // field of the widest prompt tile. Any other output is the decode plane.
        let tile = u64::from(self.prompt_rows) * row;
        if bytes == 0 || f.offset < self.state_end || tile < bytes || ![bytes, tile].contains(&f.bytes) {
            return Err(format!("invalid dense output {name}").into());
        }
        Ok(slab.subspan(f.offset, f.bytes)?.subspan(0, bytes)?)
    }
    /// Per-layer decode `L{layer}_rid` spans (`4 * top_k` bytes of row 0) for routed models.
    // TODO(proof #1217): every route span lies inside decode scratch, disjoint from
    // weights and recurrent/KV state, and holds at least `top_k` i32 IDs for row 0.
    pub(super) fn route_planes(&self, slab: Span) -> Result<Vec<Span>> {
        if self.geom.experts == 0 || self.geom.top_k == 0 {
            return Err("dense model has no route planes".into());
        }
        let row = 4 * self.geom.top_k as u64;
        let min_bytes = row * u64::from(self.observed_rows());
        (0..self.geom.layers)
            .map(|layer| {
                let name = format!("L{layer}_rid");
                let f = self.fields.get(&name).ok_or_else(|| format!("missing route field {name}"))?;
                if f.offset < self.state_end || f.bytes < min_bytes {
                    return Err(format!("invalid route field {name}").into());
                }
                Ok(slab.subspan(f.offset, row)?)
            })
            .collect()
    }
    #[cfg(test)]
    pub(super) fn build(graphs: &[(u32, GraphBuilder)]) -> Result<Self> {
        Self::plan(graphs, false)
    }
    pub(super) fn long(&self) -> bool {
        self.pinned_kv != 0
    }
    /// Whether the load runs 512-row prompt tiles.
    pub(super) fn tall(&self) -> bool {
        // (one page of positions has 512-row tiles of packed texts only)
        self.prompt_rows > 256 && self.long()
    }
    /// Whether the load embeds texts: it has prompt programs alone, and packs short texts.
    pub(super) fn packs(&self) -> bool {
        self.fields.contains_key(PACK_POS)
    }
    /// Whether two of those tiles run one layer apart. With BF16 weights they run one at a time:
    /// the products of both tiles would wait for the same HBM (36,448 prompt tokens read at
    /// 3,419 tok/s in pairs and 3,654 one by one). So do heads the pair has no kernels for.
    pub(super) fn paired(&self) -> bool {
        self.tall() && self.half_attention() && super::step::pages::pairs(self.geom.heads()) && self.fp8 && pair512()
    }
    /// Whether two prompt tiles of the first page run in one set of programs. Over FP8 K/V every
    /// position is paged. An owner that routes experts runs a tile at a time: its programs cannot
    /// rewrite a scratch, and the two tiles would share those of the experts.
    pub(super) fn pairs(&self) -> bool {
        !self.kv8 && self.geom.experts == 0
    }
    /// Whether a completed prompt tile at logical `end` (physical `filled`, width `w`, leaving the
    /// recurrent state in bank 0 iff `bank0`) reaches a complete, aligned kept boundary in the same
    /// state as a cold read. `late`: the second tile of a paired launch (`Pair` or `Tall`).
    /// `image_blocked_pair`: images overlapped the 512-row block ending at `end`, forcing serial
    /// 256-row tiles on a layout that otherwise pairs the first page.
    // TODO(proof #1217): a prompt boundary is marked whole only when it lies in bank 0
    // behind a complete, unpadded, full-width tile at a positive multiple of `kept_rows(self.tall())`
    // within the served context on an execution path compatible with a cold read (paired,
    // long/paged, pairing disabled by this layout, or pairing prevented by images in that block).
    pub(super) fn whole_boundary(
        &self,
        end: usize,
        filled: usize,
        w: usize,
        bank0: bool,
        late: bool,
        image_blocked_pair: bool,
    ) -> bool {
        let boundary = super::reuse::kept_rows(self.tall());
        let full_width = w == super::step::stagger::ROWS || (self.tall() && w == 512);
        bank0
            && end > 0
            && end == filled
            && end as u64 <= self.context()
            && end.is_multiple_of(boundary)
            && full_width
            && (late || self.long() || !self.pairs() || image_blocked_pair)
    }
    // TODO(proof #1217): no step runs an attention section that was not prepared.
    /// Whether the attention of `w` rows only ever runs on pages, so that a load prepares no
    /// one-page program of it. That of 512 rows needs a row loop, which an owner that routes
    /// experts refuses.
    pub(super) fn only_pages(&self, w: u32) -> bool {
        self.kv8 || w == 512 && self.geom.experts > 0
    }
    /// The 16,384-row groups of paged attention a long layout holds (none in a short one).
    pub(super) fn paged_groups(&self) -> u64 {
        if self.long() {
            self.kv_rows() / super::step::pages::GROUP_ROWS
        } else {
            0
        }
    }

    /// The positions the programs reach: their RoPE tables, the drafter they plan and the K/V
    /// extent this layout reserves.
    pub(super) fn program(&self) -> u64 {
        self.program
    }

    /// The context served: no position at or past it is admitted, written or read.
    pub(super) fn context(&self) -> u64 {
        if self.served == 0 {
            self.program()
        } else {
            self.served
        }
    }

    /// The depths and the parents of a verify block's rows: a chain, the first row its root. None
    /// where every step is one row.
    // TODO(proof #1217): every layout with a step of more than one row has them, whichever
    // form of its programs (by section or whole) the command memory had room for.
    pub(super) fn chain(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        // The drafter context pass of the widest prompt tile reads every depth. A seed has no such
        // pass: only its verify rows read one.
        let depths = if self.seed { 16 } else { self.prompt_rows };
        (self.step_rows > 1).then(|| {
            ((0..depths).collect(), (0..self.step_rows).map(|i| i.wrapping_sub(1)).collect())
        })
    }

    /// The rows of the model's vocabulary matrices on the card: an id below it names a row a
    /// program may read.
    pub(super) fn vocab(&self) -> u32 {
        self.geom.vocab as u32
    }

    /// The model's tokens: the ids a request may hold and a reply may be made of. Fewer than
    /// [`Self::vocab`] where they fill no whole blocks of 128.
    pub(super) fn tokens(&self) -> u32 {
        if self.geom.tokens == 0 { self.vocab() } else { self.geom.tokens as u32 }
    }

    /// Whether the card holds rows behind the model's tokens: it then draws nothing and lists no
    /// scores, and the host reads the tokens' scores (`lm_head::add_best`).
    pub(super) fn tail(&self) -> bool {
        self.tokens() < self.vocab()
    }

    /// Refuses a row named in `what` that is no token (`lm_head::no_token`). A token costs a
    /// comparison: `what` is put into words for a refusal alone.
    pub(super) fn is_token(&self, what: std::fmt::Arguments<'_>, id: u32) -> Result<()> {
        match crate::engine::lm_head::no_token(id, self.tokens(), self.vocab()) {
            Some(why) => Err(format!("{what}: {why}").into()),
            None => Ok(()),
        }
    }

    /// Bytes of one hidden row in BF16.
    pub(super) fn hidden_row(&self) -> u64 {
        self.geom.hidden * 2
    }

    /// Rows of each attention layer's K/V cache: one page at 4,096 positions, and on the long
    /// programs the whole 16,384-row groups of paged attention that cover the served context.
    pub(super) fn kv_rows(&self) -> u64 {
        if self.long() {
            self.context().next_multiple_of(super::step::pages::GROUP_ROWS)
        } else {
            super::KV_CHUNK
        }
    }

    /// Whether the target's K cache holds FP8, K times the layer's multiplier. The V cache then
    /// does too.
    pub(super) fn kv8(&self) -> bool {
        self.kv8
    }

    /// Whether the target's attention takes its scores and probabilities in 16 and 8 bits and its
    /// values in FP8: with FP8 K/V, or with FP8 weights unless BF16 values are asked for. BF16
    /// weights over BF16 K/V keep BF16 values and FP32 scores, and so do heads of sizes the kernels
    /// of the other have not been written for.
    pub(super) fn half_attention(&self) -> bool {
        (self.fp8 && !self.bf16_values || self.kv8) && super::step::pages::halved(self.geom.heads())
    }

    /// The numbers of the target's K/V caches and of the attention over them, the same in every
    /// program of the load.
    // TODO(proof #1217): every program of a load that writes or reads its K/V caches
    // takes them for the same numbers.
    pub(super) fn numbers(&self) -> Numbers {
        match (self.kv8, self.half_attention()) {
            (true, _) => Numbers::Fp8,
            (false, true) => Numbers::Values8,
            (false, false) => Numbers::Bf16,
        }
    }

    /// The target's attention over its caches. A row of either holds every head of a position.
    pub(super) fn attend(&self) -> Attend {
        Attend { heads: self.geom.heads(), numbers: self.numbers(), single: self.geom.experts > 0 }
    }

    /// Bytes of one row of a target K cache and of a V cache.
    pub(super) fn kv_row(&self) -> [u64; 2] {
        [self.attend().key_row(), self.attend().value_row()]
    }

    /// How the target's keys lie in its cache, and the queries a reply step leaves for the readers
    /// ([`Attend::watch`]): every head side by side in a row.
    pub(super) fn attention_blocks(&self) -> [Blocks; 2] {
        [Blocks { count: 1, row: self.attend().key_row() }; 2]
    }

    /// The layout of `graphs` at all the positions their programs reach.
    #[cfg(test)]
    pub(super) fn plan(graphs: &[(u32, GraphBuilder)], cache: bool) -> Result<Self> {
        Self::plan_for(graphs, cache, false, None, Caches::Usual, None)
    }

    /// The layout of `graphs` serving a context of `ctx` positions: no position at or past it is
    /// admitted, written or read, and the K/V caches and the paged attention's workspace hold
    /// only the groups that cover it. `kv`: the numbers they hold.
    #[cfg(test)]
    pub(super) fn plan_ctx(graphs: &[(u32, GraphBuilder)], cache: bool, ctx: u64, kv: impl Into<Caches>) -> Result<Self> {
        Self::plan_for(graphs, cache, false, Some(ctx), kv.into(), None)
    }

    /// [`Self::plan_ctx`] with the buffers that steer layer `steer_layer`.
    pub(super) fn plan_ctx_steered(graphs: &[(u32, GraphBuilder)], cache: bool, ctx: u64, kv: impl Into<Caches>, steer_layer: Option<usize>) -> Result<Self> {
        Self::plan_for(graphs, cache, false, Some(ctx), kv.into(), steer_layer)
    }

    // TODO(proof #1217): a seed layout holds no drafter weight,
    // cache, ring or workspace, and every other field keeps its DSpine rule.
    /// The layout of a DFusion seed verifier's target-only graphs.
    #[cfg(test)]
    pub(super) fn plan_seed(graphs: &[(u32, GraphBuilder)], cache: bool) -> Result<Self> {
        Self::plan_for(graphs, cache, true, None, Caches::Usual, None)
    }

    /// [`Self::plan_seed`] serving a context of `ctx` positions (see [`Self::plan_ctx`]).
    pub(super) fn plan_seed_ctx(graphs: &[(u32, GraphBuilder)], cache: bool, ctx: u64, kv: impl Into<Caches>) -> Result<Self> {
        Self::plan_for(graphs, cache, true, Some(ctx), kv.into(), None)
    }

    pub(super) fn plan_seed_ctx_steered(graphs: &[(u32, GraphBuilder)], cache: bool, ctx: u64, kv: impl Into<Caches>, steer_layer: Option<usize>) -> Result<Self> {
        Self::plan_for(graphs, cache, true, Some(ctx), kv.into(), steer_layer)
    }

    // TODO(proof #1217): a served context is a supported one within the programs'
    // reach, and the long programs serve exactly the contexts above one page.
    fn plan_for(
        graphs: &[(u32, GraphBuilder)],
        cache: bool,
        seed: bool,
        ctx: Option<u64>,
        caches: Caches,
        steer_layer: Option<usize>,
    ) -> Result<Self> {
        let kv8 = caches == Caches::Fp8;
        let mut geom = Geometry::of(&graphs.first().ok_or("no Direct programs")?.1)?;
        let mut d = Declare::default();
        for (t, g) in graphs {
            if !geom.join(Geometry::of(g)?) {
                return Err(format!("the T{t} program is of another model").into());
            }
            d.inspect(*t, g)?;
        }
        // The card's sampler and its lists of the best scores read every row of the scores, so a
        // model with rows behind its vocabulary has neither, and no program of it reads the scores
        // but by the pick among its tokens.
        // TODO(proof #1217): the token count every program of a load states is the model's.
        for (t, g) in graphs.iter().filter(|(t, _)| matches!(*t, 1 | 8 | 16)) {
            if geom.tokens == 0 {
                d.inspect(*t, &super::sampler::graph(*t, geom.vocab))?;
            } else {
                crate::engine::lm_head::reads_tokens_alone(g, "logits", geom.tokens).map_err(|e| format!("the T{t} program: {e}"))?;
            }
        }
        // TODO(proof #1217): two T256 prompt tiles use opposite
        // halves of the existing local layer pool. Keep separate cross-layer
        // tensors. The depth grid is immutable, and stored once at reset.
        if let Some((_, g)) = graphs.iter().find(|(t, _)| *t == 256) {
            let mut extra = Declare::default();
            extra.inspect(256, g)?;
            for (name, (life, len)) in extra.sizes {
                if life == Life::Work && separate_for_late_tile(&name) {
                    d.field(&format!("#late.{name}"), Life::Work, len)?;
                }
            }
        }
        // Two 512-row tiles run one layer apart. The later tile keeps its
        // own cross-layer activations and the scratch of attention layers,
        // where both tiles meet in one program. Other layer pools differ.
        let fp8 = d.layout.fp8;
        if pair512() && fp8 && caches != Caches::Bf16 && super::step::pages::pairs(geom.heads()) {
            if let Some((_, g)) = graphs.iter().find(|(t, _)| *t == 512) {
                let mut extra = Declare::default();
                extra.inspect(512, g)?;
                for (name, (life, len)) in extra.sizes {
                    if life == Life::Work && late_field(512, &name) {
                        d.field(&format!("#late.{name}"), Life::Work, len)?;
                    }
                }
            }
        }
        // the programs reach the rows of their RoPE tables: one page, or at least the native
        // positions
        let program = match d.sizes.get("rope_c") {
            Some(&(Life::Weight, bytes)) if bytes.is_multiple_of(128 * 4) => bytes / (128 * 4),
            _ => return Err("missing Direct rotary table".into()),
        };
        let long = program > super::KV_CHUNK;
        let served = ctx.unwrap_or(program);
        if (long && program < super::LONG)
            || !super::whole_pages(program)
            || !super::whole_pages(served)
            || served > program
            || (served > super::KV_CHUNK) != long
        {
            return Err(format!("Direct Qwen3.8 programs of {program} positions cannot serve a context of {served}").into());
        }
        if kv8 && !long {
            return Err(format!("Direct Qwen3.8 keeps FP8 K/V from {} positions up", 2 * super::KV_CHUNK).into());
        }
        let kv_rows = if long { served.next_multiple_of(super::step::pages::GROUP_ROWS) } else { super::KV_CHUNK };
        if seed && d.sizes.keys().any(|name| drafter_field(name)) {
            return Err("a DFusion seed layout cannot hold drafter storage".into());
        }
        if geom.split_ring() {
            for i in 0..geom.draft_layers {
                for part in 0..2 {
                    d.field(
                        &format!("#draft_pv.{i}.{part}"),
                        Life::Work,
                        64 * 128 * 8 * 2,
                    )?;
                }
            }
        }
        if graphs.iter().all(|(t, _)| *t >= 64) {
            d.field(PACK_POS, Life::Work, u64::from(PACK_ROWS) * 4)?;
            d.field(PACK_BOUNDS, Life::Work, u64::from(PACK_ROWS) * 8)?;
            let caches = (0..geom.layers).flat_map(|i| ["kcache", "vcache"].map(|end| format!("L{i}_{end}")));
            for page in caches.filter_map(|name| pack_page(&name)) {
                d.field(&page, Life::Work, super::KV_CHUNK * geom.kv_heads * geom.head * 2)?;
            }
        }
        if kv8 {
            for i in &geom.attention {
                d.constant(&format!("L{i}_{}", crate::engine::qwen3::kv8::KV8_SUFFIX), KV8_TABLE, Feed::Plain)?;
            }
        }
        // TODO(proof #1217): when steer_layer is None zero bytes are reserved; when
        // Some(sl), sl < geom.layers and all steering scratch spans cover the widest step/tile
        // (with #late copies for paired prompt tiles so concurrent tiles never collide).
        if let Some(sl) = steer_layer {
            if sl >= geom.layers {
                return Err(format!("steering layer {sl} out of range ({} layers)", geom.layers).into());
            }
            let max_rows = graphs.iter().map(|(t, _)| u64::from(*t)).max().unwrap_or(1);
            let row_bf16 = geom.hidden * 2;
            let row_f32 = geom.hidden * 4;
            let full_bf16 = max_rows * row_bf16;
            d.field(STEER_R, Life::Weight, row_f32)?;
            d.field(STEER_ZEROS, Life::Weight, full_bf16)?;
            d.field(STEER_DOSE, Life::Weight, crate::engine::direct_steer::DOSE_CELL_BYTES)?;
            d.field(STEER_OUT, Life::Work, full_bf16)?;
            d.field(STEER_X, Life::Work, full_bf16)?;
            d.field(STEER_DISCARD_H, Life::Work, full_bf16)?;
            if d.layout.fp8 {
                d.field(STEER_DISCARD_H8, Life::Work, max_rows * geom.hidden)?;
            }
            let has_pair256 = graphs.iter().any(|(t, _)| *t == 256);
            let has_pair512 = pair512()
                && d.layout.fp8
                && super::step::pages::pairs(geom.heads())
                && graphs.iter().any(|(t, _)| *t == 512);
            if has_pair256 || has_pair512 {
                let late_rows = if has_pair512 { 512 } else { 256 };
                let late_bf16 = late_rows * row_bf16;
                d.field(&format!("#late.{STEER_OUT}"), Life::Work, late_bf16)?;
                d.field(&format!("#late.{STEER_X}"), Life::Work, late_bf16)?;
                d.field(&format!("#late.{STEER_DISCARD_H}"), Life::Work, late_bf16)?;
                if d.layout.fp8 {
                    d.field(&format!("#late.{STEER_DISCARD_H8}"), Life::Work, late_rows * geom.hidden)?;
                }
            }
        }
        let mut a = d.layout;
        a.steer_layer = steer_layer;
        a.geom = geom.clone();
        a.kv8 = kv8;
        a.bf16_values = caches == Caches::Bf16;
        a.seed = seed;
        a.served = served;
        a.program = program;
        a.prompt_rows = graphs
            .iter()
            .map(|(t, _)| *t)
            .filter(|&t| t >= 64)
            .max()
            .unwrap_or(0);
        a.step_rows = graphs.iter().map(|(t, _)| *t).filter(|&t| t < 64).max().unwrap_or(0);
        a.pool = d
            .placement
            .into_iter()
            .filter_map(|(name, slot)| slot.map(|s| (name, s)))
            .collect();
        for group in [Life::Weight, Life::State] {
            // TODO(proof #1217): every target KV bank is a complete
            // number of pages. Keep these disjoint, contiguous, after weights
            // and before the mutable portion saved by the prefix owner.
            if group == Life::State && long {
                let extents = a.kv_row().map(|row| kv_rows * row);
                for i in &geom.attention {
                    for (suffix, extent) in ["kcache", "vcache"].into_iter().zip(extents) {
                        let name = format!("L{i}_{suffix}");
                        if d.sizes.remove(&name) != Some((Life::State, super::KV_CHUNK * geom.kv_width() * 2)) {
                            return Err(format!("missing Direct KV page for {name}").into());
                        }
                        reserve(&mut a.fields, &mut a.bytes, &name, extent)?;
                    }
                }
                a.pinned_kv = a.bytes - a.weight_bytes;
                a.kv_bytes = a.pinned_kv;
            }
            // What the recurrences keep of a chunk, one kind after another, so that a copy of every
            // layer's is one pitched transfer.
            if group == Life::State {
                for name in ["gs", "gk", "gd"] {
                    for i in geom.recurrent() {
                        let name = format!("L{i}_{name}");
                        let Some((Life::State, bytes)) = d.sizes.remove(&name) else {
                            return Err(format!("missing chunk state {name}").into());
                        };
                        reserve(&mut a.fields, &mut a.bytes, &name, bytes)?;
                    }
                }
            }
            for (name, &(kind, bytes)) in &d.sizes {
                if kind != group {
                    continue;
                }
                if group == Life::State && kv(name) {
                    a.kv_bytes = a.kv_bytes.checked_add(bytes).ok_or("KV overflow")?;
                }
                reserve(&mut a.fields, &mut a.bytes, name, bytes)?;
            }
            if group == Life::Weight {
                a.weight_bytes = a.bytes;
            } else {
                a.state_end = a.bytes;
            }
        }
        // TODO(proof #1217): a pooled layer temporary always resolves
        // through the prompt map at T>=64. Only those exact decoder buffers
        // can back that map. No live input, KV, state, drafter context or
        // readout crosses the synchronous prefill-to-decode boundary here.
        let slots: BTreeSet<_> = a.pool.values().collect();
        for name in a.pool.keys() {
            if let Some(&(Life::Work, bytes)) = d.sizes.get(name) {
                reserve(&mut a.fields, &mut a.bytes, name, bytes)?;
            }
        }
        let mut prompt_end = a.state_end;
        for name in &slots {
            let Some(&(Life::Work, bytes)) = d.sizes.get(*name) else {
                return Err(format!("invalid prefill slot {name}").into());
            };
            reserve(&mut a.prompt, &mut prompt_end, name, bytes)?;
        }
        if prompt_end > a.bytes {
            let extra = prompt_end - a.bytes;
            reserve(&mut a.fields, &mut a.bytes, "#prefill_extension", extra)?;
        }
        for (name, &(kind, bytes)) in &d.sizes {
            if kind == Life::Work && !a.pool.contains_key(name) && !slots.contains(name) {
                reserve(&mut a.fields, &mut a.bytes, name, bytes)?;
            }
        }
        if long {
            let bytes = super::step::pages::workspace(a.prompt_rows, a.step_rows, kv_rows, &geom, a.attend());
            reserve(&mut a.fields, &mut a.bytes, "#attention", bytes)?;
        }
        // (the lists are of every row of the readout: a model with rows behind its tokens has none)
        if a.step_rows > 0 && geom.tokens == 0 {
            let bytes = u64::from(a.step_rows) * crate::engine::direct_row_list::LIST_BYTES;
            reserve(&mut a.fields, &mut a.bytes, super::sampler::LISTS, bytes)?;
        }
        // (the steps of a long context read either side of the convolution rows in one program)
        if long && a.step_rows > 0 && geom.recurs() {
            reserve(&mut a.fields, &mut a.bytes, super::sides::KEPT_ROW, 4)?;
        }
        if cache {
            let bytes = super::reuse::size(&a)?;
            if a.fields
                .insert(
                    super::reuse::BACKUP.into(),
                    Field {
                        offset: a.bytes,
                        bytes,
                    },
                )
                .is_some()
            {
                return Err("reserved cache name".into());
            }
            a.bytes = a
                .bytes
                .checked_add(bytes)
                .ok_or("prefix reservation overflow")?;
        }
        a.bytes = a
            .bytes
            .checked_next_multiple_of(4096)
            .ok_or("layout overflow")?;
        if a.weight_bytes == 0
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
            || !matches!(t, 1 | 8 | 16 | 64 | 128 | 256 | 512)
        {
            return Err("invalid Qwen3 arena or step width".into());
        }
        Ok(Views {
            layout: self,
            slab,
            t,
            odd,
            attention: super::commands::Attention::Full,
            pair: false,
            packed: false,
            shortlist: false,
            local: None,
            whole: None,
            slots: None,
            own: None,
        })
    }
}
/// The buffers a drafter has for each of several lanes, by the names its programs know them under
/// ([`Views::own`]).
pub(super) type Own = BTreeMap<String, Span>;
#[derive(Clone, Copy)]
pub(super) struct Views<'a> {
    pub layout: &'a Layout,
    pub slab: Span,
    pub t: u32,
    pub odd: bool,
    pub attention: super::commands::Attention,
    /// The second of two overlapping tiles needs private cross-layer scratch.
    pub pair: bool,
    /// The tile holds several whole texts, each at its own positions, or one: every row attends
    /// to the rows of its own text in the tile and to no kept key.
    pub packed: bool,
    /// Only the draft projection and its top-k consumer may use this prefix.
    pub shortlist: bool,
    pub local: Option<Local>,
    /// The target's part of the step in as few programs as hold it, with its attention over the
    /// first pages of a long K/V cache (`step::whole`).
    pub whole: Option<super::step::pages::Reach>,
    /// The SRAM for the scores and probabilities of a whole step.
    pub slots: Option<Span>,
    /// The drafter's part of the step alone, for one of several lanes: what the lane has of its own.
    pub own: Option<&'a Own>,
}
/// Only the sequential full-width T256 run uses these activations.
/// No other layer can start until the previous layer has drained.
#[derive(Clone, Copy)]
pub(super) struct Local {
    area: Span,
    fp8: bool,
    rows: u64,
    /// The bank holds every input of a tile, not only those of the attention or recurrence
    /// output and of the MLP.
    all: bool,
    /// Channels of the attention output, of the model and of the MLP's middle.
    widths: [u64; 3],
}
impl Local {
    /// Bytes of the bank of a load with FP8 or BF16 weights. The bank of BF16 weights holds a
    /// whole 512-row tile; beside the probability slots of the halved attention (`half`), which
    /// BF16 weights only have over FP8 K/V, it holds two of its four inputs.
    pub(super) const fn bytes(fp8: bool, half: bool) -> u64 {
        match (fp8, half) {
            (true, _) => 14 << 20,
            (false, false) => 38 << 20,
            (false, true) => 11 << 20,
        }
    }
    pub(super) fn new(area: Span, fp8: bool, half: bool, geom: &Geometry) -> Result<Self> {
        if area.bytes() != Self::bytes(fp8, half) || !area.address().is_multiple_of(128) {
            return Err("invalid prompt SRAM extent".into());
        }
        Ok(Self { area, fp8, rows: 256, all: fp8 || !half, widths: [geom.core(), geom.hidden, geom.inter] })
    }
    // TODO(proof #1217): one writer and a complete last
    // read before the same physical slice is assigned to the next layer.
    // TODO(proof #1217): every site of a tile fits the bank.
    pub(super) fn rows(mut self, t: u32) -> Result<Self> {
        if !matches!(t, 256 | 512) {
            return Err(format!("unqualified prompt SRAM tile T{t}").into());
        }
        self.rows = t.into();
        Ok(self)
    }
    pub(super) fn fp8(self) -> bool {
        self.fp8
    }
    pub(super) fn sites(self) -> usize {
        if self.fp8 || !self.all {
            2
        } else {
            4
        }
    }
    #[cfg(test)]
    pub(super) fn whole(self) -> bool {
        self.all
    }
    /// The SRAM of the bank, which holds nothing between two programs.
    pub(super) fn area(self) -> Span {
        self.area
    }
    pub(super) fn area_contains(self, x: Span) -> bool {
        self.area.contains(x)
    }
    pub(super) fn input(self, name: &str) -> Result<Option<Span>> {
        let Some(index) = layer(name) else {
            return Ok(None);
        };
        let suffix = name.split_once('_').ok_or("missing activation suffix")?.1;
        let [core, hidden, inter] = self.widths;
        let (base, width) = match (self.fp8, suffix) {
            (false, "core") | (true, "core_xq") => (0, core),
            (false, "h2") => (core, hidden),
            (false, "h" | "m") if !self.all => return Ok(None),
            (false, "h") => (core + hidden + inter + (index as u64 % 2) * hidden, hidden),
            (false, "m") | (true, "m_xq") => (core + hidden, inter),
            _ => return Ok(None),
        };
        let pitch = self.rows * if self.fp8 {1} else {2};
        Ok(Some(self.area.subspan(base * pitch, width * pitch)?))
    }
}
fn separate_for_late_tile(name: &str) -> bool {
    !name.starts_with("#pf.")
        && !name.starts_with("#pfr.")
        && name != "sp_depth"
        && name != STEER_R
        && name != STEER_ZEROS
        && name != STEER_DOSE
}
// The later of two 512-row tiles also needs the attention layers' pools:
// its query section shares a program with the earlier tile's output.
pub(super) fn late_field(t: u32, name: &str) -> bool {
    separate_for_late_tile(name)
        || (t == 512 && (name.starts_with("#pf.3.") || name.starts_with("#pfr.3.")))
}
/// Run two 512-row prompt tiles one layer apart, each joint of two layers
/// as one program. Every stored value is unchanged. Measured 2.05% faster
/// at 8K, 1.79% at 32K, 1.05% at 128K and 0.66% at 256K with identical
/// tokens. On by default; `GAUDIUM_DIRECT_PAIR512=0` runs one tile at a
/// time. The Direct worker receives this setting.
pub(super) fn pair512() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_PAIR512")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}
impl Views<'_> {
    /// The keys of a page the scores of the tile are taken against. Packed texts have theirs in the tile.
    // TODO(proof #1217): a packed tile's rows are among them, and they are whole pieces of 128 keys.
    pub(super) fn keys(&self) -> u32 {
        if self.packed { self.t.clamp(128, PACK_ROWS) } else { self.attention.width() }
    }
    // TODO(proof #1217): a lane's drafter reads and writes the tokens, positions, kept rows
    // and target rows of that lane alone.
    pub(super) fn resolve(self, name: &str) -> Result<Span> {
        if let Some(own) = self.own.and_then(|own| own.get(name)) {
            return Ok(*own);
        }
        let pooled = self.layout.pool.get(name).filter(|_| self.t >= 64);
        if let Some((field, half)) = chunk_state(name, self.odd) {
            let f = self.layout.fields.get(&field).ok_or_else(|| Error::from(format!("absent field {field}")))?;
            let (at, bytes) = half.map_or((0, f.bytes), |h| (h * (f.bytes / 2), f.bytes / 2));
            return Ok(self.slab.subspan(f.offset + at, bytes)?);
        }
        let n = slot(name, self.t, self.odd);
        let (name, map) = match pooled {
            Some(k) => (k.as_str(), &self.layout.prompt),
            None => (n.as_deref().unwrap_or(name), &self.layout.fields),
        };
        let f = map
            .get(name)
            .ok_or_else(|| Error::from(format!("absent field {name}")))?;
        let f = if self.pair
            && self.odd
            && late_field(self.t, name)
            && f.offset >= self.layout.state_end
        {
            self.layout
                .fields
                .get(&format!("#late.{name}"))
                .ok_or_else(|| format!("missing late prompt field {name}"))?
        } else {
            f
        };
        let whole = self.slab.subspan(f.offset, f.bytes)?;
        // TODO(proof #1217): Alternate only the 64 named K=0
        // activations. All producers, consumers and taps resolve the same
        // row of the existing T16 scratch. Never move state or weights.
        if self.layout.split_k0
            && self.t == 1
            && name
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix("_out"))
                .and_then(|s| s.parse::<usize>().ok())
                .is_some_and(|i| i < self.layout.geom.layers)
        {
            let row = self.layout.hidden_row();
            let plane = self.layout.decode_plane(self.slab, name)?;
            return Ok(plane.subspan(u64::from(self.odd) * row, row)?);
        }
        Ok(whole)
    }
    pub(super) fn part(self, name: &str, n: u64) -> Result<Span> {
        self.resolve(name)?
            .subspan(0, n)
            .map_err(|e| format!("view {name}, {n} bytes: {e}").into())
    }
    pub(super) fn tensor(self, v: &TensorView<'_>) -> Result<Span> {
        if let Some(bank) = self.local {
            if let Some(local) = bank.input(v.name)? {
                if (self.pair && self.t != 512)
                    || !matches!(self.t, 256 | 512)
                    || local.bytes() != v.bytes
                {
                    return Err(format!("bad SRAM binding {}", v.name).into());
                }
                return Ok(local);
            }
        }
        // TODO(proof #1217): no program of packed texts writes a cache of a layer.
        let page = pack_page(v.name).filter(|_| self.packed);
        self.part(page.as_deref().unwrap_or(v.name), v.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recurrent_rows_use_step_parity() {
        for a in [false, true] {
            for t in [8, 16] {
                let (write, read) = ("L0_cs_out", "L0_cs_in");
                let state = slot(write, 1, a).unwrap();
                assert_eq!(Some(state.clone()), slot(read, t, !a));
                assert_ne!(Some(state), slot(read, t, a));
                let next = 24 - t;
                let y = slot("L42_cs_ckpt", t, a).unwrap();
                assert_eq!(Some(y.clone()), slot("L42_cs_in", next, !a));
                assert_ne!(Some(y), slot("L42_cs_in", next, a));
                assert!(slot("L0_cs_out", t, a).is_none());
            }
            // a wide tile writes the half the next one, of the other parity, reads
            assert_eq!(chunk_state("L7_gs_out", a), chunk_state("L7_gs_in", !a));
            assert_ne!(chunk_state("L7_gs_out", a), chunk_state("L7_gs_in", a));
            for whole in ["L7_gs", "L7_gk", "L7_gd"] {
                assert_eq!(chunk_state(whole, a), Some((whole.to_string(), None)));
            }
            assert!(["gs", "L7_gsx", "L7_o", "D0_gs"].iter().all(|n| chunk_state(n, a).is_none()));
        }
    }
}

/// What a layout calls the rows the context radar reads of layer `layer`'s queries.
pub(super) fn watch_name(layer: u64) -> String {
    format!("L{layer}_watch")
}
impl Layout {
    /// Has the steps of a reply write a row a token for the radar in layer `layer`, behind the rest.
    // TODO(proof #1217): no other field has a byte of it.
    pub(super) fn watch(&mut self, layer: usize) -> Result<()> {
        // (the plan's fields follow each other without a gap, its end is rounded to a page, and
        // the kept prompt is the last of them: the reset ends in front of it)
        let kept = self.fields.remove(super::reuse::BACKUP);
        let last = self.fields.values().map(|f| f.offset + f.bytes).max().ok_or("a layout without fields")?;
        let (bytes, mut end) = (16 * self.kv_row()[0], last.next_multiple_of(CACHE_LINE));
        reserve(&mut self.fields, &mut end, &watch_name(layer as u64), bytes)?;
        if let Some(f) = kept {
            reserve(&mut self.fields, &mut end, super::reuse::BACKUP, f.bytes)?;
        }
        (self.bytes, self.watch) = (end.next_multiple_of(4096), Some(layer));
        Ok(())
    }
}

#[cfg(test)]
impl Layout {
    pub(super) fn pooled(&self, name: &str) -> Option<&str> {
        self.pool.get(name).map(String::as_str)
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;
    #[test]
    fn prompt_names_cannot_change_lifetimes_across_widths() -> Result<()> {
        let mut d = Declare::default();
        d.work(8, "L0_act", 128, true)?;
        d.work(64, "L0_act", 1024, false)?;
        d.work(256, "L0_act", 4096, false)?;
        assert!(d.work(128, "L0_act", 2048, true).is_err());
        assert!(d.place("L0_act", Some("#relay.0.act")).is_err());
        d.work(256, "L0_carry", 4096, true)?;
        assert!(d.work(128, "L0_carry", 2048, false).is_err());
        d.place("L3_gs_out", None)?;
        assert!(d.place("L3_gs_out", Some("#pf.3.gs_out")).is_err());
        Ok(())
    }
    #[test]
    fn partitions_reject_overflow_duplicate_and_empty_spans() {
        let mut parts = BTreeMap::new();
        let mut pos = 0;
        reserve(&mut parts, &mut pos, "small", 7).unwrap();
        assert_eq!(pos, CACHE_LINE);
        assert!(reserve(&mut parts, &mut pos, "small", 300).is_err());
        assert!(reserve(&mut parts, &mut pos, "empty", 0).is_err());
        assert!(reserve(&mut parts, &mut pos, "large", u64::MAX).is_err());
        assert!(reserve(&mut parts, &mut pos, "overflow", u64::MAX - CACHE_LINE).is_err());
        assert_eq!(parts.len(), 1);
        assert_eq!(pos, CACHE_LINE);
        pos += 1;
        assert!(reserve(&mut parts, &mut pos, "unaligned", 1).is_err());
    }
}
#[cfg(test)]
impl Layout {
    pub(super) fn check_overlay(&self) {
        let mut spans = self.prompt.values().collect::<Vec<_>>();
        spans.sort_by_key(|f| f.offset);
        let mut end = self.state_end;
        for f in spans {
            assert!(f.bytes > 0);
            assert_eq!(f.offset, end);
            end = (end + f.bytes).next_multiple_of(CACHE_LINE);
        }
        assert!(end > self.state_end && end <= self.bytes);
        for (name, f) in &self.fields {
            if f.offset >= self.state_end && f.offset < end {
                assert!(
                    self.pool.contains_key(name) || name == "#prefill_extension",
                    "{name} in prefill address range"
                );
            }
        }
    }
}

#[cfg(test)]
impl std::fmt::Debug for Layout {
    /// Every address and size of the layout, for `step::identity`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} {:?} {:?} {:?}", self.fields, self.prompt, self.pool, self.constants)?;
        write!(
            f,
            " {} {} {} {} {} {} {} {} {}",
            self.weight_bytes,
            self.pinned_kv,
            self.kv_bytes,
            self.state_end,
            self.bytes,
            self.prompt_rows,
            self.served,
            self.program,
            u8::from(self.seed) * 4 + u8::from(self.kv8) * 2 + u8::from(self.fp8),
        )
    }
}

#[cfg(test)]
mod local_tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn local_inputs_are_disjoint_until_their_last_reader() -> Result<()> {
        let (model, draft) = super::super::tests::model(false);
        let geom = Geometry::of(&super::super::graphs(&model, &draft)[0].1)?;
        for (fp8, half) in [(false, false), (false, true), (true, true)] {
            let mut a = Arena::sram(48 << 20)?;
            let bytes = Local::bytes(fp8, half);
            let span = a.persistent(bytes + 128, CACHE_LINE)?;
            let bank = Local::new(span.subspan(0, bytes)?, fp8, half, &geom)?;
            assert!(Local::new(span, fp8, half, &geom).is_err());
            assert!(Local::new(span.subspan(1, bytes)?, fp8, half, &geom).is_err());
            assert!(!bank.area_contains(span.subspan(bytes - 128, 256)?));
            for name in ["L64_h", "L0_w", "L0_kcache", "D1_h", "L0_core_cat"] {
                assert!(bank.input(name)?.is_none());
            }
            let suffixes: &[(&str, u64)] = if fp8 {
                &[("core_xq", 6144), ("m_xq", 17408)]
            } else if half {
                &[("core", 6144), ("h2", 5120)]
            } else {
                &[("core", 6144), ("h", 5120), ("h2", 5120), ("m", 17408)]
            };
            assert_eq!(bank.sites(), suffixes.len());
            assert!(bank.rows(128).is_err());
            for (rows, layer) in [256, 512].into_iter().flat_map(|t| (0..LAYERS).map(move |l| (t, l))) {
                let bank = bank.rows(rows)?;
                let mut live = Vec::<Span>::new();
                for &(suffix, width) in suffixes {
                    let view = bank.input(&format!("L{layer}_{suffix}"))?.unwrap();
                    assert!(bank.area_contains(view));
                    assert_eq!(view.bytes(), width * u64::from(rows) * if fp8 { 1 } else { 2 });
                    assert!(live.iter().all(|x| !x.overlaps(view)));
                    live.push(view);
                }
                if !fp8 && !half && layer + 1 < LAYERS {
                    let next = bank.input(&format!("L{}_h", layer + 1))?.unwrap();
                    assert!(live.iter().all(|x| !x.overlaps(next)));
                }
            }
        }
        Ok(())
    }
}
