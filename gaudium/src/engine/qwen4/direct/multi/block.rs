//! Several full prompt tiles in one pass, whose routed experts read the rows of all of them at once.
//!
//! An expert pass costs by the slot, not by the row: a slot reads its expert's whole matrix pair,
//! and most of the 256 experts are in use whatever the tile. So the wider the rows a pass collects,
//! the less an expert costs a row. Attention and the recurrence gain nothing by it and need their
//! workspace a row, so they stay in tiles of the widest prompt width: the *parts* of the block. Each
//! part runs the same operations on the same values as that tile, with the same bits.
//!
//! The parts of a layer lie side by side in one program, each on memory of its own, and the experts
//! of the layer behind them. The attention cores are the programs of the tile itself, on its own
//! workspace: they run once a part, and small programs between them put the next part's queries where
//! a core reads them.
//!
//! A recurrence is a program of its own too, for its matrix products go in no program with experts
//! ([`Section::reuse`]). One program holds that of all parts of a layer, one after the other.
//!
//! The recurrent state goes from part to part through scratch, and only the last part writes side 1
//! of the state pairs. So a block that stops half way has left side 0 as it was: the lane still
//! stands in front of the block.
use super::super::planner::{Placed, CURSOR_WORDS};
use super::*;
use crate::engine::qwen4::{classify, graphs::Q4_DRAFT_TAPS, BufKind};

/// The parts of one block, and the rows of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) part: u64,
    pub(super) parts: usize,
}

impl Shape {
    pub(super) const fn rows(self) -> u64 {
        self.part * self.parts as u64
    }
}

/// Whether `rows` is a width of a block: more than one tile, and one the experts' kernels take.
// TODO(proof #1217): no width is one of a tile and of a block.
pub(super) fn is_rows(rows: u64) -> bool {
    !super::super::wide_prompt::is_wide_rows(rows) && group::WIDE_ROWS.iter().any(|&w| u64::from(w) == rows)
}

/// Where in its layer an operation of a tile belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum At {
    /// The token gathers, of no layer.
    Embed,
    /// Everything in front of [`At::Recurrence`] or [`At::Prep`].
    Before,
    /// The recurrence.
    Recurrence,
    /// The programs that write the caches and the queries at the places an attention core reads.
    Prep,
    /// The attention core: a program of the tile.
    Core,
    /// The program that reads what the core left.
    Post,
    /// The rest in front of the experts.
    After,
    /// Behind the experts.
    Tail,
}

/// A run of operations of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Piece {
    Part { layer: usize, part: usize, at: At },
    /// The experts of a layer over the rows of all parts.
    Experts(usize),
}

/// One launch of a block.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Launch {
    Program(Vec<Piece>),
    Core { layer: usize, part: usize },
}

/// Tensors of a layer that its experts read or write: the rows of all parts one after another.
const JOINED: [&str; 5] = ["h2", "rid", "rw", "mo", "mlp_sr"];
/// The embedding rows the host uploads, those of all parts one after another.
pub(super) const EMBEDDING: &str = "L1_ple_emb";
/// Live inputs of the final attention layer, produced together by the preceding combine.
pub(super) const LAST_INPUTS: [&str; 2] = ["L38_R_out", "L39_ahc_xn"];
pub(super) const CURSOR: &str = "cursor";
/// Both words of the cursor, as the programs with rotary rows read it ([`RowsBindings::cursor`]).
pub(super) const CURSOR_LINE: &str = "cursor~";

fn joined(name: &str) -> bool {
    name == EMBEDDING || split_layer(name).is_some_and(|(_, field)| JOINED.contains(&field))
}

/// The nodes of a tile by the place of each, with the tensors they read or write.
struct Nodes<'p> {
    at: BTreeMap<&'p str, (usize, At)>,
    tensors: BTreeMap<(usize, At), BTreeSet<&'p str>>,
    /// The bytes of the tensors of the model that a tile reads or writes.
    state: BTreeMap<&'p str, u64>,
    /// Layers with an attention core, and those whose experts run.
    cores: BTreeSet<usize>,
    experts: BTreeSet<usize>,
}

impl<'p> Nodes<'p> {
    // TODO(proof #1217): every node of the tile but its experts' has one place, and the
    // places of a layer follow each other in the order of `At`.
    fn of(p: &'p RowsPlan) -> Result<Self> {
        let views = p.graph.node_io_views();
        let field = |name: &'p str| split_layer(name).map(|(l, f)| (l as usize, f));
        let mut out = Self {
            at: BTreeMap::new(),
            tensors: BTreeMap::new(),
            state: BTreeMap::new(),
            cores: BTreeSet::new(),
            experts: BTreeSet::new(),
        };
        for n in &views {
            match field(n.name) {
                Some((l, "qsa_dot")) => _ = out.cores.insert(l),
                Some((l, "mw_plan")) => _ = out.experts.insert(l),
                _ => {}
            }
        }
        // the layer last seen, and how far into it the nodes have come
        let mut met = (usize::MAX, At::Embed);
        for n in &views {
            let Some((layer, name)) = field(n.name) else {
                if !matches!(n.name, "embed" | "hc_expand") {
                    return Err(format!("{} belongs to no layer", n.name).into());
                }
                out.put(n, (0, At::Embed));
                continue;
            };
            if met.0 != layer {
                met = (layer, At::Before);
            }
            if name.starts_with("mw_") {
                met.1 = At::Tail;
                continue;
            }
            let at = match name {
                // (the FP8 graph has the shared expert's last product behind the first of the experts')
                "mo_gemm" => At::After,
                "gdn" => {
                    met.1 = At::After;
                    At::Recurrence
                }
                "attn_prep" | "qsa_prep" => At::Prep,
                "qsa_dot" => {
                    met.1 = At::Core;
                    At::Core
                }
                "attn_post" => {
                    met.1 = At::After;
                    At::Post
                }
                _ => met.1,
            };
            out.put(n, (layer, at));
        }
        Ok(out)
    }

    fn put(&mut self, n: &NodeIoView<'p>, at: (usize, At)) {
        self.at.insert(n.name, at);
        let tensors = self.tensors.entry(at).or_default();
        for t in n.inputs.iter().chain(&n.outputs) {
            tensors.insert(t.name);
            if t.persistent {
                self.state.insert(t.name, t.bytes);
            }
        }
    }

    /// The launches of a block of `parts`: as few programs as the cores and recurrences between them
    /// allow.
    // TODO(proof #1217): every piece of the tile runs once a part, in the order of its
    // layer, parts write the caches and pass the state on in order, no program holds the cache
    // writes of two parts of a layer, a recurrence shares its program with those of the other parts
    // alone, and the experts of a layer follow all parts of it and precede every part's tail.
    fn launches(&self, parts: usize) -> Vec<Launch> {
        let all = |out: &mut Vec<Piece>, layer: usize, at: At| {
            if self.tensors.contains_key(&(layer, at)) {
                out.extend((0..parts).map(|part| Piece::Part { layer, part, at }));
            }
        };
        let mut launches = vec![];
        let mut open = vec![];
        all(&mut open, 0, At::Embed);
        launches.push(Launch::Program(std::mem::take(&mut open)));
        for layer in 0..LAYERS {
            all(&mut open, layer, At::Before);
            if self.tensors.contains_key(&(layer, At::Recurrence)) {
                launches.push(Launch::Program(std::mem::take(&mut open)));
                all(&mut open, layer, At::Recurrence);
                launches.push(Launch::Program(std::mem::take(&mut open)));
            }
            if self.cores.contains(&layer) {
                let one = |part, at| Piece::Part { layer, part, at };
                open.push(one(0, At::Prep));
                for part in 0..parts {
                    launches.push(Launch::Program(std::mem::take(&mut open)));
                    launches.push(Launch::Core { layer, part });
                    open.push(one(part, At::Post));
                    if part + 1 < parts {
                        open.push(one(part + 1, At::Prep));
                    }
                }
            } else if self.tensors.contains_key(&(layer, At::Prep)) {
                // (a program writes no byte twice, and every part writes the whole cache)
                for part in 0..parts {
                    if part > 0 {
                        launches.push(Launch::Program(std::mem::take(&mut open)));
                    }
                    open.push(Piece::Part { layer, part, at: At::Prep });
                }
            }
            all(&mut open, layer, At::After);
            if self.experts.contains(&layer) {
                open.push(Piece::Experts(layer));
            }
            all(&mut open, layer, At::Tail);
        }
        launches.push(Launch::Program(open));
        launches
    }
}

/// The first and the last launch that uses some memory.
type Use = (usize, usize);

fn widen(u: &mut Option<Use>, at: usize) {
    *u = Some(u.map_or((at, at), |(first, last)| (first.min(at), last.max(at))));
}

/// `(bytes, use)` of every item, placed around `fixed` `(offset, bytes, use)`: the offset of each,
/// and the end of the last one.
// TODO(proof #1217): two things in use in one launch share no byte, and every offset is a
// multiple of the cache line.
fn place(items: &[(u64, Use)], fixed: &[(u64, u64, Use)]) -> (Vec<u64>, u64) {
    let meets = |a: Use, b: Use| a.0 <= b.1 && b.0 <= a.1;
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(items[i].0), items[i].1, i));
    let mut taken: Vec<(u64, u64, Use)> = fixed.iter().map(|&(at, bytes, u)| (at, (at + bytes).next_multiple_of(CACHE_LINE), u)).collect();
    taken.sort_unstable();
    let (mut out, mut top) = (vec![0; items.len()], 0);
    for i in order {
        let (bytes, u) = items[i];
        let size = bytes.next_multiple_of(CACHE_LINE);
        let mut at = 0;
        for &(from, to, other) in &taken {
            if from >= at + size {
                break;
            }
            if to > at && meets(u, other) {
                at = to;
            }
        }
        out[i] = at;
        top = top.max(at + size);
        let entry = (at, at + size, u);
        taken.insert(taken.partition_point(|t| *t < entry), entry);
    }
    (out, top)
}

/// The host-side plan of a block: its launches and where everything lies in the scratch.
pub(super) struct Plan<'p> {
    pub(super) shape: Shape,
    tile: &'p RowsPlan,
    nodes: Nodes<'p>,
    launches: Vec<Launch>,
    experts: Pass,
    /// By part, `(offset, bytes)` of each tensor that does not lie where the tile has it.
    moved: Vec<BTreeMap<String, (u64, u64)>>,
    /// By layer, the scratch of its experts and the lines of their slot words.
    pooled: BTreeMap<usize, [(u64, u64); 2]>,
    /// The token lines of the parts, behind everything else.
    lines: u64,
    /// Scratch of the block, that of the tile included.
    pub(super) bytes: u64,
}

impl<'p> Plan<'p> {
    /// A block of `parts` tiles `tile`.
    #[cfg(test)]
    pub(super) fn new(tile: &'p RowsPlan, parts: usize) -> Result<Self> {
        Self::with_readout(tile, parts, false)
    }

    pub(super) fn with_readout(tile: &'p RowsPlan, parts: usize, readout: bool) -> Result<Self> {
        if parts < 2 || !tile.prompt_only || tile.placed.is_empty() {
            return Err("a prompt block takes several full wide tiles".into());
        }
        let shape = Shape { part: tile.rows, parts };
        let rows = shape.rows();
        let experts = Pass { rows, slots: SlotShape::of_rows(rows), ..tile.experts };
        let nodes = Nodes::of(tile)?;
        let launches = nodes.launches(parts);
        // (what the drafter reads stays until a launch behind the last)
        let end = launches.len();

        // when each tensor of each part is in use, and those of the experts
        let mut uses: BTreeMap<(&str, usize), Option<Use>> = BTreeMap::new();
        let mut pools = BTreeMap::new();
        for (i, launch) in launches.iter().enumerate() {
            let mut touch = |at: (usize, At), part: usize| {
                for &name in nodes.tensors.get(&at).into_iter().flatten() {
                    widen(uses.entry((name, part)).or_default(), i);
                }
            };
            match launch {
                Launch::Core { layer, part } => touch((*layer, At::Core), *part),
                Launch::Program(pieces) => {
                    for piece in pieces {
                        match *piece {
                            Piece::Part { layer, part, at } => touch((layer, at), part),
                            Piece::Experts(layer) => _ = pools.insert(layer, i),
                        }
                    }
                }
            }
        }
        // The final row can finish on the one-row program after all cache writes.
        if readout {
            for name in LAST_INPUTS {
                widen(uses.entry((name, parts - 1)).or_default(), end);
            }
        }
        for part in 0..parts {
            for tap in Q4_DRAFT_TAPS {
                widen(uses.entry((tap, part)).or_default(), end);
            }
            // (the host writes these before the first launch)
            for name in [EMBEDDING, CURSOR] {
                widen(uses.entry((name, part)).or_default(), 0);
            }
        }
        let cores: BTreeSet<&str> = nodes.tensors.iter().filter(|(at, _)| at.1 == At::Core).flat_map(|(_, names)| names.iter().copied()).collect();
        let raw = |name: &str| name.strip_suffix("#raw").map(str::to_owned);
        let of = |b: &Placed, part: usize| {
            let mut u = None;
            for (name, _, _) in &b.members {
                // (the raw sums of an FP8 product live as long as what the scales make of them)
                let name = raw(name).unwrap_or_else(|| name.clone());
                if let Some(Some((first, last))) = uses.get(&(name.as_str(), part)) {
                    widen(&mut u, *first);
                    widen(&mut u, *last);
                }
            }
            u
        };
        let over = |all: &mut dyn Iterator<Item = Option<Use>>| all.flatten().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));

        /// What an item is: a tensor block of one part or of all, state between two parts, a
        /// checkpoint output, or memory of the experts.
        enum Is<'a> {
            Own(&'a Placed, usize),
            Joined(&'a str, u64),
            Names(usize, Vec<(&'a str, u64)>),
            Pool(usize, usize),
        }
        let (mut items, mut is, mut fixed) = (vec![], vec![], vec![]);
        for b in &tile.placed {
            let name = b.members.first().ok_or("an empty scratch block")?.0.as_str();
            if split_layer(name).is_some_and(|(_, f)| f.starts_with("mw_")) {
                continue;
            }
            let whole = over(&mut (0..parts).map(|part| of(b, part)));
            // (the drafter reads the rows of part after part where the tile leaves them)
            if b.members.iter().any(|(name, _, _)| Q4_DRAFT_TAPS.contains(&name.as_str())) {
                fixed.push((b.offset, b.bytes, (end, end)));
            }
            fn base(name: &str) -> &str {
                name.strip_suffix("#raw").unwrap_or(name)
            }
            if b.members.iter().any(|(name, _, _)| cores.contains(base(name))) {
                if let Some(u) = whole {
                    fixed.push((b.offset, b.bytes, u));
                }
                // TODO(proof #1217): what a core reads or leaves lies at one place for all
                // parts, so nothing but a part's own preparation, core and output program uses it.
                let shared = |(at, names): (&(usize, At), &BTreeSet<&str>)| {
                    !matches!(at.1, At::Prep | At::Core | At::Post) && b.members.iter().any(|(name, _, _)| names.contains(base(name)))
                };
                if nodes.tensors.iter().any(shared) {
                    return Err(format!("{name} of an attention core is used outside its programs").into());
                }
            } else if b.members.iter().any(|(name, _, _)| joined(name)) {
                let ([(_, 0, bytes)], Some(u)) = (&b.members[..], whole) else {
                    return Err(format!("{name} shares its memory").into());
                };
                if !bytes.is_multiple_of(CACHE_LINE) {
                    return Err(format!("the parts of {name} do not start at cache lines").into());
                }
                items.push((bytes * parts as u64, u));
                is.push(Is::Joined(name, *bytes));
            } else {
                for part in 0..parts {
                    if let Some(u) = of(b, part) {
                        items.push((b.bytes, u));
                        is.push(Is::Own(b, part));
                    }
                }
            }
        }
        // the state each part hands to the next, by pair, and the checkpoints nothing reads
        let mut pairs: BTreeMap<String, [Vec<(&str, u64)>; 2]> = BTreeMap::new();
        for (&name, &bytes) in &nodes.state {
            match classify(name) {
                BufKind::Pair { pair, side } => pairs.entry(pair).or_default()[side].push((name, bytes)),
                BufKind::Ckpt => {
                    for part in 0..parts {
                        items.push((bytes, uses[&(name, part)].ok_or("an unused checkpoint")?));
                        is.push(Is::Names(part, vec![(name, bytes)]));
                    }
                }
                _ => {}
            }
        }
        let mut handed = vec![];
        for (pair, [reads, writes]) in &pairs {
            let ([(from, bytes)], [(to, out)]) = (&reads[..], &writes[..]) else {
                return Err(format!("state pair {pair} of a tile without its two sides").into());
            };
            if bytes != out {
                return Err(format!("the sides of {pair} differ").into());
            }
            for part in 0..parts - 1 {
                let (Some((first, _)), Some((_, last))) = (uses[&(*to, part)], uses[&(*from, part + 1)]) else {
                    return Err(format!("state pair {pair} out of use").into());
                };
                handed.push((part, *from, *to, *bytes));
                items.push((*bytes, (first, last)));
                is.push(Is::Names(part, vec![(to, *bytes)]));
            }
        }
        items.push((CACHE_LINE * parts as u64, (0, end)));
        is.push(Is::Names(usize::MAX, vec![(CURSOR, 4), (CURSOR_LINE, 4 * CURSOR_WORDS)]));
        for (&layer, &at) in &pools {
            for (i, bytes) in [experts.scratch(tile.layout.fp8_experts(layer)), experts.line_bytes()].into_iter().enumerate() {
                items.push((bytes, (at, at)));
                is.push(Is::Pool(layer, i));
            }
        }
        let (places, top) = place(&items, &fixed);
        let mut moved = vec![BTreeMap::new(); parts];
        let mut pooled: BTreeMap<usize, [(u64, u64); 2]> = BTreeMap::new();
        for ((&at, is), (bytes, _)) in places.iter().zip(&is).zip(&items) {
            let mut put = |part: usize, name: &str, at: u64, bytes: u64| match moved[part].insert(name.to_owned(), (at, bytes)) {
                Some(_) => Err(format!("{name} placed twice")),
                None => Ok(()),
            };
            match is {
                Is::Own(b, part) => b.members.iter().try_for_each(|(name, off, bytes)| put(*part, name, at + off, *bytes))?,
                Is::Joined(name, bytes) => (0..parts).try_for_each(|part| put(part, name, at + part as u64 * bytes, *bytes))?,
                Is::Names(usize::MAX, names) => {
                    for (part, &(name, bytes)) in (0..parts).flat_map(|part| names.iter().map(move |n| (part, n))) {
                        put(part, name, at + part as u64 * CACHE_LINE, bytes)?;
                    }
                }
                Is::Names(part, names) => names.iter().try_for_each(|&(name, bytes)| put(*part, name, at, bytes))?,
                Is::Pool(layer, i) => pooled.entry(*layer).or_default()[*i] = (at, *bytes),
            }
        }
        for (part, from, to, bytes) in handed {
            let (at, _) = moved[part][to];
            moved[part + 1].insert(from.to_owned(), (at, bytes));
        }
        let lines = top.max(tile.scratch_bytes);
        let bytes = lines + parts as u64 * line_bytes(tile.rows);
        Ok(Self { shape, tile, nodes, launches, experts, moved, pooled, lines, bytes })
    }

    /// Where `name` of a part lies in the scratch of the block.
    pub(super) fn tensor(&self, scratch: Span, part: usize, name: &str) -> Result<Span> {
        let &(at, bytes) = self.moved.get(part).and_then(|m| m.get(name)).ok_or_else(|| format!("no {name} of part {part}"))?;
        Ok(scratch.subspan(at, bytes)?)
    }

    /// The token lines of a part.
    pub(super) fn token_lines(&self, scratch: Span, part: usize) -> Result<Span> {
        let bytes = line_bytes(self.shape.part);
        Ok(scratch.subspan(self.lines + part as u64 * bytes, bytes)?)
    }

    /// The launches of the block over `scratch`, whose routed products take their words from
    /// `routes`, and the bytes of it they use. `words` is any route table of the tile's.
    // TODO(proof #1217): a program's words lie at one distance from the descriptors they
    // steer, and programs share words only where their routed and other descriptors fall on the
    // same places.
    #[allow(dead_code)]
    pub(super) fn lower(&self, model: Span, scratch: Span, words: Span, routes: Span) -> Result<(Vec<Step>, u64)> {
        self.lower_steered(model, scratch, words, routes, None)
    }

    pub(super) fn lower_steered(
        &self,
        model: Span,
        scratch: Span,
        words: Span,
        routes: Span,
        steer: Option<SteerArena>,
    ) -> Result<(Vec<Step>, u64)> {
        let mut parts: BTreeMap<(usize, usize, At), Vec<(String, Work)>> = BTreeMap::new();
        // by layer and part, what a recurrence writes again
        let mut again = BTreeMap::new();
        for (part, moved) in self.moved.iter().enumerate() {
            let moved = moved.iter().map(|(name, &(at, bytes))| Ok((name.clone(), scratch.subspan(at, bytes)?))).collect::<Result<BTreeMap<_, _>>>()?;
            let b = self.tile.bind(model, scratch.subspan(0, self.tile.scratch_bytes)?)?.moved(&moved);
            let bound = Bound { p: self.tile, b, odd: false, id_lines: self.token_lines(scratch, part)?, prefill_commit: false };
            let part_steer = steer
                .map(|arena| arena.bind_slice(part as u64 * self.tile.rows, self.tile.rows))
                .transpose()?;
            let seq = bound.lower_reach_steered(words, Reach::whole(self.tile), part_steer)?;
            for (at, bytes) in &seq.recurrences {
                let (layer, _) = split_layer(&seq.labels[at.start]).ok_or("a recurrence of no layer")?;
                again.insert((layer as usize, part), *bytes);
            }
            for (label, op) in seq.labels.into_iter().zip(seq.ops) {
                if label.contains("_mw_") {
                    continue;
                }
                let node = |s: &str| self.nodes.at.get(s).copied();
                let place = node(&label).or_else(|| node(label.rsplit_once('_')?.0));
                let (layer, at) = place.ok_or_else(|| format!("{label} has no place in a block"))?;
                parts.entry((layer, part, at)).or_default().push((label, op));
            }
        }
        let b = self.tile.bind(model, scratch.subspan(0, self.tile.scratch_bytes)?)?;
        let (mut out, mut tables, mut used) = (vec![], BTreeMap::new(), 0u64);
        for launch in &self.launches {
            let pieces = match launch {
                Launch::Core { layer, part } => {
                    out.push(Step::Core { core: self.nodes.cores.range(..layer).count(), part: *part });
                    continue;
                }
                Launch::Program(pieces) => pieces,
            };
            let stock = |piece: &Piece| match *piece {
                Piece::Part { layer, part, at } => parts.get(&(layer, part, at)).map_or(0, |ops| ops.iter().map(|(_, op)| u64::from(op.wds())).sum()),
                Piece::Experts(_) => 0,
            };
            // the places of the routed descriptors among all of the program
            let (mut words, mut routed) = (0u64, vec![]);
            for piece in pieces {
                words += stock(piece);
                if matches!(piece, Piece::Experts(_)) {
                    routed.push(words);
                    words += self.experts.route_words();
                }
            }
            let base = if routed.is_empty() {
                0
            } else {
                *tables.entry((words, routed.clone())).or_insert_with(|| {
                    let base = used;
                    used += (4 * words).next_multiple_of(CACHE_LINE);
                    base
                })
            };
            let (mut ops, mut labels, mut reuse, mut at) = (vec![], vec![], vec![], routed.iter());
            for piece in pieces {
                match *piece {
                    Piece::Part { layer, part, at } => {
                        if at == At::Recurrence {
                            reuse.extend(again.remove(&(layer, part)));
                        }
                        let own = parts.remove(&(layer, part, at)).ok_or("a piece of a block runs twice or not at all")?;
                        for (label, op) in own {
                            labels.push(label);
                            ops.push(op);
                        }
                    }
                    Piece::Experts(layer) => {
                        let first = at.next().ok_or("experts without words")?;
                        let steps = self.pass(&b, scratch, layer, routes, base + 4 * first).map_err(|e| format!("layer {layer} of a block: {e}"))?;
                        labels.extend(self.experts.labels().iter().map(|s| format!("L{layer}_mw_{s}")));
                        ops.extend(steps.into_iter().map(Work::from));
                    }
                }
            }
            if ops.len() != labels.len() {
                return Err("labels of a block".into());
            }
            out.push(Step::Program { ops, labels, layers: routed.len() as u32, reuse });
        }
        // (the cores are the tile's own programs)
        if parts.keys().any(|(_, _, at)| *at != At::Core) || !again.is_empty() || used > routes.bytes() {
            return Err("a prompt block left operations out or has no room for its routes".into());
        }
        Ok((out, used))
    }

    /// The experts of `layer` over all rows of the block.
    fn pass(&self, b: &RowsBindings<'_>, scratch: Span, layer: usize, routes: Span, offset: u64) -> Result<Vec<direct_experts::Step>> {
        let all = |field: &str| -> Result<Span> {
            let first = self.moved[0].get(&format!("L{layer}_{field}")).ok_or("experts without their rows")?;
            Ok(scratch.subspan(first.0, first.1 * self.shape.parts as u64)?)
        };
        let bank = |field: &str| b.bank(&format!("L{layer}_{field}"));
        let fp8 = self.tile.layout.fp8_experts(layer);
        let [own, lines] = self.pooled.get(&layer).ok_or("experts without scratch")?.map(|(at, bytes)| scratch.subspan(at, bytes));
        let layer = Layer {
            rid: all("rid")?,
            rw: all("rw")?,
            x: all("h2")?,
            add: all("mo")?,
            out: all("mlp_sr")?,
            w12: bank("EW12")?,
            w3: bank("EW3")?,
            scales: if fp8 { Some([bank("EW12_scale")?, bank("EW3_scale")?]) } else { None },
            real_rows: None,
            rows_from: None,
            own: Buffers::cut(self.experts, fp8, own?)?,
            lines: Some(lines?),
        };
        direct_experts::lower(self.experts, &layer, routes, offset)
    }
}

/// One launch of a block, ready to prepare.
pub(super) enum Step {
    /// A program, the layers whose experts it runs and [`Section::reuse`].
    Program { ops: Vec<Work>, labels: Vec<String>, layers: u32, reuse: Vec<Span> },
    /// The `core`th attention core of the tile, for one part.
    Core { core: usize, part: usize },
}

impl Step {
    /// The program as a section of its own.
    pub(super) fn section(&self) -> Option<Section<'_>> {
        let Self::Program { ops, labels, layers, reuse } = self else { return None };
        Some(Section { ops, labels, pairs: vec![], layers: *layers, beside: false, core: false, reuse: reuse.clone(), explicit: vec![] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::tpc::Operand;
    const CTX: u64 = 262_144;

    fn tile(dense: Option<bool>) -> RowsPlan {
        let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
        RowsPlan::build_wide_prompt_ctx(&spec, 512, CTX).unwrap()
    }

    #[test]
    fn placed_items_that_meet_in_time_share_no_byte() {
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        for _ in 0..200 {
            let item = |next: &mut dyn FnMut(u64) -> u64| {
                let first = next(20) as usize;
                (1 + next(4000), (first, first + next(6) as usize))
            };
            let items: Vec<_> = (0..40).map(|_| item(&mut next)).collect();
            let fixed: Vec<_> = (0..3).map(|i| (i * 8192, item(&mut next))).map(|(at, (bytes, u))| (at, bytes, u)).collect();
            let (at, top) = place(&items, &fixed);
            let all: Vec<_> = items.iter().zip(&at).map(|(&(bytes, u), &at)| (at, bytes, u)).chain(fixed.iter().copied()).collect();
            for (i, &(a, n, u)) in all.iter().enumerate() {
                assert!(a.is_multiple_of(CACHE_LINE) && (i >= items.len() || a + n <= top));
                for &(b, m, v) in &all[..i] {
                    let apart = a + n <= b || b + m <= a || u.1 < v.0 || v.1 < u.0;
                    assert!(apart || i >= items.len(), "{a}+{n} {u:?} {b}+{m} {v:?}");
                }
            }
        }
    }

    #[test]
    fn a_block_runs_every_piece_once_and_an_expert_pass_behind_all_parts() {
        let p = tile(None);
        for parts in [2, 4] {
            let block = Plan::new(&p, parts).unwrap();
            assert_eq!(block.shape.rows(), 512 * parts as u64);
            // (the pass whose bounds the card's report is held against)
            assert_eq!(block.experts, super::step_experts(block.shape.rows(), SlotShape::of_rows(block.shape.rows())));
            let mut order = Vec::new();
            for launch in &block.launches {
                match launch {
                    Launch::Program(pieces) => order.extend(pieces.iter().copied()),
                    Launch::Core { layer, part } => order.push(Piece::Part { layer: *layer, part: *part, at: At::Core }),
                }
            }
            let at = |piece: Piece| order.iter().position(|&p| p == piece);
            for (&(layer, stage), _) in &block.nodes.tensors {
                for part in 0..parts {
                    let own = at(Piece::Part { layer, part, at: stage }).unwrap();
                    assert!(part == 0 || at(Piece::Part { layer, part: part - 1, at: stage }).unwrap() < own);
                    if let Some(experts) = at(Piece::Experts(layer)).filter(|_| stage != At::Embed) {
                        assert_eq!(own < experts, stage < At::Tail);
                    }
                }
            }
            assert_eq!(order.len(), block.nodes.tensors.len() * parts + block.nodes.experts.len());
            assert_eq!(order.iter().collect::<std::collections::HashSet<_>>().len(), order.len());
        }
        assert!(Plan::new(&p, 1).is_err());
    }

    /// What the SDK asks of the calls of one program, and of the copies that show a part's taps.
    #[test]
    fn no_program_of_a_block_writes_bytes_it_used_before() {
        for dense in [None, Some(false), Some(true)] {
            let p = tile(dense);
            for parts in [2, 4] {
                let block = Plan::new(&p, parts).unwrap();
                let desk = offline::Desk::new(&p, block.bytes).unwrap();
                let (steps, _) = block.lower(desk.model, desk.scratch, desk.words, desk.routes).unwrap();
                for (at, step) in steps.iter().enumerate() {
                    let Step::Program { ops, labels, reuse, .. } = step else { continue };
                    let again = |b: audit::Bytes| reuse.iter().any(|s| s.address() <= b.0 && b.0 + b.1 <= s.address() + s.bytes());
                    // (a kernel uses its rows and what lies between them, not all of its buffer, and
                    // a publisher of route words those words alone)
                    let uses = |op: &Work| match op {
                        Work::Kernel(k, args, scalars) => args.iter().zip(k.spec.operands).enumerate().map(|(i, (t, role))| {
                            let (kind, write) = match role {
                                Operand::Input(kind) => (kind, false),
                                Operand::Output(kind) => (kind, true),
                            };
                            let last: u64 = t.size.iter().zip(t.stride).map(|(&n, step)| u64::from(n - 1) * u64::from(step)).sum();
                            let words = direct_experts::published(k.file, rows::Rows::new(8).unwrap()).unwrap();
                            let at = match words.filter(|w| w.output == i) {
                                Some(w) => (t.buffer.address() + 4 * u64::from(scalars[w.offset_scalar]), 4 * u64::from(w.words)),
                                None => (t.buffer.address(), (last + 1) * kind.bytes()),
                            };
                            (at, write)
                        }).collect(),
                        _ => audit::uses(op),
                    };
                    let meets = |a: audit::Bytes, b: audit::Bytes| a.0 < b.0 + b.1 && b.0 < a.0 + a.1;
                    let mut met: Vec<(audit::Bytes, usize)> = vec![];
                    for (i, op) in ops.iter().enumerate() {
                        let own: Vec<(audit::Bytes, bool)> = uses(op);
                        for &(bytes, _) in own.iter().filter(|(_, write)| *write) {
                            // (a recurrence writes its state and its sums again, whole)
                            let whole = |old: audit::Bytes| again(bytes) && bytes.0 <= old.0 && old.0 + old.1 <= bytes.0 + bytes.1;
                            let old = met.iter().find(|(old, _)| meets(bytes, *old) && !whole(*old)).map(|&(_, i)| &labels[i]);
                            assert_eq!(old, None, "launch {at} of {dense:?}: {} writes what this call used", labels[i]);
                        }
                        met.extend(own.into_iter().map(|(bytes, _)| (bytes, i)));
                    }
                }
                let own = p.bind(desk.model, desk.scratch.subspan(0, p.scratch_bytes).unwrap()).unwrap();
                for part in 0..parts {
                    let ends = Q4_DRAFT_TAPS.map(|tap| [block.tensor(desk.scratch, part, tap).unwrap(), own.tensor(tap, false).unwrap()]);
                    assert!(ends.iter().all(|[from, to]| from.bytes() == to.bytes()));
                    let mut ends: Vec<_> = ends.as_flattened().iter().map(|s| (s.address(), s.bytes())).collect();
                    ends.sort_unstable();
                    assert!(ends.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "the taps of part {part}");
                }
            }
        }
    }

    /// Memory that holds, instead of numbers, what they were computed from.
    #[derive(Default)]
    struct Memory {
        /// `start -> (end, tag, start of the tagged write)`, disjoint.
        held: BTreeMap<u64, (u64, u64, u64)>,
        /// Rows of the append-only caches, by address and part.
        rows: BTreeMap<(u64, usize), u64>,
    }

    fn mix(tags: impl std::hash::Hash) -> u64 {
        use std::hash::{DefaultHasher, Hasher};
        let mut h = DefaultHasher::new();
        tags.hash(&mut h);
        h.finish()
    }

    impl Memory {
        fn write(&mut self, at: std::ops::Range<u64>, tag: u64) {
            if let Some((&start, &(end, old, from))) = self.held.range(..at.start).next_back() {
                if end > at.start {
                    self.held.insert(start, (at.start, old, from));
                    if end > at.end {
                        self.held.insert(at.end, (end, old, from));
                    }
                }
            }
            let under: Vec<u64> = self.held.range(at.clone()).map(|(&start, _)| start).collect();
            for start in under {
                let (end, old, from) = self.held.remove(&start).unwrap();
                if end > at.end {
                    self.held.insert(at.end, (end, old, from));
                }
            }
            self.held.insert(at.start, (at.end, tag, at.start));
        }
        fn copy(&mut self, from: std::ops::Range<u64>, to: u64) {
            self.write(to..to + (from.end - from.start), 0);
            let held: Vec<_> = self.held.range(from.clone()).map(|(&start, &v)| (start, v)).collect();
            self.held.remove(&to);
            for (start, (end, tag, at)) in held {
                assert!(end <= from.end && at >= from.start);
                let moved = |x: u64| x - from.start + to;
                self.held.insert(moved(start), (moved(end), tag, moved(at)));
            }
        }
        /// What the bytes `at` hold, independent of where they lie.
        fn read(&self, at: std::ops::Range<u64>) -> u64 {
            let first = self.held.range(..=at.start).next_back().map_or(at.start, |(&start, _)| start);
            let parts: Vec<_> = self
                .held
                .range(first..at.end)
                .filter(|(_, v)| v.0 > at.start)
                .map(|(&start, &(end, tag, from))| {
                    let (a, b) = (start.max(at.start), end.min(at.end));
                    (a - at.start, b - at.start, tag, a - from)
                })
                .collect();
            mix(parts)
        }
    }

    /// Runs `ops` for one part: every output becomes a function of the operation and what it read.
    /// `kv` are the append-only caches: a part writes its own rows, and reads those up to its own,
    /// for the kernels mask what lies behind the cursor.
    fn run(m: &mut Memory, ops: &[Work], labels: &[String], part: usize, kv: &[Span]) {
        for (op, label) in ops.iter().zip(labels) {
            let [reads, writes] = op.operands();
            let cache = |r: &std::ops::Range<u64>| kv.iter().find(|s| s.address() <= r.start && r.end <= s.address() + s.bytes()).map(|s| s.address());
            let seen: Vec<u64> = reads
                .iter()
                .map(|r| match cache(r) {
                    Some(at) => mix((at, r.clone(), (0..=part).map(|p| m.rows.get(&(at, p)).copied()).collect::<Vec<_>>())),
                    None => m.read(r.clone()),
                })
                .collect();
            for (i, w) in writes.into_iter().enumerate() {
                let tag = mix((label, i, &seen));
                match cache(&w) {
                    Some(at) => _ = m.rows.entry((at, part)).and_modify(|old| *old = mix((*old, tag, w.clone()))).or_insert(mix((tag, w))),
                    None => m.write(w, tag),
                }
            }
        }
    }

    /// A packed tile runs the operations of a plain one on the same values, however its programs cut
    /// the attention cores, in every form of them.
    #[test]
    fn a_packed_tile_computes_what_a_plain_one_computes() {
        std::thread::scope(|s| {
            for dense in [None, Some(false), Some(true)] {
                for (t, ctx) in [(128, 12_288), (256, 1_048_576), (512, 262_144)] {
                    s.spawn(move || packed_computes_the_same(dense, t, ctx));
                }
            }
        });
    }

    fn packed_computes_the_same(dense: Option<bool>, t: u64, ctx: u64) {
        let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
        let plain = RowsPlan::build_wide_prompt_ctx(&spec, t, ctx).unwrap();
        let packed = RowsPlan::build_wide_prompt_packed(&spec, t, ctx).unwrap();
        assert!(!plain.packed && packed.packed && packed.layout == plain.layout);
        assert!(packed.scratch_bytes < plain.scratch_bytes);
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 160 << 30).unwrap();
        let mut span = |bytes| arena.persistent(bytes, CACHE_LINE).unwrap();
        let [model, scratch, id_lines, words] = [span(plain.layout.bytes()), span(plain.scratch_bytes), span(line_bytes(t)), span(ROUTE_ARENA)];
        let range = |s: Span| s.address()..s.address() + s.bytes();
        let nodes = Nodes::of(&plain).unwrap();
        let in_place = Reach { until: 2 * crate::engine::qwen4::KV_CHUNK, in_place: true, behind: false };
        for reach in [Reach::whole(&plain), in_place] {
            let left = [&plain, &packed].map(|p| {
                let b = p.bind(model, scratch.subspan(0, p.scratch_bytes).unwrap()).unwrap();
                let at = |name: &str| b.tensor(name, false).unwrap();
                let names = |kind: fn(BufKind) -> bool| nodes.state.keys().copied().filter(move |n| kind(classify(n)));
                let kv: Vec<Span> = names(|k| matches!(k, BufKind::Kv)).map(at).collect();
                let mut m = Memory::default();
                for name in names(|k| matches!(k, BufKind::Pair { side: 0, .. })).chain([CURSOR, EMBEDDING]) {
                    m.write(range(at(name)), mix(name));
                }
                m.write(range(id_lines), mix("ids"));
                let bound = Bound { p, b: p.bind(model, scratch.subspan(0, p.scratch_bytes).unwrap()).unwrap(), odd: false, id_lines, prefill_commit: false };
                let seq = bound.lower_reach(words, reach).unwrap();
                for section in seq.split(p, true).unwrap() {
                    let pieces = section.pieces(PIECE_TILES);
                    if section.core {
                        assert!(pieces.iter().all(|s| s.rewrites().is_none()));
                        assert!(pieces.len() > usize::from(p.packed), "a packed core in one program");
                    }
                    for piece in &pieces {
                        let layer_of = |i: usize| piece.labels[i].split_once("_mw_").and_then(|(l, _)| l.strip_prefix('L')?.parse::<usize>().ok());
                        for group in (0..piece.ops.len()).collect::<Vec<_>>().chunk_by(|&a, &b| layer_of(a) == layer_of(b)) {
                            let own = group[0]..group[group.len() - 1] + 1;
                            match layer_of(own.start) {
                                Some(l) => experts(&mut m, l, ["rid", "rw", "h2", "mo"].map(|f| at(&format!("L{l}_{f}"))), at(&format!("L{l}_mlp_sr"))),
                                None => run(&mut m, &piece.ops[own.clone()], &piece.labels[own], 0, &kv),
                            }
                        }
                    }
                }
                let read: Vec<u64> = names(|k| matches!(k, BufKind::Pair { .. })).chain(Q4_DRAFT_TAPS).map(|n| m.read(range(at(n)))).collect();
                (read, m.rows)
            });
            assert!(!left[0].1.is_empty());
            assert!(left[0] == left[1], "{dense:?} T{t} {reach:?}");
        }
    }

    /// The experts of a layer: the rows a part gets back depend on its own rows.
    fn experts(m: &mut Memory, layer: usize, inputs: [Span; 4], out: Span) {
        let range = |s: Span| s.address()..s.address() + s.bytes();
        let seen = inputs.map(|s| m.read(range(s)));
        m.write(range(out), mix((layer, seen)));
    }

    #[test]
    fn a_bf16_block_computes_what_its_tiles_compute_one_after_another() {
        computes_the_same(&tile(None));
    }
    #[test]
    fn an_fp8_expert_block_computes_what_its_tiles_compute_one_after_another() {
        computes_the_same(&tile(Some(false)));
    }
    #[test]
    fn an_fp8_block_computes_what_its_tiles_compute_one_after_another() {
        computes_the_same(&tile(Some(true)));
    }
    #[test]
    fn a_block_with_layers_of_both_formats_computes_what_its_tiles_compute_one_after_another() {
        let mut spec = super::super::super::decode::resolved_fp8_spec(true);
        spec.bf16_sites = ["L0_h", "L0_core", "L0_h2", "L0_me", "L1_me", "L20_core", "L39_me"].map(str::to_owned).into();
        let p = RowsPlan::build_wide_prompt_ctx(&spec, 512, CTX).unwrap();
        assert!([0, 1].iter().all(|&l| !p.layout.fp8_experts(l)) && [2, 20].iter().all(|&l| p.layout.fp8_experts(l)));
        computes_the_same(&p);
    }

    /// A block leaves what its tiles leave one after another: the state on side 1, the rows of the
    /// caches and what the drafter reads. And up to its last part it leaves side 0 alone.
    fn computes_the_same(p: &RowsPlan) {
        let parts = 4;
        let block = Plan::new(p, parts).unwrap();
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 160 << 30).unwrap();
        let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
        let scratch = arena.persistent(block.bytes, CACHE_LINE).unwrap();
        let id_lines = arena.persistent(line_bytes(512), CACHE_LINE).unwrap();
        let words = arena.persistent(ROUTE_ARENA, CACHE_LINE).unwrap();
        let routes = arena.persistent(ROUTE_ARENA, CACHE_LINE).unwrap();
        let b = p.bind(model, scratch.subspan(0, p.scratch_bytes).unwrap()).unwrap();
        let state = |name: &str| b.tensor(name, false).unwrap();
        let range = |s: Span| s.address()..s.address() + s.bytes();
        let names: Vec<&str> = block.nodes.state.keys().copied().collect();
        let kv: Vec<Span> = names.iter().filter(|n| matches!(classify(n), BufKind::Kv)).map(|n| state(n)).collect();
        assert!(!kv.is_empty());
        let side = |i: usize| -> Vec<(String, Span)> {
            let mut out: Vec<_> = names.iter().filter_map(|n| match classify(n) {
                BufKind::Pair { pair, side } if side == i => Some((pair, state(n))),
                _ => None,
            }).collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        };
        let (reads, writes) = (side(0), side(1));
        assert_eq!(reads.iter().map(|r| &r.0).collect::<Vec<_>>(), writes.iter().map(|r| &r.0).collect::<Vec<_>>());
        let fresh = || {
            let mut m = Memory::default();
            for (name, s) in &reads {
                m.write(range(*s), mix(name));
            }
            m
        };
        for reach in [Reach::whole(p), Reach { until: 32_768, in_place: true, behind: false }] {
            let bound = Bound { p, b: p.bind(model, scratch.subspan(0, p.scratch_bytes).unwrap()).unwrap(), odd: false, id_lines, prefill_commit: false };
            let seq = bound.lower_reach(words, reach).unwrap();
            let sections = seq.split(p, true).unwrap();
            let layer_of = |label: &str| label.split_once("_mw_").and_then(|(l, _)| l.strip_prefix('L')?.parse::<usize>().ok());
            let own = |l: usize, field: &str| state(&format!("L{l}_{field}"));
            // tile after tile
            let mut one = fresh();
            let mut taps = Vec::new();
            for part in 0..parts {
                one.write(range(state(CURSOR)), mix(("cursor", part)));
                one.write(range(state(EMBEDDING)), mix(("embedding", part)));
                one.write(range(id_lines), mix(("ids", part)));
                for section in &sections {
                    for group in (0..section.ops.len()).collect::<Vec<_>>().chunk_by(|&a, &b| layer_of(&section.labels[a]) == layer_of(&section.labels[b])) {
                        let at = group[0]..group[group.len() - 1] + 1;
                        match layer_of(&section.labels[at.start]) {
                            Some(l) => experts(&mut one, l, ["rid", "rw", "h2", "mo"].map(|f| own(l, f)), own(l, "mlp_sr")),
                            None => run(&mut one, &section.ops[at.clone()], &section.labels[at], part, &kv),
                        }
                    }
                }
                taps.extend(Q4_DRAFT_TAPS.map(|t| one.read(range(state(t)))));
                if part + 1 < parts {
                    for ((_, to), (_, from)) in reads.iter().zip(&writes) {
                        one.copy(range(*from), to.address());
                    }
                }
            }
            // and the block
            let mut all = fresh();
            let cores: Vec<_> = sections.iter().filter(|s| s.core).collect();
            let (steps, _) = block.lower(model, scratch, words, routes).unwrap();
            assert_eq!(cores.len(), block.nodes.cores.len());
            for part in 0..parts {
                all.write(range(block.tensor(scratch, part, CURSOR).unwrap()), mix(("cursor", part)));
                all.write(range(block.tensor(scratch, part, EMBEDDING).unwrap()), mix(("embedding", part)));
                all.write(range(block.token_lines(scratch, part).unwrap()), mix(("ids", part)));
            }
            let before: Vec<u64> = reads.iter().map(|(_, s)| all.read(range(*s))).collect();
            for (step, launch) in steps.iter().zip(&block.launches) {
                match (step, launch) {
                    (Step::Core { core, part }, _) => {
                        all.write(range(state(CURSOR)), mix(("cursor", *part)));
                        run(&mut all, cores[*core].ops, cores[*core].labels, *part, &kv);
                    }
                    (Step::Program { ops, labels, .. }, Launch::Program(pieces)) => {
                        let mut at = 0;
                        for piece in pieces {
                            match *piece {
                                Piece::Part { layer, part, at: stage } => {
                                    // (the labels of a piece: a part runs all of its own in a row)
                                    let place = |label: &str| {
                                        let node = |s: &str| block.nodes.at.get(s).copied();
                                        node(label).or_else(|| node(label.rsplit_once('_')?.0))
                                    };
                                    let mut seen = std::collections::HashSet::new();
                                    let n = labels[at..].iter().take_while(|&l| place(l) == Some((layer, stage)) && seen.insert(l)).count();
                                    run(&mut all, &ops[at..at + n], &labels[at..at + n], part, &kv);
                                    at += n;
                                }
                                Piece::Experts(l) => {
                                    at += block.experts.labels().len();
                                    for part in 0..parts {
                                        let own = |f: &str| block.tensor(scratch, part, &format!("L{l}_{f}")).unwrap();
                                        let inputs = ["rid", "rw", "h2", "mo"].map(own);
                                        experts(&mut all, l, inputs, own("mlp_sr"));
                                    }
                                }
                            }
                        }
                        assert_eq!(at, ops.len());
                    }
                    _ => panic!("a step differs from its launch"),
                }
            }
            assert_eq!(before, reads.iter().map(|(_, s)| all.read(range(*s))).collect::<Vec<_>>(), "side 0 changed");
            for (name, s) in &writes {
                assert_eq!(one.read(range(*s)), all.read(range(*s)), "{name} {reach:?}");
            }
            assert_eq!(one.rows, all.rows, "{reach:?}");
            let got: Vec<u64> = (0..parts).flat_map(|part| Q4_DRAFT_TAPS.map(|t| all.read(range(block.tensor(scratch, part, t).unwrap())))).collect();
            assert_eq!(taps, got, "{reach:?}");
            // (the tags do tell parts, taps and what they were computed from apart)
            assert_eq!(got.iter().collect::<BTreeSet<_>>().len(), got.len());
        }
    }

    /// What the block of `parts` tiles `p` takes, every program of it through the checks of the SDK.
    fn count(p: &RowsPlan, parts: usize) -> Result<String> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let block = Plan::new(p, parts)?;
        let mut desk = offline::Desk::new(p, block.bytes)?;
        let (steps, routes) = block.lower(desk.model, desk.scratch, desk.words, desk.routes)?;
        let mut lib = Library(BTreeMap::new());
        for s in &steps {
            if let Step::Program { ops, .. } = s {
                lib.add(ops, Path::new(&dir))?;
            }
        }
        let sections: Vec<_> = steps.iter().filter_map(Step::section).collect();
        let taken = desk.count(&sections, &lib, p.rows)?;
        let sum = |f: fn(&offline::Taken) -> usize| taken.iter().map(f).sum::<usize>();
        let most = taken.iter().map(|t| t.ops).max();
        Ok(format!(
            "{} launches, {} programs, {} pages, {} operations, {} run-table records, at most {most:?} in one; {} kernels; scratch {} MiB for {}, {routes} route bytes",
            steps.len(), sections.len(), sum(|t| t.pages), sum(|t| t.ops), sum(|t| t.records), lib.0.len(), block.bytes >> 20, p.scratch_bytes >> 20,
        ))
    }

    /// The BF16 tile of a load that has the weights by rows too.
    fn tile_by_rows() -> RowsPlan {
        let mut p = tile(None);
        let names = super::super::live::rows_twice(std::slice::from_ref(&p)).unwrap();
        p.layout.add_rows(names.iter().map(String::as_str)).unwrap();
        p
    }

    /// Every region behind the weights moves on by the copies' bytes and nothing else changes, and
    /// the tile multiplies by each copy in one pass, by the 4,096-input weights as before.
    #[test]
    fn a_wide_tile_reads_the_weights_it_has_by_rows_in_one_pass() {
        let (plain, twice) = (tile(None), tile_by_rows());
        let names = super::super::live::rows_twice(std::slice::from_ref(&plain)).unwrap();
        let mixed = super::super::live::rows_twice(&[tile(Some(true))]).unwrap();
        eprintln!("with FP8 weights: {} of BF16, {:?}", mixed.len(), mixed.iter().take(8).collect::<Vec<_>>());
        assert!(mixed.is_subset(&names));
        let (one, two) = (&plain.layout, &twice.layout);
        let more = two.bytes() - one.bytes();
        assert_eq!((two.own_bytes(), two.own_weights(), two.gather_offset), (one.own_bytes(), one.weights, one.gather_offset + more));
        assert_eq!(two.row_caches(), one.row_caches().into_iter().map(|(at, n)| (at + more, n)).collect::<Vec<_>>());
        let sizes: BTreeMap<_, _> = one.weights_iter().collect();
        let all: BTreeMap<_, _> = two.weights_iter().collect();
        assert_eq!(all.len(), sizes.len() + names.len());
        for (name, bytes) in &all {
            assert_eq!(sizes[super::super::super::planner::copied(name).unwrap_or(name)], *bytes, "{name}");
        }
        let shapes: BTreeSet<_> = plain.dense.iter().filter(|d| names.contains(&d.operands[1])).map(|d| (d.shape.k, d.shape.n)).collect();
        eprintln!("{} weights, {:.2} GiB: {shapes:?}", names.len(), more as f64 / f64::from(1 << 30));
        // (every shape here gave the same bits either way on the card)
        let same = [(256, 8192), (512, 2048), (2048, 128), (2048, 256), (2048, 512), (2048, 640), (2048, 2048), (2048, 8192), (2048, 12_288)];
        assert!(shapes.iter().all(|s| same.contains(s)), "{shapes:?}");
        // the products of the two tiles
        let products = |p: &RowsPlan| {
            let desk = offline::Desk::new(p, p.scratch_bytes).unwrap();
            let b = p.bind(desk.model, desk.scratch).unwrap();
            let seq = Bound { p, b, odd: false, id_lines: desk.id_lines, prefill_commit: false }.lower_reach(desk.routes, Reach::whole(p)).unwrap();
            seq.ops.iter().filter(|op| matches!(op, Work::Matrix(_))).count()
        };
        // eight pieces of 64 rows become one product
        let used = plain.dense.iter().filter(|d| names.contains(d.operands[1].as_str()) || d.operands[1].ends_with("_W_dn_inj")).count();
        assert_eq!(products(&plain) - products(&twice), 7 * used);
    }

    /// The weights with 4,096 inputs take two products of all rows and their sum, on scratch that
    /// nothing else of the program touches.
    #[test]
    fn a_wide_tile_takes_the_4096_input_weights_by_halves() {
        let p = tile(None);
        let desk = offline::Desk::new(&p, p.scratch_bytes).unwrap();
        let b = Bound { p: &p, b: p.bind(desk.model, desk.scratch).unwrap(), odd: false, id_lines: desk.id_lines, prefill_commit: false };
        let ours: Vec<_> = p.dense.iter().filter(|d| (d.shape.k, d.shape.n) == (4096, 2048)).collect();
        assert!(!ours.is_empty());
        for d in &ours {
            let mut ops = vec![];
            assert!(b.dense_ops(d, &mut ops).unwrap().is_none());
            let [split, one, two, sum] = &ops[..] else { panic!("{} operations", ops.len()) };
            assert!(matches!((split, one, two, sum), (Work::Kernel(..), Work::Matrix(Operation::Fp32(_)), Work::Matrix(Operation::Fp32(_)), Work::Kernel(..))));
            let [raw, out] = [b.t(&RowsPlan::fp8_raw(&d.operands[2])).unwrap(), b.t(&d.operands[2]).unwrap()];
            assert_eq!((raw.bytes(), out.bytes()), (12 * 512 * 2048, 2 * 512 * 2048));
            let [parts, inputs] = [(0, 8), (8, 4)].map(|(at, n)| raw.subspan(at * 512 * 2048, n * 512 * 2048).unwrap());
            let half = |i: u64| inputs.subspan(i * 2 * 512 * 2048, 2 * 512 * 2048).unwrap();
            let reads = [&one.operands()[0], &two.operands()[0]].map(|r| (r[0].start, r[0].end));
            assert_eq!(reads, [half(0), half(1)].map(|h| (h.address(), h.address() + h.bytes())));
            let writes = [&one.operands()[1], &two.operands()[1]].map(|w| (w[0].start, w[0].end));
            assert_eq!(writes, [(parts.address(), parts.address() + parts.bytes() / 2), (parts.address() + parts.bytes() / 2, parts.address() + parts.bytes())]);
            assert!(!raw.overlaps(out) && !raw.overlaps(b.t(&d.operands[0]).unwrap()));
        }
        eprintln!("{} products by halves", ours.len());
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_a_block_of_every_format() -> Result<()> {
        let count = |dense, rows| count(&if rows { tile_by_rows() } else { tile(dense) }, 4);
        let count = &count;
        let all = std::thread::scope(|s| {
            let runs = [(None, false), (None, true), (Some(false), false), (Some(true), false)]
                .map(|(dense, rows)| ((dense, rows), s.spawn(move || count(dense, rows).map_err(|e| e.to_string()))));
            runs.map(|(of, run)| (of, run.join().unwrap()))
        });
        for ((dense, rows), line) in &all {
            eprintln!("dense {dense:?}, by rows too {rows}: {line:?}");
        }
        assert!(all.iter().all(|(_, line)| line.is_ok()));
        Ok(())
    }

    /// At the longest context, in every format: the wide tiles in both workspaces with every form of
    /// their attention, and the block of 2,048 rows they make.
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_the_packed_tiles_of_the_longest_context() -> Result<()> {
        let pages = |dense: Option<bool>, t: u64, packed: bool| -> Result<String> {
            let dir = std::env::var("GAUDIUM_KERNELS")?;
            let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
            let p = (if packed { RowsPlan::build_wide_prompt_packed } else { RowsPlan::build_wide_prompt_ctx })(&spec, t, 1 << 20)?;
            let until = in_place::positions(p.max_ctx);
            let mut lib = proof(&p, Path::new(&dir), false)?;
            in_place::add_kernels(&mut lib, &p, until, Path::new(&dir))?;
            let mut forms = vec![];
            for reach in std::iter::once(Reach::whole(&p)).chain(in_place::reaches(&p, until)) {
                let mut desk = offline::Desk::new(&p, p.scratch_bytes)?;
                let b = p.bind(desk.model, desk.scratch)?;
                let seq = Bound { p: &p, b, odd: false, id_lines: desk.id_lines, prefill_commit: false }.lower_reach(desk.routes, reach)?;
                let taken = desk.count(&seq.split(&p, true)?, &lib, p.rows)?;
                let sum = |core| taken.iter().filter(|s| s.core == core).map(|s| s.pages).sum::<usize>();
                let programs = taken.iter().find(|s| s.core).map_or(0, |s| s.programs);
                assert_eq!(programs > 1, packed, "{reach:?}");
                forms.push(format!("to {} {}: {} in {programs}", reach.until, if reach.in_place { "in place" } else { "gathered" }, sum(true)));
                if forms.len() == 1 {
                    forms.push(format!("rest {}", sum(false)));
                }
            }
            Ok(format!("scratch {} MiB, pages {}; block {}", p.scratch_bytes >> 20, forms.join(", "), count(&p, 2048 / usize::try_from(t)?)?))
        };
        let pages = &pages;
        std::thread::scope(|s| {
            let mut runs = vec![];
            for dense in [None, Some(false), Some(true)] {
                for (t, packed) in [(512, false), (512, true), (256, true)] {
                    runs.push(((dense, t, packed), s.spawn(move || pages(dense, t, packed).map_err(|e| e.to_string()))));
                }
            }
            for (of, run) in runs {
                eprintln!("{of:?}: {}", run.join().unwrap()?);
            }
            Ok(())
        })
    }

    /// The command pages of the narrow steps for the whole of a long context and for fronts of it.
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_the_narrow_steps_of_a_front() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        for dense in [None, Some(true)] {
            let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
            for ctx in [1 << 18, 1 << 20] {
                for t in [1, 2, 4, 8, 32, 64] {
                    let p = RowsPlan::build_replay_ctx(&spec, t, ctx)?;
                    let mut lib = proof(&p, Path::new(&dir), true)?;
                    let mut line = vec![];
                    for until in [1 << 14, 1 << 16, 1 << 18, 1 << 20].into_iter().filter(|&n| n <= ctx) {
                        let mut desk = offline::Desk::new(&p, p.scratch_bytes)?;
                        let b = p.bind(desk.model, desk.scratch)?;
                        let seq = Bound { p: &p, b, odd: false, id_lines: desk.id_lines, prefill_commit: true }
                            .lower_reach(desk.routes, Reach { until, in_place: false, behind: false })?;
                        lib.add(&seq.ops, Path::new(&dir))?;
                        let taken = desk.count(&seq.sections(&p)?, &lib, t)?;
                        let sum = |f: fn(&offline::Taken) -> usize| taken.iter().map(f).sum::<usize>();
                        line.push(format!("to {until}: {} pages, {} operations, {} programs, {} records", sum(|s| s.pages), sum(|s| s.ops), sum(|s| s.programs), sum(|s| s.records)));
                    }
                    eprintln!("dense {dense:?} T{t} of {ctx} ({} bytes on chip, scratch {} MiB): {}", p.chip_bytes(), p.scratch_bytes >> 20, line.join("; "));
                }
            }
        }
        Ok(())
    }
}
