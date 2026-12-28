//! The byte model of a launch: what each node of a graph moves, by kind and phase.
use super::*;

/// What a graph's passes look like, for the per-node byte rules.
#[derive(Debug, Clone, Copy)]
pub struct TrafficRules {
    /// Rows (token positions) one pass of the graph processes.
    pub rows: u64,
    /// Token positions held by one attention cache tensor of the graph (`chunk x chunks`);
    /// `0` charges a cache write at the tensor's full size.
    pub kv_positions: u64,
    /// Routed mixture-of-experts graphs: experts one row selects. A stacked expert tensor
    /// (`..EW12` / `..EW3`, expert axis last) is then charged for the experts `rows` rows are
    /// expected to touch ([`expected_expert_share`]). `0`: stacked tensors are charged in full.
    pub experts_per_row: u64,
}

/// Modelled HBM bytes and GEMM FLOPs of one launch of a graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Traffic {
    /// Bytes per launch (read + written), `[phase][kind]`.
    pub bytes: [[f64; 4]; 4],
    pub read: f64,
    pub written: f64,
    /// GEMM FLOPs per launch by phase.
    pub flops: [f64; 4],
    pub nodes: u64,
}

/// Share of a stack of `experts` experts that `rows` rows, each selecting `per_row` of them, are
/// expected to read: `1 - (1 - per_row / experts)^rows`, the expected number of distinct experts
/// under uniform routing over the stack size. Exact for one row (`per_row / experts`), never above
/// `rows x per_row / experts` or `1`. Real routing is skewed (rows of one prompt share experts),
/// so this is still an upper estimate of the experts a tile reads.
pub fn expected_expert_share(rows: f64, per_row: f64, experts: f64) -> f64 {
    if experts <= 0.0 || per_row >= experts {
        return 1.0;
    }
    let p = (per_row / experts).max(0.0);
    (1.0 - (1.0 - p).powf(rows.max(0.0))).min(rows * p).min(1.0)
}

pub(super) fn has_layer_prefix(name: &str, c: char) -> bool {
    let mut it = name.chars();
    it.next() == Some(c) && it.next().is_some_and(|d| d.is_ascii_digit())
}

/// The name a node or tensor of a batched lane step has in its slot (`s{j}_<name>`, the slot's
/// own copy of a single-stream node or buffer): `<name>`; `None` for an unprefixed name.
pub fn slot_local(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('s')?;
    let sep = rest.find('_')?;
    (sep > 0 && rest[..sep].bytes().all(|b| b.is_ascii_digit())).then(|| &rest[sep + 1..])
}

/// Default node-name rules: which phase of a step a node belongs to. A slot's node of a batched
/// lane step (`s{j}_<name>`) is in the phase of `<name>`.
pub fn phase_of(node_name: &str, guid: &str) -> Phase {
    let node_name = slot_local(node_name).unwrap_or(node_name);
    if node_name.contains("logits")
        || guid.contains("argmax")
        || guid.contains("samp_")
        || guid.contains("softcap")
        || guid.contains("mcap")
    {
        return Phase::Readout;
    }
    if node_name.starts_with("mtp_")
        || node_name.starts_with("draft_")
        || node_name.starts_with("c_")
        || node_name.starts_with("ctx_")
        || node_name.starts_with("blk_")
        || node_name.starts_with("df_")
        || node_name.starts_with("ds_")
        || node_name.starts_with("mc_")
        || node_name.starts_with("M_")
        || node_name == "next_ids"
        || has_layer_prefix(node_name, 'd')
        || has_layer_prefix(node_name, 'D')
    {
        return Phase::Draft;
    }
    if has_layer_prefix(node_name, 'L')
        || node_name.starts_with("L_")
        || node_name.starts_with("embed")
        || node_name.contains("final")
    {
        return Phase::Verify;
    }
    Phase::Other
}

/// Default tensor-name rules for caches and recurrent state; `is_weight` decides the rest.
pub fn kind_of(tensor_name: &str, is_weight: bool) -> Kind {
    if ["kcache", "vcache", "vscale", "kring", "vring"]
        .iter()
        .any(|s| tensor_name.ends_with(s))
    {
        return Kind::Kv;
    }
    // (`S_base`, `rp*`: the replay form's committed state and per-row update buffers)
    for s in [
        "S_in", "S_out", "S_ckpt", "cs_in", "cs_out", "cs_ckpt", "S_base", "_rpk_in", "_rpk_out",
        "_rpd_in", "_rpd_out", "_rpg_in", "_rpg_out",
    ] {
        if tensor_name.ends_with(s) {
            return Kind::State;
        }
    }
    if is_weight {
        Kind::Weight
    } else {
        Kind::Act
    }
}

impl Traffic {
    /// Charges every node of `gb` with the bytes it moves. `is_weight` says whether a tensor
    /// name is a weight or table of the model (engine-specific naming).
    ///
    /// Rules: a `reshape` moves nothing; a gather reads only the table rows it outputs; a RoPE
    /// table is read for the pass's rows; a slotted state ring is read one slot at a time and a
    /// checkpoint ring is written one slot per row; an attention cache update writes the pass's
    /// rows (a cache read is charged in full, because a decode step reads the whole bucket); a
    /// custom TPC gather kernel (`gaudium_*gather*`, e.g. a sparse attention's block gather) reads
    /// at most as many bytes of an attention cache as it writes into its largest output; a
    /// custom TPC kernel reading a weight table above 64 MiB is charged 16 MiB (it indexes rows);
    /// workspace intermediates are not counted.
    pub fn from_graph(
        gb: &GraphBuilder,
        rules: TrafficRules,
        is_weight: &dyn Fn(&str) -> bool,
    ) -> Self {
        Self::from_graph_kinds(gb, rules, &|name| kind_of(name, is_weight(name)))
    }

    /// [`Traffic::from_graph`] for an engine whose tensor names the default rules of
    /// [`kind_of`] do not cover: `kind_fn` gives the data kind of every persistent tensor (the byte
    /// rules then follow that kind: a [`Kind::Kv`] output is charged for the pass's rows).
    pub fn from_graph_kinds(
        gb: &GraphBuilder,
        rules: TrafficRules,
        kind_fn: &dyn Fn(&str) -> Kind,
    ) -> Self {
        Self::from_graph_positions(gb, rules, kind_fn, &|_, _| None)
    }

    /// [`Traffic::from_graph_kinds`] for a graph whose attention state tensors hold different
    /// numbers of positions (fixed rings beside chunked caches): `positions_fn(name, dims)` gives
    /// the positions one [`Kind::Kv`] output holds (`None`: `rules.kv_positions`), and its write
    /// is charged for the pass's rows out of those.
    pub fn from_graph_positions(
        gb: &GraphBuilder,
        rules: TrafficRules,
        kind_fn: &dyn Fn(&str) -> Kind,
        positions_fn: &dyn Fn(&str, &[u64]) -> Option<u64>,
    ) -> Self {
        let mut tr = Self::default();
        let rows = rules.rows.max(1) as f64;
        for node in gb.node_io_views() {
            if node.guid.starts_with("reshape") {
                continue;
            }
            tr.nodes += 1;
            let ph = phase_of(node.name, node.guid) as usize;
            let gather = node.guid.starts_with("gather");
            let custom_kernel = node.guid.starts_with("gaudium_");
            let custom_gather = custom_kernel && node.guid.contains("gather");
            let out0 = node.outputs.first().map_or(0, |t| t.bytes) as f64;
            let out_max = node.outputs.iter().map(|t| t.bytes).max().unwrap_or(0) as f64;
            let mut seen: Vec<usize> = Vec::with_capacity(node.inputs.len() + node.outputs.len());
            for (i, t) in node.inputs.iter().enumerate() {
                if !t.persistent || seen.contains(&t.id) {
                    continue;
                }
                seen.push(t.id);
                let mut by = t.bytes as f64;
                let mut expert_scaled = false;
                let last = t.dims.last().copied().unwrap_or(1).max(1) as f64;
                let is_routed_expert = rules.experts_per_row > 0
                    && ((t.dims.len() == 3
                        && ["EW12", "EW3", "EQ12", "EQ3", "ES12", "ES3"].iter().any(|k| t.name.ends_with(k)))
                        || (t.dims.len() == 2
                            && ["EW12_scale", "EW3_scale", "EW_int_sa"].iter().any(|k| t.name.ends_with(k)))
                        || (t.dims.len() == 4
                            && (t.name.ends_with("W13_c")
                                || t.name.ends_with("W13_s")
                                || t.name.ends_with("W2_c")
                                || t.name.ends_with("W2_s"))));
                if gather && i == 0 {
                    by = out0;
                } else if t.name.contains("rope") {
                    by = by * rows.min(last) / last;
                } else if is_routed_expert {
                    by *= expected_expert_share(rows, rules.experts_per_row as f64, last);
                    expert_scaled = true;
                } else if (t.name.ends_with("S_in") || t.name.ends_with("cs_in"))
                    && t.dims.len() >= 3
                    && last > 1.0
                {
                    by /= last;
                }
                let kind = kind_fn(t.name);
                if custom_gather && kind == Kind::Kv {
                    // the kernel copies the selected cache rows into its output, nothing more
                    by = by.min(out_max);
                }
                if !expert_scaled && kind == Kind::Weight && custom_kernel && by > INDEXED_TABLE_MIN {
                    // a TPC kernel indexes a large table (candidate rows, codes, scores): it
                    // does not stream it the way a GEMM streams a weight matrix
                    by = INDEXED_TABLE_CHARGE;
                }
                tr.bytes[ph][kind as usize] += by;
                tr.read += by;
            }
            for t in &node.outputs {
                if !t.persistent || seen.contains(&t.id) {
                    continue;
                }
                seen.push(t.id);
                let mut by = t.bytes as f64;
                let k = kind_fn(t.name);
                let kv_pos = if k == Kind::Kv {
                    positions_fn(t.name, t.dims).unwrap_or(rules.kv_positions)
                } else {
                    0
                };
                if kv_pos > 0 {
                    let pos = kv_pos as f64;
                    by = by * rows.min(pos) / pos;
                } else if (t.name.ends_with("S_ckpt") || t.name.ends_with("cs_ckpt"))
                    && t.dims.len() >= 3
                {
                    // a checkpoint ring takes one slot per verify row, not the whole ring
                    let slots = t.dims.last().copied().unwrap_or(1).max(1) as f64;
                    by = by * rows.min(slots) / slots;
                }
                tr.bytes[ph][k as usize] += by;
                tr.written += by;
            }
            if node.guid == "gemm" || node.guid == "batch_gemm" || node.guid.starts_with("fp8_gemm")
            {
                if let (Some(a), Some(o)) = (node.inputs.first(), node.outputs.first()) {
                    let out_elems: f64 = o.dims.iter().map(|&d| d as f64).product();
                    let shared = a.dims.first().copied().unwrap_or(1) as f64;
                    tr.flops[ph] += 2.0 * out_elems * shared;
                }
            }
        }
        tr
    }

    /// [`Traffic::from_graph_kinds`] for one launch of a batched lane step whose slots run
    /// `slot_rows` rows each, every slot over its own caches and states (`kv_positions` per cache
    /// tensor, as in a single stream's step): a slot's own tensors (cache and checkpoint writes)
    /// are charged for one slot's rows (the widest slot's), the shared weights for the rows of
    /// every slot together (a routed expert stack is read for the experts all those rows are
    /// expected to select; one shared RoPE table is read for all of them). The weights are
    /// streamed once per launch whatever the number of slots: that is what a batched step saves.
    pub fn from_batched_graph(
        gb: &GraphBuilder,
        slot_rows: &[u64],
        kv_positions: u64,
        experts_per_row: u64,
        kind_fn: &dyn Fn(&str) -> Kind,
    ) -> Self {
        Self::from_batched_graph_positions(gb, slot_rows, kv_positions, experts_per_row, kind_fn, &|_, _| None)
    }

    /// Batched traffic with per-tensor position counts for mixed sliding and global caches.
    pub fn from_batched_graph_positions(
        gb: &GraphBuilder,
        slot_rows: &[u64],
        kv_positions: u64,
        experts_per_row: u64,
        kind_fn: &dyn Fn(&str) -> Kind,
        positions_fn: &dyn Fn(&str, &[u64]) -> Option<u64>,
    ) -> Self {
        let widest = slot_rows.iter().copied().max().unwrap_or(1).max(1);
        let all: u64 = slot_rows.iter().sum::<u64>().max(1);
        let rules = |rows| TrafficRules {
            rows,
            kv_positions,
            experts_per_row,
        };
        let mut tr = Self::from_graph_positions(gb, rules(widest), kind_fn, positions_fn);
        if all != widest {
            // only the byte rules of weights depend on the rows of every slot
            let wide = Self::from_graph_positions(gb, rules(all), kind_fn, positions_fn);
            let w = Kind::Weight as usize;
            for p in 0..4 {
                let extra = wide.bytes[p][w] - tr.bytes[p][w];
                tr.bytes[p][w] = wide.bytes[p][w];
                tr.read += extra;
            }
        }
        tr
    }

    /// Adds `w` launches of `other`.
    pub fn add(&mut self, other: &Traffic, w: f64) {
        for p in 0..4 {
            for k in 0..4 {
                self.bytes[p][k] += w * other.bytes[p][k];
            }
            self.flops[p] += w * other.flops[p];
        }
        self.read += w * other.read;
        self.written += w * other.written;
        self.nodes += (w * other.nodes as f64) as u64;
    }

    pub fn total(&self) -> f64 {
        self.read + self.written
    }

    pub fn by_phase(&self, p: usize) -> f64 {
        self.bytes[p].iter().sum()
    }

    pub fn by_kind(&self, k: usize) -> f64 {
        self.bytes.iter().map(|row| row[k]).sum()
    }

    pub fn total_flops(&self) -> f64 {
        self.flops.iter().sum()
    }
}
