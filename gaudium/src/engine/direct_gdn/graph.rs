//! The graph nodes of the recurrence, for the families whose Direct graphs keep a chunk state.
use super::Tile;
use crate::{
    model_spec::ModelSpec,
    synapse::{
        ffi::SynDataType::{Float, Int32},
        graph::{GraphBuilder, TensorId},
        ops::u32_params,
    },
};

/// How many rows of a padded prompt step are the prompt's, in bits 24 to 30 of a word, 0: all.
pub(crate) const VALID_ROWS: &str = "gdn_rows";

/// What a wide tile's conv prep leaves for the products, the rows of a chunk and head side by side:
/// k then q for each value head and for each key head, k alone, v.
// TODO(rusty-bends-overhaul): four operands of whole chunks, in the order of the prep's outputs.
fn operands(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, t: u64) -> [TensorId; 4] {
    let mut rows = |name: &str, rows: u64, heads: u64| gb.add_intermediate(format!("{pfx}{name}"), Float, &[s.gdn_v_dim, rows, heads, t / 64]);
    [rows("kq", 128, s.gdn_v_heads), rows("kq_key", 128, s.gdn_k_heads), rows("k_key", 64, s.gdn_k_heads), rows("v", 64, s.gdn_v_heads)]
}

/// The conv prep and the gate of a tile of `t` rows, all of them whole chunks. `conv`: the rows, the
/// weights, the state, the bias and the slot; `gate`: the rows and their two weights. The result is
/// for [`wide`].
pub(crate) fn wide_prep(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, t: u64, conv: [TensorId; 5], cs_out: TensorId, gate: [TensorId; 3]) -> Vec<TensorId> {
    let rows = operands(gb, s, pfx, t);
    gb.add_node("gaudium_gdn_prep", format!("{pfx}gdn_prep"), &conv, &[&rows[..], &[cs_out]].concat(), &u32_params(&[0u32]));
    let gates = gates(gb, s, pfx, t, gate);
    [&rows[..], &gates].concat()
}

fn gates(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, t: u64, gate: [TensorId; 3]) -> [TensorId; 2] {
    let made = ["eg", "beta"].map(|name| gb.add_intermediate(format!("{pfx}{name}"), Float, &[s.gdn_hvp(), t]));
    gb.add_node("gaudium_gdn_gate", format!("{pfx}gdn_gate"), &gate, &made, &[]);
    made
}

/// What [`wide_prep`] makes, in two steps: the convolution, whose rows the cores share evenly, then
/// the norm of q and k. The gate lies between them and needs neither.
// TODO(rusty-bends-overhaul): the norm reads the rows of q and k that the convolution wrote, and the
// two write the four operands of `wide_prep` once.
fn wide_prep_in_two(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, t: u64, conv: [TensorId; 5], cs_out: TensorId, gate: [TensorId; 3]) -> Vec<TensorId> {
    let rows @ [kq, of_key, k, v] = operands(gb, s, pfx, t);
    let y = gb.add_intermediate(format!("{pfx}qk"), Float, &[s.gdn_v_dim, t, 2 * s.gdn_k_heads]);
    // (the kernel names a state per checkpoint and leaves it alone here)
    let unused = gb.add_intermediate(format!("{pfx}cs_none"), Float, &[s.gdn_qkv_dim(), 3, 1]);
    gb.add_node("gaudium_gdn_prep", format!("{pfx}gdn_prep"), &conv, &[y, v, cs_out, unused], &u32_params(&[0u32]));
    let gates = gates(gb, s, pfx, t, gate);
    gb.add_node("gaudium_gdn_unit", format!("{pfx}gdn_unit"), &[y], &[kq, of_key, k], &[]);
    [&rows[..], &gates].concat()
}

/// The recurrence of such a tile into `o`: it reads the state `gs_in` and leaves `gs_out`, and no rows.
/// `apart`: its scratch is that of [`Tile::apart`]. `end`: the tensor with the count of the tile's rows,
/// for a tile that may end in padding ([`super::End`]). It is [`Tile::apart`] too.
pub(crate) fn wide(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, t: u64, rows: &[TensorId], o: TensorId, apart: bool, end: Option<TensorId>) {
    let (keys, values) = (s.gdn_k_heads, s.gdn_v_heads);
    let state = ["gs_in", "gs_out"].map(|side| gb.add_persistent_tensor(format!("{pfx}{side}"), Float, &[s.gdn_v_dim, s.gdn_k_dim, values]));
    let tile = Tile::new(keys as u32, (values / keys) as u32, t as u32).expect("a wide tile holds whole chunks");
    let tile = if apart || end.is_some() { tile.apart() } else { tile };
    let work = gb.add_intermediate(format!("{pfx}gw"), Float, &[s.gdn_v_dim, tile.work_bytes() / (4 * s.gdn_v_dim)]);
    let (mut inputs, mut outputs) = ([rows, &[state[0]]].concat(), vec![state[1], o, work]);
    if let Some(slot) = end {
        inputs.push(slot);
        outputs.extend(pending(gb, s, pfx, s.chunk_slots));
    }
    gb.add_node("gaudium_gdn_chunks", format!("{pfx}gdn"), &inputs, &outputs, &[]);
}

/// The rows of the unfinished chunk, k and what follows from it, in `slots` slots.
fn pending(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, slots: u64) -> [TensorId; 2] {
    [("gk", 256, s.gdn_k_heads), ("gd", 192, s.gdn_v_heads)].map(|(name, rows, heads)| gb.add_persistent_tensor(format!("{pfx}{name}"), Float, &[64, rows, heads, slots]))
}

/// The recurrence of a step of any other width into `o`, on the chunk state in `slots` slots. `rows`:
/// q, k, v and the two gates; `at`: the position of its first row and the word of [`VALID_ROWS`].
pub(crate) fn step(gb: &mut GraphBuilder, s: &ModelSpec, pfx: &str, slots: u64, rows: [TensorId; 5], at: [TensorId; 2], o: TensorId) {
    let gs = gb.add_persistent_tensor(format!("{pfx}gs"), Float, &[s.gdn_v_dim, s.gdn_k_dim, s.gdn_v_heads, slots]);
    let [gk, gd] = pending(gb, s, pfx, slots);
    let state = [gs, gk, gd];
    gb.add_node("gaudium_gdn_grid", format!("{pfx}gdn"), &[&rows[..], &at].concat(), &[&state[..], &[o]].concat(), &[]);
}

/// A recurrent layer of a graph that keeps a chunk state ([`ModelSpec::chunk_slots`]), from its two
/// projections to the rows its output norm takes. `ring`: rows of the conv state's ring, for a step
/// that may take rows back; the others leave the state behind their last row alone.
// TODO(rusty-bends-overhaul): a wide tile starts at an even chunk and leaves the rows of the chunk its
// prompt ends in, and every other width runs on the chunk state itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer(gb: &mut GraphBuilder, s: &ModelSpec, [qkvz, ba, slot]: [TensorId; 3], ring: Option<u64>, wpfx: &str, pfx: &str, t: u64) -> TensorId {
    let (qkv, hvp) = (s.gdn_qkv_dim(), s.gdn_hvp());
    let rows = [s.gdn_v_dim, s.gdn_v_heads, t];
    let conv_w = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), Float, &[qkv, 4]);
    let conv_b = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), Float, &[qkv]);
    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), Float, &[hvp]);
    let dt_bias = gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), Float, &[hvp]);
    let cs_in = gb.add_persistent_tensor(format!("{pfx}cs_in"), Float, &[qkv, 3, ring.unwrap_or(1)]);
    let cs_out = gb.add_persistent_tensor(format!("{pfx}cs_out"), Float, &[qkv, 3]);
    let (conv, gate) = ([qkvz, conv_w, cs_in, conv_b, slot], [ba, a_log, dt_bias]);
    let o = gb.add_intermediate(format!("{pfx}o"), Float, &rows);
    if t >= super::WIDE && ring.is_none() {
        let made = wide_prep_in_two(gb, s, pfx, t, conv, cs_out, gate);
        // (the widest tile is only read full)
        wide(gb, s, pfx, t, &made, o, true, (t < super::FULL).then_some(slot));
        return o;
    }
    let cs_ckpt = gb.add_persistent_tensor(format!("{pfx}cs_ckpt"), Float, &[qkv, 3, if ring.is_some() { t } else { 1 }]);
    let [q, k, v] = ["q", "k", "v"].map(|name| gb.add_intermediate(format!("{pfx}{name}"), Float, &rows));
    // (bit 1: a checkpoint for each row, bit 4: no state behind the last one)
    let flags = if ring.is_some() { 2 | 16 } else { 0u32 };
    gb.add_node("gaudium_gdn_prep", format!("{pfx}gdn_prep"), &conv, &[q, k, v, cs_out, cs_ckpt], &u32_params(&[flags]));
    let [eg, beta] = ["eg", "beta"].map(|name| gb.add_intermediate(format!("{pfx}{name}"), Float, &[hvp, t]));
    gb.add_node("gaudium_gdn_gate", format!("{pfx}gdn_gate"), &gate, &[eg, beta], &[]);
    let at = ["cursor", VALID_ROWS].map(|name| gb.get_or_add_persistent_tensor(name, Int32, &[1]));
    step(gb, s, pfx, s.chunk_slots, [q, k, v, eg, beta], at, o);
    o
}
