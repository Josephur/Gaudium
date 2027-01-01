//! The graph nodes of the recurrence, for the families whose Direct graphs keep a chunk state.
use super::Tile;
use crate::{
    graph::{
        ops::u32_params,
        DataType::{Float, Int32},
        GraphBuilder, TensorId,
    },
    model_spec::ModelSpec,
};

/// How many rows of a padded prompt step are the prompt's, in bits 24 to 30 of a word, 0: all.
pub(crate) const VALID_ROWS: &str = "gdn_rows";

/// The node of [`one`], and the same with an FP8 output.
pub(crate) const GDN_ONE: &str = "gaudium_gdn_one";
pub(crate) const GDN_ONE_FP8: &str = "gaudium_gdn_one_fp8";
/// The same in a whole step, with both sides of the convolution rows in one operand.
pub(crate) const GDN_ONE_SIDES: &str = "gaudium_gdn_one_sides";
pub(crate) const GDN_ONE_SIDES_FP8: &str = "gaudium_gdn_one_sides_fp8";
/// The last one behind the raw FP8 product of its projection, with that product's scale per channel.
pub(crate) const GDN_ONE_SIDES_FP8_SCALED: &str = "gaudium_gdn_one_sides_fp8_scaled";
/// Its kernel for 48 value heads and a SiLU gate.
pub(crate) const GDN_ONE_SCALED: (&str, &str) = ("gdn_ones_fp8c_gaudi2.o", "401fa6a6509bc34907ad48bafac9d6c0135b3198ee2bbbf3b41fc23a5ceb39ae69a59963929274493d07ee31535ebfa5");
/// Its kernels and their hashes, with a BF16 and with an FP8 output: for 32 value heads and a sigmoid gate, for as many
/// and a SiLU gate, and for 48 and a SiLU gate. A step of their space is two value heads.
pub(crate) const GDN_ONE_SIGMOID: [(&str, &str); 2] = [
    ("gdn_one_k16r2s_gaudi2.o", "79fa4877531ed3d25185f09d181f2455b53113455d9c952621d94a8a7b20df97769096208a72a1d34fc6cb5eafa31155"),
    ("gdn_one_fp8_k16r2s_gaudi2.o", "d45e48bee3fd0c72409bc06cd9832a65ee7a1627cd5bd3b63cf8a55caa59c3d6ad3e61a7f0e946f1c9512467b7d99210"),
];
pub(crate) const GDN_ONE_SILU: [[(&str, &str); 2]; 2] = [
    [("gdn_one_k16r2_gaudi2.o", "9dbeb94a68573d73e4f81f1fdacbead96e7662527137b59cc5ed835cd35767792bb3d464ec1c895516452f7bebc242f8"), ("gdn_one_fp8_k16r2_gaudi2.o", "493f58588e375685f4b26aad29aeadf9bac649ed8a15dde01611d752c119942f88d8c2a523c16f9bec2f94649bf3bb5e")],
    [("gdn_one_gaudi2.o", "dff9d4fcd7442ededdae0a324b6eedc4e032d3af7239a314443dbe8602cff02f6cbae1e34e9faf5ecf94a9e64e3f5ab5"), ("gdn_one_fp8_gaudi2.o", "4b27e7bd365d6d769a9700973355ec8a3f34e46c1865bfff43b3a3eb023375cf092f3280b4542649d4ea4b6d1bc2fa15")],
];
/// Those of [`GDN_ONE_SIDES`], as [`GDN_ONE_SILU`].
pub(crate) const GDN_ONE_SILU_SIDES: [[(&str, &str); 2]; 2] = [
    [("gdn_ones_k16r2_gaudi2.o", "d91b179e2d68ec4f2c6d7f02da239bd89e013b4418850c1f9c6d774e9d70d3cdf82914178e07412d4664b0cce00432f7"), ("gdn_ones_fp8_k16r2_gaudi2.o", "cba2e63cd152863778fafb76bd234a665b72a677a6ea03a9083c21dc5fb0f5b69ff175d4abc2a56a65941e8e0a01da78")],
    [("gdn_ones_gaudi2.o", "2a97fd3f6f4f73913defe3527d189ee8359e3e7d4a7d07f411ed77e5a951632a91300befb561f14438e5a943b2a5c231"), ("gdn_ones_fp8_gaudi2.o", "38d9638962a7430c3ccfcd15ec5a5c9bf0be93a5b1ea3c3e3cf7be89146b09243e20ada02e96255152581c0e579ee39f")],
];

/// What a wide tile's conv prep leaves for the products, the rows of a chunk and head side by side:
/// k then q for each value head and for each key head, k alone, v.
// TODO(proof #1217): four operands of whole chunks, in the order of the prep's outputs.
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
// TODO(proof #1217): the norm reads the rows of q and k that the convolution wrote, and the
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
// TODO(proof #1217): a wide tile starts at an even chunk and leaves the rows of the chunk its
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

/// A recurrent layer of a step of one row on a chunk state in `slots` slots, from its two projections to its gated
/// output `core`: the four calls [`layer`] and the output norm take, in one launch. `ring`: rows of the conv state's
/// ring, for a step that writes a checkpoint. `scale`: that of an FP8 output.
// TODO(proof #1217): one row, no convolution bias, and the state written is not the one read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn one(gb: &mut GraphBuilder, s: &ModelSpec, [qkvz, ba, slot, cursor]: [TensorId; 4], ring: Option<u64>, slots: u64, wpfx: &str, pfx: &str, scale: Option<TensorId>, core: TensorId) {
    let (qkv, hvp) = (s.gdn_qkv_dim(), s.gdn_hvp());
    let mut weight = |name: &str, dims: &[u64]| gb.get_or_add_persistent_tensor(format!("{wpfx}{name}"), Float, dims);
    let [conv_w, a_log, dt_bias, norm_w] = [weight("conv_w", &[qkv, 4]), weight("A_log", &[hvp]), weight("dt_bias", &[hvp]), weight("norm_w", &[s.gdn_v_dim])];
    let cs_in = gb.add_persistent_tensor(format!("{pfx}cs_in"), Float, &[qkv, 3, ring.unwrap_or(1)]);
    let kept = match ring {
        Some(_) => gb.add_persistent_tensor(format!("{pfx}cs_ckpt"), Float, &[qkv, 3, 1]),
        None => gb.add_persistent_tensor(format!("{pfx}cs_out"), Float, &[qkv, 3]),
    };
    let gs = gb.add_persistent_tensor(format!("{pfx}gs"), Float, &[s.gdn_v_dim, s.gdn_k_dim, s.gdn_v_heads, slots]);
    let [gk, gd] = pending(gb, s, pfx, slots);
    let mut inputs = vec![qkvz, conv_w, cs_in, slot, ba, a_log, dt_bias, qkvz, norm_w, cursor];
    inputs.extend(scale);
    gb.add_node(if scale.is_some() { GDN_ONE_FP8 } else { GDN_ONE }, format!("{pfx}gdn"), &inputs, &[kept, gs, gk, gd, core], &[]);
}
