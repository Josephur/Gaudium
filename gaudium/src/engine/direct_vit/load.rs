//! Checkpoint weights in the layouts the encoder's programs read.
use super::kernels::{BOUNDS, LANES};
use super::plan::Tower;
use super::Result;
use crate::fp8::f32_to_bf16_rne;

/// A norm's weight, and its bias (empty where the tower's norms have none).
pub(crate) struct Norm {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

/// A linear layer as checkpoints store it: `weight [outputs][inputs]` BF16.
pub(crate) struct Projection {
    pub(crate) weight: Vec<u16>,
    pub(crate) inputs: usize,
    /// One value per output, or empty.
    pub(crate) bias: Vec<f32>,
}

pub(crate) struct LayerWeights {
    pub(crate) norm1: Norm,
    pub(crate) qkv: [Projection; 3],
    pub(crate) out: Projection,
    pub(crate) norm2: Norm,
    pub(crate) up: Projection,
    pub(crate) down: Projection,
    /// Gate projection of a [`super::Form::PreRmsSwiGlu`] SwiGLU layer (`None` for `PreNorm` and
    /// `Sandwich`, which carries its gate in `sandwich`).
    pub(crate) gate: Option<Projection>,
    /// Of a layer of [`super::Form::Sandwich`].
    pub(crate) sandwich: Option<SandwichWeights>,
}

/// What a layer with norms on both sides has beside [`LayerWeights`].
pub(crate) struct SandwichWeights {
    /// The norms of a head's queries and keys.
    pub(crate) query: Vec<f32>,
    pub(crate) key: Vec<f32>,
    /// The norms behind the attention and behind the MLP.
    pub(crate) attended: Vec<f32>,
    pub(crate) down: Vec<f32>,
    pub(crate) gate: Projection,
    /// Of a tower with [`Tower::clips`].
    pub(crate) bounds: Option<Bounds>,
}

/// The lowest and the highest value a layer's projections take in and give out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bounds {
    /// Queries, keys and values: one input, three outputs.
    pub(crate) heads_in: [f32; 2],
    pub(crate) heads: [[f32; 2]; 3],
    /// Input and output of the projection behind the attention.
    pub(crate) out: [[f32; 2]; 2],
    /// `gate` and `up`: one input, and the output of each.
    pub(crate) mlp_in: [f32; 2],
    pub(crate) gate: [f32; 2],
    pub(crate) up: [f32; 2],
    pub(crate) down: [[f32; 2]; 2],
}

/// Pairs of a layer's table, in the order its kernels read them: the ones of one kernel follow each
/// other. The first three are the outputs of the queries, keys and values.
pub(super) const PAIR_JOINED: u32 = 3;
/// The output of the attention, then the input of the MLP.
pub(super) const PAIR_ATTENDED: u32 = 4;
/// The outputs of `gate` and `up`, then the input of `down`.
pub(super) const PAIR_GATE: u32 = 6;
/// The output of `down`, then the input of the next layer's queries, keys and values.
pub(super) const PAIR_DOWN: u32 = 9;

/// A layer's table: its bounds, and `next`, those of the rows behind it. A layer of `None` stands in
/// front of the first.
// TODO(rusty-bends-overhaul): every pair a kernel reads is written once, and holds 0, which the unused
// lanes and the first norm's zero rows carry.
pub(super) fn bounds_table(layer: Option<&Bounds>, next: Option<&Bounds>) -> Result<Vec<u8>> {
    let mut pairs = [[0f32; 2]; BOUNDS as usize / 2];
    if let Some(b) = layer {
        let own = [b.heads[0], b.heads[1], b.heads[2], b.out[0], b.out[1], b.mlp_in, b.gate, b.up, b.down[0], b.down[1]];
        pairs[..own.len()].copy_from_slice(&own);
    }
    pairs[PAIR_DOWN as usize + 1] = next.map_or([0.0; 2], |b| b.heads_in);
    if !pairs.iter().all(|&[lo, hi]| lo.is_finite() && hi.is_finite() && lo <= 0.0 && hi >= 0.0) {
        return Err("a bound of the vision tower's projections leaves out zero".into());
    }
    Ok(pairs.iter().flatten().flat_map(|v| v.to_le_bytes()).collect())
}

pub(crate) struct AdapterWeights {
    pub(crate) projection: Projection,
}

impl Projection {
    pub(crate) fn new(weight: Vec<u16>, inputs: usize, bias: Vec<f32>) -> std::result::Result<Self, String> {
        if inputs == 0 || weight.is_empty() || !weight.len().is_multiple_of(inputs) || !(bias.is_empty() || bias.len() * inputs == weight.len()) {
            return Err("vision projection weight and bias disagree".into());
        }
        Ok(Self { weight, inputs, bias })
    }

    fn outputs(&self) -> usize {
        self.weight.len() / self.inputs
    }
}

/// A row of f32 values as bytes in the lane order of converted vectors: within every 128 channels
/// the even ones, then the odd ones.
pub(super) fn lanes(row: &[f32], to: &mut [u8]) {
    for (block, to) in row.chunks(LANES as usize).zip(to.chunks_mut(LANES as usize * 4)) {
        let half = block.len().div_ceil(2);
        for (c, v) in block.iter().enumerate() {
            to[4 * (c / 2 + c % 2 * half)..][..4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// A row in lane order as BF16 values in channel order.
pub(super) fn channels(row: &[f32]) -> impl Iterator<Item = u16> + '_ {
    let half = LANES as usize / 2;
    let of = move |c: usize| c / LANES as usize * LANES as usize + c % 2 * half + c % LANES as usize / 2;
    (0..row.len()).map(move |c| f32_to_bf16_rne(row[of(c)]))
}

/// `v` padded with zeros to `width` values, in lane order.
pub(super) fn lane_bytes(v: &[f32], width: u32) -> Result<Vec<u8>> {
    if v.len() > width as usize {
        return Err("vision weight is wider than its slot".into());
    }
    let mut padded = v.to_vec();
    padded.resize(width as usize, 0.0);
    let mut out = vec![0; padded.len() * 4];
    lanes(&padded, &mut out);
    Ok(out)
}

/// The lane of element `e` of a head: the two elements of a rotation pair lie side by side.
// TODO(rusty-bends-overhaul): distinct elements of a head get distinct lanes below 128.
fn lane(e: usize, t: &Tower) -> usize {
    let part = (t.head_dim / t.turns) as usize;
    let (half, at) = (part / 2, e % part);
    2 * (e / part * half + at % half) + at / half
}

/// The stored column of channel `c` of a projection to or from the heads.
pub(super) fn column(c: usize, t: &Tower) -> usize {
    let hd = t.head_dim as usize;
    c / hd * LANES as usize + lane(c % hd, t)
}

/// The weight of the norm of a head's elements; the unused lanes stay zero.
pub(super) fn head_norm(weight: &[f32], t: &Tower) -> Result<Vec<u8>> {
    if weight.len() != t.head_dim as usize {
        return Err("vision head norm has the wrong width".into());
    }
    let mut out = [0f32; LANES as usize];
    for (e, &v) in weight.iter().enumerate() {
        out[lane(e, t)] = v;
    }
    lane_bytes(&out, LANES)
}

pub(super) fn head_bias(bias: &[f32], t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    let mut out = vec![0f32; (t.heads * LANES) as usize];
    if !bias.is_empty() && bias.len() != t.heads as usize * hd {
        return Err("vision head bias has the wrong width".into());
    }
    for (c, &v) in bias.iter().enumerate() {
        out[column(c, t)] = v;
    }
    lane_bytes(&out, t.heads * LANES)
}

/// `weight[output][input]` as the program reads it: `[outputs][inputs]`, padded to its product.
fn place(p: &Projection, [k, n]: [u32; 2], input: impl Fn(usize) -> usize + Sync, output: impl Fn(usize) -> usize) -> Result<Vec<u8>> {
    let (k, n) = (k as usize, n as usize);
    if p.inputs > k || p.outputs() > n {
        return Err("vision weight does not fit its product".into());
    }
    let mut out = vec![0u8; k * n * 2];
    for (o, row) in p.weight.chunks_exact(p.inputs).enumerate() {
        let o = output(o);
        for (i, v) in row.iter().enumerate() {
            let i = input(i);
            let at = 2 * (o * k + i);
            out[at..at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

/// A projection into the heads, one head per 128 outputs.
pub(super) fn to_heads(p: &Projection, t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    if p.outputs() != t.heads as usize * hd {
        return Err("vision projection does not match the heads".into());
    }
    place(p, [t.width, t.heads * LANES], |i| i, |c| column(c, t))
}

/// The projection from the joined heads.
pub(super) fn from_heads(p: &Projection, t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    if p.inputs != t.heads as usize * hd {
        return Err("vision projection does not match the heads".into());
    }
    place(p, [t.heads * LANES, t.width], |c| column(c, t), |o| o)
}

/// A projection padded with zeros to `[k, n]`.
pub(super) fn stored(p: &Projection, [k, n]: [u32; 2]) -> Result<Vec<u8>> {
    place(p, [k, n], |i| i, |o| o)
}
