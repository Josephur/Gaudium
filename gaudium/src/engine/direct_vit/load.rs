//! Checkpoint weights in the layouts the encoder's programs read.
use super::kernels::LANES;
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

/// Where the program reads `weight[output][input]`: `[inputs][outputs]` for a short reduction,
/// `[outputs][inputs]` for a panel.
fn place(p: &Projection, t: &Tower, [k, n]: [u32; 2], input: impl Fn(usize) -> usize + Sync, output: impl Fn(usize) -> usize) -> Result<Vec<u8>> {
    let panel = t.is_panel(k, n);
    let (k, n) = (k as usize, n as usize);
    if p.inputs > k || p.outputs() > n {
        return Err("vision weight does not fit its product".into());
    }
    let mut out = vec![0u8; k * n * 2];
    for (o, row) in p.weight.chunks_exact(p.inputs).enumerate() {
        let o = output(o);
        for (i, v) in row.iter().enumerate() {
            let i = input(i);
            let at = 2 * if panel { o * k + i } else { i * n + o };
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
    place(p, t, [t.width, t.heads * LANES], |i| i, |c| column(c, t))
}

/// The projection from the joined heads.
pub(super) fn from_heads(p: &Projection, t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    if p.inputs != t.heads as usize * hd {
        return Err("vision projection does not match the heads".into());
    }
    place(p, t, [t.heads * LANES, t.width], |c| column(c, t), |o| o)
}

/// A projection padded with zeros to `[k, n]`.
pub(super) fn stored(p: &Projection, t: &Tower, [k, n]: [u32; 2]) -> Result<Vec<u8>> {
    place(p, t, [k, n], |i| i, |o| o)
}
