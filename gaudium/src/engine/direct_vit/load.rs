//! Checkpoint weights in the layouts the encoder's programs read.
use super::kernels::LANES;
use super::plan::Tower;
use super::{is_panel, Result};

/// A LayerNorm's weight and bias.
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

/// Append a row of f32 values in the lane order of converted vectors: within every 128 channels
/// the even ones, then the odd ones.
pub(super) fn push_lanes(to: &mut Vec<u8>, row: &[f32]) {
    for block in row.chunks(LANES as usize) {
        for odd in 0..2 {
            to.extend(block.iter().skip(odd).step_by(2).flat_map(|v| v.to_le_bytes()));
        }
    }
}

/// `v` padded with zeros to `width` values, in lane order.
pub(super) fn lane_bytes(v: &[f32], width: u32) -> Result<Vec<u8>> {
    if v.len() > width as usize {
        return Err("vision weight is wider than its slot".into());
    }
    let mut padded = v.to_vec();
    padded.resize(width as usize, 0.0);
    let mut out = Vec::with_capacity(padded.len() * 4);
    push_lanes(&mut out, &padded);
    Ok(out)
}

/// The lane of element `e` of a head: the two elements of a rotation pair lie side by side.
// TODO(rusty-bends-overhaul): distinct elements of a head get distinct lanes below 128.
fn lane(e: usize, head_dim: usize) -> usize {
    let half = head_dim / 2;
    if e < half { 2 * e } else { 2 * (e - half) + 1 }
}

/// The stored column of channel `c` of a projection to or from the heads.
pub(super) fn column(c: usize, head_dim: usize) -> usize {
    c / head_dim * LANES as usize + lane(c % head_dim, head_dim)
}

pub(super) fn head_bias(bias: &[f32], t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    let mut out = vec![0f32; (t.heads * LANES) as usize];
    if !bias.is_empty() && bias.len() != t.heads as usize * hd {
        return Err("vision head bias has the wrong width".into());
    }
    for (c, &v) in bias.iter().enumerate() {
        out[column(c, hd)] = v;
    }
    lane_bytes(&out, t.heads * LANES)
}

/// Where the program reads `weight[output][input]`: `[inputs][outputs]` for a short reduction,
/// `[outputs][inputs]` for a panel.
fn place(p: &Projection, [k, n]: [u32; 2], input: impl Fn(usize) -> usize + Sync, output: impl Fn(usize) -> usize) -> Result<Vec<u8>> {
    let panel = is_panel(k, n);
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
    place(p, [t.width, t.heads * LANES], |i| i, |c| column(c, hd))
}

/// The projection from the joined heads.
pub(super) fn from_heads(p: &Projection, t: &Tower) -> Result<Vec<u8>> {
    let hd = t.head_dim as usize;
    if p.inputs != t.heads as usize * hd {
        return Err("vision projection does not match the heads".into());
    }
    place(p, [t.heads * LANES, t.width], |c| column(c, hd), |o| o)
}

/// A projection padded with zeros to `[k, n]`.
pub(super) fn stored(p: &Projection, k: u32, n: u32) -> Result<Vec<u8>> {
    place(p, [k, n], |i| i, |o| o)
}
