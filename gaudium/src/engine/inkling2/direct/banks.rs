//! The expert matrices as the routed pass reads them, made on the card at load: a layer's packed
//! codes and scales go to the prompt scratch, two launches expand them to the layer's two banks,
//! and the next layer takes their place.

use super::bind::up;
use super::kernels::{self, Call};
use super::lower::{Buffer, Lowered, Op, Operand, Work};
use crate::engine::direct_experts::pieces::PIECES;
use crate::engine::inkling2::{packer, IkDims, IK_BANK_DN, IK_BANK_GU, IK_BANK_SCALE};
use crate::synapse::ffi::SynDataType as Ty;
use std::borrow::Cow;

/// The decoding table of the four-bit codes.
const LUT: &str = "ik_nvfp4_lut";

/// Whether a weight of the graphs is a bank or its scales, which no checkpoint file holds.
pub(crate) fn is_bank(name: &str) -> bool {
    let Some((layer, n)) = name.split_once('_') else { return false };
    layer.starts_with('L') && [IK_BANK_GU, IK_BANK_DN].contains(&n.strip_suffix(IK_BANK_SCALE).unwrap_or(n))
}

/// The launches that expand layer `layer`: what they read is packed under the buffers' names.
pub(crate) fn graph(d: &IkDims, layer: usize) -> Result<Lowered, String> {
    let fmt = *d.layer_fmt.get(layer).ok_or_else(|| format!("no layer {layer}"))?;
    let w8 = fmt == packer::IkExpertFmt::W8;
    let codes = if w8 { Ty::Int8 } else { Ty::Uint8 };
    let mut l = Lowered::default();
    let mut operand = |name: String, dims: Vec<u64>, dtype: Ty| -> Result<Operand, String> {
        let size = match dtype {
            Ty::Int8 | Ty::Uint8 | Ty::Fp8_143 => 1,
            _ => 2,
        };
        let bytes = dims.iter().try_fold(size, |n: u64, &d| n.checked_mul(d)).ok_or("bank overflows")?;
        let buffer = l.buffers.iter().position(|b| b.name == name).unwrap_or_else(|| {
            l.buffers.push(Buffer { name, bytes, persistent: true });
            l.buffers.len() - 1
        });
        Ok(Operand { buffer, offset: 0, dims, bytes, dtype })
    };
    let p = u64::from(PIECES);
    let mut ops = vec![];
    for (up, pool, bank, inputs, tiles, out) in [
        (true, "W13", IK_BANK_GU, d.hid, crate::verified::ikr_gu_tiles(d.ef), [2 * d.ef / p, d.hid, d.ne, p]),
        (false, "W2", IK_BANK_DN, d.ef, crate::verified::ikr_dn_tiles(d.hid), [d.hid / p, d.ef, d.ne, p]),
    ] {
        let ext = packer::routed_layer_extents(fmt, inputs, tiles, d.ne)?;
        let mut reads = vec![
            operand(format!("L{layer}_{pool}_c"), ext.code_dims.to_vec(), codes)?,
            operand(format!("L{layer}_{pool}_s"), ext.scale_dims.to_vec(), Ty::Fp16)?,
        ];
        if !w8 {
            reads.push(operand(LUT.into(), vec![256], Ty::Int8)?);
        }
        let call: Call = kernels::bank(w8, up, d.fp8_banks, [inputs, tiles, d.ne], PIECES)?;
        let kind = if d.fp8_banks { Ty::Fp8_143 } else { Ty::Bf16 };
        let mut outputs = vec![operand(format!("L{layer}_{bank}"), out.to_vec(), kind)?];
        if d.fp8_banks {
            outputs.push(operand(format!("L{layer}_{bank}{IK_BANK_SCALE}"), vec![out[0], d.ne, p], Ty::Bf16)?);
        }
        ops.push(Op { node: format!("L{layer}_{bank}"), work: Work::Tpc(call), inputs: reads, outputs });
    }
    l.ops = ops;
    Ok(l)
}

/// The packed tensors `l` reads with their places in the area they are uploaded to.
pub(crate) fn sources(l: &Lowered) -> Result<Vec<(&Buffer, u64)>, String> {
    let mut at = 0;
    l.buffers
        .iter()
        .filter(|b| !is_bank(&b.name))
        .map(|b| {
            let from = at;
            at += up(b.bytes)?;
            Ok((b, from))
        })
        .collect()
}

/// Bytes of the area that holds any one layer's packed tensors.
// TODO(rusty-bends-overhaul): every source of every layer lies inside the area, disjoint from the
// layer's others.
pub(crate) fn area(d: &IkDims) -> Result<u64, String> {
    let mut most = 0;
    for layer in 0..d.n_layers {
        let l = graph(d, layer)?;
        let end = sources(&l)?.last().map_or(Ok(0), |(b, at)| up(b.bytes).map(|n| at + n))?;
        most = most.max(end);
    }
    Ok(most)
}

/// The packed tensors of layer `layer` in the order of [`sources`].
pub(crate) fn pack<'a>(packer: &packer::IkPacker<'a>, l: &Lowered) -> Result<Vec<Cow<'a, [u8]>>, String> {
    sources(l)?
        .into_iter()
        .map(|(b, _)| {
            let data = packer.pack(&b.name)?;
            if data.len() as u64 != b.bytes {
                return Err(format!("weight {}: packed {} bytes, the bank's expansion reads {}", b.name, data.len(), b.bytes));
            }
            Ok(data)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini};

    #[test]
    fn every_layer_expands_to_the_banks_the_pass_reads() {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), 1).unwrap().with_routed(true, fmts).with_pieces();
        let most = area(&d).unwrap();
        for (layer, fp8) in [(0, false), (5, false), (0, true), (5, true)] {
            let d = d.clone().with_fp8_banks(fp8);
            let l = graph(&d, layer).unwrap();
            assert_eq!(area(&d).unwrap(), most);
            let (scales, banks): (Vec<_>, Vec<_>) = l.buffers.iter().filter(|b| is_bank(&b.name)).partition(|b| b.name.ends_with(IK_BANK_SCALE));
            let bytes = |b: Vec<&Buffer>| b.iter().map(|b| b.bytes).collect::<Vec<_>>();
            let e = d.pieces().unwrap();
            assert_eq!((bytes(banks), bytes(scales)), (e.banks().to_vec(), e.bank_scales().map_or(vec![], Vec::from)));
            assert_eq!(l.buffers.iter().any(|b| b.name == LUT), layer == 0);
            for (b, at) in sources(&l).unwrap() {
                assert!(at + b.bytes <= most && at % 128 == 0, "{}", b.name);
            }
        }
        assert!(is_bank("L12_EW3s") && !is_bank("L12_EW3ss") && is_bank("L12_EW3") && is_bank("L_EW12") && !is_bank("L12_W2_c") && !is_bank("A3_EW3"));
        assert!(graph(&d, 24).is_err());
    }
}
