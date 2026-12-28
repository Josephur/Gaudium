//! Files of the reference and the same arithmetic on the host.

use super::numbers::f32_to_bf16;
use crate::fp8::bf16_to_f32;
use std::path::Path;

/// Minimal `.npy` reader for `<f4` and `<i4` reference arrays dumped by N1.
pub(super) fn load_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let (shape, descr, body) = parse_npy(path);
    assert_eq!(descr, "<f4", "expected <f4 in {}", path.display());
    let vals: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (shape, vals)
}

pub(super) fn load_npy_i32(path: &Path) -> (Vec<usize>, Vec<i32>) {
    let (shape, descr, body) = parse_npy(path);
    assert_eq!(descr, "<i4", "expected <i4 in {}", path.display());
    let vals: Vec<i32> = body
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (shape, vals)
}

fn parse_npy(path: &Path) -> (Vec<usize>, String, Vec<u8>) {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&raw[0..6], b"\x93NUMPY", "bad npy magic {}", path.display());
    let major = raw[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            12,
        )
    };
    let hdr = std::str::from_utf8(&raw[hdr_off..hdr_off + hdr_len]).unwrap();
    let descr = hdr
        .split("'descr': '")
        .nth(1)
        .unwrap()
        .split('\'')
        .next()
        .unwrap()
        .to_string();
    let shape_str = hdr
        .split("'shape': (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap();
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    let body = raw[hdr_off + hdr_len..].to_vec();
    (shape, descr, body)
}

pub(super) fn cpu_layernorm_bf16(x: &[u16], w: &[u16], b: &[u16], c: usize, rows: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; c * rows];
    for r in 0..rows {
        let mut sum = 0.0f32;
        for j in 0..c {
            sum += bf16_to_f32(x[r * c + j]);
        }
        let mean = sum / (c as f32);
        let mut var = 0.0f32;
        for j in 0..c {
            let d = bf16_to_f32(x[r * c + j]) - mean;
            var += d * d;
        }
        let inv = 1.0f32 / (var / (c as f32) + eps).sqrt();
        for j in 0..c {
            let v = (bf16_to_f32(x[r * c + j]) - mean) * inv * bf16_to_f32(w[j]) + bf16_to_f32(b[j]);
            out[r * c + j] = f32_to_bf16(v);
        }
    }
    out
}

pub(super) fn cpu_sparse_attn_ref(
    q: &[u16],
    k_cache_f32: &[f32],
    v_cache_f32: &[f32],
    pos_list: &[i32],
    h_q: usize,
    topk: usize,
    scale: f32,
) -> Vec<u16> {
    let d = 256usize;
    let mut out = vec![0u16; h_q * d];
    for h in 0..h_q {
        let mut logits = Vec::new();
        let mut valid_pos = Vec::new();
        for &p in &pos_list[..topk] {
            if p < 0 {
                break;
            }
            let pu = p as usize;
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += bf16_to_f32(q[h * d + j]) * k_cache_f32[pu * d + j];
            }
            logits.push(dot * scale);
            valid_pos.push(pu);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = Vec::with_capacity(logits.len());
        let mut sum = 0.0f32;
        for &l in &logits {
            let e = (l - max_l).exp();
            exps.push(e);
            sum += e;
        }
        let mut acc = [0.0f32; 256];
        for (i, &pu) in valid_pos.iter().enumerate() {
            let p_w = exps[i] / sum;
            for j in 0..d {
                acc[j] += p_w * v_cache_f32[pu * d + j];
            }
        }
        for j in 0..d {
            out[h * d + j] = f32_to_bf16(acc[j]);
        }
    }
    out
}
